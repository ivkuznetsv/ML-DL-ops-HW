"""Тесты API через FastAPI TestClient.

Ни docker, ни uvicorn не нужны: TestClient вызывает приложение напрямую.
Вместо настоящего models/model.pkl подкладывается маленький пайплайн из фикстуры trained_pipeline.
"""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.app as api_app
from src.model import save_model

LISTING = {
    "latitude": 51.5136,
    "longitude": -0.1365,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Westminster",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}
OPTIONAL_FIELDS = ["bathrooms", "bedrooms", "beds", "minimum_nights"]


@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    save_model(trained_pipeline, model_path)
    # путь к модели api читает из MODEL_PATH при импорте модуля, поэтому подменяю само значение в модуле
    monkeypatch.setattr(api_app, "MODEL_PATH", str(model_path))
    # через with, чтобы отработал lifespan и модель загрузилась при старте
    with TestClient(api_app.app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_loaded_on_startup(client, trained_pipeline):
    model = api_app.app.state.model

    assert type(model).__name__ == "Pipeline"
    assert list(model.named_steps) == list(trained_pipeline.named_steps)


def test_predict(client, trained_pipeline):
    response = client.post("/predict", json=LISTING)

    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["predicted_price"]
    # api должно вернуть то же, что сама модель, только округлённое до копеек
    expected = trained_pipeline.predict(pd.DataFrame([LISTING]))[0]
    assert body["predicted_price"] == pytest.approx(expected, abs=0.01)


def test_predict_without_optional_fields(client):
    listing = {k: v for k, v in LISTING.items() if k not in OPTIONAL_FIELDS}

    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json()["predicted_price"] > 0


@pytest.mark.parametrize("field, value", [
    ("room_type", "Castle"),
    ("latitude", 48.8566),     # Париж, не Лондон
    ("longitude", 2.3522),
    ("accommodates", 0),
    ("accommodates", "two"),     # строка вместо числа
    ("bedrooms", -1),
    ("minimum_nights", 0),
])
def test_predict_bad_value(client, field, value):
    response = client.post("/predict", json={**LISTING, field: value})

    assert response.status_code == 422


@pytest.mark.parametrize("field", ["latitude", "accommodates", "neighbourhood_cleansed", "property_type", "room_type"])
def test_predict_missing_required_field(client, field):
    listing = {k: v for k, v in LISTING.items() if k != field}

    response = client.post("/predict", json=listing)

    assert response.status_code == 422


def test_predict_empty_body(client):
    assert client.post("/predict", json={}).status_code == 422


def test_predict_dataframe_for_model(client, monkeypatch):
    # вместо модели mock, чтобы посмотреть, какую таблицу api отдаёт в predict
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([123.456])
    monkeypatch.setattr(api_app.app.state, "model", fake_model)

    response = client.post("/predict", json={**LISTING, "bedrooms": None})

    assert response.json() == {"predicted_price": 123.46}
    X = fake_model.predict.call_args.args[0]
    assert X.shape == (1, len(LISTING))
    assert list(X.columns) == list(LISTING)
    # None превратился в NaN, а числа во float, как в обучении
    assert np.isnan(X.loc[0, "bedrooms"])
    assert all(X[col].dtype == float for col in api_app.NUM_FEATURES)


def test_predict_model_error(client, monkeypatch):
    broken_model = MagicMock()
    broken_model.predict.side_effect = ValueError("что-то сломалось")
    monkeypatch.setattr(api_app.app.state, "model", broken_model)

    response = client.post("/predict", json=LISTING)

    assert response.status_code == 500
    assert "что-то сломалось" in response.json()["detail"]


def test_startup_without_model_file(tmp_path, monkeypatch):
    monkeypatch.setattr(api_app, "MODEL_PATH", str(tmp_path / "no_model.pkl"))

    # без модели api не должно стартовать
    with pytest.raises(FileNotFoundError):
        with TestClient(api_app.app):
            pass
