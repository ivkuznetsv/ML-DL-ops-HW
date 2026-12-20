"""Тесты для src/predict.py: csv с предсказаниями для streamlit приложения. S3 не нужен."""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src import predict
from src.data import CAT_FEATURES, NUM_FEATURES
from src.model import save_model


@pytest.fixture
def model_path(trained_pipeline, tmp_path):
    path = tmp_path / "model.pkl"
    save_model(trained_pipeline, path)
    return path


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    # .env с настоящими ключами тестам не нужен
    monkeypatch.setattr(predict, "load_dotenv", lambda: None)


def test_predict_splits_by_snapshot(tmp_path, model_path, listings, trained_pipeline):
    listings["snapshot_date"] = ["2026-03-21"] * 50 + ["2026-09-17"] * (len(listings) - 50)
    input_path = tmp_path / "listings.csv"
    listings.to_csv(input_path, index=False)
    output_dir = tmp_path / "predictions"

    paths = predict.main(["--input", str(input_path), "--model", str(model_path), "--output-dir", str(output_dir)])

    assert sorted(p.name for p in paths) == ["predictions_2026-03-21.csv", "predictions_2026-09-17.csv"]

    march = pd.read_csv(output_dir / "predictions_2026-03-21.csv")
    september = pd.read_csv(output_dir / "predictions_2026-09-17.csv")
    assert len(march) == 50
    assert len(march) + len(september) == len(listings)
    # все исходные колонки на месте (включая настоящую цену), предсказание добавлено в конец
    assert list(march.columns) == list(listings.columns) + [predict.PREDICTION_COLUMN]

    expected = trained_pipeline.predict(listings.iloc[:50][NUM_FEATURES + CAT_FEATURES])
    np.testing.assert_allclose(march[predict.PREDICTION_COLUMN], expected, atol=0.01)


def test_predict_without_snapshot_column(tmp_path, model_path, listings):
    listings = listings.drop(columns=["snapshot_date"])
    input_path = tmp_path / "listings.csv"
    listings.to_csv(input_path, index=False)

    paths = predict.main(["--input", str(input_path), "--model", str(model_path), "--output-dir", str(tmp_path)])

    assert [p.name for p in paths] == ["predictions.csv"]
    result = pd.read_csv(paths[0])
    assert len(result) == len(listings)
    assert result[predict.PREDICTION_COLUMN].notna().all()


def test_predict_reads_from_s3(monkeypatch, tmp_path, model_path, listings):
    read_mock = MagicMock(return_value=listings)
    monkeypatch.setattr(predict, "read_csv_from_s3", read_mock)

    paths = predict.main(["--input", "s3://test-bucket/prepared/listings.csv", "--model", str(model_path),
                          "--output-dir", str(tmp_path)])

    read_mock.assert_called_once_with(uri="s3://test-bucket/prepared/listings.csv")
    assert [p.name for p in paths] == ["predictions_2026-03-21.csv"]


def test_add_predictions_keeps_input(trained_pipeline, listings):
    before = listings.copy()

    result = predict.add_predictions(trained_pipeline, listings)

    pd.testing.assert_frame_equal(listings, before)  # исходная таблица не меняется
    assert len(result) == len(listings)
    assert (result[predict.PREDICTION_COLUMN] > 0).all()
