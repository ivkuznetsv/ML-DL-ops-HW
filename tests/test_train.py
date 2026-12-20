"""Тест скрипта обучения src/train.py целиком, но без S3: чтение данных подменяется на маленькую таблицу."""
from unittest.mock import MagicMock

import numpy as np

from src import train
from src.data import prepare_data
from src.model import load_model


def test_train_main(monkeypatch, tmp_path, listings):
    model_path = tmp_path / "models" / "model.pkl"
    read_mock = MagicMock(return_value=listings)

    monkeypatch.setattr(train, "read_csv_from_s3", read_mock)
    # .env с настоящими ключами тесту не нужен
    monkeypatch.setattr(train, "load_dotenv", lambda: None)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "test/train.csv")
    monkeypatch.delenv("S3_URI", raising=False)

    train.main()

    read_mock.assert_called_once_with(bucket="test-bucket", key="test/train.csv", uri=None)
    assert model_path.exists()

    X, _ = prepare_data(listings)
    pred = load_model(model_path).predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
