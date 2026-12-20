"""Тесты для src/data.py: разбор s3 uri, чтение csv из S3 (через mock) и подготовка X, y."""
import io
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.data import (
    CAT_FEATURES,
    DEFAULT_ENDPOINT,
    NUM_FEATURES,
    PRICE_LIMIT,
    TARGET,
    parse_s3_uri,
    prepare_data,
    read_csv_from_s3,
)


@pytest.mark.parametrize("uri, expected", [
    ("s3://mlops26-course-bucket/prepared/train.csv", ("mlops26-course-bucket", "prepared/train.csv")),
    ("s3://bucket/file.csv", ("bucket", "file.csv")),
])
def test_parse_s3_uri(uri, expected):
    assert parse_s3_uri(uri) == expected


@pytest.mark.parametrize("uri", [
    "https://bucket/file.csv",  # не та схема
    "bucket/file.csv",          # схемы нет совсем
    "s3://bucket",              # нет ключа
    "s3://bucket/",
    "s3:///file.csv",           # нет бакета
])
def test_parse_s3_uri_bad(uri):
    with pytest.raises(ValueError):
        parse_s3_uri(uri)


@pytest.fixture
def s3_mock(monkeypatch, listings):
    """Подменяет boto3.client: вместо настоящего S3 get_object отдаёт csv из фикстуры listings."""
    csv_bytes = listings.to_csv(index=False).encode()
    client = MagicMock()
    # на каждый вызов новый поток, как в настоящем S3 (BytesIO можно прочитать только один раз)
    client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(csv_bytes)}
    create_client = MagicMock(return_value=client)
    monkeypatch.setattr("src.data.boto3.client", create_client)
    monkeypatch.delenv("S3_ENDPOINT_URL", raising=False)
    return create_client, client


def test_read_csv_from_s3_by_bucket_and_key(s3_mock, listings):
    create_client, client = s3_mock

    df = read_csv_from_s3(bucket="test-bucket", key="prepared/train.csv")

    create_client.assert_called_once_with("s3", endpoint_url=DEFAULT_ENDPOINT)
    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="prepared/train.csv")
    assert df.shape == listings.shape
    assert list(df.columns) == list(listings.columns)
    assert df[TARGET].tolist() == listings[TARGET].tolist()


def test_read_csv_from_s3_by_uri(s3_mock):
    _, client = s3_mock

    read_csv_from_s3(uri="s3://test-bucket/data/listings.csv")

    client.get_object.assert_called_once_with(Bucket="test-bucket", Key="data/listings.csv")


def test_read_csv_from_s3_endpoint(s3_mock, monkeypatch):
    create_client, _ = s3_mock

    # endpoint берётся из переменной окружения, если его не передали явно
    monkeypatch.setenv("S3_ENDPOINT_URL", "http://localhost:9000")
    read_csv_from_s3(bucket="b", key="k.csv")
    create_client.assert_called_with("s3", endpoint_url="http://localhost:9000")

    read_csv_from_s3(bucket="b", key="k.csv", endpoint_url="http://minio:9000")
    create_client.assert_called_with("s3", endpoint_url="http://minio:9000")


def test_read_csv_from_s3_without_key(s3_mock):
    create_client, _ = s3_mock

    with pytest.raises(ValueError):
        read_csv_from_s3(bucket="test-bucket")

    # до S3 дело не дошло
    create_client.assert_not_called()


def test_prepare_data_columns(xy, listings):
    X, y = xy

    assert list(X.columns) == NUM_FEATURES + CAT_FEATURES
    assert "listing_id" not in X.columns
    assert TARGET not in X.columns
    assert y.name == TARGET
    assert len(X) == len(y) == len(listings)
    assert X.index.equals(y.index)


def test_prepare_data_removes_outliers(listings):
    outliers = listings.iloc[:3].copy()
    outliers[TARGET] = [PRICE_LIMIT, PRICE_LIMIT + 1, 23000]
    df = pd.concat([listings, outliers], ignore_index=True)

    X, y = prepare_data(df)

    # ровно PRICE_LIMIT остаётся, всё что дороже выкидывается
    assert len(X) == len(listings) + 1
    assert y.max() == PRICE_LIMIT
    # исходная таблица не меняется
    assert len(df) == len(listings) + 3


def test_prepare_data_custom_limit(listings):
    X, y = prepare_data(listings, price_limit=150)

    assert (y <= 150).all()
    assert len(X) == (listings[TARGET] <= 150).sum()
