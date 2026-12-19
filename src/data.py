import io
import os
from urllib.parse import urlparse

import boto3
import pandas as pd

NUM_FEATURES = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CAT_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
TARGET = "price"

# объявления дороже этого считаем выбросами (см. 01_training.ipynb)
PRICE_LIMIT = 1000

DEFAULT_ENDPOINT = "https://storage.yandexcloud.net"


def parse_s3_uri(uri):
    # s3://bucket/path/file.csv -> ("bucket", "path/file.csv")
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"ожидался uri вида s3://bucket/key, а пришло {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def read_csv_from_s3(bucket=None, key=None, uri=None, endpoint_url=None):
    """Читает csv из S3 через boto3. Можно передать bucket и key или s3:// uri.

    Ключи boto3 берёт сам из AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY.
    """
    if uri:
        bucket, key = parse_s3_uri(uri)
    if not bucket or not key:
        raise ValueError("нужно указать bucket и key или uri")

    endpoint_url = endpoint_url or os.getenv("S3_ENDPOINT_URL", DEFAULT_ENDPOINT)
    s3 = boto3.client("s3", endpoint_url=endpoint_url)
    obj = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def prepare_data(df, price_limit=PRICE_LIMIT):
    """Убирает выбросы по цене и делит таблицу на признаки X и таргет y."""
    df = df[df[TARGET] <= price_limit]
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    return X, y
