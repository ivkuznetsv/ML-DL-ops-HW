"""Общие фикстуры для тестов.

Настоящий датасет лежит в S3, а тесты не должны ходить в сеть и долго учить модель.
Поэтому здесь генерируется маленькая таблица с теми же колонками, что в train.csv.
"""
import numpy as np
import pandas as pd
import pytest

from src.data import prepare_data
from src.model import build_pipeline

NEIGHBOURHOODS = ["Westminster", "Camden", "Hackney", "Lambeth"]
PROPERTY_TYPES = ["Entire rental unit", "Private room in home", "Entire condo"]
ROOM_TYPES = ["Entire home/apt", "Private room"]


def make_listings(n=80, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "listing_id": np.arange(n),
        "snapshot_date": "2026-03-21",
        "latitude": rng.uniform(51.45, 51.55, n),
        "longitude": rng.uniform(-0.2, 0.0, n),
        "accommodates": rng.integers(1, 7, n),
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.integers(1, 6, n).astype(float),
        "neighbourhood_cleansed": rng.choice(NEIGHBOURHOODS, n),
        "property_type": rng.choice(PROPERTY_TYPES, n),
        "room_type": rng.choice(ROOM_TYPES, n),
    })
    # цена растёт с числом гостей, чтобы модели было что выучить
    df["price"] = (40 + 35 * df["accommodates"] + rng.normal(0, 15, n)).round()
    # пропуски, как в настоящих данных
    df.loc[::7, "bedrooms"] = np.nan
    df.loc[::11, "minimum_nights"] = np.nan
    return df


@pytest.fixture
def listings():
    return make_listings()


@pytest.fixture
def xy(listings):
    return prepare_data(listings)


@pytest.fixture(scope="session")
def trained_pipeline():
    # один раз на все тесты, на 80 строках и 20 итерациях учится за доли секунды
    X, y = prepare_data(make_listings())
    return build_pipeline(max_iter=20).fit(X, y)
