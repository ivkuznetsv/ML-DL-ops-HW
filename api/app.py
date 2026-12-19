"""API для предсказания цены объявления Airbnb.

Модель не обучается здесь: при старте загружается готовый Pipeline из MODEL_PATH
(в docker это volume, в который его сохранил сервис train).

Локальный запуск из корня проекта:
    uvicorn api.app:app --reload
"""
import logging
import os
import pickle
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")
NUM_FEATURES = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")


class Listing(BaseModel):
    """Одно объявление, поля как в train.csv (без listing_id, snapshot_date и price)."""

    latitude: float = Field(ge=51.2, le=51.8, examples=[51.5136])
    longitude: float = Field(ge=-0.6, le=0.4, examples=[-0.1365])
    accommodates: int = Field(ge=1, examples=[2])
    # эти поля могут быть пустыми, пропуски заполнит imputer внутри пайплайна
    bathrooms: float | None = Field(default=None, ge=0, examples=[1.0])
    bedrooms: float | None = Field(default=None, ge=0, examples=[1.0])
    beds: float | None = Field(default=None, ge=0, examples=[1.0])
    minimum_nights: float | None = Field(default=None, ge=1, examples=[2])
    neighbourhood_cleansed: str = Field(examples=["Westminster"])
    property_type: str = Field(examples=["Entire rental unit"])
    room_type: Literal["Entire home/apt", "Private room", "Shared room", "Hotel room"]


class Prediction(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("загружаю модель из %s", MODEL_PATH)
    with open(MODEL_PATH, "rb") as f:
        app.state.model = pickle.load(f)
    log.info("модель загружена: %s", type(app.state.model).__name__)
    yield


app = FastAPI(title="London Airbnb price", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing):
    X = pd.DataFrame([listing.model_dump()])
    # None в числовых колонках превращаем в NaN, чтобы сработал imputer
    X[NUM_FEATURES] = X[NUM_FEATURES].astype(float)

    try:
        price = float(app.state.model.predict(X)[0])
    except Exception as e:
        log.exception("ошибка при предсказании")
        raise HTTPException(status_code=500, detail=f"не получилось сделать предсказание: {e}")

    return Prediction(predicted_price=round(price, 2))
