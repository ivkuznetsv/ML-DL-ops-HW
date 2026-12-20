"""Предсказания модели для целой таблицы объявлений, результат сохраняется в csv.

Эти csv потом загружаются в streamlit приложение (app.py), чтобы сравнить
распределение предсказаний на базовой и новой выборке.

По умолчанию берёт prepared/listings.csv из S3 (там три выгрузки: март, июнь и сентябрь 2026)
и сохраняет отдельный файл на каждую дату выгрузки:
    python -m src.predict
    -> data/predictions/predictions_2026-03-21.csv, predictions_2026-06-19.csv, predictions_2026-09-17.csv

Можно указать свой файл (s3:// uri или локальный путь), модель и папку:
    python -m src.predict --input data/my_listings.csv --model models/model.pkl --output-dir data/predictions
"""
import argparse
import logging
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from src.data import CAT_FEATURES, NUM_FEATURES, read_csv_from_s3
from src.model import load_model

DEFAULT_INPUT = "s3://mlops26-course-bucket/prepared/listings.csv"
PREDICTION_COLUMN = "predicted_price"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("predict")


def read_input(path):
    if str(path).startswith("s3://"):
        return read_csv_from_s3(uri=path)
    return pd.read_csv(path)


def add_predictions(model, df):
    """Возвращает копию таблицы с колонкой predicted_price, все исходные колонки остаются."""
    result = df.copy()
    result[PREDICTION_COLUMN] = model.predict(df[NUM_FEATURES + CAT_FEATURES]).round(2)
    return result


def save_predictions(df, output_dir):
    """Сохраняет по файлу на каждую дату выгрузки (snapshot_date). Если такой колонки нет, то один файл."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "snapshot_date" not in df.columns:
        path = output_dir / "predictions.csv"
        df.to_csv(path, index=False)
        return [path]

    paths = []
    for date, part in df.groupby("snapshot_date"):
        path = output_dir / f"predictions_{date}.csv"
        part.to_csv(path, index=False)
        paths.append(path)
    return paths


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Предсказания модели для таблицы объявлений")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="s3:// uri или путь к csv (по умолчанию %(default)s)")
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", "models/model.pkl"), help="путь к model.pkl")
    parser.add_argument("--output-dir", default="data/predictions", help="куда сохранить csv")
    return parser.parse_args(argv)


def main(argv=None):
    # ключи для S3 из .env, как в train.py
    load_dotenv()
    args = parse_args(argv)

    log.info("загружаю модель из %s", args.model)
    model = load_model(args.model)

    log.info("читаю данные из %s", args.input)
    df = read_input(args.input)
    log.info("строк: %d", len(df))

    result = add_predictions(model, df)
    paths = save_predictions(result, args.output_dir)

    for path in paths:
        part = pd.read_csv(path)
        log.info("%s: %d объявлений, средняя предсказанная цена %.1f", path, len(part), part[PREDICTION_COLUMN].mean())
    return paths


if __name__ == "__main__":
    main()
