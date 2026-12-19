"""Обучение модели без ноутбука: S3 -> подготовка -> обучение -> метрики -> model.pkl.

Запуск из корня проекта:
    python -m src.train
"""
import logging
import os

from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from src.data import prepare_data, read_csv_from_s3
from src.model import build_pipeline, evaluate, save_model

RANDOM_STATE = 42
TEST_SIZE = 0.2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def main():
    # локально подтягивает .env, в docker переменные приходят из compose
    load_dotenv()

    s3_uri = os.getenv("S3_URI")
    bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
    key = os.getenv("S3_KEY", "prepared/train.csv")
    model_path = os.getenv("MODEL_PATH", "models/model.pkl")

    log.info("читаю данные из %s", s3_uri or f"s3://{bucket}/{key}")
    df = read_csv_from_s3(bucket=bucket, key=key, uri=s3_uri)
    log.info("загружено строк: %d", len(df))

    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    log.info("после очистки: %d, train: %d, test: %d", len(X), len(X_train), len(X_test))

    pipeline = build_pipeline(random_state=RANDOM_STATE)
    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test)
    log.info("метрики на тесте: MAE=%.2f RMSE=%.2f R2=%.3f", metrics["MAE"], metrics["RMSE"], metrics["R2"])

    save_model(pipeline, model_path)
    log.info("модель сохранена: %s", model_path)


if __name__ == "__main__":
    main()
