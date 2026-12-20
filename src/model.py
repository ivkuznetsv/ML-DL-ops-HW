import pickle
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CAT_FEATURES, NUM_FEATURES


def build_pipeline(random_state=42, log_target=True, **model_params):
    """Тот же пайплайн, что в 02_pipeline.ipynb. model_params уходят в HistGradientBoostingRegressor.

    log_target=False нужен только для сравнения в 03_mlflow.ipynb: модель учится прямо на цене.
    """
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=10,
        sparse_output=False,
    )
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, NUM_FEATURES),
        ("cat", categorical_transformer, CAT_FEATURES),
    ])

    model = HistGradientBoostingRegressor(random_state=random_state, **model_params)
    if log_target:
        # учим на log1p(price), predict сразу возвращает цену в фунтах
        model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def evaluate(model, X, y):
    y_pred = model.predict(X)
    return {
        "MAE": mean_absolute_error(y, y_pred),
        "RMSE": root_mean_squared_error(y, y_pred),
        "R2": r2_score(y, y_pred),
    }


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)
