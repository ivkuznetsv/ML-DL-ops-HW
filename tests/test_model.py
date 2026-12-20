"""Тесты для src/model.py: сборка Pipeline, преобразования, предсказания, метрики, save/load."""
import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data import NUM_FEATURES
from src.model import build_pipeline, evaluate, load_model, save_model


def test_build_pipeline_steps():
    pipeline = build_pipeline()

    assert list(pipeline.named_steps) == ["preprocessor", "model"]
    model = pipeline.named_steps["model"]
    assert isinstance(model, TransformedTargetRegressor)
    assert isinstance(model.regressor, HistGradientBoostingRegressor)


def test_build_pipeline_params():
    pipeline = build_pipeline(random_state=7, learning_rate=0.05, max_iter=50)
    hgb = pipeline.named_steps["model"].regressor

    assert hgb.random_state == 7
    assert hgb.learning_rate == 0.05
    assert hgb.max_iter == 50


def test_build_pipeline_without_log():
    model = build_pipeline(log_target=False).named_steps["model"]

    assert isinstance(model, HistGradientBoostingRegressor)


def test_preprocessor_output(trained_pipeline, xy):
    X, _ = xy
    preprocessor = trained_pipeline.named_steps["preprocessor"]

    Xt = preprocessor.transform(X)

    assert Xt.shape[0] == len(X)
    assert Xt.shape[1] == len(preprocessor.get_feature_names_out())
    # кроме числовых признаков есть one-hot колонки
    assert Xt.shape[1] > len(NUM_FEATURES)
    # пропуски заполнены imputer'ом
    assert not np.isnan(Xt).any()
    # числовые колонки идут первыми и после StandardScaler в среднем 0 на тех данных, где он учился
    assert np.allclose(Xt[:, :len(NUM_FEATURES)].mean(axis=0), 0)
    # one-hot: в каждой строке по одной единице на каждый категориальный признак
    assert np.allclose(Xt[:, len(NUM_FEATURES):].sum(axis=1), 3)


def test_preprocessing_fitted_on_train_only(xy):
    X, y = xy
    X_train, y_train = X.iloc[:50], y.iloc[:50]

    pipeline = build_pipeline(max_iter=10).fit(X_train, y_train)

    imputer = pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    assert np.allclose(imputer.statistics_, X_train[NUM_FEATURES].median())
    # медианы по всем данным другие, значит тест действительно что-то проверяет
    assert not np.allclose(imputer.statistics_, X[NUM_FEATURES].median())


def test_predict_count(trained_pipeline, xy):
    X, _ = xy

    pred = trained_pipeline.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
    assert (pred > 0).all()

    assert trained_pipeline.predict(X.iloc[:5]).shape == (5,)


def test_predict_with_nan_and_new_category(trained_pipeline, xy):
    X, _ = xy
    row = X.iloc[[0]].copy()
    row["bedrooms"] = np.nan
    row["beds"] = np.nan
    row["property_type"] = "Private room in treehouse"  # такого не было в train
    row["neighbourhood_cleansed"] = "Croydon"

    pred = trained_pipeline.predict(row)

    assert pred.shape == (1,)
    assert np.isfinite(pred[0])


class FixedModel:
    """Заглушка вместо модели: predict всегда возвращает заранее заданные числа."""

    def __init__(self, pred):
        self.pred = np.array(pred)

    def predict(self, X):
        return self.pred


def test_evaluate():
    y_true = np.array([100, 200, 300])
    model = FixedModel([110, 190, 300])

    metrics = evaluate(model, X=None, y=y_true)

    assert set(metrics) == {"MAE", "RMSE", "R2"}
    assert metrics["MAE"] == pytest.approx(20 / 3)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(200 / 3))
    assert metrics["R2"] == pytest.approx(1 - 200 / 20000)


def test_save_and_load(trained_pipeline, xy, tmp_path):
    X, _ = xy
    path = tmp_path / "models" / "model.pkl"  # папки models ещё нет, save_model должен её создать

    save_model(trained_pipeline, path)
    assert path.exists()

    loaded = load_model(path)
    assert loaded is not trained_pipeline
    np.testing.assert_array_equal(loaded.predict(X), trained_pipeline.predict(X))


def test_save_and_load_str_path(trained_pipeline, xy, tmp_path):
    # в train.py путь приходит строкой из переменной окружения
    X, _ = xy
    path = str(tmp_path / "model.pkl")

    save_model(trained_pipeline, path)

    np.testing.assert_array_equal(load_model(path).predict(X), trained_pipeline.predict(X))
