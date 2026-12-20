"""Тесты расчётов для дашборда (src/analysis.py). Streamlit для них не нужен."""
import numpy as np
import pandas as pd
import pytest

from src import analysis
from src.analysis import PRED_COL, TRUE_COL


@pytest.fixture
def predictions(listings):
    df = listings.copy()
    df[PRED_COL] = df[TRUE_COL] + np.where(np.arange(len(df)) % 2 == 0, 10.0, -10.0)
    return df


def test_sample_name(predictions):
    assert analysis.sample_name(predictions, "predictions_2026-03-21.csv") == "2026-03-21"
    mixed = predictions.assign(snapshot_date=["2026-03-21", "2026-06-19"] * (len(predictions) // 2))
    assert analysis.sample_name(mixed, "all.csv") == "all"


def test_check_predictions(predictions):
    assert analysis.check_predictions(predictions) is None
    assert "нет колонки" in analysis.check_predictions(predictions.drop(columns=[PRED_COL]))
    assert "не числовая" in analysis.check_predictions(predictions.assign(**{PRED_COL: "abc"}))
    assert "нет значений" in analysis.check_predictions(predictions.assign(**{PRED_COL: np.nan}))


def test_describe():
    stats = analysis.describe(pd.Series([10.0, 20.0, 30.0, np.nan]))

    assert stats["объектов"] == 3
    assert stats["среднее"] == pytest.approx(20)
    assert stats["медиана"] == pytest.approx(20)
    assert stats["минимум"] == 10 and stats["максимум"] == 30


def test_compare_stats(predictions):
    new = predictions.assign(**{PRED_COL: predictions[PRED_COL] * 1.1})

    stats = analysis.compare_stats(predictions, new, "март", "июнь")

    assert list(stats.columns) == ["март", "июнь", "разница", "разница, %"]
    assert stats.loc["среднее", "разница, %"] == pytest.approx(10)
    assert stats.loc["объектов", "разница"] == 0


def test_psi_same_distribution_is_zero():
    x = np.random.default_rng(0).normal(200, 50, 5000)

    assert analysis.psi(x, x) == pytest.approx(0)
    assert analysis.drift_level(analysis.psi(x, x)) == "low"


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(200, 50, 5000)

    small = analysis.psi(base, rng.normal(202, 50, 5000))
    big = analysis.psi(base, rng.normal(300, 50, 5000))

    assert small < analysis.PSI_MODERATE
    assert big > analysis.PSI_HIGH
    assert analysis.drift_level(big) == "high"
    assert analysis.drift_level(0.15) == "moderate"


def test_ks_test():
    rng = np.random.default_rng(0)
    base = rng.normal(200, 50, 2000)

    stat_same, p_same, _ = analysis.ks_test(base, rng.normal(200, 50, 2000))
    stat_shift, p_shift, where = analysis.ks_test(base, base + 100)

    assert stat_same < 0.1 and p_same > 0.01
    assert stat_shift > 0.5 and p_shift < 1e-10
    # самое большое расстояние между ECDF где-то между двумя распределениями
    assert 150 < where < 350


def test_quality_metrics(predictions):
    metrics = analysis.quality_metrics(predictions)

    assert metrics["MAE"] == pytest.approx(10)
    assert metrics["RMSE"] == pytest.approx(10)
    assert metrics["объектов"] == len(predictions)


def test_quality_metrics_price_limit(predictions):
    expensive = predictions.iloc[:2].assign(**{TRUE_COL: 5000.0, PRED_COL: 300.0})
    df = pd.concat([predictions, expensive], ignore_index=True)

    assert analysis.quality_metrics(df, only_below_limit=True)["объектов"] == len(predictions)
    assert analysis.quality_metrics(df, only_below_limit=False)["объектов"] == len(df)
    assert analysis.quality_metrics(predictions.drop(columns=[TRUE_COL])) is None


def test_price_bucket():
    buckets = analysis.price_bucket(pd.Series([50, 100, 101, 250, 1000, 1001, 5000]))

    assert list(buckets.astype(str)) == ["до 100", "до 100", "100-200", "200-300", "500-1000",
                                         "больше 1000", "больше 1000"]


def test_errors_by_group(predictions):
    result = analysis.errors_by_group(predictions, "room_type")

    assert result["n"].sum() == len(predictions)
    assert np.allclose(result["mae"], 10)
    # ошибки +10 и -10 по очереди, в среднем по всем примерно 0
    assert abs((result["bias"] * result["n"]).sum() / result["n"].sum()) < 1
    assert analysis.errors_by_group(predictions.drop(columns=[TRUE_COL]), "room_type") is None


def test_filter_listings(predictions):
    assert len(analysis.filter_listings(predictions)) == len(predictions)

    private = analysis.filter_listings(predictions, room_types=["Private room"])
    assert set(private["room_type"]) == {"Private room"}

    camden = analysis.filter_listings(predictions, areas=["Camden"])
    assert set(camden["neighbourhood_cleansed"]) == {"Camden"}

    cheap = analysis.filter_listings(predictions, price_range=(0, 150))
    assert cheap[PRED_COL].max() <= 150

    both = analysis.filter_listings(predictions, room_types=["Private room"], areas=["Camden"], price_range=(0, 150))
    assert len(both) <= min(len(private), len(camden), len(cheap))


def test_share_and_mean(predictions):
    result = analysis.share_and_mean(predictions, "room_type")

    assert result["share"].sum() == pytest.approx(100)
    assert result["size"].sum() == len(predictions)


def test_group_change(predictions):
    new = predictions.copy()
    new.loc[new["room_type"] == "Private room", PRED_COL] += 50

    result = analysis.group_change(predictions, new, "room_type", min_count=1)

    assert result.loc["Private room", "change"] == pytest.approx(50)
    assert result.loc["Entire home/apt", "change"] == pytest.approx(0)
    # маленькие группы отбрасываются
    assert analysis.group_change(predictions, new, "room_type", min_count=1000).empty


def test_feature_drift(predictions):
    new = predictions.copy()
    new.loc[:39, "bedrooms"] = np.nan

    result = analysis.feature_drift(predictions, new)

    assert PRED_COL not in result.index and TRUE_COL not in result.index and "listing_id" not in result.index
    assert result.loc["bedrooms", "missing_new"] > result.loc["bedrooms", "missing_base"]
    assert result.loc["accommodates", "mean_base"] == pytest.approx(result.loc["accommodates", "mean_new"])
