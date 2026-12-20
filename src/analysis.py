"""Расчёты для дашборда app.py: статистики предсказаний, сдвиг распределения, метрики, фильтры.

Здесь нет streamlit, поэтому всё это можно проверить обычными тестами (tests/test_analysis.py).
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data import PRICE_LIMIT, TARGET

PRED_COL = "predicted_price"
TRUE_COL = TARGET

# общепринятые (но условные) пороги для PSI
PSI_MODERATE = 0.1
PSI_HIGH = 0.25


def sample_name(df, file_name):
    """Подпись выборки: дата выгрузки, если она в файле одна, иначе имя файла без .csv."""
    if "snapshot_date" in df.columns and df["snapshot_date"].nunique() == 1:
        return str(df["snapshot_date"].iloc[0])
    return str(file_name).removesuffix(".csv")


def check_predictions(df):
    """Возвращает текст ошибки, если таблица не подходит для дашборда, иначе None."""
    if PRED_COL not in df.columns:
        return f"нет колонки `{PRED_COL}`, её добавляет `python -m src.predict`"
    if not pd.api.types.is_numeric_dtype(df[PRED_COL]):
        return f"колонка `{PRED_COL}` не числовая"
    if df[PRED_COL].isna().all():
        return f"в колонке `{PRED_COL}` нет значений"
    return None


def describe(s):
    s = s.dropna()
    return pd.Series({
        "объектов": len(s),
        "среднее": s.mean(),
        "ст. отклонение": s.std(),
        "минимум": s.min(),
        "5%": s.quantile(0.05),
        "25%": s.quantile(0.25),
        "медиана": s.median(),
        "75%": s.quantile(0.75),
        "95%": s.quantile(0.95),
        "максимум": s.max(),
    })


def compare_stats(base, new, base_name, new_name):
    """Таблица статистик предсказаний двух выборок с разницей."""
    stats = pd.DataFrame({base_name: describe(base[PRED_COL]), new_name: describe(new[PRED_COL])})
    stats["разница"] = stats[new_name] - stats[base_name]
    stats["разница, %"] = stats["разница"] / stats[base_name] * 100
    return stats


def psi(base, new, bins=10):
    """Population Stability Index, границы корзин по квантилям базовой выборки."""
    base, new = np.asarray(base, dtype=float), np.asarray(new, dtype=float)
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    base_share = np.histogram(base, edges)[0] / len(base)
    new_share = np.histogram(new, edges)[0] / len(new)
    # чтобы не было log(0), если корзина пустая
    base_share = np.clip(base_share, 1e-4, None)
    new_share = np.clip(new_share, 1e-4, None)
    return float(np.sum((new_share - base_share) * np.log(new_share / base_share)))


def drift_level(psi_value):
    if psi_value < PSI_MODERATE:
        return "low"
    if psi_value < PSI_HIGH:
        return "moderate"
    return "high"


def ks_test(base, new):
    """KS тест и цена, на которой расстояние между двумя ECDF максимальное (для отметки на графике)."""
    base, new = np.sort(np.asarray(base, dtype=float)), np.sort(np.asarray(new, dtype=float))
    result = ks_2samp(base, new)
    values = np.concatenate([base, new])
    gap = np.abs(np.searchsorted(base, values, side="right") / len(base)
                 - np.searchsorted(new, values, side="right") / len(new))
    return float(result.statistic), float(result.pvalue), float(values[np.argmax(gap)])


def quality_metrics(df, only_below_limit=True):
    """MAE, RMSE и R2, если в таблице есть настоящая цена. Иначе None."""
    if TRUE_COL not in df.columns:
        return None
    data = df.dropna(subset=[TRUE_COL, PRED_COL])
    if only_below_limit:
        data = data[data[TRUE_COL] <= PRICE_LIMIT]
    if len(data) < 2:
        return None
    y, pred = data[TRUE_COL], data[PRED_COL]
    return {
        "объектов": len(data),
        "MAE": float(np.mean(np.abs(y - pred))),
        "RMSE": float(np.sqrt(np.mean((y - pred) ** 2))),
        "R2": float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)),
        "медиана цены": float(y.median()),
        "медиана предсказания": float(pred.median()),
    }


# правая граница входит в интервал, поэтому цена ровно 1000 попадает в "500-1000", как и в prepare_data
PRICE_BUCKETS = [-np.inf, 100, 200, 300, 500, PRICE_LIMIT, np.inf]
PRICE_BUCKET_LABELS = ["до 100", "100-200", "200-300", "300-500", f"500-{PRICE_LIMIT}", f"больше {PRICE_LIMIT}"]


def price_bucket(price):
    """Диапазон реальной цены для каждого объявления (упорядоченная категория)."""
    return pd.cut(price, PRICE_BUCKETS, labels=PRICE_BUCKET_LABELS)


def errors_by_group(df, column, only_below_limit=True):
    """MAE и средняя ошибка со знаком (предсказание - цена) в каждой группе. Без настоящей цены None."""
    if TRUE_COL not in df.columns or column not in df.columns:
        return None
    data = df.dropna(subset=[TRUE_COL, PRED_COL])
    if only_below_limit:
        data = data[data[TRUE_COL] <= PRICE_LIMIT]
    error = data[PRED_COL] - data[TRUE_COL]
    return (data.assign(abs_error=error.abs(), error=error)
            .groupby(column, observed=True)
            .agg(n=("error", "size"), mae=("abs_error", "mean"), bias=("error", "mean")))


def filter_listings(df, room_types=None, areas=None, price_range=None):
    """Фильтры дашборда. None или пустой список - не фильтровать по этому признаку."""
    mask = pd.Series(True, index=df.index)
    if room_types and "room_type" in df.columns:
        mask &= df["room_type"].isin(room_types)
    if areas and "neighbourhood_cleansed" in df.columns:
        mask &= df["neighbourhood_cleansed"].isin(areas)
    if price_range is not None:
        low, high = price_range
        mask &= df[PRED_COL].between(low, high)
    return df[mask]


def share_and_mean(df, column):
    """Доля объявлений и средняя предсказанная цена в каждой группе."""
    grouped = df.groupby(column)[PRED_COL].agg(["size", "mean"])
    grouped["share"] = grouped["size"] / grouped["size"].sum() * 100
    return grouped


def group_change(base, new, column, min_count=30):
    """Как изменилась средняя предсказанная цена в каждой группе (новая - база).

    Группы, где объявлений меньше min_count хотя бы в одной выборке, не берём: там среднее слишком шумное.
    """
    b = base.groupby(column)[PRED_COL].agg(n_base="size", mean_base="mean")
    n = new.groupby(column)[PRED_COL].agg(n_new="size", mean_new="mean")
    result = b.join(n, how="inner")
    result = result[(result["n_base"] >= min_count) & (result["n_new"] >= min_count)]
    result["change"] = result["mean_new"] - result["mean_base"]
    result["change_pct"] = result["change"] / result["mean_base"] * 100
    return result.sort_values("change")


def feature_drift(base, new, exclude=(PRED_COL, TRUE_COL, "listing_id")):
    """Среднее и доля пропусков для числовых входных признаков в двух выборках."""
    columns = [c for c in base.select_dtypes("number").columns if c in new.columns and c not in exclude]
    return pd.DataFrame({
        "mean_base": base[columns].mean(),
        "mean_new": new[columns].mean(),
        "missing_base": base[columns].isna().mean() * 100,
        "missing_new": new[columns].isna().mean() * 100,
    })
