"""Streamlit приложение для анализа предсказаний модели цены Airbnb.

Запуск из корня проекта:
    streamlit run app.py

На вход csv с колонкой predicted_price, такие файлы делает python -m src.predict.
Можно загрузить одну выборку или две (базовую и новую), тогда появится вкладка со сравнением.
Если в файлах есть настоящая цена (колонка price), дополнительно считаются метрики качества.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.stats import ks_2samp

PRED_COL = "predicted_price"
TRUE_COL = "price"
# как при обучении: объявления дороже считаем выбросами
PRICE_LIMIT = 1000

st.set_page_config(page_title="Анализ предсказаний цены", layout="wide")


@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def sample_name(df, file_name):
    # если в файле одна дата выгрузки, подписываю выборку ей, иначе именем файла
    if "snapshot_date" in df.columns and df["snapshot_date"].nunique() == 1:
        return str(df["snapshot_date"].iloc[0])
    return file_name.removesuffix(".csv")


def check_columns(df, name):
    if PRED_COL not in df.columns:
        st.error(f"В файле «{name}» нет колонки `{PRED_COL}`. Её добавляет `python -m src.predict`.")
        st.stop()
    if not pd.api.types.is_numeric_dtype(df[PRED_COL]):
        st.error(f"В файле «{name}» колонка `{PRED_COL}` не числовая.")
        st.stop()


def describe(s):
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


def quality_metrics(df, only_below_limit):
    """MAE, RMSE и R2, если в таблице есть настоящая цена. Иначе None."""
    if TRUE_COL not in df.columns:
        return None
    data = df[df[TRUE_COL] <= PRICE_LIMIT] if only_below_limit else df
    y, pred = data[TRUE_COL], data[PRED_COL]
    return {
        "объектов": len(data),
        "MAE": np.mean(np.abs(y - pred)),
        "RMSE": np.sqrt(np.mean((y - pred) ** 2)),
        "R2": 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2),
        "медиана цены": y.median(),
        "медиана предсказания": pred.median(),
    }


def psi(base, new, bins=10):
    """Population Stability Index: границы корзин по квантилям базовой выборки."""
    edges = np.unique(np.quantile(base, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    base_share = np.histogram(base, edges)[0] / len(base)
    new_share = np.histogram(new, edges)[0] / len(new)
    # чтобы не было log(0), если корзина пустая
    base_share = np.clip(base_share, 1e-4, None)
    new_share = np.clip(new_share, 1e-4, None)
    return float(np.sum((new_share - base_share) * np.log(new_share / base_share)))


def fmt(x):
    return f"{x:,.1f}".replace(",", " ")


def legend_below(fig):
    # легенда под графиком, иначе на узком экране она сжимает сам график
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0, title_text=""))
    return fig


def show_sample(df, name, bins, only_below_limit):
    pred = df[PRED_COL]

    cols = st.columns(4)
    cols[0].metric("Объектов", f"{len(df):,}".replace(",", " "))
    cols[1].metric("Средняя цена, £", fmt(pred.mean()))
    cols[2].metric("Медиана, £", fmt(pred.median()))
    cols[3].metric("Ст. отклонение, £", fmt(pred.std()))

    left, right = st.columns(2)
    fig = px.histogram(df, x=PRED_COL, nbins=bins, title="Распределение предсказанной цены")
    fig.add_vline(x=pred.median(), line_dash="dash", line_color="red", annotation_text="медиана")
    fig.update_layout(xaxis_title="предсказанная цена, £", yaxis_title="объявлений", bargap=0.05)
    left.plotly_chart(fig, key=f"hist_{name}")

    if "room_type" in df.columns:
        fig = px.box(df, x="room_type", y=PRED_COL, color="room_type", points=False,
                     title="Предсказанная цена по типу жилья")
        fig.update_layout(xaxis_title="", yaxis_title="предсказанная цена, £", showlegend=False)
        right.plotly_chart(fig, key=f"box_{name}")
    else:
        right.dataframe(describe(pred).round(2).rename("значение"))

    left, right = st.columns(2)
    if "neighbourhood_cleansed" in df.columns:
        by_area = (df.groupby("neighbourhood_cleansed")[PRED_COL]
                   .agg(["mean", "size"]).sort_values("size", ascending=False).head(15)
                   .sort_values("mean"))
        fig = px.bar(by_area, x="mean", y=by_area.index, orientation="h",
                     title="Средняя предсказанная цена в 15 самых больших районах")
        fig.update_layout(xaxis_title="средняя предсказанная цена, £", yaxis_title="")
        left.plotly_chart(fig, key=f"areas_{name}")

    with right:
        st.markdown("**Статистики предсказаний**")
        st.dataframe(describe(pred).round(2).rename("значение"))

    metrics = quality_metrics(df, only_below_limit)
    if metrics is not None:
        with st.expander("Качество модели на этой выборке (в файле есть настоящая цена)"):
            cols = st.columns(3)
            cols[0].metric("MAE, £", fmt(metrics["MAE"]))
            cols[1].metric("RMSE, £", fmt(metrics["RMSE"]))
            cols[2].metric("R2", f"{metrics['R2']:.3f}")
            st.caption(f"Посчитано по {metrics['объектов']} объявлениям"
                       + (f" с ценой до {PRICE_LIMIT} £." if only_below_limit else "."))
            points = df.sample(min(len(df), 3000), random_state=0)
            fig = px.scatter(points, x=TRUE_COL, y=PRED_COL, opacity=0.4,
                             title="Реальная и предсказанная цена (до 3000 случайных объявлений)")
            fig.add_shape(type="line", x0=0, y0=0, x1=PRICE_LIMIT, y1=PRICE_LIMIT, line=dict(color="red", dash="dash"))
            fig.update_layout(xaxis_title="реальная цена, £", yaxis_title="предсказанная цена, £",
                              xaxis_range=[0, PRICE_LIMIT], yaxis_range=[0, PRICE_LIMIT])
            st.plotly_chart(fig, key=f"scatter_{name}")


def show_comparison(base, new, base_name, new_name, bins, only_below_limit):
    base_pred, new_pred = base[PRED_COL], new[PRED_COL]

    st.subheader("Основные показатели")
    cols = st.columns(4)
    cols[0].metric("Объектов", f"{len(new):,}".replace(",", " "), delta=f"{len(new) - len(base):+d}",
                   delta_color="off")
    for col, (label, func) in zip(cols[1:], [("Средняя цена, £", np.mean), ("Медиана, £", np.median),
                                             ("90-й перцентиль, £", lambda s: np.quantile(s, 0.9))]):
        value, base_value = func(new_pred), func(base_pred)
        col.metric(label, fmt(value), delta=f"{value - base_value:+.1f} ({(value / base_value - 1) * 100:+.1f}%)",
                   delta_color="off")
    st.caption(f"Значения для новой выборки ({new_name}), под ними разница с базовой ({base_name}).")

    base_label, new_label = f"база: {base_name}", f"новая: {new_name}"
    both = pd.concat([base.assign(выборка=base_label), new.assign(выборка=new_label)], ignore_index=True)
    # свои цвета, иначе у streamlit темы получаются два похожих оттенка синего
    colors = {base_label: "#1f77b4", new_label: "#ff7f0e"}

    left, right = st.columns(2)
    fig = px.histogram(both, x=PRED_COL, color="выборка", color_discrete_map=colors, nbins=bins, barmode="overlay",
                       histnorm="probability density", opacity=0.55, title="Распределение предсказаний")
    fig.update_layout(xaxis_title="предсказанная цена, £", yaxis_title="плотность")
    left.plotly_chart(legend_below(fig), key="cmp_hist")

    fig = px.ecdf(both, x=PRED_COL, color="выборка", color_discrete_map=colors, title="Накопленное распределение (ECDF)")
    fig.update_layout(xaxis_title="предсказанная цена, £", yaxis_title="доля объявлений")
    right.plotly_chart(legend_below(fig), key="cmp_ecdf")
    st.caption("Слева плотность, а не количество, чтобы не мешал разный размер выборок. Справа для каждой цены "
               "доля объявлений, у которых предсказание не больше неё. Если линии совпадают, распределения одинаковые.")

    st.subheader("Насколько изменилось распределение")
    ks = ks_2samp(base_pred, new_pred)
    psi_value = psi(base_pred, new_pred)
    cols = st.columns(3)
    cols[0].metric("KS статистика", f"{ks.statistic:.3f}",
                   help="Максимальное расстояние между двумя ECDF на графике выше, от 0 до 1")
    cols[1].metric("p-value KS теста", f"{ks.pvalue:.3g}")
    cols[2].metric("PSI", f"{psi_value:.4f}",
                   help="Population Stability Index по 10 корзинам, границы по квантилям базовой выборки")

    if psi_value < 0.1:
        st.success(f"PSI = {psi_value:.3f} < 0.1: распределение предсказаний почти не изменилось.")
    elif psi_value < 0.25:
        st.warning(f"PSI = {psi_value:.3f}: умеренный сдвиг (0.1-0.25), стоит посмотреть, что поменялось в данных.")
    else:
        st.error(f"PSI = {psi_value:.3f} > 0.25: сильный сдвиг распределения предсказаний.")
    st.caption("KS тест на нескольких тысячах объектов замечает даже очень маленькие различия, поэтому "
               "маленький p-value сам по себе ещё не значит, что сдвиг большой. Пороги для PSI (0.1 и 0.25) "
               "общепринятые, но условные.")

    stats = pd.DataFrame({base_name: describe(base_pred), new_name: describe(new_pred)})
    stats["разница"] = stats[new_name] - stats[base_name]
    stats["разница, %"] = (stats["разница"] / stats[base_name] * 100)
    st.dataframe(stats.round(2))

    if "room_type" in base.columns and "room_type" in new.columns:
        st.subheader("По типу жилья")
        by_type = (both.groupby(["выборка", "room_type"])[PRED_COL]
                   .agg(["size", "mean"]).reset_index())
        by_type["доля, %"] = by_type["size"] / by_type.groupby("выборка")["size"].transform("sum") * 100
        left, right = st.columns(2)
        fig = px.bar(by_type, x="room_type", y="доля, %", color="выборка", color_discrete_map=colors, barmode="group",
                     title="Доля объявлений каждого типа")
        fig.update_layout(xaxis_title="")
        left.plotly_chart(legend_below(fig), key="cmp_type_share")
        fig = px.bar(by_type, x="room_type", y="mean", color="выборка", color_discrete_map=colors, barmode="group",
                     title="Средняя предсказанная цена")
        fig.update_layout(xaxis_title="", yaxis_title="средняя предсказанная цена, £")
        right.plotly_chart(legend_below(fig), key="cmp_type_mean")

    numeric = [c for c in base.select_dtypes("number").columns
               if c in new.columns and c not in (PRED_COL, TRUE_COL, "listing_id")]
    if numeric:
        with st.expander("Что поменялось во входных признаках"):
            features = pd.DataFrame({
                f"среднее, {base_name}": base[numeric].mean(),
                f"среднее, {new_name}": new[numeric].mean(),
                f"пропусков, {base_name}, %": base[numeric].isna().mean() * 100,
                f"пропусков, {new_name}, %": new[numeric].isna().mean() * 100,
            })
            st.dataframe(features.round(3))

    base_metrics = quality_metrics(base, only_below_limit)
    new_metrics = quality_metrics(new, only_below_limit)
    if base_metrics is not None and new_metrics is not None:
        st.subheader("Качество на обеих выборках")
        st.dataframe(pd.DataFrame({base_name: base_metrics, new_name: new_metrics}).round(3))
        st.caption("Метрики можно посчитать, потому что в файлах есть настоящая цена. Если её нет, "
                   "сравнивать можно только распределения предсказаний (всё, что выше).")


st.title("Анализ предсказаний цены жилья Airbnb в Лондоне")
st.write("Загрузите csv с предсказаниями модели (колонка `predicted_price`). Одна выборка - её описание, "
         "две выборки - ещё и сравнение базовой и новой.")

with st.sidebar:
    st.header("Данные")
    base_file = st.file_uploader("Базовая выборка (csv)", type="csv",
                                 help="Например data/predictions/predictions_2026-03-21.csv")
    new_file = st.file_uploader("Новая выборка (csv)", type="csv",
                                help="Например data/predictions/predictions_2026-06-19.csv")
    st.header("Настройки")
    bins = st.slider("Столбиков в гистограммах", min_value=10, max_value=100, value=50, step=5)
    only_below_limit = st.checkbox(f"Метрики качества только по ценам до {PRICE_LIMIT} £", value=True,
                                   help="На таких объявлениях модель обучалась, остальные считались выбросами")

if base_file is None:
    st.info("Слева загрузите хотя бы базовую выборку.")
    st.markdown(
        "Файлы с предсказаниями делает скрипт `src/predict.py` (нужны ключи S3 в `.env` и `models/model.pkl`):\n\n"
        "```bash\npython -m src.predict\n```\n\n"
        "Он берёт `prepared/listings.csv` из S3 и сохраняет по файлу на каждую дату выгрузки в `data/predictions/`. "
        "Можно взять март как базовую выборку (на этих данных модель обучалась), а июнь или сентябрь как новую."
    )
    st.stop()

base_df = load_csv(base_file)
check_columns(base_df, base_file.name)
base_name = sample_name(base_df, base_file.name)

if new_file is None:
    st.header(f"Выборка: {base_name}")
    show_sample(base_df, base_name, bins, only_below_limit)
    st.info("Чтобы сравнить с другой выборкой, загрузите слева новую выборку.")
else:
    new_df = load_csv(new_file)
    check_columns(new_df, new_file.name)
    new_name = sample_name(new_df, new_file.name)
    if new_name == base_name:
        new_name += " (новая)"

    tab_cmp, tab_base, tab_new = st.tabs(["Сравнение", f"База: {base_name}", f"Новая: {new_name}"])
    with tab_cmp:
        show_comparison(base_df, new_df, base_name, new_name, bins, only_below_limit)
    with tab_base:
        show_sample(base_df, "base", bins, only_below_limit)
    with tab_new:
        show_sample(new_df, "new", bins, only_below_limit)
