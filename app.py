"""Дашборд для анализа предсказаний модели цены Airbnb (Streamlit).

Запуск из корня проекта:
    streamlit run app.py

Нужны csv с колонкой predicted_price. Их делает python -m src.predict и кладёт в data/predictions/,
оттуда дашборд берёт их сам. Можно загрузить и свои файлы в боковой панели.
Одна выборка - её описание, две (базовая и новая) - ещё и сравнение.
Расчёты (PSI, KS, метрики, фильтры) лежат в src/analysis.py, здесь только интерфейс и графики.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import gaussian_kde

from src.analysis import (
    PRED_COL,
    PRICE_LIMIT,
    PSI_HIGH,
    PSI_MODERATE,
    TRUE_COL,
    check_predictions,
    compare_stats,
    describe,
    drift_level,
    errors_by_group,
    feature_drift,
    filter_listings,
    group_change,
    ks_test,
    price_bucket,
    psi,
    quality_metrics,
    sample_name,
    share_and_mean,
)

PREDICTIONS_DIR = Path("data/predictions")
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
PLOTLY_CONFIG = {"displayModeBar": False}
LONDON = {"lat": 51.505, "lon": -0.12}

st.set_page_config(page_title="Анализ предсказаний цены", page_icon=":material/query_stats:", layout="wide")

# База - синий, новая выборка - оранжевый: эту пару хорошо различают и люди с дальтонизмом.
# Для тёмной темы те же цвета чуть другой яркости, чтобы читались на тёмном фоне
PALETTES = {
    "light": {
        "base": "#257de0", "new": "#f47230", "ink": "#191919", "muted": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2", "surface": "#ffffff", "connector": "#c2c2c2",
        "up": "#ec4647", "down": "#257de0",
        "sequential": ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"],
        "map_style": "carto-positron",
    },
    "dark": {
        "base": "#338ced", "new": "#e76624", "ink": "#efefef", "muted": "#9c9c9c",
        "grid": "#303030", "axis": "#474747", "surface": "#1b1f25", "connector": "#5a5f66",
        "up": "#eb6263", "down": "#338ced",
        "sequential": ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#b6d5f8"],
        "map_style": "carto-darkmatter",
    },
}
C = PALETTES["dark" if st.context.theme.type == "dark" else "light"]

DRIFT_TEXT = {
    "low": ("Распределение предсказаний почти не изменилось", st.success, ":material/check_circle:"),
    "moderate": ("Умеренный сдвиг распределения предсказаний", st.warning, ":material/warning:"),
    "high": ("Сильный сдвиг распределения предсказаний", st.error, ":material/error:"),
}


# ---------- оформление ----------

def money(x, digits=0):
    return f"£{x:,.{digits}f}".replace(",", " ")


def count(x):
    return f"{int(x):,}".replace(",", " ")


def signed(x, digits=1, suffix=""):
    x = round(float(x), digits) + 0.0  # + 0.0 убирает "-0.0"
    return f"{x:+,.{digits}f}{suffix}".replace(",", " ")


def rgba(hex_color, alpha):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def style(fig, height=340, legend=True):
    """Общий вид графиков: прозрачный фон, тонкая светлая сетка, легенда сверху слева."""
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=C["muted"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text="",
                    font=dict(color=C["ink"])),
        hoverlabel=dict(bgcolor=C["surface"], bordercolor=C["grid"], font=dict(family=FONT, size=13, color=C["ink"])),
        barcornerradius=4,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=C["axis"], ticks="", automargin=True,
                     title_font=dict(color=C["muted"], size=12), tickfont_color=C["muted"])
    fig.update_yaxes(gridcolor=C["grid"], gridwidth=1, zeroline=False, showline=False, ticks="", automargin=True,
                     title_font=dict(color=C["muted"], size=12), tickfont_color=C["muted"])
    return fig


def chart(title, fig, caption=None, key=None):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if caption:
            st.caption(caption)
        st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key)


def kpi_row(items):
    """Строка карточек с цифрами. Если окно узкое, карточки переходят на следующую строку."""
    with st.container(horizontal=True, wrap=True, gap="small"):
        for item in items:
            st.metric(**item, border=True, width="stretch")


# ---------- данные ----------

@st.cache_data(show_spinner=False)
def load_csv(source, version=None):
    # version - время изменения файла, чтобы кэш сбрасывался, если файл пересоздали
    return pd.read_csv(source)


def sidebar():
    """Боковая панель: откуда брать данные и настройки. Возвращает выборки [(имя, df), ...] и настройки."""
    loaded = []
    with st.sidebar:
        st.header("Данные")
        files = sorted(PREDICTIONS_DIR.glob("*.csv")) if PREDICTIONS_DIR.exists() else []
        sources = ["data/predictions", "Свои файлы"]
        source = st.segmented_control("Источник", sources, default=sources[0] if files else sources[1],
                                      required=True)

        if source == sources[0]:
            if not files:
                st.info("В `data/predictions` пока нет файлов. Как их сделать, написано ниже.")
            else:
                base_path = st.selectbox("Базовая выборка", files, format_func=lambda p: p.name)
                others = [None] + [p for p in files if p != base_path]
                # по умолчанию сравниваем со следующей по времени выгрузкой, если она есть
                later = [i for i, p in enumerate(others) if p is not None and p.name > base_path.name]
                new_path = st.selectbox("Новая выборка", others, index=later[0] if later else 0,
                                        format_func=lambda p: "без сравнения" if p is None else p.name)
                for path in [base_path, new_path]:
                    if path is not None:
                        loaded.append((path.name, load_csv(str(path), path.stat().st_mtime)))
        else:
            base_file = st.file_uploader("Базовая выборка", type="csv")
            new_file = st.file_uploader("Новая выборка (необязательно)", type="csv")
            for file in [base_file, new_file]:
                if file is not None:
                    loaded.append((file.name, load_csv(file)))

        st.divider()
        st.header("Настройки")
        only_below_limit = st.toggle(f"Метрики только для цен до {PRICE_LIMIT} £", value=True,
                                     help="На таких объявлениях модель обучалась, более дорогие считались выбросами")
        bins = st.slider("Столбиков в гистограмме", min_value=20, max_value=100, value=50, step=5)

        with st.expander("Как сделать csv с предсказаниями"):
            st.markdown(
                "Нужны ключи S3 в `.env` и обученная модель `models/model.pkl`:\n"
                "```bash\npython -m src.predict\n```\n"
                "Скрипт берёт `prepared/listings.csv` из S3 и кладёт по файлу на каждую дату выгрузки "
                "в `data/predictions/`. Подойдёт и любой свой csv с колонкой `predicted_price`."
            )

    samples = []
    for file_name, df in loaded:
        error = check_predictions(df)
        if error:
            st.error(f"Файл «{file_name}» не подходит: {error}.", icon=":material/error:")
            st.stop()
        name = sample_name(df, file_name)
        if samples and name == samples[0][0]:
            name += " (новая)"
        samples.append((name, df))
    return samples, only_below_limit, bins


def filters_row(samples):
    """Одна строка фильтров над всеми вкладками, применяется к обеим выборкам."""
    everything = pd.concat([df for _, df in samples], ignore_index=True)
    cols = st.columns([7, 4, 3], gap="medium", vertical_alignment="bottom")

    room_types = None
    if "room_type" in everything.columns:
        options = everything["room_type"].value_counts().index.tolist()
        room_types = cols[0].pills("Тип жилья", options, selection_mode="multi", default=options, wrap=True)
        if not room_types:
            st.warning("Выберите хотя бы один тип жилья.", icon=":material/filter_alt_off:")
            st.stop()

    areas = None
    if "neighbourhood_cleansed" in everything.columns:
        options = sorted(everything["neighbourhood_cleansed"].dropna().unique())
        areas = cols[1].multiselect("Районы", options, placeholder="Все районы")

    low, high = int(np.floor(everything[PRED_COL].min())), int(np.ceil(everything[PRED_COL].max()))
    price_range = cols[2].slider("Предсказание, £", low, high, (low, high))

    filtered = []
    for name, df in samples:
        part = filter_listings(df, room_types, areas, price_range)
        if part.empty:
            st.warning(f"После фильтров в выборке «{name}» не осталось объявлений.", icon=":material/filter_alt_off:")
            st.stop()
        filtered.append((name, part))

    if any(len(part) < len(df) for (_, part), (_, df) in zip(filtered, samples)):
        shown = ", ".join(f"{name}: {count(len(part))} из {count(len(df))}"
                          for (name, part), (_, df) in zip(filtered, samples))
        st.caption(f":material/filter_alt: Фильтры применены ко всем вкладкам. Объявлений показано: {shown}.")
    return filtered


# ---------- графики ----------

def kde_curve(values, grid):
    values = np.asarray(values, dtype=float)
    if len(values) > 5000:
        values = np.random.default_rng(0).choice(values, 5000, replace=False)
    if len(values) < 3 or np.std(values) == 0:
        return np.zeros_like(grid)
    return gaussian_kde(values)(grid)


def density_figure(series):
    """Сглаженная плотность в процентах объявлений на каждые 10 £, чтобы не мешал разный размер выборок."""
    values = pd.concat([s for _, s, _ in series])
    grid = np.linspace(values.quantile(0.001), values.quantile(0.999), 300)
    fig = go.Figure()
    for label, s, color in series:
        fig.add_scatter(x=grid, y=kde_curve(s, grid) * 10 * 100, name=label, mode="lines",
                        line=dict(color=color, width=2), fill="tozeroy", fillcolor=rgba(color, 0.10),
                        hovertemplate="<b>%{y:.2f}%</b><extra>" + label + "</extra>")
    style(fig)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickprefix="£", hoverformat=",.0f", title="предсказанная цена")
    fig.update_yaxes(ticksuffix="%", title="доля на 10 £", rangemode="tozero")
    return fig


def histogram_figure(s, bins, color):
    fig = go.Figure(go.Histogram(x=s, nbinsx=bins, marker=dict(color=color, line=dict(width=0)),
                                 hovertemplate="<b>%{y}</b> объявлений<br>£%{x}<extra></extra>"))
    median = s.median()
    fig.add_vline(x=median, line=dict(color=C["muted"], width=1.5, dash="dash"),
                  annotation_text=f"медиана {money(median)}", annotation_position="top right",
                  annotation_font_color=C["muted"])
    style(fig, legend=False)
    fig.update_layout(bargap=0.08)
    fig.update_xaxes(tickprefix="£", title="предсказанная цена")
    fig.update_yaxes(title="объявлений")
    return fig


def ecdf_figure(series, ks_stat, ks_at):
    fig = go.Figure()
    for label, s, color in series:
        x = np.sort(s.to_numpy(dtype=float))
        y = np.arange(1, len(x) + 1) / len(x) * 100
        idx = np.unique(np.linspace(0, len(x) - 1, 800).astype(int))
        fig.add_scatter(x=x[idx], y=y[idx], name=label, mode="lines", line=dict(color=color, width=2),
                        hovertemplate="<b>%{y:.1f}%</b> объявлений дешевле<extra>" + label + "</extra>")
    fig.add_vline(x=ks_at, line=dict(color=C["muted"], width=1.5, dash="dash"),
                  annotation_text=f"KS {ks_stat:.3f}", annotation_position="bottom right",
                  annotation_font_color=C["muted"])
    style(fig)
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(tickprefix="£", hoverformat=",.0f", title="предсказанная цена")
    fig.update_yaxes(ticksuffix="%", range=[0, 102], title="доля объявлений")
    return fig


def quantile_figure(base, new, labels):
    """Гантели: каждый квантиль в базе и в новой выборке, серая линия между ними."""
    rows = ["5%", "25%", "медиана", "75%", "95%"]
    b, n = describe(base)[rows], describe(new)[rows]
    fig = go.Figure()
    xs, ys = [], []
    for row in rows:
        xs += [b[row], n[row], None]
        ys += [row, row, None]
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=C["connector"], width=2), hoverinfo="skip",
                    showlegend=False)
    for values, label, color in [(b, labels[0], C["base"]), (n, labels[1], C["new"])]:
        fig.add_scatter(x=values.values, y=rows, mode="markers", name=label,
                        marker=dict(size=12, color=color, line=dict(color=C["surface"], width=2)),
                        hovertemplate="<b>£%{x:,.0f}</b> %{y}<extra>" + label + "</extra>")
    # справа от каждой гантели - на сколько сдвинулся квантиль, точки часто почти совпадают
    fig.add_scatter(x=np.maximum(b.values, n.values), y=rows, mode="text", showlegend=False, hoverinfo="skip",
                    text=[f"  {signed(n[r] - b[r])} £" for r in rows], textposition="middle right",
                    textfont=dict(color=C["ink"], size=12))
    style(fig, height=300)
    fig.update_xaxes(tickprefix="£", showgrid=True, gridcolor=C["grid"], showline=False, rangemode="tozero",
                     range=[0, max(b.max(), n.max()) * 1.15])
    fig.update_yaxes(type="category", showgrid=False, categoryorder="array", categoryarray=rows[::-1])
    return fig


def grouped_bars(data, value, labels_colors, title_x, prefix="", suffix="", height=300, digits=0):
    """Горизонтальные столбики по группам: по столбику на каждую выборку."""
    fig = go.Figure()
    for label, color in labels_colors:
        part = data[data["выборка"] == label]
        fig.add_bar(y=part["group"], x=part[value], name=label, orientation="h", marker_color=color,
                    texttemplate=f"{prefix}%{{x:,.{digits}f}}{suffix}", textposition="outside", cliponaxis=False,
                    textfont=dict(color=C["ink"], size=11),
                    hovertemplate=f"<b>{prefix}%{{x:,.1f}}{suffix}</b> %{{y}}<extra>{label}</extra>")
    style(fig, height=height, legend=len(labels_colors) > 1)
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08, uniformtext=dict(minsize=10, mode="show"))
    # запас справа под подписи на концах столбиков
    fig.update_xaxes(tickprefix=prefix, ticksuffix=suffix, showgrid=True, gridcolor=C["grid"], showline=False,
                     title=title_x, range=[0, data[value].max() * 1.15])
    fig.update_yaxes(showgrid=False, autorange="reversed", title="", ticklabelstandoff=6)
    return fig


def change_figure(changes):
    """Расходящиеся столбики: насколько в новой выборке дороже (вправо) или дешевле (влево)."""
    colors = np.where(changes["change"] >= 0, C["up"], C["down"])
    # подписываю только крайние значения, остальное в подсказке и таблице
    text = [""] * len(changes)
    if len(changes):
        text[0] = signed(changes["change"].iloc[0], 1, " £")
        text[-1] = signed(changes["change"].iloc[-1], 1, " £")
    fig = go.Figure(go.Bar(
        y=changes.index, x=changes["change"], orientation="h", marker_color=colors, text=text,
        textposition="outside", textfont=dict(color=C["ink"]), cliponaxis=False,
        customdata=np.stack([changes["mean_base"], changes["mean_new"], changes["change_pct"]], axis=1),
        hovertemplate=("<b>%{x:+.1f} £</b> (%{customdata[2]:+.1f}%)<br>%{y}<br>"
                       "база £%{customdata[0]:.0f} → новая £%{customdata[1]:.0f}<extra></extra>"),
    ))
    style(fig, height=max(260, 22 * len(changes) + 60), legend=False)
    fig.update_layout(bargap=0.3)
    # запас по краям, чтобы подписи крайних значений не налезали на названия районов
    reach = max(abs(changes["change"].min()), abs(changes["change"].max()), 1) * 1.3
    fig.update_xaxes(ticksuffix=" £", showgrid=True, gridcolor=C["grid"], showline=False, zeroline=True,
                     zerolinecolor=C["axis"], zerolinewidth=1, title="изменение средней предсказанной цены",
                     range=[-reach, reach])
    fig.update_yaxes(showgrid=False, title="", ticklabelstandoff=6)
    return fig


def map_figure(df, color_range):
    df = df.dropna(subset=["latitude", "longitude"]).sort_values(PRED_COL)
    empty = pd.Series("", index=df.index)
    info = np.stack([df[PRED_COL], df.get("neighbourhood_cleansed", empty), df.get("room_type", empty)], axis=1)
    fig = go.Figure(go.Scattermap(
        lat=df["latitude"], lon=df["longitude"], mode="markers", customdata=info,
        marker=dict(size=6, opacity=0.75, color=df[PRED_COL], colorscale=C["sequential"],
                    cmin=color_range[0], cmax=color_range[1],
                    colorbar=dict(thickness=10, len=0.6, tickprefix="£", outlinewidth=0,
                                  tickfont=dict(color=C["muted"]))),
        hovertemplate="<b>£%{customdata[0]:,.0f}</b><br>%{customdata[1]}<br>%{customdata[2]}<extra></extra>",
    ))
    style(fig, height=520, legend=False)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), map=dict(style=C["map_style"], center=LONDON, zoom=9.6))
    return fig


def scatter_figure(df, color):
    data = df.dropna(subset=[TRUE_COL])
    if len(data) > 4000:
        data = data.sample(4000, random_state=0)
    fig = go.Figure(go.Scattergl(
        x=data[TRUE_COL], y=data[PRED_COL], mode="markers",
        marker=dict(size=6, color=color, opacity=0.45, line=dict(width=0)),
        hovertemplate="<b>£%{y:,.0f}</b> предсказание<br>£%{x:,.0f} реальная цена<extra></extra>",
    ))
    fig.add_scatter(x=[0, PRICE_LIMIT], y=[0, PRICE_LIMIT], mode="lines", hoverinfo="skip",
                    line=dict(color=C["muted"], width=1.5, dash="dash"))
    fig.add_annotation(x=PRICE_LIMIT * 0.97, y=PRICE_LIMIT * 0.97, text="идеальный прогноз", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(color=C["muted"]))
    style(fig, height=420, legend=False)
    fig.update_xaxes(range=[0, PRICE_LIMIT], tickprefix="£", title="реальная цена")
    fig.update_yaxes(range=[0, PRICE_LIMIT], tickprefix="£", title="предсказание")
    return fig


# ---------- вкладки ----------

def overview_tab(samples, labels, colors, bins):
    base_name, base = samples[0]
    b = base[PRED_COL]

    if len(samples) == 1:
        kpi_row([
            dict(label="Объявлений", value=count(len(base))),
            dict(label="Средняя цена", value=money(b.mean(), 1), help="Среднее предсказание модели"),
            dict(label="Медиана", value=money(b.median(), 1)),
            dict(label="Ст. отклонение", value=money(b.std(), 1)),
        ])

        left, right = st.columns([3, 2])
        with left:
            chart("Распределение предсказанной цены", histogram_figure(b, bins, colors[0]), key="hist")
        with right, st.container(border=True):
            st.markdown("**Статистики предсказаний**")
            table = describe(b).drop("объектов").rename(base_name).to_frame()
            st.dataframe(table, column_config={base_name: st.column_config.NumberColumn(format="£%.1f")})
        return

    new_name, new = samples[1]
    n = new[PRED_COL]
    psi_value = psi(b, n)
    ks_stat, ks_p, ks_at = ks_test(b, n)

    kpi_row([
        dict(label="Объявлений", value=count(len(new)), delta=signed(len(new) - len(base), 0),
             delta_description="к базе", delta_color="off"),
        dict(label="Средняя цена", value=money(n.mean(), 1), delta=f"{signed(n.mean() - b.mean())} £",
             delta_description=f"{signed((n.mean() / b.mean() - 1) * 100)}%", delta_color="off",
             help="Среднее предсказание модели"),
        dict(label="Медиана", value=money(n.median(), 1), delta=f"{signed(n.median() - b.median())} £",
             delta_description=f"{signed((n.median() / b.median() - 1) * 100)}%", delta_color="off"),
        dict(label="PSI", value=f"{psi_value:.3f}", delta=f"KS {ks_stat:.3f}", delta_color="off", delta_arrow="off",
             help=f"Population Stability Index по 10 корзинам. Меньше {PSI_MODERATE} - сдвига почти нет, "
                  f"{PSI_MODERATE}-{PSI_HIGH} - умеренный, больше {PSI_HIGH} - сильный"),
    ])

    title, show, icon = DRIFT_TEXT[drift_level(psi_value)]
    show(f"**{title}.** PSI = {psi_value:.3f} (пороги {PSI_MODERATE} и {PSI_HIGH}), KS = {ks_stat:.3f}, "
         f"p-value = {ks_p:.2g}. Значения выше - для новой выборки ({new_name}), под ними разница с базой "
         f"({base_name}).", icon=icon)

    series = [(labels[0], b, colors[0]), (labels[1], n, colors[1])]
    left, right = st.columns(2)
    with left:
        chart("Распределение предсказаний", density_figure(series), key="density",
              caption="Сглаженная плотность (KDE). По вертикали доля объявлений на каждые 10 £, "
                      "поэтому разный размер выборок не мешает сравнению.")
    with right:
        chart("Накопленное распределение (ECDF)", ecdf_figure(series, ks_stat, ks_at), key="ecdf",
              caption="Доля объявлений с предсказанием не дороже цены на оси. "
                      "Пунктир - там, где линии расходятся сильнее всего (статистика KS).")

    left, right = st.columns(2)
    with left:
        chart("Квантили предсказаний: база и новая", quantile_figure(b, n, labels), key="quantiles",
              caption="Если точки одного квантиля далеко друг от друга, эта часть распределения сдвинулась.")
    with right, st.container(border=True):
        st.markdown("**Статистики предсказаний**")
        stats = compare_stats(base, new, base_name, new_name)
        # число объявлений уже есть в карточке сверху
        shown = stats.drop(index="объектов").round(1) + 0.0
        st.dataframe(shown, column_config={
            base_name: st.column_config.NumberColumn(format="£%.1f"),
            new_name: st.column_config.NumberColumn(format="£%.1f"),
            "разница": st.column_config.NumberColumn(format="%+.1f £"),
            "разница, %": st.column_config.NumberColumn(format="%+.1f%%"),
        })
        st.download_button("Скачать таблицу", stats.to_csv().encode(), "prediction_stats.csv", "text/csv",
                           icon=":material/download:")


def segments_tab(samples, labels, colors):
    names = [name for name, _ in samples]
    has = {col: all(col in df.columns for _, df in samples)
           for col in ["room_type", "neighbourhood_cleansed", "latitude", "longitude"]}

    if has["room_type"]:
        rows = []
        for (name, df), label in zip(samples, labels):
            part = share_and_mean(df, "room_type").reset_index().rename(columns={"room_type": "group"})
            rows.append(part.assign(выборка=label))
        by_type = pd.concat(rows, ignore_index=True)
        order = samples[0][1]["room_type"].value_counts().index
        by_type["group"] = pd.Categorical(by_type["group"], categories=order, ordered=True)
        by_type = by_type.sort_values("group")
        labels_colors = list(zip(labels, colors))

        left, right = st.columns(2)
        with left:
            chart("Доля объявлений по типу жилья",
                  grouped_bars(by_type, "share", labels_colors, "доля объявлений", suffix="%", digits=1), key="type_share")
        with right:
            chart("Средняя предсказанная цена по типу жилья",
                  grouped_bars(by_type, "mean", labels_colors, "средняя предсказанная цена", prefix="£"),
                  key="type_mean")

    if has["neighbourhood_cleansed"]:
        if len(samples) == 2:
            changes = group_change(samples[0][1], samples[1][1], "neighbourhood_cleansed", min_count=30)
            if changes.empty:
                st.info("Для сравнения по районам слишком мало объявлений (нужно хотя бы 30 в районе в каждой выборке).")
            else:
                chart("Как изменилась средняя предсказанная цена по районам", change_figure(changes), key="areas",
                      caption=f"Новая выборка ({names[1]}) минус база ({names[0]}). Красный - модель предсказывает "
                              "дороже, синий - дешевле. Только районы, где в каждой выборке хотя бы 30 объявлений.")
        else:
            by_area = share_and_mean(samples[0][1], "neighbourhood_cleansed")
            by_area = by_area[by_area["size"] >= 30].sort_values("mean", ascending=False)
            data = by_area.reset_index().rename(columns={"neighbourhood_cleansed": "group"}).assign(выборка=labels[0])
            chart("Средняя предсказанная цена по районам",
                  grouped_bars(data, "mean", [(labels[0], colors[0])], "средняя предсказанная цена", prefix="£",
                               height=max(260, 22 * len(data) + 60)),
                  key="areas_single", caption="Районы, где хотя бы 30 объявлений.")

    if len(samples) == 2:
        drift = feature_drift(samples[0][1], samples[1][1])
        if not drift.empty:
            with st.container(border=True):
                st.markdown("**Что поменялось во входных признаках**")
                st.caption("Сдвиг в признаках может испортить предсказания, даже если их распределение выглядит так же. "
                           "Пропуски модель заполняет медианой из train.")
                drift["missing_change"] = drift["missing_new"] - drift["missing_base"]
                drift = drift.round(2) + 0.0
                st.dataframe(drift, column_config={
                    "mean_base": st.column_config.NumberColumn(f"среднее, {names[0]}", format="%.2f"),
                    "mean_new": st.column_config.NumberColumn(f"среднее, {names[1]}", format="%.2f"),
                    "missing_base": st.column_config.NumberColumn(f"пропусков, {names[0]}", format="%.1f%%"),
                    "missing_new": st.column_config.NumberColumn(f"пропусков, {names[1]}", format="%.1f%%"),
                    "missing_change": st.column_config.NumberColumn("изменение пропусков", format="%+.1f п.п."),
                })

    if has["latitude"] and has["longitude"]:
        with st.container(border=True):
            st.markdown("**Карта предсказаний**")
            choice = 0
            if len(samples) == 2:
                choice = st.segmented_control("Выборка на карте", [0, 1], format_func=lambda i: labels[i],
                                              default=1, required=True, label_visibility="collapsed")
            everything = pd.concat([df[PRED_COL] for _, df in samples])
            # одна шкала цвета для обеих выборок, чтобы карты можно было сравнивать
            color_range = (float(everything.quantile(0.05)), float(everything.quantile(0.95)))
            st.caption("Цвет - предсказанная цена, шкала общая для обеих выборок (5-95 перцентиль). "
                       "Колесо мыши - приблизить, наведение - подробности.")
            st.plotly_chart(map_figure(samples[choice][1], color_range), theme=None,
                            config={"displayModeBar": False, "scrollZoom": True}, key="map")

    if not any(has.values()):
        st.info("В файлах нет колонок `room_type`, `neighbourhood_cleansed` и координат, разбивать не по чему.")


def quality_tab(samples, labels, colors, only_below_limit):
    metrics = [quality_metrics(df, only_below_limit) for _, df in samples]
    if all(m is None for m in metrics):
        st.info("В файлах нет настоящей цены (колонка `price`), поэтому метрики качества посчитать нельзя. "
                "Сравнивать можно только распределения предсказаний на вкладке «Обзор».", icon=":material/info:")
        return

    scope = f"по объявлениям с ценой до {PRICE_LIMIT} £" if only_below_limit else "по всем объявлениям"
    st.caption(f"Метрики считаются {scope}, это можно поменять в боковой панели. "
               "На базовой выборке метрики могут быть завышены, если на этих объявлениях модель обучалась.")

    current = metrics[-1] if metrics[-1] is not None else metrics[0]
    previous = metrics[0] if len(metrics) == 2 and metrics[-1] is not None else None

    def delta(key, digits=1, suffix=""):
        if previous is None:
            return {}
        return dict(delta=signed(current[key] - previous[key], digits, suffix), delta_description="к базе")

    # для MAE и RMSE рост - это плохо, поэтому inverse (красный при росте)
    kpi_row([
        dict(label="MAE", value=money(current["MAE"], 1), **delta("MAE", suffix=" £"), delta_color="inverse",
             help="Средняя абсолютная ошибка в фунтах"),
        dict(label="RMSE", value=money(current["RMSE"], 1), **delta("RMSE", suffix=" £"), delta_color="inverse",
             help="Сильнее штрафует большие ошибки"),
        dict(label="R2", value=f"{current['R2']:.3f}", **delta("R2", digits=3)),
        dict(label="Медиана цены", value=money(current["медиана цены"], 1), **delta("медиана цены", suffix=" £"),
             delta_color="off",
             help=f"Медиана реальной цены. Медиана предсказания: {money(current['медиана предсказания'], 1)}"),
    ])

    if previous is not None and current["MAE"] > previous["MAE"] * 1.05:
        growth = (current["MAE"] / previous["MAE"] - 1) * 100
        st.warning(f"**Ошибка на новой выборке выросла на {growth:.0f}%.** Медиана реальной цены изменилась на "
                   f"{signed(current['медиана цены'] - previous['медиана цены'])} £, а медиана предсказания на "
                   f"{signed(current['медиана предсказания'] - previous['медиана предсказания'])} £.",
                   icon=":material/trending_up:")

    with_price = [(name, df, label, color) for (name, df), label, color, m in zip(samples, labels, colors, metrics)
                  if m is not None]
    labels_colors = [(label, color) for _, _, label, color in with_price]

    def errors_table(column, make_group=None):
        rows = []
        for _, df, label, _ in with_price:
            data = df.assign(group=make_group(df)) if make_group else df.rename(columns={column: "group"})
            part = errors_by_group(data, "group", only_below_limit)
            if part is not None:
                rows.append(part.reset_index().assign(выборка=label))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    left, right = st.columns(2)
    with left:
        by_bucket = errors_table(TRUE_COL, make_group=lambda df: price_bucket(df[TRUE_COL]))
        if not by_bucket.empty:
            chart("Ошибка в зависимости от реальной цены",
                  grouped_bars(by_bucket.astype({"group": str}), "mae", labels_colors, "MAE", prefix="£"),
                  key="mae_bucket",
                  caption="Чем дороже жильё, тем больше ошибка: на дорогих объявлениях модель обычно занижает цену.")
    with right:
        if all("room_type" in df.columns for _, df, _, _ in with_price):
            by_type = errors_table("room_type")
            # тот же порядок типов, что и на вкладке "Сегменты": от самого частого
            order = samples[0][1]["room_type"].value_counts().index
            by_type["group"] = pd.Categorical(by_type["group"], categories=order, ordered=True)
            by_type = by_type.sort_values("group")
            chart("Ошибка по типу жилья", grouped_bars(by_type, "mae", labels_colors, "MAE", prefix="£"),
                  key="mae_type")

    with st.container(border=True):
        st.markdown("**Реальная цена и предсказание**")
        choice = 0
        if len(with_price) == 2:
            choice = st.segmented_control("Выборка", [0, 1], format_func=lambda i: with_price[i][2], default=1,
                                          required=True, label_visibility="collapsed", key="scatter_choice")
        st.caption(f"Каждая точка - объявление (не больше 4000 случайных), показаны цены до {PRICE_LIMIT} £. "
                   "Точки ниже пунктира - модель занижает цену.")
        _, df, _, color = with_price[choice]
        st.plotly_chart(scatter_figure(df, color), theme=None, config=PLOTLY_CONFIG, key="scatter")


def data_tab(samples, labels):
    choice = 0
    if len(samples) == 2:
        choice = st.segmented_control("Таблица", [0, 1], format_func=lambda i: labels[i], default=0, required=True,
                                      key="table_choice")
    name, df = samples[choice]
    # предсказание, цену и ошибку ставлю в начало, остальные колонки как в файле
    if TRUE_COL in df.columns:
        df = df.assign(error=df[PRED_COL] - df[TRUE_COL])
    first = [c for c in ["listing_id", PRED_COL, TRUE_COL, "error"] if c in df.columns]
    df = df[first + [c for c in df.columns if c not in first]]
    st.caption("Колонки можно сортировать кликом по заголовку, например по ошибке.")
    st.dataframe(df, height=440, hide_index=True, column_config={
        PRED_COL: st.column_config.NumberColumn("предсказание", format="£%.0f"),
        TRUE_COL: st.column_config.NumberColumn("реальная цена", format="£%.0f"),
        "error": st.column_config.NumberColumn("ошибка", format="%+.0f £",
                                               help="Предсказание минус реальная цена"),
        "latitude": st.column_config.NumberColumn(format="%.4f"),
        "longitude": st.column_config.NumberColumn(format="%.4f"),
        "listing_id": st.column_config.TextColumn("id"),
    })
    st.download_button(f"Скачать {count(len(df))} строк (с учётом фильтров)", df.to_csv(index=False).encode(),
                       f"predictions_{name}_filtered.csv", "text/csv", icon=":material/download:")


# ---------- страница ----------

st.title("Цены Airbnb в Лондоне: анализ предсказаний")
st.caption("Модель из ДЗ1 (HistGradientBoosting в sklearn Pipeline) предсказывает цену за ночь. "
           "Здесь видно, что она предсказывает на базовой и новой выборке и насколько сдвинулось распределение.")

samples, only_below_limit, bins = sidebar()

if not samples:
    st.info("Выберите или загрузите хотя бы базовую выборку в боковой панели.", icon=":material/arrow_back:")
    st.stop()

labels = [f"база · {samples[0][0]}"] + ([f"новая · {samples[1][0]}"] if len(samples) == 2 else [])
colors = [C["base"], C["new"]][:len(samples)]

badges = [f":blue-badge[:material/database: База: {samples[0][0]} · {count(len(samples[0][1]))} объявлений]"]
if len(samples) == 2:
    badges.append(f":orange-badge[:material/database: Новая: {samples[1][0]} · {count(len(samples[1][1]))} объявлений]")
else:
    badges.append(":gray-badge[:material/info: Новая выборка не выбрана, сравнения нет]")
st.markdown(" ".join(badges))

filtered = filters_row(samples)

tabs = st.tabs([":material/insights: Обзор", ":material/category: Сегменты", ":material/fact_check: Качество модели",
                ":material/table_view: Данные"])
with tabs[0]:
    overview_tab(filtered, labels, colors, bins)
with tabs[1]:
    segments_tab(filtered, labels, colors)
with tabs[2]:
    quality_tab(filtered, labels, colors, only_below_limit)
with tabs[3]:
    data_tab(filtered, labels)
