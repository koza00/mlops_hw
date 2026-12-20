from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
BASELINE_PATH = ROOT / "examples" / "predictions_baseline.csv"
NEW_PATH = ROOT / "examples" / "predictions_new.csv"
PRICE_COLUMN = "predicted_price"


def read_predictions(uploaded, default_path: Path) -> pd.DataFrame:
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
    else:
        frame = pd.read_csv(default_path)
    if PRICE_COLUMN not in frame.columns:
        raise ValueError("В CSV нет колонки predicted_price")
    frame = frame.copy()
    frame[PRICE_COLUMN] = pd.to_numeric(frame[PRICE_COLUMN], errors="coerce")
    return frame.dropna(subset=[PRICE_COLUMN])


def prediction_stats(frame: pd.DataFrame) -> pd.Series:
    values = frame[PRICE_COLUMN]
    return pd.Series(
        {
            "n": int(len(values)),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
    )


def histogram(frame: pd.DataFrame, title: str):
    return (
        alt.Chart(frame, title=title)
        .mark_bar()
        .encode(
            x=alt.X(f"{PRICE_COLUMN}:Q", bin=alt.Bin(maxbins=20), title="цена"),
            y=alt.Y("count()", title="число объектов"),
        )
        .properties(height=280)
    )


def comparison_chart(baseline: pd.DataFrame, current: pd.DataFrame):
    combined = pd.concat(
        [
            baseline[[PRICE_COLUMN]].assign(sample="baseline"),
            current[[PRICE_COLUMN]].assign(sample="new"),
        ],
        ignore_index=True,
    )
    return (
        alt.Chart(combined, title="Распределение цены")
        .mark_bar(opacity=0.6)
        .encode(
            x=alt.X(f"{PRICE_COLUMN}:Q", bin=alt.Bin(maxbins=20), title="цена"),
            y=alt.Y("count()", stack=None, title="число объектов"),
            color=alt.Color("sample:N", title="выборка"),
        )
        .properties(height=300)
    )


st.set_page_config(page_title="Предсказания цены", layout="wide")
st.title("Разбор предсказаний цены")
st.write(
    "Приложение читает CSV с колонкой predicted_price (цена). "
    "По умолчанию открываются примеры из каталога examples."
)

left, right = st.columns(2)
with left:
    baseline_file = st.file_uploader("Базовая выборка", type=["csv"])
with right:
    new_file = st.file_uploader("Новая выборка", type=["csv"])

try:
    baseline = read_predictions(baseline_file, BASELINE_PATH)
    current = read_predictions(new_file, NEW_PATH)
except (OSError, ValueError) as error:
    st.error(str(error))
    st.stop()

base_stats = prediction_stats(baseline)
new_stats = prediction_stats(current)

st.subheader("Базовая выборка")
metric_cols = st.columns(4)
metric_cols[0].metric("объекты", int(base_stats["n"]))
metric_cols[1].metric("среднее", f"{base_stats['mean']:.2f}")
metric_cols[2].metric("медиана", f"{base_stats['median']:.2f}")
metric_cols[3].metric("std", f"{base_stats['std']:.2f}")
st.dataframe(base_stats.to_frame("baseline"), width="stretch")
st.altair_chart(histogram(baseline, "Базовая выборка"), width="stretch")

st.subheader("Новая выборка")
metric_cols = st.columns(4)
metric_cols[0].metric("объекты", int(new_stats["n"]))
metric_cols[1].metric("среднее", f"{new_stats['mean']:.2f}")
metric_cols[2].metric("медиана", f"{new_stats['median']:.2f}")
metric_cols[3].metric("std", f"{new_stats['std']:.2f}")
st.dataframe(new_stats.to_frame("new"), width="stretch")
st.altair_chart(histogram(current, "Новая выборка"), width="stretch")

st.subheader("Сравнение выборок")
compare = pd.concat(
    [base_stats.rename("baseline"), new_stats.rename("new")],
    axis=1,
)
st.dataframe(compare, width="stretch")
st.altair_chart(comparison_chart(baseline, current), width="stretch")
st.altair_chart(
    alt.Chart(
        pd.concat(
            [
                baseline[[PRICE_COLUMN]].assign(sample="baseline"),
                current[[PRICE_COLUMN]].assign(sample="new"),
            ],
            ignore_index=True,
        ),
        title="цена по выборкам",
    )
    .mark_boxplot()
    .encode(
        x=alt.X("sample:N", title="выборка"),
        y=alt.Y(f"{PRICE_COLUMN}:Q", title="цена"),
        color="sample:N",
    )
    .properties(height=280),
    width="stretch",
)
