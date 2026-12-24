"""Reviews Insight — a Streamlit analytics dashboard for review classification."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    LABELS,
    NO_THEME,
    THEME_ORDER,
    date_summary,
    filter_reviews,
    has_useful_column,
    normalize_date_range,
    operator_summary,
    priority_theme,
    sentiment_summary,
    theme_summary,
    with_metadata,
)
from core import csv_bytes, predict_reviews, read_reviews

ROOT = Path(__file__).resolve().parent
DEMO_PATH = ROOT / "examples" / "dashboard_demo.csv"
EVIDENCE_PATH = ROOT / "evidence" / "ml" / "advanced_model_evidence.json"
SENTIMENT_COLORS = {"negative": "#D95555", "neutral": "#D9A421", "positive": "#2E9D67"}


@st.cache_resource
def load_model(path: str, modified: int):
    return joblib.load(path)


def classify_source(raw: bytes, model) -> pd.DataFrame:
    """Classify with the real model and add optional metadata/theme fields."""
    source, _ = read_reviews(raw)
    classified = predict_reviews(model, raw)
    return with_metadata(classified, source)


def _percent(value: float) -> str:
    return f"{value * 100:.1f}%".replace(".", ",")


def _base_export(frame: pd.DataFrame) -> pd.DataFrame:
    # Keep the original public export contract unchanged.
    return frame[["row_id", "text", "sentiment"]]


def _kpi_cards(summary: pd.DataFrame, total: int) -> None:
    counts = {row["sentiment"]: row for _, row in summary.iterrows()}
    cards = [
        ("Всего отзывов", str(total), "#123B5D"),
        (
            "Negative",
            f"{counts['negative']['count']} · {_percent(counts['negative']['share'])}",
            SENTIMENT_COLORS["negative"],
        ),
        (
            "Neutral",
            f"{counts['neutral']['count']} · {_percent(counts['neutral']['share'])}",
            SENTIMENT_COLORS["neutral"],
        ),
        (
            "Positive",
            f"{counts['positive']['count']} · {_percent(counts['positive']['share'])}",
            SENTIMENT_COLORS["positive"],
        ),
    ]
    columns = st.columns(4)
    for column, (label, value, color) in zip(columns, cards):
        column.markdown(
            f"""
            <div style="background:white;border:1px solid #E2E8F0;border-radius:14px;
                        padding:16px;min-height:92px;box-shadow:0 2px 8px #123B5D0D">
              <div style="color:#64748B;font-size:13px">{label}</div>
              <div style="color:{color};font-size:25px;font-weight:700;margin-top:8px">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _sentiment_donut(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Pie(
            labels=summary["sentiment"],
            values=summary["count"],
            hole=0.58,
            marker={"colors": [SENTIMENT_COLORS[label] for label in summary["sentiment"]]},
            textinfo="label+percent",
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": "#17324D"},
        showlegend=False,
    )
    return fig


def _theme_chart(frame: pd.DataFrame) -> go.Figure | None:
    summary = theme_summary(frame, negative_only=True)
    summary = summary[summary["theme"] != NO_THEME]
    if summary.empty:
        return None
    summary = summary.sort_values("count", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=summary["count"],
            y=summary["theme"],
            orientation="h",
            marker_color="#0F9FA8",
            text=summary["count"],
            textposition="auto",
        )
    )
    fig.update_layout(
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": "#17324D"},
        xaxis_title="Количество негативных отзывов",
        yaxis_title="",
    )
    return fig


def _operator_chart(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=summary["operator"],
            y=summary["total"],
            name="Всего",
            marker_color="#B8C7D9",
        )
    )
    fig.add_trace(
        go.Bar(
            x=summary["operator"],
            y=summary["negative"],
            name="Negative",
            marker_color=SENTIMENT_COLORS["negative"],
            text=[_percent(value) for value in summary["negative_share"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": "#17324D"},
        legend={"orientation": "h"},
        yaxis_title="Количество отзывов",
    )
    return fig


def _date_chart(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label in LABELS:
        fig.add_trace(
            go.Scatter(
                x=summary["date"],
                y=summary[label],
                mode="lines+markers",
                name=label,
                line={"color": SENTIMENT_COLORS[label], "width": 2},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=summary["date"],
            y=summary["total"],
            mode="lines",
            name="Всего",
            line={"color": "#123B5D", "width": 2, "dash": "dot"},
        )
    )
    fig.update_layout(
        margin={"l": 20, "r": 20, "t": 30, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Arial", "color": "#17324D"},
        legend={"orientation": "h"},
        yaxis_title="Количество отзывов",
        xaxis_title="Дата",
    )
    return fig


def render_overview(frame: pd.DataFrame) -> None:
    summary = sentiment_summary(frame)
    _kpi_cards(summary, len(frame))
    st.subheader("Распределение тональности")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.plotly_chart(_sentiment_donut(summary), width="stretch", config={"displayModeBar": False})
    with right:
        st.subheader("Частые темы негативных отзывов")
        chart = _theme_chart(frame)
        if chart is None:
            st.info("Нет негативных отзывов с определённой темой.")
        else:
            st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
    priority = priority_theme(frame)
    if priority:
        st.success(f"Приоритетная тема для проверки аналитиком: **{priority['theme']}** ({priority['count']} негативных отзывов).")
    else:
        st.info("Пока нет достаточных данных для выделения приоритетной темы.")

    if has_useful_column(frame, "operator"):
        st.subheader("Сравнение операторов")
        operators = operator_summary(frame)
        display = operators.copy()
        display["negative_share"] = display["negative_share"].map(_percent)
        st.dataframe(display, width="stretch", hide_index=True)
        st.plotly_chart(_operator_chart(operators), width="stretch", config={"displayModeBar": False})
    else:
        st.caption("Сравнение операторов появится, если в CSV есть столбец operator.")

    if has_useful_column(frame, "date"):
        st.subheader("Динамика отзывов по датам")
        daily = date_summary(frame)
        if not daily.empty:
            st.plotly_chart(_date_chart(daily), width="stretch", config={"displayModeBar": False})
        else:
            st.info("Даты в CSV не удалось распознать.")
    else:
        st.caption("График динамики появится, если в CSV есть столбец date.")


def _filtered_export(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["row_id", "text", "sentiment"]
    for metadata in ("operator", "date"):
        if metadata in frame.columns:
            columns.append(metadata)
    columns.append("theme")
    result = frame[columns].copy()
    return result.rename(columns={"theme": "themes"})


def render_reviews(frame: pd.DataFrame) -> None:
    st.subheader("Поиск и фильтры")
    search = st.text_input("Поиск по тексту", placeholder="Например: internet или akaun")
    selected_sentiments = st.multiselect("Тональность", LABELS, default=LABELS)
    selected_theme = st.selectbox("Тема", ["Все темы"] + THEME_ORDER)
    selected_operator = None
    if has_useful_column(frame, "operator"):
        operators = sorted(
            frame["operator"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().unique()
        )
        selected_operator = st.selectbox("Оператор", ["Все операторы"] + list(operators))
        if selected_operator == "Все операторы":
            selected_operator = None
    start_date = end_date = None
    if has_useful_column(frame, "date"):
        parsed_dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
        if not parsed_dates.empty:
            minimum = parsed_dates.min().date()
            maximum = parsed_dates.max().date()
            if minimum == maximum:
                selected_date = st.date_input("Дата", value=minimum)
                start_date = end_date = selected_date
            else:
                selected_period = st.date_input(
                    "Период",
                    value=(minimum, maximum),
                    min_value=minimum,
                    max_value=maximum,
                )
                start_date, end_date = normalize_date_range(selected_period)
    filtered = filter_reviews(
        frame,
        sentiment=selected_sentiments,
        theme=None if selected_theme == "Все темы" else selected_theme,
        operator=selected_operator,
        start_date=start_date,
        end_date=end_date,
        search=search,
    )
    st.write(f"Найдено отзывов: **{len(filtered)}** из {len(frame)}")
    display = filtered.copy()
    if "theme" in display.columns:
        display["themes"] = display["theme"]
    columns = ["row_id", "text", "sentiment"]
    columns += [column for column in ("operator", "date", "themes") if column in display.columns]
    st.dataframe(display[columns], width="stretch", hide_index=True)

    st.subheader("Выгрузка")
    negative = frame[frame["sentiment"] == "negative"]
    summary = theme_summary(frame, include_empty=True)
    negative_summary = theme_summary(frame, negative_only=True, include_empty=True)
    summary["negative_count"] = negative_summary["count"].to_numpy()
    export_columns = st.columns(2)
    with export_columns[0]:
        st.download_button(
            "Все классифицированные отзывы",
            csv_bytes(_base_export(frame)),
            "all_predictions.csv",
            "text/csv",
            width="stretch",
        )
        st.download_button(
            "Все негативные отзывы",
            csv_bytes(_base_export(negative)),
            "negative_reviews.csv",
            "text/csv",
            width="stretch",
        )
    with export_columns[1]:
        st.download_button(
            "Выбранные фильтрами отзывы с темами",
            csv_bytes(_filtered_export(filtered)),
            "filtered_reviews_with_themes.csv",
            "text/csv",
            width="stretch",
        )
        st.download_button(
            "Аналитическая сводка по темам",
            csv_bytes(summary),
            "theme_summary.csv",
            "text/csv",
            width="stretch",
        )


def render_model() -> None:
    st.subheader("ADV-23")
    st.write(
        "Общий FeatureUnion: word TF-IDF (1–3) и char TF-IDF (2–5); два LinearSVC "
        "с C=0.12 и C=0.06. Веса моделей — 0.75 и 0.25; параметры подбирались только на validation."
    )
    st.caption(
        "Согласованное отклонение от исходной формулировки: общий FeatureUnion вместо двух "
        "отдельных пайплайнов выбран по validation и явно одобрен заказчиком для этой итерации."
    )
    st.markdown(
        "**Внутренние смещения классов:** `[0, 0.925, 0.25]` и `[0, 1.0, 0.3]`; "
        "итоговое смещение ансамбля — `[0, 0, -0.025]`."
    )
    if EVIDENCE_PATH.exists():
        evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
        test = evidence.get("test", {})
        validation = evidence.get("validation", {})
        st.dataframe(
            pd.DataFrame(
                [
                    {"Набор": "Validation", "Macro-F1": validation.get("macro_f1"), "Recall negative": validation.get("recall_negative"), "Recall neutral": validation.get("recall_neutral")},
                    {"Набор": "Test (повторная оценка)", "Macro-F1": test.get("macro_f1"), "Recall negative": test.get("recall_negative"), "Recall neutral": test.get("recall_neutral")},
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.warning("Файл evidence/ml/advanced_model_evidence.json не найден.")
    st.info(
        "Тематические теги создаются словарными правилами для английского и малайского языков, "
        "а не отдельной обученной ML-моделью. Демонстрационные отзывы синтетические и не используются "
        "для оценки качества классификатора. Test-оценка повторяет ранее использованную выборку."
    )


def main() -> None:
    st.set_page_config(page_title="Reviews Insight", page_icon="📊", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: #F4F7FB; color: #17324D; }
        [data-testid="stSidebar"] { background: #EDF3F8; }
        h1, h2, h3 { color: #123B5D; font-family: Arial, sans-serif; }
        .stButton > button, .stDownloadButton > button {
            background: #123B5D; color: white; border: 0; border-radius: 8px;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #0F9FA8; color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.title("Reviews Insight")
    st.sidebar.caption("Аналитика отзывов оператора связи")
    source = st.sidebar.radio("Источник данных", ["Демо", "CSV"], index=0)
    if source == "Демо":
        if not DEMO_PATH.exists():
            st.error("Демонстрационный файл examples/dashboard_demo.csv не найден.")
            st.stop()
        raw = DEMO_PATH.read_bytes()
        source_label = "36 синтетических отзывов · вымышленные операторы"
    else:
        uploaded = st.sidebar.file_uploader("Загрузить CSV", type=["csv"])
        if uploaded is None:
            st.info("Выберите CSV или вернитесь к демонстрационным данным.")
            st.stop()
        raw = uploaded.getvalue()
        source_label = uploaded.name

    model_path = ROOT / "sentiment_model.joblib"
    if not model_path.exists():
        st.error("Модель sentiment_model.joblib не найдена.")
        st.stop()
    try:
        model = load_model(str(model_path), model_path.stat().st_mtime_ns)
        with st.spinner("Классифицируем отзывы..."):
            frame = classify_source(raw, model)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    except Exception:
        st.error("Не удалось загрузить модель или классифицировать отзывы. Проверьте зависимости и формат CSV.")
        st.stop()

    st.title("Reviews Insight")
    st.caption(f"Источник: {source_label} · Прогнозы вычислены реальной моделью ADV-23")
    overview_tab, reviews_tab, model_tab = st.tabs(["Обзор", "Отзывы и выгрузка", "О модели"])
    with overview_tab:
        render_overview(frame)
    with reviews_tab:
        render_reviews(frame)
    with model_tab:
        render_model()


if __name__ == "__main__":
    main()
