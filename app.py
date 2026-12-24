"""Reviews-processing: analyst workspace, original CSV prediction contract."""
from pathlib import Path
import hashlib
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from analytics import (
    SENTIMENTS, SENTIMENT_RU, SENTIMENT_COLORS, TOPICS,
    analyze_batch, sentiment_summary, topic_summary, filter_reviews,
    provider_summary, daily_summary, export_detail,
)
from core import csv_bytes

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "sentiment_model.joblib"
DEMO_PATH = ROOT / "examples/dashboard_demo.csv"

st.set_page_config(page_title="Reviews Insight • Аналитика отзывов", page_icon="📊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #E1E7EE;}
[data-testid="stSidebar"] .block-container {padding-top: 1.8rem;}
[data-testid="stMetric"] {background: #fff; padding: 18px 20px; border: 1px solid #E1E7EE; border-radius: 14px;}
[data-testid="stDataFrame"] {border-radius: 12px;}
[data-testid="stTabs"] button {font-weight: 600;}
.ri-brand {font-size: 1.36rem; font-weight: 800; letter-spacing: -.055em; color: #14283E;}
.ri-brand span {color: #0C8176;}
.ri-header {display:flex; align-items:center; justify-content:space-between; margin:4px 0 16px; gap:16px;}
.ri-header h1 {font-size:clamp(28px,4vw,42px); line-height:1.13; font-weight:780; letter-spacing:-.045em; margin:0; color:#14283E;}
.ri-header p {font-size:15px; color:#63758A; margin:9px 0 0;}
.ri-status {border:1px solid #CFE9E2; color:#137B68; background:#EAF6F2; border-radius:100px; padding:7px 12px; font-size:12px; font-weight:700; white-space:nowrap;}
.ri-grid {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:12px 0 16px;}
.ri-kpi {background:#fff; border:1px solid #E1E7EE; border-radius:14px; padding:18px 19px; min-height:115px; box-shadow:0 2px 6px rgba(20,40,62,.025);}
.ri-kpi small {color:#63758A;font-size:13px;font-weight:600;}
.ri-kpi .number {font-size:34px; line-height:1.1; color:#14283E; font-weight:780; letter-spacing:-.04em;margin:10px 0 4px;}
.ri-kpi .sub {font-size:12px;color:#63758A;}
.ri-track {display:flex; width:100%; height:12px; border-radius:20px; overflow:hidden; background:#E9EEF4; margin:14px 0 17px;}
.ri-seg {height:100%; min-width:0;}
.ri-legend {display:flex; flex-wrap:wrap; gap:14px; color:#526579; font-size:13px;}
.ri-legend i {display:inline-block; width:9px;height:9px; border-radius:50%; margin-right:6px;}
.ri-note {padding:14px 16px; background:#EAF6F2; border:1px solid #CFE9E2; border-radius:11px;color:#185C55;font-size:14px;line-height:1.5;}
@media (max-width:800px){.ri-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.ri-kpi{padding:14px}.ri-header{align-items:flex-start;flex-direction:column}.ri-kpi .number{font-size:29px}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified):
    p = Path(path)
    return joblib.load(p), hashlib.sha256(p.read_bytes()).hexdigest()


def matching_evidence(model_hash):
    candidates = [
        ROOT / "evidence/ml/advanced_test.json",
        ROOT / "evidence/ml/improved_test_evidence.json",
        ROOT / "evidence/ml/ml_test_evidence.json",
    ]
    for p in candidates:
        try:
            evidence = json.loads(p.read_text(encoding="utf-8"))
            if evidence.get("model_sha256") == model_hash:
                return evidence
        except (OSError, ValueError):
            continue
    return None


def render_kpis(result):
    summary = sentiment_summary(result)
    counts = dict(zip(summary.sentiment, summary["Количество"]))
    shares = dict(zip(summary.sentiment, summary["Доля"]))
    blocks = [
        ("Все отзывы", len(result), "В анализируемой партии", "#0C8176"),
        ("Негативные", counts["negative"], f'{shares["negative"]:.1f}% от партии', SENTIMENT_COLORS["negative"]),
        ("Нейтральные", counts["neutral"], f'{shares["neutral"]:.1f}% от партии', SENTIMENT_COLORS["neutral"]),
        ("Позитивные", counts["positive"], f'{shares["positive"]:.1f}% от партии', SENTIMENT_COLORS["positive"]),
    ]
    cards = "".join(
        f'<div class="ri-kpi" style="border-top:3px solid {color}"><small>{label}</small>'
        f'<div class="number">{count:,}</div><div class="sub">{sub}</div></div>'
        for label, count, sub, color in blocks
    )
    st.markdown(f'<div class="ri-grid">{cards}</div>', unsafe_allow_html=True)
    return summary


def chart_distribution(summary):
    labels = [SENTIMENT_RU[x] for x in SENTIMENTS]
    colors = [SENTIMENT_COLORS[x] for x in SENTIMENTS]
    chart = alt.Chart(summary).mark_arc(innerRadius=56, outerRadius=99, cornerRadius=4, padAngle=.025).encode(
        theta=alt.Theta("Количество:Q"),
        color=alt.Color("Класс:N", scale=alt.Scale(domain=labels, range=colors), legend=None),
        order=alt.Order("sentiment:N"),
        tooltip=[alt.Tooltip("Класс:N"), alt.Tooltip("Количество:Q"), alt.Tooltip("Доля:Q", format=".1f", title="Доля, %")],
    ).properties(height=210)
    st.altair_chart(chart, use_container_width=True)
    segments = "".join(f'<div class="ri-seg" style="width:{row["Доля"]:.6f}%;background:{row["Цвет"]}"></div>'
                       for _, row in summary.iterrows())
    legend = "".join(f'<span><i style="background:{row["Цвет"]}"></i>{row["Класс"]} · {row["Доля"]:.1f}%</span>'
                     for _, row in summary.iterrows())
    st.markdown('<div class="ri-track">'+segments+'</div><div class="ri-legend">'+legend+'</div>', unsafe_allow_html=True)


def chart_topics(topics):
    if topics.empty:
        st.info("В этой партии нет отзывов, отмеченных моделью как negative.")
        return
    display = topics.copy()
    bars = alt.Chart(display).mark_bar(cornerRadiusEnd=6, color="#DC665E", size=19).encode(
        y=alt.Y("Тема:N", sort="-x", title=None, axis=alt.Axis(labelLimit=210)),
        x=alt.X("Жалоб:Q", title="Количество отзывов", axis=alt.Axis(tickMinStep=1, grid=True), scale=alt.Scale(domain=[0, float(display["Жалоб"].max()) * 1.17])),
        tooltip=[alt.Tooltip("Тема:N"), alt.Tooltip("Жалоб:Q"), alt.Tooltip("Доля жалоб:Q", title="Доля negative, %", format=".1f")],
    )
    labels = bars.mark_text(align="left", dx=6, color="#14283E", fontWeight="bold").encode(text="Жалоб:Q")
    st.altair_chart((bars + labels).properties(height=max(200, 36 * len(display))), use_container_width=True)
    st.caption("Теги по словарю. Один отзыв может иметь несколько тем; суммы долей могут превышать 100%.")


def render_overview(detail, result, summary):
    topics = topic_summary(detail)
    left, right = st.columns([1, 1.8], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Распределение тональности")
            chart_distribution(summary)
    with right:
        with st.container(border=True):
            st.subheader("Темы негативных отзывов")
            chart_topics(topics)
    actionable = topics[topics["Тема"] != "Без определённой темы"]
    if not actionable.empty:
        top = actionable.iloc[0]
        st.markdown(f'<div class="ri-note"><b>На что обратить внимание:</b> «{top["Тема"]}» — '
                    f'{int(top["Жалоб"])} отзывов с меткой negative ({top["Доля жалоб"]:.1f}% негативных отзывов партии). '
                    'Откройте вкладку «Отзывы и выгрузка» и выберите эту тему для проверки.</div>', unsafe_allow_html=True)
    else:
        st.info("Нет достаточно определённых тематических тегов для приоритизации.")
    providers = provider_summary(detail)
    daily = daily_summary(detail)
    if not providers.empty or not daily.empty:
        st.write("")
        cols = st.columns(2) if not providers.empty and not daily.empty else [st.container()]
        idx = 0
        if not providers.empty:
            with cols[idx]:
                with st.container(border=True):
                    st.subheader("По операторам")
                    st.dataframe(providers, hide_index=True, use_container_width=True,
                                 column_config={"Доля негатива": st.column_config.ProgressColumn(
                                     "Доля негатива, %", format="%.1f", min_value=0, max_value=100)})
                    st.caption("Сравнивается только загруженная партия, не весь рынок.")
            idx += 1
        if not daily.empty:
            with cols[idx]:
                with st.container(border=True):
                    st.subheader("Динамика отзывов")
                    labels = [SENTIMENT_RU[x] for x in SENTIMENTS]
                    colors = [SENTIMENT_COLORS[x] for x in SENTIMENTS]
                    line = alt.Chart(daily).mark_line(point=True, strokeWidth=2.5).encode(
                        x=alt.X("Дата:T", title=None, axis=alt.Axis(format="%d.%m")),
                        y=alt.Y("Количество:Q", title="Отзывы", axis=alt.Axis(tickMinStep=1)),
                        color=alt.Color("Класс:N", scale=alt.Scale(domain=labels, range=colors), legend=alt.Legend(orient="bottom")),
                        tooltip=[alt.Tooltip("Дата:T", format="%d.%m.%Y"), "Класс:N", "Количество:Q"],
                    ).properties(height=230)
                    st.altair_chart(line, use_container_width=True)
                    invalid = int(detail["date"].isna().sum())
                    if invalid:
                        st.caption(f"Без корректной даты: {invalid}. Эти отзывы не входят в график.")
    st.download_button("Скачать сводку по темам CSV", csv_bytes(topics), file_name="complaint_topics.csv",
                       mime="text/csv", use_container_width=False)


def render_reviews(detail, result, batch_key):
    st.subheader("Поиск и обработка обращений")
    st.caption("Фильтры относятся к таблице и выгрузке выбранных строк; исходная выгрузка остаётся полной.")
    c1, c2, c3 = st.columns([1.2, 1.2, 1.5])
    with c1:
        selected = st.multiselect("Тональность", list(SENTIMENTS), default=list(SENTIMENTS),
                                  format_func=lambda value: SENTIMENT_RU[value], key="sent_"+batch_key)
    with c2:
        topic = st.selectbox("Тема отзыва", ["Все темы", *TOPICS], key="topic_"+batch_key)
    with c3:
        query = st.text_input("Поиск в тексте", placeholder="Например: payment, login, internet", key="q_"+batch_key)
    only_negative = st.checkbox("Показать только negative (вместо выбранных классов)", key="negative_"+batch_key)
    if only_negative:
        selected = ["negative"]
    providers = None
    date_range = None
    optional = st.columns(2)
    if "provider" in detail:
        with optional[0]:
            available = sorted(detail["provider"].unique())
            providers = st.multiselect("Оператор", available, default=available, key="op_"+batch_key)
    if "date" in detail and detail["date"].notna().any():
        lo = detail["date"].min().date()
        hi = detail["date"].max().date()
        with optional[1]:
            dates = st.date_input("Период (необязательно)", value=(), min_value=lo, max_value=hi, key="dates_"+batch_key)
            if isinstance(dates, (tuple, list)) and len(dates) == 2:
                date_range = dates
            elif dates:
                st.caption("Укажите обе даты для фильтрации.")
    filtered = filter_reviews(detail, selected, None if topic == "Все темы" else topic, query, providers, date_range)
    st.subheader(f"{len(filtered)} из {len(detail)} отзывов")
    displayed = export_detail(filtered)
    displayed["sentiment"] = displayed["sentiment"].map(SENTIMENT_RU)
    st.dataframe(displayed, use_container_width=True, hide_index=True, height=440,
                 column_config={
                     "row_id": st.column_config.NumberColumn("№", width="small"),
                     "text": st.column_config.TextColumn("Текст отзыва", width="large"),
                     "sentiment": st.column_config.TextColumn("Тональность", width="medium"),
                     "topics": st.column_config.TextColumn("Темы", width="medium"),
                     "provider": st.column_config.TextColumn("Оператор", width="small"),
                     "date": st.column_config.DateColumn("Дата", format="DD.MM.YYYY"),
                 })
    if filtered.empty:
        st.info("Ничего не найдено. Измените фильтры, чтобы увидеть отзывы.")
    cols = st.columns(3)
    with cols[0]:
        st.download_button("Все результаты · CSV", csv_bytes(result), "all_predictions.csv", "text/csv",
                           use_container_width=True)
    with cols[1]:
        st.download_button("Все негативные · CSV", csv_bytes(result[result.sentiment == "negative"]),
                           "negative_reviews.csv", "text/csv", use_container_width=True)
    with cols[2]:
        st.download_button("Выбранные с темами · CSV", csv_bytes(export_detail(filtered)),
                           "filtered_reviews.csv", "text/csv", use_container_width=True)


def render_model_info(model_hash):
    st.subheader("Как интерпретировать результаты")
    st.markdown(
        "Модель присваивает каждому тексту один из трёх классов тональности. "
        "Словарный анализ выделяет возможные темы и не устанавливает причину жалобы. "
        "Дата и оператор используются только в аналитике; они не входят в классификатор."
    )
    evidence = matching_evidence(model_hash)
    if evidence:
        test = evidence.get("test", evidence)
        if "macro_f1" in test and "recall_negative" in test:
            st.caption("Исторический ML test, не оценка качества загруженной партии")
            a, b = st.columns(2)
            a.metric("Macro-F1", f'{test["macro_f1"]:.4f}', help="Цель ≥ 0,80.")
            b.metric("Recall negative", f'{test["recall_negative"]:.4f}', help="Требование ≥ 0,85.")
            st.caption("Цель Macro-F1 не достигнута." if test["macro_f1"] < .8 else "Цель Macro-F1 достигнута на этом test.")
    else:
        st.warning("Метрики для точного хеша загруженной модели не найдены.")
    st.markdown(
        "**Ограничения:** разметка исходного корпуса получена из звёздных оценок; "
        "neutral остаётся сложным классом. Повторно использованный test не является независимым holdout. "
        "Качество на отдельной англоязычной выборке не подтверждено. "
        "Результаты следует проверять человеком перед принятием решений."
    )


with st.sidebar:
    st.markdown('<div class="ri-brand">Reviews<span>Insight</span></div>', unsafe_allow_html=True)
    st.caption("Рабочее место аналитика")
    mode = st.radio("Источник данных", ("Демонстрация", "Загрузить CSV"))
    raw = None
    name = None
    if mode == "Демонстрация":
        raw = DEMO_PATH.read_bytes()
        name = "Демо · вымышленные операторы"
        st.info("36 синтетических примеров для демонстрации интерфейса. Прогнозы делает сохранённая модель; это не test.")
    else:
        uploaded = st.file_uploader("Файл отзывов", type=["csv"], help="Обязателен text или content.")
        if uploaded is not None:
            raw = uploaded.getvalue()
            name = uploaded.name
        st.caption("CSV, UTF-8 · до 1000 строк, 5 МБ и 5000 символов в отзыве.")
        st.caption("Дополнительно: provider (оператор), date (YYYY-MM-DD) — для графиков.")
        st.download_button("Скачать пример CSV", DEMO_PATH.read_bytes(), "dashboard_demo.csv", "text/csv")
    analyze = st.button("Анализировать", type="primary", use_container_width=True, disabled=raw is None)
    st.divider()
    st.caption("CSV обрабатывается сервером приложения. Не загружайте персональные или конфиденциальные данные.")

st.markdown('<div class="ri-header"><div><h1>Аналитика отзывов</h1>'
            '<p>Тональность, темы жалоб и обращения, требующие внимания.</p></div></div>', unsafe_allow_html=True)
if not MODEL_PATH.exists():
    st.error("Файл sentiment_model.joblib не найден. Восстановите модель из репозитория.")
    st.stop()
try:
    model, model_hash = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
except Exception:
    st.error("Не удалось загрузить модель. Установите версии из requirements.txt и проверьте наличие advanced_model.py.")
    st.stop()

if raw is None:
    st.info("Загрузите CSV и нажмите «Анализировать» или выберите демонстрацию в боковом меню.")
    st.stop()

key = hashlib.sha256(raw + model_hash.encode()).hexdigest()[:20]
if st.session_state.get("batch_key") != key:
    st.session_state.pop("batch", None)
if analyze or (mode == "Демонстрация" and "batch" not in st.session_state):
    try:
        with st.spinner("Определяем тональность и темы..."):
            result, detail = analyze_batch(model, raw)
        st.session_state["batch"] = (result, detail)
        st.session_state["batch_key"] = key
    except ValueError as exc:
        st.session_state.pop("batch", None)
        st.error(str(exc))
    except Exception:
        st.session_state.pop("batch", None)
        st.error("Ошибка прогнозирования. Проверьте формат CSV и зависимости.")
if "batch" not in st.session_state:
    st.info("Файл выбран. Нажмите «Анализировать» для построения сводки.")
    st.stop()

result, detail = st.session_state["batch"]
st.caption(f"Источник: {name} · {len(result)} отзывов · готово к анализу")
summary = render_kpis(result)
overview, reviews, methodology = st.tabs(["Обзор", "Отзывы и выгрузка", "О модели"])
with overview:
    render_overview(detail, result, summary)
with reviews:
    render_reviews(detail, result, key)
with methodology:
    render_model_info(model_hash)
