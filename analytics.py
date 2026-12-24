"""Dashboard analytics. Only text enters the existing sentiment classifier."""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from core import predict_reviews, read_reviews

SENTIMENTS = ("negative", "neutral", "positive")
SENTIMENT_RU = {"negative": "Негативные", "neutral": "Нейтральные", "positive": "Позитивные"}
SENTIMENT_COLORS = {"negative": "#DC665E", "neutral": "#C58B2B", "positive": "#159383"}
OTHER_TOPIC = "Без определённой темы"
TOPIC_RULES = {
    "Связь и интернет": r"signal|coverage|network|internet|connection|mobile data|data speed|4g|5g|wifi|wi-fi|disconnect\w*|buffer\w*|no service|slow connection|rangkaian|talian|perlahan|tiada line|sambungan",
    "Оплата и баланс": r"bill\w*|payment\w*|paying|paid|pay|charg\w*|refund\w*|money|balance|credit|top[ -]?up|reload|bayar\w*|baki|wang|duit|caj|bil|kredit|tambah nilai",
    "Вход и аккаунт": r"log[ -]?in|sign[ -]?in|password|otp|tac|account|verif\w*|register\w*|authentication|log masuk|kata laluan|akaun|daftar",
    "Работа приложения": r"crash\w*|freez\w*|frozen|bug\w*|not responding|blank screen|white screen|error\w*|update\w*|install\w*|loading|app slow|tergendala|rosak|kemaskini",
    "Тарифы и услуги": r"plan\w*|package\w*|tariff\w*|allowance|subscription\w*|subscribe\w*|offer\w*|price\w*|promotion\w*|reward\w*|roaming|paket|pelan|langgan\w*|harga|tebus",
    "Поддержка": r"customer service|support|live chat|hotline|call cent(?:er|re)|agent\w*|reply|replies|response\w*|help desk|aduan|khidmat pelanggan|bantuan",
    "Интерфейс и удобство": r"interface|layout|design|navigation|menu|button\w*|easy to use|user friendly|reka bentuk|mudah guna",
}
_PATTERNS = [(topic, re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.IGNORECASE)) for topic, pattern in TOPIC_RULES.items()]
TOPICS = tuple(TOPIC_RULES) + (OTHER_TOPIC,)


def detect_topics(text: str) -> tuple[str, ...]:
    matches = tuple(topic for topic, pattern in _PATTERNS if pattern.search(str(text)))
    return matches or (OTHER_TOPIC,)


def analyze_batch(model, raw: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preserve core CSV contract; add optional metadata for dashboard only."""
    original, _ = read_reviews(raw)
    result = predict_reviews(model, raw)
    detail = result.copy()
    detail["topic_tags"] = detail["text"].map(detect_topics)
    detail["topics"] = detail["topic_tags"].map(" · ".join)
    columns = {str(c).strip().lower(): c for c in original.columns}
    provider_column = next((columns[k] for k in ("provider", "operator", "company", "brand", "оператор") if k in columns), None)
    if provider_column is not None:
        detail["provider"] = original[provider_column].str.strip().replace("", "Не указан").to_numpy()
    date_column = next((columns[k] for k in ("date", "at", "created_at", "review_date", "дата") if k in columns), None)
    if date_column is not None:
        # Only unambiguous ISO-style dates are accepted for trend charts.
        dates = original[date_column].str.strip().str.extract(r"^(\d{4}-\d{2}-\d{2})(?:$|[ T])", expand=False)
        detail["date"] = pd.to_datetime(dates, errors="coerce", format="%Y-%m-%d").to_numpy()
    return result, detail


def sentiment_summary(frame: pd.DataFrame) -> pd.DataFrame:
    counts = frame["sentiment"].value_counts()
    total = len(frame)
    return pd.DataFrame({
        "sentiment": SENTIMENTS,
        "Класс": [SENTIMENT_RU[label] for label in SENTIMENTS],
        "Количество": [int(counts.get(label, 0)) for label in SENTIMENTS],
        "Доля": [100 * int(counts.get(label, 0)) / total if total else 0.0 for label in SENTIMENTS],
        "Цвет": [SENTIMENT_COLORS[label] for label in SENTIMENTS],
    })


def topic_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Counts of predicted-negative reviews tagged with each theme."""
    negative = detail.loc[detail["sentiment"] == "negative"]
    counts = Counter(topic for tags in negative["topic_tags"] for topic in set(tags))
    entries = [
        {"Тема": topic, "Жалоб": counts[topic],
         "Доля жалоб": 100 * counts[topic] / len(negative) if len(negative) else 0.0}
        for topic in TOPICS if counts[topic]
    ]
    return pd.DataFrame(entries, columns=["Тема", "Жалоб", "Доля жалоб"]).sort_values(
        "Жалоб", ascending=False, kind="stable"
    ).reset_index(drop=True)


def filter_reviews(detail: pd.DataFrame, sentiments=None, topic=None, query="", providers=None, date_range=None):
    filtered = detail
    if sentiments is not None:
        filtered = filtered[filtered["sentiment"].isin(sentiments)]
    if topic:
        filtered = filtered[filtered["topic_tags"].map(lambda tags: topic in tags)]
    if query.strip():
        filtered = filtered[filtered["text"].str.contains(query.strip(), case=False, regex=False, na=False)]
    if providers is not None and "provider" in filtered:
        filtered = filtered[filtered["provider"].isin(providers)]
    if date_range is not None and "date" in filtered:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        filtered = filtered[filtered["date"].between(start, end)]
    return filtered.copy()


def provider_summary(detail: pd.DataFrame) -> pd.DataFrame:
    """Counts and rates within each uploaded operator, not market-wide estimates."""
    if "provider" not in detail:
        return pd.DataFrame(columns=["Оператор", "Всего", "Негативных", "Доля негатива"])
    rows = []
    for provider, group in detail.groupby("provider", sort=False):
        negative = int(group["sentiment"].eq("negative").sum())
        rows.append({"Оператор": provider, "Всего": len(group), "Негативных": negative,
                     "Доля негатива": 100 * negative / len(group)})
    return pd.DataFrame(rows, columns=["Оператор", "Всего", "Негативных", "Доля негатива"]).sort_values(["Негативных", "Всего"], ascending=False).reset_index(drop=True)


def daily_summary(detail: pd.DataFrame) -> pd.DataFrame:
    if "date" not in detail or not detail["date"].notna().any():
        return pd.DataFrame(columns=["Дата", "Класс", "Количество"])
    valid = detail.dropna(subset=["date"])
    count = valid.groupby(["date", "sentiment"]).size().unstack(fill_value=0).reindex(columns=SENTIMENTS, fill_value=0)
    result = count.rename(columns=SENTIMENT_RU).reset_index().melt("date", var_name="Класс", value_name="Количество")
    return result.rename(columns={"date": "Дата"})


def export_detail(detail: pd.DataFrame) -> pd.DataFrame:
    columns = ["row_id", "text", "sentiment", "topics"] + [x for x in ("provider", "date") if x in detail]
    return detail[columns].copy()
