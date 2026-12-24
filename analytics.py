"""Dictionary-based thematic analysis and dashboard helpers.

The theme detector is deliberately rule-based.  It is not a trained ML model
and its output must not be presented as such.  A review can have several
themes; the fallback theme is used only when no dictionary entry matches.
"""
from __future__ import annotations

from datetime import date, datetime
import re
from typing import Iterable

import pandas as pd

LABELS = ["negative", "neutral", "positive"]
NO_THEME = "Без определённой темы"
THEME_ORDER = [
    "Связь и интернет",
    "Оплата и баланс",
    "Вход и аккаунт",
    "Работа приложения",
    "Тарифы и услуги",
    "Поддержка",
    "Интерфейс и удобство",
    NO_THEME,
]

# English and Malay vocabulary.  Matching is phrase/word based rather than a
# simple substring search, so e.g. "data" does not match "database".
THEME_KEYWORDS = {
    "Связь и интернет": (
        "internet", "connection", "network", "signal", "data", "wifi", "wi-fi",
        "coverage", "speed", "4g", "5g", "lte", "broadband", "line", "online",
        "sambungan", "rangkaian", "liputan", "laju", "lembab", "gangguan",
        "coverage", "bandwidth",
    ),
    "Оплата и баланс": (
        "payment", "pay", "bill", "balance", "top up", "topup", "recharge",
        "charge", "expensive", "refund", "money", "rm", "maybank", "pembayaran",
        "bayaran", "baki", "kad", "debit", "credit", "subscription", "add on",
        "add-on", "addon",
    ),
    "Вход и аккаунт": (
        "login", "log in", "sign in", "account", "password", "username", "otp",
        "verification", "register", "access", "akaun", "kata laluan", "pendaftaran",
        "log masuk", "pengesahan",
    ),
    "Работа приложения": (
        "app", "apps", "application", "crash", "freeze", "loading", "update",
        "blank screen", "download", "install", "bug", "error", "lag", "playstore",
        "apk", "not working", "cannot open", "can't open", "aplikasi", "rosak",
        "gagal", "tidak boleh", "pemasangan",
    ),
    "Тарифы и услуги": (
        "plan", "tariff", "package", "add-on", "addon", "data plan", "unlimited",
        "service", "promo", "10gb", "5gb", "pakej", "tarif", "pelan", "langganan",
        "tambahan", "servis", "perkhidmatan",
    ),
    "Поддержка": (
        "support", "customer service", "help", "contact", "hotline", "email",
        "chat", "resolution", "respond", "assistance", "please fix", "sokongan",
        "perkhidmatan pelanggan", "bantuan", "hubungi", "aduan", "talian",
    ),
    "Интерфейс и удобство": (
        "interface", "design", "ui", "ux", "easy", "user friendly", "button",
        "menu", "pop-up", "popup", "navigation", "usable", "convenient", "display",
        "settings", "screen", "antara muka", "mudah", "mesra pengguna", "paparan",
        "butang", "tetapan", "susah",
    ),
}


def _pattern(keyword: str) -> re.Pattern:
    # Permit flexible whitespace inside multi-word phrases while retaining
    # word boundaries at both ends.
    parts = [re.escape(part) for part in keyword.split()]
    body = r"\s+".join(parts)
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)


_THEME_PATTERNS = {
    theme: tuple(_pattern(keyword) for keyword in keywords)
    for theme, keywords in THEME_KEYWORDS.items()
}


def detect_themes(text) -> list[str]:
    """Return all matching themes, or the explicit no-theme fallback."""
    if not isinstance(text, str) or not text.strip():
        return [NO_THEME]
    normalized = " ".join(text.casefold().split())
    matches = [
        theme
        for theme in THEME_ORDER[:-1]
        if any(pattern.search(normalized) for pattern in _THEME_PATTERNS[theme])
    ]
    return matches or [NO_THEME]


def enrich_reviews(frame: pd.DataFrame) -> pd.DataFrame:
    """Add list-valued themes and a CSV-friendly theme tag string."""
    result = frame.copy()
    text_column = "text" if "text" in result.columns else "content"
    if text_column not in result.columns:
        raise ValueError("Для тематического анализа нужен столбец text")
    result["themes"] = result[text_column].map(detect_themes)
    result["theme"] = result["themes"].map(lambda themes: "; ".join(themes))
    return result


def with_metadata(classified: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Copy optional operator/date metadata without changing base export fields."""
    result = classified.copy()
    metadata_candidates = {
        "operator": ("operator", "operator_name", "provider", "carrier", "telco"),
        "date": ("date", "review_date", "created_at", "timestamp"),
    }
    for canonical, candidates in metadata_candidates.items():
        if canonical in result.columns:
            continue
        for candidate in candidates:
            if candidate in source.columns:
                result[canonical] = source[candidate].to_numpy()
                break
    return enrich_reviews(result)


def has_useful_column(frame: pd.DataFrame, column: str) -> bool:
    """Whether a metadata column contains at least one usable value."""
    if column not in frame.columns:
        return False
    values = frame[column].dropna().astype(str).str.strip()
    return bool((values != "").any())


def sentiment_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return counts and fractions for all three sentiment classes."""
    total = len(frame)
    counts = frame["sentiment"].value_counts() if total else {}
    return pd.DataFrame(
        [
            {
                "sentiment": label,
                "count": int(counts.get(label, 0)),
                "share": float(counts.get(label, 0) / total) if total else 0.0,
            }
            for label in LABELS
        ]
    )


def _themes_for_row(row) -> set[str]:
    themes = row.get("themes")
    if themes is None:
        themes = detect_themes(row.get("text", row.get("content", "")))
    if isinstance(themes, str):
        themes = [part.strip() for part in themes.split(";") if part.strip()]
    return set(themes)


def theme_summary(
    frame: pd.DataFrame,
    negative_only: bool = False,
    include_empty: bool = False,
) -> pd.DataFrame:
    """Count reviews per theme; multi-theme reviews count once per theme."""
    selected = frame[frame["sentiment"] == "negative"] if negative_only else frame
    counts = {theme: 0 for theme in THEME_ORDER}
    for _, row in selected.iterrows():
        for theme in _themes_for_row(row):
            if theme in counts:
                counts[theme] += 1
    denominator = len(selected)
    rows = [
        {
            "theme": theme,
            "count": count,
            "share": float(count / denominator) if denominator else 0.0,
        }
        for theme, count in counts.items()
        if include_empty or count > 0
    ]
    rows.sort(key=lambda row: (-row["count"], THEME_ORDER.index(row["theme"])))
    return pd.DataFrame(rows, columns=["theme", "count", "share"])


def priority_theme(frame: pd.DataFrame):
    """Return the most frequent non-fallback theme among negative reviews."""
    summary = theme_summary(frame, negative_only=True)
    summary = summary[summary["theme"] != NO_THEME]
    if summary.empty or int(summary.iloc[0]["count"]) == 0:
        return None
    row = summary.iloc[0]
    return {"theme": row["theme"], "count": int(row["count"])}


def operator_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return operator totals and negative-review proportions."""
    columns = ["operator", "total", "negative", "negative_share"]
    if not has_useful_column(frame, "operator"):
        return pd.DataFrame(columns=columns)
    work = frame.copy()
    work["operator"] = work["operator"].fillna("").astype(str).str.strip()
    work = work[work["operator"] != ""]
    if work.empty:
        return pd.DataFrame(columns=columns)
    grouped = work.groupby("operator", sort=False)
    result = grouped.size().rename("total").to_frame()
    result["negative"] = grouped["sentiment"].apply(lambda values: int((values == "negative").sum()))
    result["negative_share"] = result["negative"] / result["total"]
    result = result.reset_index()
    result = result.sort_values(["negative", "operator"], ascending=[False, True])
    return result[columns].reset_index(drop=True)


def _parse_dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, errors="coerce")


def date_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return daily sentiment counts when a usable date column exists."""
    columns = ["date", "total", "negative", "neutral", "positive"]
    if not has_useful_column(frame, "date"):
        return pd.DataFrame(columns=columns)
    work = frame.copy()
    work["_date"] = _parse_dates(work["date"])
    work = work[work["_date"].notna()].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)
    work["date"] = work["_date"].dt.strftime("%Y-%m-%d")
    rows = []
    for day, group in work.groupby("date", sort=True):
        counts = group["sentiment"].value_counts()
        rows.append(
            {
                "date": day,
                "total": len(group),
                **{label: int(counts.get(label, 0)) for label in LABELS},
            }
        )
    return pd.DataFrame(rows, columns=columns)


def normalize_date_range(value):
    """Normalize Streamlit's complete, single-day, and in-progress date values."""
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return value[0], value[1]
        if len(value) == 1:
            # Streamlit emits a one-element tuple while a range is being picked.
            return value[0], value[0]
        return None, None
    return value, value


def filter_reviews(
    frame: pd.DataFrame,
    sentiment: Iterable[str] | None = None,
    theme: str | None = None,
    operator: str | None = None,
    start_date=None,
    end_date=None,
    search: str | None = None,
) -> pd.DataFrame:
    """Apply optional dashboard filters without mutating the input frame."""
    result = frame.copy()
    if sentiment is not None:
        if isinstance(sentiment, str):
            sentiment = [sentiment]
        result = result[result["sentiment"].isin(list(sentiment))]
    if theme:
        if "themes" not in result.columns:
            result = enrich_reviews(result)
        result = result[result["themes"].map(lambda values: theme in values)]
    if operator and has_useful_column(result, "operator"):
        result = result[result["operator"].fillna("").astype(str).str.strip() == operator]
    if search and search.strip():
        text_column = "text" if "text" in result.columns else "content"
        needle = search.strip().casefold()
        result = result[result[text_column].fillna("").astype(str).str.casefold().str.contains(needle, regex=False)]
    if (start_date is not None or end_date is not None) and has_useful_column(result, "date"):
        parsed = _parse_dates(result["date"])
        if start_date is not None:
            result = result[parsed >= pd.Timestamp(start_date)]
            parsed = parsed.loc[result.index]
        if end_date is not None:
            # Include the whole end day, including timestamps within that day.
            end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
            result = result[parsed < end]
    elif (start_date is not None or end_date is not None):
        result = result.iloc[0:0]
    return result.copy()
