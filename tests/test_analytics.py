import unittest
from datetime import date

import pandas as pd

from analytics import (
    LABELS,
    NO_THEME,
    date_summary,
    detect_themes,
    enrich_reviews,
    filter_reviews,
    normalize_date_range,
    operator_summary,
    priority_theme,
    sentiment_summary,
    theme_summary,
    with_metadata,
)


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            [
                {"row_id": 1, "text": "internet slow", "sentiment": "negative", "operator": "A", "date": "2026-01-01"},
                {"row_id": 2, "text": "app crash", "sentiment": "negative", "operator": "A", "date": "2026-01-01"},
                {"row_id": 3, "text": "easy interface", "sentiment": "positive", "operator": "B", "date": "2026-01-02"},
                {"row_id": 4, "text": "hello", "sentiment": "neutral", "operator": "B", "date": "2026-01-02"},
            ]
        )
        self.enriched = enrich_reviews(self.frame)

    def test_english_multitopic_review(self):
        themes = detect_themes("The internet connection is slow and I cannot log in")
        self.assertIn("Связь и интернет", themes)
        self.assertIn("Вход и аккаунт", themes)

    def test_malay_multitopic_review(self):
        themes = detect_themes("Aplikasi sering crash dan saya tidak boleh log masuk")
        self.assertIn("Работа приложения", themes)
        self.assertIn("Вход и аккаунт", themes)

    def test_no_theme_fallback(self):
        self.assertEqual(detect_themes("Hello"), [NO_THEME])
        self.assertEqual(detect_themes(""), [NO_THEME])

    def test_enrich_adds_multiple_theme_tags(self):
        row = enrich_reviews(pd.DataFrame([{"text": "internet slow and cannot log in"}]))
        self.assertEqual(len(row.loc[0, "themes"]), 2)
        self.assertIn(";", row.loc[0, "theme"])

    def test_sentiment_summary_has_all_classes_and_shares(self):
        summary = sentiment_summary(self.enriched).set_index("sentiment")
        self.assertEqual(summary.loc["negative", "count"], 2)
        self.assertEqual(summary.loc["neutral", "count"], 1)
        self.assertEqual(summary.loc["positive", "count"], 1)
        self.assertAlmostEqual(summary.loc["negative", "share"], 0.5)
        self.assertEqual(set(summary.index), set(LABELS))

    def test_theme_summary_counts_each_review_once_per_theme(self):
        row = pd.DataFrame([{"text": "internet slow and cannot log in", "sentiment": "negative"}])
        summary = theme_summary(enrich_reviews(row)).set_index("theme")
        self.assertEqual(summary.loc["Связь и интернет", "count"], 1)
        self.assertEqual(summary.loc["Вход и аккаунт", "count"], 1)

    def test_negative_theme_summary_and_priority(self):
        summary = theme_summary(self.enriched, negative_only=True).set_index("theme")
        self.assertEqual(summary.loc["Связь и интернет", "count"], 1)
        self.assertEqual(summary.loc["Работа приложения", "count"], 1)
        priority = priority_theme(self.enriched)
        self.assertIsNotNone(priority)
        self.assertNotEqual(priority["theme"], NO_THEME)

    def test_operator_summary(self):
        summary = operator_summary(self.enriched).set_index("operator")
        self.assertEqual(summary.loc["A", "total"], 2)
        self.assertEqual(summary.loc["A", "negative"], 2)
        self.assertEqual(summary.loc["A", "negative_share"], 1.0)
        self.assertEqual(summary.loc["B", "negative"], 0)

    def test_date_summary(self):
        summary = date_summary(self.enriched).set_index("date")
        self.assertEqual(summary.loc["2026-01-01", "total"], 2)
        self.assertEqual(summary.loc["2026-01-01", "negative"], 2)
        self.assertEqual(summary.loc["2026-01-02", "positive"], 1)

    def test_combined_filters(self):
        filtered = filter_reviews(
            self.enriched,
            sentiment=["negative"],
            theme="Связь и интернет",
            operator="A",
            start_date=date(2026, 1, 1),
            end_date=date(2026, 1, 1),
            search="internet",
        )
        self.assertEqual(filtered["row_id"].tolist(), [1])

    def test_metadata_does_not_change_base_prediction_columns(self):
        classified = self.frame[["row_id", "text", "sentiment"]].copy()
        result = with_metadata(classified, self.frame)
        self.assertEqual(result[["row_id", "text", "sentiment"]].columns.tolist(), ["row_id", "text", "sentiment"])
        self.assertIn("operator", result.columns)
        self.assertIn("date", result.columns)
        self.assertIn("themes", result.columns)

    def test_missing_metadata_produces_empty_optional_summaries(self):
        plain = self.frame.drop(columns=["operator", "date"])
        self.assertTrue(operator_summary(plain).empty)
        self.assertTrue(date_summary(plain).empty)

    def test_empty_sentiment_summary_is_zero_safe(self):
        empty = self.enriched.iloc[0:0]
        summary = sentiment_summary(empty)
        self.assertTrue((summary["count"] == 0).all())
        self.assertTrue((summary["share"] == 0).all())

    def test_incomplete_streamlit_date_range_is_safe(self):
        day = date(2026, 1, 1)
        self.assertEqual(normalize_date_range((day,)), (day, day))
        self.assertEqual(normalize_date_range((day, date(2026, 1, 6))), (day, date(2026, 1, 6)))
        self.assertEqual(normalize_date_range(()), (None, None))
        start, end = normalize_date_range((day,))
        filtered = filter_reviews(self.enriched, start_date=start, end_date=end)
        self.assertEqual(filtered["row_id"].tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
