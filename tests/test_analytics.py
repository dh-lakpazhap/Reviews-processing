import unittest
import pandas as pd
from analytics import (
    analyze_batch, detect_topics, topic_summary, sentiment_summary,
    filter_reviews, provider_summary, daily_summary, export_detail, OTHER_TOPIC,
)
from core import predict_reviews


class StubModel:
    def predict(self, texts):
        self.seen = list(texts)
        return ["negative", "positive", "negative"][:len(texts)]


class AnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.raw = ('content,operator,date\n'
                    'Internet and payment failed,A,2026-12-01\n'
                    'Great app,B,2026-12-02\n'
                    'OTP error [x],A,invalid\n').encode()
        self.model = StubModel()
        self.result, self.detail = analyze_batch(self.model, self.raw)

    def test_contract_unchanged(self):
        pd.testing.assert_frame_equal(self.result, predict_reviews(StubModel(), self.raw))
        self.assertEqual(self.model.seen, ["Internet and payment failed", "Great app", "OTP error [x]"])
        self.assertEqual(list(self.result), ["row_id", "text", "sentiment"])

    def test_multilabel(self):
        self.assertIn("Связь и интернет", detect_topics("Internet and payment failed"))
        self.assertIn("Оплата и баланс", detect_topics("Internet and payment failed"))
        self.assertEqual(detect_topics("Nice"), (OTHER_TOPIC,))

    def test_counts_only_negative(self):
        counts = topic_summary(self.detail).set_index("Тема")
        self.assertEqual(int(counts.loc["Связь и интернет", "Жалоб"]), 1)
        self.assertEqual(int(counts.loc["Оплата и баланс", "Жалоб"]), 1)
        self.assertEqual(len(counts), 4)
        self.assertTrue(topic_summary(self.detail[self.detail.sentiment == "positive"]).empty)

    def test_sentiment_summary(self):
        stats = sentiment_summary(self.detail).set_index("sentiment")
        self.assertEqual(int(stats.loc["negative", "Количество"]), 2)
        self.assertEqual(int(stats.loc["neutral", "Количество"]), 0)
        self.assertAlmostEqual(stats["Доля"].sum(), 100)

    def test_filters(self):
        self.assertEqual(filter_reviews(self.detail, ["negative"], "Вход и аккаунт", "[x]", ["A"]).row_id.tolist(), [3])
        self.assertEqual(filter_reviews(self.detail, date_range=("2026-12-01", "2026-12-02")).row_id.tolist(), [1, 2])
        self.assertTrue(filter_reviews(self.detail, sentiments=[]).empty)

    def test_optional_metadata(self):
        stats = provider_summary(self.detail).set_index("Оператор")
        self.assertEqual(stats.loc["A", "Доля негатива"], 100)
        self.assertEqual(stats.loc["B", "Доля негатива"], 0)
        self.assertEqual(int(daily_summary(self.detail)["Количество"].sum()), 2)
        self.assertTrue(pd.isna(self.detail.loc[2, "date"]))

    def test_export_and_no_metadata(self):
        self.assertEqual(list(export_detail(self.detail)), ["row_id", "text", "sentiment", "topics", "provider", "date"])
        _, detail = analyze_batch(StubModel(), b"text\nHello\n")
        self.assertTrue(provider_summary(detail).empty)
        self.assertTrue(daily_summary(detail).empty)
        self.assertEqual(list(export_detail(detail)), ["row_id", "text", "sentiment", "topics"])

    def test_empty_summary(self):
        empty = self.detail.iloc[:0]
        self.assertEqual(sentiment_summary(empty)["Доля"].sum(), 0)
        self.assertTrue(provider_summary(empty).empty)
        self.assertTrue(daily_summary(empty).empty)

if __name__ == "__main__":
    unittest.main()
