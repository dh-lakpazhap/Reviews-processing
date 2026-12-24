import unittest
from pathlib import Path

import joblib
import numpy as np

from core import predict_reviews

ROOT = Path(__file__).resolve().parents[1]


class AdvancedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = joblib.load(ROOT / "sentiment_model.joblib")

    def test_adv23_configuration(self):
        word = self.model.feature_union.transformer_list[0][1]
        char = self.model.feature_union.transformer_list[1][1]
        self.assertEqual(word.ngram_range, (1, 3))
        self.assertEqual(word.max_features, 100000)
        self.assertEqual(word.min_df, 2)
        self.assertTrue(word.sublinear_tf)
        self.assertEqual(char.analyzer, "char_wb")
        self.assertEqual(char.ngram_range, (2, 5))
        self.assertEqual(char.max_features, 150000)
        self.assertEqual(char.min_df, 2)
        self.assertTrue(char.sublinear_tf)
        self.assertEqual([clf.C for clf in self.model.classifiers], [0.12, 0.06])
        self.assertEqual(self.model.model_weights.tolist(), [0.75, 0.25])
        self.assertEqual(self.model.model_biases[0].tolist(), [0, 0.925, 0.25])
        self.assertEqual(self.model.model_biases[1].tolist(), [0, 1.0, 0.3])
        self.assertEqual(self.model.final_offset.tolist(), [0, 0, -0.025])

    def test_demo_predictions_use_model_and_preserve_export_contract(self):
        raw = (ROOT / "examples" / "dashboard_demo.csv").read_bytes()
        result = predict_reviews(self.model, raw)
        self.assertEqual(len(result), 36)
        self.assertEqual(result.columns.tolist(), ["row_id", "text", "sentiment"])
        self.assertTrue(set(result["sentiment"]).issubset({"negative", "neutral", "positive"}))

    def test_decision_scores_and_probabilities(self):
        texts = ["internet is slow", "the app works well", "I cannot log in"]
        scores = self.model.decision_function(texts)
        probabilities = self.model.predict_proba(texts)
        self.assertEqual(scores.shape, (3, 3))
        self.assertEqual(probabilities.shape, (3, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


if __name__ == "__main__":
    unittest.main()
