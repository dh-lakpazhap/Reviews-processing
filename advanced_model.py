"""ADV-23 sentiment ensemble.

A shared FeatureUnion contains:

* word TF-IDF (1--3 grams, 100000 features, sublinear TF)
* character TF-IDF (char_wb 2--5 grams, 150000 features, sublinear TF)

Two LinearSVC classifiers are fitted on that shared representation with
C=0.12 and C=0.06.  Each classifier receives its own class offsets.  The
adjusted decision scores are combined with weights 0.75/0.25, followed by
the final ensemble offset.  Class vectors use negative, neutral, positive
order.

The class is kept in a repository module so joblib can reload the saved model
from Streamlit and from the training scripts.
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

LABELS = ["negative", "neutral", "positive"]


class ADV23Ensemble:
    """Two LinearSVC models over a shared word+character feature union."""

    def __init__(self):
        self.feature_union = None
        self.classifiers = []
        self.classes_ = np.asarray(LABELS, dtype=object)
        self.model_weights = np.asarray([0.75, 0.25], dtype=float)
        self.model_biases = (
            np.asarray([0.0, 0.925, 0.25], dtype=float),
            np.asarray([0.0, 1.0, 0.3], dtype=float),
        )
        self.final_offset = np.asarray([0.0, 0.0, -0.025], dtype=float)

    @staticmethod
    def _make_feature_union() -> FeatureUnion:
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 3),
                        max_features=100000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        max_features=150000,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )

    def fit(self, texts, labels):
        """Fit the shared features and both classifiers on train only."""
        texts = list(texts)
        labels = np.asarray(labels)
        if not texts:
            raise ValueError("Cannot fit ADV-23 with an empty training set")
        if set(labels) != set(LABELS):
            raise ValueError(f"ADV-23 requires all classes: {LABELS}")

        self.feature_union = self._make_feature_union()
        features = self.feature_union.fit_transform(texts)
        self.classifiers = [
            LinearSVC(C=0.12, max_iter=5000, random_state=42),
            LinearSVC(C=0.06, max_iter=5000, random_state=42),
        ]
        for classifier in self.classifiers:
            classifier.fit(features, labels)
        self.classes_ = np.asarray(LABELS, dtype=object)
        return self

    @staticmethod
    def _align_scores(scores, classes) -> np.ndarray:
        """Align classifier score columns to negative/neutral/positive."""
        scores = np.asarray(scores, dtype=float)
        if scores.ndim == 1:
            raise ValueError("ADV-23 expects three-class decision scores")
        aligned = np.zeros((scores.shape[0], len(LABELS)), dtype=float)
        for source_index, label in enumerate(classes):
            if label not in LABELS:
                raise ValueError(f"Unknown class label: {label}")
            aligned[:, LABELS.index(label)] = scores[:, source_index]
        return aligned

    def decision_function(self, texts):
        """Return adjusted ensemble decision scores in canonical class order."""
        if self.feature_union is None or len(self.classifiers) != 2:
            raise ValueError("ADV-23 must be fitted before prediction")
        features = self.feature_union.transform(list(texts))
        adjusted = []
        for classifier, bias in zip(self.classifiers, self.model_biases):
            scores = self._align_scores(classifier.decision_function(features), classifier.classes_)
            adjusted.append(scores + bias)
        return (
            self.model_weights[0] * adjusted[0]
            + self.model_weights[1] * adjusted[1]
            + self.final_offset
        )

    def predict(self, texts):
        scores = self.decision_function(texts)
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, texts):
        """Provide softmax scores for optional diagnostics, not for tuning."""
        scores = self.decision_function(texts)
        scores = scores - np.max(scores, axis=1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities
