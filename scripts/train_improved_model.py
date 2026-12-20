"""Train the model selected by the retrospective validation experiments.

Selected configuration (P3-WC4):
  word TF-IDF (20,000 features, bigrams) + character TF-IDF (20,000 features,
  char_wb 3--5) + LogisticRegression(C=1.0, neutral class weight=4).

The selection is performed by scripts/run_validation_experiments.py using
only train/validation data.  This script fits on train only.  Test evaluation
is optional and is always a repeated evaluation of the existing test split,
not a new independent holdout.

Usage:
    python scripts/train_improved_model.py
    python scripts/train_improved_model.py --evaluate-test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

try:  # Support both `python scripts/...` and `python -m scripts....`.
    from .ml_common import (
        SEED,
        load_clean,
        metrics,
        overlap_counts,
        sha256,
        split,
        text_keys_sha256,
    )
except ImportError:  # pragma: no cover - direct script execution
    from ml_common import (
        SEED,
        load_clean,
        metrics,
        overlap_counts,
        sha256,
        split,
        text_keys_sha256,
    )


def build_selected_model() -> Pipeline:
    """Build P3-WC4, the validation winner under the retrospective rule."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(max_features=20000, min_df=2, ngram_range=(1, 2)),
            ),
            (
                "char",
                TfidfVectorizer(
                    max_features=20000,
                    min_df=2,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                ),
            ),
        ]
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=1.0,
                    class_weight={"negative": 1.0, "neutral": 4.0, "positive": 1.0},
                ),
            ),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the validation-selected sentiment model")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Model output path (default: <root>/sentiment_model.joblib)",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate once on the existing test split and write evidence JSON",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output = (args.output or (root / "sentiment_model.joblib")).resolve()
    df, csv_path = load_clean(root)
    train, validation, test = split(df)
    overlaps = overlap_counts(train, validation, test)
    if any(overlaps.values()):
        raise ValueError(f"Normalized text overlaps between splits: {overlaps}")
    print(f"train={len(train)} validation={len(validation)} test={len(test)} overlaps={overlaps}")

    model = build_selected_model()
    started = time.time()
    model.fit(train["content"], train["sentiment"])
    train_seconds = round(time.time() - started, 2)
    validation_metrics = metrics(validation["sentiment"], model.predict(validation["content"]))
    print(
        "validation "
        f"Macro-F1={validation_metrics['macro_f1']:.4f} "
        f"RecallNeg={validation_metrics['recall_negative']:.4f} "
        f"RecallNeu={validation_metrics['recall_neutral']:.4f}"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print(f"saved to {output}")

    evidence = {
        "date": datetime.now(timezone.utc).isoformat(),
        "method": (
            "Trained on train only. P3-WC4 was selected by validation Macro-F1 "
            "among variants with Recall negative >= 0.85; optional test evaluation is repeated."
        ),
        "selected_experiment": "P3-WC4",
        "selection_rule": "max validation Macro-F1 among model variants with Recall negative >= 0.85",
        "config": {
            "features": "FeatureUnion(word TF-IDF 20000 (1,2), char_wb TF-IDF 20000 (3,5))",
            "classifier": "LogisticRegression(max_iter=1000, C=1.0, class_weight={negative:1, neutral:4, positive:1})",
        },
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "seed": SEED,
        },
        "overlaps_text_key": overlaps,
        "validation": validation_metrics,
        "train_seconds": train_seconds,
        "model_sha256": sha256(output),
        "dataset_sha256": sha256(csv_path),
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "limitation": (
            "Selection uses validation only. The test split was already used for baseline "
            "reporting and exploratory development checks; this is a repeated evaluation, "
            "not a new independent sample. No test-based parameter selection is performed "
            "by this script."
        ),
    }

    if args.evaluate_test:
        test_pred = model.predict(test["content"])
        test_metrics = metrics(test["sentiment"], test_pred)
        tp = int(((test["sentiment"] == "negative") & (test_pred == "negative")).sum())
        fn = int(((test["sentiment"] == "negative") & (test_pred != "negative")).sum())
        evidence["test"] = test_metrics
        evidence["TP_negative"] = tp
        evidence["FN_negative"] = fn
        evidence["negative_support"] = tp + fn
        evidence["test_text_keys_sha256"] = text_keys_sha256(test["text_key"])
        evidence["gap_to_target"] = {
            "macro_f1": round(test_metrics["macro_f1"] - 0.80, 4),
            "recall_negative_margin": round(test_metrics["recall_negative"] - 0.85, 4),
            "target_macro_f1_reached": test_metrics["macro_f1"] >= 0.80,
            "target_recall_negative_reached": test_metrics["recall_negative"] >= 0.85,
        }
        out_path = root / "evidence" / "ml" / "improved_test_evidence.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"test Macro-F1={test_metrics['macro_f1']:.4f} "
            f"RecallNeg={test_metrics['recall_negative']:.4f} "
            f"RecallNeu={test_metrics['recall_neutral']:.4f}"
        )
        print(f"wrote {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
