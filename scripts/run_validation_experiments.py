"""Run the retrospective experiments on train/validation only.

This script never fits or predicts on test.  It writes a reproducible JSON
log containing configurations, full validation reports, confusion matrices,
timings, the selection rule and the selected experiment.

Usage:
    python scripts/run_validation_experiments.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

try:  # Support direct script execution and module execution.
    from .ml_common import (
        LABELS,
        SEED,
        load_clean,
        metrics,
        overlap_counts,
        sha256,
        split,
    )
    from .train_improved_model import build_selected_model
except ImportError:  # pragma: no cover - direct script execution
    from ml_common import LABELS, SEED, load_clean, metrics, overlap_counts, sha256, split
    from train_improved_model import build_selected_model


def word_model(
    weight=None,
    ngram_range=(1, 1),
    c=1.0,
    max_features=30000,
) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    min_df=2,
                    ngram_range=ngram_range,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, C=c, class_weight=weight)),
        ]
    )


def union_model(neutral_weight: float) -> Pipeline:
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
                    class_weight={"negative": 1.0, "neutral": neutral_weight, "positive": 1.0},
                ),
            ),
        ]
    )


def char_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=30000,
                    min_df=2,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def distribution(frame: pd.DataFrame) -> dict:
    counts = frame["sentiment"].value_counts()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run validation-only retrospective experiments")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON output (default: <root>/evidence/ml/experiment_log.json)",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or (root / "evidence" / "ml" / "experiment_log.json")

    df, csv_path = load_clean(root)
    train, validation, test = split(df)
    overlaps = overlap_counts(train, validation, test)
    if any(overlaps.values()):
        raise ValueError(f"Normalized text overlaps between splits: {overlaps}")

    neutral_weights = {label: 1.0 for label in LABELS}
    specs = [
        ("BASELINE-EXP02", "EXP-02: word unigrams, no class weight", "word unigrams; LR C=1.0; no class weight", lambda: word_model()),
        ("EXP-01", "Word bigrams, balanced", "word bigrams (1,2); LR C=1.0; balanced", lambda: word_model("balanced", (1, 2))),
        ("P3-W2", "Word unigrams, neutral weight=2", "word unigrams; LR C=1.0; neutral=2", lambda: word_model({**neutral_weights, "neutral": 2.0})),
        ("P3-W3", "Word unigrams, neutral weight=3", "word unigrams; LR C=1.0; neutral=3", lambda: word_model({**neutral_weights, "neutral": 3.0})),
        ("P3-W4", "Word unigrams, neutral weight=4", "word unigrams; LR C=1.0; neutral=4", lambda: word_model({**neutral_weights, "neutral": 4.0})),
        ("P3-W5", "Word unigrams, neutral weight=5", "word unigrams; LR C=1.0; neutral=5", lambda: word_model({**neutral_weights, "neutral": 5.0})),
        ("P3-W6", "Word unigrams, neutral weight=6", "word unigrams; LR C=1.0; neutral=6", lambda: word_model({**neutral_weights, "neutral": 6.0})),
        ("P3-CHAR", "Character features only", "char_wb (3,5); LR C=1.0; no class weight", char_model),
        ("P3-WC3", "Word+character union, neutral weight=3", "word (1,2) + char_wb (3,5); LR C=1.0; neutral=3", lambda: union_model(3.0)),
        ("P3-WC4", "Word+character union, neutral weight=4", "word (1,2) + char_wb (3,5); LR C=1.0; neutral=4", build_selected_model),
        ("CANDIDATE", "Word unigrams, neutral weight=4, C=0.5", "word unigrams; LR C=0.5; neutral=4", lambda: word_model({**neutral_weights, "neutral": 4.0}, c=0.5)),
    ]

    results = []
    candidate_model = None
    for experiment_id, name, config, factory in specs:
        started = time.time()
        model = factory()
        model.fit(train["content"], train["sentiment"])
        training_seconds = round(time.time() - started, 2)
        prediction = model.predict(validation["content"])
        result = metrics(validation["sentiment"], prediction)
        result.update(
            {
                "id": experiment_id,
                "name": name,
                "config": config,
                "training_seconds": training_seconds,
                "meets_recall_constraint": result["recall_negative"] >= 0.85,
                "selection_eligible": True,
            }
        )
        results.append(result)
        print(
            f"{experiment_id:14s} Macro-F1={result['macro_f1']:.4f} "
            f"RecallNeg={result['recall_negative']:.4f} "
            f"RecallNeu={result['recall_neutral']:.4f} ({training_seconds}s)",
            flush=True,
        )
        if experiment_id == "CANDIDATE":
            candidate_model = model
        else:
            del model

    # Diagnostic threshold experiment: validation only, and not deployable by
    # itself because the saved Pipeline would not apply this transformation.
    if candidate_model is None:
        raise RuntimeError("Candidate model was not trained for threshold diagnostic")
    probabilities = candidate_model.predict_proba(validation["content"])
    classes = list(candidate_model.classes_)
    adjusted = probabilities.copy()
    adjusted[:, classes.index("neutral")] *= 1.5
    threshold_prediction = np.asarray(classes)[np.argmax(adjusted, axis=1)]
    threshold_result = metrics(validation["sentiment"], threshold_prediction)
    threshold_result.update(
        {
            "id": "P3-THR",
            "name": "Candidate probabilities with neutral x1.5",
            "config": "Validation-only diagnostic; not a saved deployable Pipeline",
            "training_seconds": None,
            "meets_recall_constraint": threshold_result["recall_negative"] >= 0.85,
            "selection_eligible": False,
        }
    )
    results.append(threshold_result)
    print(
        f"P3-THR        Macro-F1={threshold_result['macro_f1']:.4f} "
        f"RecallNeg={threshold_result['recall_negative']:.4f} "
        f"RecallNeu={threshold_result['recall_neutral']:.4f}",
        flush=True,
    )
    del candidate_model

    eligible = [
        result
        for result in results
        if result["selection_eligible"] and result["meets_recall_constraint"]
    ]
    if not eligible:
        raise RuntimeError("No experiment satisfies Recall negative >= 0.85")
    selected = max(eligible, key=lambda result: result["macro_f1"])

    log = {
        "date": "2026-12-20",
        "method": "All fitting and prediction in this script use train and validation only; test is never predicted",
        "dataset": {"path": str(csv_path.relative_to(root)), "sha256": sha256(csv_path)},
        "versions": {
            "python": sys.version,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "seed": SEED,
            "stratify": "sentiment",
        },
        "overlaps_text_key": overlaps,
        "class_distribution_train": distribution(train),
        "class_distribution_validation": distribution(validation),
        "class_distribution_test": distribution(test),
        "selection_rule": "max validation Macro-F1 among deployable model variants with Recall negative >= 0.85",
        "selected": selected["id"],
        "selected_validation": {
            "macro_f1": selected["macro_f1"],
            "recall_negative": selected["recall_negative"],
            "recall_neutral": selected["recall_neutral"],
        },
        "target_macro_f1": 0.80,
        "target_recall_negative": 0.85,
        "validation_gap_to_target": {
            "macro_f1": round(selected["macro_f1"] - 0.80, 4),
            "note": "The target is not reached on validation. Test results are reported separately in improved_test_evidence.json and are not used for selection.",
        },
        "experiments": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"selected={selected['id']} Macro-F1={selected['macro_f1']:.4f}")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
