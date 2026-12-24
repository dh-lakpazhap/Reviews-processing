"""Train and evaluate the ADV-23 ensemble.

By default this script fits on train and evaluates only on validation.  Pass
--evaluate-test to perform the single, explicitly requested test evaluation and
write evidence/ml/advanced_model_evidence.json.

Usage:
    python scripts/train_advanced_model.py --output /tmp/adv23_validation.joblib
    python scripts/train_advanced_model.py --evaluate-test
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

# Direct script execution puts scripts/ on sys.path, not necessarily the repo
# root.  ADV23Ensemble lives in advanced_model.py at the repository root.
DEFAULT_ROOT = Path(__file__).resolve().parents[1]
if str(DEFAULT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_ROOT))

from advanced_model import ADV23Ensemble  # noqa: E402

try:  # Support direct script execution and module execution.
    from .ml_common import (  # noqa: E402
        SEED,
        load_clean,
        metrics,
        overlap_counts,
        sha256,
        split,
        text_keys_sha256,
    )
except ImportError:  # pragma: no cover - direct script execution
    from ml_common import (  # noqa: E402
        SEED,
        load_clean,
        metrics,
        overlap_counts,
        sha256,
        split,
        text_keys_sha256,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate ADV-23")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate once on the existing test split and write ADV-23 evidence",
    )
    parser.add_argument("--evidence", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    output = (args.output or (root / "sentiment_model.joblib")).resolve()
    evidence_path = args.evidence or (root / "evidence" / "ml" / "advanced_model_evidence.json")
    df, csv_path = load_clean(root)
    train, validation, test = split(df)
    overlaps = overlap_counts(train, validation, test)
    if any(overlaps.values()):
        raise ValueError(f"Normalized text overlaps between splits: {overlaps}")
    print(f"train={len(train)} validation={len(validation)} test={len(test)} overlaps={overlaps}")

    model = ADV23Ensemble()
    started = time.time()
    model.fit(train["content"], train["sentiment"])
    train_seconds = round(time.time() - started, 2)
    validation_prediction = model.predict(validation["content"])
    validation_metrics = metrics(validation["sentiment"], validation_prediction)
    print(
        f"validation Macro-F1={validation_metrics['macro_f1']:.6f} "
        f"RecallNeg={validation_metrics['recall_negative']:.6f} "
        f"RecallNeu={validation_metrics['recall_neutral']:.6f}"
    )
    word_features = len(model.feature_union.transformer_list[0][1].vocabulary_)
    char_features = len(model.feature_union.transformer_list[1][1].vocabulary_)
    print(f"word features={word_features} char features={char_features}")

    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output, compress=3)
    print(f"saved to {output}")

    if not args.evaluate_test:
        return 0

    test_prediction = model.predict(test["content"])
    test_metrics = metrics(test["sentiment"], test_prediction)
    tp = int(((test["sentiment"] == "negative") & (test_prediction == "negative")).sum())
    fn = int(((test["sentiment"] == "negative") & (test_prediction != "negative")).sum())
    evidence = {
        "date": datetime.now(timezone.utc).isoformat(),
        "model": "ADV-23",
        "method": (
            "Fixed ADV-23 configuration; fit on train only; validation used for parameter "
            "selection; optional test evaluation is repeated and is not an independent holdout."
        ),
        "selection_rule": "validation-only parameter selection; Recall negative >= 0.85 is mandatory",
        "config": {
            "features": "shared FeatureUnion(word + char)",
            "architecture_approval": (
                "The requester explicitly approved the shared FeatureUnion for this iteration; "
                "it supersedes the original separate-pipeline wording. Validation-only selection "
                "and all quality targets remain unchanged."
            ),
            "word_tfidf": {
                "ngram_range": [1, 3], "max_features": 100000, "min_df": 2, "sublinear_tf": True,
            },
            "char_tfidf": {
                "analyzer": "char_wb", "ngram_range": [2, 5], "max_features": 150000,
                "min_df": 2, "sublinear_tf": True,
            },
            "classifiers": [
                {"type": "LinearSVC", "C": 0.12, "weight": 0.75, "class_offsets": [0, 0.925, 0.25]},
                {"type": "LinearSVC", "C": 0.06, "weight": 0.25, "class_offsets": [0, 1.0, 0.3]},
            ],
            "ensemble_final_offset": [0, 0, -0.025],
            "class_order": ["negative", "neutral", "positive"],
        },
        "split": {"train": len(train), "validation": len(validation), "test": len(test), "seed": SEED},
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
        "test": test_metrics,
        "TP_negative": tp,
        "FN_negative": fn,
        "negative_support": tp + fn,
        "test_text_keys_sha256": text_keys_sha256(test["text_key"]),
        "gap_to_target": {
            "macro_f1": round(test_metrics["macro_f1"] - 0.80, 6),
            "recall_negative_margin": round(test_metrics["recall_negative"] - 0.85, 6),
            "target_macro_f1_reached": test_metrics["macro_f1"] >= 0.80,
            "target_recall_negative_reached": test_metrics["recall_negative"] >= 0.85,
        },
        "limitation": (
            "The test split was already used for baseline and exploratory development checks. "
            "This is a repeated evaluation, not a new independent sample. No test-based parameter "
            "selection is performed by this script."
        ),
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"test Macro-F1={test_metrics['macro_f1']:.6f} "
        f"RecallNeg={test_metrics['recall_negative']:.6f} "
        f"RecallNeu={test_metrics['recall_neutral']:.6f}"
    )
    print(f"wrote {evidence_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
