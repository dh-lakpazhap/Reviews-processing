"""Evaluate the saved model on the reconstructed baseline split without training.

The split is reconstructed from baseline.ipynb.  This script loads
sentiment_model.joblib, predicts on test, and writes an evidence JSON.  It
never fits or tunes a model.

Usage:
    python scripts/evaluate_ml.py [--root PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

try:  # Support direct script execution and module execution.
    from .ml_common import (
        LABELS,
        SEED,
        load_clean,
        metrics,
        sha256,
        split,
        text_keys_sha256,
    )
except ImportError:  # pragma: no cover - direct script execution
    from ml_common import LABELS, SEED, load_clean, metrics, sha256, split, text_keys_sha256


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the saved model on the reconstructed baseline split without training"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    # ADV-23 is a repository module; direct script execution does not
    # necessarily put the repository root on sys.path.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    df, csv_path = load_clean(root)
    train, validation, test = split(df)

    model = joblib.load(root / "sentiment_model.joblib")
    prediction = model.predict(test["content"])
    report = metrics(test["sentiment"], prediction)
    tp = int(((test["sentiment"] == "negative") & (prediction == "negative")).sum())
    fn = int(((test["sentiment"] == "negative") & (prediction != "negative")).sum())

    output = {
        "date": datetime.now(timezone.utc).isoformat(),
        "method": "Reconstructed existing split from baseline code; loaded saved model, no fitting or tuning",
        "split": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
            "seed": SEED,
        },
        "TP_negative": tp,
        "FN_negative": fn,
        "negative_support": tp + fn,
        "recall_negative": tp / (tp + fn),
        "macro_f1": report["macro_f1"],
        "labels": LABELS,
        "confusion_matrix": report["confusion_matrix"],
        "classification_report": report["classification_report"],
        "model_sha256": sha256(root / "sentiment_model.joblib"),
        "dataset_sha256": sha256(csv_path),
        "test_text_keys_sha256": text_keys_sha256(test["text_key"]),
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "limitation": (
            "Repeated evaluation of an existing test split; not a new independent sample. "
            "The historical per-row split manifest is absent; the split was reconstructed "
            "from source data and baseline code."
        ),
    }
    destination = args.output or (root / "evidence" / "ml_test_evidence_rerun.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
