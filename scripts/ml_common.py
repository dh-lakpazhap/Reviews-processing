"""Shared, deterministic data and metrics helpers for the ML scripts.

The split is reconstructed from baseline.ipynb.  No helper in this module
fits a model or reads labels from a prediction input.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
SEED = 42
DATASET_RELATIVE = Path(
    "datasets/ammarhezamahmed/malaysian-telecommunication-google-play-reviews/"
    "versions/1/Malaysian_Telecommunication_Google Play_reviews.csv"
)


def dataset_path(root: Path) -> Path:
    """Return the known corpus, with a clear error for an ambiguous checkout."""
    exact = root / DATASET_RELATIVE
    if exact.exists():
        return exact
    candidates = sorted(root.glob("datasets/**/*.csv"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected one dataset CSV under {root / 'datasets'}; found {len(candidates)}"
        )
    return candidates[0]


def load_clean(root: Path) -> tuple[pd.DataFrame, Path]:
    """Reproduce the cleaning and de-duplication in baseline.ipynb."""
    csv_path = dataset_path(root)
    data = pd.read_csv(csv_path)
    df = data[["content", "score"]].dropna().copy()
    df["content"] = df["content"].str.strip()
    df = df[df["content"].ne("") & df["score"].isin([1, 2, 3, 4, 5])].copy()
    df["sentiment"] = df["score"].map(
        {1: "negative", 2: "negative", 3: "neutral", 4: "positive", 5: "positive"}
    )
    df["text_key"] = df["content"].str.casefold().str.replace(
        r"\s+", " ", regex=True
    )
    df = df[df["text_key"] != "#name?"].copy()
    counts = df.groupby("text_key")["sentiment"].nunique()
    df = df[~df["text_key"].isin(counts[counts > 1].index)].drop_duplicates("text_key").copy()
    return df, csv_path


def split(df: pd.DataFrame):
    """Reproduce the 70/15/15 stratified split with seed 42."""
    train, remaining = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["sentiment"]
    )
    validation, test = train_test_split(
        remaining,
        test_size=0.50,
        random_state=SEED,
        stratify=remaining["sentiment"],
    )
    return train, validation, test


def overlap_counts(train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame) -> dict:
    return {
        "train_val": len(set(train["text_key"]) & set(validation["text_key"])),
        "train_test": len(set(train["text_key"]) & set(test["text_key"])),
        "val_test": len(set(validation["text_key"]) & set(test["text_key"])),
    }


def metrics(y_true, y_pred) -> dict:
    """Return full per-class metrics and a fixed-label confusion matrix."""
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "macro_f1": report["macro avg"]["f1-score"],
        "recall_negative": report["negative"]["recall"],
        "precision_negative": report["negative"]["precision"],
        "recall_neutral": report["neutral"]["recall"],
        "f1_neutral": report["neutral"]["f1-score"],
        "recall_positive": report["positive"]["recall"],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": report,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_keys_sha256(keys) -> str:
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()

