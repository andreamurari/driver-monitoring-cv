"""How much does the detection metadata vector know on its own? (day 9, step B)

A logistic regression on the 30 metadata numbers only, no image. Train drivers to fit,
validation drivers to evaluate; the test set is not used. Runs in seconds on CPU, before
any GPU time is spent on the two-branch model.

Prediction (reports/experiments.md, day 9): good on c1-c4 (phone) and c6 (cup), confused
among c0, c5, c7, c8, c9 (no object of their own).

Usage:
    python scripts/meta_only_baseline.py

Writes reports/metrics/meta_only_logreg_val_detail.json and
reports/figures/confusion_meta_only_logreg.png, in the same format as dms.evaluate, so the
numbers sit next to the image baseline's.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dms.data.dataset import CLASSES
from dms.data.meta import feature_names, load_meta_features
from dms.data.splits import load_driver_list, load_splits
from dms.evaluate import compute_metrics, plot_confusion

NAME = "meta_only_logreg"


def make_xy(df: pd.DataFrame, meta: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """X (n, 30) from the metadata file, y (n,) class indices, in the order of df."""
    X = np.stack([meta[img] for img in df["img"]])
    y = df["classname"].map(CLASSES.index).to_numpy()
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/driver_imgs_list.csv")
    parser.add_argument("--splits", default="splits.json")
    parser.add_argument("--meta", default="data/detections/meta_yolo11n_batch2_s0.npz")
    args = parser.parse_args()

    df = load_driver_list(args.csv)
    splits = load_splits(args.splits)
    meta = load_meta_features(args.meta)

    # Whole drivers from splits.json (lists of subject codes); the test split is not used
    train = df[df["subject"].isin(splits["train"])]
    val = df[df["subject"].isin(splits["val"])].reset_index(drop=True)
    X_tr, y_tr = make_xy(train, meta)
    X_va, y_va = make_xy(val, meta)

    # Scaler fitted on train only, inside the pipeline. C stays at its default: choosing it
    # on validation would be selection on validation (a GroupKFold by driver on train would
    # be the clean way, if needed later).
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_va)  # columns follow model.classes_ = 0..9
    assert list(model[-1].classes_) == list(range(len(CLASSES)))

    # Same metrics as dms.evaluate: comparable with the image baseline
    preds = val[["subject"]].assign(y_true=y_va, y_pred=probs.argmax(axis=1))
    metrics = compute_metrics(preds, probs)
    print(f"{NAME}: {len(train)} train / {len(val)} val images, {X_tr.shape[1]} features")
    print(f"accuracy {metrics['accuracy']:.3f} | macro-F1 {metrics['macro_f1']:.3f} | "
          f"log-loss {metrics['log_loss']:.4f}")
    print("recall per class:",
          {c: round(metrics["per_class"][c]["recall"], 3) for c in CLASSES})

    out = Path("reports/metrics") / f"{NAME}_val_detail.json"
    out.write_text(json.dumps(metrics, indent=2))
    fig = Path("reports/figures") / f"confusion_{NAME}.png"
    plot_confusion(metrics["confusion"], f"{NAME} (validation)", fig)
    print(f"saved: {out}, {fig}")

    # Reading the model: one coefficient per (class, feature). They are comparable across
    # features only because the scaler gave every feature variance 1.
    names = feature_names()
    for c in ["c1", "c6", "c9"]:
        coef = model[-1].coef_[CLASSES.index(c)]
        top = np.argsort(coef)[-3:][::-1]  # the 3 largest coefficients, largest first
        print(f"top features for {c}: " + ", ".join(f"{names[i]} {coef[i]:+.2f}" for i in top))


if __name__ == "__main__":
    main()
