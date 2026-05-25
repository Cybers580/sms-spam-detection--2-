#!/usr/bin/env python3
"""
Train a Week-6-compatible TF–IDF + calibrated logistic bundle for the web app.

Writes:
  models/week6/week6_calibrated_lr.joblib
  models/week6/week6_manifest.json

Uses the same text cleaning as `src/sms_scoring_text.py` (Kaggle Week 6 notebook).

Usage (from repo root):
  python scripts/train_scoring_bundle.py
  python scripts/train_scoring_bundle.py --csv /path/to/combined_dataset.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kaggle_paths import resolve_combined_dataset_csv  # noqa: E402
from src.sms_scoring_text import clean_sms_for_week6_bundle  # noqa: E402

RANDOM_STATE = 42
TFIDF_MAX = 6000
CALIB_CV = 3
FBETA_SPAM = 2.0


def standardize_sms_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff").lower().replace(" ", "_") for c in df.columns]
    text_names = ("text", "message", "sms", "content", "body", "v2")
    target_names = ("target", "label", "class", "category", "v1")
    tc = next((c for c in text_names if c in df.columns), None)
    yc = next((c for c in target_names if c in df.columns), None)
    if tc is None or yc is None:
        raise ValueError("Need text+label columns: " + str(list(df.columns)))
    return df[[tc, yc]].rename(columns={tc: "text", yc: "target"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=None, help="combined_dataset.csv (default: kagglehub / Kaggle path)")
    args = ap.parse_args()

    out_dir = ROOT / "models" / "week6"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = resolve_combined_dataset_csv(args.csv)
    print("Loading", csv_path)
    raw = pd.read_csv(csv_path)
    df = standardize_sms_columns(raw)
    df["clean_text"] = df["text"].map(clean_sms_for_week6_bundle)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    le = LabelEncoder()
    df["y"] = le.fit_transform(df["target"].astype(str).str.lower())
    print("Classes:", list(le.classes_), "rows:", len(df))

    X_txt = df["clean_text"].values
    y = df["y"].values
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_txt, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
    )

    vec = TfidfVectorizer(
        max_features=TFIDF_MAX, ngram_range=(1, 2), min_df=1, sublinear_tf=True
    )
    Xtr = vec.fit_transform(X_train)
    Xva = vec.transform(X_val)
    Xte = vec.transform(X_test)

    base = LogisticRegression(
        max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE, solver="saga"
    )
    cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=CALIB_CV)
    cal.fit(Xtr, y_train)

    p_val = cal.predict_proba(Xva)[:, 1]
    p_test = cal.predict_proba(Xte)[:, 1]
    print("Val AUC", round(roc_auc_score(y_val, p_val), 4))

    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p_val >= t).astype(int)
        f = fbeta_score(y_val, pred, beta=FBETA_SPAM, pos_label=1, zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    print("Chosen threshold", round(best_t, 4), "val Fβ(spam)", round(best_f, 4))

    pred_test = (p_test >= best_t).astype(int)
    print("Test AUC", round(roc_auc_score(y_test, p_test), 4))

    bundle_path = out_dir / "week6_calibrated_lr.joblib"
    joblib.dump({"vectorizer": vec, "calibrated_lr": cal}, bundle_path)

    manifest = {
        "random_state": RANDOM_STATE,
        "ensemble_w_lr": 1.0,
        "ensemble_w_hf": 0.0,
        "decision_threshold": float(best_t),
        "fbeta_spam": float(FBETA_SPAM),
        "classes": [str(c).lower() for c in le.classes_],
        "use_distilbert": False,
        "tfidf_max_features": TFIDF_MAX,
        "note": "trained locally via scripts/train_scoring_bundle.py",
    }
    manifest_path = out_dir / "week6_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Saved:", bundle_path, manifest_path)


if __name__ == "__main__":
    main()
