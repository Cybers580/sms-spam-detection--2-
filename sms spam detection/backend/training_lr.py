"""Train calibrated LR on researcher-uploaded CSV (Week-6-compatible text cleaning)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.sms_scoring_text import clean_sms_for_week6_bundle


def _standardize_columns(df: pd.DataFrame, text_col: str, label_col: str) -> pd.DataFrame:
    df = df.copy()
    lower = {str(c).strip().lstrip("\ufeff").lower().replace(" ", "_"): c for c in df.columns}
    tkey = text_col.strip().lower()
    ykey = label_col.strip().lower()
    if tkey not in lower or ykey not in lower:
        raise ValueError(
            f"Columns not found. Have {list(df.columns)}; need text='{text_col}' label='{label_col}'"
        )
    tc, yc = lower[tkey], lower[ykey]
    out = df[[tc, yc]].rename(columns={tc: "text", yc: "target"})
    return out


def run_lr_experiment(
    csv_path: Path,
    artifact_dir: Path,
    text_column: str = "text",
    label_column: str = "target",
    random_state: int = 42,
    tfidf_max: int = 6000,
    test_holdout_fraction: float = 0.3,
    validation_fraction_of_holdout: float = 0.5,
    lr_max_iter: int = 2500,
) -> dict:
    """Train TF-IDF + calibrated LR, save bundle + manifest, return metrics dict."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path)
    df = _standardize_columns(raw, text_column, label_column)
    df["clean_text"] = df["text"].map(clean_sms_for_week6_bundle)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    df = df[df["target"].notna()].reset_index(drop=True)
    if len(df) < 20:
        raise ValueError("Need at least ~20 rows after cleaning.")

    le = LabelEncoder()
    df["y"] = le.fit_transform(df["target"].astype(str).str.lower())

    X_txt = df["clean_text"].values
    y = df["y"].values
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_txt,
        y,
        test_size=min(0.49, max(0.1, float(test_holdout_fraction))),
        stratify=y,
        random_state=random_state,
    )
    vfrac = min(0.49, max(0.1, float(validation_fraction_of_holdout)))
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=vfrac, stratify=y_temp, random_state=random_state
    )

    vec = TfidfVectorizer(
        max_features=tfidf_max, ngram_range=(1, 2), min_df=1, sublinear_tf=True
    )
    Xtr = vec.fit_transform(X_train)
    Xva = vec.transform(X_val)
    Xte = vec.transform(X_test)

    base = LogisticRegression(
        max_iter=int(lr_max_iter),
        class_weight="balanced",
        random_state=random_state,
        solver="saga",
    )
    cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=min(3, len(np.unique(y_train))))
    cal.fit(Xtr, y_train)

    spam_idx = list(le.classes_).index("spam") if "spam" in list(le.classes_) else 1

    p_val = cal.predict_proba(Xva)[:, spam_idx]
    p_test = cal.predict_proba(Xte)[:, spam_idx]

    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        pred = (p_val >= t).astype(int)
        f = fbeta_score(y_val, pred, beta=2.0, pos_label=spam_idx, zero_division=0)
        if f > best_f:
            best_f, best_t = f, t

    pred_val = (p_val >= best_t).astype(int)
    pred_test = (p_test >= best_t).astype(int)

    target_names = [str(x) for x in le.classes_]
    report_val = classification_report(y_val, pred_val, target_names=target_names, output_dict=True)
    report_test = classification_report(y_test, pred_test, target_names=target_names, output_dict=True)
    cm_test = confusion_matrix(y_test, pred_test).tolist()

    fn_mask = (y_test == spam_idx) & (pred_test == 0)
    fp_mask = (y_test != spam_idx) & (pred_test == 1)
    fn_samples = [str(X_test[i])[:200] for i in np.where(fn_mask)[0][:15]]
    fp_samples = [str(X_test[i])[:200] for i in np.where(fp_mask)[0][:15]]

    spam_words: Counter[str] = Counter()
    for t in X_train[y_train == spam_idx]:
        for w in re.findall(r"[a-z]{3,}", str(t).lower()):
            spam_words[w] += 1
    top_spam_terms = [w for w, _ in spam_words.most_common(30)]

    bundle_path = artifact_dir / "week6_calibrated_lr.joblib"
    joblib.dump({"vectorizer": vec, "calibrated_lr": cal}, bundle_path)

    manifest = {
        "random_state": random_state,
        "ensemble_w_lr": 1.0,
        "ensemble_w_hf": 0.0,
        "decision_threshold": float(best_t),
        "fbeta_spam": 2.0,
        "classes": [str(c).lower() for c in le.classes_],
        "use_distilbert": False,
        "tfidf_max_features": tfidf_max,
        "note": "trained in-app (researcher experiment)",
    }
    manifest_path = artifact_dir / "week6_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "val_auc": float(roc_auc_score(y_val, p_val)),
        "test_auc": float(roc_auc_score(y_test, p_test)),
        "threshold": float(best_t),
        "classification_report_val": report_val,
        "classification_report_test": report_test,
        "confusion_matrix_test": cm_test,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "target_names": target_names,
        "spam_index": spam_idx,
        "bundle_path": str(bundle_path),
        "manifest_path": str(manifest_path),
        "false_negatives_sample": fn_samples,
        "false_positives_sample": fp_samples,
        "top_spam_terms_train": top_spam_terms,
    }
