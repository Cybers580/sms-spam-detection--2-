"""
SMS spam preprocessing pipeline: cleaning, deduplication, domain features,
outlier capping (IQR, train-fitted), scaling, label encoding, TF-IDF, and splits.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


RANDOM_STATE = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", re.I)
# Smishing / social-engineering cue words (cybersecurity-focused lexicon)
SMISHING_TERMS_RE = re.compile(
    r"\b(?:win|winner|won|free|urgent|prize|reward|click|verify|verification|password|"
    r"account|otp|bank|paypal|bitcoin|congratulations|limited\s+time|act\s+now|expires|"
    r"today\s+only|suspended|locked|immediately|risk|unusual\s+activity|tax\s+refund|"
    r"package|delivery|customs|invoice|[\d*]{4,})\b",
    re.I,
)
# Sequences of 10+ digits (fake case IDs, links codes, “call this number” style)
LONG_DIGIT_RUN_RE = re.compile(r"\d{10,}")


NUMERIC_FEATURE_COLS = [
    "char_len",
    "word_count",
    "digit_count",
    "upper_ratio",
    "exclaim_count",
    "url_count",
    "email_count",
    "smishing_term_hits",
    "long_digit_run_count",
    "non_alnum_ratio",
]


class IQRCapper(BaseEstimator, TransformerMixin):
    """Winsorize numeric columns using IQR bounds fitted on training data."""

    def __init__(self, columns: list[str] | None = None, k: float = 1.5):
        self.columns = columns
        self.k = k
        self.bounds_: dict[str, tuple[float, float]] = {}

    def fit(self, X: pd.DataFrame, y: None = None):
        cols = self.columns or [c for c in NUMERIC_FEATURE_COLS if c in X.columns]
        for c in cols:
            s = pd.to_numeric(X[c], errors="coerce")
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            lo = q1 - self.k * iqr
            hi = q3 + self.k * iqr
            self.bounds_[c] = (lo, hi)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c, (lo, hi) in self.bounds_.items():
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce").clip(lo, hi)
        return out


def clean_label(raw: Any) -> str | None:
    if pd.isna(raw):
        return None
    s = str(raw).strip().lower()
    if s in ("spam", "ham"):
        return s
    return None


def normalize_text_unicode(raw: Any) -> str:
    """Whitespace + Unicode normalization only (preserves case for engineering)."""
    if pd.isna(raw):
        return ""
    t = unicodedata.normalize("NFKC", str(raw))
    t = t.strip()
    t = re.sub(r"\s+", " ", t)
    return t


def clean_sms_text(text_norm: str) -> str:
    """Lowercased text for TF-IDF and consistent token matching."""
    return (text_norm or "").lower()


def engineer_domain_numeric_features(
    frame: pd.DataFrame,
    text_col: str = "clean_text",
    case_preserved_col: str | None = None,
) -> pd.DataFrame:
    """Add cybersecurity-oriented numeric signals from text."""
    out = frame.copy()
    t = out[text_col].fillna("").astype(str)
    t_case = out[case_preserved_col].fillna("").astype(str) if case_preserved_col else t

    out["char_len"] = t.str.len()
    out["word_count"] = t.str.split().str.len()
    out["digit_count"] = t.str.count(r"\d")
    out["upper_ratio"] = t_case.apply(_upper_ratio)
    out["exclaim_count"] = t.str.count("!")
    out["url_count"] = t.map(lambda s: len(URL_RE.findall(s)))
    out["email_count"] = t.map(lambda s: len(EMAIL_RE.findall(s)))
    out["smishing_term_hits"] = t.map(lambda s: len(SMISHING_TERMS_RE.findall(s)))
    out["long_digit_run_count"] = t.map(lambda s: len(LONG_DIGIT_RUN_RE.findall(s)))
    out["non_alnum_ratio"] = t.map(_non_alnum_ratio)
    return out


def _upper_ratio(s: str) -> float:
    if not s:
        return 0.0
    return sum(1 for c in s if c.isupper()) / len(s)


def _non_alnum_ratio(s: str) -> float:
    if not s:
        return 0.0
    non = sum(1 for c in s if not c.isalnum() and not c.isspace())
    return non / len(s)


def load_raw_combined_csv(path: Path | None = None) -> pd.DataFrame:
    if path is not None:
        return pd.read_csv(path)
    try:
        from .kaggle_paths import resolve_combined_dataset_csv
    except ImportError:
        from src.kaggle_paths import resolve_combined_dataset_csv

    return pd.read_csv(resolve_combined_dataset_csv())


@dataclass
class PreprocessReport:
    rows_loaded: int = 0
    rows_missing_dropped: int = 0
    rows_empty_text_dropped: int = 0
    duplicate_rows_removed: int = 0
    rows_after_clean: int = 0
    iqr_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    label_classes_: list[str] = field(default_factory=list)
    random_state: int = RANDOM_STATE
    imputation_strategy: str = "median"

    def to_dict(self) -> dict:
        return {
            "rows_loaded": self.rows_loaded,
            "rows_missing_dropped": self.rows_missing_dropped,
            "rows_empty_text_dropped": self.rows_empty_text_dropped,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "rows_after_clean": self.rows_after_clean,
            "iqr_bounds": {k: [v[0], v[1]] for k, v in self.iqr_bounds.items()},
            "label_classes_": self.label_classes_,
            "random_state": self.random_state,
            "imputation_strategy": self.imputation_strategy,
        }


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "text",
    target_col: str = "target",
) -> tuple[pd.DataFrame, PreprocessReport]:
    """
    Standardize labels and text, drop invalid rows, remove duplicates, engineer features.
    Does not split, scale, or encode target.
    """
    report = PreprocessReport()
    report.rows_loaded = len(df)

    raw = df[[text_col, target_col]].copy()
    work = pd.DataFrame(
        {
            "target": raw[target_col].map(clean_label),
            "text_norm": raw[text_col].map(normalize_text_unicode),
        }
    )
    work["clean_text"] = work["text_norm"].map(clean_sms_text)

    missing = work["target"].isna()
    report.rows_missing_dropped = int(missing.sum())
    work = work.loc[~missing]

    empty = work["clean_text"].str.len() == 0
    report.rows_empty_text_dropped = int(empty.sum())
    work = work.loc[~empty]

    dup = work.duplicated(subset=["clean_text", "target"], keep="first")
    report.duplicate_rows_removed = int(dup.sum())
    work = work.loc[~dup]
    work = engineer_domain_numeric_features(work, text_col="clean_text", case_preserved_col="text_norm")
    work = work.drop(columns=["text_norm"])
    work = work.reset_index(drop=True)

    report.rows_after_clean = len(work)
    return work, report


def stratified_train_val_test(
    df: pd.DataFrame,
    target_col: str = "target",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    random_state: int = RANDOM_STATE,
):
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    y = df[target_col]
    X = df.drop(columns=[target_col])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=(val_frac + test_frac),
        stratify=y,
        random_state=random_state,
    )
    rel_test = test_frac / (val_frac + test_frac)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=rel_test,
        stratify=y_temp,
        random_state=random_state,
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def run_full_preprocessing(
    df: pd.DataFrame | None = None,
    csv_path: Path | None = None,
    output_dir: Path | None = None,
    tfidf_max_features: int = 8000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """
    End-to-end: clean → dedupe → split → IQR cap (train-fit) → median impute → scale →
    label encode → TF-IDF. Saves CSV tables, sparse TF-IDF .npz, and sklearn artifacts.
    """
    output_dir = output_dir or Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    if df is None:
        df = load_raw_combined_csv(csv_path)

    cleaned, report = preprocess_dataframe(df)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_train_val_test(
        cleaned,
        target_col="target",
        random_state=random_state,
    )

    num_cols = [c for c in NUMERIC_FEATURE_COLS if c in X_train.columns]

    capper = IQRCapper(columns=num_cols, k=1.5).fit(X_train)
    report.iqr_bounds = capper.bounds_.copy()

    X_train_c = capper.transform(X_train)
    X_val_c = capper.transform(X_val)
    X_test_c = capper.transform(X_test)

    imputer = SimpleImputer(strategy="median")
    X_train_i = pd.DataFrame(
        imputer.fit_transform(X_train_c[num_cols]),
        columns=num_cols,
        index=X_train_c.index,
    )
    X_val_i = pd.DataFrame(
        imputer.transform(X_val_c[num_cols]),
        columns=num_cols,
        index=X_val_c.index,
    )
    X_test_i = pd.DataFrame(
        imputer.transform(X_test_c[num_cols]),
        columns=num_cols,
        index=X_test_c.index,
    )

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(
        scaler.fit_transform(X_train_i),
        columns=num_cols,
        index=X_train_i.index,
    )
    X_val_s = pd.DataFrame(
        scaler.transform(X_val_i),
        columns=num_cols,
        index=X_val_i.index,
    )
    X_test_s = pd.DataFrame(
        scaler.transform(X_test_i),
        columns=num_cols,
        index=X_test_i.index,
    )

    le = LabelEncoder()
    y_train_e = le.fit_transform(y_train)
    y_val_e = le.transform(y_val)
    y_test_e = le.transform(y_test)
    report.label_classes_ = list(le.classes_)

    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )
    tf_train = vectorizer.fit_transform(X_train["clean_text"])
    tf_val = vectorizer.transform(X_val["clean_text"])
    tf_test = vectorizer.transform(X_test["clean_text"])

    X_num_train = X_train_s.to_numpy(dtype=np.float64)
    X_num_val = X_val_s.to_numpy(dtype=np.float64)
    X_num_test = X_test_s.to_numpy(dtype=np.float64)

    X_h_train = sparse.hstack([tf_train, sparse.csr_matrix(X_num_train)], format="csr")
    X_h_val = sparse.hstack([tf_val, sparse.csr_matrix(X_num_val)], format="csr")
    X_h_test = sparse.hstack([tf_test, sparse.csr_matrix(X_num_test)], format="csr")

    def bundle_split(name, Xf: pd.DataFrame, ytext, yenc, Xnum):
        tab = pd.DataFrame(Xnum, columns=[f"scaled_{c}" for c in num_cols])
        tab.insert(0, "clean_text", Xf["clean_text"].values)
        tab.insert(1, "target", ytext.values)
        tab.insert(2, "target_encoded", yenc)
        tab.to_csv(output_dir / f"{name}.csv", index=False)

    bundle_split("train", X_train, y_train, y_train_e, X_num_train)
    bundle_split("val", X_val, y_val, y_val_e, X_num_val)
    bundle_split("test", X_test, y_test, y_test_e, X_num_test)

    sparse.save_npz(output_dir / "X_train_tfidf.npz", tf_train)
    sparse.save_npz(output_dir / "X_val_tfidf.npz", tf_val)
    sparse.save_npz(output_dir / "X_test_tfidf.npz", tf_test)
    sparse.save_npz(output_dir / "X_train_combined.npz", X_h_train)
    sparse.save_npz(output_dir / "X_val_combined.npz", X_h_val)
    sparse.save_npz(output_dir / "X_test_combined.npz", X_h_test)

    np.save(output_dir / "y_train.npy", y_train_e)
    np.save(output_dir / "y_val.npy", y_val_e)
    np.save(output_dir / "y_test.npy", y_test_e)

    joblib.dump(
        {
            "iqr_capper": capper,
            "imputer": imputer,
            "scaler": scaler,
            "label_encoder": le,
            "tfidf_vectorizer": vectorizer,
            "numeric_columns": num_cols,
            "tfidf_max_features": tfidf_max_features,
        },
        output_dir / "preprocessing_artifacts.joblib",
    )

    summary_path = output_dir / "preprocessing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                **report.to_dict(),
                "split_sizes": {
                    "train": int(len(y_train)),
                    "val": int(len(y_val)),
                    "test": int(len(y_test)),
                },
                "combined_feature_dim": int(X_h_train.shape[1]),
                "tfidf_feature_dim": int(tf_train.shape[1]),
                "numeric_dim": len(num_cols),
            },
            f,
            indent=2,
        )

    return {
        "output_dir": output_dir,
        "summary": report.to_dict(),
        "shapes": {
            "train": tuple(int(x) for x in X_h_train.shape),
            "val": tuple(int(x) for x in X_h_val.shape),
            "test": tuple(int(x) for x in X_h_test.shape),
        },
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--csv", type=Path, default=None)
    p.add_argument("--tfidf-features", type=int, default=8000)
    args = p.parse_args()
    out = run_full_preprocessing(
        csv_path=args.csv,
        output_dir=args.output_dir,
        tfidf_max_features=args.tfidf_features,
    )
    print(json.dumps(out, indent=2, default=str))
