"""Generate notebooks/kaggle/Kaggle_Week*.ipynb — self-contained for Kaggle only."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "notebooks" / "kaggle"

_w5_path = Path(__file__).resolve().parent / "kaggle_week5_notebook.py"
_w5_spec = importlib.util.spec_from_file_location("kaggle_week5_notebook", _w5_path)
_w5_mod = importlib.util.module_from_spec(_w5_spec)
assert _w5_spec.loader is not None
_w5_spec.loader.exec_module(_w5_mod)
week5_cells = _w5_mod.week5_cells

_w6_path = Path(__file__).resolve().parent / "kaggle_week6_notebook.py"
_w6_spec = importlib.util.spec_from_file_location("kaggle_week6_notebook", _w6_path)
_w6_mod = importlib.util.module_from_spec(_w6_spec)
assert _w6_spec.loader is not None
_w6_spec.loader.exec_module(_w6_mod)
week6_cells = _w6_mod.week6_cells

_w7_path = Path(__file__).resolve().parent / "kaggle_week7_notebook.py"
_w7_spec = importlib.util.spec_from_file_location("kaggle_week7_notebook", _w7_path)
_w7_mod = importlib.util.module_from_spec(_w7_spec)
assert _w7_spec.loader is not None
_w7_spec.loader.exec_module(_w7_mod)
week7_cells = _w7_mod.week7_cells

_w8_path = Path(__file__).resolve().parent / "kaggle_week8_notebook.py"
_w8_spec = importlib.util.spec_from_file_location("kaggle_week8_notebook", _w8_path)
_w8_mod = importlib.util.module_from_spec(_w8_spec)
assert _w8_spec.loader is not None
_w8_spec.loader.exec_module(_w8_mod)
week8_cells = _w8_mod.week8_cells

_w9_path = Path(__file__).resolve().parent / "kaggle_week9_notebook.py"
_w9_spec = importlib.util.spec_from_file_location("kaggle_week9_notebook", _w9_path)
_w9_mod = importlib.util.module_from_spec(_w9_spec)
assert _w9_spec.loader is not None
_w9_spec.loader.exec_module(_w9_mod)
week9_cells = _w9_mod.week9_cells

# Preprocessing embedded: no imports from project src/. Optional path= for local CSV.
EMBED = r'''from __future__ import annotations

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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def load_raw_combined_csv(path=None):
    """Kaggle: attach tinu10kumar/sms-spam-dataset. Else pass path= to combined_dataset.csv."""
    if path is not None:
        return pd.read_csv(path)
    kin = Path("/kaggle/input")
    if not kin.is_dir():
        raise FileNotFoundError(
            "Not on Kaggle: pass load_raw_combined_csv(path='.../combined_dataset.csv')"
        )
    hits = list(kin.rglob("combined_dataset.csv"))
    if not hits:
        raise FileNotFoundError(
            'Add data → search "tinu10kumar/sms-spam-dataset" → Add, then re-run.'
        )
    return pd.read_csv(hits[0])


def standardize_sms_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common variants to text + target (handles v1/v2 UCI-style CSVs)."""
    df = df.copy()
    df.columns = [
        str(c).strip().lstrip("\ufeff").lower().replace(" ", "_") for c in df.columns
    ]
    text_names = ("text", "message", "sms", "content", "body", "v2")
    target_names = ("target", "label", "class", "category", "v1")
    tcol = next((c for c in text_names if c in df.columns), None)
    ycol = next((c for c in target_names if c in df.columns), None)
    if tcol is None or ycol is None:
        raise ValueError(
            "Need SMS text + label columns. Got: "
            + str(list(df.columns))
            + ". Expected names like text/message and target/label, or v1 (label) + v2 (text)."
        )
    if tcol == ycol:
        raise ValueError(f"Text and label resolved to the same column: {tcol}")
    out = df[[tcol, ycol]].rename(columns={tcol: "text", ycol: "target"})
    return out


RANDOM_STATE = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL_RE = re.compile(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", re.I)
SMISHING_TERMS_RE = re.compile(
    r"\b(?:win|winner|won|free|urgent|prize|reward|click|verify|verification|password|"
    r"account|otp|bank|paypal|bitcoin|congratulations|limited\s+time|act\s+now|expires|"
    r"today\s+only|suspended|locked|immediately|risk|unusual\s+activity|tax\s+refund|"
    r"package|delivery|customs|invoice|[\d*]{4,})\b",
    re.I,
)
LONG_DIGIT_RUN_RE = re.compile(r"\d{10,}")

NUMERIC_FEATURE_COLS = [
    "char_len", "word_count", "digit_count", "upper_ratio", "exclaim_count",
    "url_count", "email_count", "smishing_term_hits", "long_digit_run_count", "non_alnum_ratio",
]


class IQRCapper(BaseEstimator, TransformerMixin):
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
            self.bounds_[c] = (q1 - self.k * iqr, q3 + self.k * iqr)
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
    return s if s in ("spam", "ham") else None


def normalize_text_unicode(raw: Any) -> str:
    if pd.isna(raw):
        return ""
    t = unicodedata.normalize("NFKC", str(raw))
    t = t.strip()
    return re.sub(r"\s+", " ", t)


def clean_sms_text(text_norm: str) -> str:
    return (text_norm or "").lower()


def engineer_domain_numeric_features(
    frame: pd.DataFrame, text_col: str = "clean_text", case_preserved_col: str | None = None
) -> pd.DataFrame:
    out = frame.copy()
    t = out[text_col].fillna("").astype(str)
    t_case = out[case_preserved_col].fillna("").astype(str) if case_preserved_col else t
    out["char_len"] = t.str.len()
    out["word_count"] = t.str.split().str.len()
    out["digit_count"] = t.str.count(r"\d")
    out["upper_ratio"] = t_case.apply(lambda s: sum(1 for c in s if c.isupper()) / len(s) if s else 0.0)
    out["exclaim_count"] = t.str.count("!")
    out["url_count"] = t.map(lambda s: len(URL_RE.findall(s)))
    out["email_count"] = t.map(lambda s: len(EMAIL_RE.findall(s)))
    out["smishing_term_hits"] = t.map(lambda s: len(SMISHING_TERMS_RE.findall(s)))
    out["long_digit_run_count"] = t.map(lambda s: len(LONG_DIGIT_RUN_RE.findall(s)))
    out["non_alnum_ratio"] = t.map(
        lambda s: sum(1 for c in s if not c.isalnum() and not c.isspace()) / len(s) if s else 0.0
    )
    return out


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
    df: pd.DataFrame, text_col: str = "text", target_col: str = "target"
) -> tuple[pd.DataFrame, PreprocessReport]:
    report = PreprocessReport()
    report.rows_loaded = len(df)
    raw = df[[text_col, target_col]].copy()
    work = pd.DataFrame({
        "target": raw[target_col].map(clean_label),
        "text_norm": raw[text_col].map(normalize_text_unicode),
    })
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
    work = work.drop(columns=["text_norm"]).reset_index(drop=True)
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
        X, y, test_size=(val_frac + test_frac), stratify=y, random_state=random_state,
    )
    rel_test = test_frac / (val_frac + test_frac)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=rel_test, stratify=y_temp, random_state=random_state,
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def run_full_preprocessing(
    df: pd.DataFrame | None = None,
    csv_path: Path | None = None,
    output_dir: Path | None = None,
    tfidf_max_features: int = 8000,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    output_dir = output_dir or Path("/kaggle/working/data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = load_raw_combined_csv(csv_path)
    df = standardize_sms_columns(df)
    print("[preprocess] loaded rows:", len(df), "columns -> text, target")

    cleaned, report = preprocess_dataframe(df)
    print("[preprocess] after clean/dedupe rows:", len(cleaned))
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = stratified_train_val_test(
        cleaned, target_col="target", random_state=random_state,
    )
    num_cols = [c for c in NUMERIC_FEATURE_COLS if c in X_train.columns]
    capper = IQRCapper(columns=num_cols, k=1.5).fit(X_train)
    report.iqr_bounds = capper.bounds_.copy()
    X_train_c = capper.transform(X_train)
    X_val_c = capper.transform(X_val)
    X_test_c = capper.transform(X_test)

    imputer = SimpleImputer(strategy="median")
    X_train_i = pd.DataFrame(imputer.fit_transform(X_train_c[num_cols]), columns=num_cols, index=X_train_c.index)
    X_val_i = pd.DataFrame(imputer.transform(X_val_c[num_cols]), columns=num_cols, index=X_val_c.index)
    X_test_i = pd.DataFrame(imputer.transform(X_test_c[num_cols]), columns=num_cols, index=X_test_c.index)

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train_i), columns=num_cols, index=X_train_i.index)
    X_val_s = pd.DataFrame(scaler.transform(X_val_i), columns=num_cols, index=X_val_i.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test_i), columns=num_cols, index=X_test_i.index)

    le = LabelEncoder()
    y_train_e = le.fit_transform(y_train)
    y_val_e = le.transform(y_val)
    y_test_e = le.transform(y_test)
    report.label_classes_ = list(le.classes_)

    vectorizer = TfidfVectorizer(
        max_features=tfidf_max_features, ngram_range=(1, 2), min_df=1, sublinear_tf=True,
    )
    print("[preprocess] fitting TF-IDF...")
    tf_train = vectorizer.fit_transform(X_train["clean_text"])
    tf_val = vectorizer.transform(X_val["clean_text"])
    tf_test = vectorizer.transform(X_test["clean_text"])

    X_num_train = X_train_s.to_numpy(dtype=np.float64)
    X_num_val = X_val_s.to_numpy(dtype=np.float64)
    X_num_test = X_test_s.to_numpy(dtype=np.float64)
    X_h_train = sparse.hstack([tf_train, sparse.csr_matrix(X_num_train)], format="csr")
    X_h_val = sparse.hstack([tf_val, sparse.csr_matrix(X_num_val)], format="csr")
    X_h_test = sparse.hstack([tf_test, sparse.csr_matrix(X_num_test)], format="csr")

    print("[preprocess] writing", output_dir)

    def bundle_split(name, Xf, ytext, yenc, Xnum):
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
            "iqr_capper": capper, "imputer": imputer, "scaler": scaler,
            "label_encoder": le, "tfidf_vectorizer": vectorizer,
            "numeric_columns": num_cols, "tfidf_max_features": tfidf_max_features,
        },
        output_dir / "preprocessing_artifacts.joblib",
    )
    summary_path = output_dir / "preprocessing_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                **report.to_dict(),
                "split_sizes": {"train": int(len(y_train)), "val": int(len(y_val)), "test": int(len(y_test))},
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
'''


def week1() -> list:
    h = (
        "# Week 1 — Setup & scope (Kaggle)\n\n"
        "**Self-contained:** no Git repo, no `src/` folder.  \n"
        "**Dataset:** [tinu10kumar/sms-spam-dataset](https://www.kaggle.com/datasets/tinu10kumar/sms-spam-dataset) — click **Add data** on this notebook.\n\n"
        "**Outputs on Kaggle** (optional): figures and processed data go under `/kaggle/working/` when you use later week notebooks."
    )
    c: list = [
        new_markdown_cell(h),
        new_code_cell(
            """from pathlib import Path

# Kaggle session directory — everything you write is here
WORK = Path("/kaggle/working")
FIG_DIR = WORK / "outputs" / "figures"
PROCESSED_DIR = WORK / "data" / "processed"
for d in (FIG_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)
print("WORK:", WORK)"""
        ),
        new_markdown_cell(
            "**Course project:** SMS spam / smishing detection with ML.\n\n"
            "**Week 1 goals:** agree on problem framing, tools, and readings; capture environment for your report."
        ),
        new_markdown_cell(
            "## Team roster\n\n"
            "| Name | Student ID |\n|------|------------|\n"
            "| *(edit)* | |\n"
            "| *(edit)* | |\n"
        ),
        new_markdown_cell("## 1. Environment check"),
        new_code_cell(
            """import platform
import sys

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
for name in ("pandas", "numpy", "sklearn", "scipy", "matplotlib", "seaborn"):
    try:
        m = __import__(name if name != "sklearn" else "sklearn")
        print(f"  {name}: {getattr(m, '__version__', 'ok')}")
    except ImportError as e:
        print(f"  {name}: MISSING — {e}")"""
        ),
        new_markdown_cell(
            "## 2. Where files go on this notebook\n\n"
            "On Kaggle, only `/kaggle/working` is writable. This notebook creates:\n"
            "- `/kaggle/working/outputs/figures/` — plots (Week 2+)\n"
            "- `/kaggle/working/data/processed/` — train/val/test matrices (Week 3+)"
        ),
        new_markdown_cell(
            "## 3. Problem statement *(edit for your report)*\n\n"
            "Build a **binary classifier**: SMS → **spam** vs **ham**. Focus **smishing** and fraud SMS.\n\n"
            "**Why it matters:** missed spam can mean phishing clicks; false spam blocks real messages."
        ),
        new_markdown_cell(
            "## 4. Success metrics\n\n"
            "| Metric | Note |\n|--------|------|\n"
            "| Spam **recall** | Missed spam = user at risk |\n"
            "| Spam **precision** | False spam annoys users |\n"
            "| **F1** / **ROC-AUC** | Use with imbalance |"
        ),
        new_markdown_cell(
            "## 5. Dataset on Kaggle\n\n"
            "Add **tinu10kumar/sms-spam-dataset**. File: `combined_dataset.csv` with columns `text`, `target`."
        ),
        new_code_cell(
            """import pandas as pd

kin = __import__("pathlib").Path("/kaggle/input")
if not kin.is_dir():
    raise SystemExit("Run on Kaggle, or open Week 2/3 notebook with a CSV path.")
hits = list(kin.rglob("combined_dataset.csv"))
if not hits:
    raise FileNotFoundError('Add data → tinu10kumar/sms-spam-dataset')
csv_path = hits[0]
print(csv_path)
print(pd.read_csv(csv_path, nrows=5))"""
        ),
        new_markdown_cell(
            "## 6–7. Literature & risk framing *(edit in your report)*\n\n"
            "Add 3–5 sources (smishing guidance, text classification). Expand threats / why SMS / limits of ML.\n\n"
            "---\n\n"
            "**Next:** run **`Kaggle_Week2_EDA.ipynb`** (same Add data)."
        ),
    ]
    return c


def week2() -> list:
    return [
        new_markdown_cell(
            "# Week 2 — EDA (Kaggle)\n\n"
            "**Self-contained:** upload only this `.ipynb` + **Add data** (`tinu10kumar/sms-spam-dataset`).  \n"
            "No `src/`, no local project paths.\n\n"
            "Figures save to `/kaggle/working/outputs/figures/`."
        ),
        new_code_cell("!pip install -q seaborn"),
        new_code_cell(
            """from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

WORK = Path("/kaggle/working")
FIG_DIR = WORK / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

kin = Path("/kaggle/input")
if not kin.is_dir():
    raise SystemExit("Run on Kaggle.")
hits = list(kin.rglob("combined_dataset.csv"))
if not hits:
    raise FileNotFoundError('Add data → tinu10kumar/sms-spam-dataset')
df = pd.read_csv(hits[0])
print("rows:", len(df), "from", hits[0])

url_pat = re.compile(r"https?://\S+|www\.\S+", re.I)


def add_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    t = out["text"].fillna("").astype(str)
    out["char_len"] = t.str.len()
    out["word_count"] = t.str.split().str.len()
    out["digit_count"] = t.str.count(r"\d")
    out["upper_ratio"] = t.apply(
        lambda s: (sum(1 for c in s if c.isupper()) / len(s)) if len(s) else 0.0
    )
    out["exclaim_count"] = t.str.count("!")
    out["url_count"] = t.apply(lambda s: len(url_pat.findall(s)))
    return out


df = add_text_features(df)
num_cols = ["char_len", "word_count", "digit_count", "upper_ratio", "exclaim_count", "url_count"]
df[["target", "text"] + num_cols].head()"""
        ),
        new_markdown_cell("## 1. Structure"),
        new_code_cell('print("Shape:", df.shape)\nprint(df.dtypes)\ndf.head(10)'),
        new_code_cell('df.info(memory_usage="deep")'),
        new_markdown_cell("## 2. Summary statistics"),
        new_code_cell(
            """desc = df[num_cols].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).T
desc["skew"] = df[num_cols].skew()
desc["kurtosis"] = df[num_cols].kurtosis()
desc"""
        ),
        new_markdown_cell("## 3. Target distribution"),
        new_code_cell(
            """counts = df["target"].value_counts()
props = df["target"].value_counts(normalize=True)
display(pd.DataFrame({"count": counts, "proportion": props}))
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
counts.plot(kind="bar", ax=axes[0], color=["#4c78a8", "#f58518"])
axes[0].set_title("Class counts")
axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%", colors=["#4c78a8", "#f58518"])
axes[1].set_title("Class balance")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_target_distribution.png", bbox_inches="tight")
plt.show()"""
        ),
        new_markdown_cell("## 4. Histograms"),
        new_code_cell(
            """key = ["char_len", "word_count", "digit_count"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, col in zip(axes, key):
    sns.histplot(df, x=col, hue="target", element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_hist_lengths_digits.png", bbox_inches="tight")
plt.show()"""
        ),
        new_code_cell(
            """fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, col in zip(axes, ["upper_ratio", "exclaim_count", "url_count"]):
    sns.histplot(df, x=col, hue="target", element="step", stat="density", common_norm=False, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_hist_style_features.png", bbox_inches="tight")
plt.show()"""
        ),
        new_markdown_cell("## 5. Box plots"),
        new_code_cell(
            """plot_cols = ["char_len", "word_count", "digit_count", "upper_ratio"]
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, col in zip(axes.ravel(), plot_cols):
    sns.boxplot(data=df, x="target", y=col, ax=ax, palette="Set2")
    ax.set_title(f"{col} by target")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_boxplots_by_target.png", bbox_inches="tight")
plt.show()"""
        ),
        new_markdown_cell("## 6. Correlation & pairplot"),
        new_code_cell(
            """corr = df[num_cols].corr(method="pearson")
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True)
plt.title("Pearson correlation — numeric features")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_correlation_heatmap.png", bbox_inches="tight")
plt.show()"""
        ),
        new_code_cell(
            """sample_n = min(2500, len(df))
pair_df = df.sample(sample_n, random_state=RANDOM_STATE)[num_cols + ["target"]]
g = sns.pairplot(pair_df, hue="target", corner=True, plot_kws={"alpha": 0.35, "s": 12})
g.fig.suptitle(f"Pairplot (random sample n={sample_n})", y=1.02)
plt.savefig(FIG_DIR / "06_pairplot_sample.png", bbox_inches="tight")
plt.show()"""
        ),
        new_markdown_cell("## 7. Data quality"),
        new_code_cell(
            """missing = df[["target", "text"] + num_cols].isna().sum()
missing_pct = 100 * missing / len(df)
display(pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct}))
print("Empty text rows:", (df["text"].fillna("").astype(str).str.len() == 0).sum())"""
        ),
        new_code_cell(
            """dup_mask = df.duplicated(subset=["text", "target"], keep=False)
print("Dup rows:", dup_mask.sum())
df[dup_mask].sort_values("text").head(10)"""
        ),
        new_code_cell(
            """def iqr_outlier_mask(series: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    return (series < lo) | (series > hi)


for col in ["char_len", "word_count"]:
    m = iqr_outlier_mask(df[col])
    print(f"IQR outliers {col}: {m.sum()}")
    print(df.loc[m, "target"].value_counts())

sub = df.loc[iqr_outlier_mask(df["char_len"])]
plt.figure(figsize=(8, 4))
sns.scatterplot(data=sub, x=sub.index, y="char_len", hue="target", alpha=0.7)
plt.tight_layout()
plt.savefig(FIG_DIR / "07_length_outliers.png", bbox_inches="tight")
plt.show()"""
        ),
        new_markdown_cell("## 8. Feature vs target"),
        new_code_cell(
            """y_bin = (df["target"].str.lower() == "spam").astype(int)
rows_ = []
for col in num_cols:
    r, p = stats.pointbiserialr(y_bin, df[col])
    rows_.append({"feature": col, "point_biserial_r": r, "p_value": p})
pd.DataFrame(rows_).sort_values("point_biserial_r", key=abs, ascending=False)"""
        ),
        new_code_cell('df.groupby("target")[num_cols].agg(["mean", "median", "std"])'),
        new_markdown_cell("**Next:** `Kaggle_Week3_Preprocessing.ipynb` — builds TF-IDF matrices."),
    ]


def week3() -> list:
    return [
        new_markdown_cell(
            "# Week 3 — Preprocessing & baseline (Kaggle)\n\n"
            "**Self-contained:** this notebook embeds all preprocessing (no `src/`).\n\n"
            "**Add data:** `tinu10kumar/sms-spam-dataset`.\n\n"
            "**Run cells in order from the top.** The baseline needs the `run_full_preprocessing` cell to finish first "
            "(it creates `/kaggle/working/data/processed/*.npz`).\n\n"
            "**Next:** run `Kaggle_Week4_Models.ipynb` after this finishes."
        ),
        new_code_cell("!pip install -q joblib"),
        new_code_cell(EMBED),
        new_code_cell(
            """import json
import traceback
from pathlib import Path

# Run this cell and wait until it prints JSON with "shapes" (can take a few minutes on Kaggle).
PROCESSED_DIR = Path("/kaggle/working/data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df_in = load_raw_combined_csv()
print("Raw columns:", list(df_in.columns), "rows:", len(df_in))

try:
    info = run_full_preprocessing(df=df_in, output_dir=PROCESSED_DIR)
except Exception:
    print("Preprocessing failed — full traceback:")
    traceback.print_exc()
    raise

print(json.dumps(info, indent=2, default=str))

for name in ("X_train_combined.npz", "y_train.npy"):
    p = PROCESSED_DIR / name
    print("wrote:", p.name, p.is_file())"""
        ),
        new_markdown_cell(
            "## Logistic regression baseline\n\n"
            "**Run the preprocessing cell above first** and wait until it finishes. "
            "If you restarted the kernel or skipped that cell, you will see `FileNotFoundError` here."
        ),
        new_code_cell(
            """import numpy as np
from pathlib import Path
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

PROCESSED_DIR = Path("/kaggle/working/data/processed")
train_npz = PROCESSED_DIR / "X_train_combined.npz"
if not train_npz.is_file():
    have = list(PROCESSED_DIR.glob("*")) if PROCESSED_DIR.is_dir() else []
    raise FileNotFoundError(
        f"Missing {train_npz}. Run the cell above that calls run_full_preprocessing() and wait until it completes. "
        f"(Folder contents: {have})"
    )

X_train = sparse.load_npz(train_npz)
X_val = sparse.load_npz(PROCESSED_DIR / "X_val_combined.npz")
X_test = sparse.load_npz(PROCESSED_DIR / "X_test_combined.npz")
y_train = np.load(PROCESSED_DIR / "y_train.npy")
y_val = np.load(PROCESSED_DIR / "y_val.npy")
y_test = np.load(PROCESSED_DIR / "y_test.npy")
print("shapes:", X_train.shape, X_val.shape)

clf = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42, solver="saga")
clf.fit(X_train, y_train)
print("=== Validation ===")
print(classification_report(y_val, clf.predict(X_val), target_names=["ham", "spam"]))
print(confusion_matrix(y_val, clf.predict(X_val)))"""
        ),
        new_code_cell(
            """print("=== Test (use once for final reporting) ===")
print(classification_report(y_test, clf.predict(X_test), target_names=["ham", "spam"]))"""
        ),
    ]


def week4() -> list:
    return [
        new_markdown_cell(
            "# Week 4 — Model comparison (Kaggle)\n\n"
            "**Requires:** `/kaggle/working/data/processed/` from **`Kaggle_Week3_Preprocessing.ipynb`**.\n\n"
            "In a **new Kaggle session**, re-run Week 3 first, or add saved `data/processed` as output.\n\n"
            "No `src/`, no local repo."
        ),
        new_code_cell(
            """import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import LinearSVC

PROCESSED_DIR = Path("/kaggle/working/data/processed")
FIG_DIR = Path("/kaggle/working/outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_SVD = 150
TFIDF_DIM = 8000
NUMERIC_DIM = 10
np.random.seed(RANDOM_STATE)

X_train = sparse.load_npz(PROCESSED_DIR / "X_train_combined.npz")
X_val = sparse.load_npz(PROCESSED_DIR / "X_val_combined.npz")
y_train = np.load(PROCESSED_DIR / "y_train.npy")
y_val = np.load(PROCESSED_DIR / "y_val.npy")
assert X_train.shape[1] == TFIDF_DIM + NUMERIC_DIM

X_tr_t = X_train[:, :TFIDF_DIM]
X_tr_n = X_train[:, TFIDF_DIM : TFIDF_DIM + NUMERIC_DIM].toarray()
X_va_t = X_val[:, :TFIDF_DIM]
X_va_n = X_val[:, TFIDF_DIM : TFIDF_DIM + NUMERIC_DIM].toarray()
print(X_train.shape, X_val.shape)"""
        ),
        new_markdown_cell("## 1. SVD + dense features for trees"),
        new_code_cell(
            """svd = TruncatedSVD(n_components=N_SVD, random_state=RANDOM_STATE)
Z_tr = svd.fit_transform(X_tr_t)
Z_va = svd.transform(X_va_t)
Xd_train = np.hstack([Z_tr, X_tr_n])
Xd_val = np.hstack([Z_va, X_va_n])
print("dense:", Xd_train.shape, "var ratio sum:", float(svd.explained_variance_ratio_.sum()))"""
        ),
        new_markdown_cell("## 2. Train models"),
        new_code_cell(
            """rows = []


def bench(name, clf, X_tr, X_va):
    t0 = time.perf_counter()
    clf.fit(X_tr, y_train)
    t1 = time.perf_counter()
    if hasattr(clf, "decision_function"):
        val_score = clf.decision_function(X_va)
    else:
        val_score = clf.predict_proba(X_va)[:, 1]
    pred = clf.predict(X_va)
    t3 = time.perf_counter()
    _ = clf.predict(X_va)
    t4 = time.perf_counter()
    return {
        "name": name,
        "pred": pred,
        "score": val_score,
        "auc": roc_auc_score(y_val, val_score),
        "train_s": t1 - t0,
        "ms_per_1k": 1000 * (t4 - t3) / max(len(y_val), 1),
    }


rows.append(
    bench(
        "LogisticRegression (sparse)",
        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE, solver="saga"),
        X_train,
        X_val,
    )
)
rows.append(
    bench(
        "LinearSVC (sparse)",
        LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, max_iter=5000, dual=False),
        X_train,
        X_val,
    )
)
rows.append(
    bench(
        "RandomForest (SVD+numerics)",
        RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
        ),
        Xd_train,
        Xd_val,
    )
)
rows.append(
    bench(
        "HistGradientBoosting (SVD+numerics)",
        HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=RANDOM_STATE
        ),
        Xd_train,
        Xd_val,
    )
)
print("Done.", len(rows), "models")"""
        ),
        new_markdown_cell("## 3. Chi-square feature selection + LR"),
        new_code_cell(
            """CHI2_K = 2000
sel = SelectKBest(chi2, k=min(CHI2_K, X_tr_t.shape[1]))
X_tr_sel = sel.fit_transform(X_tr_t, y_train)
X_va_sel = sel.transform(X_va_t)
num_tr = X_train[:, TFIDF_DIM : TFIDF_DIM + NUMERIC_DIM]
num_va = X_val[:, TFIDF_DIM : TFIDF_DIM + NUMERIC_DIM]
X_tr_chi = sparse.hstack([X_tr_sel, num_tr], format="csr")
X_va_chi = sparse.hstack([X_va_sel, num_va], format="csr")
lr_chi = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=RANDOM_STATE, solver="saga")
r_chi = bench(f"LogisticRegression (chi2 k={sel.get_support().sum()})", lr_chi, X_tr_chi, X_va_chi)
rows.append(r_chi)
print(classification_report(y_val, r_chi["pred"], target_names=["ham", "spam"]))"""
        ),
        new_markdown_cell("## 4. Isolation Forest (ham only)"),
        new_code_cell(
            """ham_mask = y_train == 0
iforest = IsolationForest(random_state=RANDOM_STATE, contamination=0.1, n_estimators=200)
iforest.fit(Xd_train[ham_mask])
anomaly_score = -iforest.score_samples(Xd_val)
auc_if = roc_auc_score(y_val, anomaly_score)
prec, rec, thr = precision_recall_curve(y_val, anomaly_score)
f1s = 2 * prec * rec / (prec + rec + 1e-12)
best_idx = int(np.nanargmax(f1s))
best_thr = thr[best_idx] if best_idx < len(thr) else thr[-1]
spam_pred = (anomaly_score >= best_thr).astype(int)
rows.append(
    {
        "name": "IsolationForest (ham-only)",
        "pred": spam_pred,
        "score": anomaly_score,
        "auc": auc_if,
        "train_s": float("nan"),
        "ms_per_1k": float("nan"),
    }
)
print("IF ROC-AUC:", round(auc_if, 4))
print(classification_report(y_val, spam_pred, target_names=["ham", "spam"]))"""
        ),
        new_markdown_cell("## 5. Summary table"),
        new_code_cell(
            """summary = []
for r in rows:
    rep = classification_report(y_val, r["pred"], target_names=["ham", "spam"], output_dict=True)
    summary.append(
        {
            "model": r["name"],
            "spam_f1": rep["spam"]["f1-score"],
            "spam_recall": rep["spam"]["recall"],
            "roc_auc": r["auc"],
            "infer_ms_per_1k": r["ms_per_1k"],
        }
    )
display(pd.DataFrame(summary).round(4))"""
        ),
        new_markdown_cell("## 6. Confusion matrices & ROC"),
        new_code_cell(
            """fig, axes = plt.subplots(2, 3, figsize=(11, 7))
axes = axes.ravel()
for i, r in enumerate(rows):
    if i >= len(axes):
        break
    cm = confusion_matrix(y_val, r["pred"])
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(ax=axes[i], colorbar=False)
    axes[i].set_title(r["name"][:28], fontsize=8)
for j in range(len(rows), len(axes)):
    axes[j].axis("off")
plt.tight_layout()
plt.savefig(FIG_DIR / "week4_confusion_matrices.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(6, 5))
for r in rows:
    fpr, tpr, _ = roc_curve(y_val, r["score"])
    plt.plot(fpr, tpr, label=f"{r['name'][:22]} AUC={r['auc']:.3f}")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("FPR")
plt.ylabel("TPR")
plt.legend(fontsize=7, loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "week4_roc.png", bbox_inches="tight")
plt.show()"""
        ),
    ]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}

    pairs = [
        ("Kaggle_Week1_Setup.ipynb", week1()),
        ("Kaggle_Week2_EDA.ipynb", week2()),
        ("Kaggle_Week3_Preprocessing.ipynb", week3()),
        ("Kaggle_Week4_Models.ipynb", week4()),
        ("Kaggle_Week5_Workflow.ipynb", week5_cells()),
        ("Kaggle_Week6_OperationalML.ipynb", week6_cells()),
        ("Kaggle_Week7_DeploymentSmokeTest.ipynb", week7_cells()),
        ("Kaggle_Week8_ReportPack.ipynb", week8_cells()),
        ("Kaggle_Week9_Presentation.ipynb", week9_cells()),
    ]
    for name, cells in pairs:
        path = OUT_DIR / name
        nb = new_notebook(cells=cells, metadata=meta)
        with path.open("w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print("Wrote", path)


if __name__ == "__main__":
    main()