"""Cells for Kaggle_Week7 — deployment smoke test, batch scoring, artifact integrity, extended robustness."""
from __future__ import annotations

from nbformat.v4 import new_code_cell, new_markdown_cell


def week7_cells():
    cells = []

    cells.append(
        new_markdown_cell(
            r"""# Week 7 — Deployment smoke test & scoring handoff (Kaggle)

**Self-contained:** attach **`tinu10kumar/sms-spam-dataset`**. **CPU** is enough (no transformer in this notebook).

### What this notebook does
| Block | Purpose |
|-------|---------|
| **Artifacts** | If `week6_artifacts/week6_calibrated_lr.joblib` already exists (e.g. you ran Week 6 in this session), **reuse** it. Otherwise this notebook **trains** a calibrated TF–IDF + logistic pipeline and saves **compatible** `week6_calibrated_lr.joblib` + `week6_manifest.json`. |
| **Smoke test** | Reload artifacts as a scoring service would; verify **bit-for-bit** agreement on a validation batch. |
| **Latency** | `ms/1k` batch scoring (LR branch only). |
| **Integrity** | SHA-256 of manifest JSON (paste into report). |
| **Robustness+** | Extra perturbations (homoglyph-style, zero-width spacer) beyond Week 6 defaults. |

**Protocol:** no **test-set** tuning — smoke test uses **validation** split only for agreement checks.

**Team tasks:** map outputs to **`reports/WEEK7_Team_Task_Division.md`** in your project repo (same checklist as the LMS weekly brief)."""
        )
    )

    cells.append(new_markdown_cell("## 0) Install"))
    cells.append(new_code_cell("""!pip install -q scikit-learn joblib emoji"""))

    cells.append(new_markdown_cell("## 1) Paths, imports, config"))
    cells.append(
        new_code_cell(
            r"""from __future__ import annotations

import hashlib
import json
import re
import time
import warnings
from pathlib import Path

import emoji
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)

WORK = Path("/kaggle/working")
FIG = WORK / "outputs" / "figures"
ART = WORK / "week6_artifacts"
for d in (FIG, ART):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
TFIDF_MAX = 6000
CALIB_CV = 3
SMOKE_N = 2000  # messages for timing / agreement

print("Artifact dir:", ART)"""
        )
    )

    cells.append(new_markdown_cell("## 2) Load data & clean (same spirit as Week 6)"))
    cells.append(
        new_code_cell(
            r"""def load_raw_combined_csv(path=None):
    if path is not None:
        return pd.read_csv(path)
    kin = Path("/kaggle/input")
    hits = list(kin.rglob("combined_dataset.csv"))
    if not hits:
        raise FileNotFoundError("Add data: tinu10kumar/sms-spam-dataset")
    return pd.read_csv(hits[0])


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


SLANG = {
    "u": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please",
    "thx": "thanks", "idk": "i do not know", "omg": "oh my god", "lol": "laughing",
    "btw": "by the way", "asap": "as soon as possible", "gr8": "great", "bday": "birthday",
}


def clean_sms(text) -> str:
    import unicodedata as u

    if pd.isna(text):
        return ""
    t = emoji.replace_emoji(str(text), replace=" ")
    t = u.normalize("NFKC", t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", " email ", t)
    toks = re.findall(r"[a-z0-9']+|[^\s]", t)
    out = []
    for tok in toks:
        b = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", tok)
        out.append(SLANG.get(b, tok))
    t = re.sub(r"\s+", " ", " ".join(out)).strip()
    return t


raw = load_raw_combined_csv()
df = standardize_sms_columns(raw)
df["clean_text"] = df["text"].map(clean_sms)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
le = LabelEncoder()
df["y"] = le.fit_transform(df["target"].astype(str).str.lower())
print("Classes:", list(le.classes_))

X_txt = df["clean_text"].values
y = df["y"].values
X_train, X_temp, y_train, y_temp = train_test_split(
    X_txt, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
)
print("train/val/test", len(y_train), len(y_val), len(y_test))"""
        )
    )

    cells.append(
        new_markdown_cell(
            "## 3) Ensure artifacts exist (train **only** if Week 6 export missing)"
        )
    )
    cells.append(
        new_code_cell(
            r"""job_path = ART / "week6_calibrated_lr.joblib"
manifest_path = ART / "week6_manifest.json"

if job_path.is_file() and manifest_path.is_file():
    print("Reusing existing Week 6-style artifacts in", ART)
    bundle = joblib.load(job_path)
    vec = bundle["vectorizer"]
    cal_lr = bundle["calibrated_lr"]
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
else:
    print("Training calibrated LR + saving to", ART)
    vec = TfidfVectorizer(
        max_features=TFIDF_MAX, ngram_range=(1, 2), min_df=1, sublinear_tf=True
    )
    Xtr = vec.fit_transform(X_train)
    Xva = vec.transform(X_val)
    base = LogisticRegression(
        max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE, solver="saga"
    )
    cal_lr = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=CALIB_CV)
    cal_lr.fit(Xtr, y_train)
    p_val = cal_lr.predict_proba(Xva)[:, 1]
    thr = 0.5
    # simple default threshold; Week 6 notebook may override with F_beta sweep
    manifest = {
        "random_state": RANDOM_STATE,
        "ensemble_w_lr": 1.0,
        "ensemble_w_hf": 0.0,
        "decision_threshold": float(thr),
        "fbeta_spam": 2.0,
        "classes": list(le.classes_),
        "use_distilbert": False,
        "tfidf_max_features": TFIDF_MAX,
        "note": "Week7 fallback training — run Week 6 for full ensemble + τ sweep",
    }
    joblib.dump({"vectorizer": vec, "calibrated_lr": cal_lr}, job_path)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Val AUC", round(roc_auc_score(y_val, p_val), 4))

print("Manifest keys:", list(manifest.keys()))"""
        )
    )

    cells.append(new_markdown_cell("## 4) Smoke test — reload & match probabilities"))
    cells.append(
        new_code_cell(
            r"""bundle2 = joblib.load(job_path)
vec2 = bundle2["vectorizer"]
cal2 = bundle2["calibrated_lr"]

with open(manifest_path, encoding="utf-8") as f:
    manifest2 = json.load(f)

thr = float(manifest2.get("decision_threshold", 0.5))
n = min(SMOKE_N, len(X_val))
batch = X_val[:n]
p_inproc = cal_lr.predict_proba(vec.transform(batch))[:, 1]
p_reload = cal2.predict_proba(vec2.transform(batch))[:, 1]
max_abs_diff = float(np.max(np.abs(p_inproc - p_reload)))
print("max |Δp| in-proc vs reload:", max_abs_diff)
assert max_abs_diff < 1e-8, "Reload pipeline mismatch — check joblib bundle keys"

pred = (p_reload >= thr).astype(int)
print("Smoke validation (first n=", n, ") @ τ=", thr)
print(classification_report(y_val[:n], pred, target_names=list(le.classes_)))"""
        )
    )

    cells.append(new_markdown_cell("## 5) Batch latency (ms per 1k messages, LR only)"))
    cells.append(
        new_code_cell(
            r"""# warm-up
_ = cal2.predict_proba(vec2.transform(batch[: min(32, n)]))[:, 1]

repeats = 3
times = []
for _ in range(repeats):
    t0 = time.perf_counter()
    cal2.predict_proba(vec2.transform(batch))[:, 1]
    times.append(time.perf_counter() - t0)
mean_s = float(np.mean(times))
ms_per_1k = 1000 * mean_s / max(n, 1)
print(f"mean batch time {n} msgs: {mean_s*1000:.2f} ms -> ~{ms_per_1k:.2f} ms/1k (this kernel)")"""
        )
    )

    cells.append(new_markdown_cell("## 6) Manifest integrity (SHA-256)"))
    cells.append(
        new_code_cell(
            r"""h = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
print("SHA256(week6_manifest.json):", h)
integrity = {"manifest_sha256": h, "manifest_path": str(manifest_path)}
with open(ART / "week7_integrity.json", "w", encoding="utf-8") as f:
    json.dump(integrity, f, indent=2)
print("Wrote", ART / "week7_integrity.json")"""
        )
    )

    cells.append(new_markdown_cell("## 7) Extended robustness (Week 7 table)"))
    cells.append(
        new_code_cell(
            r"""ZW = "\u200b"  # zero-width space


def score_batch(texts):
    return cal2.predict_proba(vec2.transform(texts))[:, 1]


samples = [X_val[i] for i in range(min(12, len(X_val)))]
rows = []
for s in samples:
    p0 = float(score_batch([s])[0])
    variants = [
        ("baseline", s),
        ("zw_inject", s[: len(s) // 2] + ZW + s[len(s) // 2 :]),
        ("double_spaces", re.sub(" ", "  ", s)[:500]),
        ("free_tail", s + " free win now"),
        ("greek_o", s.replace("o", "ο").replace("O", "Ο") if len(s) > 5 else s + " οο"),
    ]
    for name, v in variants:
        p1 = float(score_batch([v])[0])
        rows.append(
            {
                "sample_head": s[:40].replace("\n", " "),
                "variant": name,
                "p": round(p1, 4),
                "delta": round(p1 - p0, 4),
                "flip@tau": (p0 >= thr) != (p1 >= thr),
            }
        )

rob = pd.DataFrame(rows)
print("flips @ τ:", int(rob.groupby("sample_head")["flip@tau"].any().sum()), "/", rob["sample_head"].nunique())
rob.head(16)"""
        )
    )

    cells.append(
        new_code_cell(
            r"""plt.figure(figsize=(7, 3))
flip_rate = rob.groupby("variant")["flip@tau"].mean()
flip_rate.plot(kind="bar", color="steelblue")
plt.ylabel("fraction of samples with decision flip")
plt.title("Week 7 — perturbation sensitivity @ manifest τ (validation slice)")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(FIG / "week7_robustness_flips.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            r"""## 8) Outputs for the report

| Path | Use |
|------|-----|
| `week6_artifacts/week6_calibrated_lr.joblib` | Scoring bundle (or from Week 6) |
| `week6_artifacts/week6_manifest.json` | τ, class order, flags |
| `week6_artifacts/week7_integrity.json` | Manifest hash |
| `outputs/figures/week7_robustness_flips.png` | Week 7 robustness figure |

**Checklist:** `reports/WEEK7_Team_Task_Division.md` in your repo.

**Next:** run **`Kaggle_Week8_ReportPack.ipynb`** — figure inventory and master metrics table template."""
        )
    )

    return cells
