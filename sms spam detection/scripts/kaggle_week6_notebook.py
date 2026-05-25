"""Cells for Kaggle_Week6 — calibration, ensemble, deployment prep, robustness, drift."""
from __future__ import annotations

from nbformat.v4 import new_code_cell, new_markdown_cell


def week6_cells():
    cells = []

    cells.append(
        new_markdown_cell(
            r"""# Week 6 — Operational ML: calibration, ensembles, export, robustness & drift (Kaggle)

**Self-contained:** attach **`tinu10kumar/sms-spam-dataset`**. **GPU** recommended for DistilBERT (set `USE_DISTILBERT = False` to skip and use classical-only).

### What Week 6 adds (after Week 5 “research models”)
| Theme | What you implement |
|-------|---------------------|
| **Monitoring features** | Tabular signals for logging / drift: length, digits, URL placeholders, `!`, uppercase ratio, “risk” token hits |
| **Calibration** | `CalibratedClassifierCV` on **TF–IDF + logistic** (better probability quality for thresholds) |
| **Ensemble** | Weighted blend of **calibrated LR** vs **DistilBERT** probabilities (weights tuned on **validation**) |
| **Threshold / cost** | Scan decision thresholds; optimise **F<sub>β</sub>** for spam (β>1 favours recall) or report a **cost matrix** |
| **Export** | `joblib` (vectoriser + calibrator), Hugging Face `save_pretrained`, JSON **manifest** (threshold, weights, versions) |
| **Robustness** | Hand-crafted **perturbations** (spacing, noise tokens) — probability shift |
| **Drift** | **PSI** on `char_len` (train vs validation as a stand-in for “production”) |

**Protocol:** tune calibration, ensemble weights, and threshold on **validation**; touch **test** at most **once** for the final row in the summary table."""
        )
    )

    cells.append(new_markdown_cell("## 0) Install"))
    cells.append(
        new_code_cell(
            """!pip install -q transformers accelerate datasets scikit-learn joblib emoji"""
        )
    )

    cells.append(new_markdown_cell("## 1) Config & imports"))
    cells.append(
        new_code_cell(
            r"""from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import emoji
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")

WORK = Path("/kaggle/working")
FIG = WORK / "outputs" / "figures"
ART = WORK / "week6_artifacts"
for d in (FIG, ART):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- knobs ---
USE_DISTILBERT = True   # False: faster CPU-only demo
N_TRAIN_DL = 6000
EPOCHS = 1
BATCH_SIZE = 16 if DEVICE.type == "cuda" else 8
MAX_LENGTH = 128
TFIDF_MAX = 6000
CALIB_CV = 3
ENSEMBLE_GRID = 21   # weight steps 0..1
FBETA_SPAM = 2.0     # >1 favours recall for spam

print("Device:", DEVICE, "| USE_DISTILBERT:", USE_DISTILBERT)"""
        )
    )

    cells.append(new_markdown_cell("## 2) Load, standardise, clean, monitoring features"))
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
RISK = re.compile(
    r"\b(?:free|win|winner|urgent|verify|click|prize|otp|bank|bitcoin|congratulations)\b", re.I
)


def clean_sms(text) -> str:
    import unicodedata as u

    if pd.isna(text):
        return ""
    t = emoji.replace_emoji(str(text), replace=" ")
    t = u.normalize("NFKC", t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " URL ", t)
    t = re.sub(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", " EMAIL ", t)
    toks = re.findall(r"[a-z0-9']+|[^\s]", t)
    out = []
    for tok in toks:
        b = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", tok)
        out.append(SLANG.get(b, tok))
    t = re.sub(r"\s+", " ", " ".join(out)).strip()
    return t


def monitoring_features(series: pd.Series) -> pd.DataFrame:
    t = series.fillna("").astype(str)
    return pd.DataFrame(
        {
            "char_len": t.str.len(),
            "word_count": t.str.split().str.len(),
            "digit_count": t.str.count(r"\d"),
            "url_hits": t.str.count("url"),
            "email_hits": t.str.count("email"),
            "exclaim": t.str.count("!"),
            "upper_ratio": t.map(lambda s: sum(1 for c in s if c.isupper()) / len(s) if s else 0.0),
            "risk_hits": t.map(lambda s: len(RISK.findall(s))),
        }
    )


raw = load_raw_combined_csv()
df = standardize_sms_columns(raw)
df["clean_text"] = df["text"].map(clean_sms)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
le = LabelEncoder()
df["y"] = le.fit_transform(df["target"].astype(str).str.lower())
print("Classes:", list(le.classes_), "-> 0,1,...")

mon = monitoring_features(df["clean_text"])
df = pd.concat([df, mon], axis=1)

X_txt = df["clean_text"].values
y = df["y"].values
meta = df[["char_len", "word_count", "digit_count", "risk_hits"]].values

X_train, X_temp, y_train, y_temp, meta_tr, meta_te = train_test_split(
    X_txt, y, meta, test_size=0.3, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test, meta_va, meta_te = train_test_split(
    X_temp, y_temp, meta_te, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
)
print("train/val/test", len(y_train), len(y_val), len(y_test), "P(spam)", y_train.mean())"""
        )
    )

    cells.append(new_markdown_cell("## 3) TF–IDF + calibrated logistic regression"))
    cells.append(
        new_code_cell(
            r"""vec = TfidfVectorizer(
    max_features=TFIDF_MAX, ngram_range=(1, 2), min_df=1, sublinear_tf=True
)
Xtr = vec.fit_transform(X_train)
Xva = vec.transform(X_val)
Xte = vec.transform(X_test)

base_lr = LogisticRegression(
    max_iter=2500, class_weight="balanced", random_state=RANDOM_STATE, solver="saga"
)
cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=CALIB_CV)
cal_lr.fit(Xtr, y_train)

p_val_lr = cal_lr.predict_proba(Xva)[:, 1]
p_test_lr = cal_lr.predict_proba(Xte)[:, 1]
print("Calibrated LR val AUC", round(roc_auc_score(y_val, p_val_lr), 4))

fig, ax = plt.subplots(1, 1, figsize=(5, 4))
prob_true, prob_pred = calibration_curve(y_val, p_val_lr, n_bins=10, strategy="uniform")
ax.plot(prob_pred, prob_true, "s-", label="calibrated LR")
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("Mean predicted P(spam)")
ax.set_ylabel("Fraction positives")
ax.set_title("Reliability (validation)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "week6_calibration_curve.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(new_markdown_cell("## 4) DistilBERT fine-tune (optional)"))
    cells.append(
        new_code_cell(
            r"""p_val_hf = p_val_lr.copy()
p_test_hf = p_test_lr.copy()
hf_model = None
hf_tok = None

if USE_DISTILBERT:
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), size=min(N_TRAIN_DL, len(X_train)), replace=False)
    X_sub = X_train[idx]
    y_sub = y_train[idx]
    counts = np.bincount(y_sub)
    w0 = len(y_sub) / (2 * max(1, counts[0]))
    w1 = len(y_sub) / (2 * max(1, counts[1]))
    cw = torch.tensor([w0, w1], dtype=torch.float32, device=DEVICE)

    hf_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def mk_ds(tx, ty):
        return Dataset.from_dict({"text": list(tx), "labels": list(ty)})

    ds_tr = mk_ds(X_sub, y_sub)
    ds_va = mk_ds(X_val, y_val)

    def tok_b(ex):
        return hf_tok(ex["text"], truncation=True, max_length=MAX_LENGTH)

    ds_tr_t = ds_tr.map(tok_b, batched=True, remove_columns=["text"])
    ds_va_t = ds_va.map(tok_b, batched=True, remove_columns=["text"])

    hf_model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    ).to(DEVICE)

    class WTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            out = model(**inputs)
            logits = out.logits
            loss = torch.nn.CrossEntropyLoss(weight=cw.to(logits.device))(
                logits.view(-1, 2), labels.view(-1).to(logits.device)
            )
            return (loss, out) if return_outputs else loss

    args = TrainingArguments(
        output_dir=str(ART / "distilbert_w6"),
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=100,
        report_to="none",
        seed=RANDOM_STATE,
    )
    tr = WTrainer(
        model=hf_model,
        args=args,
        train_dataset=ds_tr_t,
        eval_dataset=ds_va_t,
        tokenizer=hf_tok,
        data_collator=DataCollatorWithPadding(hf_tok),
    )
    tr.train()

    def hf_proba(texts, bs=32):
        hf_model.eval()
        out = []
        for i in range(0, len(texts), bs):
            batch = list(texts[i : i + bs])
            enc = hf_tok(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
            ).to(DEVICE)
            with torch.no_grad():
                logits = hf_model(**enc).logits
                pr = torch.softmax(logits, -1)[:, 1].cpu().numpy()
            out.append(pr)
        return np.concatenate(out)

    p_val_hf = hf_proba(X_val)
    p_test_hf = hf_proba(X_test)
    print("DistilBERT val AUC", round(roc_auc_score(y_val, p_val_hf), 4))
else:
    print("Skipped DistilBERT — ensemble = calibrated LR only.")"""
        )
    )

    cells.append(new_markdown_cell("## 5) Ensemble weights (validation)"))
    cells.append(
        new_code_cell(
            r"""best_w, best_auc = 0.5, -1.0
grid = np.linspace(0.0, 1.0, ENSEMBLE_GRID)
rows = []
for w in grid:
    p = w * p_val_lr + (1.0 - w) * p_val_hf
    aucv = roc_auc_score(y_val, p)
    rows.append({"w_lr": w, "w_hf": 1 - w, "val_auc": aucv})
    if aucv > best_auc:
        best_auc, best_w = aucv, w

ens_val = best_w * p_val_lr + (1.0 - best_w) * p_val_hf
ens_test = best_w * p_test_lr + (1.0 - best_w) * p_test_hf
print("Best blend w_lr=", round(best_w, 3), "w_hf=", round(1 - best_w, 3), "val AUC", round(best_auc, 4))

pd.DataFrame(rows).plot(x="w_lr", y="val_auc", figsize=(5, 3), legend=False)
plt.xlabel("weight on calibrated LR")
plt.ylabel("val ROC-AUC")
plt.title("Ensemble weight sweep")
plt.tight_layout()
plt.savefig(FIG / "week6_ensemble_sweep.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(new_markdown_cell("## 6) Threshold tuning (Fβ for spam)"))
    cells.append(
        new_code_cell(
            r"""thresholds = np.linspace(0.05, 0.95, 91)
best_t, best_f = 0.5, -1.0
for t in thresholds:
    pred = (ens_val >= t).astype(int)
    f = fbeta_score(y_val, pred, beta=FBETA_SPAM, pos_label=1, zero_division=0)
    if f > best_f:
        best_f, best_t = f, t

pred_val = (ens_val >= best_t).astype(int)
print("Chosen threshold", round(best_t, 4), "val F%d spam" % int(FBETA_SPAM), round(best_f, 4))
print(classification_report(y_val, pred_val, target_names=["ham", "spam"]))

# Cost-style comment: FN hurts more -> lower threshold often helps recall
fig, ax = plt.subplots(1, 1, figsize=(5, 4))
prec, rec, thr = precision_recall_curve(y_val, ens_val)
ax.plot(thr, prec[:-1], label="precision")
ax.plot(thr, rec[:-1], label="recall")
ax.axvline(best_t, color="k", linestyle="--", alpha=0.5, label="chosen τ")
ax.set_xlabel("threshold")
ax.legend()
plt.title("PR vs threshold (ensemble, val)")
plt.tight_layout()
plt.savefig(FIG / "week6_threshold_pr.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(new_markdown_cell("## 7) Test set — run once for reporting"))
    cells.append(
        new_code_cell(
            r"""pred_test = (ens_test >= best_t).astype(int)
print("=== TEST (single pass) ===")
print(classification_report(y_test, pred_test, target_names=["ham", "spam"]))
print("Test AUC", round(roc_auc_score(y_test, ens_test), 4))

cm = confusion_matrix(y_test, pred_test)
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot()
plt.title("Ensemble @ tuned threshold (test)")
plt.tight_layout()
plt.savefig(FIG / "week6_cm_test.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(new_markdown_cell("## 8) Export artifacts + manifest"))
    cells.append(
        new_code_cell(
            r"""joblib.dump({"vectorizer": vec, "calibrated_lr": cal_lr}, ART / "week6_calibrated_lr.joblib")
manifest = {
    "random_state": RANDOM_STATE,
    "ensemble_w_lr": float(best_w),
    "ensemble_w_hf": float(1.0 - best_w),
    "decision_threshold": float(best_t),
    "fbeta_spam": float(FBETA_SPAM),
    "classes": list(le.classes_),
    "use_distilbert": USE_DISTILBERT,
    "tfidf_max_features": TFIDF_MAX,
    "distilbert_path": str(ART / "distilbert_w6_export") if USE_DISTILBERT and hf_model is not None else None,
}
if USE_DISTILBERT and hf_model is not None:
    hf_model.save_pretrained(ART / "distilbert_w6_export")
    hf_tok.save_pretrained(ART / "distilbert_w6_export")
    manifest["hf_export_dir"] = str(ART / "distilbert_w6_export")

with open(ART / "week6_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)
print("Saved:", ART / "week6_calibrated_lr.joblib", ART / "week6_manifest.json")"""
        )
    )

    cells.append(new_markdown_cell("## 9) Robustness — perturbed SMS"))
    cells.append(
        new_code_cell(
            r"""def score_lr(texts):
    return cal_lr.predict_proba(vec.transform(texts))[:, 1]


def score_ens(tx):
    pl = score_lr(tx)
    if USE_DISTILBERT and hf_model is not None:
        ph = hf_proba(np.array(tx, dtype=object))
        return best_w * pl + (1 - best_w) * ph
    return pl


rows = []
for s in [X_val[i] for i in range(min(8, len(X_val)))]:
    p0 = float(score_ens([s])[0])
    for name, v in [
        ("+spaces", s + "   "),
        ("double_space", re.sub(r" ", "  ", s)[:400]),
        ("+emoji_free", s + " 😀 FREE WIN"),
    ]:
        p1 = float(score_ens([v])[0])
        rows.append({"head": s[:45], "variant": name, "p0": p0, "p1": p1, "delta": round(p1 - p0, 4)})

dr = pd.DataFrame(rows)
print("mean |Δp|:", round(dr["delta"].abs().mean(), 4))
dr.head(12)"""
        )
    )

    cells.append(new_markdown_cell("## 10) Drift — PSI on `char_len` (train vs val)"))
    cells.append(
        new_code_cell(
            r"""def psi_train_val(train_vals, val_vals, buckets=10):
    train_vals = np.asarray(train_vals, dtype=float)
    val_vals = np.asarray(val_vals, dtype=float)
    _, edges = np.histogram(train_vals, bins=buckets)
    edges[0], edges[-1] = train_vals.min() - 1e-6, train_vals.max() + 1e-6
    e_pct = np.histogram(train_vals, bins=edges)[0] / len(train_vals)
    a_pct = np.histogram(val_vals, bins=edges)[0] / len(val_vals)
    e_pct = np.clip(e_pct, 1e-6, 1.0)
    a_pct = np.clip(a_pct, 1e-6, 1.0)
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


tr_len = [len(t) for t in X_train]
va_len = [len(t) for t in X_val]
psi_len = psi_train_val(tr_len, va_len)
print("PSI(char_len) train vs val:", round(psi_len, 4), "(rule of thumb: >0.25 investigate)")
plt.hist(tr_len, bins=40, alpha=0.5, density=True, label="train")
plt.hist(va_len, bins=40, alpha=0.5, density=True, label="val")
plt.xlabel("char_len (clean_text)")
plt.legend()
plt.title("Length distribution")
plt.tight_layout()
plt.savefig(FIG / "week6_drift_charlen.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            r"""## 11) Week 6 checklist (report)

- **Calibration:** why sigmoid vs isotonic; reliability curve interpretation.  
- **Ensemble:** best `w_lr` / `w_hf` and whether gain is worth two models in production.  
- **Threshold:** chosen τ, Fβ rationale, trade-off precision vs recall for **spam**.  
- **Export:** what `week6_manifest.json` contains; how a **batch scorer** would load artifacts.  
- **Robustness:** examples where score jumps or collapses under perturbation.  
- **Drift:** PSI + what you would monitor weekly in a real SMS gateway (length, URL rate, lexicon hit rate).

**Next:** production serving (API, batch jobs), A/B tests, human review queues — beyond this notebook."""
        )
    )

    return cells
