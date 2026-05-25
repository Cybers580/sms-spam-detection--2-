"""Cells for Kaggle_Week5 — transformers + classical + LLM-style demo (Kaggle self-contained)."""
from __future__ import annotations

from nbformat.v4 import new_code_cell, new_markdown_cell


def week5_cells():
    """Return list of nbformat cells for Week 5 workflow notebook."""
    cells = []

    cells.append(
        new_markdown_cell(
            """# Week 5 — SMS spam: classical ML, BERT, DistilBERT & LLM-style layer (Kaggle)

**Self-contained:** attach **`tinu10kumar/sms-spam-dataset`** + turn on **GPU** (recommended for transformer training).

This notebook follows a typical **Week 5 workflow**: messy-SMS cleaning, baselines (TF-IDF), **fine-tuned BERT & DistilBERT**, optional **SMOTE** on classical features, **stratified CV** sketch, and an **instruction-style model** for few-shot / explanation (stand-in for full **LLaMA** on limited compute).

### Realistic Kaggle limits
- **LLaMA** (Meta) usually needs access approval, a large GPU, and careful prompting. Here we use **`google/flan-t5-small`** as a **teaching stand-in** for Option A/B (few-shot label + short rationale). Swap in LLaMA when you have credentials and hardware.
- Reduce **`N_TRAIN_DL`** / **`EPOCHS`** if you hit OOM or time limits.

### Suggested order
1. Run **Setup → Data & cleaning**.  
2. **Classical ML** (fast).  
3. **BERT** then **DistilBERT** (slower).  
4. **LLM-style** cells (optional, CPU OK).  
5. **Compare & plots**."""
        )
    )

    cells.append(new_markdown_cell("## 0) Install packages"))
    cells.append(
        new_code_cell(
            """!pip install -q transformers accelerate evaluate datasets imbalanced-learn emoji xgboost lightgbm"""
        )
    )

    cells.append(new_markdown_cell("## 1) Paths & imports"))
    cells.append(
        new_code_cell(
            """from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import emoji
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")

WORK = Path("/kaggle/working")
FIG = WORK / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# --- Speed / size knobs (lower if OOM or slow) ---
N_TRAIN_DL = 8000   # max rows for BERT / DistilBERT fine-tune sample
EPOCHS = 1
BATCH_SIZE = 16 if DEVICE.type == "cuda" else 8
MAX_LENGTH = 128
TFIDF_MAX = 8000"""
        )
    )

    cells.append(new_markdown_cell("## 2) Load data & standardize columns"))
    cells.append(
        new_code_cell(
            """def load_raw_combined_csv(path=None):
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
    tcol = next((c for c in text_names if c in df.columns), None)
    ycol = next((c for c in target_names if c in df.columns), None)
    if tcol is None or ycol is None:
        raise ValueError("Need text + label columns. Got: " + str(list(df.columns)))
    return df[[tcol, ycol]].rename(columns={tcol: "text", ycol: "target"})


raw = load_raw_combined_csv()
df = standardize_sms_columns(raw)
print(df.shape, df["target"].value_counts())"""
        )
    )

    cells.append(
        new_markdown_cell(
            """## 3) Clean SMS text (noise, emoji, light slang)

**Course theme:** SMS is messy — we normalize without destroying signal."""
        )
    )
    cells.append(
        new_code_cell(
            r"""SLANG = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "b4": "before",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "np": "no problem",
    "idk": "i do not know",
    "omg": "oh my god",
    "lol": "laughing",
    "btw": "by the way",
    "asap": "as soon as possible",
    "gr8": "great",
    "bday": "birthday",
}

RISK_WORDS = re.compile(
    r"\b(?:free|win|winner|urgent|verify|click|prize|otp|bank|bitcoin|congratulations)\b", re.I
)


def clean_sms(text: str) -> str:
    import unicodedata as u

    if pd.isna(text):
        return ""
    t = str(text)
    t = emoji.replace_emoji(t, replace=" ")
    t = u.normalize("NFKC", t)
    t = t.lower()
    t = re.sub(r"https?://\S+|www\.\S+", " URL ", t)
    t = re.sub(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", " EMAIL ", t)
    tokens = re.findall(r"[a-z0-9']+|[^\s]", t)
    out = []
    for tok in tokens:
        base = re.sub(r"^[^a-z0-9']+", "", tok)
        base = re.sub(r"[^a-z0-9']+$", "", base)
        if base in SLANG:
            out.append(SLANG[base])
        else:
            out.append(tok)
    t = " ".join(out)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def engineer_features(texts: pd.Series) -> pd.DataFrame:
    t = texts.fillna("").astype(str)
    return pd.DataFrame(
        {
            "char_len": t.str.len(),
            "word_count": t.str.split().str.len(),
            "digit_count": t.str.count(r"\d"),
            "url_like": t.str.count("url"),
            "risk_hits": t.map(lambda s: len(RISK_WORDS.findall(s))),
            "upper_ratio": t.map(lambda s: sum(1 for c in s if c.isupper()) / len(s) if s else 0.0),
        }
    )


df["clean_text"] = df["text"].map(clean_sms)
df = df[df["clean_text"].str.len() > 0]
le = LabelEncoder()
df["label"] = le.fit_transform(df["target"].astype(str).str.lower())
# Expect ham=0 spam=1 after fit; fix order if needed
classes = list(le.classes_)
print("Label classes (0,1,...):", classes)
feat_eng = engineer_features(df["clean_text"])
df = pd.concat([df.reset_index(drop=True), feat_eng.reset_index(drop=True)], axis=1)
df.head()"""
        )
    )

    cells.append(
        new_markdown_cell(
            """## 4) Stratified train / validation / test

**Security framing:** keep **spam/ham ratio** stable across splits."""
        )
    )
    cells.append(
        new_code_cell(
            """X_txt = df["clean_text"].values
y = df["label"].values
numX = df[["char_len", "word_count", "digit_count", "url_like", "risk_hits", "upper_ratio"]].values

X_train, X_temp, y_train, y_temp, num_tr, num_temp = train_test_split(
    X_txt, y, numX, test_size=0.3, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test, num_va, num_te = train_test_split(
    X_temp, y_temp, num_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
)
print("train/val/test:", len(y_train), len(y_val), len(y_test), "spam rate:", y_train.mean())"""
        )
    )

    cells.append(new_markdown_cell("## 5) Classical ML — TF-IDF + baselines"))
    cells.append(
        new_code_cell(
            """vec = TfidfVectorizer(max_features=TFIDF_MAX, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
Xtr = vec.fit_transform(X_train)
Xva = vec.transform(X_val)
Xte = vec.transform(X_test)

results = {}


def eval_classical(name, clf, Xv, Xt, yv, yt):
    clf.fit(Xtr, y_train)
    pv = clf.predict_proba(Xv)[:, 1]
    pt = clf.predict_proba(Xt)[:, 1]
    results[name] = {
        "clf": clf,
        "proba_val": pv,
        "proba_test": pt,
        "pred_val": (pv >= 0.5).astype(int),
    }
    print(name, "val AUC", round(roc_auc_score(yv, pv), 4))
    print(classification_report(yv, results[name]["pred_val"], target_names=["ham", "spam"]))


eval_classical(
    "LR_tfidf",
    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    Xva,
    Xte,
    y_val,
    y_test,
)
eval_classical(
    "MNB_tfidf",
    MultinomialNB(),
    Xva,
    Xte,
    y_val,
    y_test,
)
eval_classical(
    "RF_tfidf",
    RandomForestClassifier(
        n_estimators=120, max_depth=24, class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
    ),
    Xva,
    Xte,
    y_val,
    y_test,
)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 5b) XGBoost & LightGBM (optional baselines)

Uses **dense** truncated TF-IDF to keep memory reasonable."""
        )
    )
    cells.append(
        new_code_cell(
            """from sklearn.decomposition import TruncatedSVD
import xgboost as xgb
import lightgbm as lgb

svd = TruncatedSVD(n_components=120, random_state=RANDOM_STATE)
Xd_tr = np.hstack([svd.fit_transform(Xtr), num_tr])
Xd_va = np.hstack([svd.transform(Xva), num_va])
Xd_te = np.hstack([svd.transform(Xte), num_te])

xgb_clf = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    scale_pos_weight=(y_train == 0).sum() / max(1, (y_train == 1).sum()),
)
xgb_clf.fit(Xd_tr, y_train)
pv = xgb_clf.predict_proba(Xd_va)[:, 1]
results["XGB_SVD+numerics"] = {"proba_val": pv, "pred_val": (pv >= 0.5).astype(int)}
print("XGB val AUC", round(roc_auc_score(y_val, pv), 4))

lgb_clf = lgb.LGBMClassifier(
    n_estimators=200,
    max_depth=-1,
    learning_rate=0.05,
    class_weight="balanced",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=-1,
)
lgb_clf.fit(Xd_tr, y_train)
pv2 = lgb_clf.predict_proba(Xd_va)[:, 1]
results["LGBM_SVD+numerics"] = {"proba_val": pv2, "pred_val": (pv2 >= 0.5).astype(int)}
print("LGBM val AUC", round(roc_auc_score(y_val, pv2), 4))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 5c) SMOTE (classical / tabular only)

**Note:** apply on **numeric/SVD** features, **not** on raw transformer embeddings."""
        )
    )
    cells.append(
        new_code_cell(
            """from imblearn.over_sampling import SMOTE

sm = SMOTE(random_state=RANDOM_STATE)
Xd_tr_s, y_tr_s = sm.fit_resample(Xd_tr, y_train)
lr_s = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_STATE)
lr_s.fit(Xd_tr_s, y_tr_s)
pv = lr_s.predict_proba(Xd_va)[:, 1]
results["LR_SVD_SMOTE"] = {"proba_val": pv, "pred_val": (pv >= 0.5).astype(int)}
print("LR+SMOTE val AUC", round(roc_auc_score(y_val, pv), 4))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 5d) Stratified K-Fold (classical sanity check)

Small **k=3** on **train+val** pool for speed."""
        )
    )
    cells.append(
        new_code_cell(
            """from sklearn.base import clone

pool_X = vec.transform(np.concatenate([X_train, X_val]))
pool_y = np.concatenate([y_train, y_val])
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
fold_aucs = []
base = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
for i, (tr_idx, va_idx) in enumerate(skf.split(pool_X, pool_y)):
    clf = clone(base)
    clf.fit(pool_X[tr_idx], pool_y[tr_idx])
    pr = clf.predict_proba(pool_X[va_idx])[:, 1]
    fold_aucs.append(roc_auc_score(pool_y[va_idx], pr))
    print(f"fold {i+1} AUC", round(fold_aucs[-1], 4))
print("mean AUC", round(np.mean(fold_aucs), 4), "+/-", round(np.std(fold_aucs), 4))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """## 6) Transformers — BERT & DistilBERT

**Tips:** learning rate is sensitive; **class weights** via `Trainer` `compute_loss` hook below (weighted CE)."""
        )
    )
    cells.append(
        new_code_cell(
            """from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

# subsample for DL (full training set can be huge)
idx = np.random.RandomState(RANDOM_STATE).choice(len(X_train), size=min(N_TRAIN_DL, len(X_train)), replace=False)
X_tr_s = X_train[idx]
y_tr_s = y_train[idx]

tok_bert = AutoTokenizer.from_pretrained("bert-base-uncased")
tok_dis = AutoTokenizer.from_pretrained("distilbert-base-uncased")

counts = np.bincount(y_tr_s)
w0, w1 = len(y_tr_s) / (2 * max(1, counts[0])), len(y_tr_s) / (2 * max(1, counts[1]))
class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=DEVICE)
print("class weights", class_weights.cpu().numpy())


def make_ds(texts, labels):
    return Dataset.from_dict({"text": list(texts), "labels": list(labels)})


def build_trainer(model_name, tok, train_texts, train_labels, val_texts, val_labels, run_name):
    ds_tr = make_ds(train_texts, train_labels)
    ds_va = make_ds(val_texts, val_labels)

    def tok_batch(examples):
        return tok(examples["text"], truncation=True, max_length=MAX_LENGTH)

    ds_tr_t = ds_tr.map(tok_batch, batched=True, remove_columns=["text"])
    ds_va_t = ds_va.map(tok_batch, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model.to(DEVICE)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        pr = torch.softmax(torch.tensor(logits), dim=-1).numpy()[:, 1]
        pred = (pr >= 0.5).astype(int)
        return {
            "roc_auc": roc_auc_score(labels, pr),
            "f1_spam": classification_report(
                labels, pred, target_names=["ham", "spam"], output_dict=True, zero_division=0
            )["spam"]["f1-score"],
        }

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            w = class_weights.to(logits.device)
            loss_fct = torch.nn.CrossEntropyLoss(weight=w)
            loss = loss_fct(logits.view(-1, 2), labels.view(-1).to(logits.device))
            return (loss, outputs) if return_outputs else loss

    args = TrainingArguments(
        output_dir=str(WORK / f"hf_{run_name}"),
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE * 2,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        seed=RANDOM_STATE,
        load_best_model_at_end=False,
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=ds_tr_t,
        eval_dataset=ds_va_t,
        tokenizer=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    return model, trainer, ds_va_t


print("--- Fine-tuning BERT ---")
model_bert, tr_bert, _ = build_trainer(
    "bert-base-uncased", tok_bert, X_tr_s, y_tr_s, X_val, y_val, "bert"
)

print("--- Fine-tuning DistilBERT ---")
model_dis, tr_dis, _ = build_trainer(
    "distilbert-base-uncased", tok_dis, X_tr_s, y_tr_s, X_val, y_val, "distilbert"
)"""
        )
    )

    cells.append(
        new_markdown_cell(
            """### 6b) Transformer probabilities on validation (for ROC table)"""
        )
    )
    cells.append(
        new_code_cell(
            """def val_proba_hf(model, tok, texts, batch_size=32):
    model.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        batch = list(texts[i : i + batch_size])
        enc = tok(batch, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**enc).logits
            pr = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        probs.append(pr)
    return np.concatenate(probs)


pb = val_proba_hf(model_bert, tok_bert, X_val)
pd_ = val_proba_hf(model_dis, tok_dis, X_val)
results["BERT_finetuned"] = {"proba_val": pb, "pred_val": (pb >= 0.5).astype(int)}
results["DistilBERT_finetuned"] = {"proba_val": pd_, "pred_val": (pd_ >= 0.5).astype(int)}
print("BERT val AUC", round(roc_auc_score(y_val, pb), 4))
print("DistilBERT val AUC", round(roc_auc_score(y_val, pd_), 4))"""
        )
    )

    cells.append(
        new_markdown_cell(
            """## 7) LLM-style layer (Option A / B) — **Flan-T5 stand-in for LLaMA**

**Option A:** few-shot prompt → model generates `spam` / `ham`.  
**Option B:** use **BERT** label + T5 to generate a **one-sentence rationale** (hybrid).

Replace with **LLaMA** when you have GPU memory + Hugging Face access."""
        )
    )
    cells.append(
        new_code_cell(
            """from transformers import AutoModelForSeq2SeqLM, AutoTokenizer as ATok

llm_name = "google/flan-t5-small"
llm_tok = ATok.from_pretrained(llm_name)
llm_model = AutoModelForSeq2SeqLM.from_pretrained(llm_name).to(DEVICE)
llm_model.eval()

few_shot = '''Classify each SMS as exactly one word: spam or ham.
Examples:
SMS: Congratulations! You won $1000. Reply WIN.
Label: spam
SMS: See you at 6pm for dinner.
Label: ham
SMS: {sms}
Label:'''

N_DEMO = 12
demo_idx = np.random.RandomState(0).choice(len(X_val), size=min(N_DEMO, len(X_val)), replace=False)
llm_preds = []
for i in demo_idx:
    sms = X_val[i][:280]
    prompt = few_shot.format(sms=sms)
    enc = llm_tok(prompt, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
    with torch.no_grad():
        out = llm_model.generate(**enc, max_new_tokens=8, do_sample=False)
    text = llm_tok.decode(out[0], skip_special_tokens=True).strip().lower()
    pred = 1 if "spam" in text and "ham" not in text[:8] else (0 if "ham" in text else int("spam" in text))
    llm_preds.append((sms[:60], text, pred, y_val[i]))

for row in llm_preds[:5]:
    print("SMS:", row[0], "... | out:", row[1], "| pred", row[2], "true", row[3])

# Option B: explanation for one example using BERT prediction
ex = X_val[0]
bert_label = "spam" if results["BERT_finetuned"]["pred_val"][0] == 1 else "ham"
exp_prompt = f"Explain in one short sentence why this SMS might be {bert_label}: {ex[:200]}"
enc = llm_tok(exp_prompt, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
with torch.no_grad():
    out = llm_model.generate(**enc, max_new_tokens=40, do_sample=False)
print("\\nHybrid explanation:\\n", llm_tok.decode(out[0], skip_special_tokens=True))"""
        )
    )

    cells.append(new_markdown_cell("## 8) Model comparison & cybersecurity metrics"))
    cells.append(
        new_code_cell(
            """rows = []
for name, d in results.items():
    pv = d["proba_val"]
    pred = d["pred_val"]
    rep = classification_report(y_val, pred, target_names=["ham", "spam"], output_dict=True, zero_division=0)
    rows.append(
        {
            "model": name,
            "spam_precision": rep["spam"]["precision"],
            "spam_recall": rep["spam"]["recall"],
            "spam_f1": rep["spam"]["f1-score"],
            "roc_auc": roc_auc_score(y_val, pv),
        }
    )
cmp = pd.DataFrame(rows).sort_values("spam_recall", ascending=False)
display(cmp.round(4))

cmp.to_csv(FIG / "week5_model_comparison.csv", index=False)
print("Saved", FIG / "week5_model_comparison.csv")"""
        )
    )

    cells.append(new_markdown_cell("## 9) ROC & precision–recall curves"))
    cells.append(
        new_code_cell(
            """fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, d in results.items():
    if "proba_val" not in d:
        continue
    fpr, tpr, _ = roc_curve(y_val, d["proba_val"])
    axes[0].plot(fpr, tpr, label=f"{name[:18]} AUC={auc(fpr, tpr):.2f}")
    prec, rec, _ = precision_recall_curve(y_val, d["proba_val"])
    axes[1].plot(rec, prec, label=name[:18])
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
axes[0].set_title("ROC (validation)")
axes[0].legend(fontsize=6, loc="lower right")
axes[1].set_title("Precision–Recall (validation)")
axes[1].legend(fontsize=6, loc="lower left")
plt.tight_layout()
plt.savefig(FIG / "week5_roc_pr.png", dpi=120, bbox_inches="tight")
plt.show()

# Confusion matrix for BERT
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
cm = confusion_matrix(y_val, results["BERT_finetuned"]["pred_val"])
ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(ax=ax, colorbar=False)
ax.set_title("BERT (val)")
plt.tight_layout()
plt.savefig(FIG / "week5_cm_bert.png", dpi=120, bbox_inches="tight")
plt.show()"""
        )
    )

    cells.append(
        new_markdown_cell(
            """## 10) Selecting models (recall-first)

**Typical pattern:** prioritize **spam recall** (missed spam = user harm), then check **precision** (false alarms).  
**Deployment:** DistilBERT often best **speed/accuracy** trade-off; BERT if you need max score; **LLM** for **explanations** (watch **hallucinations**).

## 11) System integration (conceptual)

| Role | Action |
|------|--------|
| User | Submits SMS |
| Detector | BERT/DistilBERT or classical model → score |
| Explainer | LLM / Flan-T5 → short rationale + flags |
| Admin | Monitors drift, blocklists, retraining |

## 12) Reporting checklist

- Compare **classical vs BERT vs DistilBERT** (table above).  
- Discuss **LLM** outputs **qualitatively** (accuracy on tiny few-shot set is not fair vs supervised models).  
- **Limitations:** class imbalance, **SMS slang**, **GPU cost**, **LLM hallucination**, dataset ≠ live carrier traffic.

---

**Done.** Save a **Kaggle version** (Save & Run All) before presenting."""
        )
    )

    return cells
