"""Optional quick DistilBERT fine-tune; pairs with LR bundle from training_lr for ensemble scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.nn import CrossEntropyLoss
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset

from backend.training_lr import _standardize_columns, run_lr_experiment
from src.sms_scoring_text import clean_sms_for_week6_bundle


def _pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_distilbert_experiment(
    csv_path: Path,
    artifact_dir: Path,
    text_column: str = "text",
    label_column: str = "target",
    random_state: int = 42,
    max_train: int = 800,
    epochs: int = 1,
    batch_size: int = 8,
    max_length: int = 128,
    ensemble_w_lr: float = 0.05,
    ensemble_w_hf: float = 0.95,
    learning_rate: float = 2e-5,
) -> dict:
    """Train LR bundle + quick DistilBERT; write manifest compatible with ScoringService."""
    lr_metrics = run_lr_experiment(
        csv_path, artifact_dir, text_column=text_column, label_column=label_column, random_state=random_state
    )
    artifact_dir.mkdir(parents=True, exist_ok=True)
    device = _pick_device()

    raw = pd.read_csv(csv_path)
    df = _standardize_columns(raw, text_column, label_column)
    df["clean_text"] = df["text"].map(clean_sms_for_week6_bundle)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    df = df[df["target"].notna()].reset_index(drop=True)

    le = LabelEncoder()
    df["y"] = le.fit_transform(df["target"].astype(str).str.lower())
    X_txt = df["clean_text"].values
    y = df["y"].values

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_txt, y, test_size=0.3, stratify=y, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=random_state
    )

    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X_train), size=min(max_train, len(X_train)), replace=False)
    X_sub = X_train[idx]
    y_sub = y_train[idx]

    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def apply_tok(ex):
        return tok(ex["text"], truncation=True, max_length=max_length)

    ds_tr = (
        Dataset.from_dict({"text": list(X_sub), "labels": list(y_sub)})
        .map(apply_tok, batched=True, remove_columns=["text"])
    )
    ds_va = (
        Dataset.from_dict({"text": list(X_val), "labels": list(y_val)})
        .map(apply_tok, batched=True, remove_columns=["text"])
    )

    n_cls = len(le.classes_)
    model = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=n_cls
    ).to(device)
    counts = np.bincount(y_sub)
    w0 = len(y_sub) / (2 * max(1, counts[0]))
    w1 = len(y_sub) / (2 * max(1, counts[1]))
    cw = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    class WTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            out = model(**inputs)
            logits = out.logits
            loss = CrossEntropyLoss(weight=cw.to(logits.device))(
                logits.view(-1, n_cls), labels.view(-1).to(logits.device)
            )
            return (loss, out) if return_outputs else loss

    hf_out = artifact_dir / "distilbert_w6_export"
    args = TrainingArguments(
        output_dir=str(artifact_dir / "hf_trainer"),
        learning_rate=float(learning_rate),
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        report_to="none",
        seed=random_state,
    )
    tr = WTrainer(
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        tokenizer=tok,
        data_collator=DataCollatorWithPadding(tok),
    )
    tr.train()
    model.save_pretrained(hf_out)
    tok.save_pretrained(hf_out)

    spam_idx = list(le.classes_).index("spam") if "spam" in list(le.classes_) else 1

    def hf_proba(texts):
        model.eval()
        prs = []
        for i in range(0, len(texts), 16):
            batch = list(texts[i : i + 16])
            enc = tok(
                batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                logits = model(**enc).logits
                p = torch.softmax(logits, -1)[:, spam_idx].cpu().numpy()
            prs.append(p)
        return np.concatenate(prs)

    p_val = hf_proba(list(X_val))
    p_test = hf_proba(list(X_test))
    thr = float(lr_metrics["threshold"])
    pred_test = (p_test >= thr).astype(int)
    target_names = [str(x) for x in le.classes_]
    report_test = classification_report(y_test, pred_test, target_names=target_names, output_dict=True)
    cm_test = confusion_matrix(y_test, pred_test).tolist()

    s = ensemble_w_lr + ensemble_w_hf
    w_lr = ensemble_w_lr / s if s else 1.0
    w_hf = ensemble_w_hf / s if s else 0.0
    manifest_path = Path(lr_metrics["manifest_path"])
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m.update(
        {
            "ensemble_w_lr": w_lr,
            "ensemble_w_hf": w_hf,
            "use_distilbert": True,
            "decision_threshold": thr,
            "distilbert_path": str(hf_out),
            "hf_export_dir": str(hf_out),
            "note": m.get("note", "") + " + distilbert quick train",
        }
    )
    manifest_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

    return {
        **lr_metrics,
        "hf_val_auc": float(roc_auc_score(y_val, p_val)),
        "hf_test_auc": float(roc_auc_score(y_test, p_test)),
        "classification_report_test_hf_only": report_test,
        "confusion_matrix_test_hf_only": cm_test,
        "hf_export_dir": str(hf_out),
    }
