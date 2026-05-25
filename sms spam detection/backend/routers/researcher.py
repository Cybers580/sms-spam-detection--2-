"""Researcher dataset upload, training, metrics, deployment workflow, and insights."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import load_settings
from backend.database import get_db
from backend.deps import require_roles
from backend.hf_attention import distilbert_token_highlights
from backend.openai_explain import interpret_difficult_case
from backend.orm_models import Dataset, Experiment, User
from backend.platform_audit import bump_openai_explain, log_audit
from backend.training_hf import run_distilbert_experiment
from backend.training_lr import run_lr_experiment
from src.sms_scoring_text import clean_sms_for_week6_bundle

router = APIRouter(prefix="/api/researcher", tags=["researcher"])
Researcher = Annotated[User, Depends(require_roles("researcher", "admin"))]


def _client_ip(request: Request) -> str | None:
    x = request.headers.get("x-forwarded-for")
    if x:
        return x.split(",")[0].strip()[:64] or None
    c = request.client
    return c.host if c else None


def _upload_dir(user_id: int) -> Path:
    root = load_settings().repo_root / "data" / "uploads" / str(user_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _exp_dir(exp_id: int) -> Path:
    root = load_settings().repo_root / "data" / "experiments" / str(exp_id)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _parse_deployment(exp: Experiment) -> dict[str, Any]:
    base = {
        "is_candidate": False,
        "submitted_for_review": False,
        "version_tag": "",
        "notes": "",
        "submitted_at": None,
    }
    if not exp.deployment_json:
        return dict(base)
    try:
        data = json.loads(exp.deployment_json)
        if not isinstance(data, dict):
            return dict(base)
        out = dict(base)
        out.update({k: data.get(k, out[k]) for k in base})
        return out
    except json.JSONDecodeError:
        return dict(base)


def _dump_deployment(data: dict[str, Any]) -> str:
    clean = {
        "is_candidate": bool(data.get("is_candidate", False)),
        "submitted_for_review": bool(data.get("submitted_for_review", False)),
        "version_tag": str(data.get("version_tag", ""))[:128],
        "notes": str(data.get("notes", ""))[:4000],
        "submitted_at": data.get("submitted_at"),
    }
    return json.dumps(clean)


def _dataframe_for_dataset(ds: Dataset) -> pd.DataFrame:
    raw = pd.read_csv(ds.stored_path)
    lower = {str(c).strip().lstrip("\ufeff").lower().replace(" ", "_"): c for c in raw.columns}
    tkey = ds.text_column.strip().lower()
    ykey = ds.label_column.strip().lower()
    if tkey not in lower or ykey not in lower:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset columns invalid. Need '{ds.text_column}', '{ds.label_column}'.",
        )
    tc, yc = lower[tkey], lower[ykey]
    return raw[[tc, yc]].rename(columns={tc: "text", yc: "target"})


def _misclassification_rate(m: dict) -> float | None:
    cm = m.get("confusion_matrix_test")
    if not cm or not isinstance(cm, list):
        return None
    try:
        flat = sum(cm, [])
        if len(flat) != 4:
            return None
        tn, fp, fn, tp = flat[0], flat[1], flat[2], flat[3]
        n = tn + fp + fn + tp
        if not n:
            return None
        return float(fp + fn) / float(n)
    except (TypeError, IndexError):
        return None


def _accuracy_from_metrics(m: dict) -> float | None:
    rep = m.get("classification_report_test")
    if not isinstance(rep, dict):
        return None
    a = rep.get("accuracy")
    try:
        return float(a) if a is not None else None
    except (TypeError, ValueError):
        return None


def _evaluation_bundle(metrics: dict) -> dict[str, Any]:
    rep = metrics.get("classification_report_test") or {}
    per_class = {k: v for k, v in rep.items() if isinstance(v, dict)}
    roc = {}
    if metrics.get("test_auc") is not None:
        roc["roc_auc_lr_calibrated"] = metrics.get("test_auc")
    if metrics.get("hf_test_auc") is not None:
        roc["roc_auc_distilbert_probs"] = metrics.get("hf_test_auc")
    return {
        "accuracy": rep.get("accuracy"),
        "macro_avg": rep.get("macro avg"),
        "weighted_avg": rep.get("weighted avg"),
        "per_class": per_class,
        "confusion_matrix_test": metrics.get("confusion_matrix_test"),
        "classification_report_test_raw": rep,
        "roc_auc": roc,
        "false_positives_sample": metrics.get("false_positives_sample", []),
        "false_negatives_sample": metrics.get("false_negatives_sample", []),
        "n_train": metrics.get("n_train"),
        "n_val": metrics.get("n_val"),
        "n_test": metrics.get("n_test"),
        "decision_threshold": metrics.get("threshold"),
    }


def _token_highlights_payload(e: Experiment, text: str, max_length: int) -> dict:
    if not e.metrics_json:
        raise HTTPException(status_code=400, detail="No metrics")
    m = json.loads(e.metrics_json)
    if e.model_type == "distilbert" and e.artifact_dir:
        man_path = Path(e.artifact_dir) / "week6_manifest.json"
        if man_path.is_file():
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
                hf_dir = man.get("distilbert_path") or man.get("hf_export_dir")
                if hf_dir and Path(hf_dir).is_dir():
                    out = distilbert_token_highlights(text[:4000], Path(hf_dir), max_length=max_length)
                    out["method"] = "distilbert_attention"
                    return out
            except (json.JSONDecodeError, FileNotFoundError, OSError):
                pass
    top = m.get("top_spam_terms_train") or []
    low = text.lower()
    hits = []
    for w in top[:50]:
        if isinstance(w, str) and len(w) >= 3 and w.lower() in low:
            hits.append(w)
    return {
        "method": "spam_keyword_overlap",
        "matched_top_spam_terms": hits,
        "hint": "Train DistilBERT or load a HF export for transformer attention highlights.",
    }


@router.get("/dashboard")
def researcher_dashboard(user: Researcher, db: Annotated[Session, Depends(get_db)]):
    datasets = db.scalars(select(Dataset).where(Dataset.owner_id == user.id)).all()
    total_rows = int(sum(d.row_count for d in datasets))
    exps = db.scalars(
        select(Experiment).where(Experiment.owner_id == user.id).order_by(Experiment.created_at.desc())
    ).all()
    n_completed = sum(1 for e in exps if e.status == "completed")
    running = next((e for e in exps if e.status == "running"), None)
    best_acc: float | None = None
    latest_mis: float | None = None
    for e in exps:
        if e.status != "completed" or not e.metrics_json:
            continue
        try:
            m = json.loads(e.metrics_json)
        except json.JSONDecodeError:
            continue
        acc = _accuracy_from_metrics(m)
        if acc is not None and (best_acc is None or acc > best_acc):
            best_acc = acc
    for e in exps:
        if e.status != "completed" or not e.metrics_json:
            continue
        try:
            m = json.loads(e.metrics_json)
        except json.JSONDecodeError:
            continue
        latest_mis = _misclassification_rate(m)
        if latest_mis is not None:
            break
    cur = None
    if running:
        cur = {"id": running.id, "name": running.name, "model_type": running.model_type, "status": "running"}
    elif exps:
        e0 = exps[0]
        cur = {"id": e0.id, "name": e0.name, "model_type": e0.model_type, "status": e0.status}
    return {
        "dataset_total_rows": total_rows,
        "dataset_count": len(datasets),
        "models_trained_completed": n_completed,
        "experiments_total": len(exps),
        "best_accuracy": best_acc,
        "misclassification_rate_latest": latest_mis,
        "current_experiment": cur,
    }


@router.post("/datasets")
async def upload_dataset(
    user: Researcher,
    db: Annotated[Session, Depends(get_db)],
    file: UploadFile = File(...),
    text_column: str = "text",
    label_column: str = "target",
):
    raw_name = (file.filename or "").strip()
    safe_name = Path(raw_name).name
    if not safe_name or not safe_name.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="CSV file required")
    uid = str(uuid.uuid4())[:12]
    path = _upload_dir(user.id) / f"{uid}_{safe_name}"
    with path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        df = pd.read_csv(path)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {e}") from e
    tkey = text_column.strip().lower()
    ykey = label_column.strip().lower()
    cols_lower = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    if tkey not in cols_lower or ykey not in cols_lower:
        path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=f"Columns missing. Need '{text_column}', '{label_column}'. Got {list(df.columns)}",
        )
    ds = Dataset(
        owner_id=user.id,
        original_filename=file.filename,
        stored_path=str(path.resolve()),
        text_column=text_column,
        label_column=label_column,
        row_count=int(len(df)),
    )
    db.add(ds)
    db.commit()
    db.refresh(ds)
    return {"id": ds.id, "row_count": ds.row_count, "stored_path": ds.stored_path}


@router.get("/datasets")
def list_datasets(user: Researcher, db: Annotated[Session, Depends(get_db)]):
    q = select(Dataset).where(Dataset.owner_id == user.id).order_by(Dataset.created_at.desc())
    rows = db.scalars(q).all()
    return [
        {
            "id": d.id,
            "original_filename": d.original_filename,
            "row_count": d.row_count,
            "text_column": d.text_column,
            "label_column": d.label_column,
            "created_at": d.created_at.isoformat(),
        }
        for d in rows
    ]


@router.get("/datasets/{ds_id}/preview")
def dataset_preview(
    ds_id: int,
    user: Researcher,
    db: Annotated[Session, Depends(get_db)],
    limit: int = 30,
):
    ds = db.get(Dataset, ds_id)
    if not ds or ds.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Dataset not found")
    limit = min(max(limit, 1), 200)
    df = _dataframe_for_dataset(ds)
    df["clean_text_preview"] = df["text"].astype(str).map(lambda t: clean_sms_for_week6_bundle(t)[:500])
    tail = df.head(limit)
    return {
        "dataset_id": ds.id,
        "rows": tail.to_dict(orient="records"),
        "columns": list(tail.columns),
        "preview_limit": limit,
    }


@router.get("/datasets/{ds_id}/profile")
def dataset_profile(ds_id: int, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    ds = db.get(Dataset, ds_id)
    if not ds or ds.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = _dataframe_for_dataset(ds)
    df["clean_text"] = df["text"].astype(str).map(clean_sms_for_week6_bundle)
    nonempty = df[df["clean_text"].str.len() > 0]
    labels = df["target"].astype(str).str.lower().value_counts().to_dict()
    dup_raw = int(df.duplicated(subset=["text"]).sum())
    dup_clean = int(nonempty.duplicated(subset=["clean_text"]).sum())
    return {
        "dataset_id": ds.id,
        "row_count_stored": ds.row_count,
        "rows_after_read": len(df),
        "nonempty_clean_rows": int(len(nonempty)),
        "duplicate_text_rows": dup_raw,
        "duplicate_clean_text_rows": dup_clean,
        "label_distribution": labels,
    }


class TrainLRBody(BaseModel):
    dataset_id: int
    name: str = Field(default="lr_experiment", max_length=200)
    test_holdout_fraction: float = Field(default=0.3, ge=0.1, le=0.49)
    validation_fraction_of_holdout: float = Field(default=0.5, ge=0.1, le=0.49)
    lr_max_iter: int = Field(default=2500, ge=100, le=20000)
    tfidf_max: int = Field(default=6000, ge=500, le=50000)


@router.post("/experiments/train-lr")
def train_lr(body: TrainLRBody, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    ds = db.get(Dataset, body.dataset_id)
    if not ds or ds.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Dataset not found")
    exp = Experiment(
        owner_id=user.id,
        dataset_id=ds.id,
        name=body.name,
        model_type="lr",
        status="running",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    art = _exp_dir(exp.id)
    try:
        metrics = run_lr_experiment(
            Path(ds.stored_path),
            art,
            text_column=ds.text_column,
            label_column=ds.label_column,
            test_holdout_fraction=body.test_holdout_fraction,
            validation_fraction_of_holdout=body.validation_fraction_of_holdout,
            lr_max_iter=body.lr_max_iter,
            tfidf_max=body.tfidf_max,
        )
        exp.status = "completed"
        exp.metrics_json = json.dumps(metrics, default=str)
        exp.artifact_dir = str(art.resolve())
        exp.train_samples = metrics.get("n_train")
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)[:4000]
    db.commit()
    db.refresh(exp)
    return {"experiment_id": exp.id, "status": exp.status, "metrics": exp.metrics_json}


class TrainHFBody(BaseModel):
    dataset_id: int
    name: str = Field(default="distilbert_experiment", max_length=200)
    max_train: int = Field(default=600, ge=50, le=5000)
    epochs: int = Field(default=1, ge=1, le=5)
    batch_size: int = Field(default=8, ge=1, le=64)
    max_length: int = Field(default=128, ge=32, le=512)
    learning_rate: float = Field(default=2e-5, ge=1e-6, le=1e-2)


@router.post("/experiments/train-distilbert")
def train_hf(body: TrainHFBody, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    ds = db.get(Dataset, body.dataset_id)
    if not ds or ds.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Dataset not found")
    exp = Experiment(
        owner_id=user.id,
        dataset_id=ds.id,
        name=body.name,
        model_type="distilbert",
        status="running",
    )
    db.add(exp)
    db.commit()
    db.refresh(exp)
    art = _exp_dir(exp.id)
    try:
        metrics = run_distilbert_experiment(
            Path(ds.stored_path),
            art,
            text_column=ds.text_column,
            label_column=ds.label_column,
            max_train=body.max_train,
            epochs=body.epochs,
            batch_size=body.batch_size,
            max_length=body.max_length,
            learning_rate=body.learning_rate,
        )
        exp.status = "completed"
        exp.metrics_json = json.dumps(metrics, default=str)
        exp.artifact_dir = str(art.resolve())
        exp.train_samples = metrics.get("n_sub_train") or metrics.get("n_train")
    except Exception as e:
        exp.status = "failed"
        exp.error_message = str(e)[:4000]
    db.commit()
    db.refresh(exp)
    return {"experiment_id": exp.id, "status": exp.status, "metrics": exp.metrics_json}


class TrainBERTBody(BaseModel):
    dataset_id: int
    name: str = "bert_notebook"


@router.post("/experiments/train-bert")
def train_bert_note(_body: TrainBERTBody):
    raise HTTPException(
        status_code=501,
        detail="Full BERT fine-tune is resource-heavy; use Kaggle Week 5 notebook or DistilBERT quick-train here.",
    )


class TrainLLaMABody(BaseModel):
    dataset_id: int
    name: str = Field(default="llama_experiment", max_length=200)


@router.post("/experiments/train-llama")
def train_llama_stub(_body: TrainLLaMABody):
    raise HTTPException(
        status_code=501,
        detail="LLaMA fine-tuning is not wired in this demo app; use DistilBERT or external GPU pipeline.",
    )


@router.get("/experiments")
def list_experiments(user: Researcher, db: Annotated[Session, Depends(get_db)]):
    q = select(Experiment).where(Experiment.owner_id == user.id).order_by(Experiment.created_at.desc())
    rows = db.scalars(q).all()
    out = []
    for e in rows:
        dep = _parse_deployment(e)
        acc = None
        mis = None
        if e.metrics_json:
            try:
                m = json.loads(e.metrics_json)
                acc = _accuracy_from_metrics(m)
                mis = _misclassification_rate(m)
            except json.JSONDecodeError:
                pass
        out.append(
            {
                "id": e.id,
                "name": e.name,
                "model_type": e.model_type,
                "status": e.status,
                "dataset_id": e.dataset_id,
                "artifact_dir": e.artifact_dir,
                "created_at": e.created_at.isoformat(),
                "deployment": dep,
                "accuracy": acc,
                "misclassification_rate": mis,
            }
        )
    return out


@router.get("/experiments/{exp_id}")
def get_experiment(exp_id: int, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    e = db.get(Experiment, exp_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404)
    metrics = json.loads(e.metrics_json) if e.metrics_json else {}
    return {
        "id": e.id,
        "name": e.name,
        "model_type": e.model_type,
        "status": e.status,
        "error_message": e.error_message,
        "artifact_dir": e.artifact_dir,
        "metrics": metrics,
        "deployment": _parse_deployment(e),
    }


@router.get("/experiments/{exp_id}/evaluation")
def get_evaluation(exp_id: int, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    e = db.get(Experiment, exp_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404)
    if not e.metrics_json or e.status != "completed":
        raise HTTPException(status_code=400, detail="Completed experiment with metrics required")
    m = json.loads(e.metrics_json)
    bundle = _evaluation_bundle(m)
    bundle["experiment_id"] = e.id
    bundle["model_type"] = e.model_type
    return bundle


@router.get("/experiments/{exp_id}/insights")
def insights(exp_id: int, user: Researcher, db: Annotated[Session, Depends(get_db)]):
    e = db.get(Experiment, exp_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404)
    if not e.metrics_json:
        raise HTTPException(status_code=400, detail="No metrics yet")
    m = json.loads(e.metrics_json)
    return {
        "top_spam_terms_train": m.get("top_spam_terms_train", []),
        "false_positives_sample": m.get("false_positives_sample", []),
        "false_negatives_sample": m.get("false_negatives_sample", []),
    }


class DeploymentPatchBody(BaseModel):
    is_candidate: bool | None = None
    submitted_for_review: bool | None = None
    version_tag: str | None = Field(None, max_length=128)
    notes: str | None = Field(None, max_length=4000)


@router.patch("/experiments/{exp_id}/deployment")
def patch_experiment_deployment(
    exp_id: int,
    body: DeploymentPatchBody,
    user: Researcher,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    import datetime as dt

    e = db.get(Experiment, exp_id)
    if not e or e.owner_id != user.id:
        raise HTTPException(status_code=404, detail="Experiment not found")
    if e.status != "completed":
        raise HTTPException(status_code=400, detail="Only completed experiments can be versioned or submitted")
    cur = _parse_deployment(e)
    if body.is_candidate is not None:
        cur["is_candidate"] = body.is_candidate
    if body.submitted_for_review is not None:
        cur["submitted_for_review"] = body.submitted_for_review
        if body.submitted_for_review:
            cur["submitted_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    if body.version_tag is not None:
        cur["version_tag"] = body.version_tag.strip()[:128]
    if body.notes is not None:
        cur["notes"] = body.notes.strip()[:4000]
    e.deployment_json = _dump_deployment(cur)
    db.commit()
    db.refresh(e)
    if body.submitted_for_review:
        log_audit(
            db,
            actor_id=user.id,
            action="experiment.submit_for_review",
            entity_type="experiment",
            entity_id=e.id,
            detail=f"{e.name} tag={cur.get('version_tag')}",
            ip=_client_ip(request),
        )
    return {"experiment_id": e.id, "deployment": _parse_deployment(e)}


class InterpretSampleBody(BaseModel):
    experiment_id: int
    sms_text: str = Field(max_length=8000)
    gold_label: str | None = Field(None, max_length=64)
    predicted_label: str = Field(default="unspecified", max_length=64)
    probability_spam: float | None = Field(default=None, ge=0.0, le=1.0)


@router.post("/experiments/interpret-sample")
def interpret_researcher_sample(
    body: InterpretSampleBody,
    user: Researcher,
    db: Annotated[Session, Depends(get_db)],
):
    e = db.get(Experiment, body.experiment_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404, detail="Experiment not found")
    summary_parts = [f"{e.name} ({e.model_type})", f"status={e.status}"]
    if e.metrics_json:
        try:
            m = json.loads(e.metrics_json)
            if m.get("test_auc") is not None:
                summary_parts.append(f"test_auc_lr={m.get('test_auc'):.4f}")
            if m.get("hf_test_auc") is not None:
                summary_parts.append(f"test_auc_hf={m.get('hf_test_auc'):.4f}")
        except json.JSONDecodeError:
            pass
    text, source = interpret_difficult_case(
        sms_text=body.sms_text,
        gold_label=body.gold_label,
        predicted_label=body.predicted_label,
        probability_spam=body.probability_spam,
        experiment_summary="; ".join(summary_parts),
    )
    if source == "openai":
        bump_openai_explain(db)
    return {"interpretation": text, "source": source}


@router.get("/experiments/{exp_id}/token-highlights")
def token_highlights(
    exp_id: int,
    user: Researcher,
    db: Annotated[Session, Depends(get_db)],
    text: str = "",
    max_length: int = 128,
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Query param 'text' required")
    e = db.get(Experiment, exp_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404)
    return _token_highlights_payload(e, text.strip(), max_length=max(32, min(512, max_length)))


class TokenHighlightsBody(BaseModel):
    text: str = Field(max_length=8000)
    max_length: int = Field(default=128, ge=32, le=512)


@router.post("/experiments/{exp_id}/token-highlights")
def token_highlights_post(
    exp_id: int,
    body: TokenHighlightsBody,
    user: Researcher,
    db: Annotated[Session, Depends(get_db)],
):
    e = db.get(Experiment, exp_id)
    if not e or (e.owner_id != user.id and user.role != "admin"):
        raise HTTPException(status_code=404)
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="text required")
    return _token_highlights_payload(e, body.text.strip(), max_length=body.max_length)
