"""Admin-only platform management."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.deps import get_system_config, require_roles
from backend.model_runtime import invalidate_production_scorer
from backend.openai_explain import openai_capabilities
from backend.orm_models import Dataset, Experiment, SMSCheckHistory, SystemConfig, User
from backend.platform_audit import (
    ensure_usage_row,
    failed_logins_since,
    log_audit,
    recent_audit_entries,
    recent_failed_logins,
    suspicious_emails,
)

router = APIRouter(prefix="/api/admin", tags=["admin"])

AdminUser = Annotated[User, Depends(require_roles("admin"))]


def _client_ip(request: Request) -> str | None:
    x = request.headers.get("x-forwarded-for")
    if x:
        return x.split(",")[0].strip()[:64]
    if request.client:
        return (request.client.host or "")[:64] or None
    return None


class UserPatch(BaseModel):
    is_approved: bool | None = None
    role: str | None = None
    is_active: bool | None = None


class SystemConfigPatch(BaseModel):
    active_joblib_path: str | None = None
    active_manifest_path: str | None = None
    active_hf_dir: str | None = None
    enforce_2fa: bool | None = None


class ActivateExperimentBody(BaseModel):
    experiment_id: int | None = None


def _find_active_experiment_id(db: Session, cfg: SystemConfig) -> int | None:
    try:
        active_job = Path(cfg.active_joblib_path).resolve()
    except Exception:
        active_job = Path(cfg.active_joblib_path)
    for e in db.scalars(select(Experiment).where(Experiment.artifact_dir.isnot(None))).all():
        if not e.artifact_dir:
            continue
        p = Path(e.artifact_dir) / "week6_calibrated_lr.joblib"
        try:
            if p.resolve() == active_job:
                return e.id
        except Exception:
            if str(p) == str(active_job):
                return e.id
    return None


def _metrics_preview(exp: Experiment | None) -> dict[str, Any]:
    if not exp or not exp.metrics_json:
        return {}
    try:
        data = json.loads(exp.metrics_json)
        if isinstance(data, dict):
            return {k: data.get(k) for k in ("accuracy", "f1", "f1_macro", "precision", "recall", "roc_auc") if k in data}
        return {"summary": str(data)[:1500]}
    except json.JSONDecodeError:
        return {"raw_preview": exp.metrics_json[:800]}


@router.get("/dashboard")
def admin_dashboard(db: Annotated[Session, Depends(get_db)], admin: AdminUser):
    cfg = get_system_config(db)
    now = datetime.now(timezone.utc)
    start_today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    since_24h = now - timedelta(hours=24)
    since_trend = now - timedelta(days=14)

    n_users = db.scalar(select(func.count()).select_from(User)) or 0
    pending = db.scalar(select(func.count()).select_from(User).where(User.is_approved.is_(False))) or 0
    active_users = db.scalar(select(func.count()).select_from(User).where(User.is_active.is_(True))) or 0
    n_checks = db.scalar(select(func.count()).select_from(SMSCheckHistory)) or 0
    n_experiments = db.scalar(select(func.count()).select_from(Experiment)) or 0

    today_total = db.scalar(
        select(func.count())
        .select_from(SMSCheckHistory)
        .where(SMSCheckHistory.created_at >= start_today)
    ) or 0
    today_spam = db.scalar(
        select(func.count())
        .select_from(SMSCheckHistory)
        .where(
            SMSCheckHistory.created_at >= start_today,
            func.lower(SMSCheckHistory.label) == "spam",
        )
    ) or 0
    spam_rate_today = round(100.0 * today_spam / today_total, 1) if today_total else 0.0

    usage = ensure_usage_row(db)
    expl_n = int(usage.openai_explain_calls or 0)
    chat_n = int(usage.openai_chat_calls or 0)

    active_exp_id = _find_active_experiment_id(db, cfg)
    active_exp = db.get(Experiment, active_exp_id) if active_exp_id else None
    prev_exp = None
    if active_exp_id:
        prev_exp = db.scalar(
            select(Experiment)
            .where(
                Experiment.id != active_exp_id,
                Experiment.status == "completed",
                Experiment.metrics_json.isnot(None),
            )
            .order_by(Experiment.created_at.desc())
            .limit(1)
        )

    checks_rows = db.scalars(
        select(SMSCheckHistory).where(SMSCheckHistory.created_at >= since_trend).limit(50_000)
    ).all()
    by_day: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "spam": 0})
    for r in checks_rows:
        dkey = r.created_at.date().isoformat() if r.created_at else ""
        if not dkey:
            continue
        by_day[dkey]["total"] += 1
        if str(r.label).lower() == "spam":
            by_day[dkey]["spam"] += 1
    trends = sorted(
        [
            {
                "date": k,
                "total": v["total"],
                "spam": v["spam"],
                "spam_rate_pct": round(100.0 * v["spam"] / v["total"], 1) if v["total"] else 0.0,
            }
            for k, v in by_day.items()
        ],
        key=lambda x: x["date"],
    )

    failed_24h = failed_logins_since(db, since_24h)
    suspicious = suspicious_emails(db, since_24h, min_failures=4)

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    key_ok = bool((os.environ.get("OPENAI_API_KEY") or "").strip())

    return {
        "widgets": {
            "total_users": n_users,
            "pending_approvals": pending,
            "active_users": active_users,
            "inactive_users": max(0, n_users - active_users),
            "active_model_experiment_id": active_exp_id,
            "active_model_name": active_exp.name if active_exp else None,
            "active_model_type": active_exp.model_type if active_exp else None,
            "sms_checks_total": n_checks,
            "sms_checked_today": today_total,
            "spam_rate_today_pct": spam_rate_today,
            "experiments_total": n_experiments,
            "openai_explain_calls": expl_n,
            "openai_chat_calls": chat_n,
            "openai_calls_total": expl_n + chat_n,
            "failed_logins_24h": failed_24h,
            "enforce_2fa": cfg.enforce_2fa,
            "openai_key_configured": key_ok,
        },
        "trends": trends,
        "model_compare": {
            "current": {"id": active_exp_id, "metrics": _metrics_preview(active_exp)},
            "previous": {"id": prev_exp.id if prev_exp else None, "metrics": _metrics_preview(prev_exp)},
        },
        "security": {
            "enforce_2fa": cfg.enforce_2fa,
            "openai_key_configured": key_ok,
            "openai_capabilities": openai_capabilities(),
            "failed_logins_24h": failed_24h,
            "suspicious": suspicious,
        },
        "recent_audit": recent_audit_entries(db, 30),
        "recent_failed_logins": recent_failed_logins(db, 25),
    }


@router.get("/users", response_model=list[dict])
def list_users(db: Annotated[Session, Depends(get_db)], _: AdminUser):
    users = db.scalars(select(User).order_by(User.created_at.desc())).all()
    return [
        {
            "id": u.id,
            "email": u.email,
            "full_name": u.full_name,
            "role": u.role,
            "is_approved": u.is_approved,
            "is_active": u.is_active,
            "created_at": u.created_at.isoformat(),
        }
        for u in users
    ]


@router.patch("/users/{user_id}")
def patch_user(
    user_id: int,
    body: UserPatch,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    admin: AdminUser,
):
    if user_id == admin.id and body.is_active is False:
        raise HTTPException(status_code=400, detail="Cannot deactivate yourself")
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(status_code=404)
    before = f"approved={u.is_approved}, role={u.role}, active={u.is_active}"
    if body.is_approved is not None:
        u.is_approved = body.is_approved
    if body.role is not None:
        if body.role not in ("admin", "researcher", "user"):
            raise HTTPException(status_code=400, detail="Invalid role")
        if u.id == admin.id and body.role != "admin":
            raise HTTPException(status_code=400, detail="Cannot demote self")
        u.role = body.role
    if body.is_active is not None:
        u.is_active = body.is_active
    db.commit()
    log_audit(
        db,
        actor_id=admin.id,
        action="user.update",
        entity_type="user",
        entity_id=user_id,
        detail=before + " -> patch " + json.dumps(body.model_dump(exclude_none=True)),
        ip=_client_ip(request),
    )
    return {"ok": True}


@router.delete("/users/{user_id}")
def delete_user_hard(
    user_id: int,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    admin: AdminUser,
):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot delete yourself")
    u = db.get(User, user_id)
    if not u:
        raise HTTPException(status_code=404)
    email = u.email
    log_audit(
        db,
        actor_id=admin.id,
        action="user.delete",
        entity_type="user",
        entity_id=user_id,
        detail=email,
        ip=_client_ip(request),
    )
    db.execute(delete(SMSCheckHistory).where(SMSCheckHistory.user_id == user_id))
    db.execute(delete(Experiment).where(Experiment.owner_id == user_id))
    db.execute(delete(Dataset).where(Dataset.owner_id == user_id))
    db.delete(u)
    db.commit()
    return {"ok": True}


@router.get("/stats")
def stats(db: Annotated[Session, Depends(get_db)], _: AdminUser):
    n_users = db.scalar(select(func.count()).select_from(User)) or 0
    n_checks = db.scalar(select(func.count()).select_from(SMSCheckHistory)) or 0
    n_experiments = db.scalar(select(func.count()).select_from(Experiment)) or 0
    pending = db.scalar(select(func.count()).select_from(User).where(User.is_approved.is_(False))) or 0
    usage = ensure_usage_row(db)
    return {
        "users_total": n_users,
        "users_pending_approval": pending,
        "sms_checks_total": n_checks,
        "experiments_total": n_experiments,
        "openai_explain_calls": int(usage.openai_explain_calls or 0),
        "openai_chat_calls": int(usage.openai_chat_calls or 0),
    }


@router.get("/audit-log")
def audit_log(db: Annotated[Session, Depends(get_db)], _: AdminUser, limit: int = 100):
    return recent_audit_entries(db, limit)


@router.get("/experiments/{exp_id}/metrics-summary")
def experiment_metrics(exp_id: int, db: Annotated[Session, Depends(get_db)], _: AdminUser):
    e = db.get(Experiment, exp_id)
    if not e:
        raise HTTPException(status_code=404)
    return {"id": e.id, "name": e.name, "model_type": e.model_type, "status": e.status, "metrics": _metrics_preview(e)}


@router.get("/compare-models")
def compare_models(
    a: int,
    b: int,
    db: Annotated[Session, Depends(get_db)],
    _: AdminUser,
):
    ea = db.get(Experiment, a)
    eb = db.get(Experiment, b)
    if not ea or not eb:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return {
        "a": {"id": ea.id, "name": ea.name, "model_type": ea.model_type, "metrics": _metrics_preview(ea)},
        "b": {"id": eb.id, "name": eb.name, "model_type": eb.model_type, "metrics": _metrics_preview(eb)},
    }


@router.get("/system-config")
def get_cfg(db: Annotated[Session, Depends(get_db)], _: AdminUser):
    cfg = get_system_config(db)
    return {
        "active_joblib_path": cfg.active_joblib_path,
        "active_manifest_path": cfg.active_manifest_path,
        "active_hf_dir": cfg.active_hf_dir,
        "enforce_2fa": cfg.enforce_2fa,
    }


@router.patch("/system-config")
def patch_cfg(
    body: SystemConfigPatch,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    admin: AdminUser,
):
    cfg = get_system_config(db)
    if body.active_joblib_path is not None:
        cfg.active_joblib_path = body.active_joblib_path
    if body.active_manifest_path is not None:
        cfg.active_manifest_path = body.active_manifest_path
    if body.active_hf_dir is not None:
        cfg.active_hf_dir = body.active_hf_dir or None
    if body.enforce_2fa is not None:
        cfg.enforce_2fa = body.enforce_2fa
    db.commit()
    invalidate_production_scorer(request.app)
    log_audit(
        db,
        actor_id=admin.id,
        action="system_config.update",
        entity_type="system_config",
        entity_id=1,
        detail=json.dumps(body.model_dump(exclude_none=True)),
        ip=_client_ip(request),
    )
    return {"ok": True}


@router.post("/production-model")
def activate_experiment(
    body: ActivateExperimentBody,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
    admin: AdminUser,
):
    if body.experiment_id is None:
        raise HTTPException(status_code=400, detail="experiment_id required")
    exp = db.get(Experiment, body.experiment_id)
    if not exp or not exp.artifact_dir:
        raise HTTPException(status_code=404, detail="Experiment or artifacts not found")
    art = Path(exp.artifact_dir)
    job = art / "week6_calibrated_lr.joblib"
    man = art / "week6_manifest.json"
    hf = art / "distilbert_w6_export"
    if not job.is_file() or not man.is_file():
        raise HTTPException(status_code=400, detail="Missing bundle or manifest in artifact_dir")
    cfg = db.get(SystemConfig, 1)
    cfg.active_joblib_path = str(job.resolve())
    cfg.active_manifest_path = str(man.resolve())
    cfg.active_hf_dir = str(hf.resolve()) if hf.is_dir() else None
    db.commit()
    invalidate_production_scorer(request.app)
    log_audit(
        db,
        actor_id=admin.id,
        action="production_model.activate",
        entity_type="experiment",
        entity_id=exp.id,
        detail=exp.name,
        ip=_client_ip(request),
    )
    return {
        "ok": True,
        "active_joblib_path": cfg.active_joblib_path,
        "active_manifest_path": cfg.active_manifest_path,
        "active_hf_dir": cfg.active_hf_dir,
    }


@router.get("/experiments")
def list_experiments(db: Annotated[Session, Depends(get_db)], _: AdminUser):
    rows = db.scalars(select(Experiment).order_by(Experiment.created_at.desc()).limit(200)).all()
    def _dep(exp: Experiment) -> dict:
        if not exp.deployment_json:
            return {
                "is_candidate": False,
                "submitted_for_review": False,
                "version_tag": "",
                "submitted_at": None,
            }
        try:
            raw = json.loads(exp.deployment_json)
        except json.JSONDecodeError:
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        return {
            "is_candidate": bool(raw.get("is_candidate", False)),
            "submitted_for_review": bool(raw.get("submitted_for_review", False)),
            "version_tag": str(raw.get("version_tag", ""))[:128],
            "submitted_at": raw.get("submitted_at"),
        }

    return [
        {
            "id": e.id,
            "owner_id": e.owner_id,
            "name": e.name,
            "model_type": e.model_type,
            "status": e.status,
            "artifact_dir": e.artifact_dir,
            "train_samples": e.train_samples,
            "has_metrics": bool(e.metrics_json),
            "created_at": e.created_at.isoformat(),
            "deployment": _dep(e),
        }
        for e in rows
    ]
