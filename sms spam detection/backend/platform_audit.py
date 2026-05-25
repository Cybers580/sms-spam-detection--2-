"""Login attempts, audit trail, and OpenAI usage counters (admin monitoring)."""

from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.orm_models import AuditLog, LoginAttempt, UsageCounter


def ensure_usage_row(db: Session) -> UsageCounter:
    row = db.get(UsageCounter, 1)
    if row is None:
        row = UsageCounter(id=1, openai_explain_calls=0, openai_chat_calls=0)
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def bump_openai_explain(db: Session) -> None:
    row = ensure_usage_row(db)
    row.openai_explain_calls = int(row.openai_explain_calls or 0) + 1
    db.commit()


def bump_openai_chat(db: Session) -> None:
    row = ensure_usage_row(db)
    row.openai_chat_calls = int(row.openai_chat_calls or 0) + 1
    db.commit()


def record_login_attempt(db: Session, email: str, success: bool, ip: str | None) -> None:
    db.add(
        LoginAttempt(
            attempted_email=email[:255].lower(),
            success=success,
            ip_address=(ip or "")[:64] or None,
        )
    )
    db.commit()


def log_audit(
    db: Session,
    *,
    actor_id: int | None,
    action: str,
    entity_type: str | None = None,
    entity_id: int | None = None,
    detail: str | None = None,
    ip: str | None = None,
) -> None:
    db.add(
        AuditLog(
            actor_user_id=actor_id,
            action=action[:128],
            entity_type=entity_type[:64] if entity_type else None,
            entity_id=entity_id,
            detail=detail,
            ip_address=(ip or "")[:64] or None,
        )
    )
    db.commit()


def failed_logins_since(db: Session, since: dt.datetime) -> int:
    return db.scalar(
        select(func.count())
        .select_from(LoginAttempt)
        .where(LoginAttempt.success.is_(False), LoginAttempt.created_at >= since)
    ) or 0


def suspicious_emails(db: Session, since: dt.datetime, min_failures: int = 4) -> list[dict[str, Any]]:
    q = (
        select(LoginAttempt.attempted_email, func.count())
        .where(LoginAttempt.success.is_(False), LoginAttempt.created_at >= since)
        .group_by(LoginAttempt.attempted_email)
        .having(func.count() >= min_failures)
    )
    rows = db.execute(q).all()
    return [{"email": r[0], "failures": int(r[1])} for r in rows]


def recent_audit_entries(db: Session, limit: int = 80) -> list[dict[str, Any]]:
    limit = min(max(limit, 1), 200)
    rows = db.scalars(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit)).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat(),
            "actor_user_id": r.actor_user_id,
            "action": r.action,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "detail": r.detail,
            "ip_address": r.ip_address,
        }
        for r in rows
    ]


def recent_failed_logins(db: Session, limit: int = 40) -> list[dict[str, Any]]:
    limit = min(max(limit, 1), 100)
    rows = db.scalars(
        select(LoginAttempt)
        .where(LoginAttempt.success.is_(False))
        .order_by(LoginAttempt.created_at.desc())
        .limit(limit)
    ).all()
    return [
        {
            "id": r.id,
            "attempted_email": r.attempted_email,
            "ip_address": r.ip_address,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
