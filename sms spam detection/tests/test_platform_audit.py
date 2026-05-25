"""platform_audit DB helpers."""

from __future__ import annotations

from backend.database import SessionLocal, init_db
from backend.platform_audit import ensure_usage_row, log_audit, record_login_attempt


def test_ensure_usage_row_creates_counter() -> None:
    init_db()
    with SessionLocal() as db:
        row = ensure_usage_row(db)
        assert row.id == 1
        assert row.openai_explain_calls is not None


def test_record_login_attempt_commits() -> None:
    init_db()
    with SessionLocal() as db:
        record_login_attempt(db, "audit-test@example.com", False, "127.0.0.1")


def test_log_audit_commits() -> None:
    init_db()
    with SessionLocal() as db:
        log_audit(db, actor_id=None, action="pytest.audit", detail="test")
