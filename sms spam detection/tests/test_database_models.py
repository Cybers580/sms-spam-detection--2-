"""SQLAlchemy models and init_db."""

from __future__ import annotations

from sqlalchemy import select

from backend.database import SessionLocal, init_db
from backend.orm_models import SystemConfig, User


def test_init_db_creates_system_config() -> None:
    init_db()
    with SessionLocal() as db:
        cfg = db.scalar(select(SystemConfig).where(SystemConfig.id == 1))
        assert cfg is not None
        assert cfg.active_joblib_path
        assert cfg.active_manifest_path


def test_user_table_roundtrip() -> None:
    init_db()
    with SessionLocal() as db:
        u = User(
            email="pytest-model-user@example.com",
            hashed_password="dummy",
            role="user",
            is_approved=True,
            is_active=True,
        )
        db.add(u)
        db.commit()
        uid = u.id
        db.expunge(u)
        got = db.get(User, uid)
        assert got is not None
        assert got.email == "pytest-model-user@example.com"
        db.delete(got)
        db.commit()
