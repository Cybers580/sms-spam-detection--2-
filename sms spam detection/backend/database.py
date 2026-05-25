"""Database session and initialization."""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote_plus

from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.config import load_settings
from backend.orm_models import Base, SystemConfig, UsageCounter, User


def migrate_experiments_deployment_column(engine: Engine) -> None:
    """Add deployment_json to experiments if missing (SQLite / MySQL / Postgres)."""
    try:
        insp = inspect(engine)
        tables = insp.get_table_names()
    except Exception:
        return
    if "experiments" not in tables:
        return
    cols = {c["name"] for c in insp.get_columns("experiments")}
    if "deployment_json" in cols:
        return
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "mysql":
            conn.execute(text("ALTER TABLE experiments ADD COLUMN deployment_json TEXT NULL"))
        else:
            conn.execute(text("ALTER TABLE experiments ADD COLUMN deployment_json TEXT"))


def migrate_users_2fa_columns(engine: Engine) -> None:
    """Add 2FA-related columns to users if the schema is missing them."""
    try:
        insp = inspect(engine)
        tables = insp.get_table_names()
    except Exception:
        return
    if "users" not in tables:
        return
    cols = {c["name"] for c in insp.get_columns("users")}
    with engine.begin() as conn:
        if "two_factor_secret" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN two_factor_secret VARCHAR(64) NULL"))
        if "two_factor_enabled" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN two_factor_enabled INTEGER NOT NULL DEFAULT 0"))


def migrate_usage_counters_columns(engine: Engine) -> None:
    """Add new usage counter metrics to the singleton usage_counters row."""
    try:
        insp = inspect(engine)
        tables = insp.get_table_names()
    except Exception:
        return
    if "usage_counters" not in tables:
        return
    cols = {c["name"] for c in insp.get_columns("usage_counters")}
    with engine.begin() as conn:
        if "gemini_explain_calls" not in cols:
            conn.execute(text("ALTER TABLE usage_counters ADD COLUMN gemini_explain_calls INTEGER NOT NULL DEFAULT 0"))
        if "gemini_chat_calls" not in cols:
            conn.execute(text("ALTER TABLE usage_counters ADD COLUMN gemini_chat_calls INTEGER NOT NULL DEFAULT 0"))


def get_sqlite_url() -> str:
    env = os.environ.get("SMS_SPAM_DB_PATH")
    if env:
        path = Path(env).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{path}"
    root = load_settings().repo_root
    p = root / "data" / "app.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{p}"


def get_database_url() -> str:
    """Resolve SQLAlchemy URL: DATABASE_URL, or MYSQL_* vars, else SQLite file."""
    explicit = os.environ.get("DATABASE_URL", "").strip()
    if explicit:
        return explicit
    host = os.environ.get("MYSQL_HOST", "").strip()
    database = os.environ.get("MYSQL_DATABASE", "").strip()
    user = os.environ.get("MYSQL_USER", "").strip()
    if host and database and user:
        password = os.environ.get("MYSQL_PASSWORD", "")
        port = os.environ.get("MYSQL_PORT", "3306").strip() or "3306"
        u = quote_plus(user)
        p = quote_plus(password, safe="")
        d = quote_plus(database, safe="")
        h = host
        return f"mysql+pymysql://{u}:{p}@{h}:{port}/{d}?charset=utf8mb4"
    return get_sqlite_url()


def create_db_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_pre_ping=True, pool_recycle=3600)


DATABASE_URL = get_database_url()
engine = create_db_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    migrate_experiments_deployment_column(engine)
    migrate_users_2fa_columns(engine)
    migrate_usage_counters_columns(engine)
    with Session(engine) as db:
        cfg = db.scalar(select(SystemConfig).where(SystemConfig.id == 1))
        if cfg is None:
            root = load_settings().repo_root
            w6 = root / "models" / "week6"
            hf = w6 / "distilbert_w6_export"
            db.add(
                SystemConfig(
                    id=1,
                    active_joblib_path=str(w6 / "week6_calibrated_lr.joblib"),
                    active_manifest_path=str(w6 / "week6_manifest.json"),
                    active_hf_dir=str(hf) if hf.is_dir() else None,
                    enforce_2fa=False,
                )
            )
            db.commit()
        if db.get(UsageCounter, 1) is None:
            db.add(UsageCounter(id=1, openai_explain_calls=0, openai_chat_calls=0))
            db.commit()


def _env_truthy(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


def migrate_legacy_demo_emails() -> None:
    """Rename old demo addresses that fail EmailStr validation (.test TLD)."""
    legacy = {
        "demo-admin@local.test": "demo-admin@example.com",
        "demo-researcher@local.test": "demo-researcher@example.com",
        "demo-user@local.test": "demo-user@example.com",
    }
    with Session(engine) as db:
        changed = False
        for old_email, new_email in legacy.items():
            u_old = db.scalar(select(User).where(User.email == old_email))
            u_new = db.scalar(select(User).where(User.email == new_email))
            if u_old and not u_new:
                u_old.email = new_email
                changed = True
        if changed:
            db.commit()


def seed_demo_users_if_configured() -> None:
    """Create three approved demo accounts (admin, researcher, user) when SEED_DEMO_USERS is set.

    Intended for local demos only; override emails/passwords via DEMO_* env vars.
    Skips any email that already exists.
    """
    if not _env_truthy("SEED_DEMO_USERS"):
        return
    from backend.security import hash_password

    demos: list[tuple[str, str, str, str]] = [
        (
            os.environ.get("DEMO_ADMIN_EMAIL", "demo-admin@example.com").strip().lower(),
            os.environ.get("DEMO_ADMIN_PASSWORD", "DemoAdmin123!"),
            "admin",
            "Demo Admin",
        ),
        (
            os.environ.get("DEMO_RESEARCHER_EMAIL", "demo-researcher@example.com").strip().lower(),
            os.environ.get("DEMO_RESEARCHER_PASSWORD", "DemoResearcher123!"),
            "researcher",
            "Demo Researcher",
        ),
        (
            os.environ.get("DEMO_USER_EMAIL", "demo-user@example.com").strip().lower(),
            os.environ.get("DEMO_USER_PASSWORD", "DemoUser123!"),
            "user",
            "Demo User",
        ),
    ]
    with Session(engine) as db:
        for email, password, role, full_name in demos:
            if not email or not password:
                continue
            exists = db.scalar(select(User).where(User.email == email))
            if exists:
                continue
            db.add(
                User(
                    email=email,
                    hashed_password=hash_password(password),
                    full_name=full_name,
                    role=role,
                    is_approved=True,
                    is_active=True,
                )
            )
        db.commit()


def seed_admin_if_configured() -> None:
    email = os.environ.get("ADMIN_EMAIL", "").strip().lower()
    password = os.environ.get("ADMIN_PASSWORD", "")
    if not email or not password:
        return
    with Session(engine) as db:
        exists = db.scalar(select(User).where(User.email == email))
        if exists:
            return
        from backend.security import hash_password

        db.add(
            User(
                email=email,
                hashed_password=hash_password(password),
                full_name="System Admin",
                role="admin",
                is_approved=True,
                is_active=True,
            )
        )
        db.commit()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
