"""Auth dependencies and active model scorer."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import load_settings
from backend.database import get_db
from backend.orm_models import SystemConfig, User
from backend.scorer import ScoringService, try_load_scorer
from backend.security import decode_token

security = HTTPBearer(auto_error=False)


def get_current_user_optional(
    db: Annotated[Session, Depends(get_db)],
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> User | None:
    if creds is None or not creds.credentials:
        return None
    try:
        payload = decode_token(creds.credentials)
    except ValueError:
        return None
    uid = payload.get("uid")
    if uid is None:
        return None
    user = db.get(User, int(uid))
    if user is None or not user.is_active:
        return None
    return user


def get_current_user(
    db: Annotated[Session, Depends(get_db)],
    user: Annotated[User | None, Depends(get_current_user_optional)],
) -> User:
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def require_roles(*roles: str):
    def inner(user: Annotated[User, Depends(get_current_user)]) -> User:
        if user.role not in roles:
            raise HTTPException(status_code=403, detail="Insufficient permissions")
        if user.role == "admin":
            return user
        if not user.is_approved:
            raise HTTPException(status_code=403, detail="Account pending admin approval")
        return user

    return inner


def get_system_config(db: Session) -> SystemConfig:
    cfg = fetch_system_config(db)
    if cfg is None:
        raise HTTPException(status_code=500, detail="System not initialized")
    return cfg


def fetch_system_config(db: Session) -> SystemConfig | None:
    return db.scalar(select(SystemConfig).where(SystemConfig.id == 1))


def build_scorer_from_config(db: Session) -> ScoringService | None:
    cfg = fetch_system_config(db)
    if cfg is None:
        return None
    hf = cfg.active_hf_dir
    return try_load_scorer(
        Path(cfg.active_joblib_path),
        Path(cfg.active_manifest_path),
        hf_export_dir=Path(hf) if hf else None,
    )


def resolve_hindi_scorer_paths() -> tuple[Path, Path] | None:
    """
    Hindi bundle paths: env SMS_SPAM_HINDI_MODEL_BUNDLE + SMS_SPAM_HINDI_MANIFEST,
    else repo models/hindi/hindi_calibrated_char_lr.joblib + hindi_manifest.json.
    """
    root = load_settings().repo_root
    b_env = os.environ.get("SMS_SPAM_HINDI_MODEL_BUNDLE", "").strip()
    m_env = os.environ.get("SMS_SPAM_HINDI_MANIFEST", "").strip()
    if b_env and m_env:
        pb = Path(b_env).expanduser().resolve()
        pm = Path(m_env).expanduser().resolve()
        if pb.is_file() and pm.is_file():
            return pb, pm
    hi = root / "models" / "hindi"
    pb = hi / "hindi_calibrated_char_lr.joblib"
    pm = hi / "hindi_manifest.json"
    if pb.is_file() and pm.is_file():
        return pb, pm
    return None
