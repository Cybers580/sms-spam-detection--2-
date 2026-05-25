"""Registration, login, and password reset."""

from __future__ import annotations

import datetime as dt
import os
import secrets
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy import and_, delete, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.deps import get_current_user
from backend.orm_models import PasswordReset, User
from backend.platform_audit import record_login_attempt
from backend.security import (
    create_access_token,
    hash_password,
    hash_reset_token,
    verify_password,
)

router = APIRouter(prefix="/api/auth", tags=["auth"])


class RegisterBody(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = None
    role: str = Field(pattern="^(researcher|user)$")


class LoginBody(BaseModel):
    email: EmailStr
    password: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    id: int
    email: str
    full_name: str | None
    role: str
    is_approved: bool

    model_config = {"from_attributes": True}


class ProfilePatch(BaseModel):
    full_name: str | None = Field(None, max_length=255)
    current_password: str | None = None
    new_password: str | None = Field(None, min_length=8, max_length=128)


@router.get("/me", response_model=UserOut)
def me(user: Annotated[User, Depends(get_current_user)]):
    return user


@router.patch("/me", response_model=UserOut)
def patch_me(
    body: ProfilePatch,
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
):
    if user.role not in ("user", "researcher"):
        raise HTTPException(status_code=403, detail="Profile self-service is only for member and researcher accounts.")
    if body.full_name is not None:
        fn = body.full_name.strip()
        user.full_name = fn or None
    if body.new_password is not None:
        if not body.current_password:
            raise HTTPException(status_code=400, detail="current_password is required to change password")
        if not verify_password(body.current_password, user.hashed_password):
            raise HTTPException(status_code=400, detail="Current password is incorrect")
        user.hashed_password = hash_password(body.new_password)
    db.commit()
    db.refresh(user)
    return user


@router.post("/register", response_model=UserOut)
def register(body: RegisterBody, db: Annotated[Session, Depends(get_db)]):
    if db.scalar(select(User).where(User.email == body.email.lower())):
        raise HTTPException(status_code=400, detail="Email already registered")
    u = User(
        email=body.email.lower(),
        hashed_password=hash_password(body.password),
        full_name=body.full_name,
        role=body.role,
        is_approved=False,
        is_active=True,
    )
    db.add(u)
    db.commit()
    db.refresh(u)
    return u


def _client_ip(request: Request) -> str | None:
    x = request.headers.get("x-forwarded-for")
    if x:
        return x.split(",")[0].strip()[:64]
    if request.client:
        return (request.client.host or "")[:64] or None
    return None


@router.post("/login", response_model=TokenOut)
def login(body: LoginBody, request: Request, db: Annotated[Session, Depends(get_db)]):
    ip = _client_ip(request)
    email = body.email.lower().strip()
    u = db.scalar(select(User).where(User.email == email))
    if not u or not verify_password(body.password, u.hashed_password):
        record_login_attempt(db, email, False, ip)
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if not u.is_active:
        record_login_attempt(db, email, False, ip)
        raise HTTPException(status_code=403, detail="Account disabled")
    if not u.is_approved and u.role != "admin":
        record_login_attempt(db, email, False, ip)
        raise HTTPException(status_code=403, detail="Account pending admin approval")
    record_login_attempt(db, email, True, ip)
    tok = create_access_token(u.email, u.role, u.id)
    return TokenOut(access_token=tok)


def _truthy_env(name: str) -> bool:
    v = os.environ.get(name, "").strip().lower()
    return v in ("1", "true", "yes", "on")


_FORGOT_RESPONSE_MSG = (
    "If that email is registered, a password reset was started. "
    "For local development, set LOG_PASSWORD_RESET_LINKS=1 in `.env` and check the server console for the link. "
    "Configure email delivery separately if you need links sent automatically."
)


class ForgotPasswordBody(BaseModel):
    email: EmailStr


class ResetPasswordBody(BaseModel):
    token: str = Field(..., min_length=32, max_length=512)
    password: str = Field(min_length=8, max_length=128)


@router.post("/forgot-password")
def forgot_password(
    body: ForgotPasswordBody,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
):
    """Issue a reset token (same response whether or not the email exists)."""
    email = body.email.lower().strip()
    u = db.scalar(select(User).where(User.email == email))
    if u and u.is_active:
        db.execute(
            delete(PasswordReset).where(
                and_(PasswordReset.user_id == u.id, PasswordReset.consumed_at.is_(None))
            )
        )
        raw = secrets.token_urlsafe(32)
        hours = int(os.environ.get("PASSWORD_RESET_EXPIRE_HOURS", "2"))
        exp = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=hours)
        db.add(
            PasswordReset(
                user_id=u.id,
                token_hash=hash_reset_token(raw),
                expires_at=exp,
            )
        )
        db.commit()
        if _truthy_env("LOG_PASSWORD_RESET_LINKS"):
            base = (os.environ.get("PUBLIC_APP_ORIGIN") or str(request.base_url)).rstrip("/")
            print(f"[password-reset] user={email} link={base}/reset-password?token={raw}", flush=True)
    return {"ok": True, "message": _FORGOT_RESPONSE_MSG}


@router.post("/reset-password")
def reset_password(body: ResetPasswordBody, db: Annotated[Session, Depends(get_db)]):
    """Consume a single-use token and set a new password."""
    now = dt.datetime.now(dt.timezone.utc)
    th = hash_reset_token(body.token.strip())
    row = db.scalar(
        select(PasswordReset).where(
            PasswordReset.token_hash == th,
            PasswordReset.consumed_at.is_(None),
            PasswordReset.expires_at > now,
        )
    )
    if row is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired reset link. Use Forgot password to request a new one.",
        )
    u = db.get(User, row.user_id)
    if not u or not u.is_active:
        raise HTTPException(status_code=400, detail="Account is not active.")
    u.hashed_password = hash_password(body.password)
    row.consumed_at = now
    db.commit()
    return {"ok": True, "message": "Password updated. You can sign in."}
