"""Pytest setup: isolated SQLite DB before backend imports; shared HTTP client."""

from __future__ import annotations

import os
import tempfile

_fd, _TEST_DB_PATH = tempfile.mkstemp(suffix=".pytest.db")
os.close(_fd)
os.environ["SMS_SPAM_DB_PATH"] = _TEST_DB_PATH
os.environ.setdefault("JWT_SECRET", "pytest-jwt-secret-key-min-32-chars!")
os.environ.setdefault("OPENAI_API_KEY", "")

import pytest
from fastapi.testclient import TestClient

import uuid

from sqlalchemy import select

from backend.database import SessionLocal, init_db
from backend.main import app
from backend.orm_models import User
from backend.security import hash_password


@pytest.fixture
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def approve_user_id(user_id: int) -> None:
    with SessionLocal() as db:
        u = db.get(User, user_id)
        assert u is not None
        u.is_approved = True
        db.commit()


def register_and_login(client: TestClient, *, role: str = "user") -> str:
    init_db()
    email = f"t-{uuid.uuid4().hex[:12]}@example.com"
    password = "RegisterLogin123!"
    r = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": password,
            "full_name": "Pytest User",
            "role": role,
        },
    )
    assert r.status_code == 200, r.text
    approve_user_id(r.json()["id"])
    r2 = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r2.status_code == 200, r2.text
    return r2.json()["access_token"]


def admin_login_token(client: TestClient) -> str:
    init_db()
    email = f"adm-{uuid.uuid4().hex[:12]}@example.com"
    password = "AdminLogin123!"
    with SessionLocal() as db:
        if db.scalar(select(User).where(User.email == email)):
            raise RuntimeError("duplicate admin email in test")
        db.add(
            User(
                email=email,
                hashed_password=hash_password(password),
                role="admin",
                is_approved=True,
                is_active=True,
            )
        )
        db.commit()
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


@pytest.fixture
def bearer_user(client: TestClient) -> dict[str, str]:
    tok = register_and_login(client, role="user")
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def bearer_researcher(client: TestClient) -> dict[str, str]:
    tok = register_and_login(client, role="researcher")
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def bearer_admin(client: TestClient) -> dict[str, str]:
    tok = admin_login_token(client)
    return {"Authorization": f"Bearer {tok}"}
