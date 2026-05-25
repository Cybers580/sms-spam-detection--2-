"""End-to-end flows: DB + HTTP together."""

from __future__ import annotations

import uuid

from backend.database import SessionLocal, init_db
from backend.orm_models import User


def test_register_login_me_flow(client) -> None:
    init_db()
    email = f"integration-{uuid.uuid4().hex[:12]}@example.com"
    password = "IntegrationTest123!"
    r1 = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "password": password,
            "full_name": "Integration User",
            "role": "user",
        },
    )
    assert r1.status_code == 200
    uid = r1.json()["id"]

    with SessionLocal() as db:
        u = db.get(User, uid)
        assert u is not None
        u.is_approved = True
        db.commit()

    r2 = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r2.status_code == 200
    token = r2.json()["access_token"]

    r3 = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r3.status_code == 200
    assert r3.json()["email"] == email


def test_health_after_init(client) -> None:
    init_db()
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] in ("ok", "degraded")
