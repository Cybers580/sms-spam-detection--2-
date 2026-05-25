"""Auth router: validation, login failures, duplicate registration, forgot-password."""

from __future__ import annotations

import uuid

from fastapi.testclient import TestClient

from tests.conftest import admin_login_token, register_and_login


def test_register_password_too_short_422(client: TestClient) -> None:
    r = client.post(
        "/api/auth/register",
        json={
            "email": f"short-{uuid.uuid4().hex[:8]}@example.com",
            "password": "short",
            "role": "user",
        },
    )
    assert r.status_code == 422


def test_register_invalid_email_422(client: TestClient) -> None:
    r = client.post(
        "/api/auth/register",
        json={"email": "not-an-email", "password": "ValidPass123!", "role": "user"},
    )
    assert r.status_code == 422


def test_login_invalid_credentials_401(client: TestClient) -> None:
    r = client.post(
        "/api/auth/login",
        json={"email": f"nobody-{uuid.uuid4().hex}@example.com", "password": "WrongPass123!"},
    )
    assert r.status_code == 401


def test_register_duplicate_email_400(client: TestClient) -> None:
    email = f"dup-{uuid.uuid4().hex[:10]}@example.com"
    body = {"email": email, "password": "DupPass123!", "role": "user"}
    assert client.post("/api/auth/register", json=body).status_code == 200
    r2 = client.post("/api/auth/register", json=body)
    assert r2.status_code == 400


def test_forgot_password_always_ok(client: TestClient) -> None:
    r = client.post(
        "/api/auth/forgot-password",
        json={"email": f"unknown-{uuid.uuid4().hex[:8]}@example.com"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data.get("ok") is True
    assert "message" in data


def test_me_requires_auth(client: TestClient) -> None:
    r = client.get("/api/auth/me")
    assert r.status_code == 401


def test_me_with_token(client: TestClient) -> None:
    tok = register_and_login(client, role="user")
    r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    assert "email" in r.json()


def test_login_pending_user_403(client: TestClient) -> None:
    email = f"pend-{uuid.uuid4().hex[:10]}@example.com"
    password = "PendingUser123!"
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "role": "user"},
    )
    assert r.status_code == 200
    r2 = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r2.status_code == 403


def test_patch_me_updates_full_name(client: TestClient) -> None:
    tok = register_and_login(client, role="user")
    h = {"Authorization": f"Bearer {tok}"}
    r = client.patch("/api/auth/me", headers=h, json={"full_name": "Updated Pytest Name"})
    assert r.status_code == 200
    assert r.json().get("full_name") == "Updated Pytest Name"


def test_patch_me_admin_forbidden(client: TestClient) -> None:
    tok = admin_login_token(client)
    r = client.patch(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {tok}"},
        json={"full_name": "Nope"},
    )
    assert r.status_code == 403
