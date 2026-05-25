"""
Project-wide security checks (automated). Run per-category via pytest -k or by node id;
each category is documented under testing/Security Testing/.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import load_settings
from backend.security import create_access_token, decode_token, hash_password, verify_password
from tests.conftest import approve_user_id, register_and_login


# --- SQL injection (ORM / parameterized queries) ---


def test_sqli_login_uses_parameterized_lookup_no_500(client: TestClient) -> None:
    """Login uses ORM bind params; payloads may be rejected by EmailStr (422) or auth (401), never DB error."""
    r = client.post(
        "/api/auth/login",
        json={"email": "nobody' OR '1'='1' --@example.com", "password": "x" * 12},
    )
    assert r.status_code in (401, 422)
    assert r.status_code != 500
    assert "traceback" not in r.text.lower()


def test_sqli_login_union_attempt_still_auth_failure(client: TestClient) -> None:
    r = client.post(
        "/api/auth/login",
        json={"email": "x@y.com'; DROP TABLE users;--", "password": "Whatever123!"},
    )
    assert r.status_code in (401, 422)
    assert r.status_code != 500


# --- XSS (API returns JSON; no HTML reflection from these routes) ---


def test_xss_check_sms_returns_json_not_html(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, bearer_user: dict[str, str]
) -> None:
    class FakeScorer:
        is_ready = True

        def score(self, raw_text: str) -> dict:
            return {
                "label": "ham",
                "probability_spam": 0.1,
                "probability_spam_lr": 0.1,
                "probability_spam_hf": None,
                "decision_threshold": 0.5,
                "classes_order": ["ham", "spam"],
                "clean_text": raw_text,
                "note": None,
                "model_note": "mock",
            }

    monkeypatch.setattr(
        "backend.routers.end_user.get_scorer_for_check",
        lambda *a, **k: FakeScorer(),
    )
    payload = "<script>alert(1)</script><img src=x onerror=alert(1)>"
    r = client.post("/api/me/check-sms", headers=bearer_user, json={"text": payload})
    assert r.status_code == 200
    assert "text/html" not in r.headers.get("content-type", "")
    body = r.text
    assert "<script>" in body  # JSON string may contain literal script; clients must escape when rendering HTML
    assert r.headers.get("content-type", "").startswith("application/json")


# --- CSRF (Bearer token API; no session cookie for auth) ---


def test_csrf_login_returns_json_token_not_session_cookie(client: TestClient) -> None:
    email = f"csrf-{uuid.uuid4().hex[:10]}@example.com"
    password = "CsrfLogin123!"
    r0 = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "role": "user"},
    )
    assert r0.status_code == 200
    approve_user_id(r0.json()["id"])

    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200
    set_cookie = r.headers.get("set-cookie") or ""
    assert "access_token=" not in set_cookie.lower()
    assert r.json().get("access_token")


# --- Authentication hardening ---


def test_auth_weak_password_rejected(client: TestClient) -> None:
    r = client.post(
        "/api/auth/register",
        json={"email": f"w-{uuid.uuid4().hex[:8]}@example.com", "password": "short", "role": "user"},
    )
    assert r.status_code == 422


def test_auth_login_user_enumeration_same_status_for_unknown_email(client: TestClient) -> None:
    """Invalid email vs wrong password both return 401 with same status (no leak in status code)."""
    r1 = client.post(
        "/api/auth/login",
        json={"email": f"missing-{uuid.uuid4().hex}@example.com", "password": "SomePass123!"},
    )
    email = f"exists-{uuid.uuid4().hex[:10]}@example.com"
    client.post(
        "/api/auth/register",
        json={"email": email, "password": "RightPass123!", "role": "user"},
    )
    r2 = client.post("/api/auth/login", json={"email": email, "password": "WrongPass123!!"})
    assert r1.status_code == 401
    assert r2.status_code == 401


# --- Authorization / roles ---


def test_authz_member_cannot_access_admin_users(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/admin/users", headers=bearer_user)
    assert r.status_code == 403


def test_authz_member_cannot_access_researcher_dashboard(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/researcher/dashboard", headers=bearer_user)
    assert r.status_code == 403


def test_authz_researcher_cannot_patch_system_config(
    client: TestClient, bearer_researcher: dict[str, str]
) -> None:
    r = client.patch(
        "/api/admin/system-config",
        headers=bearer_researcher,
        json={"enforce_2fa": False},
    )
    assert r.status_code == 403


# --- JWT ---


def test_jwt_malformed_bearer_rejected(client: TestClient) -> None:
    r = client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert r.status_code == 401


def test_jwt_tampered_signature_rejected(client: TestClient) -> None:
    tok = register_and_login(client, role="user")
    bad = tok[:-5] + ("a" if tok[-5] != "a" else "b") + tok[-4:]
    r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad}"})
    assert r.status_code == 401


def test_jwt_decode_roundtrip_contains_role_and_uid() -> None:
    tok = create_access_token("u@example.com", "user", 42)
    payload = decode_token(tok)
    assert payload.get("sub") == "u@example.com"
    assert payload.get("role") == "user"
    assert payload.get("uid") == 42
    assert payload.get("exp")


# --- Input validation ---


def test_input_score_text_max_length_enforced(client: TestClient) -> None:
    r = client.post("/api/score", json={"text": "x" * 8001})
    assert r.status_code == 422


def test_input_score_language_max_length_enforced(client: TestClient) -> None:
    r = client.post("/api/score", json={"text": "hi", "language": "x" * 20})
    assert r.status_code == 422


def test_input_check_sms_empty_text_rejected(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.post("/api/me/check-sms", headers=bearer_user, json={"text": ""})
    assert r.status_code == 422


# --- File upload ---


def test_upload_rejects_non_csv(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    files = {"file": ("notes.txt", b"not a csv", "text/plain")}
    r = client.post(
        "/api/researcher/datasets",
        headers=bearer_researcher,
        files=files,
        data={"text_column": "text", "label_column": "target"},
    )
    assert r.status_code == 400


def test_upload_path_traversal_filename_confined_under_user_dir(
    client: TestClient, bearer_researcher: dict[str, str]
) -> None:
    """Filename is reduced to basename and stored under data/uploads/<user_id>/."""
    csv_body = b"text,target\nhello,ham\n"
    evil = "../../../evil.csv"
    files = {"file": (evil, csv_body, "text/csv")}
    r = client.post(
        "/api/researcher/datasets",
        headers=bearer_researcher,
        files=files,
        data={"text_column": "text", "label_column": "target"},
    )
    assert r.status_code == 200
    stored = r.json()["stored_path"]
    p = Path(stored).resolve()
    root = (load_settings().repo_root / "data" / "uploads").resolve()
    assert root in p.parents or p.parent == root
    assert ".." not in p.name


# --- Password hashing ---


def test_password_bcrypt_hash_and_verify() -> None:
    h = hash_password("LongRandomSecret123!")
    assert h.startswith("$2")
    assert verify_password("LongRandomSecret123!", h)
    assert not verify_password("WrongPassword123!", h)


# --- API surface ---


def test_api_unauthenticated_admin_stats_401(client: TestClient) -> None:
    assert client.get("/api/admin/stats").status_code == 401


def test_api_unauthenticated_researcher_datasets_401(client: TestClient) -> None:
    assert client.get("/api/researcher/datasets").status_code == 401


def test_api_unauthenticated_me_check_sms_401(client: TestClient) -> None:
    assert client.post("/api/me/check-sms", json={"text": "hi"}).status_code == 401


# --- CORS ---


def test_cors_preflight_get_health_from_allowed_origin(client: TestClient) -> None:
    r = client.options(
        "/api/health",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5500"


def test_cors_disallowed_origin_not_echoed(client: TestClient) -> None:
    r = client.options(
        "/api/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.status_code == 400


# --- Rate limiting (not implemented) ---


def test_rate_limit_not_configured_burst_health_ok(client: TestClient) -> None:
    for _ in range(25):
        assert client.get("/api/health").status_code == 200


# --- Sensitive data exposure ---


def test_sensitive_me_json_excludes_password_hash(client: TestClient) -> None:
    tok = register_and_login(client, role="user")
    r = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200
    data = r.json()
    assert "hashed_password" not in data
    assert "password" not in data


def test_sensitive_login_response_only_token_fields(client: TestClient) -> None:
    email = f"sens-{uuid.uuid4().hex[:10]}@example.com"
    password = "SensitiveOk123!"
    r_reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "role": "user"},
    )
    assert r_reg.status_code == 200
    approve_user_id(r_reg.json()["id"])
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200
    assert set(r.json().keys()) <= {"access_token", "token_type"}
