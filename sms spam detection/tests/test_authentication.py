"""JWT and password helpers (backend.security)."""

from __future__ import annotations

import pytest

from backend.security import (
    create_access_token,
    decode_token,
    hash_password,
    hash_reset_token,
    verify_password,
)


def test_hash_and_verify_password() -> None:
    h = hash_password("SecretPass123!")
    assert verify_password("SecretPass123!", h)
    assert not verify_password("wrong", h)


def test_jwt_roundtrip() -> None:
    tok = create_access_token("pytest@example.com", "user", 42)
    payload = decode_token(tok)
    assert payload["sub"] == "pytest@example.com"
    assert payload["role"] == "user"
    assert payload["uid"] == 42


def test_jwt_invalid_raises() -> None:
    with pytest.raises(ValueError):
        decode_token("not-a-valid.jwt.token")


def test_reset_token_hash_stable() -> None:
    assert hash_reset_token("abc") == hash_reset_token("abc")
    assert hash_reset_token("abc") != hash_reset_token("abd")
