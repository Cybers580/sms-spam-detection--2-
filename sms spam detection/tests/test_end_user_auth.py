"""Authenticated member routes: ai-status, history, check-sms (mocked scorer)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_ai_status_authenticated(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/me/ai-status", headers=bearer_user)
    assert r.status_code == 200
    data = r.json()
    assert "explanations_ready" in data
    assert "chat_ready" in data


def test_history_empty_authenticated(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/me/history", headers=bearer_user)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_check_sms_requires_auth(client: TestClient) -> None:
    r = client.post("/api/me/check-sms", json={"text": "hello"})
    assert r.status_code == 401


def test_check_sms_with_mock_scorer(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, bearer_user: dict[str, str]
) -> None:
    class FakeScorer:
        is_ready = True

        def score(self, raw_text: str) -> dict:
            return {
                "label": "ham",
                "probability_spam": 0.05,
                "probability_spam_lr": 0.05,
                "probability_spam_hf": None,
                "decision_threshold": 0.5,
                "classes_order": ["ham", "spam"],
                "clean_text": "hello",
                "note": None,
                "model_note": "mock",
            }

    monkeypatch.setattr(
        "backend.routers.end_user.get_scorer_for_check",
        lambda *a, **k: FakeScorer(),
    )
    r = client.post(
        "/api/me/check-sms",
        headers=bearer_user,
        json={"text": "hello world", "language": "en"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body.get("mode") in ("simple", "technical")
    lbl = body.get("filter_label") or body.get("label")
    assert str(lbl).lower() in ("ham", "spam")


def test_chat_about_sms_mocked(
    monkeypatch: pytest.MonkeyPatch, client: TestClient, bearer_user: dict[str, str]
) -> None:
    def fake_chat(**kwargs):
        return "stub reply", "fallback"

    monkeypatch.setattr("backend.routers.end_user.chat_about_sms", fake_chat)
    r = client.post(
        "/api/me/chat-about-sms",
        headers=bearer_user,
        json={
            "sms_text": "hello",
            "label": "ham",
            "risk_level": "low",
            "message": "Is this safe?",
            "history": [],
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data.get("reply") == "stub reply"
    assert data.get("source") == "fallback"
    assert "ai" in data
