"""FastAPI route smoke tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_health_returns_json(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "model_loaded" in data
    assert "hindi_model_paths_resolved" in data
    assert isinstance(data["roles"], list)


def test_root_serves_html(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")


def test_static_css(client: TestClient) -> None:
    r = client.get("/static/css/dashboard.css")
    assert r.status_code == 200


def test_score_with_mock_scorer(monkeypatch: pytest.MonkeyPatch, client: TestClient) -> None:
    """Score path when scorer is available (mocked)."""

    class FakeScorer:
        is_ready = True

        def score(self, raw_text: str) -> dict:
            return {
                "label": "ham",
                "probability_spam": 0.12,
                "probability_spam_lr": 0.12,
                "probability_spam_hf": None,
                "decision_threshold": 0.5,
                "classes_order": ["ham", "spam"],
                "clean_text": "clean",
                "note": None,
                "model_note": "mock",
            }

    monkeypatch.setattr(
        "backend.main.get_scorer_for_check",
        lambda *a, **k: FakeScorer(),
    )
    r = client.post("/api/score", json={"text": "free prize winner"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "ham"
    assert "probability_spam" in body


def test_score_public_passes_language_to_scorer_resolver(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    seen: dict[str, str] = {}

    class FakeScorer:
        is_ready = True

        def score(self, raw_text: str) -> dict:
            return {
                "label": "spam",
                "probability_spam": 0.9,
                "probability_spam_lr": 0.9,
                "probability_spam_hf": None,
                "decision_threshold": 0.5,
                "classes_order": ["ham", "spam"],
                "clean_text": raw_text,
                "note": None,
                "model_note": "mock",
            }

    def fake_resolver(app, db, language: str):
        seen["language"] = language
        return FakeScorer()

    monkeypatch.setattr("backend.main.get_scorer_for_check", fake_resolver)
    r = client.post("/api/score", json={"text": "test", "language": "hi"})
    assert r.status_code == 200
    assert seen.get("language") == "hi"
