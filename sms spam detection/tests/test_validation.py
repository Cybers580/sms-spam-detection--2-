"""Request / schema validation (HTTP 422 and Pydantic)."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_score_empty_text_allowed_by_schema(client: TestClient) -> None:
    """ScoreRequest allows min_length=0; endpoint still runs."""
    r = client.post("/api/score", json={"text": ""})
    assert r.status_code in (200, 503)


def test_score_rejects_wrong_type(client: TestClient) -> None:
    r = client.post("/api/score", json={"text": 123})
    assert r.status_code == 422


def test_score_accepts_language_field(client: TestClient) -> None:
    r = client.post("/api/score", json={"text": "hi", "language": "hi"})
    assert r.status_code in (200, 503)
