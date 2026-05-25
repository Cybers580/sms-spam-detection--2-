"""Researcher API: auth gate and basic read endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_researcher_dashboard_401(client: TestClient) -> None:
    r = client.get("/api/researcher/dashboard")
    assert r.status_code == 401


def test_researcher_dashboard_200(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.get("/api/researcher/dashboard", headers=bearer_researcher)
    assert r.status_code == 200


def test_researcher_datasets_list(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.get("/api/researcher/datasets", headers=bearer_researcher)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_researcher_experiments_list(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.get("/api/researcher/experiments", headers=bearer_researcher)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_researcher_forbidden_for_plain_user(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/researcher/dashboard", headers=bearer_user)
    assert r.status_code == 403


def test_researcher_experiment_detail_404(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.get("/api/researcher/experiments/999999999", headers=bearer_researcher)
    assert r.status_code == 404


def test_researcher_dataset_preview_404(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.get("/api/researcher/datasets/999999999/preview", headers=bearer_researcher)
    assert r.status_code == 404


def test_researcher_train_bert_501(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.post(
        "/api/researcher/experiments/train-bert",
        headers=bearer_researcher,
        json={"dataset_id": 1, "name": "x"},
    )
    assert r.status_code == 501


def test_researcher_train_llama_501(client: TestClient, bearer_researcher: dict[str, str]) -> None:
    r = client.post(
        "/api/researcher/experiments/train-llama",
        headers=bearer_researcher,
        json={"dataset_id": 1, "name": "x"},
    )
    assert r.status_code == 501


def test_researcher_token_highlights_requires_text(
    client: TestClient, bearer_researcher: dict[str, str]
) -> None:
    r = client.get("/api/researcher/experiments/1/token-highlights", headers=bearer_researcher)
    assert r.status_code == 400


def test_researcher_interpret_sample_unknown_experiment(
    client: TestClient, bearer_researcher: dict[str, str]
) -> None:
    r = client.post(
        "/api/researcher/experiments/interpret-sample",
        headers=bearer_researcher,
        json={"experiment_id": 999999999, "sms_text": "hi"},
    )
    assert r.status_code == 404
