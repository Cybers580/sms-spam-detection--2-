"""Admin API: auth gate and read-only platform endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_admin_dashboard_401(client: TestClient) -> None:
    r = client.get("/api/admin/dashboard")
    assert r.status_code == 401


def test_admin_dashboard_200(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/dashboard", headers=bearer_admin)
    assert r.status_code == 200


def test_admin_system_config_get(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/system-config", headers=bearer_admin)
    assert r.status_code == 200
    data = r.json()
    assert "active_joblib_path" in data


def test_admin_users_list(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/users", headers=bearer_admin)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_admin_stats(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/stats", headers=bearer_admin)
    assert r.status_code == 200


def test_admin_forbidden_for_user(client: TestClient, bearer_user: dict[str, str]) -> None:
    r = client.get("/api/admin/dashboard", headers=bearer_user)
    assert r.status_code == 403


def test_admin_audit_log(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/audit-log", headers=bearer_admin)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_admin_experiments_list(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/experiments", headers=bearer_admin)
    assert r.status_code == 200
    assert isinstance(r.json(), list)


def test_admin_compare_models_missing_experiments_404(
    client: TestClient, bearer_admin: dict[str, str]
) -> None:
    r = client.get("/api/admin/compare-models?a=999999001&b=999999002", headers=bearer_admin)
    assert r.status_code == 404


def test_admin_experiment_metrics_summary_404(client: TestClient, bearer_admin: dict[str, str]) -> None:
    r = client.get("/api/admin/experiments/999999888/metrics-summary", headers=bearer_admin)
    assert r.status_code == 404
