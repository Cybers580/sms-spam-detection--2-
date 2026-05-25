"""Static HTML routes served by FastAPI (whole frontend surface)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/about",
        "/login",
        "/register",
        "/forgot-password",
        "/reset-password",
        "/demo",
        "/app/user",
        "/app/researcher",
        "/app/admin",
        "/portal.html",
    ],
)
def test_public_html_routes_exist(client: TestClient, path: str) -> None:
    r = client.get(path, follow_redirects=False)
    assert r.status_code in (200, 307, 308)
    if r.status_code == 200 and path not in ("/portal.html",):
        assert "text/html" in r.headers.get("content-type", "").lower() or path.startswith("/app")
