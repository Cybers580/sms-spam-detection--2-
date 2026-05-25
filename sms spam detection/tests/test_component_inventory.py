"""Component inventory: frontend shells and static assets exist."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


@pytest.mark.parametrize(
    "rel",
    [
        "home.html",
        "login.html",
        "register.html",
        "app/user.html",
        "app/researcher.html",
        "app/admin.html",
        "css/dashboard.css",
        "js/shared.js",
    ],
)
def test_frontend_component_file_exists(rel: str) -> None:
    p = FRONTEND / rel
    assert p.is_file(), f"Missing UI component path: {p}"


def test_static_mount_directory_has_min_html_count() -> None:
    html = list(FRONTEND.rglob("*.html"))
    assert len(html) >= 10, f"Expected many HTML shells, found {len(html)}"
