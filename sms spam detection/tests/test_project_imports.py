"""Smoke-import major packages (whole backend + training modules)."""

from __future__ import annotations


def test_import_backend_routers() -> None:
    import backend.routers.admin  # noqa: F401
    import backend.routers.auth  # noqa: F401
    import backend.routers.end_user  # noqa: F401
    import backend.routers.researcher  # noqa: F401


def test_import_training_modules() -> None:
    import backend.training_lr  # noqa: F401
    import backend.training_hf  # noqa: F401


def test_import_main_app() -> None:
    from backend.main import app as fastapi_app

    assert fastapi_app.title
