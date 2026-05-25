"""model_runtime Hindi vs production scorer selection."""

from __future__ import annotations

import pytest

from backend.database import SessionLocal
from backend.main import app
from backend.model_runtime import get_scorer_for_check


def test_hindi_scorer_none_when_paths_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "backend.model_runtime.resolve_hindi_scorer_paths",
        lambda: None,
    )
    db = SessionLocal()
    try:
        assert get_scorer_for_check(app, db, "hi") is None
    finally:
        db.close()
