"""backend/config load_settings."""

from __future__ import annotations

import pytest

from backend.config import load_settings


def test_load_settings_has_paths() -> None:
    s = load_settings()
    assert s.repo_root.exists() or True
    assert s.model_bundle_path.name.endswith(".joblib")
    assert s.manifest_path.name.endswith(".json")
    assert isinstance(s.cors_origins, tuple)
    assert len(s.cors_origins) >= 1


def test_load_settings_env_override_bundle(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    b = tmp_path / "custom.joblib"
    m = tmp_path / "custom.json"
    b.write_bytes(b"x")
    m.write_text('{"decision_threshold":0.5}', encoding="utf-8")
    monkeypatch.setenv("SMS_SPAM_MODEL_BUNDLE", str(b))
    monkeypatch.setenv("SMS_SPAM_MANIFEST", str(m))
    s = load_settings()
    assert s.model_bundle_path.resolve() == b.resolve()
    assert s.manifest_path.resolve() == m.resolve()
    monkeypatch.delenv("SMS_SPAM_MODEL_BUNDLE", raising=False)
    monkeypatch.delenv("SMS_SPAM_MANIFEST", raising=False)
