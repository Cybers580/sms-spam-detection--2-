"""ScoringService text preprocessing branches (no joblib required)."""

from __future__ import annotations

from backend.scorer import Manifest, ScoringService


def _svc_with_manifest(raw: dict) -> ScoringService:
    svc = ScoringService.__new__(ScoringService)
    svc._manifest = Manifest(
        decision_threshold=0.5,
        classes=["ham", "spam"],
        use_distilbert=False,
        raw=raw,
    )
    return svc


def test_preprocess_hindi_manifest_uses_unicode_cleaner() -> None:
    svc = _svc_with_manifest({"text_preprocessing": "unicode_nfkc_whitespace"})
    out = ScoringService._preprocess_text(svc, "  नमस्ते  ")
    assert "नमस्ते" in out


def test_preprocess_default_uses_week6_cleaner() -> None:
    svc = _svc_with_manifest({})
    out = ScoringService._preprocess_text(svc, "URGENT WINNER")
    assert "urgent" in out.lower() or "winner" in out.lower()
