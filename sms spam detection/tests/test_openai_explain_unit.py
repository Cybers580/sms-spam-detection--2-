"""openai_explain helpers (no live OpenAI calls)."""

from __future__ import annotations

from backend.openai_explain import (
    _fallback_no_key_plain,
    _language_instruction,
    openai_capabilities,
)


def test_openai_capabilities_shape() -> None:
    caps = openai_capabilities()
    assert isinstance(caps, dict)
    assert "explanations_ready" in caps
    assert "chat_ready" in caps


def test_fallback_no_key_spam_mentions_confidence() -> None:
    t = _fallback_no_key_plain("x", "spam", 0.9, technical=False)
    assert "spam" in t.lower() or "%" in t


def test_language_instruction_hi() -> None:
    s = _language_instruction("hi")
    assert isinstance(s, str)
    assert len(s) > 0
