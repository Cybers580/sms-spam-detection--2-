"""Pure function / pipeline helpers (no HTTP)."""

from __future__ import annotations

import pytest

from src.sms_preprocessing import clean_label, normalize_text_unicode
from src.sms_scoring_text import clean_sms_for_week6_bundle, clean_text_for_hindi_char_bundle


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("spam", "spam"),
        ("HAM", "ham"),
        ("  Spam  ", "spam"),
    ],
)
def test_clean_label(raw: str, expected: str) -> None:
    assert clean_label(raw) == expected


def test_clean_label_invalid() -> None:
    assert clean_label("unknown") is None
    assert clean_label(None) is None


def test_normalize_text_unicode_devanagari() -> None:
    t = normalize_text_unicode("  नमस्ते   दुनिया  ")
    assert "नमस्ते" in t
    assert "  " not in t


def test_clean_hindi_bundle_preserves_devanagari() -> None:
    s = clean_text_for_hindi_char_bundle("  नमस्ते — परीक्षण  ")
    assert "नमस्ते" in s
    assert "परीक्षण" in s


def test_clean_week6_lowercases_english() -> None:
    s = clean_sms_for_week6_bundle("URGENT Click HERE")
    assert "urgent" in s or "click" in s
