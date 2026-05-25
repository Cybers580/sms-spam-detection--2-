"""
Text cleaning aligned with `Kaggle_Week6_OperationalML` / Week 6 scoring pipeline.

Use this before TF–IDF + calibrated LR from `week6_calibrated_lr.joblib`.
"""

from __future__ import annotations

import re
import unicodedata

import emoji

SLANG = {
    "u": "you",
    "ur": "your",
    "r": "are",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "idk": "i do not know",
    "omg": "oh my god",
    "lol": "laughing",
    "btw": "by the way",
    "asap": "as soon as possible",
    "gr8": "great",
    "bday": "birthday",
}


def clean_text_for_hindi_char_bundle(text: str | None) -> str:
    """NFKC + whitespace collapse — matches `Kaggle_Hindi_Spam_Dataset` training (char TF–IDF)."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = t.replace("\r\n", "\n").replace("\r", "\n").strip()
    t = re.sub(r"\s+", " ", t)
    return t


def clean_sms_for_week6_bundle(text: str | None) -> str:
    """Match Week 6 notebook `clean_sms` (emoji, URLs, slang tokens)."""
    if text is None:
        return ""
    t = emoji.replace_emoji(str(text), replace=" ")
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " url ", t)
    t = re.sub(r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}", " email ", t)
    toks = re.findall(r"[a-z0-9']+|[^\s]", t)
    out = []
    for tok in toks:
        b = re.sub(r"^[^a-z0-9']+|[^a-z0-9']+$", "", tok)
        out.append(SLANG.get(b, tok))
    t = re.sub(r"\s+", " ", " ".join(out)).strip()
    return t
