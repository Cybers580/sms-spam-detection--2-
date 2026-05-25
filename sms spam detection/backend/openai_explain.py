"""Plain-language explanation and follow-up chat via OpenAI Chat Completions."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ExplanationResult:
    text: str
    source: str  # openai | local_fallback | error_fallback | no_library


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _openai_client():
    _load_env()
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    try:
        from openai import OpenAI

        return OpenAI(api_key=key)
    except ImportError:
        return None


def _fallback_no_key_plain(sms_text: str, label: str, probability_spam: float, *, technical: bool) -> str:
    p = probability_spam
    pct = max(0, min(100, round(p * 100)))
    is_spam = str(label).lower() == "spam"
    if technical:
        return (
            f"Classifier output: {label} (estimated P(spam)={p:.4f}). "
            "Set OPENAI_API_KEY in `.env` at the project root (project folder where you run uvicorn) "
            "and restart the server to enable AI-written explanations."
        )
    if is_spam:
        return (
            f"Our automated check thinks this message is probably spam (roughly {pct}% "
            "confidence it matches spam patterns). Unwanted messages often use urgency, prizes, "
            "or ask you to tap links or share bank details. If you were not expecting this, "
            "avoid clicking links and contact your bank or carrier through an official channel. "
            "Note: Add OPENAI_API_KEY in .env and restart the server for a tailored AI explanation."
        )
    return (
        f"Our automated check thinks this message is probably legitimate—not spam "
        f"(about {100 - pct}% leaning toward normal mail). It did not strongly match common "
        "spam signals. You should still use caution with unknown senders and never share "
        "passwords or one-time codes. Note: Add OPENAI_API_KEY in .env and restart for AI wording."
    )


def _fallback_api_error_plain(label: str, probability_spam: float) -> str:
    is_spam = str(label).lower() == "spam"
    pct = round(probability_spam * 100)
    return (
        "We could not reach the AI explanation service right now. "
        f"Separately, our spam filter rated this message as: "
        f"{'likely unwanted (spam)' if is_spam else 'likely okay (not spam)'} "
        f"(about {pct}% estimated chance of being spam). "
        "Try again in a few minutes if you need a plain-language breakdown."
    )


def _language_instruction(language: str) -> str:
    """Extra system instruction for member-facing explanations."""
    lang = (language or "en").strip().lower()
    if lang in ("", "en", "auto"):
        if lang == "auto":
            return " If the message is clearly in a non-English language, write your explanation in that same language. Otherwise use English."
        return ""
    names = {
        "es": "Spanish",
        "fr": "French",
        "hi": "Hindi",
        "de": "German",
        "pt": "Portuguese",
    }
    name = names.get(lang, lang)
    return f" Write your entire explanation in {name}."


def explain_classification_with_source(
    sms_text: str,
    label: str,
    probability_spam: float,
    *,
    technical: bool,
    model_note: str | None = None,
    language: str = "en",
) -> ExplanationResult:
    client = _openai_client()
    if client is None:
        if (os.environ.get("OPENAI_API_KEY") or "").strip():
            return ExplanationResult(
                "The OpenAI package may be missing. Run `pip install openai` and restart the server.",
                "no_library",
            )
        return ExplanationResult(
            _fallback_no_key_plain(sms_text, label, probability_spam, technical=technical),
            "local_fallback",
        )

    lang_hint = _language_instruction(language)
    if technical:
        sys = (
            "You assist security researchers. Give a concise technical rationale "
            "for the SMS classification (spam vs legitimate). Mention calibrated probability and caveats."
            + lang_hint
        )
    else:
        sys = (
            "You help everyday phone users—no technical background. Write 2–4 short, clear sentences "
            "explaining whether the message seems risky or fine and why, in plain language. "
            "Do not use words like 'classifier', 'probability', 'logistic', or 'embedding'. "
            "Do not claim 100% certainty. If it looks like legitimate bank or carrier mail, say so calmly. "
            "If it could be phishing, warn without alarming."
            + lang_hint
        )
    user = (
        f"Message text:\n{sms_text[:2000]}\n\n"
        f"Automated system result (for your context only—do not repeat jargon to the user): "
        f"label={label}, spam_score={probability_spam:.4f}\n"
    )
    if model_note:
        user += f"Engine note: {model_note}\n"

    try:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            max_tokens=380,
            temperature=0.35,
        )
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return ExplanationResult(text, "openai")
    except Exception:
        pass
    return ExplanationResult(_fallback_api_error_plain(label, probability_spam), "error_fallback")


def explain_classification(
    sms_text: str,
    label: str,
    probability_spam: float,
    *,
    technical: bool,
    model_note: str | None = None,
    language: str = "en",
) -> str:
    return explain_classification_with_source(
        sms_text,
        label,
        probability_spam,
        technical=technical,
        model_note=model_note,
        language=language,
    ).text


def chat_about_sms(
    *,
    sms_text: str,
    label: str,
    risk_level: str,
    initial_explanation: str | None,
    history: list[tuple[str, str]],
    user_message: str,
) -> tuple[str, str]:
    """Return (assistant_reply, source)."""
    client = _openai_client()
    no_key_reply = (
        "Chat needs an active AI connection. Add `OPENAI_API_KEY` to the `.env` file in your project root "
        "(same folder as `backend/`), restart the server, then try again."
    )
    if client is None:
        if (os.environ.get("OPENAI_API_KEY") or "").strip():
            return (
                "The OpenAI library is not available. Install with `pip install openai` and restart.",
                "no_library",
            )
        return no_key_reply, "local_fallback"

    sys = (
        "You help someone understand an SMS or similar short message they received. "
        "They may ask follow-up questions about scams, safety, banks, links, or what to do next.\n"
        "Rules:\n"
        "- Use plain, friendly language.\n"
        "- An automated filter gave a verdict—it can be wrong; do not present it as absolute truth.\n"
        "- Do not invent sender identity, phone numbers, or facts not in the message.\n"
        "- If you are unsure, say so and give safe general advice (e.g. verify via official app).\n"
        "- Keep replies concise unless the user asks for detail."
    )
    ctx = (
        f"The user is discussing this message:\n---\n{sms_text[:3500]}\n---\n"
        f"Automated filter verdict: {label}. Risk bucket: {risk_level}.\n"
        f"Earlier summary shown to the user:\n{initial_explanation or '(none)'}\n"
    )
    messages: list[dict] = [
        {"role": "system", "content": sys},
        {"role": "user", "content": ctx},
    ]
    for role, content in history[-20:]:
        r = role if role in ("user", "assistant") else "user"
        messages.append({"role": r, "content": content[:6000]})
    messages.append({"role": "user", "content": user_message[:4000]})

    try:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=messages,
            max_tokens=500,
            temperature=0.45,
        )
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return text, "openai"
    except Exception:
        pass
    return (
        "We could not get a reply from the AI service right now. Please try again in a moment.",
        "error_fallback",
    )


def interpret_difficult_case(
    *,
    sms_text: str,
    gold_label: str | None,
    predicted_label: str,
    probability_spam: float | None,
    experiment_summary: str | None = None,
) -> tuple[str, str]:
    """Researcher-facing interpretation for misclassified or borderline SMS. Returns (text, source)."""
    client = _openai_client()
    if client is None:
        if (os.environ.get("OPENAI_API_KEY") or "").strip():
            return (
                "OpenAI library missing. Install with `pip install openai` and restart.",
                "no_library",
            )
        return (
            "Set OPENAI_API_KEY in `.env` to generate AI interpretations of difficult cases.",
            "local_fallback",
        )

    sys = (
        "You help SMS anti-spam researchers interpret individual messages. "
        "The model may be wrong; explain plausible reasons (phrasing, URLs, urgency, shorthand, "
        "domain-specific legit mail). Suggest what feature or data might reduce error. "
        "Answer in 3–6 short sentences, plain language, no markdown headings."
    )
    user = (
        f"Message:\n{sms_text[:2500]}\n\n"
        f"Model prediction: {predicted_label}\n"
    )
    if gold_label:
        user += f"Human / dataset label (if known): {gold_label}\n"
    if probability_spam is not None:
        user += f"Estimated P(spam): {probability_spam:.4f}\n"
    if experiment_summary:
        user += f"Experiment context: {experiment_summary[:1500]}\n"

    try:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            max_tokens=420,
            temperature=0.4,
        )
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return text, "openai"
    except Exception:
        pass
    return (
        "Could not reach the AI service. Try again later.",
        "error_fallback",
    )


def openai_capabilities() -> dict[str, bool]:
    """Whether explanations/chat can call OpenAI (key + package)."""
    _load_env()
    key = bool((os.environ.get("OPENAI_API_KEY") or "").strip())
    try:
        import openai  # noqa: F401

        lib = True
    except ImportError:
        lib = False
    ok = key and lib
    return {"explanations_ready": ok, "chat_ready": ok}
