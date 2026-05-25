"""Normal end-user: classify SMS, explanation, history, chat."""

from __future__ import annotations

import html
import re
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.deps import fetch_system_config, require_roles
from backend.model_runtime import get_scorer_for_check
from backend.platform_audit import bump_openai_chat, bump_openai_explain
from backend.openai_explain import (
    chat_about_sms,
    explain_classification_with_source,
    openai_capabilities,
)
from backend.orm_models import SMSCheckHistory, User

router = APIRouter(prefix="/api/me", tags=["me"])
EndUser = Annotated[User, Depends(require_roles("user", "researcher", "admin"))]


class CheckBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    language: str = Field(default="en", max_length=12)


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=8000)


class SmsChatBody(BaseModel):
    sms_text: str = Field(max_length=8000)
    label: str
    risk_level: str
    initial_explanation: str | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=24)
    message: str = Field(..., min_length=1, max_length=4000)


def _risk(p: float) -> str:
    if p >= 0.8:
        return "high"
    if p >= 0.5:
        return "medium"
    return "low"


def _risk_plain_english(risk: str) -> str:
    return {
        "high": (
            "We consider this higher risk. Treat it like suspicious mail until you verify "
            "the sender through an official number or website."
        ),
        "medium": (
            "This is in a middle range—not clearly safe or clearly spam. Review links and "
            "requests carefully before you act."
        ),
        "low": (
            "This looks lower risk based on patterns we watch for. Still be careful with "
            "links or requests for personal data."
        ),
    }.get(risk, "Use usual caution with messages from people you do not know well.")


def _safety_tips(is_spam: bool) -> str:
    if is_spam:
        return (
            "Do not reply with codes or passwords. Do not install apps from links in the message. "
            "If it claims to be your bank, call the number on your card instead of using numbers from the text."
        )
    return (
        "Even safe-looking messages can mislead—ignore unexpected links, and verify offers "
        "through official apps or websites."
    )


def _ai_meta() -> dict[str, bool]:
    return openai_capabilities()


_ALLOWED_LANG = frozenset({"en", "es", "fr", "hi", "de", "pt", "auto"})

_KEYWORD_SPAM_PAT = re.compile(
    r"\b(?:urgent|act\s*now|congratulations|you\s*(?:have\s*)?won|free\s+gift|limited\s*time|"
    r"click\s+(?:here|now|the\s*link|this)|verify\s+(?:your\s*)?(?:account|identity)|"
    r"account\s+suspended|password\s*expir|one[- ]?time\b|social\s*security|\btc\b|bitcoin|"
    r"cryptocurrency|inheritance|lottery|prize|refund\s*due|tax\s*refund|risk[- ]free|100%\s*free|"
    r"your\s+package|delivery\s+failed|re[- ]?verify)\b",
    re.I,
)
_PHONE_SPAM_PAT = re.compile(
    r"(?:\+?\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{2,4}[-.\s]?\d{3,6}\b|\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b)"
)


def _normalize_lang(code: str) -> str:
    c = (code or "en").strip().lower()[:12]
    return c if c in _ALLOWED_LANG else "en"


def _ui_lang(lang: str) -> str:
    """Language bucket for static UI strings (auto → English)."""
    return "en" if lang == "auto" else lang


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    s_sorted = sorted({(max(0, s), max(s, e)) for s, e in spans if e > s})
    out: list[list[int]] = [list(s_sorted[0])]
    for s, e in s_sorted[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _raw_suspicious_spans(text: str) -> list[tuple[int, int]]:
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"https?://[^\s]+|www\.[^\s]+", text, re.I):
        spans.append((m.start(), m.end()))
    for m in _KEYWORD_SPAM_PAT.finditer(text):
        spans.append((m.start(), m.end()))
    for m in _PHONE_SPAM_PAT.finditer(text):
        if m.end() - m.start() >= 10:
            spans.append((m.start(), m.end()))
    for m in re.finditer(
        r"\$[\d,]+(?:\.\d{2})?|\brs\.?\s*[\d,]+\b|\b€\s*[\d,]+\b|\b\d+\s*(?:USD|EUR|INR|GBP)\b",
        text,
        re.I,
    ):
        spans.append((m.start(), m.end()))
    return _merge_intervals(spans)


def _highlight_sms_html(text: str, spans: list[tuple[int, int]]) -> str:
    if not text:
        return ""
    if not spans:
        return html.escape(text)
    parts: list[str] = []
    pos = 0
    for s, e in spans:
        s = max(0, min(s, len(text)))
        e = max(s, min(e, len(text)))
        parts.append(html.escape(text[pos:s]))
        parts.append(f'<mark class="sms-highlight">{html.escape(text[s:e])}</mark>')
        pos = e
    parts.append(html.escape(text[pos:]))
    return "".join(parts)


def _suspicious_phrases_list(text: str, spans: list[tuple[int, int]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for s, e in spans:
        chunk = text[s:e].strip()
        if len(chunk) >= 3 and chunk.lower() not in seen:
            seen.add(chunk.lower())
            out.append(chunk)
        if len(out) >= 16:
            break
    return out


def _recommended_actions(is_spam: bool, lang_ui: str) -> list[str]:
    L = lang_ui if lang_ui in ("en", "es") else "en"
    if is_spam:
        if L == "es":
            return [
                "No pulses enlaces de este mensaje salvo que haya verificado al remitente por otro medio.",
                "No llame a números que aparezcan solo en el texto; busque el contacto oficial usted mismo.",
                "No responda con contraseñas, códigos ni datos personales.",
                "Si dice ser su banco o un paquete, use la app o la web oficiales.",
                "Si tiene duda, borre el mensaje o infórmelo como spam en su app de mensajes.",
            ]
        return [
            "Do not click links in this message unless you independently verified the sender.",
            "Do not call back numbers that appear only in the text—look up official contact details yourself.",
            "Do not reply with passwords, one-time codes, or personal data.",
            "If it claims to be your bank or a delivery, use your official app or website instead.",
            "When unsure, delete the message or report it as spam in your messaging app.",
        ]
    if L == "es":
        return [
            "Siga con cuidado con enlaces inesperados aunque el mensaje parezca normal.",
            "Confirme ofertas sorprendentes por la app oficial o un número que usted ya conozca.",
            "Nunca comparta códigos de un solo uso ni contraseñas por SMS.",
        ]
    return [
        "Stay cautious with unexpected links even when a message looks legitimate.",
        "Verify surprising offers through an official app or a customer number you already trust.",
        "Never share one-time codes or passwords over SMS.",
    ]


def _display_strings(lang_ui: str, is_spam: bool) -> dict[str, str]:
    en = {
        "prediction_label": "Spam" if is_spam else "Legitimate",
        "verdict_title": "Likely spam" if is_spam else "Likely safe",
        "verdict_subtitle": (
            "This message resembles common spam or scam patterns."
            if is_spam
            else "This message does not strongly match our spam patterns."
        ),
        "confidence_prefix": "Confidence",
        "risk_prefix": "Risk",
    }
    locales = {
        "es": {
            "prediction_label": "Spam" if is_spam else "Legítimo",
            "verdict_title": "Probable spam" if is_spam else "Probablemente seguro",
            "verdict_subtitle": (
                "Este mensaje se parece a patrones habituales de spam o estafa."
                if is_spam
                else "Este mensaje no coincide mucho con patrones de spam."
            ),
            "confidence_prefix": "Confianza",
            "risk_prefix": "Riesgo",
        },
        "fr": {
            "prediction_label": "Spam" if is_spam else "Légitime",
            "verdict_title": "Probable spam" if is_spam else "Probablement légitime",
            "verdict_subtitle": (
                "Ce message ressemble à des schémas courants de spam ou d’arnaque."
                if is_spam
                else "Ce message ne correspond pas fortement à des schémas de spam."
            ),
            "confidence_prefix": "Confiance",
            "risk_prefix": "Risque",
        },
        "de": {
            "prediction_label": "Spam" if is_spam else "Seriös",
            "verdict_title": "Wahrscheinlich Spam" if is_spam else "Wahrscheinlich unkritisch",
            "verdict_subtitle": (
                "Diese Nachricht ähnelt typischen Spam- oder Betrugsmustern."
                if is_spam
                else "Diese Nachricht passt nicht stark zu Spam-Mustern."
            ),
            "confidence_prefix": "Sicherheit",
            "risk_prefix": "Risiko",
        },
        "pt": {
            "prediction_label": "Spam" if is_spam else "Legítimo",
            "verdict_title": "Provável spam" if is_spam else "Provavelmente seguro",
            "verdict_subtitle": (
                "Esta mensagem lembra padrões comuns de spam ou golpe."
                if is_spam
                else "Esta mensagem não combina muito com padrões de spam."
            ),
            "confidence_prefix": "Confiança",
            "risk_prefix": "Risco",
        },
    }
    return locales.get(lang_ui, en)


def _member_extras(
    raw_sms: str,
    label: str,
    p: float,
    risk: str,
    lang_code: str,
) -> dict[str, Any]:
    is_spam = str(label).lower() == "spam"
    lng = _ui_lang(lang_code)
    spans = _raw_suspicious_spans(raw_sms)
    phrases = _suspicious_phrases_list(raw_sms, spans)
    actions = _recommended_actions(is_spam, lng)
    disp = _display_strings(lng, is_spam)
    pct = int(max(0, min(100, round(p * 100))))
    return {
        "language": lang_code,
        "prediction": disp["prediction_label"],
        "confidence_percent": pct,
        "confidence_badge": risk,
        "highlighted_sms_html": _highlight_sms_html(raw_sms, spans),
        "suspicious_phrases": phrases,
        "recommended_actions": actions,
        "verdict_title": disp["verdict_title"],
        "verdict_subtitle": disp["verdict_subtitle"],
        "confidence_prefix": disp["confidence_prefix"],
        "risk_prefix": disp["risk_prefix"],
    }


def _simple_payload(
    label: str,
    p: float,
    risk: str,
    expl_text: str,
    expl_source: str,
    clean_preview: str,
    extras: dict[str, Any],
) -> dict[str, Any]:
    is_spam = str(label).lower() == "spam"
    pct = int(max(0, min(100, round(p * 100))))
    ver_title = extras.get("verdict_title") or ("Likely spam" if is_spam else "Likely safe")
    ver_sub = extras.get("verdict_subtitle") or (
      "This message resembles common spam or scam patterns."
      if is_spam
      else "This message does not strongly match our spam patterns."
    )
    base = {
        "mode": "simple",
        "verdict_title": ver_title,
        "verdict_subtitle": ver_sub,
        "risk_level": risk,
        "risk_explanation": _risk_plain_english(risk),
        "confidence_summary": (
            extras.get("confidence_prefix", "Confidence") + f": {pct}%. "
            "Higher values mean our system sees more spam-like patterns."
        ),
        "explanation": expl_text,
        "explanation_source": expl_source,
        "safety_tips": _safety_tips(is_spam),
        "clean_text_preview": clean_preview,
        "filter_label": label,
        "ai": _ai_meta(),
        "prediction": extras.get("prediction"),
        "confidence_percent": extras.get("confidence_percent"),
        "confidence_badge": extras.get("confidence_badge"),
        "highlighted_sms_html": extras.get("highlighted_sms_html"),
        "suspicious_phrases": extras.get("suspicious_phrases"),
        "recommended_actions": extras.get("recommended_actions"),
        "language": extras.get("language"),
    }
    return base


def _technical_payload(
    label: str,
    p: float,
    risk: str,
    expl_text: str,
    expl_source: str,
    clean_preview: str,
    out: dict,
    extras: dict[str, Any],
) -> dict[str, Any]:
    base = {
        "mode": "technical",
        "label": label,
        "probability_spam": round(p, 6),
        "probability_spam_lr": out.get("probability_spam_lr"),
        "probability_spam_hf": out.get("probability_spam_hf"),
        "decision_threshold": out["decision_threshold"],
        "risk_level": risk,
        "explanation": expl_text,
        "explanation_source": expl_source,
        "technical_details": out,
        "clean_text_preview": clean_preview,
        "filter_label": label,
        "ai": _ai_meta(),
        "prediction": extras.get("prediction"),
        "confidence_percent": extras.get("confidence_percent"),
        "confidence_badge": extras.get("confidence_badge"),
        "highlighted_sms_html": extras.get("highlighted_sms_html"),
        "suspicious_phrases": extras.get("suspicious_phrases"),
        "recommended_actions": extras.get("recommended_actions"),
        "language": extras.get("language"),
    }
    return base


@router.get("/ai-status")
def ai_status(_: EndUser):
    return openai_capabilities()


@router.post("/chat-about-sms")
def sms_chat(body: SmsChatBody, _: EndUser, db: Annotated[Session, Depends(get_db)]):
    hist = [(t.role, t.content) for t in body.history]
    reply, source = chat_about_sms(
        sms_text=body.sms_text,
        label=body.label,
        risk_level=body.risk_level,
        initial_explanation=body.initial_explanation,
        history=hist,
        user_message=body.message,
    )
    if source == "openai":
        bump_openai_chat(db)
    return {"reply": reply, "source": source, "ai": openai_capabilities()}


@router.post("/check-sms")
def check_sms(
    body: CheckBody,
    request: Request,
    user: EndUser,
    db: Annotated[Session, Depends(get_db)],
):
    cfg = fetch_system_config(db)
    if cfg and cfg.enforce_2fa:
        pass

    lang = _normalize_lang(body.language)
    scorer = get_scorer_for_check(request.app, db, body.language)
    if not scorer or not scorer.is_ready:
        if lang == "hi":
            raise HTTPException(
                status_code=503,
                detail=(
                    "Hindi classifier not available. Add models/hindi/hindi_calibrated_char_lr.joblib "
                    "(and hindi_manifest.json), or set SMS_SPAM_HINDI_MODEL_BUNDLE and SMS_SPAM_HINDI_MANIFEST."
                ),
            )
        raise HTTPException(status_code=503, detail="Production model not available")

    out = scorer.score(body.text)
    label = out["label"]
    p = float(out["probability_spam"])
    risk = _risk(p)
    er = explain_classification_with_source(
        body.text,
        label,
        p,
        technical=False,
        model_note=out.get("model_note"),
        language=lang,
    )

    raw = body.text.strip()
    text_preview = raw[:500] if raw else ""
    clean_preview = (out.get("clean_text") or "")[:400]
    extras = _member_extras(raw, label, p, risk, lang)
    rec = SMSCheckHistory(
        user_id=user.id,
        text_preview=text_preview,
        label=label,
        probability_spam=p,
        risk_level=risk,
        explanation=er.text,
        technical_note=out.get("model_note"),
    )
    db.add(rec)
    db.commit()

    if er.source == "openai":
        bump_openai_explain(db)

    if user.role == "user":
        return _simple_payload(label, p, risk, er.text, er.source, clean_preview, extras)
    return _technical_payload(label, p, risk, er.text, er.source, clean_preview, out, extras)


@router.get("/history")
def history(user: EndUser, db: Annotated[Session, Depends(get_db)], limit: int = 50):
    q = (
        select(SMSCheckHistory)
        .where(SMSCheckHistory.user_id == user.id)
        .order_by(SMSCheckHistory.created_at.desc())
        .limit(min(limit, 200))
    )
    rows = db.scalars(q).all()
    out_rows = []
    for r in rows:
        is_spam = str(r.label).lower() == "spam"
        pct = int(max(0, min(100, round(float(r.probability_spam) * 100))))
        actions = _recommended_actions(is_spam, "en")
        expl = (r.explanation or "").strip()
        reason = expl.split("\n")[0].strip()[:240] if expl else ""
        if len(expl) > 240 and reason == expl[:240]:
            reason = reason.rstrip() + "…"
        advice = " ".join(actions[:2]) if actions else ""
        out_rows.append(
            {
                "id": r.id,
                "text_preview": r.text_preview,
                "label": r.label,
                "prediction_display": "Spam" if is_spam else "Legitimate",
                "probability_spam": r.probability_spam,
                "confidence_percent": pct,
                "risk_level": r.risk_level,
                "explanation": (r.explanation[:500] if r.explanation else None),
                "reason_summary": reason or None,
                "advice_summary": advice or None,
                "created_at": r.created_at.isoformat(),
            }
        )
    return out_rows
