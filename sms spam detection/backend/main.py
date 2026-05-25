"""
SMS spam platform: roles (admin / researcher / user), scoring, OpenAI explanations.

Run from repository root:

    pip install -r requirements.txt
    cp .env.example .env   # set OPENAI_API_KEY, JWT_SECRET, and MySQL (MYSQL_*) or DATABASE_URL

    python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000/ for the public home, or /login and /register for auth.
"""

from __future__ import annotations


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


_load_env()

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.config import load_settings
from backend.database import (
    get_db,
    init_db,
    migrate_legacy_demo_emails,
    seed_admin_if_configured,
    seed_demo_users_if_configured,
)
from backend.deps import resolve_hindi_scorer_paths
from backend.model_runtime import get_production_scorer, get_scorer_for_check
from backend.routers import admin as admin_router
from backend.routers import auth as auth_router
from backend.routers import end_user as end_user_router
from backend.routers import researcher as researcher_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    migrate_legacy_demo_emails()
    seed_admin_if_configured()
    seed_demo_users_if_configured()
    yield


app = FastAPI(title="SMS Spam Platform", lifespan=lifespan)

_settings = load_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(_settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_REPO_ROOT = _settings.repo_root
_FRONTEND = _REPO_ROOT / "frontend"

app.include_router(auth_router.router)
app.include_router(admin_router.router)
app.include_router(researcher_router.router)
app.include_router(end_user_router.router)


class ScoreRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=8000, description="Raw SMS body")
    language: str = Field(
        default="en",
        max_length=12,
        description="Use hi for Hindi char-model; default uses production (e.g. English) bundle.",
    )


class ScoreResponse(BaseModel):
    label: str
    probability_spam: float
    probability_spam_lr: float | None = None
    probability_spam_hf: float | None = None
    decision_threshold: float
    classes_order: list[str]
    clean_text: str
    note: str | None = None
    model_note: str | None = None


@app.get("/api/health")
def health(request: Request, db: Session = Depends(get_db)):
    scorer = get_production_scorer(request.app, db)
    hi_paths = resolve_hindi_scorer_paths()
    hi_scorer = get_scorer_for_check(request.app, db, "hi") if hi_paths else None
    return {
        "status": "ok" if scorer and scorer.is_ready else "degraded",
        "model_loaded": bool(scorer and scorer.is_ready),
        "distilbert_loaded": bool(scorer and getattr(scorer, "hf_ready", False)),
        "hindi_model_paths_resolved": hi_paths is not None,
        "hindi_model_loaded": bool(hi_scorer and hi_scorer.is_ready),
        "roles": ["admin", "researcher", "user"],
    }


@app.post("/api/score", response_model=ScoreResponse)
def score_message_public(body: ScoreRequest, request: Request, db: Session = Depends(get_db)):
    """Public score endpoint (no OpenAI). Prefer authenticated `/api/me/check-sms` for full UX."""
    scorer = get_scorer_for_check(request.app, db, body.language)
    if not scorer or not scorer.is_ready:
        raise HTTPException(
            status_code=503,
            detail={"message": "Model not loaded. Admin must set production model or add Hindi/English artifacts."},
        )
    out = scorer.score(body.text)
    return ScoreResponse(
        label=out["label"],
        probability_spam=out["probability_spam"],
        probability_spam_lr=out.get("probability_spam_lr"),
        probability_spam_hf=out.get("probability_spam_hf"),
        decision_threshold=out["decision_threshold"],
        classes_order=out["classes_order"],
        clean_text=out.get("clean_text", ""),
        note=out.get("note"),
        model_note=out.get("model_note"),
    )


@app.get("/")
async def serve_home():
    home = _FRONTEND / "home.html"
    if home.is_file():
        return FileResponse(home)
    login = _FRONTEND / "login.html"
    if login.is_file():
        return FileResponse(login)
    portal = _FRONTEND / "portal.html"
    if portal.is_file():
        return FileResponse(portal)
    index = _FRONTEND / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=404, detail="frontend missing")
    return FileResponse(index)


@app.get("/about")
async def serve_about():
    p = _FRONTEND / "about.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="about page missing")
    return FileResponse(p)


@app.get("/register")
async def serve_register():
    p = _FRONTEND / "register.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="register page missing")
    return FileResponse(p)


@app.get("/demo")
async def serve_demo_scorer():
    """Public technical demo: Week 6-style JSON scorer UI (no login)."""
    p = _FRONTEND / "index.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="demo missing")
    return FileResponse(p)


@app.get("/login")
async def serve_login():
    p = _FRONTEND / "login.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="login missing")
    return FileResponse(p)


@app.get("/forgot-password")
async def serve_forgot_password():
    p = _FRONTEND / "forgot-password.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="forgot-password missing")
    return FileResponse(p)


@app.get("/reset-password")
async def serve_reset_password():
    p = _FRONTEND / "reset-password.html"
    if not p.is_file():
        raise HTTPException(status_code=404, detail="reset-password missing")
    return FileResponse(p)


@app.get("/app/user")
async def app_user_page():
    p = _FRONTEND / "app" / "user.html"
    if not p.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(p)


@app.get("/app/researcher")
async def app_researcher_page():
    p = _FRONTEND / "app" / "researcher.html"
    if not p.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(p)


@app.get("/app/admin")
async def app_admin_page():
    p = _FRONTEND / "app" / "admin.html"
    if not p.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(p)


@app.get("/portal.html")
async def legacy_portal():
    return RedirectResponse(url="/", status_code=307)


app.mount("/static", StaticFiles(directory=str(_FRONTEND)), name="static")
