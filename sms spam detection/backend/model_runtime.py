"""Cache ScoringService when production paths unchanged."""

from __future__ import annotations

from fastapi import FastAPI
from sqlalchemy.orm import Session

from backend.deps import build_scorer_from_config, resolve_hindi_scorer_paths
from backend.scorer import try_load_scorer


def _use_hindi_classifier(language: str) -> bool:
    return (language or "en").strip().lower()[:12] == "hi"


def get_production_scorer(app: FastAPI, db: Session):
    from backend.deps import get_system_config

    cfg = get_system_config(db)
    key = (cfg.active_joblib_path, cfg.active_manifest_path, cfg.active_hf_dir or "")
    prev = getattr(app.state, "_prod_scorer_key", None)
    if prev != key or not hasattr(app.state, "_prod_scorer"):
        app.state._prod_scorer = build_scorer_from_config(db)
        app.state._prod_scorer_key = key
    return app.state._prod_scorer


def get_scorer_for_check(app: FastAPI, db: Session, language: str = "en"):
    """
    When the UI language is `hi`, load the Hindi char TF–IDF bundle (see resolve_hindi_scorer_paths).
    Otherwise use the DB-configured production (e.g. English Week 6) scorer.
    """
    if _use_hindi_classifier(language):
        paths = resolve_hindi_scorer_paths()
        if paths is None:
            return None
        bundle_path, manifest_path = paths
        key = ("hi", str(bundle_path), str(manifest_path))
        prev = getattr(app.state, "_hi_scorer_key", None)
        if prev != key or not hasattr(app.state, "_hi_scorer"):
            app.state._hi_scorer = try_load_scorer(
                bundle_path, manifest_path, hf_export_dir=None
            )
            app.state._hi_scorer_key = key
        return app.state._hi_scorer
    return get_production_scorer(app, db)


def invalidate_production_scorer(app: FastAPI) -> None:
    if hasattr(app.state, "_prod_scorer"):
        del app.state._prod_scorer
    if hasattr(app.state, "_prod_scorer_key"):
        del app.state._prod_scorer_key
    if hasattr(app.state, "_hi_scorer"):
        del app.state._hi_scorer
    if hasattr(app.state, "_hi_scorer_key"):
        del app.state._hi_scorer_key
