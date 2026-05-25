"""Load paths from environment (defaults under project `models/week6/`)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def default_repo_root() -> Path:
    env = os.environ.get("SMS_SPAM_PROJECT_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "src" / "sms_preprocessing.py").is_file():
            return p
    here = Path(__file__).resolve().parent.parent
    if (here / "src" / "sms_preprocessing.py").is_file():
        return here
    return Path.cwd()


@dataclass(frozen=True)
class Settings:
    repo_root: Path
    model_bundle_path: Path
    manifest_path: Path
    hf_export_dir: Path | None
    cors_origins: tuple[str, ...]


def load_settings() -> Settings:
    root = default_repo_root()
    bundle = os.environ.get("SMS_SPAM_MODEL_BUNDLE")
    manifest = os.environ.get("SMS_SPAM_MANIFEST")
    hf_env = os.environ.get("SMS_SPAM_HF_EXPORT")
    cors = os.environ.get(
        "SMS_SPAM_CORS",
        "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:3000,http://localhost:3000,http://127.0.0.1:8080,http://localhost:8080",
    )
    hf_path = Path(hf_env).expanduser().resolve() if hf_env else None
    return Settings(
        repo_root=root,
        model_bundle_path=(
            Path(bundle).expanduser().resolve()
            if bundle
            else root / "models" / "week6" / "week6_calibrated_lr.joblib"
        ),
        manifest_path=(
            Path(manifest).expanduser().resolve()
            if manifest
            else root / "models" / "week6" / "week6_manifest.json"
        ),
        hf_export_dir=hf_path,
        cors_origins=tuple(x.strip() for x in cors.split(",") if x.strip()),
    )
