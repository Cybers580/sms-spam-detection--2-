"""
Helpers for running the project inside a Kaggle Notebook (/kaggle/input, /kaggle/working).
"""

from __future__ import annotations

import os
from pathlib import Path


def is_kaggle_kernel() -> bool:
    return Path("/kaggle/input").is_dir()


def resolve_combined_dataset_csv(explicit: str | os.PathLike | None = None) -> Path:
    """SMS dataset CSV: Kaggle 'Add data' input, or kagglehub cache locally."""
    if explicit is not None:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"combined_dataset.csv not found at {p}")

    if is_kaggle_kernel():
        hits = list(Path("/kaggle/input").rglob("combined_dataset.csv"))
        if hits:
            return hits[0]
        inside = list(Path("/kaggle/input").iterdir()) if Path("/kaggle/input").is_dir() else []
        raise FileNotFoundError(
            "On Kaggle: add dataset "
            "'tinu10kumar/sms-spam-dataset' via Add data (combined_dataset.csv missing). "
            f"Current /kaggle/input: {[p.name for p in inside]}"
        )

    import kagglehub

    root = Path(kagglehub.dataset_download("tinu10kumar/sms-spam-dataset"))
    p = root / "combined_dataset.csv"
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def resolve_repo_root() -> Path:
    """
    Directory that contains `src/sms_preprocessing.py` (project root).
    Override: set env SMS_SPAM_PROJECT_ROOT=/path/to/repo
    """
    env = os.environ.get("SMS_SPAM_PROJECT_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if (p / "src" / "sms_preprocessing.py").is_file():
            return p

    cwd = Path.cwd().resolve()
    for base in (cwd, cwd.parent):
        if (base / "src" / "sms_preprocessing.py").is_file():
            return base

    wk = Path("/kaggle/working")
    if wk.is_dir():
        for child in sorted(wk.iterdir()):
            if child.is_dir() and (child / "src" / "sms_preprocessing.py").is_file():
                return child.resolve()
        if (wk / "src" / "sms_preprocessing.py").is_file():
            return wk.resolve()

    return cwd.parent
