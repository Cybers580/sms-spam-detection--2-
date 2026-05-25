"""Service / utility modules: paths, manifest, optional scorer."""

from __future__ import annotations

import json
from pathlib import Path

from backend.deps import resolve_hindi_scorer_paths
from backend.scorer import Manifest, try_load_scorer


def test_manifest_from_path_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "manifest.json"
    p.write_text(
        json.dumps(
            {
                "decision_threshold": 0.35,
                "classes": ["ham", "spam"],
                "use_distilbert": False,
            }
        ),
        encoding="utf-8",
    )
    m = Manifest.from_path(p)
    assert m.decision_threshold == 0.35
    assert m.classes == ["ham", "spam"]
    assert m.use_distilbert is False


def test_resolve_hindi_scorer_paths_returns_none_or_pair() -> None:
    paths = resolve_hindi_scorer_paths()
    if paths is None:
        return
    bundle, manifest = paths
    assert bundle.suffix == ".joblib"
    assert manifest.name.endswith(".json")


def test_try_load_scorer_with_missing_joblib(tmp_path: Path) -> None:
    job = tmp_path / "missing.joblib"
    man = tmp_path / "m.json"
    man.write_text('{"decision_threshold":0.5,"classes":["ham","spam"],"use_distilbert":false}')
    assert try_load_scorer(job, man, None) is None
