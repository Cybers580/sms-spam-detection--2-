"""src/kaggle_paths — local behaviour (no Kaggle mount)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import kaggle_paths


def test_is_kaggle_kernel_false_locally() -> None:
    assert kaggle_paths.is_kaggle_kernel() is False


def test_resolve_combined_dataset_csv_explicit(tmp_path: Path) -> None:
    p = tmp_path / "combined_dataset.csv"
    p.write_text("text,target\nhello,ham\n", encoding="utf-8")
    got = kaggle_paths.resolve_combined_dataset_csv(p)
    assert got.resolve() == p.resolve()


def test_resolve_combined_missing_explicit_raises(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    with pytest.raises(FileNotFoundError):
        kaggle_paths.resolve_combined_dataset_csv(missing)


def test_resolve_repo_root_with_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_root = tmp_path / "proj"
    (fake_root / "src").mkdir(parents=True)
    (fake_root / "src" / "sms_preprocessing.py").write_text("#", encoding="utf-8")
    monkeypatch.setenv("SMS_SPAM_PROJECT_ROOT", str(fake_root))
    got = kaggle_paths.resolve_repo_root()
    assert got.resolve() == fake_root.resolve()
