"""database.py helpers (no side effects beyond test DB)."""

from __future__ import annotations

from backend.database import migrate_legacy_demo_emails


def test_migrate_legacy_demo_emails_runs() -> None:
    migrate_legacy_demo_emails()
