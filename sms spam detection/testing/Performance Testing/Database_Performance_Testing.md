# Database performance testing

**Scope:** **SQLAlchemy** / SQLite (isolated temp DB): **200** × `SELECT count(*) FROM users` via `SessionLocal`. Measures ORM + SQLite round-trip for a simple read typical of dashboard stats.

**Tooling:** `scripts/run_performance_checks.py` scenario **`database`**.

**How to run (repository root):**

```bash
python3 scripts/run_performance_checks.py database
```

## Terminal output (captured)

```
============================================================
Database performance — ORM read workload (SQLite test DB)
============================================================
query:                SELECT count(*) FROM users
iterations:           200
total time (s):       0.0095
avg per query (ms):   0.0477
```

**Interpretation:** Sub-**0.05 ms** average per count on SQLite for an empty/small table. Re-run against **MySQL** (production URL) for realistic network latency.
