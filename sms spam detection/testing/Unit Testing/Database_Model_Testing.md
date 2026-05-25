# Database model testing

**Scope:** **SQLAlchemy** models, `init_db` / `SystemConfig` seed, **User** CRUD, **legacy email migration** helper, and **audit / usage** tables via `platform_audit`.

**Automated tests**

- `tests/test_database_models.py`
- `tests/test_database_utils.py`
- `tests/test_platform_audit.py`

**How to run (repository root):**

```bash
python3 -m pytest tests/test_database_models.py tests/test_database_utils.py tests/test_platform_audit.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 6 items

tests/test_database_models.py::test_init_db_creates_system_config PASSED [ 16%]
tests/test_database_models.py::test_user_table_roundtrip PASSED          [ 33%]
tests/test_database_utils.py::test_migrate_legacy_demo_emails_runs PASSED [ 50%]
tests/test_platform_audit.py::test_ensure_usage_row_creates_counter PASSED [ 66%]
tests/test_platform_audit.py::test_record_login_attempt_commits PASSED   [ 83%]
tests/test_platform_audit.py::test_log_audit_commits PASSED              [100%]

============================== 6 passed in 0.03s ===============================
```

**Result:** 6 passed.
