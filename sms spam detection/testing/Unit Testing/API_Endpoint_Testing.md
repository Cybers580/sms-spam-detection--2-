# API endpoint testing

**Scope:** Core **public JSON/HTML API**: `/api/health` (including Hindi flags), `/`, `/static/css/dashboard.css`, `/api/score` with default and **`language`** (mocked scorer so tests do not require on-disk `.joblib` bundles).

**Related (role-based JSON APIs)** are covered under **Integration testing** (`/api/researcher/*`, `/api/admin/*`, `/api/me/*`).

**Automated tests:** `tests/test_api_endpoints.py`

**How to run (repository root):**

```bash
python3 -m pytest tests/test_api_endpoints.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 5 items

tests/test_api_endpoints.py::test_health_returns_json PASSED             [ 20%]
tests/test_api_endpoints.py::test_root_serves_html PASSED                [ 40%]
tests/test_api_endpoints.py::test_static_css PASSED                      [ 60%]
tests/test_api_endpoints.py::test_score_with_mock_scorer PASSED          [ 80%]
tests/test_api_endpoints.py::test_score_public_passes_language_to_scorer_resolver PASSED [100%]

============================== 5 passed in 0.30s ===============================
```

**Result:** 5 passed.
