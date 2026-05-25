# API security testing

**Scope:** Sensitive JSON endpoints require authentication: **admin stats**, **researcher datasets**, **member check-sms** return **401** without a bearer token.

**Automated tests:** `tests/test_security_assessment.py` (`test_api_unauthenticated_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_api_unauthenticated_admin_stats_401 \
  tests/test_security_assessment.py::test_api_unauthenticated_researcher_datasets_401 \
  tests/test_security_assessment.py::test_api_unauthenticated_me_check_sms_401 \
  -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 3 items

tests/test_security_assessment.py::test_api_unauthenticated_admin_stats_401 PASSED [ 33%]
tests/test_security_assessment.py::test_api_unauthenticated_researcher_datasets_401 PASSED [ 66%]
tests/test_security_assessment.py::test_api_unauthenticated_me_check_sms_401 PASSED [100%]

============================== 3 passed in 0.03s ===============================
```

**Result:** 3 passed.

**Note:** **`POST /api/score`** is intentionally public for the demo; treat as a **policy** decision for production.
