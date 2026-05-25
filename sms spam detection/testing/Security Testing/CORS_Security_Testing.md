# CORS security testing

**Scope:** `CORSMiddleware` in `backend/main.py` uses **`SMS_SPAM_CORS`** (comma-separated origins, default local dev hosts). **Preflight** `OPTIONS` on `/api/health` with an **allowed** origin returns **`Access-Control-Allow-Origin`** echo. A **non-whitelisted** origin gets **400** (Starlette/FastAPI CORS behavior).

**Automated tests:** `tests/test_security_assessment.py` (`test_cors_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_cors_preflight_get_health_from_allowed_origin \
  tests/test_security_assessment.py::test_cors_disallowed_origin_not_echoed \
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
collecting ... collected 2 items

tests/test_security_assessment.py::test_cors_preflight_get_health_from_allowed_origin PASSED [ 50%]
tests/test_security_assessment.py::test_cors_disallowed_origin_not_echoed PASSED [100%]

============================== 2 passed in 0.02s ===============================
```

**Result:** 2 passed.

**Production:** Restrict **`SMS_SPAM_CORS`** to known front-end origins; avoid `*` with credentials.
