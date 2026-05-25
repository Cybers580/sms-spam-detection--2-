# Rate limiting testing

**Scope:** The app has **no** global rate-limit middleware in code today. This test **documents behavior**: a burst of **`GET /api/health`** requests all succeed (**200**), i.e. no **429** from an in-app limiter.

**Automated tests:** `tests/test_security_assessment.py` (`test_rate_limit_*`)

**Recommendation:** Add reverse-proxy rate limits (nginx, Cloudflare) or `slowapi` / similar for **`/api/auth/login`** and public **`/api/score`**.

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_rate_limit_not_configured_burst_health_ok \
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
collecting ... collected 1 item

tests/test_security_assessment.py::test_rate_limit_not_configured_burst_health_ok PASSED [100%]

============================== 1 passed in 0.28s ===============================
```

**Result:** 1 passed (confirms **absence** of in-app throttling for this path).
