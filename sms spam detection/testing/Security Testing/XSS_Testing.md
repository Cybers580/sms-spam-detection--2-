# XSS (cross-site scripting) testing

**Scope:** Classification APIs return **JSON** (`application/json`), not `text/html`. User-controlled SMS text may appear in JSON fields; the **frontend** must use safe DOM APIs (`textContent`) when rendering. This test asserts the API contract for `/api/me/check-sms`.

**Automated tests:** `tests/test_security_assessment.py` (`test_xss_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_xss_check_sms_returns_json_not_html \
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

tests/test_security_assessment.py::test_xss_check_sms_returns_json_not_html PASSED [100%]

============================== 1 passed in 0.51s ===============================
```

**Result:** 1 passed.

**Manual / next steps:** Scan static HTML/JS for `innerHTML` with user or model-derived strings; add CSP headers at the reverse proxy if desired.
