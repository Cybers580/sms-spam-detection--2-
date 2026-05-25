# CSRF testing

**Scope:** The JSON API authenticates with **`Authorization: Bearer <JWT>`**. Login returns the token in the **response body**, not in an `HttpOnly` session cookie, so **classic browser CSRF against cookie sessions** does not apply the same way as cookie-based apps. This test verifies login does not set a bearer token in `Set-Cookie`.

**Automated tests:** `tests/test_security_assessment.py` (`test_csrf_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_csrf_login_returns_json_token_not_session_cookie \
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

tests/test_security_assessment.py::test_csrf_login_returns_json_token_not_session_cookie PASSED [100%]

============================== 1 passed in 0.40s ===============================
```

**Result:** 1 passed.

**Guidance:** If the token is ever moved to cookies, add SameSite cookies + CSRF tokens for state-changing routes.
