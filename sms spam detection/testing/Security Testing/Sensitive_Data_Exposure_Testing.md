# Sensitive data exposure testing

**Scope:** **`GET /api/auth/me`** response must not include **`hashed_password`** or **`password`**. **`POST /api/auth/login`** returns only **`access_token`** and **`token_type`** (no user object with secrets).

**Automated tests:** `tests/test_security_assessment.py` (`test_sensitive_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_sensitive_me_json_excludes_password_hash \
  tests/test_security_assessment.py::test_sensitive_login_response_only_token_fields \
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

tests/test_security_assessment.py::test_sensitive_me_json_excludes_password_hash PASSED [ 50%]
tests/test_security_assessment.py::test_sensitive_login_response_only_token_fields PASSED [100%]

============================== 2 passed in 0.85s ===============================
```

**Result:** 2 passed.

**Manual:** Confirm logs (`LOG_PASSWORD_RESET_LINKS`) and error pages do not leak secrets in production.
