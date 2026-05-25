# Authentication security testing

**Scope:** **Weak passwords** rejected at registration (**422**). **Failed login** for unknown vs wrong password uses the same **HTTP 401** status (no status-code user enumeration). Login flow uses **bcrypt** verification (see password testing).

**Automated tests:** `tests/test_security_assessment.py` (`test_auth_weak_*`, `test_auth_login_user_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_auth_weak_password_rejected \
  tests/test_security_assessment.py::test_auth_login_user_enumeration_same_status_for_unknown_email \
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

tests/test_security_assessment.py::test_auth_weak_password_rejected PASSED [ 50%]
tests/test_security_assessment.py::test_auth_login_user_enumeration_same_status_for_unknown_email PASSED [100%]

============================== 2 passed in 0.41s ===============================
```

**Result:** 2 passed.

**Gap:** No automated **account lockout** or **CAPTCHA** after repeated failures (document for production hardening).
