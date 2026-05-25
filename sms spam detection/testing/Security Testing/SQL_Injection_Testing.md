# SQL injection testing

**Scope:** Auth and all DB access use **SQLAlchemy** with bound parameters (no string-concatenated SQL in app routes). Malicious strings in `login` must not cause **500** or SQL errors.

**Automated tests:** `tests/test_security_assessment.py` (`test_sqli_*`)

**How to run (repository root):** use explicit node IDs so pytest collects only these tests (no deselection).

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_sqli_login_uses_parameterized_lookup_no_500 \
  tests/test_security_assessment.py::test_sqli_login_union_attempt_still_auth_failure \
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

tests/test_security_assessment.py::test_sqli_login_uses_parameterized_lookup_no_500 PASSED [ 50%]
tests/test_security_assessment.py::test_sqli_login_union_attempt_still_auth_failure PASSED [100%]

============================== 2 passed in 0.02s ===============================
```

**Result:** 2 passed.

**Note:** Ongoing assurance should include code review for any raw `text()` SQL and dependency updates.
