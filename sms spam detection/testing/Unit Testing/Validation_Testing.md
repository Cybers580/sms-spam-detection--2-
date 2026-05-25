# Validation testing

**Scope:** **Pydantic / FastAPI** validation: `/api/score` body types and optional `language`, plus **sample auth registration** rules (password length, email format). Full auth edge cases live in **Authentication testing**.

**Automated tests**

- `tests/test_validation.py` (API bodies)
- `tests/test_auth_routes_extended.py` — `test_register_password_too_short_422`, `test_register_invalid_email_422` only in the command below (full file has more).

**How to run (repository root):**

```bash
python3 -m pytest tests/test_validation.py \
  tests/test_auth_routes_extended.py::test_register_password_too_short_422 \
  tests/test_auth_routes_extended.py::test_register_invalid_email_422 \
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
collecting ... collected 5 items

tests/test_validation.py::test_score_empty_text_allowed_by_schema PASSED [ 20%]
tests/test_validation.py::test_score_rejects_wrong_type PASSED           [ 40%]
tests/test_validation.py::test_score_accepts_language_field PASSED       [ 60%]
tests/test_auth_routes_extended.py::test_register_password_too_short_422 PASSED [ 80%]
tests/test_auth_routes_extended.py::test_register_invalid_email_422 PASSED [100%]

============================== 5 passed in 0.58s ===============================
```

**Result:** 5 passed.
