# Authentication testing

**Scope:** **Password hashing** and **JWT** (`backend/security.py`) plus **HTTP auth flows**: register/login/forgot-password, **`PATCH /api/auth/me`** (profile update; admin blocked), `/api/auth/me`, duplicate email, wrong password, pending approval.

**Automated tests**

- `tests/test_authentication.py`
- `tests/test_auth_routes_extended.py`

**How to run (repository root):**

```bash
python3 -m pytest tests/test_authentication.py tests/test_auth_routes_extended.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 14 items

tests/test_authentication.py::test_hash_and_verify_password PASSED       [  7%]
tests/test_authentication.py::test_jwt_roundtrip PASSED                  [ 14%]
tests/test_authentication.py::test_jwt_invalid_raises PASSED             [ 21%]
tests/test_authentication.py::test_reset_token_hash_stable PASSED        [ 28%]
tests/test_auth_routes_extended.py::test_register_password_too_short_422 PASSED [ 35%]
tests/test_auth_routes_extended.py::test_register_invalid_email_422 PASSED [ 42%]
tests/test_auth_routes_extended.py::test_login_invalid_credentials_401 PASSED [ 50%]
tests/test_auth_routes_extended.py::test_register_duplicate_email_400 PASSED [ 57%]
tests/test_auth_routes_extended.py::test_forgot_password_always_ok PASSED [ 64%]
tests/test_auth_routes_extended.py::test_me_requires_auth PASSED         [ 71%]
tests/test_auth_routes_extended.py::test_me_with_token PASSED            [ 78%]
tests/test_auth_routes_extended.py::test_login_pending_user_403 PASSED   [ 85%]
tests/test_auth_routes_extended.py::test_patch_me_updates_full_name PASSED [ 92%]
tests/test_auth_routes_extended.py::test_patch_me_admin_forbidden PASSED [100%]

============================== 14 passed in 2.35s ==============================
```

**Result:** 14 passed.
