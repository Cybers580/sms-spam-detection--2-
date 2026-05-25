# JWT / session security testing

**Scope:** API uses **stateless JWT** (`HS256`, `python-jose`). **Malformed** and **tampered** tokens must yield **401**. Tokens include **`sub`**, **`role`**, **`uid`**, **`exp`** after decode.

**Automated tests:** `tests/test_security_assessment.py` (`test_jwt_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_jwt_malformed_bearer_rejected \
  tests/test_security_assessment.py::test_jwt_tampered_signature_rejected \
  tests/test_security_assessment.py::test_jwt_decode_roundtrip_contains_role_and_uid \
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

tests/test_security_assessment.py::test_jwt_malformed_bearer_rejected PASSED [ 33%]
tests/test_security_assessment.py::test_jwt_tampered_signature_rejected PASSED [ 66%]
tests/test_security_assessment.py::test_jwt_decode_roundtrip_contains_role_and_uid PASSED [100%]

============================== 3 passed in 0.41s ===============================
```

**Result:** 3 passed.

**Production checklist:** Set a long random **`JWT_SECRET`**; consider shorter **`JWT_EXPIRE_HOURS`**; rotate secrets with a cutover plan.
