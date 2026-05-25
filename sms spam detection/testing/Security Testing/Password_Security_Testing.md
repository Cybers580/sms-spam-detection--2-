# Password security testing

**Scope:** Passwords are hashed with **bcrypt** via **passlib** (`hash_password` / `verify_password`). Hashes use the **`$2`** bcrypt prefix; wrong passwords fail verification.

**Automated tests:** `tests/test_security_assessment.py` (`test_password_bcrypt_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_password_bcrypt_hash_and_verify \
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

tests/test_security_assessment.py::test_password_bcrypt_hash_and_verify PASSED [100%]

============================== 1 passed in 0.56s ===============================
```

**Result:** 1 passed.

**Complements:** `tests/test_authentication.py` (hash/JWT helpers).
