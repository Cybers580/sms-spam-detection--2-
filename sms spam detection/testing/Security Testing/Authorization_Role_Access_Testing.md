# Authorization / role access testing

**Scope:** **Members** cannot access **admin** or **researcher-only** routes. **Researchers** cannot call **admin** system-config updates. Uses existing `require_roles` dependency chain company-wide.

**Automated tests:** `tests/test_security_assessment.py` (`test_authz_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_authz_member_cannot_access_admin_users \
  tests/test_security_assessment.py::test_authz_member_cannot_access_researcher_dashboard \
  tests/test_security_assessment.py::test_authz_researcher_cannot_patch_system_config \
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

tests/test_security_assessment.py::test_authz_member_cannot_access_admin_users PASSED [ 33%]
tests/test_security_assessment.py::test_authz_member_cannot_access_researcher_dashboard PASSED [ 66%]
tests/test_security_assessment.py::test_authz_researcher_cannot_patch_system_config PASSED [100%]

============================== 3 passed in 1.14s ===============================
```

**Result:** 3 passed.

**Complements:** Broader role tests in `tests/test_admin_routes.py`, `tests/test_researcher_routes.py`, `tests/test_auth_routes_extended.py`.
