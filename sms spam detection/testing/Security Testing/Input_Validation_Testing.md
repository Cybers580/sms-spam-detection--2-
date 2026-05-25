# Input validation testing

**Scope:** **Pydantic** models enforce bounds on public/member routes: **`/api/score`** text and `language` length, **`/api/me/check-sms`** non-empty text.

**Automated tests:** `tests/test_security_assessment.py` (`test_input_*`)

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_input_score_text_max_length_enforced \
  tests/test_security_assessment.py::test_input_score_language_max_length_enforced \
  tests/test_security_assessment.py::test_input_check_sms_empty_text_rejected \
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

tests/test_security_assessment.py::test_input_score_text_max_length_enforced PASSED [ 33%]
tests/test_security_assessment.py::test_input_score_language_max_length_enforced PASSED [ 66%]
tests/test_security_assessment.py::test_input_check_sms_empty_text_rejected PASSED [100%]

============================== 3 passed in 0.42s ===============================
```

**Result:** 3 passed.

**Complements:** `tests/test_validation.py`, `tests/test_auth_routes_extended.py` (e-mail/password validation).
