# File upload security testing

**Scope:** Researcher **`POST /api/researcher/datasets`** accepts **`.csv` only** (by extension). **Path traversal** in `filename` is mitigated by using **`Path(filename).name`** so stored files stay under `data/uploads/<user_id>/`.

**Automated tests:** `tests/test_security_assessment.py` (`test_upload_*`)

**Implementation note:** `backend/routers/researcher.py` sanitizes upload names before write.

**How to run (repository root):**

```bash
python3 -m pytest \
  tests/test_security_assessment.py::test_upload_rejects_non_csv \
  tests/test_security_assessment.py::test_upload_path_traversal_filename_confined_under_user_dir \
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

tests/test_security_assessment.py::test_upload_rejects_non_csv PASSED    [ 50%]
tests/test_security_assessment.py::test_upload_path_traversal_filename_confined_under_user_dir PASSED [100%]

============================== 2 passed in 0.79s ===============================
```

**Result:** 2 passed.

**Gap:** No virus scanning or strict **MIME** verification; large uploads rely on server/infra limits.
