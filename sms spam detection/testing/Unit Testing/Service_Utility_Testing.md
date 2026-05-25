# Service / utility testing

**Scope:** Cross-cutting backend utilities: **manifest** IO, **Hindi path resolution**, **scorer load** failures, **`ScoringService` preprocessing** (English vs Hindi manifest), **`get_scorer_for_check`** when Hindi paths are missing, **`load_settings`**, and **`src/kaggle_paths`** (local behaviour only — no live `kagglehub` download).

**Automated tests**

- `tests/test_services.py`
- `tests/test_scorer_preprocess.py`
- `tests/test_model_runtime.py`
- `tests/test_config_settings.py`
- `tests/test_kaggle_paths.py`

**How to run (repository root):**

```bash
python3 -m pytest tests/test_services.py tests/test_scorer_preprocess.py tests/test_model_runtime.py tests/test_config_settings.py tests/test_kaggle_paths.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 12 items

tests/test_services.py::test_manifest_from_path_roundtrip PASSED         [  8%]
tests/test_services.py::test_resolve_hindi_scorer_paths_returns_none_or_pair PASSED [ 16%]
tests/test_services.py::test_try_load_scorer_with_missing_joblib PASSED  [ 25%]
tests/test_scorer_preprocess.py::test_preprocess_hindi_manifest_uses_unicode_cleaner PASSED [ 33%]
tests/test_scorer_preprocess.py::test_preprocess_default_uses_week6_cleaner PASSED [ 41%]
tests/test_model_runtime.py::test_hindi_scorer_none_when_paths_unresolved PASSED [ 50%]
tests/test_config_settings.py::test_load_settings_has_paths PASSED       [ 58%]
tests/test_config_settings.py::test_load_settings_env_override_bundle PASSED [ 66%]
tests/test_kaggle_paths.py::test_is_kaggle_kernel_false_locally PASSED   [ 75%]
tests/test_kaggle_paths.py::test_resolve_combined_dataset_csv_explicit PASSED [ 83%]
tests/test_kaggle_paths.py::test_resolve_combined_missing_explicit_raises PASSED [ 91%]
tests/test_kaggle_paths.py::test_resolve_repo_root_with_env PASSED       [100%]

============================== 12 passed in 0.03s ==============================
```

**Result:** 12 passed.
