# Function testing

**Scope:** Pure functions and small pipeline pieces in `src/`: label cleaning, Unicode normalization, English/Hindi scoring text helpers, and **feature engineering** (`IQRCapper`, constants).

**Automated tests**

- `tests/test_function_unit.py`
- `tests/test_preprocessing_features.py`

**How to run (repository root):**

```bash
python3 -m pytest tests/test_function_unit.py tests/test_preprocessing_features.py -v --tb=short
```

## Terminal output (captured)

```
============================= test session starts ==============================
platform darwin -- Python 3.10.0, pytest-9.0.3, pluggy-1.6.0 -- /Library/Frameworks/Python.framework/Versions/3.10/bin/python3
cachedir: .pytest_cache
rootdir: /Users/gulshan/projects/sms spam detection
configfile: pytest.ini
plugins: anyio-4.12.1
collecting ... collected 10 items

tests/test_function_unit.py::test_clean_label[spam-spam] PASSED          [ 10%]
tests/test_function_unit.py::test_clean_label[HAM-ham] PASSED            [ 20%]
tests/test_function_unit.py::test_clean_label[  Spam  -spam] PASSED      [ 30%]
tests/test_function_unit.py::test_clean_label_invalid PASSED             [ 40%]
tests/test_function_unit.py::test_normalize_text_unicode_devanagari PASSED [ 50%]
tests/test_function_unit.py::test_clean_hindi_bundle_preserves_devanagari PASSED [ 60%]
tests/test_function_unit.py::test_clean_week6_lowercases_english PASSED  [ 70%]
tests/test_preprocessing_features.py::test_numeric_feature_cols_non_empty PASSED [ 80%]
tests/test_preprocessing_features.py::test_random_state_constant PASSED  [ 90%]
tests/test_preprocessing_features.py::test_iqr_capper_fit_transform PASSED [100%]

============================== 10 passed in 0.06s ==============================
```

**Result:** 10 passed.
