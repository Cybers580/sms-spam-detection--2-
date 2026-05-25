# Data Preprocessing Pipeline — SMS Spam Detection

This document maps **each required preprocessing step** to its **rationale** and **implementation** in the codebase.

| Artifact | Purpose |
|----------|---------|
| Source code | [`src/sms_preprocessing.py`](../src/sms_preprocessing.py) |
| CLI | [`scripts/run_preprocessing.py`](../scripts/run_preprocessing.py) |
| Generated outputs | `data/processed/` (CSVs, TF-IDF `.npz`, `preprocessing_artifacts.joblib`, `preprocessing_summary.json`) |

**Run (from repository root):**

```bash
pip install -r requirements.txt
python scripts/run_preprocessing.py
```

Use `--csv /path/to/combined_dataset.csv` to skip `kagglehub` when the file is already local.

---

## 1. Handle missing data

**Nature of the data:** Primary fields are SMS **text** (string) and **target** (`ham` / `spam`). There is no meaningful “mean/median” for missing message bodies.

| Situation | Action | Rationale |
|-----------|--------|-----------|
| Missing or invalid `target` | Row **dropped** after mapping to canonical labels | Labels are required for supervised learning; guessing would introduce noise. |
| Missing `text` → empty after normalization | Row **dropped** | Empty messages are not usable for text classification. |
| Missing numeric engineered values (if any appear) | **`SimpleImputer(strategy="median")`** fit on **training** rows only | Median is robust to skewed counts (length, digits, etc.), matching common practice for noisy count-like features. |

**Implementation:** `preprocess_dataframe()` (drop invalid / empty); `SimpleImputer` inside `run_full_preprocessing()` after IQR capping.

---

## 2. Duplicate and inconsistent records

| Issue | Action | Rationale |
|-------|--------|-----------|
| Duplicate SMS + same label | **`drop_duplicates(subset=["clean_text", "target"], keep="first")`** | Repeated rows inflate sample size without new information and can leak duplicates across splits if left in place. |
| Inconsistent labels / text | **Unicode NFKC** + **whitespace normalization**; labels mapped to `ham` \| `spam` (case-insensitive); SMS text **lowercased** for modeling text (`clean_text`) | Reduces spurious variation; smishing cues remain detectable via regex (mostly case-insensitive) and digit/URL patterns. |
| Case for “shouting” signal | **`text_norm`** preserves case **only** for computing `upper_ratio`, then dropped | Attackers often use mixed case; we retain that signal before lowercasing text for TF-IDF. |

**Implementation:** `normalize_text_unicode()`, `clean_label()`, `clean_sms_text()`, duplicate drop in `preprocess_dataframe()`.

---

## 3. Detect and treat outliers

**Method:** **IQR** with multiplier **k = 1.5**, **fit on the training split only**, then applied to train, validation, and test.

| Treatment | Rationale |
|-----------|-----------|
| **Winsorization (capping)** to train-derived \[Q1 − k·IQR, Q3 + k·IQR] | Extreme lengths or counts can dominate linear models and distance-based methods; **capping** retains examples while limiting leverage. Row **deletion** would discard rare but valid phishing patterns. |

**Implementation:** `IQRCapper` class in [`src/sms_preprocessing.py`](../src/sms_preprocessing.py); invoked in `run_full_preprocessing()` **after** the stratified split.

*(Optional extension for reports: flag outliers with **z-score** in EDA only; keep IQR in pipeline for consistency with coursework language.)*

---

## 4. Feature scaling and normalization

**Method:** **`StandardScaler`** (zero mean, unit variance) on **numeric engineered features**, fit on **training** data only.

| Alternative discussed | When useful |
|----------------------|-------------|
| **MinMaxScaler** | Bounded \[0,1] interpretation; comparable scale when non-tree linear models need strict bounds. |

Sparse TF-IDF components are **not** StandardScaler-matched in the same step; they are **L2-normalized per document** by `TfidfVectorizer`’s default `norm="l2"`, which stabilizes magnitude across message length.

**Implementation:** `StandardScaler` in `run_full_preprocessing()`; scaled columns exported as `scaled_<feature>` in `train.csv` / `val.csv` / `test.csv`.

---

## 5. Encode categorical variables

**Target:** Binary class → **`LabelEncoder`** fit on training labels → `ham → 0`, `spam → 1` (alphabetical class order).

**Why not one-hot for the label?** For a single categorical target with **two** classes, one-hot would be redundant; label encoding is standard for `y` in scikit-learn classifiers.

**Implementation:** `LabelEncoder` in `run_full_preprocessing()`; column `target_encoded` in processed CSVs.

---

## 6. Domain-specific (cybersecurity) features

Engineered numeric proxies aligned with **smishing / SMS fraud** patterns:

| Feature | Intent |
|---------|--------|
| `url_count` | Phishing / malware delivery links |
| `email_count` | Credential-harvesting or contact bait |
| `smishing_term_hits` | Lexicon of urgency, prizes, verification, banking, delivery scams |
| `long_digit_run_count` | Fake reference / case IDs, phone-style blobs |
| `non_alnum_ratio` | Odd punctuation density sometimes seen in crafted spam |
| `char_len`, `word_count`, `digit_count`, `upper_ratio`, `exclaim_count` | Structural cues complement bag-of-words |

Regex sources: `URL_RE`, `EMAIL_RE`, `SMISHING_TERMS_RE`, `LONG_DIGIT_RUN_RE` in [`src/sms_preprocessing.py`](../src/sms_preprocessing.py).

---

## 7. Split the dataset (70% / 15% / 15%)

**Procedure:**

1. First split: **70%** train vs **30%** holdout (`train_test_split(..., test_size=0.30, stratify=y)`).
2. Second split: holdout **50/50** → **15%** validation, **15%** test (stratified).

**Random seed:** `RANDOM_STATE = 42` for reproducibility.

**Implementation:** `stratified_train_val_test()` in [`src/sms_preprocessing.py`](../src/sms_preprocessing.py).

Approximate row counts (current dataset snapshot, after cleaning):

- Train ≈ **7,185**
- Validation ≈ **1,540**
- Test ≈ **1,540**

*(Exact counts appear in `data/processed/preprocessing_summary.json` after you run the script.)*

---

## 8. Stored artifacts (for modeling)

| File | Contents |
|------|----------|
| `train.csv`, `val.csv`, `test.csv` | `clean_text`, `target`, `target_encoded`, `scaled_*` numeric features |
| `X_*_tfidf.npz` | Sparse TF-IDF matrices (word + character n-grams via word ngrams only) |
| `X_*_combined.npz` | **Horizontally stacked** `[TF-IDF \| scaled numerics]` for linear / kernel models |
| `y_*.npy` | Encoded labels |
| `preprocessing_artifacts.joblib` | Fitted `IQRCapper`, `SimpleImputer`, `StandardScaler`, `LabelEncoder`, `TfidfVectorizer`, metadata |
| `preprocessing_summary.json` | Row counts, duplicate removals, IQR bounds, split sizes, dimensions |

**TF-IDF settings:** `max_features=8000`, `ngram_range=(1,2)`, `min_df=2`, `sublinear_tf=True` (compresses raw term frequency range).

---

## Design principles (for viva / report)

1. **No leakage:** IQR bounds, imputer, scaler, vectorizer, and label encoder are fit **only on training** data (except label classes, which here are fixed `{ham, spam}`).
2. **Traceability:** Cleaning and domain features are explicit functions, not hidden in a notebook-only workflow.
3. **Extensibility:** Swap `TfidfVectorizer` for character n-grams or embeddings in later weeks without redoing splits if indices align.

---

*Last updated to match implementation in `src/sms_preprocessing.py`.*
