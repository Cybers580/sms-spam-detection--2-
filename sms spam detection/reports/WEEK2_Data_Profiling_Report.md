# Week 2 — Data Profiling Report  
**Project:** SMS Spam Detection (ML)  
**Dataset:** Kaggle `tinu10kumar/sms-spam-dataset` → `combined_dataset.csv`  
**Artifact:** Run `notebooks/week2_eda.ipynb` to regenerate tables and figures in `outputs/figures/`.

---

## 1. Dataset load and structure

| Property | Value |
|----------|--------|
| Rows | 10,961 |
| Columns (raw) | `target`, `text` |
| `target` dtype | object (labels: `ham`, `spam`) |
| `text` dtype | object (SMS body) |

**Class distribution**

| Class | Count | Share (approx.) |
|-------|-------|-----------------|
| ham | 8,555 | ~78% |
| spam | 2,406 | ~22% |

**Interpretation:** Moderate imbalance — accuracy alone can be misleading; prefer precision, recall, F1 (especially for `spam`), and stratified train/validation/test splits.

---

## 2. Engineered features for EDA

The raw table is text + label. For distributions, correlations, and outlier analysis the notebook adds:

| Feature | Description |
|---------|-------------|
| `char_len` | Number of characters |
| `word_count` | Whitespace-separated tokens |
| `digit_count` | Count of digit characters |
| `upper_ratio` | Uppercase letters / length |
| `exclaim_count` | Count of `!` |
| `url_count` | URLs (`http(s)://…`, `www.…`) via regex |

**Summary statistics** (mean, median, std, quartiles, skew, kurtosis) for these columns are produced in the notebook via `describe()` plus skew/kurtosis.

---

## 3. Visual summaries (see `outputs/figures/`)

After running the notebook, expect:

1. `01_target_distribution.png` — bar and pie of class counts.  
2. `02_hist_lengths_digits.png` — density histograms of `char_len`, `word_count`, `digit_count` by class.  
3. `03_hist_style_features.png` — `upper_ratio`, `exclaim_count`, `url_count` by class.  
4. `04_boxplots_by_target.png` — spread of key numeric features by `target`.  
5. `05_correlation_heatmap.png` — Pearson correlations among engineered numeric features.  
6. `06_pairplot_sample.png` — pairplot on a random subset (performance-friendly).  
7. `07_length_outliers.png` — character-length outliers flagged by the IQR rule.

---

## 4. Data quality

| Check | Result (current snapshot) |
|-------|---------------------------|
| Missing `target` / `text` | 0 |
| Empty `text` strings | 0 (current snapshot) |
| Duplicate (`text`, `target`) pairs | **1,190 rows** appear in duplicate groups (exact same message + label repeated) |

**Outliers / anomalies**

- **Length:** Very long SMS bodies are rare but valid (or noise); IQR-based outliers on `char_len` / `word_count` are summarized in the notebook (counts by class).  
- **Semantic anomalies:** Phishing-style spam and legitimate long service messages can both be long — domain review matters more than mechanical deletion.

---

## 5. Feature relationships and target

**Correlation among numeric features**

- Heatmap in the notebook shows which structural proxies move together (e.g. `char_len` vs `word_count` are typically positively correlated).

**Relationship to `target` (point-biserial correlation with spam = 1)**

Strongest associations in the current run (magnitude order; all highly significant $p$-values):

1. `exclaim_count` — positive association with spam.  
2. `url_count` — positive association with spam.  
3. `char_len` — positive association with spam.  
4. `word_count` — weaker positive association with spam.

*Exact coefficients and $p$-values are in the notebook output.*

These are **heuristic** signals only; the actual model will use tokenized text (or embeddings), not just these aggregates.

---

## 6. Recommendations for cleaning and transformation

1. **Duplicates:** Decide policy — drop exact duplicate (`text`, `target`) rows for training, or keep if simulating repeated delivery; document the choice.  
2. **Text normalization:** Unicode normalization, optional lowercasing for bag-of-words models (not always for all neural pipelines).  
3. **URLs / numbers:** Keep or replace with placeholders (`<URL>`, `<NUM>`) to help generalization.  
4. **Imbalance:** Class weights, focal loss (deep models), or resampling; always stratify splits.  
5. **Evaluation:** Report confusion matrix, precision/recall/F1 per class, and ROC-AUC if using probabilistic scores.  
6. **Leakage:** Ensure no duplicate texts across train and test if you dedupe.

---

## 7. Domain context (cybersecurity)

- **Threat type:** SMS-based social engineering (**smishing**): fake prizes, bank alerts, parcel issues, and credential-harvesting links.  
- **Assets at risk:** User credentials, MFA codes, banking data; organizational reputation when brands are impersonated.  
- **Relevance of `text`:** Carries tactics (urgency, authority, lure URLs) that filters and classifiers try to detect before user interaction.  
- **ML as one layer:** Complements carrier analytics, user reporting, and security awareness — not a replacement for safe handling of links and OTPs.

*Add formal references (e.g. national CERT smishing advisories) in each member’s weekly write-up.*

---

## 8. Individual weekly documentation

Each member should attach:

- What they ran (environment, notebook version).  
- 2–3 personal insights from the plots (not copy-paste of this file).  
- One paragraph linking findings to **cybersecurity** context.  
- Any issues encountered (e.g. `kagglehub` download, path errors).

---

*Generated to align with **Week 2: EDA & Data Understanding** workflow. Update numbers if the dataset version on Kaggle changes.*
