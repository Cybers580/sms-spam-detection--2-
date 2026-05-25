# Week 3 — Task division (4 members)

**Project:** SMS spam detection (ML)  
**Theme:** Data preprocessing (end-to-end) + **baseline** models on fixed **70% / 15% / 15%** stratified splits  

**Shared codebase**

| Path | Role |
|------|------|
| [`src/sms_preprocessing.py`](../src/sms_preprocessing.py) | Cleaning, dedup, domain features, IQR capping, scaling, encoding, TF-IDF, split logic |
| [`scripts/run_preprocessing.py`](../scripts/run_preprocessing.py) | CLI to regenerate `data/processed/` |
| [`reports/PREPROCESSING_Pipeline.md`](./PREPROCESSING_Pipeline.md) | Written rationale for each preprocessing step |
| [`notebooks/week3.ipynb`](../notebooks/week3.ipynb) | Load processed matrices + baseline classifier |

**Integration lead (Week 3):** **Man Mahendrabhai Patel** — collects everyone’s snippets into the **group Week 3** PDF/Drive doc; chases the checklist below.

**Weekly progress report (sections 1–7 + checklist, all four members):** [`Weekly_Progress_Report_Week3.md`](./Weekly_Progress_Report_Week3.md)

Everyone should **run** `scripts/run_preprocessing.py` and **execute** `week3.ipynb` once on their laptop (or document why they used a shared machine).

---

## Member 1 — Ankit Sharma (CIHE240064)  
**Theme:** Execution, reproducibility, and processed artifacts

| Task | Details |
|------|--------|
| Run pipeline | From repo root: `python scripts/run_preprocessing.py` (and optional `--csv` / `--output-dir`); fix any path or import errors for the team. |
| Verify splits | Open `data/processed/preprocessing_summary.json` — confirm **train / val / test** sizes and `combined_feature_dim`; paste into report. |
| Artifacts audit | List files produced (`train.csv`, `X_*_combined.npz`, `y_*.npy`, `preprocessing_artifacts.joblib`) and one sentence each on purpose. |
| Baseline run | Run `notebooks/week3.ipynb`; record **validation** accuracy, precision/recall/F1 for spam & ham from `classification_report`. |

**Weekly report must include:** command(s) used, screenshot or table of split sizes, baseline validation metrics (no hyperparameter tuning yet).

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)  
**Theme:** Missing values, duplicates, text cleaning — code ↔ documentation

| Task | Details |
|------|--------|
| Sections 1–2 of profiling doc | Own narrative for **missing data** (drop invalid/empty vs **median imputation** on numerics) and **duplicates + inconsistency** (NFKC, whitespace, label normalization, dedupe keys). |
| Traceability | In the report, cite **function names**: e.g. `preprocess_dataframe`, `clean_label`, `normalize_text_unicode`, duplicate subset `["clean_text","target"]`. |
| Week 3 integration | As **lead**, merge the four individual reports into one **group Week 3** document; ensure terminology matches `PREPROCESSING_Pipeline.md`. |

**Weekly report must include:** short “drop vs impute” table; 1 paragraph on why duplicate removal before splitting is important; confirmation that the group submission was merged.

---

## Member 3 — Nishu Nishu (CIHE240068)  
**Theme:** Outliers, scaling, encoding — and a visual check

| Task | Details |
|------|--------|
| Sections 3–5 of profiling doc | Explain **IQR capping** (k=1.5, fit on **train only**), **StandardScaler** on engineered numerics, **LabelEncoder** for `ham`/`spam`. |
| Visual | One figure in the notebook or report: e.g. **histogram of `char_len` before vs after cap** on a sample (train), or boxplot of a scaled feature by class — export to `outputs/figures/` if useful (e.g. `week03_length_before_after.png`). |
| Leakage | One explicit sentence: caps/scaler/vectorizer are **fit on training data only** in `run_full_preprocessing`. |

**Weekly report must include:** the figure (or path to it) + 1 paragraph interpretation; clarify why we cap instead of deleting long SMS rows.

---

## Member 4 — Abdul Manan (CIHE240522)  
**Theme:** Domain (cybersecurity) features, splits, documentation closure

| Task | Details |
|------|--------|
| Sections 6–8 of profiling doc | Own write-up for **domain features** (`url_count`, `email_count`, smishing lexicon hits, digit runs, etc.), **70/15/15 stratified split** math, and **saved artifacts** list. |
| Security mapping | Table: **feature → smishing / fraud relevance** (e.g. URLs → phishing links; urgency terms → social engineering). |
| Doc consistency | Cross-check `PREPROCESSING_Pipeline.md` against code (feature list, split procedure); propose edits via PR or team chat if anything drifts. |
| Baseline interpretation | Explain **class_weight='balanced'** in `week3.ipynb` in one paragraph (link to Week 2 imbalance). |

**Weekly report must include:** feature–threat mapping table; list of artifacts; 2+ citations optional refresh from Week 2 if course requires references every week.

---

## Shared (all four)

| Task | Details |
|------|--------|
| Second baseline (optional stretch) | Team picks **one**: e.g. `MultinomialNB` or `LinearSVC` on the same `X_train_combined` — **only** compare on **validation** in Week 3; keep test for later weeks. |
| Git / drive | Commit or upload: updated `PREPROCESSING_Pipeline.md`, `week3.ipynb` outputs summary, any new figure. |

---

## Integration checklist (before Week 3 submission)

- [ ] Each member has run `run_preprocessing.py` successfully (or one shared run + others verified `preprocessing_summary.json`).  
- [ ] Each member has executed `week3.ipynb` and recorded **validation** metrics for the default **LogisticRegression** baseline.  
- [ ] `PREPROCESSING_Pipeline.md` matches the current `sms_preprocessing.py` behavior.  
- [ ] Four **individual** weekly reports submitted; **one** combined Week 3 document from **Man** (integration lead).  
- [ ] **No** extensive hyperparameter search or repeated **test-set** evaluation this week (save for later weeks).

---

*Week 3 only. Next week’s division will be added when you start Week 4.*
