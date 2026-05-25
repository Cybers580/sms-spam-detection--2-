# Week 5 — Team task division (in depth)

**Project:** SMS spam / smishing detection — **classical ML + transformer fine-tuning + LLM-style layer**  
**Team size:** 4 members  
**Primary artifact (Kaggle):** [`notebooks/kaggle/Kaggle_Week5_Workflow.ipynb`](../notebooks/kaggle/Kaggle_Week5_Workflow.ipynb)  
**Related (local / earlier weeks):** [`notebooks/kaggle/Kaggle_Week3_Preprocessing.ipynb`](../notebooks/kaggle/Kaggle_Week3_Preprocessing.ipynb), [`notebooks/kaggle/Kaggle_Week4_Models.ipynb`](../notebooks/kaggle/Kaggle_Week4_Models.ipynb), [`src/sms_preprocessing.py`](../src/sms_preprocessing.py)  

**Integration lead (Week 5):** **Ankit Sharma** (CIHE240064)  
- Collects all drafts, enforces **one** group template, resolves inconsistent metric definitions, confirms **validation-first** protocol before anyone quotes test-set numbers.

---

## Purpose of this document

Week 5 moves from **bag-of-words / TF-IDF** (Weeks 3–4) to **contextual embeddings** and optional **instruction-style models**. SMS text is **noisy** (emoji, slang, short length), so the brief expects:

- Stronger **text cleaning** and **feature engineering** (still relevant next to transformers).  
- **BERT** and **DistilBERT** fine-tuned for **spam vs ham**.  
- A **LLM track** (full **LLaMA** is often impractical on free tiers — the notebook uses **Flan-T5-small** as a **documented stand-in**; your report should say when you would swap in LLaMA).  
- **Imbalance** (SMOTE / class weights), **stratified CV**, **hyperparameter** discussion, **security-oriented metrics**, and a **comparison + deployment** narrative.

Every member should read the **first markdown cell** of `Kaggle_Week5_Workflow.ipynb` (Kaggle limits + run order).

---

## Week 5 objectives — what “done” looks like

1. **Reproducible run:** At least one teammate can attach the Kaggle dataset, enable **GPU** (recommended), and run the Week 5 notebook **top-to-bottom** without errors; another teammate can repeat with documented seeds and match **within reasonable variance** (DL is not bit-identical across platforms).

2. **Model coverage:** Report includes **all** of:
   - **Classical:** TF-IDF + **Logistic Regression**, **Multinomial Naive Bayes**, **Random Forest**; plus **XGBoost** and **LightGBM** on **SVD + engineered numerics** (as in notebook).  
   - **Transformers:** **Fine-tuned BERT** and **Fine-tuned DistilBERT** with recorded hyperparameters.  
   - **LLM-style:** **Option A** (few-shot / instruction label) and/or **Option B** (hybrid: classifier score + short explanation) using the notebook’s **Flan-T5** block **or** a justified substitute (with instructor approval if you change model).

3. **Imbalance & CV:** Team shows **awareness** of skew: at least one of **class-weighted loss** (transformers), **class_weight / scale_pos_weight** (classical), **SMOTE on tabular/SVD features** (not on raw transformer embeddings), and **Stratified K-Fold** results (mean ± std on a chosen metric).

4. **Metrics (cybersecurity framing):** One consolidated **validation** table with at least **spam precision, spam recall, spam F1, ROC-AUC** for main models; **confusion matrices** for BERT (and one classical baseline). Explicit comment on **false negatives** (missed spam) vs **false positives** (legit SMS blocked).

5. **Hyperparameters:** Short subsection: what you tuned (even if small grid), **learning rate sensitivity** for transformers, **max sequence length**, **batch size**, **epochs** — and signs of **overfitting** (train vs val gap).

6. **Comparison narrative:** Paragraph on **accuracy vs speed vs explainability vs GPU cost**; which model you would **ship first** in a carrier/enterprise MVP.

7. **Honesty on LLMs:** Clear statement that **LLMs hallucinate**; few-shot accuracy on a **tiny** demo set is **not** comparable to supervised fine-tuned models; explanation quality is **qualitative**.

8. **System story:** High-level **workflow** (user → detector → optional explainer → admin) — can be a simple diagram or numbered list.

---

## Prerequisites (before claiming Week 5 “complete”)

| # | Check |
|---|--------|
| 1 | Kaggle account; dataset **tinu10kumar/sms-spam-dataset** attached; notebook uploaded or copied. |
| 2 | Everyone knows **train / val / test** split used inside `Kaggle_Week5_Workflow.ipynb` (default: 70% train, 15% val, 15% test from cleaned rows — confirm in code). |
| 3 | **Protocol:** tune thresholds, transformer epochs, classical hyperparameters on **validation** only; **test** at most **once** for final reporting (team agreement). |
| 4 | If someone runs **locally**, they document paths and whether GPU was used; **do not** silently change `N_TRAIN_DL` / `EPOCHS` without noting it in the group doc. |
| 5 | Week 3–4 concepts understood: TF-IDF, stratification, spam-recall priority — Week 5 builds on these; cite earlier reports where useful. |

---

## Course rubric / brief mapping (typical Week 5 expectations)

| Brief theme | SMS / team deliverable |
|-------------|-------------------------|
| Messy real-world text | Emoji/slang cleaning section + engineered features (length, URLs, risk words, digits, caps). |
| Traditional features | TF-IDF + n-grams; SVD for tree models. |
| Deep learning / transformers | BERT + DistilBERT fine-tuning; tokenization documented. |
| LLM / few-shot | Flan-T5 stand-in or approved LLaMA; prompt design + hybrid option. |
| Imbalance | Class weights, SMOTE (classical only), weighted CE for transformers. |
| Cross-validation | Stratified K-Fold on classical branch (extend if course requires more folds). |
| Hyperparameter tuning | Documented grid/random search or justified manual sweep. |
| Metrics | Precision, recall, F1, AUC-ROC, confusion matrix; PR curve encouraged. |
| Deployment / SOC | User → model → optional explainer → admin; limitations paragraph. |

---

## Suggested week timeline (adjust to your LMS deadline)

| Phase | Days (indicative) | Focus |
|-------|-------------------|--------|
| **A** | 1–2 | Data + cleaning + classical baselines run; SMOTE/CV draft numbers. |
| **B** | 3–4 | BERT + DistilBERT runs on GPU; save logs, curves, tables. |
| **C** | 5 | LLM / explanation demos; qualitative write-up. |
| **D** | 6–7 | Merge figures, final comparison table, integration lead review, PDF polish. |

---

## Member 1 — Ankit Sharma (CIHE240064)

### Theme
**Reproducibility, Kaggle/GPU environment, benchmarking, final integration**

### Why this role matters
Markers penalise “works on my account only.” You own the **path from dataset attach → numbers**, and the **latency / resource** story (CPU vs GPU, memory).

### Detailed tasks

**A) Environment audit (Days 1–2)**  
- Record: **Kaggle** session type (GPU model if any), **Add data** dataset slug, `torch.__version__`, `transformers` version (e.g. from `pip freeze` snippet).  
- Confirm `Kaggle_Week5_Workflow.ipynb` runs **Run All** after fresh kernel (document order: pip → imports → data → …).  
- If teammates use **local** conda, publish a **minimal** `requirements` snippet or pin file for Week 5 extras (`transformers`, `accelerate`, `datasets`, `imbalanced-learn`, `emoji`, `xgboost`, `lightgbm`).

**B) Seeds & splits**  
- List **all** fixed seeds: `RANDOM_STATE`, any `np.random` / `torch` manual seed in notebook.  
- Paste **train / val / test sizes** and **spam rate** per split into the group appendix.

**C) Benchmarking (Days 3–5)**  
- For **TF-IDF + LR** (or fastest classical), **BERT**, **DistilBERT**: measure **wall-clock**  
  - training time (or use notebook logs), and  
  - **inference**: time to score **full validation set** (or fixed batch of 1k messages × repeated runs).  
- Report **ms per 1k messages** (or seconds per N) in a **single table**: Model | train (s) | infer ms/1k | device.  
- Note: first batch may include CUDA warm-up — mention if you discard first timing.

**D) Integration lead**  
- Collect **four** individual weekly reports; merge into **one** group Week 5 PDF/Drive doc.  
- Enforce **one** naming convention for metrics (e.g. always “spam recall” not mixed “recall for positive class”).  
- Resolve conflicts (e.g. someone used different `N_TRAIN_DL`).

**E) Deliverables**  
- **Repro box:** bullet list “Open Kaggle → Add data → Enable GPU → Run All → expect …”.  
- **Benchmark table** + hardware line.  
- **Merged submission** uploaded before deadline.

**F) Risks / mitigations**  
- **OOM:** reduce `N_TRAIN_DL`, `BATCH_SIZE`, `MAX_LENGTH`; use gradient checkpointing only if team agrees (optional stretch).  
- **Timeout:** shorten `EPOCHS` to 1 for demo; document as limitation.  
- **Version drift:** pin `transformers` in report if numbers must match across machines.

### Individual weekly report must include
- Screenshot or paste of environment versions.  
- Benchmark table + one paragraph interpretation (who benefits from DistilBERT vs BERT).  
- List of integration issues you resolved.

### Estimated effort
**8–14 hours** (documentation + waiting on long runs + merge).

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)

### Theme
**Classical ML depth, imbalance, cross-validation, hyperparameter search**

### Why this role matters
Classical models are the **sanity check** and often the **production baseline** (fast, cheap). You own **rigour** on tabular + TF-IDF branches and **honest** comparison to deep models.

### Detailed tasks

**A) Own the classical stack (Days 1–3)**  
- **TF-IDF:** justify `max_features`, `ngram_range`, `min_df` (even if default from notebook — explain *why*).  
- **Models:** Logistic Regression (`class_weight`), MultinomialNB, Random Forest on sparse TF-IDF.  
- **Trees on dense:** TruncatedSVD rationale (why not 8000-dim sparse TF–IDF directly in tree ensembles); pick / justify `n_components` (e.g. 120).  
- **XGBoost / LightGBM:** document `scale_pos_weight` / `class_weight`; depth, learning rate, estimators.

**B) Imbalance experiments (Days 2–4)**  
- Run **SMOTE** on **SVD + numeric** design matrix **only** (as notebook); compare **one** strong baseline **without** SMOTE (e.g. LR with `class_weight='balanced'`).  
- **One paragraph:** when SMOTE helps vs introduces **synthetic noise** for text-derived features.

**C) Stratified K-Fold (Days 3–5)**  
- Extend if required: e.g. **k=5** instead of k=3 — document compute cost.  
- Report **mean ± std** **ROC-AUC** or **F1-spam** across folds; discuss variance (stable vs unstable model).

**D) Hyperparameter tuning (Days 4–6)**  
- Minimum: **small grid or random search** on **one** tree model (e.g. XGB: `max_depth`, `learning_rate`, `n_estimators`) **on training folds only**.  
- Optional: **LR `C`** sweep on a log scale.  
- **Deliverable:** small table “setting → val metric”; state **no test peeking**.

**E) Write-up**  
- **When classical wins:** latency, interpretability, small data, CPU-only deployment.  
- **When transformers win:** harder language, mixed phrasing, context — with **caveat** (cost, GPU).

**F) Risks / mitigations**  
- **Data leakage:** SMOTE only after split; fit SVD on **train fold** only if you refactor CV (notebook uses global train for SVD — acknowledge as limitation or implement fold-wise SVD as stretch).  
- **Overfitting trees:** watch train vs val gap; limit depth.

### Individual weekly report must include
- SMOTE vs no-SMOTE comparison table.  
- CV mean ± std; fold-by-fold if course asks.  
- Hyperparameter table + one paragraph “what we learned.”

### Estimated effort
**10–16 hours** (experiments + writing).

---

## Member 3 — Nishu Nishu (CIHE240068)

### Theme
**BERT & DistilBERT training, evaluation plots, model comparison tables**

### Why this role matters
This is the **core “Week 5”** technical lift: contextual models and fair **security metrics** for spam.

### Detailed tasks

**A) Transformer training ownership (Days 2–5)**  
- Document **exact** hyperparameters: `learning_rate`, `weight_decay`, `num_train_epochs`, `per_device_train_batch_size`, `max_length`, `N_TRAIN_DL` subsample.  
- Explain **weighted cross-entropy** (class weights) — why it matters for **spam recall**.  
- Capture **training loss / eval metrics** from Trainer logs (screenshot or export).

**B) Evaluation (Days 4–6)**  
- **Validation:** precision, recall, F1 per class (emphasise **spam**), ROC-AUC, confusion matrix for **BERT** at minimum.  
- **Plots:** ROC and **precision–recall** curves; export to `outputs/figures/` or Kaggle working directory with **clear filenames** (e.g. `week5_roc_pr.png`).  
- **Error analysis:** pick **5–10** false negatives (spam → predicted ham) and **5–10** false positives; paste messages (redact PII if any) for discussion.

**C) Model comparison (Days 5–7)**  
- Build **one master table**: classical (best) + BERT + DistilBERT + (optional) LLM demo row with footnote “not comparable sample size.”  
- **Recommendation:** which model for **max recall**, which for **balanced F1**, which for **speed**.

**D) Collaboration**  
- Send **final figures + LaTeX-ready table** (or CSV) to **Ankit** for merge **48h before deadline**.  
- **Not** the formal integration lead this week — you **own technical accuracy** of metrics; Ankit owns **submission packaging**.

**E) Risks / mitigations**  
- **Overfitting:** short training, monitor val AUC; add **early stopping** as stretch.  
- **Label noise:** discuss if mislabels visible in error analysis.  
- **GPU unavailable:** document CPU run with smaller `N_TRAIN_DL` and caveat.

### Individual weekly report must include
- Hyperparameter subsection + log snippet.  
- Master comparison table + confusion matrix figure.  
- Short **error analysis** subsection.

### Estimated effort
**12–18 hours** (long GPU runs + analysis).

---

## Member 4 — Abdul Manan (CIHE240522)

### Theme
**LLM / instruction layer, explainability, cybersecurity narrative, system integration**

### Why this role matters
Course briefs often ask for **LLaMA** and **explainability**; you connect **ML scores** to **human trust** and **operational** use — without pretending LLMs are magic.

### Detailed tasks

**A) LLM track (Days 3–6)**  
- **Option A:** Few-shot / instruction **classification** via **Flan-T5-small** (notebook) — document **prompt template**; try **2–3 prompt variants** and comment on sensitivity.  
- **Option B:** **Hybrid:** take **BERT** (or best) label + generate **one-sentence explanation**; flag when explanation **contradicts** the label (hallucination / inconsistency).  
- If course **requires LLaMA** by name: document **access steps** (HF token, license) and **why** team used substitute **or** provide one **approved** tiny run if hardware allows.

**B) Qualitative evaluation (Days 5–7)**  
- **Minimum:** **10** SMS with: true label, model prediction, LLM output, **your** 1-line critique (“helpful / vague / wrong reason”).  
- **Do not** claim LLM beats BERT on accuracy without **same** held-out evaluation protocol.

**C) Cybersecurity write-up**  
- Link **metrics** to **risk:** missed spam → fraud exposure; false spam → **alert fatigue** / blocked OTP.  
- Cite **1–2** external sources if course requires (NCSC/ACSC smishing, industry report).

**D) System integration (Days 6–7)**  
- **Roles:** User, Analyst/Researcher, Admin.  
- **Flow:** ingest SMS → feature extract → classifier score → optional **explainer** → **case** in dashboard → escalation rules.  
- **Diagram:** boxes + arrows (PowerPoint / Draw.io / Mermaid in report).

**E) Limitations section (mandatory)**  
- **Hallucination**, **prompt injection** (user-crafted SMS confusing LLM), **latency & cost**, **dataset ≠ production traffic**.

**F) Risks / mitigations**  
- **Toxic / unsafe generations:** keep `max_new_tokens` small; do not pipe raw model to end users without review in real systems.

### Individual weekly report must include
- Prompt appendix + qualitative table (10 examples).  
- System diagram + limitations paragraph.  
- References (if required by rubric).

### Estimated effort
**8–12 hours** (writing + qualitative review).

---

## Shared responsibilities (all four)

| Task | Owner | Notes |
|------|--------|--------|
| **Peer review** | All | One person reviews another’s notebook section before final merge. |
| **Metric definitions** | All | Agree: “spam = positive class” = label `1` after encoding — confirm in report. |
| **Test set discipline** | All | No individual test-set tuning; one **team** test evaluation if needed. |
| **Backup** | All | Download `.ipynb` + key figures from Kaggle before session expiry. |

---

## Group checklist (before submission)

- [ ] `Kaggle_Week5_Workflow.ipynb` runs **end-to-end** on Kaggle with dataset attached (or local path documented).  
- [ ] **GPU** settings and **subsampling** (`N_TRAIN_DL`, `EPOCHS`) documented in the group doc.  
- [ ] **Validation** used for all model comparisons; **test** used **at most once** for agreed final numbers.  
- [ ] **BERT + DistilBERT** both reported with same val split.  
- [ ] **Classical** baselines + at least one **imbalance** method (weights / SMOTE) discussed.  
- [ ] **Stratified CV** results included (mean ± std).  
- [ ] **Hyperparameter** subsection present (even if small).  
- [ ] **LLM** section states **Flan-T5 stand-in** vs **LLaMA** (if applicable) + **hallucination** risk.  
- [ ] **System / workflow** diagram or equivalent.  
- [ ] **Four** individual weekly reports + **one** merged document (**Ankit**).  

---

## Plain-text mirror (optional)

For a **single-file** copy-paste version (some LMS prefer `.txt`), duplicate this document or export from your editor — Week 4 uses [`WEEK4_Team_Task_Division.txt`](./WEEK4_Team_Task_Division.txt) for the same reason.

---

**Weekly report format:** [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md) (sections 1–7 + checklist).

**Next week:** follow course brief when Week 6 is published; update this repo accordingly.
