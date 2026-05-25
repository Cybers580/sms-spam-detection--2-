# Week 6 — Team task division (in depth)

**Project:** SMS spam / smishing detection — **operational ML** (calibration, ensembling, thresholds, export, robustness, drift monitoring)  
**Team size:** 4 members  
**Primary artifact (Kaggle):** [`notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb)  

**Builds on:** [`Kaggle_Week5_Workflow.ipynb`](../notebooks/kaggle/Kaggle_Week5_Workflow.ipynb) (research-grade models). Week 6 answers: *how do we **operate**, **score**, **tune**, and **monitor** a production-style pipeline?*

**Integration lead (Week 6):** **Abdul Manan** (CIHE240522)  
- Collects drafts, enforces **one** group template, resolves inconsistent definitions (e.g. “probability” vs “score”), confirms **validation-only** tuning for calibration / ensemble weights / threshold before any **test** numbers are quoted.

---

## Purpose of this document

Week 6 shifts from **model zoo comparisons** to **decisions that affect live users**:

- **Probabilities** must be **trustworthy enough** to set alerts, quarantine rules, or human review queues → **calibration**.  
- **Multiple models** (fast linear + slower transformer) may both exist → **ensemble** and **cost / latency** trade-offs.  
- A **single threshold** τ on P(spam) encodes **business policy** (missed spam vs false alarms) → **Fβ** or **cost matrix** narrative.  
- **Shippable artifacts** (vectoriser + calibrator + optional HF weights + **manifest**) are what engineers deploy.  
- **Robustness** (simple perturbations) and **drift** (PSI on cheap features) are minimum **MLOps hygiene** for security teams.

Everyone should read the **intro markdown** cell in `Kaggle_Week6_OperationalML.ipynb` (protocol: val vs test, `USE_DISTILBERT` flag).

---

## Week 6 objectives — what “done” looks like

1. **Reproducible run:** Two teammates can attach the dataset, run **Run All**, and agree on **validation** metrics within normal variance (note: deep runs may differ slightly across GPU drivers).

2. **Monitoring feature set documented:** The notebook computes **tabular** signals suitable for logging: `char_len`, `word_count`, `digit_count`, URL/email placeholder counts, `exclaim`, `upper_ratio`, **risk_hits** (regex on high-risk tokens). The report explains **why each is logged** (fraud cues, operational stats, drift sensitivity).

3. **Calibration:** **CalibratedClassifierCV** (sigmoid / Platt-style) on **TF–IDF + logistic** is **fit without peeking at test**; a **reliability diagram** is interpreted (over/under-confidence regions).

4. **Ensemble:** **Weighted blend** of P(spam) from **calibrated LR** and **DistilBERT** (if `USE_DISTILBERT=True`). **Weights** are chosen by **maximising validation ROC-AUC** (or team-agreed metric) on a **1-D grid**. Report states whether blending **materially helps** vs best single model.

5. **Threshold policy:** **τ** is selected on **validation** using **Fβ** with **spam as positive** (notebook default **β=2** → recall-weighted). Report links β to **FN vs FP** costs in plain language.

6. **Test discipline:** **One** agreed **test-set** evaluation for final numbers (confusion matrix + report). No individual “test peeking” for tuning.

7. **Export package:** Under `/kaggle/working/week6_artifacts/` (or equivalent):  
   - `week6_calibrated_lr.joblib` (vectoriser + calibrated pipeline),  
   - `week6_manifest.json` (threshold, ensemble weights, class order, flags),  
   - optional `distilbert_w6_export/` if transformer path used.

8. **Robustness & drift:** **Perturbation** table (mean |Δp| + examples); **PSI** on `char_len` with interpretation (**&lt;0.1** stable, **0.1–0.25** watch, **&gt;0.25** investigate — rule-of-thumb, cite in report).

9. **System / SOC narrative:** Updated diagram or bullet flow: ingest → features → models → **calibrated score** → **threshold** → alert / queue → **monitoring** (drift, score histograms).

---

## Prerequisites (before claiming Week 6 “complete”)

| # | Check |
|---|--------|
| 1 | Team understands Week 5 outputs conceptually (TF-IDF baselines, DistilBERT fine-tune). Week 6 **re-trains** inside its notebook — **no dependency** on uploading Week 5 Kaggle output files. |
| 2 | Kaggle: dataset **tinu10kumar/sms-spam-dataset** attached; **GPU** enabled if `USE_DISTILBERT=True`. |
| 3 | **Protocol locked:** calibration **cv**, ensemble **w**, threshold **τ** tuned **only** on **validation**. |
| 4 | Everyone can locate artifacts: `week6_artifacts/`, `outputs/figures/week6_*.png`. |
| 5 | If a member runs **CPU-only**, they set `USE_DISTILBERT=False` and document that **deployment profile** explicitly. |

---

## Course rubric / brief mapping (typical “deployment / MLOps” Week 6 themes)

| Theme | SMS / deliverable |
|--------|-------------------|
| Model selection → operations | Ensemble + threshold = **operating point**; not just “highest AUC model”. |
| Probability calibration | Reliability curve; why raw logits / uncalibrated LR can mis-rank risk. |
| Latency / cost | ms/1k SMS: **LR** vs **DistilBERT** vs **ensemble** (two forward passes). |
| Robustness | Perturbations → **score instability**; link to adversarial / noisy SMS channel. |
| Monitoring / drift | PSI + feature histograms; **SOC** “what we watch weekly”. |
| Security metrics | FN = missed spam; FP = blocked legit / alert fatigue — tie to τ and β. |
| Documentation / handoff | **manifest.json** + figure bundle for markers / engineers. |

---

## Suggested week timeline (indicative)

| Phase | Days | Focus |
|-------|------|--------|
| **A** | 1–2 | Run notebook end-to-end; capture versions; **calibration** + **LR-only** baseline numbers. |
| **B** | 3–4 | **DistilBERT** path (or document skip); **ensemble sweep**; **threshold** sweep plots. |
| **C** | 5 | **Export** test: load `joblib` in a scratch cell; **robustness** + **PSI** write-up. |
| **D** | 6–7 | Merge report; **Abdul** final PDF; optional **latency** benchmark pass. |

---

## Member 1 — Ankit Sharma (CIHE240064)

### Theme
**Reproducibility, environment, inference benchmarking, artifact schema**

### Why this role matters
Production teams need **pinned environments** and **honest latency numbers**. You prove the Week 6 notebook is not a one-off demo and quantify **serving cost**.

### Detailed tasks

**A) Environment audit (Days 1–2)**  
- Record **Kaggle** accelerator (e.g. GPU name), **Python** version, **`sklearn`**, **`torch`**, **`transformers`** (snippet from `pip freeze` or `importlib.metadata.version`).  
- Confirm **Run All** from cold kernel; note total wall time order-of-magnitude.  
- Document **`USE_DISTILBERT`** flag value used for the **official** group run.

**B) Split & seed appendix**  
- Paste **train / val / test** sizes and **spam prevalence** per split from notebook output.  
- List **`RANDOM_STATE`**, `N_TRAIN_DL`, `EPOCHS`, `BATCH_SIZE`, `TFIDF_MAX`, `CALIB_CV`, `FBETA_SPAM`.

**C) Inference benchmarking (Days 3–6)**  
- Extend the notebook (or a short appendix script) to time **batch prediction** on **validation** for:  
  - **Calibrated LR only** (TF-IDF transform + `predict_proba`),  
  - **DistilBERT only** (if enabled),  
  - **Full ensemble** (both branches — **two** model forwards).  
- Report **ms per 1000 messages** (or seconds / N with N≥1000). Run **2–3** repeats; discard first GPU batch if warm-up skews results; state that clearly.

**D) Manifest & contract review**  
- Open `week6_manifest.json`; verify fields: `decision_threshold`, `ensemble_w_lr`, `ensemble_w_hf`, `classes`, `use_distilbert`.  
- Write **3 bullets**: what a **batch scoring service** must load and in what order.

**E) Deliverables**  
- **Repro box** (10–15 lines max).  
- **Timing table** + hardware line.  
- **Version pin** appendix.

**F) Risks / mitigations**  
- **CUDA OOM:** teammate must reduce `N_TRAIN_DL` / `BATCH_SIZE` — log the change in group doc.  
- **sklearn / HF API drift:** if `CalibratedClassifierCV` or `TrainingArguments` args differ by version, paste the **error + fix** for the team.

### Individual weekly report must include
- Version screenshot or text; timing table; manifest field list; any repro blockers fixed.

### Estimated effort
**8–14 hours**

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)

### Theme
**Calibration theory, ensemble value, threshold / cost policy**

### Why this role matters
**Uncalibrated** scores mislead security dashboards. **Ensembles** can help or **waste** compute. **Thresholds** encode **organisational risk appetite**.

### Detailed tasks

**A) Calibration deep dive (Days 1–4)**  
- Explain **Platt scaling** (`method='sigmoid'`) vs **isotonic** (`method='isotonic'`): sample size needs, overfitting risk on small val, monotonicity.  
- Walk through the **reliability diagram**: ideal diagonal; **ECE-like** intuition (optional, not mandatory to implement).  
- State **when calibration is unnecessary** (pure ranking + fixed train distribution) vs **when it matters** (thresholds, expected loss, compliance).

**B) Ensemble analysis (Days 3–5)**  
- Plot / describe the **weight sweep** (LR weight vs val AUC).  
- If peak is at **w=0** or **w=1**, interpret: “**single model wins** — drop the other for latency.”  
- If interior optimum: interpret **complementarity** (e.g. linear catches n-grams, transformer catches paraphrase).

**C) Threshold & Fβ (Days 4–6)**  
- Derive in prose: **Fβ** with β&gt;1 **weights recall**; tie to **missed spam** being costly.  
- Optional stretch: define a **cost matrix** C(FN), C(FP) and sketch how τ would minimise **expected cost** (no need to implement full Bayes if time-limited).  
- Document **sensitivity:** how much metrics move if τ ± 0.05.

**D) Cross-check leakage**  
- Confirm **calibration CV** uses **training folds only** (sklearn default behaviour) and that **test** was not used for τ.

**E) Deliverables**  
- **1–2 pages:** calibration + ensemble + threshold subsection for group PDF.  
- **One figure caption** for reliability plot and one for PR-vs-threshold plot.

**F) Risks / mitigations**  
- **Sparse bins** in reliability diagram → merge bins or note “high variance”.  
- **Overfitting τ** to validation → mention **nested** procedures as future work if markers ask.

### Individual weekly report must include
- Sigmoid vs isotonic comparison paragraph; ensemble conclusion; Fβ justification.

### Estimated effort
**10–14 hours**

---

## Member 3 — Nishu Nishu (CIHE240068)

### Theme
**Model behaviour, error analysis, figures, validation vs test consistency**

### Why this role matters
Markers want **evidence you looked at mistakes**, not only aggregate AUC. You connect **confusion matrices** to **user harm**.

### Detailed tasks

**A) Model ablations on validation (Days 2–5)**  
- Tabulate **spam precision / recall / F1**, **ROC-AUC** for: **calibrated LR**, **DistilBERT** (if run), **ensemble** (before and after τ if useful).  
- If `USE_DISTILBERT=False`, document **LR-only** path and **ensemble = LR**.

**B) Error analysis (Days 4–7)**  
- **False negatives (spam → ham):** minimum **8** examples (redact phone numbers if present). For each: **P(spam)**, short **hypothesis** (e.g. “no URL, conversational”).  
- **False positives (ham → spam):** minimum **5** examples; discuss **alert fatigue** / blocked OTP risk.  
- Optional: **score histogram** by true class on validation.

**C) Figures  
- Ensure these exist and are cited in the report:  
  - `week6_calibration_curve.png`  
  - `week6_ensemble_sweep.png`  
  - `week6_threshold_pr.png`  
  - `week6_cm_test.png`  
  - `week6_drift_charlen.png`  
- Add **ROC** for ensemble on validation if course requires (optional stretch).

**D) Collaboration**  
- Send **final tables + figure files** to **Abdul** **48h before deadline** with consistent **caption numbering**.

**E) Deliverables**  
- **Error analysis appendix** (2–3 pages max).  
- **Master metrics table** (CSV or LaTeX-friendly).

**F) Risks / mitigations**  
- **Class order bug** (ham/spam vs 0/1): verify against `le.classes_` before interpreting confusion matrix.  
- **Small test set** → wide confidence intervals; phrase conclusions cautiously.

### Individual weekly report must include
- Error analysis samples; figure list with paths; validation vs test metric table.

### Estimated effort
**12–16 hours**

---

## Member 4 — Abdul Manan (CIHE240522) — *integration lead*

### Theme
**Robustness, drift, SOC monitoring, system architecture, final merge**

### Why this role matters
Security courses reward **operational thinking**: attacks **adapt**, data **drifts**, and **stakeholders** need **clear workflows**.

### Detailed tasks

**A) Robustness narrative (Days 3–6)**  
- Summarise notebook **perturbation** results: which edits **flip** predictions across τ?  
- Link to **evasion** (extra spaces, emoji padding, appended “FREE” tails).  
- Propose **one** mitigation (e.g. normalisation pipeline before scoring, rate limits, sender reputation — **outside** pure ML if needed).

**B) Drift & monitoring (Days 4–7)**  
- Explain **PSI** formula in one sentence; interpret team’s **PSI(char_len)** number.  
- Propose a **weekly dashboard** checklist: input volume, **% missing text**, mean **char_len**, mean **risk_hits**, **score distribution** shift, **top FP/FN** themes.  
- Tie to **SOC**: when to **escalate** to human analysts vs auto-block.

**C) System diagram update (Days 5–7)**  
- Extend Week 5 diagram with: **calibration**, **ensemble combiner**, **threshold τ**, **artifact store**, **logging**, **drift job**.  
- Roles: **User**, **Scoring service**, **Analyst**, **Admin**.

**D) Limitations & ethics (mandatory)**  
- **Dataset bias**, **English-centric** models, **no guarantee** against novel scams, **privacy** of message content in logs.

**E) Integration lead duties (Days 6–7)**  
- **Merge** four individual reports into **one** PDF/Drive doc; unify terminology (**spam recall** vs **recall class 1**).  
- **Checklist gate:** test set touched **once**; manifest committed or uploaded.  
- **Submission** to LMS / email per course rule.

**F) Risks / mitigations**  
- **Last-minute merge conflicts** → set **internal deadline** 24h before course deadline.  
- **Inconsistent figures** → require **file naming** convention (`week6_*`).

### Individual weekly report must include
- Robustness summary; PSI + monitoring plan; updated architecture; limitations paragraph.

### Estimated effort
**10–14 hours** (plus **2–4 hours** merge coordination)

---

## Shared responsibilities (all four)

| Task | Notes |
|------|--------|
| **Peer review** | Swap notebooks: one person re-runs another’s saved `.ipynb` on Kaggle. |
| **Metric glossary** | One shared half-page: “spam = positive class = label 1 after `LabelEncoder` fit order” — **verify** on your data. |
| **Backup** | Download `.ipynb`, `week6_manifest.json`, and key PNGs before Kaggle session ends. |
| **Honesty** | If DistilBERT run failed, **document** and ship **LR+calibration** story — don’t hide failures. |

---

## Group checklist (before submission)

- [ ] `Kaggle_Week6_OperationalML.ipynb` runs **Run All** on Kaggle with dataset attached.  
- [ ] **Validation-only** used for: calibration fitting strategy, **ensemble weights**, **threshold τ**.  
- [ ] **Test** used **at most once** for agreed final metrics.  
- [ ] `week6_calibrated_lr.joblib` and `week6_manifest.json` produced and described in report.  
- [ ] If `USE_DISTILBERT=True`, `distilbert_w6_export/` (or documented path) exists.  
- [ ] Reliability + ensemble sweep + threshold + test CM + drift figures **referenced** in text.  
- [ ] **Robustness** table discussed; **PSI** interpreted.  
- [ ] **Four** individual weekly reports + **one** merged document (**Abdul**).  

---

## Plain-text export (optional)

If your LMS requires `.txt`, copy this file from your editor or duplicate to `WEEK6_Team_Task_Division.txt`.

---

**Weekly report format:** [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md) (sections 1–7 + checklist).

**Notebook:** [`notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb) · **Regenerate:** `python3 scripts/build_kaggle_week_notebooks.py` · **Next:** [`Kaggle_Week7_DeploymentSmokeTest.ipynb`](../notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb)
