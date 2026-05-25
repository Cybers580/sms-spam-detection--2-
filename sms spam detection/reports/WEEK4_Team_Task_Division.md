# Week 4 — Task division (4 members)

**Project:** SMS spam detection (ML) — workflow adapted from ICS/Week 4 brief: see [`Week4_Workflow_SMS_Spam_Project.md`](./Week4_Workflow_SMS_Spam_Project.md)  
**Artifacts:** `notebooks/week4_baselines_comparison.ipynb`, comparison tables, deployment/mitigation write-up  

**Integration lead (Week 4):** **Nishu Nishu** (rotation)

**Plain text:** [`WEEK4_Team_Task_Division.txt`](./WEEK4_Team_Task_Division.txt) — **in-depth** version with rubric mapping, timelines, risks, acceptance criteria, and technical reference.

---

## Member 1 — Ankit Sharma (CIHE240064)  
**Theme:** Reproducibility, preprocessing tie-in, inference “latency”

| Task | Details |
|------|--------|
| Pipeline | Ensure `data/processed/` exists; document exact sklearn version used for Week 4. |
| Benchmark | In notebook or script, measure **wall-clock ms per 1000 validation messages** for each model (batch predict). |
| Report | One table: model name × train time × val predict time / 1k SMS. |

**Weekly report:** commands to reproduce; hardware note (CPU model / RAM).

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)  
**Theme:** Feature reduction & selection (PCA/SVD, MI/chi²)

| Task | Details |
|------|--------|
| SVD / trees | Explain **TruncatedSVD** on TF-IDF (why trees need dense); justify `n_components` (e.g. 100–200). |
| Selection | Optional: **SelectKBest(chi2)** on TF-IDF for ablation, or correlation screen on numerics — one short experiment. |
| Write-up | Link to ICS brief mapping: “sensor windows” → “n-grams + engineered SMS features”. |

**Weekly report:** 1 figure (e.g. variance explained vs components) if added; paragraph on trade-off SVD vs full sparse linear models.

---

## Member 3 — Nishu Nishu (CIHE240068)  
**Theme:** Baseline model training, metrics, confusion matrices

| Task | Details |
|------|--------|
| Models | Run **LogisticRegression**, **LinearSVC**, **RandomForest**, **HistGradientBoosting** from `week4_baselines_comparison.ipynb`. |
| Anomaly | Assist with **Isolation Forest** (ham-only fit): interpret scores vs spam recall. |
| Metrics | For **validation**: precision/recall/F1 (**spam**), ROC-AUC, confusion matrices; prioritise **high spam recall**. |
| Integration | Merge group Week 4 PDF: comparison table + best-model vote. |

**Weekly report:** final comparison table screenshot; which model wins on spam-recall at fixed precision floor (define the floor).

---

## Member 4 — Abdul Manan (CIHE240522)  
**Theme:** Rationale, ICS→SMS mapping, mitigation / SOC story

| Task | Details |
|------|--------|
| Primary algorithm | Draft **1-page justification**: supervised primary vs IF anomaly channel; deployment constraints (speed, explainability). |
| Course mapping | Reference [`Week4_Workflow_SMS_Spam_Project.md`](./Week4_Workflow_SMS_Spam_Project.md) so markers see ICS items addressed. |
| Mitigation | **SOC / carrier** integration: alerts, quarantine, operator dashboard, escalation — adapted from water-ICS wording. |

**Weekly report:** citations (e.g. smishing / NIST-style guidance if allowed); limitations (no real SCADA latency).

---

## Group checklist

- [ ] `week4_baselines_comparison.ipynb` runs without error.  
- [ ] **Validation-only** used for model choice; **test** used at most once for final numbers.  
- [ ] Explicit note: dataset is **SMS**, not water ICS; substitutions documented.  
- [ ] Four individual weekly reports + one merged Week 4 doc (**Nishu**).  

---

**Weekly report format:** reuse sections 1–7 + checklist; you can duplicate Week 3 `.txt` structure and fill for Week 4.  

**Next:** Week 5 — advanced models (NN, stronger boosting); details when brief is complete.
