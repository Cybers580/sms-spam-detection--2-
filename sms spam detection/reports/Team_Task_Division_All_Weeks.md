# Team task division — index (week by week)

**Course project:** SMS spam detection (ML)  
**Dataset:** Kaggle `tinu10kumar/sms-spam-dataset`  
**Repository:** `notebooks/`, `src/`, `scripts/`, `reports/`, `data/processed/`

| # | Name | Student ID |
|---|------|------------|
| 1 | Ankit Sharma | CIHE240064 |
| 2 | Man Mahendrabhai Patel | CIHE240637 |
| 3 | Nishu Nishu | CIHE240068 |
| 4 | Abdul Manan | CIHE240522 |

**How we work:** Each week has its **own** task file (detailed tables + checklist). Use this page as a **calendar index** only.

**Weekly report format (sections 1–7 + checklist):** generic [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md) · **Week 3 only:** [`Weekly_Progress_Report_Week3.md`](./Weekly_Progress_Report_Week3.md)

| Week | Task division document |
|------|-------------------------|
| 2 | [`WEEK2_Team_Task_Division.md`](./WEEK2_Team_Task_Division.md) |
| 3 | [`WEEK3_Team_Task_Division.md`](./WEEK3_Team_Task_Division.md) |
| 4 | [`WEEK4_Team_Task_Division.md`](./WEEK4_Team_Task_Division.md) + [`Week4_Workflow_SMS_Spam_Project.md`](./Week4_Workflow_SMS_Spam_Project.md) |
| 5 | [`WEEK5_Team_Task_Division.md`](./WEEK5_Team_Task_Division.md) |
| 6 | [`WEEK6_Team_Task_Division.md`](./WEEK6_Team_Task_Division.md) |
| 7 | [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md) |
| 8 | [`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md) |
| 9 | [`WEEK9_Team_Task_Division.md`](./WEEK9_Team_Task_Division.md) |

**Integration lead rotation** (merges group PDF / chases checklist):

| Week | Lead |
|------|------|
| 1 | Ankit Sharma |
| 2 | Abdul Manan |
| 3 | Man Mahendrabhai Patel |
| 4 | Nishu Nishu |
| 5 | Ankit Sharma |
| 6 | Abdul Manan |
| 7 | Man Mahendrabhai Patel |
| 8 | Nishu Nishu |
| 9 | Ankit Sharma |

---

## Week 1 — Project setup, scope, and literature

**Goal:** Agree on problem framing, tools, and grading expectations; initial reading on smishing + text classification.

| Member | Tasks | Weekly report should include |
|--------|--------|------------------------------|
| **Ankit** | Create/import repo layout; Python venv; `requirements.txt` baseline; confirm everyone can run Python & Jupyter. | Environment screenshot or version list; blockers (if any). |
| **Man** | Draft 1-page **problem statement** (spam vs ham, SMS context); list 3–5 **success metrics** (accuracy, F1-spam, etc.). | Metric table + one paragraph rationale. |
| **Nishu** | **Literature / references:** find 3–5 sources (papers, CERT smishing pages, sklearn docs for text classification). | Reference list in APA/IEEE per course rule; 2–3 sentence summary each. |
| **Abdul** | **Risk & security framing:** who attackers target, why SMS matters. | Cybersecurity subsection + links to team doc / drive folder. |

**Notebook artifact:** [`notebooks/week1_project_setup.ipynb`](../notebooks/week1_project_setup.ipynb) — environment check, problem/metrics templates, literature table, Week 1 checklist.

**Group checklist:** Kaggle account; dataset page bookmarked; communication channel (WhatsApp/Teams); first group meeting minutes (who does what for Week 2).

---

## Week 5 — Transformers, classical baselines, LLM-style layer

**Goal:** SMS-oriented text prep, **TF-IDF + tree/boosting** baselines, **BERT / DistilBERT** fine-tuning, **SMOTE + stratified CV** on classical side, **Flan-T5 (or similar) as LLaMA stand-in** for few-shot / explanations, metrics & comparison for the report.

| Member | Focus |
|--------|--------|
| **Ankit** | Kaggle/GPU reproducibility, train/inference benchmarks, merge lead |
| **Man** | Classical ML, SMOTE, K-fold, hyperparameter experiments |
| **Nishu** | BERT & DistilBERT, ROC/PR plots, merged PDF coordination |
| **Abdul** | LLM options A/B, explainability & limitations, system/security narrative |

**Detail (in-depth rubric, timelines, risks):** [`WEEK5_Team_Task_Division.md`](./WEEK5_Team_Task_Division.md) · **Notebook:** [`notebooks/kaggle/Kaggle_Week5_Workflow.ipynb`](../notebooks/kaggle/Kaggle_Week5_Workflow.ipynb)

---

## Week 6 — Operational ML (calibration, ensemble, export, drift)

**Goal:** Turn Week 5 models into something **deployable**: calibrated scores, **ensemble**, **threshold tuning**, **artifact export**, **robustness** checks, **PSI** drift on monitoring features.

| Member | Focus |
|--------|--------|
| **Ankit** | Repro, versions, **latency** (ms/1k), manifest review |
| **Man** | Calibration theory, ensemble value, Fβ / cost framing |
| **Nishu** | DistilBERT vs ensemble metrics, error analysis, figures |
| **Abdul** | Robustness, drift/SOC, system diagram update, **merge lead** |

**Detail (in-depth):** [`WEEK6_Team_Task_Division.md`](./WEEK6_Team_Task_Division.md) · **Notebook:** [`notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb)

---

### Week 2–4 detail

- **Week 2:** [`WEEK2_Team_Task_Division.md`](./WEEK2_Team_Task_Division.md)  
- **Week 3:** [`WEEK3_Team_Task_Division.md`](./WEEK3_Team_Task_Division.md)  
- **Week 4:** [`WEEK4_Team_Task_Division.md`](./WEEK4_Team_Task_Division.md)  

- **Week 5:** [`WEEK5_Team_Task_Division.md`](./WEEK5_Team_Task_Division.md) — notebook: [`notebooks/kaggle/Kaggle_Week5_Workflow.ipynb`](../notebooks/kaggle/Kaggle_Week5_Workflow.ipynb)  
- **Week 6:** [`WEEK6_Team_Task_Division.md`](./WEEK6_Team_Task_Division.md) — notebook: [`notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb)  
- **Week 7:** [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md) — notebook: [`Kaggle_Week7_DeploymentSmokeTest.ipynb`](../notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb)  
- **Week 8:** [`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md) — notebook: [`Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb)  
- **Week 9:** [`WEEK9_Team_Task_Division.md`](./WEEK9_Team_Task_Division.md) — notebook: [`Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb)  

---

## Week 7 — Deployment, security operations, scoring handoff

**Goal:** Credible **production story**: scoring smoke test, pinned environments, **threat model**, privacy/runbook, deployment diagram **vNext**.

| Member | Focus |
|--------|--------|
| **Ankit** | Scoring smoke test, version pins, latency / SLA appendix |
| **Man** | Threat model, robustness extension, **merge lead** (Week 7 chapter) |
| **Nishu** | Analyst triage playbook, KPIs, figure hygiene for Week 8 |
| **Abdul** | Architecture diagram, privacy & logging, runbook co-author |

**Detail (in-depth):** [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md) · **Notebook:** [`Kaggle_Week7_DeploymentSmokeTest.ipynb`](../notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb) · **Prior export:** [`Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb)  

---

## Week 8 — Final technical report

**Goal:** **One** master PDF: narrative arc, consolidated results, captions, reproducibility appendix, limitations.

| Member | Focus |
|--------|--------|
| **Ankit** | Reproducibility checklist, bibliography, environment table |
| **Man** | Methods + limitations + future work (consolidated) |
| **Nishu** | Template, master table & figures, **PDF merge lead** |
| **Abdul** | Abstract, intro, integrated security chapter polish |

**Detail (in-depth):** [`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md) · **Notebook:** [`Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb)  

---

## Week 9 — Presentation & final submission

**Goal:** Slides/poster, demo (video or script), **LMS pack**, rehearsal, receipts.

| Member | Focus |
|--------|--------|
| **Ankit** | **Submission lead**, checklist, demo backup, upload receipt |
| **Man** | Methods/results slides, Q&A doc |
| **Nishu** | Slide design, timing, results storytelling |
| **Abdul** | Opening/closing, ethics slide, demo script |

**Detail (in-depth):** [`WEEK9_Team_Task_Division.md`](./WEEK9_Team_Task_Division.md) · **Notebook:** [`Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb)  