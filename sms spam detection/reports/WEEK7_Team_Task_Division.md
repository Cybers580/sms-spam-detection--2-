# Week 7 — Team task division (in depth)

**Project:** SMS spam / smishing detection — **deployment narrative, security operations, scoring handoff**  
**Team size:** 4 members  
**Primary artifacts:** Week 6 exports (`week6_calibrated_lr.joblib`, `week6_manifest.json`, optional DistilBERT export) + this week’s **deployment / SecOps** chapter for the final report. **Kaggle notebook:** [`notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb`](../notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb) (smoke test, latency, manifest hash, extended robustness). You can still extend **`Kaggle_Week6_OperationalML.ipynb`** for full ensemble + τ parity.

**Builds on:** [`WEEK6_Team_Task_Division.md`](./WEEK6_Team_Task_Division.md) (calibration, ensemble, threshold, export, robustness, PSI).

**Integration lead (Week 7):** **Man Mahendrabhai Patel** (CIHE240637)  
- Owns **one** merged “Week 7 + deployment draft” for the group: consistent terms (**score** vs **probability**, **spam = positive**), **no new test-set tuning**, and a **single** architecture diagram version number (e.g. `v1.3`).

---

## Purpose of this document

Week 6 produced **models and manifests**. Week 7 answers: *how would an organisation **actually use** this without breaking security, privacy, or reproducibility?*

- **Scoring path:** Load artifacts → preprocess consistently → apply τ from manifest → emit decision + optional calibrated score for logging.  
- **Security:** Refresh **threat model** (who attacks, what they gain), **abuse** of the detector (flooding, evasion), **artifact integrity** (hashes, versioning).  
- **Privacy & compliance:** SMS content in logs, retention, redaction — minimum viable policy paragraph for the report.  
- **Operations:** Runbook bullets (daily/weekly checks), escalation when **PSI** or FP rate spikes — ties to Week 6 monitoring features.  
- **Engineering credibility:** Pinned dependencies, smoke test, **SLA-style** latency table (even if “lab only”).

Everyone should re-read **`week6_manifest.json`** fields and confirm **class order** matches `LabelEncoder` from the Week 6 run.

---

## Week 7 objectives — what “done” looks like

1. **Scoring smoke test:** At least one teammate runs a **minimal** pipeline: load `week6_calibrated_lr.joblib`, score **≥ 1 000** messages (val slice or synthetic batch), verify **manifest τ** reproduces **ham/spam** decisions **bit-for-bit** vs the Week 6 notebook for that slice (or document any intentional diff).  
2. **Environment freeze:** `requirements.txt` (or export from `pip freeze`) **pinned** for the **official** scoring path; versions table in report (Python, sklearn, torch/transformers if HF path used).  
3. **Deployment diagram vNext:** Single figure: **ingest** → **normalisation** → **feature extract** → **model(s)** → **calibrated score** → **τ** → **actions** (block / quarantine / allow) → **logging** → **drift job** — roles: subscriber, scoring service, analyst, admin.  
4. **Threat model (lightweight):** STRIDE-style table **or** top **5** abuse scenarios (evasion, model theft, log exfiltration, prompt abuse if LLM path exists, denial-of-service on API).  
5. **Privacy & ethics addendum:** ½–1 page: what you log, **redaction** rules, **no** guarantee of catching novel scams, dataset bias (English, source mix).  
6. **Operational runbook (1 page):** Bullet checklist: weekly PSI review, score histogram sanity, top FP themes, when to **rollback** model version.  
7. **Abuse / robustness extension:** Beyond Week 6 table — **3** new perturbation classes (e.g. homoglyphs, zero-width chars, split URLs) with **qualitative** outcome (flip rate or “survived”).  
8. **Handoff note for Week 8:** Folder structure proposal: `figures/`, `tables/`, `appendices/` + **naming** (`week5_*`, `week6_*`, `week7_*`).

---

## Prerequisites (before claiming Week 7 “complete”)

| # | Check |
|---|--------|
| 1 | Week 6 notebook ran successfully; `week6_artifacts/` and key **PNG**s exist or are in team Drive. |
| 2 | Team agrees **one** “gold” manifest (threshold, ensemble weights, `use_distilbert`). |
| 3 | No **test-set** experiments this week — only **smoke tests** on val or **public** examples. |
| 4 | If DistilBERT was skipped in Week 6, deployment doc states **LR-only** production profile honestly. |

---

## Course rubric / brief mapping (typical Week 7 themes)

| Theme | Deliverable |
|--------|-------------|
| Deployment / integration | Diagram + scoring path prose + manifest reference. |
| Cybersecurity | Threat model, abuse cases, robustness extension. |
| Professional practice | Version pins, runbook, escalation. |
| Ethics / privacy | Logging, retention, limitations. |

---

## Suggested week timeline (indicative)

| Phase | Days | Focus |
|-------|------|--------|
| **A** | 1–2 | Manifest audit; scoring smoke test; version pin table. |
| **B** | 3–4 | Threat model + robustness extension + diagram vNext. |
| **C** | 5 | Runbook + privacy subsection; peer review of smoke test. |
| **D** | 6–7 | **Man** merges Week 7 chapter; internal deadline 24h before LMS. |

---

## Member 1 — Ankit Sharma (CIHE240064)

### Theme
**Reproducibility, scoring smoke test, latency / SLA appendix**

### Why this role matters
Markers want evidence the **export actually loads** and **numbers are repeatable**, not notebook theatre.

### Detailed tasks

**A) Smoke-test script or notebook section (Days 1–3)**  
- Load `week6_calibrated_lr.joblib`; apply same **text normalisation** assumptions as Week 6 (document if you only approximate).  
- Score a batch; compare to stored predictions **or** confusion matrix on **validation** subset.  
- Record **steps**: load time vs **score** time (exclude one-time imports if you state that clearly).

**B) Version pin appendix (Days 2–4)**  
- Table: Python, numpy, pandas, sklearn, joblib, torch, transformers (if any).  
- Note **CPU vs GPU** scoring profile.

**C) SLA-style summary (Days 4–6)**  
- Reuse Week 6 **ms/1k** numbers; add **p50/p95** if you run multiple batches (optional stretch).  
- One paragraph: what would break first at **10×** traffic (CPU, memory, HF tokenizer).

**D) Collaboration**  
- Zip or Drive link: `smoke_test.ipynb` / `.py` + **README** snippet for markers.

**E) Deliverables**  
- Smoke-test evidence (screenshot or log); version table; latency paragraph.

**F) Risks / mitigations**  
- **Pickle/joblib security:** state artifacts are **trusted team-built** only — never unpickle untrusted files.  
- **Skewed preprocessing:** if smoke test uses raw text without Week 6 cleaning, metrics will lie — align with notebook.

### Individual weekly report must include
- Commands or cell order for smoke test; version table; any blockers (OOM, path issues).

### Estimated effort
**8–12 hours**

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637) — *integration lead*

### Theme
**Threat model, adversarial / abuse lens, Week 7 chapter merge**

### Why this role matters
Security courses reward **structured** thinking about **attackers**, not only accuracy tables.

### Detailed tasks

**A) Threat modelling (Days 1–4)**  
- STRIDE rows **or** equivalent: for each, **asset** (model, logs, API), **threat**, **mitigation** (technical or process).  
- Link **FN** (missed smish) to user harm; **FP** to **OTP / 2FA** disruption.

**B) Robustness extension (Days 3–5)**  
- Design **3** perturbation types not fully covered in Week 6; report **qualitative** results (flip count on a **small** labelled set — **validation** only).

**C) Terminology enforcement (Days 5–7)**  
- Glossary: **τ**, **calibrated score**, **spam recall**, **ensemble weight** — single source of truth for Week 8.

**D) Integration duties**  
- Merge four drafts into **one** PDF section “Deployment & security operations”; chase **internal deadline**; resolve conflicts (e.g. duplicate diagrams).

**E) Deliverables**  
- Threat table; robustness subsection; merged Week 7 PDF chunk.

**F) Risks / mitigations**  
- **Scope creep** (full pen-test) — keep **course-scale**; cite **future work** for deep red-team.

### Individual weekly report must include
- Threat model artifact; list of mitigations; merge status.

### Estimated effort
**10–14 hours** (plus **2–4 hours** merge)

---

## Member 3 — Nishu Nishu (CIHE240068)

### Theme
**Analyst workflow, FP/FN operational impact, figure hygiene**

### Why this role matters
SOC teams **triage** alerts — your report should show **human-in-the-loop**.

### Detailed tasks

**A) Triage playbook (Days 2–5)**  
- Flowchart or numbered steps: alert → score → analyst checks **features** (char_len, risk_hits) → escalate / close.  
- **2** short **personas**: overloaded analyst vs careful reviewer.

**B) Operational metrics (Days 4–6)**  
- Define **KPIs**: FP per 1k messages, time-to-review, **quarantine** queue depth (conceptual — no real data required).

**C) Figure prep for Week 8 (Days 5–7)**  
- Ensure `week6_*` and new `week7_*` files follow naming; **caption drafts** in a shared doc.

**D) Deliverables**  
- 1–2 pages: triage + KPIs; figure list with paths.

**E) Risks / mitigations**  
- **Fictional numbers** — label them **illustrative** if not from real traffic.

### Individual weekly report must include
- Playbook diagram or steps; KPI definitions; figure checklist.

### Estimated effort
**8–12 hours**

---

## Member 4 — Abdul Manan (CIHE240522)

### Theme
**Architecture, privacy, compliance framing, logging design**

### Why this role matters
Enterprises ask **what you store** and **for how long** before they care about AUC.

### Detailed tasks

**A) Diagram vNext (Days 2–5)**  
- Produce or refine **one** deployment figure (tool-agnostic: Draw.io, PowerPoint, Mermaid export to PNG).  
- Annotate **trust boundaries** (handset vs carrier vs cloud).

**B) Privacy & logging (Days 3–6)**  
- Bullet policy: **minimise** raw SMS retention; hash/message IDs; **who** can access logs.  
- Reference GDPR-style principles at **high level** (legal review not expected).

**C) Runbook co-author (Days 5–7)**  
- With **Nishu**, align triage steps with **monitoring** from Week 6 (PSI, histograms).

**D) Deliverables**  
- PNG/SVG + source; ½–1 page privacy; runbook contribution.

**E) Risks / mitigations**  
- **Overclaiming compliance** — use “inspired by” / “would require legal review”.

### Individual weekly report must include
- Diagram version; privacy bullets; runbook section owned.

### Estimated effort
**8–12 hours**

---

## Shared responsibilities (all four)

| Task | Notes |
|------|--------|
| **No test peeking** | Week 7 is **operations**, not **new experiments** on test. |
| **Single manifest** | If two manifests exist, **delete** or rename the obsolete one in the group doc. |
| **Backup** | Store joblib + JSON + smoke-test notebook in **two** places (Drive + repo). |

---

## Group checklist (before Week 7 submission)

- [ ] Scoring **smoke test** documented with manifest **τ** and class order verified.  
- [ ] **requirements** / versions table updated.  
- [ ] **Deployment diagram** vNext agreed and checked into report or Drive.  
- [ ] **Threat model** + **robustness extension** in merged PDF ( **Man** ).  
- [ ] **Runbook** + **privacy** paragraphs present.  
- [ ] **Four** individual weekly reports + merged Week 7 chapter.  

---

## Plain-text export (optional)

Duplicate to `WEEK7_Team_Task_Division.txt` if the LMS requires `.txt`.

---

**Weekly report format:** [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md)  
**Prior week:** [`WEEK6_Team_Task_Division.md`](./WEEK6_Team_Task_Division.md) · **Notebooks:** [`Kaggle_Week7_DeploymentSmokeTest.ipynb`](../notebooks/kaggle/Kaggle_Week7_DeploymentSmokeTest.ipynb) · [`Kaggle_Week6_OperationalML.ipynb`](../notebooks/kaggle/Kaggle_Week6_OperationalML.ipynb) · **Regenerate:** `python3 scripts/build_kaggle_week_notebooks.py`
