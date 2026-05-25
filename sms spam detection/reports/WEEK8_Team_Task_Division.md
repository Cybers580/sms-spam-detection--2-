# Week 8 — Team task division (in depth)

**Project:** SMS spam / smishing detection — **final technical report, consolidation, reproducibility package**  
**Team size:** 4 members  
**Primary artifact:** **One** master technical report (PDF or course template) covering Weeks **2–7** narrative, plus a **reproducibility appendix**. Source materials: all Kaggle notebooks (`Kaggle_Week1_Setup` … `Kaggle_Week9_Presentation`), team weekly reports, figures under `outputs/figures/` or `/kaggle/working/outputs/figures/`.

**Kaggle helper (no training):** [`notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb) — figure inventory CSV, metrics table template, env JSON, reproducibility stub.

**Builds on:** [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md) (deployment + SecOps draft).

**Integration lead (Week 8):** **Nishu Nishu** (CIHE240068)  
- Owns **document structure**, **figure/table numbering**, **cross-references**, and **final PDF assembly**; resolves **duplicate** sections from earlier weeks.

---

## Scope split: Week 8 vs Week 9 (repo + capstone work)

Use this boundary so **writing** (Week 8) and **shipping / presenting** (Week 9) stay separate.

| Belongs in **Week 8** (this doc) | Belongs in **Week 9** ([`WEEK9_Team_Task_Division.md`](./WEEK9_Team_Task_Division.md)) |
|----------------------------------|----------------------------------------------------------------------------------------|
| **Master technical PDF** — outline through limitations; merged chapters; bibliography | **Slides / poster** — distilled story, speaker splits, design |
| **Kaggle:** [`Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb) → figure inventory, metrics table template, env/repro stubs under `week8_report_pack/` | **Kaggle:** [`Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb) → slide outline, demo script, Q&A bank, LMS checklist under `week9_presentation_pack/` |
| **Source:** `scripts/kaggle_week8_notebook.py` (regenerate via `python3 scripts/build_kaggle_week_notebooks.py`) | **Source:** `scripts/kaggle_week9_notebook.py` (same build command) |
| **Peer review** of written sections; metric glossary; caption pass | **Rehearsal**, timed run, recorded demo backup, **LMS zip** + receipt |
| **Exit:** PDF **v1.1** frozen for content (numbers locked) | **Entry:** assumes Week 8 PDF approved; **typos only** if last-minute |

**Week 7** stays separate: deployment smoke test and scoring handoff — [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md), notebook `Kaggle_Week7_DeploymentSmokeTest.ipynb`.

---

## Purpose of this document

Week 8 turns **scattered weekly outputs** into a **coherent capstone document** that a marker can follow **without opening twelve files**:

- **Single narrative arc:** problem → data → EDA → preprocessing → models → transformers / LLM → operational ML → deployment/security.  
- **No contradictions:** one split definition, one **positive class** definition, one **test-set** policy story.  
- **Reproducibility:** enough detail to **approximate** your results (seeds, key hyperparameters, Kaggle **Add data** slug).  
- **Polish:** captions, consistent notation, bibliography style per course rule.

---

## How this maps to the full platform specification

Use this as a checklist to make sure the **admin / researcher / normal user** features you already implemented (with **OpenAI explanations** instead of Gemini) are properly written up in the Week 8 report.

- **Admin role (platform control & security)**  
  - Approving / disapproving users, role changes, disabling accounts → describe `users` table + `role`, `is_approved`, `is_active`, and the **admin dashboard** APIs (`/api/admin/users`, `/api/admin/dashboard`, `/api/admin/system-config`).  
  - Active production model selection → explain how **experiments**, `artifact_dir`, and **SystemConfig** (`active_joblib_path`, `active_manifest_path`, `active_hf_dir`) connect to the **scoring service**.  
  - Security monitoring → document **login-attempt logging**, **audit log**, and **OpenAI usage counters** as part of SecOps.  
  - 2FA enforcement flag → in the security chapter, state how `enforce_2fa` is represented and what would be needed to plug in real 2FA (even if not wired).

- **Researcher role (experimentation & insights)**  
  - Dataset upload and profiling → link Week 2 EDA and Week 3 preprocessing to the **researcher dataset endpoints** and the `datasets` table.  
  - Model training and comparison → describe the **Logistic Regression** and **DistilBERT** experiment flows, metrics saved in `experiments.metrics_json`, and how researchers view **accuracy, precision, recall, F1, ROC-AUC, misclassification rate, confusion matrix**, and **false positives / negatives**.  
  - Candidate / deployment metadata → capture how researchers flag experiments as **candidates**, add notes and version tags, and submit to admin for review (deployment JSON).  
  - Explainability for difficult cases → describe researcher-only explanation tools (token highlights; OpenAI-based interpretation for misclassified samples).

- **Normal user role (SMS checker & history)**  
  - Single-message check flow → text box → `/api/me/check-sms` → scoring bundle → OpenAI/plain-language explanation generator → risk-level and advice on the member dashboard.  
  - Multi-level explanations → **simple user mode** vs **technical researcher/admin view**, and how the backend decides which payload to return.  
  - History view → `sms_check_history` table and the **history** endpoint: what gets stored, how risk and advice summaries are presented.

- **Security & privacy requirements (cross-cutting)**  
  - Password hashing and JWT auth → explain how passwords are hashed, how tokens carry `uid` and `role`, and how **role-based access control (RBAC)** is enforced at the API layer.  
  - Logging and audit → put **login attempts, audit events, OpenAI call counts** into the operational / security chapter, not scattered notes.  
  - Data protection → briefly describe where user, model metadata, and SMS history are stored (DB tables) and what is **not** stored (e.g. full model weights inside the DB).

Each **member section below** should explicitly reference which of these platform responsibilities they cover in the report (e.g. “Admin dashboard & security monitoring”, “Researcher experiment workflow”, “Normal-user SMS checker & explainability UI”).

---

## Week 8 in-depth division (platform components -> report sections)

Use this as a **coverage checklist** for your Week 8 PDF. It should read like you “walked through the product” from an admin → researcher → normal user, while keeping the story honest (OpenAI explanations are *not* truth; they are generated rationales).

Note: You implemented the system with **OpenAI** in place of **Gemini**—do not mention Gemini in the Week 8 report.

| Platform component | What to write in Week 8 (specific) | Primary owner |
|---|---|---|
| Login + RBAC | Explain email/password login, JWT claims (`uid`, `role`), and RBAC enforcement; mention researcher accounts require admin approval before login is allowed. | Abdul + Nishu |
| Admin user management | Describe approve/disapprove, deactivate, and delete behavior; connect it to `users.is_approved` and `users.is_active`; mention audit logs written for sensitive admin actions. | Abdul |
| Admin production model | Explain how an admin activates a production scorer by setting `SystemConfig.active_joblib_path`, `active_manifest_path`, and `active_hf_dir`; connect that change to runtime scoring endpoints. | Abdul + Nishu |
| Admin monitoring + security | Document: total SMS checks, spam-rate trend, failed logins, recent audit log entries, and OpenAI usage counters; link back to admin dashboard widgets. | Abdul + Nishu |
| Security cross-cutting | Include password hashing approach, audit logging, and the “2FA enforcement flag” design (`SystemConfig.enforce_2fa` and admin-configurable setting). If full 2FA wiring is not present, be explicit and frame it as “designed for enforcement”. | Abdul |
| Researcher dataset management | Describe uploading a CSV, validating `text` and `target` columns, preview/clean preview, and dataset profile outputs; reference how those flow into `datasets` records. | Man + Nishu |
| Researcher training & evaluation | Describe training endpoints (LR + DistilBERT), train/val/test split policy, and how metrics are stored in `experiments.metrics_json`; include which metrics matter most for spam detection. | Man |
| Confusion matrix + error analysis | Explain how you inspect false positives/false negatives (misclassification rate + sample lists) and why it matters for practical spam filtering. | Man |
| Researcher misclassification explainability | Document transformer token highlights (where available) and researcher-side “interpret difficult case” explanations using OpenAI; clarify this is to support error analysis. | Man |
| Researcher candidate + versioning | Describe how researchers mark experiments as candidates and submit for admin review using deployment metadata (`is_candidate`, `submitted_for_review`, `version_tag`, notes). | Man + Nishu |
| Normal-user SMS checking | Describe the user UX: paste SMS, choose language, click classify; connect `/api/me/check-sms` → scoring → OpenAI-generated plain explanation → confidence/risk badge → recommended actions. | Nishu |
| Normal-user history | Describe the history endpoint: what gets stored in `sms_check_history` (prediction/risk/explanation summaries) and how the history cards summarize it safely. | Nishu + Abdul |

---

## Week 8 objectives — what “done” looks like

1. **Master outline locked:** IMRaD-style **or** course-provided headings — **owner per section** in a one-page table.  
2. **Executive summary:** ≤ 1 page: problem, method, **best** operating model, **key metric** on **test** (stated once), limitations.  
3. **Consolidated results:** One **master table** (classical + transformer + operational row: calibrated LR, ensemble if used) with **validation** and **single** **test** block clearly separated.  
4. **Figures:** Every plot referenced in text has a **numbered caption**; no orphan images; file names listed in appendix.  
5. **Hyperparameter appendix:** BERT/DistilBERT: LR, epochs, batch, max length; classical: key knobs; Week 6: **τ**, **β**, calibration method, ensemble weights.  
6. **Limitations & future work:** ≥ ½ page: data bias, small test set uncertainty, evasion, **no** production claim.  
7. **Reproducibility checklist:** Dataset slug, notebook run order, `USE_DISTILBERT` flag, hardware note.  
8. **Internal review:** **Two** teammates swap sections and complete a **peer review form** (typos, metric inconsistencies).

---

## Prerequisites (before claiming Week 8 “complete”)

| # | Check |
|---|--------|
| 1 | Week 7 merged chapter available (deployment, threat model, runbook). |
| 2 | All **final** test numbers **already agreed** in Week 6 — Week 8 **does not** re-tune on test. |
| 3 | Course **template** (if any) downloaded; citation style agreed (APA/IEEE). |
| 4 | Shared Drive folder: **final** `.png` / `.pdf` figures only (no `figure_v2_old.png`). |

---

## Course rubric / brief mapping (typical Week 8 expectations)

| Theme | Deliverable |
|--------|-------------|
| Communication | Clear structure, executive summary, captions. |
| Methodology | Traceable pipeline from raw SMS to decision. |
| Results | Honest metrics; val vs test discipline explained. |
| Critical thinking | Limitations, bias, security discussion. |
| Referencing | Consistent bibliography; datasets & libraries cited. |

---

## Suggested week timeline (indicative)

| Phase | Days | Focus |
|-------|------|--------|
| **A** | 1–2 | Outline + assign sections; merge **intro** + **related work**. |
| **B** | 3–4 | Methods + experiments + results consolidation; master table. |
| **C** | 5 | Figures, captions, appendix; limitations polish. |
| **D** | 6–7 | Full read-through; **Nishu** export PDF v1.0 → v1.1 after fixes. |

---

## Member 1 — Ankit Sharma (CIHE240064)

### Theme
**Reproducibility appendix, environment, bibliography & tooling**

### Why this role matters
Markers often ask: *could I rerun this?* Your appendix is the answer.

### Detailed tasks

**A) Reproducibility section (Days 1–4)**  
- Numbered checklist: Kaggle dataset, notebooks in order, flags, seeds, approximate **runtime**.  
- **Hardware** table: GPU model or CPU; RAM if known.

**B) Bibliography & citations (Days 2–5)**  
- Ensure **sklearn**, **Hugging Face**, **dataset** authors, and **2+** academic/industry sources are cited.  
- Run through **reference manager** or manual consistency pass.

**C) Final env snapshot (Days 5–7)**  
- Match Week 7 pins; note any **last-minute** doc-only changes (no silent package upgrades).

**D) Deliverables**  
- Reproducibility 1–2 pages; bibliography draft; env table.

**E) Risks / mitigations**  
- **Bit-identical DL** impossible — phrase “within expected variance.”

### Individual weekly report must include
- Checklist text; citation list; peer review notes given to **Nishu**.

### Estimated effort
**10–14 hours**

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)

### Theme
**Methods rigour, statistics & limitations, calibration/ensemble exposition**

### Why this role matters
Week 8 is where **shallow** method sections get exposed — you tie theory to **what the team actually ran**.

### Detailed tasks

**A) Methods consolidation (Days 1–4)**  
- Single **preprocessing** subsection (Week 3–4 + Week 5 text cleaning).  
- **Calibration / ensemble / threshold** subsection referencing Week 6 **without** re-deriving ten pages.

**B) Limitations & uncertainty (Days 3–6)**  
- Test set **size** → wide CIs intuition; **no** claim of statistical significance unless you truly ran proper tests.  
- **Leakage** checklist: confirm no test peeking narrative.

**C) Future work (Days 5–7)**  
- 5–8 bullets: larger multilingual data, active learning, federated learning, stronger adversarial eval.

**D) Deliverables**  
- Methods + limitations + future work draft (3–6 pages total, course-dependent); final merged text to **Nishu** **48h** before deadline.

**E) Risks / mitigations**  
- **Jargon** — add one **plain English** sentence per heavy paragraph for markers outside security.

### Individual weekly report must include
- Section drafts; limitation list; review of **Nishu**’s PDF for metric typos.

### Estimated effort
**12–16 hours**

---

## Member 3 — Nishu Nishu (CIHE240068) — *integration lead*

### Theme
**Report architecture, figures, final PDF merge, consistency QA**

### Why this role matters
A **messy** PDF caps your grade regardless of model quality.

### Detailed tasks

**A) Template & styles (Days 1–2)**  
- Course font/spacing; heading levels; **Figure 1**, **Table 1** globally consistent.

**B) Results chapter (Days 2–5)**  
- Own **master metrics table** + **error analysis** merge (Week 5–6 samples).  
- Ensure **validation** sections precede **test** sections everywhere.

**C) Figure pass (Days 4–6)**  
- Resolution ≥ 150 dpi where required; readable axis labels; **colour-blind** safe palettes where possible.

**D) Integration duties (Days 5–7)**  
- Combine all sections; generate **TOC**; run **spell-check**; **v1.0 → v1.1** after team comments.  
- **File naming:** `Group_Report_Final.pdf` per course rule.

**E) Deliverables**  
- PDF **v1.1**; change log; figure inventory spreadsheet.

**F) Risks / mitigations**  
- **Last-minute merges** — freeze content **24h** before deadline except typos.

### Individual weekly report must include
- PDF version history; open issues list; delegation log.

### Estimated effort
**12–18 hours** (plus **3–5 hours** coordination)

---

## Member 4 — Abdul Manan (CIHE240522)

### Theme
**Introduction, security storyline, abstract, readability pass**

### Why this role matters
First and last pages frame **everything**.

### Detailed tasks

**A) Abstract & introduction (Days 1–4)**  
- **Abstract:** problem, approach, headline result, one limitation.  
- **Introduction:** smishing **motivation**, contributions list mapped to report sections.

**B) Security / deployment chapter integration (Days 3–6)**  
- Merge Week 6–7 material into **one** chapter: monitoring, robustness, threat model, privacy.

**C) Readability / story edit (Days 5–7)**  
- Cut **duplicate** ROC explanations; ensure **acronyms** defined once.

**D) Deliverables**  
- Abstract + intro + integrated SecOps chapter draft; final text to **Nishu** by agreed internal deadline.

**E) Risks / mitigations**  
- **Overlong intro** — cap at course page guidance; move detail to appendix.

### Individual weekly report must include
- Word counts per section; list of cuts made for clarity.

### Estimated effort
**10–14 hours**

---

## Shared responsibilities (all four)

| Task | Notes |
|------|--------|
| **Peer review** | Swap sections: metric table vs deployment diagram vs abstract. |
| **Metric glossary** | Paste into appendix: **spam = positive = 1** after encoding — **verify**. |
| **Plagiarism / AI use** | Follow **course policy**; keep **prompt logs** if required. |

---

## Group checklist (before Week 8 submission)

- [ ] **Executive summary** and **abstract** align on numbers.  
- [ ] **Val vs test** clearly separated; test mentioned **once** for final scores.  
- [ ] **All figures** cited; **no** broken cross-refs.  
- [ ] **Bibliography** complete and style-uniform.  
- [ ] **Reproducibility** checklist included.  
- [ ] **Peer review** completed by ≥ 2 members.  
- [ ] **Nishu** uploaded **PDF v1.1** to LMS/Drive per course rule.  

---

## Plain-text export (optional)

Duplicate to `WEEK8_Team_Task_Division.txt` if needed.

---

**Weekly report format:** [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md)  
**Prior week:** [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md) · **Notebook:** [`Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb) · **Regenerate:** `python3 scripts/build_kaggle_week_notebooks.py`
