# Week 9 — Team task division (in depth)

**Project:** SMS spam / smishing detection — **final submission, presentation, demo, retrospective**  
**Team size:** 4 members  
**Primary artifacts:** **Final** PDF (from Week 8 **v1.1+**), **slides** (or poster), **demo** (2–5 minute screen recording or live script), **submission pack** per LMS (zip naming, cover sheet, individual reflection if required).

**Kaggle helper (no training):** [`notebooks/kaggle/Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb) — exports slide outline, demo script, Q&A bank, and submission checklist under `/kaggle/working/week9_presentation_pack/`.

**Builds on:** [`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md) (master technical report).

**Integration lead (Week 9):** **Ankit Sharma** (CIHE240064)  
- Owns **LMS upload checklist**, **file manifest** (what goes in the zip), **deadline clock**, and **post-submission** confirmation screenshot; ensures **course naming rules** are met exactly.

---

## Scope split: Week 8 vs Week 9 (repo + capstone work)

Week 9 **consumes** the Week 8 PDF; it does **not** replace full report writing.

| Already done in **Week 8** ([`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md)) | **Week 9** focus (this doc) |
|---------------------------------------------------------------------------------------------|-----------------------------|
| Full report PDF (v1.1), master metrics table, methods/results prose, reproducibility appendix | **Short deck** + **demo** that **match** the PDF (no new headline numbers) |
| **Kaggle:** [`Kaggle_Week8_ReportPack.ipynb`](../notebooks/kaggle/Kaggle_Week8_ReportPack.ipynb) — inventory & templates for the PDF | **Kaggle:** [`Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb) — exports for **slides**, **demo script**, **Q&A**, **submission checklist** → `week9_presentation_pack/` |
| `scripts/kaggle_week8_notebook.py` | `scripts/kaggle_week9_notebook.py` |
| Figure captions and cross-refs in the report | Pick **1–2** report figures for slides; simplify labels for screen readability |
| Integration lead: **Nishu** (merge PDF) | Integration lead: **Ankit** (LMS pack + upload proof) |

**Hard rule:** no new experiments or test-set tuning in Week 9; if the PDF changes, it should be **typo-level** only after team sign-off.

**Week 7** (deployment narrative + smoke test) is prerequisite context for slides but is **not** repeated here — see [`WEEK7_Team_Task_Division.md`](./WEEK7_Team_Task_Division.md).

---

## Purpose of this document

Week 9 is **not** for new experiments. It is for **shipping** the capstone **cleanly**:

- **Submission hygiene:** correct filenames, all mandatory attachments, **individual** vs **group** uploads.  
- **Presentation:** tell a **story** (problem → what you built → one result → limitation → demo), not read the appendix aloud.  
- **Demo:** show **one** credible path — e.g. Kaggle notebook **Run All** excerpt, or **smoke-test** scoring a few SMS — **pre-recorded** backup if live risk is high.  
- **Closure:** short **retrospective** (what worked, what you’d redo) — often required for participation marks.

---

## Week 9 technical verification plan (API-first, evidence-based)

Week 9 should be judged on **technical correctness**: RBAC works, admin can manage users and production model, researchers can upload data and run experiments, normal users can check SMS and view history, and explainability uses **OpenAI** (not Gemini) with a clear fallback if keys are missing.

**Hard rule:** do not generate new headline metrics in Week 9. Show that the system works and the artifacts match the Week 8 report.

### A) Environment + readiness checks (everyone understands these)

- **Server health**
  - Call `GET /api/health` and capture the JSON screenshot (shows `roles`, and whether the model is loaded).
- **OpenAI explainability readiness**
  - Use `GET /api/me/ai-status` (after login) or admin dashboard security widget to show `explanations_ready` / `chat_ready`.
  - In slides/demo: explain that OpenAI produces **rationale text**, not ground truth; if not configured, the system returns a safe local fallback explanation.

### B) RBAC proof (must be shown once, clearly)

Demonstrate at least one denied request:
- Attempt to access an **admin** endpoint with a **user** token → expect `403 Insufficient permissions`.
- Attempt to login as an unapproved researcher/user → expect `403 Account pending admin approval`.

### C) Admin proof set (admin account)

Capture evidence for:
- **Dashboard metrics**: `GET /api/admin/dashboard` (widgets + trends + security info).
- **User management**: `GET /api/admin/users`, then one `PATCH /api/admin/users/{id}` approving a pending account (screenshot before/after).
- **System config**: `GET /api/admin/system-config` (active model paths + `enforce_2fa` flag).
- **Production model activation**: `POST /api/admin/production-model` with a completed experiment id (or show current active experiment in dashboard).
- **Audit log**: `GET /api/admin/audit-log` after making at least one sensitive action (e.g., approve user or activate model).

### D) Researcher proof set (researcher account)

Capture evidence for:
- **Dataset upload**: `POST /api/researcher/datasets` (CSV) and show dataset id.
- **Dataset profile**: `GET /api/researcher/datasets/{ds_id}/profile` (duplicates + label distribution).
- **Run 1 experiment**: `POST /api/researcher/experiments/train-lr` (fast, CPU-friendly).
- **Evaluation bundle**: `GET /api/researcher/experiments/{exp_id}/evaluation` (confusion matrix + classification report fields).
- **Insights**: `GET /api/researcher/experiments/{exp_id}/insights` (top spam terms + FP/FN samples).
- **Submit candidate**: `PATCH /api/researcher/experiments/{exp_id}/deployment` set `is_candidate=true` and `submitted_for_review=true` with a `version_tag`.

### E) Normal-user proof set (user account)

Capture evidence for:
- **Check SMS**: `POST /api/me/check-sms` for two messages:
  - clearly spammy (contains URL/urgency), and
  - borderline/legitimate (neutral service message).
  Show: label, risk bucket, highlighted suspicious phrases, recommended actions, and OpenAI explanation source (`openai` vs fallback).
- **History**: `GET /api/me/history` showing those checks are stored with timestamps and summary fields.

### F) Demo runbook (≤ 5 minutes, deterministic)

Order the demo exactly like this:
1. `GET /api/health` (prove model ready).  
2. Admin: dashboard → approve a pending account → show audit log entry exists.  
3. Researcher: show dataset profile → show one experiment evaluation bundle.  
4. Normal user: run two `check-sms` examples → show one history entry.  
5. Close: show OpenAI readiness (or fallback) and limitations.

### G) What slides should contain (technical evidence, not marketing)

Slides are “screenshots of proof,” not generic story:
- 1 slide: architecture (frontend + API + DB + scorer + OpenAI explainability).  
- 1 slide: RBAC proof (403 screenshot + approval gating screenshot).  
- 1–2 slides: evaluation evidence (confusion matrix + report snippet).  
- 1 slide: end-user evidence (highlighted phrases + recommended actions).  
- 1 slide: admin monitoring evidence (widgets + audit log).  
- 1 slide: limitations + ethics (dataset scope, false positives harm, AI rationale caveats).

---

## Week 9 objectives — what “done” looks like

1. **Final PDF locked:** Week 8 PDF **frozen** after typo pass only; version label e.g. `Final_2026-03-28.pdf` per course rule.  
2. **Slide deck:** 8–15 slides (or poster PDF); **one** clear **takeaway** on slide 2; **no** wall of metrics.  
3. **Demo artifact:** ≤ 5 min video **or** live demo script with **timestamps**; shows **dataset attach** or **artifact load** + **one** prediction explanation.  
4. **Submission pack complete:** Group report + slides + demo link/file + **individual** reflections if required.  
5. **Dry run:** Full **presentation rehearsal** ≥ once with **Q&A** list (≥ 10 questions).  
6. **Backup:** Copy to **two** locations (Drive + local) **before** LMS deadline hour.  
7. **Confirmation:** Screenshot or email receipt of successful upload stored in team folder.  
8. **Retrospective:** ½ page per person or 1 group paragraph — submitted if rubric asks.

---

## Prerequisites (before claiming Week 9 “complete”)

| # | Check |
|---|--------|
| 1 | Week 8 **PDF v1.1** approved by all four (explicit message in chat). |
| 2 | Course **rubric** re-read: word limits, file types, **late** policy. |
| 3 | **Kaggle** notebooks runnable **or** honest “CPU-only” demo path documented. |
| 4 | **Plagiarism / GenAI** declaration signed if required. |

---

## Course rubric / brief mapping (typical Week 9 expectations)

| Theme | Deliverable |
|--------|-------------|
| Oral / visual communication | Slides, pacing, clarity. |
| Technical accuracy | Demo matches report claims. |
| Teamwork | Balanced speaking roles; integration lead visible. |
| Completeness | All LMS fields filled; no missing attachments. |

---

## Suggested week timeline (indicative)

| Phase | Days | Focus |
|-------|------|--------|
| **A** | 1–2 | Slide outline; divide speaking slots; draft demo. |
| **B** | 3–4 | Rehearsal 1 + Q&A list; record demo backup. |
| **C** | 5 | Final slide polish; compress video; accessibility check (font size). |
| **D** | 6–7 | **Ankit** submission pack + upload; final rehearsal. |

---

## Member 1 — Ankit Sharma (CIHE240064) — *integration lead*

### Theme
**Technical demo runbook + submission pack integrity**

### Why this role matters
A perfect report that misses the **Cover_Sheet.pdf** still fails administratively.

### Detailed tasks

**A) LMS / admin checklist (Days 1–3)**  
- List every **required** upload with **exact** filename; tick as completed.  
- Confirm **group leader** account vs member accounts.

**B) Build the Week 9 “evidence pack” (Days 2–5)**  
- Capture screenshots (or short clips) of:
  - `GET /api/health` output  
  - Admin `GET /api/admin/dashboard` widgets and `GET /api/admin/audit-log` after an admin action  
  - One researcher experiment evaluation bundle (`/api/researcher/experiments/{id}/evaluation`)  
  - One end-user check result + history entry (`/api/me/check-sms`, `/api/me/history`)  
- Maintain a one-page “evidence index” mapping each screenshot to the platform requirement it proves.

**C) OpenAI explainability verification (Days 2–5)**  
- Capture `GET /api/me/ai-status` (or the admin dashboard security widget) showing `explanations_ready` / `chat_ready`.  
- Record whether explanation source is `openai` or fallback in the demo; ensure the talk track states: “AI explanations are rationales; not ground truth.”

**D) Submission execution (Days 6–7)**  
- Upload **early** buffer (e.g. 6h before deadline); store **receipt**.  
- Notify team **“submitted”** with screenshot.

**E) Deliverables**  
- LMS checklist + file manifest  
- Evidence index (screenshots list)  
- Demo recording (or live demo script with timestamps)  
- Receipt screenshot

**F) Risks / mitigations**  
- **LMS downtime** — submit at **T-12h** if policy allows.  
- **Zip too large** — compress video or use link.

### Individual weekly report must include
- Submission checklist; demo link; confirmation evidence.

### Estimated effort
**8–12 hours** (plus **2–3 hours** coordination)

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637)

### Theme
**Researcher workflow proof: experiments + evaluation evidence**

### Why this role matters
Instructors often drill into **calibration**, **split leakage**, and **why not LLM-only**.

### Detailed tasks

**A) Researcher proof set (Days 1–4)**  
- Produce evidence screenshots for:
  - dataset upload + profile (`/api/researcher/datasets`, `/profile`)  
  - training run (`/api/researcher/experiments/train-lr`) and experiment list (`/api/researcher/experiments`)  
  - evaluation bundle (`/api/researcher/experiments/{id}/evaluation`) including confusion matrix + classification report fields  
  - insights (`/api/researcher/experiments/{id}/insights`) including FP/FN samples  
- Provide one “metrics interpretation” paragraph (accuracy vs precision/recall/F1 for spam) for the presenter notes.

**B) Q&A prep (Days 3–7)**  
- Maintain shared doc: **10–15** technical questions with 2–3 sentence answers:
  - train/val/test discipline and leakage prevention  
  - calibration and threshold choice  
  - why LR vs DistilBERT trade-offs  
  - confusion matrix interpretation and FP/FN consequences  
- Lead **technical** portion of rehearsal Q&A.

**C) Deliverables**  
- Researcher evidence screenshots + 1-page presenter notes for metrics/evaluation  
- Q&A doc contribution

**D) Risks / mitigations**  
- **Overrunning time** — practise with **timer**; cut optional slides first.

### Individual weekly report must include
- Slide range owned (e.g. slides 4–7); Q&A entries authored.

### Estimated effort
**8–12 hours**

---

## Member 3 — Nishu Nishu (CIHE240068)

### Theme
**End-user workflow proof: check → explanation → highlight → history**

### Why this role matters
**Confusion matrices** and **ROC** only help if the audience **reads** them.

### Detailed tasks

**A) End-user proof set (Days 1–4)**  
- Produce evidence screenshots for:
  - end-user SMS check UI (or API response) showing: label, risk bucket, confidence percent, highlighted suspicious phrases, recommended actions  
  - explanation source field (`openai` vs fallback) in the returned payload  
  - history list showing the stored checks (`/api/me/history`)  
- Prepare two demo SMS texts (spammy + borderline) that are safe to show publicly (no real phone numbers).

**B) Evidence-based “UX slide” (Days 2–5)**  
- Build 1–2 slides that are *screenshots of evidence* (not generic UI mockups):
  - “User check result” screenshot with highlighted phrases + actions  
  - “History card” screenshot with a short explanation snippet  

**C) Rehearsal coaching (Days 5–7)**  
- Time each speaker; note **transitions** (“Next, Abdul will cover …”).

**D) Deliverables**  
- Styled deck (or poster); speaker timing sheet.

**E) Risks / mitigations**  
- **Busy slides** — max **6** bullets per slide; rest in speaker notes.

### Individual weekly report must include
- Deck file version; timing notes from rehearsal.

### Estimated effort
**8–14 hours**

---

## Member 4 — Abdul Manan (CIHE240522)

### Theme
**Admin + security proof: RBAC, approvals, monitoring, audit**

### Why this role matters
**Bookends** set tone: **why SMS security matters** and **what you did not** solve.

### Detailed tasks

**A) RBAC denial proof (Days 1–3)**  
- Capture at least one forbidden request (`403 Insufficient permissions`) by calling an admin endpoint using a non-admin token.  
- Capture the “pending approval” login denial (`403 Account pending admin approval`) before admin approval, then the successful login after approval.

**B) Admin monitoring proof (Days 2–5)**  
- Produce evidence screenshots for:
  - `GET /api/admin/dashboard` widgets and security block  
  - `GET /api/admin/audit-log` showing an entry for a sensitive action (approve user / activate model / system config update)  
  - `GET /api/admin/system-config` showing active model paths + `enforce_2fa` flag  

**C) Admin action proof (Days 2–5)**  
- Capture before/after screenshots for approving a user (`PATCH /api/admin/users/{id}`) and show the audit entry appears afterward.  

**C) Live demo narrator (optional) (Days 5–7)**  
- If live demo: **script** with fallback lines if Wi-Fi fails (“we’ll show the recorded backup”).

**D) Deliverables**  
- Opening + closing slides; demo script if applicable.

**E) Risks / mitigations**  
- **Alarmist claims** — soften to “in a **lab** setting we observed …”.

### Individual weekly report must include
- RBAC denial evidence; admin monitoring screenshots list; short ethics/limitations paragraph; demo script path.

### Estimated effort
**8–12 hours**

---

## Shared responsibilities (all four)

| Task | Notes |
|------|--------|
| **Rehearsal** | Full run **≥ 1×**; optional **dress rehearsal** with timer. |
| **Equity** | Everyone speaks **≥ 1 minute** unless course specifies otherwise. |
| **Honesty** | Demo shows **real** notebook output — **no** fabricated metrics. |
| **Retrospective** | Submit per **rubric**; keep tone **constructive**. |

---

## Group checklist (before final deadline)

- [ ] **PDF** final uploaded (group).  
- [ ] **Slides** / poster uploaded.  
- [ ] **Demo** file or link works **incognito** / on a second device.  
- [ ] **Individual** components (reflection, peer eval) each done.  
- [ ] **Receipt** saved; **Ankit** confirmed in team chat.  
- [ ] **Backup** zip stored offline.  

---

## Plain-text export (optional)

Duplicate to `WEEK9_Team_Task_Division.txt` if needed.

---

**Weekly report format:** [`Weekly_Progress_Report_Format.md`](./Weekly_Progress_Report_Format.md)  
**Prior week:** [`WEEK8_Team_Task_Division.md`](./WEEK8_Team_Task_Division.md)  
**Report artifact:** final PDF from Week 8 · **Notebook:** [`Kaggle_Week9_Presentation.ipynb`](../notebooks/kaggle/Kaggle_Week9_Presentation.ipynb) · **Kaggle index:** [`KAGGLE.md`](../KAGGLE.md) · **Regenerate:** `python3 scripts/build_kaggle_week_notebooks.py`
