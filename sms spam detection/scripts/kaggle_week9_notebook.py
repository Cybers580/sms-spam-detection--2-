"""Cells for Kaggle_Week9 — presentation outline, demo script, submission checklist."""
from __future__ import annotations

from nbformat.v4 import new_code_cell, new_markdown_cell


def week9_cells():
    cells = []

    cells.append(
        new_markdown_cell(
            r"""# Week 9 — Presentation & submission helper (Kaggle)

**Purpose:** Prepare **slides outline**, **demo script**, **Q&A bank**, and a **submission checklist**. No training.

**Outputs:** `/kaggle/working/week9_presentation_pack/` (Markdown + text templates).

**Team:** **`reports/WEEK9_Team_Task_Division.md`** — **Ankit** owns LMS upload; everyone fills speaking slots."""
        )
    )

    cells.append(new_markdown_cell("## 0) Output directory"))
    cells.append(
        new_code_cell(
            r"""from pathlib import Path
from datetime import datetime, timezone

WORK = Path("/kaggle/working")
OUT = WORK / "week9_presentation_pack"
OUT.mkdir(parents=True, exist_ok=True)
print("UTC:", datetime.now(timezone.utc).isoformat())
print("OUT:", OUT)"""
        )
    )

    cells.append(new_markdown_cell("## 1) Slide outline (edit timings)"))
    cells.append(
        new_code_cell(
            '''slides = """# Slide outline — SMS spam / smishing capstone (edit in exported .md)

| # | Slide | Speaker | Time (min) |
|---|-------|---------|------------|
| 1 | Title + team |  | 0.5 |
| 2 | Problem + why SMS security |  | 1 |
| 3 | Dataset + ethics / limitations |  | 1 |
| 4 | EDA highlight (1 figure) |  | 1 |
| 5 | Preprocessing + features |  | 1 |
| 6 | Classical models summary |  | 1.5 |
| 7 | Transformers (BERT / DistilBERT) |  | 1.5 |
| 8 | Operational ML: calibration + ensemble + τ |  | 2 |
| 9 | Deployment + monitoring (PSI) |  | 1.5 |
| 10 | Results: **one** val vs **one** test row |  | 1 |
| 11 | Demo (Kaggle / smoke test) |  | 2 |
| 12 | Conclusion + Q&A |  | 1 |

**Total target:** 12–15 min (adjust to rubric).
"""
path = OUT / "week9_slide_outline.md"
path.write_text(slides, encoding="utf-8")
print("Wrote", path)
print(slides)'''
        )
    )

    cells.append(new_markdown_cell("## 2) Demo script (read aloud while screen recording)"))
    cells.append(
        new_code_cell(
            '''demo = """# Demo script — 2–5 minutes

1. **Context:** "We fine-tuned classical and transformer models on the Kaggle SMS dataset."
2. **Show:** Kaggle **Add data** → tinu10kumar/sms-spam-dataset.
3. **Show:** Open Kaggle_Week6_OperationalML.ipynb OR Kaggle_Week7_DeploymentSmokeTest — **Run** scoring on 3 example strings (one ham, one spam, one edge).
4. **Say:** "Threshold τ comes from validation Fβ; test metrics appear once in the report."
5. **Show:** week6_manifest.json fields: τ, class order, ensemble weights.
6. **Close:** "Limitations: English-only lab setting; real carriers need policy + human review."

**Backup:** pre-record .mp4 if live Wi-Fi is risky.
"""
path = OUT / "week9_demo_script.md"
path.write_text(demo, encoding="utf-8")
print("Wrote", path)'''
        )
    )

    cells.append(new_markdown_cell("## 3) Q&A bank (add short answers)"))
    cells.append(
        new_code_cell(
            r"""qa = [
    "Why not use only an LLM for classification?",
    "How did you avoid leakage between train/val/test?",
    "What does calibration change for SOC dashboards?",
    "Why is spam recall often prioritised over accuracy?",
    "What would flip your decision at threshold τ?",
    "How does PSI on char_len relate to real drift?",
    "What adversarial SMS tricks did you test?",
    "What is the cost of false positives (legit SMS blocked)?",
    "How would you deploy this in a carrier environment (high level)?",
    "What is the main limitation of the Kaggle dataset?",
]
qa_md = "# Q&A bank\n\n" + "\n".join(f"{i+1}. {q}\n   - *Answer:* \n" for i, q in enumerate(qa))
path = OUT / "week9_qa_bank.md"
path.write_text(qa_md, encoding="utf-8")
print("Wrote", path)
print(qa_md[:1200], "…")"""
        )
    )

    cells.append(new_markdown_cell("## 4) Submission checklist (LMS)"))
    cells.append(
        new_code_cell(
            '''chk = """# Week 9 — submission checklist (tick in team chat)

- [ ] Final group PDF uploaded (correct filename).
- [ ] Slides / poster uploaded.
- [ ] Demo video link or file attached (if required).
- [ ] Individual reflections / peer eval (each member).
- [ ] All Kaggle outputs downloaded: week6_artifacts, outputs/figures, week8_report_pack, week9_presentation_pack.
- [ ] Receipt screenshot saved after LMS submit.
"""
(OUT / "week9_submission_checklist.md").write_text(chk, encoding="utf-8")
print(chk)'''
        )
    )

    cells.append(
        new_markdown_cell(
            r"""## 5) Done

Zip **`week9_presentation_pack/`** with your final slide deck offline. **Good luck with the presentation.**"""
        )
    )

    return cells
