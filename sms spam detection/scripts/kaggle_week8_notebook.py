"""Cells for Kaggle_Week8 — report pack: figure inventory, metrics template, reproducibility snippet."""
from __future__ import annotations

from nbformat.v4 import new_code_cell, new_markdown_cell


def week8_cells():
    cells = []

    cells.append(
        new_markdown_cell(
            r"""# Week 8 — Final report pack (Kaggle)

**Purpose:** **No new model training.** Collect artifacts under `/kaggle/working/` for the **master PDF**: figure inventory, **master metrics table** template, reproducibility text, and a **consistency** checklist.

**Inputs (typical):**
- `outputs/figures/*.png` from Weeks 2–7 notebooks  
- `week6_artifacts/week6_manifest.json` (optional)  
- This notebook writes **`week8_report_pack/`** with JSON/CSV/Markdown helpers.

**Team:** align with **`reports/WEEK8_Team_Task_Division.md`** — **Nishu** usually owns PDF merge off-Kaggle; this notebook is the **Kaggle-side** inventory pass."""
        )
    )

    cells.append(new_markdown_cell("## 0) Paths"))
    cells.append(
        new_code_cell(
            r"""from __future__ import annotations

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

WORK = Path("/kaggle/working")
FIG = WORK / "outputs" / "figures"
ART6 = WORK / "week6_artifacts"
OUT = WORK / "week8_report_pack"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

print("WORK:", WORK)
print("UTC:", datetime.now(timezone.utc).isoformat())"""
        )
    )

    cells.append(new_markdown_cell("## 1) Environment snapshot (paste into appendix)"))
    cells.append(
        new_code_cell(
            r"""def pkg_ver(name):
    try:
        return __import__(name).__version__
    except Exception:
        return "n/a"


snap = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "numpy": pkg_ver("numpy"),
    "pandas": pkg_ver("pandas"),
    "sklearn": pkg_ver("sklearn"),
}
try:
    import torch

    snap["torch"] = torch.__version__
except Exception:
    snap["torch"] = "n/a"

path_snap = OUT / "week8_environment.json"
with open(path_snap, "w", encoding="utf-8") as f:
    json.dump(snap, f, indent=2)
print(json.dumps(snap, indent=2))
print("Wrote", path_snap)"""
        )
    )

    cells.append(new_markdown_cell("## 2) Figure inventory"))
    cells.append(
        new_code_cell(
            r"""rows = []
if FIG.is_dir():
    for p in sorted(FIG.rglob("*.png")):
        rel = p.relative_to(WORK)
        rows.append(
            {
                "relative_path": str(rel),
                "filename": p.name,
                "size_kb": round(p.stat().st_size / 1024, 2),
                "suggested_caption_key": p.stem,
            }
        )

inv = pd.DataFrame(rows)
if len(inv):
    inv.to_csv(OUT / "week8_figure_inventory.csv", index=False)
    try:
        from IPython.display import display

        display(inv.head(50))
    except Exception:
        print(inv.head(50).to_string())
    print("… total PNGs:", len(inv), "→", OUT / "week8_figure_inventory.csv")
else:
    print("No PNGs under", FIG, "— run Week 2–7 notebooks first or copy figures here.")"""
        )
    )

    cells.append(new_markdown_cell("## 3) Master metrics table (template — fill in LaTeX/Word)"))
    cells.append(
        new_code_cell(
            r"""template = pd.DataFrame(
    [
        {
            "model_or_system": "TF-IDF + LR (classical)",
            "split": "validation",
            "spam_precision": "",
            "spam_recall": "",
            "spam_f1": "",
            "roc_auc": "",
            "notes": "",
        },
        {
            "model_or_system": "DistilBERT fine-tuned",
            "split": "validation",
            "spam_precision": "",
            "spam_recall": "",
            "spam_f1": "",
            "roc_auc": "",
            "notes": "",
        },
        {
            "model_or_system": "Ensemble + τ (operational)",
            "split": "validation",
            "spam_precision": "",
            "spam_recall": "",
            "spam_f1": "",
            "roc_auc": "",
            "notes": "τ from manifest",
        },
        {
            "model_or_system": "Chosen system (single row only)",
            "split": "test",
            "spam_precision": "",
            "spam_recall": "",
            "spam_f1": "",
            "roc_auc": "",
            "notes": "quote test ONCE",
        },
    ]
)
tpath = OUT / "week8_master_metrics_template.csv"
template.to_csv(tpath, index=False)
print("Edit and re-import:", tpath)
template"""
        )
    )

    cells.append(new_markdown_cell("## 4) Manifest summary (if Week 6/7 artifacts present)"))
    cells.append(
        new_code_cell(
            r"""mp = ART6 / "week6_manifest.json"
if mp.is_file():
    m = json.loads(mp.read_text(encoding="utf-8"))
    summary = {
        "decision_threshold": m.get("decision_threshold"),
        "ensemble_w_lr": m.get("ensemble_w_lr"),
        "ensemble_w_hf": m.get("ensemble_w_hf"),
        "classes": m.get("classes"),
        "use_distilbert": m.get("use_distilbert"),
    }
    with open(OUT / "week8_manifest_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
else:
    print("No manifest at", mp, "— optional for narrative only.")"""
        )
    )

    cells.append(new_markdown_cell("## 5) Reproducibility checklist (Markdown blob)"))
    cells.append(
        new_code_cell(
            r"""lines = [
    "# Reproducibility checklist (auto-generated stub)",
    "",
    "- [ ] Kaggle dataset: **tinu10kumar/sms-spam-dataset** attached.",
    "- [ ] Notebooks run order: Week1 Setup → … → Week6 Operational → Week7 Smoke → this Week8 pack.",
    "- [ ] `RANDOM_STATE` and split fractions match `WEEK5`/`WEEK6` task docs.",
    "- [ ] `USE_DISTILBERT` flag value recorded in report.",
    "- [ ] Final **test** metrics: single agreed row; no test peeking for tuning.",
    "",
    "Fill hardware, wall-clock, and seed lines below:",
    "- Hardware: ",
    "- Approx. runtime Week 6: ",
    "",
]
blob = "\n".join(lines)
(OUT / "week8_reproducibility_checklist.md").write_text(blob, encoding="utf-8")
print(blob)
print("Wrote", OUT / "week8_reproducibility_checklist.md")"""
        )
    )

    cells.append(new_markdown_cell("## 6) Consistency QA — grep hints for common mistakes"))
    cells.append(
        new_code_cell(
            r"""hints = [
    "Search report PDF for duplicate 'Test AUC' — should appear once in main results.",
    "Ensure 'spam' positive class matches LabelEncoder order (check le.classes_ in notebooks).",
    "Val vs test: headings must not swap.",
    "Figure captions: every \\ref has a file under outputs/figures or week*_*.png.",
]
for h in hints:
    print("-", h)
with open(OUT / "week8_consistency_hints.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(hints))
print("Wrote", OUT / "week8_consistency_hints.txt")"""
        )
    )

    cells.append(
        new_markdown_cell(
            r"""## 7) Handoff

Download **`week8_report_pack/`** before the session ends. Merge content into your **master PDF** offline (Word/LaTeX/Google Docs) per **Week 8 task division**.

**Next:** **`Kaggle_Week9_Presentation.ipynb`** — slide outline + demo script stub."""
        )
    )

    return cells
