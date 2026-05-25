# Running this project on **Kaggle Notebooks**

Kaggle gives you `/kaggle/input` (read-only datasets you attach) and `/kaggle/working` (writable; your outputs and code). This repo is set up so notebooks detect Kaggle and find the SMS CSV there—no `kagglehub` required on Kaggle if you **Add data** correctly.

---

## Stuck without Git or a project upload?

Use the **week-by-week notebooks** under **`notebooks/kaggle/`** (each file runs alone on Kaggle; no `src/`, no repo zip):

| File | Purpose |
|------|---------|
| `Kaggle_Week1_Setup.ipynb` | Setup, scope, env check |
| `Kaggle_Week2_EDA.ipynb` | EDA & plots → `/kaggle/working/outputs/figures/` |
| `Kaggle_Week3_Preprocessing.ipynb` | Embedded preprocessing + LR baseline → `/kaggle/working/data/processed/` |
| `Kaggle_Week4_Models.ipynb` | Model comparison (run **after** Week 3 in the same session, or re-run Week 3 first) |
| `Kaggle_Week5_Workflow.ipynb` | BERT / DistilBERT fine-tuning, classical + SMOTE/CV sketch, Flan-T5 as **LLaMA stand-in** (GPU recommended) |
| `Kaggle_Week6_OperationalML.ipynb` | Calibration, LR+DistilBERT **ensemble**, threshold (Fβ), **export** + manifest, robustness, **PSI** drift (GPU optional) |
| `Kaggle_Week7_DeploymentSmokeTest.ipynb` | **Deployment handoff:** reuse or train LR export, **smoke test** reload, **ms/1k**, manifest **SHA-256**, extended robustness figure |
| `Kaggle_Week8_ReportPack.ipynb` | **Report pack:** env snapshot, **figure inventory** CSV, master **metrics template**, reproducibility checklist (no training) |
| `Kaggle_Week9_Presentation.ipynb` | **Capstone:** slide outline, demo script, Q&A bank, LMS **submission checklist** (no training) |
| `Kaggle_Hindi_Spam_Dataset.ipynb` | **Hindi:** dataset import, EDA, **`hindi_spam_standardized.csv`**, **train** char TF–IDF + calibrated LR → **`models/hindi_calibrated_char_lr.joblib`** + **`hindi_manifest.json`** (τ from val Fβ) |

**Weeks 7–9** pair these notebooks with the task divisions: [`reports/WEEK7_Team_Task_Division.md`](reports/WEEK7_Team_Task_Division.md), [`reports/WEEK8_Team_Task_Division.md`](reports/WEEK8_Team_Task_Division.md), [`reports/WEEK9_Team_Task_Division.md`](reports/WEEK9_Team_Task_Division.md).

1. Upload the `.ipynb` you need (or all week notebooks).
2. **Add data** → `tinu10kumar/sms-spam-dataset` only.
3. **Run all cells** top to bottom.

To regenerate these files locally: `python scripts/build_kaggle_week_notebooks.py`.  
To regenerate the Hindi dataset notebook: `python scripts/generate_kaggle_hindi_notebook.py`.

---

## 1. Create a notebook

1. On [Kaggle](https://www.kaggle.com), open **Code** → **New Notebook**.
2. Choose **Notebook** (GPU optional; this project runs on **CPU**).
3. **Accelerator:** None is fine.

---

## 2. Add the SMS spam **dataset** (required)

1. In the notebook, open the **Add data** panel (right side).
2. Search for **`tinu10kumar/sms-spam-dataset`** or [this dataset](https://www.kaggle.com/datasets/tinu10kumar/sms-spam-dataset).
3. Click **Add**.  
4. After adding, the CSV usually appears as:

   `/kaggle/input/sms-spam-dataset/combined_dataset.csv`  
   (the middle folder name can vary slightly).

Our code searches **`/kaggle/input/**/combined_dataset.csv`**, so you do not need to hard-code the path.

---

## 3. Put **this project’s code** on Kaggle (pick one)

Week 2 EDA only needs the notebook + dataset (no `src`).  
Week 3+ needs **`src/`**, **`scripts/`**, and **`requirements.txt`** (and processed data or run preprocessing on Kaggle).

### Option A — Git clone (easy if the repo is public on GitHub)

In a notebook cell:

```python
!git clone https://github.com/YOUR_USER/YOUR_REPO.git /kaggle/working/sms-spam-detection
%cd /kaggle/working/sms-spam-detection
```

Replace the URL with your real repo. Then open or upload notebooks from that folder, or `%cd` there before running cells.

### Option B — Upload the repo as your own **Kaggle Dataset**

1. Zip your project folder (include `src/`, `notebooks/`, `requirements.txt`, `scripts/`, `reports/` if you want).
2. Kaggle → **Datasets** → **New Dataset** → upload the zip.
3. In the notebook → **Add data** → add **your** code dataset.
4. Find the path under `/kaggle/input/` (e.g. `/kaggle/input/sms-spam-code/`). If the repo is not at the root of the zip, list directories:

   ```python
   !ls -la /kaggle/input
   ```

5. `cd` into the folder that contains `src/`:

   ```python
   %cd /kaggle/input/your-code-dataset-name
   ```

### Option C — Week 2 only

Upload `week2_eda.ipynb` (or paste cells). **Add** the SMS dataset. Run—**no clone** needed.

---

## 4. Install extra packages (if needed)

Kaggle already includes `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `scipy`. You may still need:

```python
!pip install -q kagglehub seaborn jupyter
```

- **`kagglehub`:** only for **local** runs; on Kaggle you normally **do not** need it if you use **Add data**.
- **`seaborn`:** used in Week 2 EDA.

---

## 5. Working directory and paths

- **Default notebook cwd** is often `/kaggle/working`.
- If you cloned to `/kaggle/working/sms-spam-detection`, run this **once** at the top:

  ```python
  %cd /kaggle/working/sms-spam-detection
  ```

- **Figures (Week 2):** the notebook writes under `/kaggle/working/outputs/figures` on Kaggle so saves are writable.

- **Processed data (Week 3+):** `run_full_preprocessing()` writes to  
  `{REPO_ROOT}/data/processed/`  
  where `REPO_ROOT` is detected by `src/kaggle_paths.py` (the folder that contains `src/sms_preprocessing.py`). On Kaggle that should be your clone path under `/kaggle/working/...`.

Optional override:

```python
import os
os.environ["SMS_SPAM_PROJECT_ROOT"] = "/kaggle/working/sms-spam-detection"
```

---

## 6. Run order (full project)

| Step | What to run |
|------|-------------|
| 1 | Add SMS dataset + (for Week 3+) add or clone code with `src/`. |
| 2 | `%cd` to repo root (folder containing `src/`). |
| 3 | `!pip install -q seaborn` (and anything else from `requirements.txt` you miss). |
| 4 | **Week 2:** `notebooks/week2_eda.ipynb` — load cell uses `/kaggle/input` automatically. |
| 5 | **Week 3:** run preprocessing (notebook cell with `run_full_preprocessing`) **or** `!python scripts/run_preprocessing.py` after `%cd` to repo root. |
| 6 | **Week 4:** `notebooks/week4_baselines_comparison.ipynb` — needs `data/processed/*.npz` from step 5. |
| 7 | **Week 5–6:** Kaggle week notebooks (`Kaggle_Week5_Workflow`, `Kaggle_Week6_OperationalML`) — see table at top of this file. |
| 8 | **Weeks 7–9:** `Kaggle_Week7_DeploymentSmokeTest`, `Kaggle_Week8_ReportPack`, `Kaggle_Week9_Presentation` — plus offline PDF/slides per task docs. |

---

## 7. Troubleshooting

| Problem | What to do |
|--------|------------|
| `combined_dataset.csv` not found | Add **tinu10kumar/sms-spam-dataset** via **Add data**; rerun the load cell. |
| `No module named 'src'` | `%cd` to the directory that **contains** the `src` folder; rerun the notebook’s first import cell. |
| `sms_preprocessing` not found | Same: repo root must be on `sys.path`; use clone path under `/kaggle/working`. |
| `data/processed` missing | Run Week 3 preprocessing once (`run_full_preprocessing` or `scripts/run_preprocessing.py`). |
| Want same paths as locally | Set `SMS_SPAM_PROJECT_ROOT` as above. |

---

## 8. Files that know about Kaggle

- `src/kaggle_paths.py` — `resolve_combined_dataset_csv()`, `resolve_repo_root()`, `is_kaggle_kernel()`
- `src/sms_preprocessing.py` — loads CSV from `/kaggle/input` when `path=None`
- `notebooks/week2_eda.ipynb` — Kaggle-aware load + figure directory
- `notebooks/week3.ipynb` & `week4_baselines_comparison.ipynb` — repo root detection for `/kaggle/working`

---

*If you share your exact layout (clone path or dataset slug), you can add one bootstrap cell at the top with that path and `%cd`.*
