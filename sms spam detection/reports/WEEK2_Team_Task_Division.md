# Week 2 — Task division (4 members)

**Project:** SMS spam detection (ML)  
**Theme:** EDA & data understanding  

**Artifacts:** `notebooks/week2_eda.ipynb`, `reports/WEEK2_Data_Profiling_Report.md`, `outputs/figures/`

**Integration lead (Week 2):** **Abdul Manan** — merges group EDA / profiling when required.

Everyone runs `week2_eda.ipynb` once, then owns the section below for their **individual** weekly report.

---

## Member 1 — Ankit Sharma (CIHE240064) — Data acquisition & structure

| Task | Details |
|------|--------|
| Environment & load | Install `requirements.txt`; verify `kagglehub.dataset_download("tinu10kumar/sms-spam-dataset")` and `combined_dataset.csv`. |
| Structure | Document **shape**, **column names**, **dtypes**, `head()` / `info()` — meaning of `text`, `target`. |
| Reproducibility | Python version, package versions (`pandas`, `kagglehub`), cached dataset path. |

**Weekly report:** setup steps, blockers, one table (shape + dtypes), one-line interpretation (binary SMS classification).

---

## Member 2 — Man Mahendrabhai Patel (CIHE240637) — Summary statistics

| Task | Details |
|------|--------|
| Numeric proxies | Why `char_len`, `word_count`, `digit_count`, `upper_ratio`, `exclaim_count`, `url_count` for text EDA. |
| Statistics | **Mean, median, std**, quartiles from `describe()`; **skew** and **kurtosis** on engineered columns. |
| Variability | Interpret ranges (typical length vs long tails). |

**Weekly report:** stats summary + 2–3 sentences on length/digits vs spam/ham intuition.

---

## Member 3 — Nishu Nishu (CIHE240068) — Visualizations

| Task | Details |
|------|--------|
| Class balance | Figure **`01_target_distribution.png`**; **imbalance** (~78% ham / ~22% spam); why **accuracy alone** is misleading. |
| Distributions | Figures **`02_`**, **`03_`**, **`04_`** — histograms/KDE and boxplots; spam vs ham differences. |
| Multivariate | **`05_`**, **`06_`** — correlation heatmap and pairplot; which features move together. |

**Weekly report:** ≥3 figures, each with **your own** interpretation paragraph.

---

## Member 4 — Abdul Manan (CIHE240522) — Quality, relationships, cybersecurity

| Task | Details |
|------|--------|
| Data quality | Missing values, empty text, duplicate (`text`, `target`) rows; **IQR outliers** on `char_len` and **`07_length_outliers.png`**. |
| Feature ↔ target | Point-biserial and grouped **mean/median/std** by `target`; which proxies align with spam. |
| Profiling narrative | Merge team bullets into final **Week 2 profiling** submission; align recommendations (dedup policy, stratified split, metrics). |
| Cybersecurity | Smishing, assets at risk, role of SMS text; **≥2 citations** (e.g. CERT / NCSC / ACSC). |

**Weekly report:** quality checklist, modeling implications, references; confirm updates to `WEEK2_Data_Profiling_Report.md` if agreed.

---

## Group checklist (before Week 2 submission)

- [ ] All run `week2_eda.ipynb`  
- [ ] All **seven** PNGs under `outputs/figures/`  
- [ ] **Duplicate-handling policy** decided for later weeks  
- [ ] Four **individual** weekly reports + one **combined** profiling doc when required  

---

*Index of all weeks + integration rotation:* [`Team_Task_Division_All_Weeks.md`](./Team_Task_Division_All_Weeks.md)
