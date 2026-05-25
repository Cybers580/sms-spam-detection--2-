# Week 4 workflow — adapted for **SMS spam / smishing** (not water ICS)

Your pasted brief targets **water industrial control systems (ICS)** and **time-series sensor data**. This project uses **SMS text** labelled **spam vs ham**. Below, each original requirement is mapped to the **equivalent** work for **cybersecurity in mobile messaging** (smishing, fraud SMS).

Use this document in submissions so markers see you followed the **spirit** of Week 4 while staying faithful to your dataset.

---

## 1. Research suitable ML and “anomaly” methods (ICS → SMS)

| ICS brief | SMS / smishing equivalent |
|-----------|---------------------------|
| Supervised with labels | **Binary classification**: spam (attack/fraud) vs ham (legitimate), using TF-IDF + engineered features. |
| Unsupervised / novel attacks | **Isolation Forest** trained on **ham only**: treat suspicious SMS as **deviations** from normal user traffic (proxy for “novel” phishing wording without a matching rule). |
| Random Forest, Gradient Boosting, SVM | **RandomForest**, **HistGradientBoostingClassifier** on a **dense** reduction of TF-IDF (e.g. TruncatedSVD) + numeric features; **LinearSVC** on sparse or dense. |
| LSTM time-series | **Not native to this corpus** (no per-customer time series). **Optional Week 5+:** character-level CNN/RNN or small transformer on token sequences *if your instructor accepts* replacing the ICS LSTM item. |

**Primary algorithm (justify in report):** e.g. **LinearSVC** or **logistic regression** for deployment (fast, strong on high-dimensional sparse text); **Isolation Forest** as a complementary **anomaly** channel for recall-oriented screening.

---

## 2. Primary detection algorithm & justification

- **Time-series ICS argument → SMS:** Replace with **latency and throughput**: linear models scale to **high message volume** and low inference time per SMS.
- **Justification table (example):** accuracy is secondary to **spam recall** (missed smishing = higher user risk); linear models + calibration or ensemble voting vs IF.

---

## 3. Feature engineering & selection

| ICS brief | SMS implementation (already + extensions) |
|-----------|---------------------------------------------|
| Domain features (flow, pumps, …) | **Domain features:** URL/email counts, smishing lexicon hits, digit runs, length, punctuation ratios (`src/sms_preprocessing.py`). |
| Statistical / MI / PCA / RFE | **TruncatedSVD** on TF-IDF (trees); **SelectKBest(chi2)** in `week4_baselines_comparison.ipynb` §4 (`CHI2_K` terms + numerics + LogisticRegression); **correlation** among numerics in Week 2 EDA. *MI / RFE:* same pattern, not yet in notebook. |

---

## 4. Baseline models (3–4 for comparison)

Implemented in **`notebooks/week4_baselines_comparison.ipynb`** (target set):

| Model | Role |
|--------|------|
| **Logistic Regression** | Linear baseline, `class_weight='balanced'`. |
| **Linear SVM** | Strong margin-based linear baseline on sparse (or dense). |
| **Random Forest** | Non-linear ensemble on **dense** SVD + numerics. |
| **HistGradientBoosting** | Gradient boosting on same dense representation. |
| **Isolation Forest** | **Anomaly**: fit on **ham** only; threshold tuned on validation for spam detection. |

*Pick 3–4 for the written “baseline comparison” table if your page limit requires; keep IF as the anomaly story.*

---

## 5. Evaluation metrics (ICS security → SMS security)

| Metric | SMS interpretation |
|--------|---------------------|
| Precision / Recall / F1 | Report **per class**; **prioritise recall for spam** (attack class) as in ICS “missed attack” framing. |
| AUC-ROC | Model ranking score from `decision_function` or `predict_proba` where available; for IF use negative normalized anomaly score as “attack probability” surrogate. |
| **Detection latency** | **Not defined** for offline CSV. Replace with **inference time**: ms per 1k messages (batch) on CPU in notebook. |
| Confusion matrix | Same; emphasize **false negatives** (spam → ham). |

---

## 6. Preprocessing (ICS sensors → your pipeline)

| ICS brief | Your project |
|-----------|--------------|
| Missing / noisy | **Handled in Week 3:** drop invalid/empty; median impute numerics; IQR caps. |
| Normalize continuous | **StandardScaler** on engineered numerics; TF-IDF L2-normalized tokens. |
| Encode discrete ON/OFF | **LabelEncoder** for target; SMS has no pump bits — if you add binary flags later, use **one-hot**. |
| **Time windows** | **N/A** for static messages; substitute **character/word n-gram windows** in `TfidfVectorizer(ngram_range=(1,2))` already in preprocessing. |
| Train / val / test | **70 / 15 / 15** stratified, fixed in `sms_preprocessing.py`. |

---

## 7. Train, validate, compare

- Train on **training** set; **tune thresholds / SVD dims only on validation**.  
- Compare models on **validation**; touch **test** only for final report sentence once the team locks the best model.  
- **Best performers:** by **spam F1** and **spam recall** at acceptable ham precision (tune IF threshold accordingly).

---

## 8. Documentation & deployment / mitigation (water utility → operator story)

| ICS mitigation | SMS / carrier / enterprise equivalent |
|----------------|----------------------------------------|
| Real-time monitoring | **In-line SMS firewall** or **handset security app** scoring messages before display. |
| Automated alerts | **High-risk score** → quarantine, delayed delivery, or user warning banner. |
| Isolate affected process | **Block sender / URL sandbox**; report to **carrier abuse** / **NCSC-style** reporting. |
| Operator dashboard | **SOC / fraud desk queue** with top factors (terms, URL, score); audit log of overridden decisions. |

---

## 9. Week 5 preview (from your paste)

- **Advanced ML:** neural networks (e.g. small MLP on SVD+dense, or embedding models), stronger gradient boosting (e.g. **XGBoost/LightGBM** if allowed), hyperparameter search.  
- Extend **`week4`** comparison table with one **deep** or **boosted** row after validation tuning.

---

## Artifacts checklist (Week 4)

- [ ] `notebooks/week4_baselines_comparison.ipynb` run end-to-end  
- [ ] Comparison table (val: precision/recall/F1 spam, ROC-AUC, inference ms/1k)  
- [ ] Short “primary algorithm + deployment” subsection citing trade-offs  
- [ ] Mitigation subsection (alerts, quarantine, dashboard)  
- [ ] Explicit paragraph: **ICS time-series and SCADA items do not apply; substituted as above**

---

*Task division for the team: [`WEEK4_Team_Task_Division.md`](./WEEK4_Team_Task_Division.md)*
