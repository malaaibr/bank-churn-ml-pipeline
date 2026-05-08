# Bank Churn ML Pipeline

A production-grade binary classification pipeline that predicts whether a bank customer will churn. Built with scikit-learn, SMOTE, and a strict leakage-safe train/validation/test discipline.

---

## Problem Statement

Customer churn is one of the highest-cost problems in retail banking. This pipeline ingests 10,000 customer records and produces a ranked churn-risk score, enabling retention teams to intervene before a customer leaves.

| Property | Value |
|---|---|
| **Task** | Binary classification — `Exited`: 0 = Stayed, 1 = Churned |
| **Dataset** | `Bank_Churn_Modelling.csv` — 10,000 rows × 14 columns |
| **Class imbalance** | 79.6% Stayed / 20.4% Churned (3.9:1) |
| **Best model** | Tuned Random Forest |
| **Test ROC-AUC** | **0.8532** |
| **Split** | Stratified 64% Train / 16% Validation / 20% Test |

---

## Repository Structure

```
bank-churn-ml-pipeline/
├── notebooks/
│   ├── bank_churn_ml_pipeline_FINAL.ipynb   ← fully executed pipeline (start here)
│   └── bank_churn_ml_pipeline.ipynb         ← development / source version
├── docs/
│   ├── TECHNICAL_GUIDE.md                   ← block-by-block engineering decisions
│   ├── bank_churn_design_report.pdf         ← design report
│   ├── bank_churn_crs_decomposition.html    ← CRS decomposition
│   └── bank_churn_user_stories_full.html    ← user stories
├── data/
│   └── Bank_Churn_Modelling.csv             ← raw dataset (10,000 rows)
├── reports/
│   └── leakage_audit_report.txt             ← automated leakage audit result
├── README.md
├── .gitignore
└── requirements.txt
```

---

## Pipeline Stages

```
Raw CSV
  → Data Loading & Inspection       (null/dup checks, column role classification)
  → Exploratory Data Analysis       (distributions, correlations, churn rates)
  → Feature Definition              (drop identifiers, define X / y)
  → Stratified 64/16/20 Split       (test set locked immediately)
  → Preprocessing Pipeline          (StandardScaler + OHE — fit on train only)
  → Feature Selection Analysis      (MI + chi2 scoring — informational)
  → SMOTE                           (training data only → 10,192 balanced rows)
  → Model Comparison                (5 course-approved models on validation set)
  → Hyperparameter Tuning           (GridSearchCV — 60 fits on Random Forest)
  → Final Test Evaluation           (one-time — ROC-AUC 0.8532)
  → Feature Importance              (explainability + bias-variance check)
  → Reusable Functions              (8 production-ready utility functions)
  → Leakage Audit                   (5 automated assertions — ALL PASS)
```

---

## Key Results

| Metric | Value |
|---|---|
| ROC-AUC | **0.8532** |
| Accuracy | 0.8556 |
| F1 (Binary) | 0.6209 |
| Recall (Churn) | 0.5966 |
| Precision (Churn) | 0.6478 |

**Top predictors of churn:** Age > NumOfProducts > IsActiveMember > Balance > Geography_Germany

---

## Models Compared

| Model | ROC-AUC | F1 | Notes |
|---|---|---|---|
| **Random Forest** ✅ | 0.8535 | 0.6265 | Selected for tuning |
| Gradient Boosting | 0.8535 | 0.6271 | Tied AUC; 4× slower training |
| Decision Tree | 0.8259 | 0.5711 | |
| KNN | 0.7940 | 0.5435 | Requires pre-scaled input |
| Logistic Regression | 0.7625 | 0.4809 | Interpretable baseline |

Only course-approved algorithms are included. XGBoost, LightGBM, SVC, and AdaBoost are explicitly excluded.

---

## Setup

```bash
# Clone
git clone https://github.com/<your-org>/bank-churn-ml-pipeline.git
cd bank-churn-ml-pipeline

# Install dependencies
pip install -r requirements.txt

# Launch notebook
jupyter notebook notebooks/bank_churn_ml_pipeline_FINAL.ipynb
```

---

## Design Principles

1. **No data leakage** — preprocessor is fit on training data only; val/test are transformed, never fitted.
2. **SMOTE on training only** — val/test retain real-world 20.4% churn rate.
3. **Test set locked at split** — never used for model selection or tuning.
4. **Reproducible** — `random_state=42` on all stochastic operations.
5. **Assertion-driven** — 5 leakage audit assertions run after full pipeline execution.

---

## Leakage Audit

Automated audit runs at the end of the notebook and writes `reports/leakage_audit_report.txt`:

```
CHECK 1 — Scaler fitted only on X_train         PASS (drift: 0.000000)
CHECK 2 — Val/test class rates match dataset    PASS (drift < 0.001)
CHECK 3 — SMOTE only touched training data      PASS (1600 / 2000 rows unchanged)
CHECK 4 — Test absent from tuning cells         PASS (manual inspection)
CHECK 5 — Final test ROC-AUC > 0.80 floor       PASS (0.8532)
=== LEAKAGE AUDIT PASSED ===
```

---

## Documentation

See [`docs/TECHNICAL_GUIDE.md`](docs/TECHNICAL_GUIDE.md) for a section-by-section breakdown of every engineering and ML decision in the pipeline — written for Data Engineers and ML Engineers preparing the pipeline for production.

---

## Production Roadmap

- [ ] Serialize `preprocessor.pkl` and `model.pkl` with joblib
- [ ] Write inference script (`load → transform → predict_proba`)
- [ ] Add schema validation (`pandera`) on incoming data
- [ ] Integrate leakage audit as CI/CD gate
- [ ] Set up AUC monitoring (alert if AUC < 0.80 in production)
- [ ] Restore `n_jobs=-1` in Linux/Docker environments
- [ ] Extract `notebooks/Block 12` functions into `src/pipeline/utils.py`
