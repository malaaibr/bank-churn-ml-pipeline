# Data

## Bank_Churn_Modelling.csv

| Property | Value |
|---|---|
| **Rows** | 10,000 |
| **Columns** | 14 |
| **Target** | `Exited` — 0 = Stayed, 1 = Churned |
| **Class balance** | 79.6% Stayed / 20.4% Churned |

### Column Reference

| Column | Type | Role | Notes |
|---|---|---|---|
| `RowNumber` | int | DROP | Surrogate key — no predictive value |
| `CustomerId` | int | DROP | Surrogate key — no predictive value |
| `Surname` | str | DROP | Identifier — no predictive value |
| `CreditScore` | int | Feature (numeric) | Range 350–850 |
| `Geography` | str | Feature (nominal) | France / Germany / Spain |
| `Gender` | str | Feature (nominal) | Male / Female |
| `Age` | int | Feature (numeric) | Range 18–92; top predictor |
| `Tenure` | int | Feature (numeric) | Years with bank, 0–10 |
| `Balance` | float | Feature (numeric) | Account balance in € |
| `NumOfProducts` | int | Feature (numeric) | 1–4; non-linear churn signal |
| `HasCrCard` | int | Feature (binary) | 0/1 |
| `IsActiveMember` | int | Feature (binary) | 0/1; top predictor |
| `EstimatedSalary` | float | Feature (numeric) | Annual salary estimate |
| `Exited` | int | **TARGET** | 0 = Stayed, 1 = Churned |
