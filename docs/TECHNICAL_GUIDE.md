# Bank Churn Prediction — Technical Pipeline Guide
**Audience:** Data Engineers & ML Engineers  
**Purpose:** Document every design decision in `bank_churn_ml_pipeline_FINAL.ipynb`, standardize the pipeline, and prepare it for production deployment.

> **Guide version note:** Updated to reflect the current notebook state — section headers no longer carry block numbers, Block 12 uses Doxygen-style docstrings, the leakage audit runs 5 checks and writes a report file, and GridSearchCV runs serial (`n_jobs=1`) for Windows compatibility.

---

## Executive Summary

| Item | Detail |
|---|---|
| **Business Problem** | Predict which bank customers will churn so retention teams can intervene proactively |
| **Dataset** | `Bank_Churn_Modelling.csv` — 10,000 customers, 14 columns |
| **Target Variable** | `Exited` — 0 = Stayed, 1 = Churned (binary classification) |
| **Class Imbalance** | 79.6% Stayed vs 20.4% Churned (3.9:1 ratio) |
| **Best Model** | Tuned Random Forest — Test ROC-AUC: **0.8532** |
| **Key Risk** | Data leakage — mitigated via strict train-only fitting and a 5-check leakage audit |
| **Split Strategy** | Stratified 64% Train / 16% Validation / 20% Test (`SEED = 42`) |

---

## Notebook Structure

The notebook uses descriptive section headings without block numbers. Each heading cell contains a one-paragraph description of its purpose, so the notebook reads as a coherent narrative, not just annotated code.

| Section | Purpose |
|---|---|
| Global Imports & Configuration | Controlled, reproducible environment — algorithm whitelist |
| Data Loading & Initial Inspection | Data contract: shape, dtypes, nulls, duplicates, target distribution |
| Exploratory Data Analysis | Visual evidence for feature choices, metric choice, encoding decisions |
| Drop Irrelevant Columns & Define X / y | Separate features from target; eliminate identifiers |
| Train / Validation / Test Split | Locked 64/16/20 stratified split |
| Preprocessing Pipeline | Train-only fit → transform val/test |
| Feature Selection Analysis | Informational scoring — no features dropped |
| Handle Class Imbalance with SMOTE | Training-only synthetic oversampling |
| Model Comparison on Validation Set | ROC-AUC-ranked comparison of 5 approved models |
| Hyperparameter Tuning with GridSearchCV | 60-fit grid search on Random Forest |
| Final Test Set Evaluation | One-time unbiased evaluation |
| Feature Importance & Model Insights | Explainability + bias-variance check |
| Reusable Pipeline Functions | 8 production-ready utility functions |
| Leakage Audit | 5 automated assertions + written report file |
| Final Summary | Two-page narrative summary cell |

---

## Global Imports & Configuration

### Notebook Header Description
> *"All stochastic steps use `SEED = 42` so the split, SMOTE samples, model comparison, and tuning results are reproducible. The model set is restricted to course-approved sklearn algorithms; no external gradient boosting or AutoML dependency is introduced."*

### Problem Being Solved
Establish a controlled, reproducible environment with only approved algorithms. Importing everything available creates dependency drift, reproducibility failures, and model confusion when unapproved algorithms produce results that cannot be replicated in production.

### Algorithm Whitelist

| Algorithm | Source Notebooks | Production Rationale |
|---|---|---|
| `LogisticRegression` | WiyseS10, Workshop5, Workshop6 | Interpretable baseline; fast inference |
| `DecisionTreeClassifier` | Workshop8 | Fully explainable; single-rule paths |
| `RandomForestClassifier` | Workshop6, WiyseS9-2 | Best accuracy-robustness tradeoff |
| `GradientBoostingClassifier` | Workshop6 | Strong ensemble; slower training |
| `KNeighborsClassifier` | Workshop6 | Distance-based; requires pre-scaled input |

**Deliberately removed (not in any course notebook):**
`XGBClassifier`, `LGBMClassifier`, `SVC`, `AdaBoostClassifier`

### Key Configuration
```python
SEED = 42    # every random_state parameter in the notebook uses this constant
plt.rcParams['figure.dpi'] = 100
sns.set_theme(style='whitegrid', palette='muted')
```

> **Production Note:** Pin exact library versions in `requirements.txt`. A different SEED produces a different split → different model → non-comparable experiments across retraining runs.

---

## Data Loading & Initial Inspection

### Notebook Header Description
> *"Loads the CSV and establishes the data contract: shape, column names, dtypes, missing values, duplicates, basic statistics, and target distribution. The class balance check confirms churn is the minority class, which informs later metric choice and training-only imbalance handling."*

### Data Analysis Findings

| Check | Result | Implication |
|---|---|---|
| **Shape** | 10,000 rows × 14 columns | Fits in memory; no chunked loading needed |
| **Missing Values** | **None** | No `SimpleImputer` required |
| **Duplicate Rows** | **None** | Data integrity confirmed |
| **Target Distribution** | 7,963 Stayed / 2,037 Churned | Imbalanced — SMOTE required |
| **Imbalance Ratio** | 3.9:1 | Triggers SMOTE strategy later |

### Column Role Classification
```
DROP (identifiers): RowNumber, CustomerId, Surname
TARGET:             Exited
NUMERIC continuous: CreditScore, Age, Tenure, Balance, EstimatedSalary
NUMERIC discrete:   NumOfProducts
BINARY (0/1):       HasCrCard, IsActiveMember
NOMINAL categorical: Geography (France/Germany/Spain), Gender (Male/Female)
```

**Why drop identifiers?** `RowNumber`, `CustomerId`, `Surname` are surrogate keys — zero predictive signal and they cause the model to memorize individuals rather than learn patterns (target leakage via memorization).

### Production Considerations
- Wrap the load step in a schema validator (`pandera` or `great_expectations`) asserting column names, dtypes, and a minimum row count before any training begins.
- If missing values appear in production feeds, a `SimpleImputer` must be added inside the `ColumnTransformer` rather than imputing before splitting.

---

## Exploratory Data Analysis

### Notebook Header Description
> *"EDA is used to understand the raw training problem, not to tune against the test set. The plots focus on target balance, numeric feature distributions, categorical churn rates, and correlations that explain why churn requires both ranking metrics such as ROC-AUC and threshold metrics such as F1, precision, and recall."*

### Key Findings

**Numerical features (Churned vs Stayed)**

| Feature | Key Finding | ML Implication |
|---|---|---|
| **Age** | Churners skew older (35–55) | Highest predictive power |
| **Balance** | Non-churners cluster at €0; churners bimodal | Non-linear boundary needed |
| **NumOfProducts** | 3–4 products → paradoxically high churn | Ensemble models capture non-linearity |
| **CreditScore** | Near-equal distributions | Low signal |
| **Tenure** | Uniform across groups | Low signal |
| **EstimatedSalary** | Indistinguishable distributions | Minimal signal |

**Categorical features**

| Feature | Finding |
|---|---|
| **Geography — Germany** | ~32% churn vs ~16% France and ~17% Spain |
| **Gender — Female** | ~25% churn vs ~16% Male |

**Correlation heatmap** — No pair exceeds |0.7|; no multicollinearity issue. `Age` has the strongest correlation with `Exited` (~0.29). Lower-triangle masking applied.

**Age & Balance boxplots** — `Age` median is ~44 (churners) vs ~36 (stayers). `Balance` is counter-intuitively higher for churners — a useful and non-obvious signal.

### Coding Fixes Applied

**seaborn palette fix** — Newer seaborn converts integer x-axis values to strings internally. Passing `{0: color, 1: color}` raises `ValueError: missing keys {'0','1'}`. Fixed with an ordered list:
```python
palette=['#2196F3', '#FF5722']   # ordered: index 0 = Stayed, index 1 = Churned
```

**Correlation heatmap mask** — Upper triangle suppressed to eliminate redundant symmetric values:
```python
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # k=1 keeps diagonal
sns.heatmap(..., mask=mask)
```

---

## Drop Irrelevant Columns & Define X / y

### Notebook Header Description
> *"`RowNumber`, `CustomerId`, and `Surname` are identifiers rather than behavioral predictors, so they are excluded from the feature matrix. `Exited` is separated as `y`; keeping the target out of `X` prevents direct target leakage into the model."*

### Implementation
```python
COLS_TO_DROP = ['RowNumber', 'CustomerId', 'Surname']
df_clean = df.drop(columns=COLS_TO_DROP)

X = df_clean.drop(columns=['Exited'])   # (10000, 10)
y = df_clean['Exited']                  # (10000,)
```

### Assertion Block
```python
assert list(X.columns) == [
    'CreditScore','Geography','Gender','Age','Tenure',
    'Balance','NumOfProducts','HasCrCard','IsActiveMember','EstimatedSalary'
]
assert 'Exited' not in X.columns
assert X.shape == (10000, 10)
assert y.shape == (10000,)
```
Any upstream schema change (new column from a data pipeline) fails loudly here rather than silently corrupting the model.

### Production Considerations
- Store `COLS_TO_DROP` and `TARGET` in a `config.yaml` — hard-coded column names are a maintenance liability when schemas evolve.

---

## Train / Validation / Test Split

### Notebook Header Description
> *"The data is split into stratified 64% train, 16% validation, and 20% test sets. Stratification preserves the churn rate in each split, the fixed seed makes the experiment reproducible, and the test set is locked here so it remains untouched until the final evaluation."*

### Split Strategy
```
Total: 10,000 rows
├── Test:       2,000 rows (20%)  ← locked immediately after this cell
└── Remaining:  8,000 rows
    ├── Train:  6,400 rows (64% of total)
    └── Val:    1,600 rows (16% of total)
```

```python
# Step 1 — lock the test set
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)
# Step 2 — split remaining into train/val
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.20, stratify=y_temp, random_state=SEED
)
```

**Class balance verification (all sets):**
```
Train:      20.4% churn  ✅
Validation: 20.4% churn  ✅
Test:       20.3% churn  ✅
```

### Production Considerations
- For time-series customer data, replace random split with a **temporal split** to avoid future-data leakage.
- `random_state=SEED` must be version-controlled — a different seed produces non-comparable experiments.

---

## Preprocessing Pipeline

### Notebook Header Description
> *"Preprocessing is fit on `X_train` only, then reused to transform validation and test data. Numeric columns are scaled with `StandardScaler`, nominal categorical columns use `OneHotEncoder(drop='first', handle_unknown='ignore')`, and binary 0/1 columns pass through unchanged. This train-fitted `ColumnTransformer` prevents validation/test distribution information from leaking into the training process."*

### The Golden Rule
> **`fit_transform` on train only → `transform` on val/test**

### Feature Engineering

| Column Group | Transformation | Reason |
|---|---|---|
| 6 numeric columns | `StandardScaler` (z-score) | Removes scale differences; required for KNN and LR convergence |
| `Geography`, `Gender` | `OneHotEncoder(drop='first')` | Nominal → numeric; `drop='first'` prevents multicollinearity |
| `HasCrCard`, `IsActiveMember` | passthrough | Already binary; no transformation needed |

**Result: 11 features**
```
6 scaled numeric
+ Geography_Germany, Geography_Spain   (Geography_France is the dropped reference)
+ Gender_Male                          (Gender_Female is the dropped reference)
+ HasCrCard, IsActiveMember
= 11 total
```

### sklearn Version-Safe OHE
The parameter was renamed from `sparse` to `sparse_output` in sklearn 1.2:
```python
sk_version = tuple(int(x) for x in sklearn.__version__.split('.')[:2])
if sk_version >= (1, 2):
    ohe = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
else:
    ohe = OneHotEncoder(drop='first', handle_unknown='ignore', sparse=False)
```

### Index Reset — Critical for SMOTE
After `train_test_split`, Series retain original indices (row 42 stays index 42). SMOTE expects index-aligned inputs. Reset before SMOTE to avoid silent misalignment:
```python
X_train_df = pd.DataFrame(...).reset_index(drop=True)
y_train     = y_train.reset_index(drop=True)
```

### Production Considerations
- Serialize: `joblib.dump(preprocessor, 'preprocessor.pkl')`. At inference, call `.transform()` only — never `.fit_transform()`.
- `handle_unknown='ignore'` silently zero-encodes unseen categories. Monitor for unknown-category frequency in production.

---

## Feature Selection Analysis

### Notebook Header Description
> *"Feature scoring is informational only and is fit using the transformed training data. All features remain in the model because dropping predictors would require validation evidence and business justification; this keeps model selection separate from exploratory explanation."*

### Two Score Functions

**Mutual Information (`mutual_info_classif`)** — Applied to all 11 features. Handles negative scaled values. Measures non-linear dependence. Output ∈ [0, ∞).

**Chi-Square (`chi2`)** — Applied to **non-negative columns only**: `Geography_Germany`, `Geography_Spain`, `Gender_Male`, `HasCrCard`, `IsActiveMember`. StandardScaler produces negative numeric values — chi2 is mathematically invalid there (requires non-negative counts).

### MI Score Ranking

| Rank | Feature | Signal Level |
|---|---|---|
| 1 | Age | High |
| 2 | NumOfProducts | High |
| 3 | IsActiveMember | High |
| 4 | Balance | Medium-High |
| 5 | Geography_Germany | Medium |
| 6 | Gender_Male | Medium |
| 7 | CreditScore | Low-Medium |
| 8 | EstimatedSalary | Low |
| 9–11 | Tenure, HasCrCard, Geography_Spain | Very Low |

**SelectKBest top-8:** Age, NumOfProducts, IsActiveMember, Balance, Geography_Germany, Gender_Male, CreditScore, EstimatedSalary.

**Decision:** All 11 features retained — dropping features requires A/B evidence and business sign-off.

### Production Considerations
- Re-run on every training cycle; low-signal features can become high-signal as customer behavior drifts.
- Use MI scores to prioritize which features are expensive to compute in a feature store.

---

## Handle Class Imbalance with SMOTE

### Notebook Header Description
> *"SMOTE is applied only to the transformed training set. Validation and test sets keep the real churn distribution so reported metrics reflect the business environment rather than a synthetic balanced sample."*

### Why SMOTE Is Needed
With 79.6/20.4 split, a model predicting "Stayed" for every customer achieves 79.6% accuracy — learning nothing. Standard loss minimization favors the majority class.

### How SMOTE Works
1. For each minority sample, find its K nearest neighbors in feature space
2. Generate synthetic points along line segments between sample and neighbors
3. Add points until minority class equals majority class

### Critical Implementation Details

```python
# SMOTE on training data ONLY:
y_train_arr = y_train.values.ravel()   # 1-D numpy array — avoids index-alignment warnings
X_train_smote, y_train_smote = smote.fit_resample(X_train_df, y_train_arr)
```

`.values.ravel()` converts from pandas Series (with non-contiguous post-split index) to a 1-D numpy array. Passing a Series directly triggers a silent `UserWarning` and can produce incorrect synthetic samples.

### Results
```
Before SMOTE:  5,096 Stayed (79.6%) | 1,304 Churned (20.4%) — 6,400 total
After SMOTE:   5,096 Stayed (50.0%) | 5,096 Churned (50.0%) — 10,192 total
```

Val and test retain 20.4% real-world churn rate — metrics reflect actual business conditions.

### Production Considerations
- SMOTE is **training-time only** — never apply to inference data.
- `k_neighbors=5` and `sampling_strategy='auto'` should be configurable pipeline parameters.

---

## Model Comparison on Validation Set

### Notebook Header Description
> *"Course-approved models are trained on the SMOTE-balanced training data and compared on the untouched validation set. ROC-AUC is the primary comparison metric because churn ranking quality matters under class imbalance; F1, precision, and recall are also reported to show threshold behavior."*

### Validation Results

| Model | Accuracy | F1 (Binary) | Recall | ROC-AUC | Train Time |
|---|---|---|---|---|---|
| **Random Forest** | 0.8606 | 0.6265 | 0.5736 | **0.8535** | 2.09s |
| **Gradient Boosting** | 0.8506 | 0.6271 | 0.6166 | **0.8535** | 2.34s |
| Decision Tree | 0.7887 | 0.5711 | 0.6902 | 0.8259 | 0.05s |
| KNN | 0.7575 | 0.5435 | 0.7086 | 0.7940 | 0.03s |
| Logistic Regression | 0.7031 | 0.4809 | 0.6748 | 0.7625 | 0.06s |

**Winner: Random Forest** — tied with Gradient Boosting on AUC; chosen for lower training time and feature-importance interpretability.

> **Note on train times:** Block 8 uses `n_jobs=1` on the Random Forest instance (Windows joblib guard — see Block 9 below). The 2.09s RF time reflects serial execution.

### Why ROC-AUC as Primary Metric?
AUC is threshold-independent — it measures the model's ability to rank churners above non-churners across all possible thresholds. For imbalanced data, accuracy is misleading: a model predicting all 0s achieves 79.6% accuracy without learning anything.

### Why KNN Works Here
KNN is a distance-based algorithm — valid only when all features share the same scale. `StandardScaler` in the Preprocessing Pipeline ensures all 11 features are z-score normalized before KNN sees them.

### f-string Safety Fix Applied
```python
# WRONG — SyntaxError: format spec cannot contain conditional expression:
print(f'AUC={auc:.4f if auc else "N/A"}')

# CORRECT — extract conditional before the f-string:
auc_str = f'{auc:.4f}' if auc is not None else 'N/A'
print(f'AUC={auc_str}')
```

### Production Considerations
- Replace `print()` with `mlflow.log_metric()` (or equivalent) to persist experiment results.
- The `models` dict should be loaded from a config file to allow algorithm swaps without code changes.

---

## Hyperparameter Tuning with GridSearchCV

### Notebook Header Description
> *"Only the selected Random Forest is tuned. GridSearchCV uses cross-validation on the training data, and the tuned estimator is checked on validation data before the final test evaluation. Test metrics are not used to choose hyperparameters."*

### Parameter Grid
```python
param_grid_rf = {
    'n_estimators':    [100, 200],      # 2 options
    'max_depth':       [None, 10, 20],  # 3 options
    'min_samples_leaf':[1, 5],          # 2 options
    'max_features':    ['sqrt']         # 1 option (standard for classification)
}
# 2 × 3 × 2 × 1 = 12 combinations × 5 folds = 60 fits
```

### Windows / joblib Compatibility — `n_jobs=1`
```python
# Both the model and GridSearchCV use n_jobs=1 on Windows:
tuned_model = RandomForestClassifier(..., n_jobs=1)
grid_search = GridSearchCV(..., n_jobs=1)
```
On Windows, `n_jobs=-1` (all cores) inside a Jupyter kernel triggers `TerminatedWorkerError` because of the OS's process-forking model. Setting `n_jobs=1` forces serial execution — slower but stable. **In a Linux/Docker production environment, restore `n_jobs=-1` for full parallelism.**

### Results
```
Best parameters:   max_depth=20, max_features='sqrt', min_samples_leaf=1, n_estimators=200
Cross-val ROC-AUC: 0.9678  (on SMOTE-balanced train set — inflated by balanced distribution)
Validation AUC:    0.8546  (on real-world-imbalanced val set — report this, not the CV score)
```

### Hyperparameter Interpretation

| Parameter | Best Value | Meaning |
|---|---|---|
| `n_estimators=200` | More trees | Reduces variance; worth the extra compute |
| `max_depth=20` | Deep trees | Captures complex patterns; controlled by min_samples_leaf |
| `min_samples_leaf=1` | No leaf regularization | Fine grain; paired safely with max_depth=20 |
| `max_features='sqrt'` | √11 ≈ 3 features/split | Decorrelates trees; standard for classification |

### Production Considerations
- Store `grid_search.best_params_` in a model registry alongside the serialized estimator.
- **Do not report CV AUC (0.9678) as the production metric** — it is inflated by SMOTE balance. Report **test set AUC (0.8532)**.
- Restore `n_jobs=-1` in production Linux environments for parallel fitting.

---

## Final Test Set Evaluation

### Notebook Header Description
> *"The locked test set is evaluated after model comparison and tuning are complete. Accuracy, F1, ROC-AUC, precision, recall, classification report, confusion matrix, and ROC curve are reported as the final unbiased estimate of model performance."*

### Final Results

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.8532** |
| Accuracy | 0.8556 |
| F1 (Binary) | 0.6209 |
| F1 (Macro) | 0.7568 |
| Recall (Churn) | 0.5966 |
| Precision (Churn) | 0.6478 |

**AUC floor assertion (leakage sentinel):**
```python
assert auc > 0.80
```

### Confusion Matrix Interpretation
```
                 Predicted Stayed | Predicted Churned
Actual Stayed         TN          |        FP
Actual Churned        FN          |        TP
```
- **False Negatives (FN)** — missed churners → direct revenue loss (highest business cost)
- **False Positives (FP)** — unnecessary retention offers → wasted budget (lower cost)

**Business decision:** If the cost of losing a customer >> retention offer cost, lower the decision threshold from 0.5 to 0.3–0.4 to improve Recall at the expense of Precision.

### Fallback Guard
```python
if 'best_rf' not in globals():
    best_rf = RandomForestClassifier(n_estimators=100, max_depth=20, ..., n_jobs=1)
    best_rf.fit(X_train_smote, y_train_smote)
```
If GridSearchCV was skipped, this cell still produces valid results. In production, replace with `best_rf = joblib.load('model.pkl')`.

### `test_metrics` Dict Reused Downstream
```python
test_metrics = {'ROC-AUC': ..., 'F1 (Binary)': ..., ...}
```
Block 11 reads `test_metrics['F1 (Binary)']` rather than calling `best_rf.predict(X_test_df)` again — the test set is not re-evaluated for secondary purposes.

---

## Feature Importance & Model Insights

### Notebook Header Description
> *"Interprets the selected Random Forest after final evaluation. Feature importances explain which customer attributes most influence churn risk, and the train/validation/test F1 comparison checks whether the model appears overfit or underfit."*

### Top Feature Importances

| Rank | Feature | Business Interpretation |
|---|---|---|
| 1 | **Age** | Older customers (40–60) churn most — loyalty program priority |
| 2 | **NumOfProducts** | 3–4 products → paradoxically high churn — investigate satisfaction |
| 3 | **IsActiveMember** | Inactive members churn → engagement campaigns |
| 4 | **Balance** | High-balance churners are revenue-critical |
| 5 | **Geography_Germany** | 2× churn rate → localized retention strategy |

### Bias-Variance Analysis

```
Train F1:      ~0.98  (model trained on SMOTE-balanced data)
Validation F1:  0.62
Test F1:        0.62
```

The Train→Test gap (~0.36) is structurally expected because the model trains on 50/50 balanced data and is evaluated on 80/20 real-world data. **Val F1 ≈ Test F1 confirms no overfitting to the validation set.**

### `test_metrics` Guard in Block 11
```python
# Reuse Block 10's result; do not re-evaluate the test set:
test_f1 = (test_metrics['F1 (Binary)'] if 'test_metrics' in globals()
           else f1_score(y_test, best_rf.predict(X_test_df), average='binary'))
```
This guard matters in production pipelines where cells may execute out of order — it avoids an unnecessary second pass over the test set.

### `all_feature_names` Guard
```python
if 'all_feature_names' not in globals():
    _ohe_names = preprocessor.named_transformers_['ohe'].get_feature_names_out(...)
    all_feature_names = numeric_cols + list(_ohe_names) + binary_cols
```
Defensive pattern for out-of-order cell execution — a common Jupyter pitfall in exploratory sessions.

### Production Considerations
- Supplement Random Forest MDI importances with **SHAP values** for per-prediction explainability and regulators.
- If `Geography_Germany` persists as high-importance across retraining runs, consider a segment-specific sub-model.

---

## Reusable Pipeline Functions

### Notebook Header Description
> *"These helpers mirror the notebook workflow and include Doxygen-style docstrings so reviewers can see each function's contract. They are educational utilities, not a production package rewrite."*

### What Changed from Previous Version
The functions were previously named with a `cot_` prefix (`cot_missing_report`, `cot_evaluate_models`, etc.) and branded as "ENTERPRISE COT CHEAT SHEET — REUSABLE COMPONENTS". Both have been removed. The functions now carry clean domain names and Doxygen-style docstrings.

### Function Catalog

| Function | Signature | Returns | When to Use |
|---|---|---|---|
| `missing_report(df)` | `pd.DataFrame` | Missing value table | First health check on any dataset |
| `class_balance(y, labels)` | `pd.Series, list` | Distribution + ratio | Before deciding on SMOTE |
| `eda_numeric(df, cols, target, ncols)` | DataFrame + config | None (plots) | Feature exploration phase |
| `corr_heatmap(df, drop_cols, figsize)` | DataFrame + config | Correlation matrix | Multicollinearity check |
| `three_way_split(X, y, test_size, val_frac, seed)` | Features + target | 6-tuple | Any binary classification project |
| `evaluate_models(models_dict, X_tr, y_tr, X_va, y_va)` | Model dict + data | Metrics DataFrame | Model selection phase |
| `evaluate_final(model, X_te, y_te, model_name)` | Fitted model + test data | None (plots + prints) | Final evaluation — call ONCE |
| `feature_importance(model, feature_names, top_n)` | Fitted tree model | Sorted DataFrame | Post-training explainability |

### Docstring Format — Doxygen Style
```python
def evaluate_models(models_dict, X_tr, y_tr, X_va, y_va):
    """
    @brief Train candidate models and compare them on validation data.

    @details
    Fits each estimator on training data, evaluates on the validation split,
    and returns classification metrics sorted by ROC-AUC. This function must
    not be used with test data for model selection.

    @param models_dict  Mapping from model name to sklearn estimator.
    @param X_tr         Training feature matrix, post-SMOTE when applicable.
    @param y_tr         Training labels aligned to X_tr.
    @param X_va         Validation feature matrix with real class distribution.
    @param y_va         Validation labels aligned to X_va.

    @return Metrics DataFrame sorted by validation ROC-AUC descending.
    """
```

### Design Principles
1. **Self-contained** — no global variable dependencies
2. **Explicit parameters** — no hidden assumptions or globals read inside
3. **Returns data structures** — not just side effects, enabling downstream pipelines
4. **Doxygen `@brief / @param / @return`** — compatible with C++/Java tooling and autodoc generators
5. **No prefix convention** — function names reflect domain purpose, not project classification

### Production Path
```
Notebook functions
        ↓
Extract to  src/pipeline/utils.py
        ↓
Unit-test   pytest tests/test_utils.py
        ↓
Import in   training_script.py: from src.pipeline.utils import evaluate_models
        ↓
Package in  Docker image → deploy
```

---

## Leakage Audit

### Problem Being Solved
Data leakage is the most common cause of inflated model performance. A model that cheats by seeing future information during training appears excellent in development but fails catastrophically in production.

### Five Checks — Updated from Previous Four

The audit now runs **5 checks** (previously 4) and writes a report file via `pathlib`.

---

**Check 1 — Scaler fitted only on X_train**
```python
max_drift = abs(X_train[numeric_cols].mean().values - scaler.mean_).max()
assert max_drift < 0.001   # PASS: 0.000000
```
Verifies the `StandardScaler`'s internal means exactly match `X_train` means.

---

**Check 2 — Val/Test class rates match the original dataset rate (updated)**

Previous version hardcoded `0.204` as the threshold. The current version computes the rate dynamically:
```python
original_churn_rate = y.mean()   # computed from the full dataset (0.2037)
val_drift  = abs(y_val.mean()  - original_churn_rate)
test_drift = abs(y_test.mean() - original_churn_rate)
assert val_drift  < 0.01   # PASS: drift = 0.0000
assert test_drift < 0.01   # PASS: drift = 0.0002
```
This is more robust — if the dataset's base rate changes across data versions, the check self-adjusts.

---

**Check 3 — SMOTE only touched training data (extended)**
```python
assert len(X_val_df)  == expected_val_rows    # PASS: 1,600
assert len(X_test_df) == expected_test_rows   # PASS: 2,000
assert len(X_train_smote) > len(X_train_df)   # NEW: confirms SMOTE actually ran
```
The third assertion is new — it confirms that SMOTE produced more rows than the original training set, ruling out a silent no-op.

---

**Check 4 — Manual / code-scan inspection**
```
X_test_df and y_test are absent from model comparison and tuning cells  PASS
```

---

**Check 5 — Final test ROC-AUC floor (new)**
```python
final_auc = test_metrics['ROC-AUC']   # reuses Block 10's result
assert final_auc > 0.80               # PASS: 0.8532
```
This gates the audit report on minimum acceptable production performance. If AUC drops below 0.80 after any retraining, the pipeline fails immediately.

---

### Report File Output (new)
```python
from pathlib import Path
Path('leakage_audit_report.txt').write_text('\n'.join(audit_lines) + '\n', encoding='utf-8')
```
The audit now writes `leakage_audit_report.txt` alongside the notebook. This file can be picked up by CI/CD systems as a pipeline artifact.

**Sample report output:**
```
=== LEAKAGE AUDIT REPORT ===
Notebook : bank_churn_ml_pipeline_FINAL.ipynb
1. Scaler mean drift from X_train means: 0.000000  PASS
2. Original churn rate: 0.2037
   y_val mean:  0.2037  (drift=0.0000)  PASS
   y_test mean: 0.2035  (drift=0.0002)  PASS
3. X_train_smote rows: 10,192  (training data only)
   X_val_df rows:      1,600   PASS
   X_test_df rows:     2,000   PASS
4. Manual check: X_test_df and y_test absent from model comparison and tuning cells  PASS
5. Final test ROC-AUC: 0.8532  (floor > 0.80)  PASS
=== LEAKAGE AUDIT PASSED ===
```

### Production Integration
- Run `audit.py` as a **CI/CD gate** before any model is promoted. If any assertion fails, abort and alert.
- Store `leakage_audit_report.txt` as a pipeline artifact in MLflow or S3 alongside `model.pkl`.

---

## Final Summary Cell

A narrative markdown cell (`## Final Summary for Two-Page Report`) was added at the end of the notebook. It provides a self-contained prose summary suitable for a management or peer-review audience:

> *"The pipeline uses `Exited` as the churn target, drops identifier columns, and trains on a stratified 64/16/20 train/validation/test split with `SEED = 42`. The preprocessor is fit only on training data; validation and test are transformed with the train-fitted scaler/OHE. SMOTE is applied only to the transformed training set, while validation and test retain the real churn rate.*
>
> *Validation results select Random Forest for tuning because it provides strong ROC-AUC with practical interpretability. The tuned Random Forest is evaluated on the locked test set only after model selection is complete. Reported final metrics include accuracy, F1, precision, recall, ROC-AUC, classification report, confusion matrix, ROC curve, feature importance, and an overfitting/underfitting check."*

This cell can be copy-pasted directly into a technical report or slide deck without modification.

---

## End-to-End Pipeline Flow

```
Raw CSV (10,000 rows × 14 cols)
        │
        ▼
[Data Loading]         Load + validate schema, check nulls/duplicates
        │
        ▼
[EDA]                  Understand distributions, correlations, imbalance
        │
        ▼
[Feature Definition]   Drop identifiers → X (10 features), y (target)
        │
        ▼
[Split]                Stratified 64/16/20 → X_train, X_val, X_test
        │              (test set locked here)
        ▼
[Preprocessing]        ColumnTransformer fit on X_train only
                       → StandardScaler + OHE + passthrough = 11 features
                       → reset_index on all splits
        │
        ▼
[Feature Selection]    MI + chi2 scoring — informational, no features dropped
        │
        ▼
[SMOTE]                X_train_df only → 10,192 balanced training samples
                       (val/test untouched)
        │
        ▼
[Model Comparison]     5 approved models on X_val_df → select by ROC-AUC
                       → Winner: Random Forest (AUC 0.8535)
        │
        ▼
[Hyperparameter Tuning] GridSearchCV n_jobs=1 (Windows safe)
                        → best_rf: max_depth=20, n_estimators=200
        │
        ▼
[Final Evaluation]     X_test_df — ONE TIME → ROC-AUC 0.8532
                       → test_metrics dict stored for downstream reuse
        │
        ▼
[Explainability]       Feature importance + bias-variance check
                       → test_f1 read from test_metrics (no second test-set pass)
        │
        ▼
[Leakage Audit]        5 assertions → ALL PASS
                       → leakage_audit_report.txt written
        │
        ▼
[Final Summary]        Narrative summary cell for reports / presentations
```

---

## Production Deployment Checklist

| Step | Status | Notes |
|---|---|---|
| Serialize preprocessor | ⬜ | `joblib.dump(preprocessor, 'preprocessor.pkl')` |
| Serialize model | ⬜ | `joblib.dump(best_rf, 'model.pkl')` |
| Save feature name list | ⬜ | `all_feature_names` → `features.json` |
| Write inference script | ⬜ | Load pkl, `.transform()`, `.predict_proba()` |
| Add schema validation | ⬜ | `pandera` or `great_expectations` on incoming data |
| Set up model monitoring | ⬜ | Alert when rolling AUC < 0.80 |
| Integrate leakage audit into CI | ⬜ | `audit.py` as pipeline gate; store `leakage_audit_report.txt` as artifact |
| Restore `n_jobs=-1` in production | ⬜ | Linux/Docker env — safe and faster |
| Configure retraining schedule | ⬜ | Quarterly or drift-triggered |
| Parameterize hard-coded values | ⬜ | `SEED`, `COLS_TO_DROP`, `TARGET`, `param_grid_rf` → `config.yaml` |
| Threshold optimization | ⬜ | Business-driven: tune Recall vs Precision tradeoff |
| Add SHAP explainability | ⬜ | Per-prediction explanations for regulators |

---

## Change Log

| Version | Change |
|---|---|
| v1 | Initial guide — 4-check leakage audit, `cot_` prefix functions, `n_jobs=-1`, Block N headings |
| **v2 (current)** | Section headers match notebook (no Block N); `cot_` prefix removed; Doxygen docstrings; 5-check audit with dynamic churn rate and `leakage_audit_report.txt`; `n_jobs=1` Windows guard documented; `test_metrics` guard in Block 11; Final Summary cell added |

---

*Generated from `bank_churn_ml_pipeline_FINAL.ipynb` · Leakage Audit: PASSED · Test ROC-AUC: 0.8532*
