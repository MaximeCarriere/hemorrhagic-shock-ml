# Code Reviews — Revised ML Pipeline

Revised code addressing all reviewer comments. Run everything from **inside this folder**.

## Folder structure

```
Code_Reviews/
├── utils.py                        # Shared: data loading, GroupKFold, metrics, plots
├── 00_run_all.py                   # Run all models sequentially + summary tables
│
├── 01_multiple_regression.py       # MCM — linear regression (regression)
├── 02_random_forest.py             # RF  — Random Forest (regression)
├── 03_svm.py                       # SVM — Support Vector Regressor
├── 04_xgboost.py                   # XGB — XGBoost (best model in paper)
├── 05_knn.py                       # KNN — K-Nearest Neighbors (regression)
├── 06_mlp.py                       # MLP — Neural network (regression)
├── 07_ensemble.py                  # Ensemble — XGB meta-learner stacking all 6
│
├── 08_cat_logistic_regression.py   # Logistic regression (classification)
├── 09_cat_random_forest.py         # RF classifier
├── 10_cat_svm.py                   # SVC classifier
├── 11_cat_xgboost.py               # XGBoost classifier
├── 12_cat_knn.py                   # KNN classifier
├── 13_cat_mlp.py                   # MLP classifier
│
├── results/
│   ├── regression/                 # *_results.csv + feature importances
│   └── categorical/                # *_results.csv
└── figures/
    ├── regression/                 # Bland-Altman + real-vs-predicted per model
    └── categorical/
```

## How to run

```bash
cd /path/to/Cochon/Code_Reviews
python 00_run_all.py          # runs everything
# or individually:
python 04_xgboost.py
```

---

## What changed vs. the original notebooks — Reviewer summary

### [R1 + R2] DATA LEAKAGE — most important fix

**Problem:** Original code used `KFold(n_splits=5, shuffle=True)` on 527 rows from
35 piglets (~15 measurements per piglet). The same animal's data appeared in both
train and test within the same fold — the model partially "recognised" animals it
had already seen, inflating all reported R² values.

**Fix:** `GroupKFold(n_splits=5, groups=num_cochon)` in every model. All time-points
from any one piglet are kept entirely in either the train set or the test set.

```python
# BEFORE (original)
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
kfold.split(df_dummy)

# AFTER (revised)
from sklearn.model_selection import GroupKFold
kfold = GroupKFold(n_splits=5)
kfold.split(df, groups=piglet_ids)
```

> **Note:** Reported R² values will be lower than in the paper. This reflects true
> generalisation to unseen animals, which is the clinically relevant metric.

---

### [R1 + R2] METRICS — MAE and mL-scale errors

**Problem:** Original code saved only R², MSE, RMSE on the StandardScaler-normalised
target. RMSE = 0.46 is uninterpretable clinically. The paper discussion converted this
informally to "150–250 mL" but never reported it formally.

**Fix:** Every model now computes and saves:

| Column | Description |
|--------|-------------|
| `r2` | R² (unchanged) |
| `mse` | MSE on normalised scale (unchanged) |
| `rmse` | RMSE on normalised scale (unchanged) |
| `mae` | MAE on normalised scale (**new**) |
| `rmse_ml` | RMSE in actual mL (**new**, for reviewers) |
| `mae_ml` | MAE in actual mL (**new**, for reviewers) |

---

### [R1] AGREEMENT PLOTS — Bland-Altman

**Problem:** Reviewer 1 specifically requested "calibration or agreement plots" with
errors in mL. No such plots existed in the original code.

**Fix:** Every regression model saves two figures:
- `*_bland_altman.png` — Bland-Altman plot with bias and 95% limits of agreement in mL
- `*_real_vs_pred.png` — Actual vs. predicted scatter in mL

---

### [R2] THRESHOLD — 500 mL vs 518.75 mL

**Problem:** The paper states 500 mL (= 15 mL/kg) as the abundant blood loss cutoff.
The original `Models_Categorical.ipynb` used `median of non-zero depletion values =
518.75 mL` — a discrepancy that was never acknowledged.

**Fix:** `ABUNDANT_THRESHOLD_ML = 500.0` hardcoded in `utils.py` with a comment
explaining the choice and source (paper Methods, secondary endpoint section).

---

### Unchanged from original

- All 6 regression model architectures (RF, KNN, MLP, MCM, XGB, SVM)
- All 5 classification model architectures
- Bayesian hyperparameter optimisation results (best params from existing CSV files)
- StandardScaler applied to train fold only, then applied to test
- Clipping predictions at 0 (no negative blood loss)
- 5-fold structure

---

## Results interpretation note for reviewers

Because GroupKFold with only 35 piglets and 5 folds means each test fold has ~7 animals
(~105 measurements), the variance of performance metrics across folds will be higher
than with the original approach. This is expected and honest — it reflects the small
sample size, which should be stated explicitly in the revised paper.
