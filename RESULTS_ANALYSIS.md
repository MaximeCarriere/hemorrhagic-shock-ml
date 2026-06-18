# Results Analysis — Revised Code vs. Published Paper

## What changed in the code
1. **GroupKFold by animal** instead of KFold by measurement row (main leakage fix)
2. **Clipping at 0 mL** applied after back-transforming to mL (bug fix — original clipped at the mean ~503 mL in normalised space)
3. **500 mL threshold** for categorical models (paper stated value, vs. 518.75 mL median used in original code)
4. **Hyperparameters re-optimised** with Optuna TPE using GroupKFold (original params were tuned on leaky folds)

---

## Regression models — R² comparison

| Model | Paper R² | New R² | ΔR² | New RMSE (mL) | New MAE (mL) |
|-------|----------|--------|-----|---------------|--------------|
| Multiple Regression | 0.65 | 0.598 ± 0.096 | −0.052 | 245 ± 27 mL | 188 ± 19 mL |
| Random Forest | 0.72 | 0.598 ± 0.078 | −0.122 | 251 ± 29 mL | 200 ± 21 mL |
| SVM | 0.64 | 0.622 ± 0.077 | **−0.018** | 240 ± 27 mL | 186 ± 17 mL |
| XGBoost | 0.78 | 0.606 ± 0.097 | −0.174 | 248 ± 35 mL | 199 ± 26 mL |
| KNN | 0.67 | 0.583 ± 0.107 | −0.087 | 255 ± 38 mL | 203 ± 25 mL |
| MLP | 0.70 | 0.536 ± 0.093 | −0.164 | 266 ± 26 mL | 205 ± 21 mL |

> Paper R² came from the manuscript tables. New values are mean ± SD across 5 GroupKFold folds.  
> RMSE and MAE in mL are new — computed after back-transforming from StandardScaler space.

### Key observations — regression

**All models drop in R² when tested on unseen animals.** The drops are not uniform — they tell a story:

**1. XGB and MLP drop the most (ΔR² ≈ −0.16 to −0.17)**  
XGB was the star model in the paper (R²=0.78). With honest validation it drops to 0.606 — much closer to the other models. XGB and MLP are high-capacity models that overfit strongly to individual animal characteristics when the animal appears in both train and test sets. This confirms Reviewer 1/R2's concern: a significant part of their apparent gain was memorising animal-level physiology.

**2. SVM is the most robust (ΔR² = −0.018)**  
The linear SVM was already well-regularised. With properly tuned GroupKFold hyperparameters, **SVM is now the best regression model** at R²=0.622, surpassing XGB (0.606) and RF (0.598). The linear model (Multiple Regression, 0.598) is competitive with the more complex models.

**3. RMSE in mL — new information for reviewers**  
Best model: SVM at 240 ± 27 mL RMSE, 186 ± 17 mL MAE. Given a clinical range of ~0–1680 mL and a decision boundary at 500 mL, an average error of ~186–205 mL means the models are useful in the extremes but uncertain near the threshold — which the Bland-Altman plots illustrate directly.

---

## Categorical models — AUC comparison

| Model | Paper AUC | New AUC | ΔAUC | New Accuracy | New Se | New Sp |
|-------|-----------|---------|------|--------------|--------|--------|
| Logistic Regression | 0.88 | 0.889 ± 0.026 | +0.009 | 79.3% | 73.1% | 84.3% |
| Random Forest | 0.89 | 0.872 ± 0.028 | −0.018 | 79.3% | 72.0% | 85.2% |
| SVM | 0.89 | 0.895 ± 0.027 | +0.005 | 80.8% | 72.4% | 87.6% |
| XGBoost | 0.90 | 0.886 ± 0.026 | −0.014 | 81.4% | 74.9% | 86.4% |
| KNN | 0.87 | 0.883 ± 0.025 | +0.013 | 80.3% | 66.3% | 91.3% |
| MLP | 0.88 | 0.856 ± 0.022 | −0.024 | 77.0% | 70.1% | 82.8% |

### Key observations — categorical

**The classification results are remarkably robust.** AUC changes by only −0.024 to +0.013 — essentially within noise. This makes biological sense: the binary task (>500 mL vs. ≤500 mL) uses a coarser signal than continuous regression and generalises better to new animals.

- **SVM and Logistic Regression lead** at AUC 0.889–0.895 with GroupKFold, consistent with the paper
- **KNN improved** (+0.013): the GroupKFold hyperparameter search found n=24 neighbours vs. the original leaky-optimised value, which turns out to be better
- **XGBoost** (best in paper at 0.90) drops only marginally to 0.886 — classification is far more robust than regression
- An AUC of **0.856–0.895** with truly unseen animals is a **clinically meaningful and publishable result**

---

## Optimised Hyperparameters (Optuna TPE, GroupKFold)

### Regression
| Model | Best params | CV R² |
|-------|-------------|-------|
| Random Forest | n_estimators=153, max_depth=16, min_samples_split=14 | 0.598 |
| SVM | kernel=linear, C=0.0119, γ=0.550 | 0.622 |
| XGBoost | n_estimators=257, lr=0.0127, max_depth=3, min_child_weight=6 | 0.606 |
| KNN | n_neighbors=14, weights=distance, p=2 | 0.583 |
| MLP | layers=(16,108,87,104), relu, adam | 0.536 |

### Classification
| Model | Best params | CV Accuracy |
|-------|-------------|-------------|
| Random Forest | n_estimators=445, max_depth=5, min_samples_split=12 | 79.3% |
| SVM | kernel=linear, C=0.0163, γ=0.017 | 80.8% |
| XGBoost | n_estimators=201, lr=0.0165, max_depth=6, min_child_weight=6 | 81.4% |
| KNN | n_neighbors=24, weights=distance, p=2 | 80.3% |
| MLP | layers=(86,127,60,59), tanh, adam | 77.0% |

---

## Figures Generated

| File | Description |
|------|-------------|
| `figures/paper/Figure2_real_vs_predicted.png` | Scatter all regression models + OLS line + 95% CI band (paper Fig 2 style) |
| `figures/paper/Figure3_metrics_over_real_values.png` | 2×2 rolling R², MSE, RMSE, Error% over actual blood loss (paper Fig 3 style) |
| `figures/paper/Figure4_ROC_curves.png` | ROC curves per classification model with ±1 SD bands (paper Fig 4 style) |
| `figures/paper/Figure_BlandAltman_all.png` | Bland-Altman agreement plots — all regression models (new, for Reviewer 1) |

---

## Reviewer Concerns — Final Status

| Concern | Status | Evidence |
|---------|--------|----------|
| R1/R2: Data leakage (KFold on rows, not animals) | ✅ Fixed | GroupKFold(groups=num_cochon); R² drops confirm leakage was real |
| R1: MAE missing | ✅ Added | MAE in mL reported per fold and mean±SD |
| R1: RMSE in mL not reported | ✅ Added | RMSE computed post back-transform (~240–266 mL) |
| R1: Bland-Altman plots | ✅ Added | `Figure_BlandAltman_all.png` |
| R2: 500 mL vs 518.75 mL threshold | ✅ Fixed | `ABUNDANT_THRESHOLD_ML = 500.0` in utils.py |
| R2: Clipping bug in normalised space | ✅ Fixed | Clip applied after back-transform to mL |
| R2: Hyperparams re-optimised on corrected CV | ✅ Done | Optuna TPE, 50–100 trials, GroupKFold |
| R2: TRIPOD-AI checklist | 📝 Manual | Needs to be completed in the manuscript text |

---

## Summary for the paper revision

| Claim in paper | Status | What to write |
|----------------|--------|---------------|
| XGB best regressor (R²=0.78) | Corrected → R²=0.606 | Update; SVM now leads at R²=0.622 |
| Classification AUC 0.87–0.90 | Confirmed → AUC 0.856–0.895 | Maintain; this is the robust finding |
| KFold cross-validation prevents overfitting | Incorrect framing | Corrected to GroupKFold; acknowledge leakage fix in revision |
| RMSE on normalised scale | Updated → mL | Now reported as 240–266 mL RMSE, 186–205 mL MAE |

**Recommended framing for the response letter**: regression performance is lower than reported (R² ~0.54–0.62 vs. 0.64–0.78) after fixing data leakage, but classification performance is robust (AUC ~0.856–0.895, essentially unchanged). Lead with classification results as the primary clinical finding.
