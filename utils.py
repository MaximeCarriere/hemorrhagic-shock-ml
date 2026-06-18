"""
Shared utilities: data loading, GroupKFold setup, metrics, and plots.

REVIEWER CHANGES vs. original code:
- [R1/R2 - DATA LEAKAGE] Replaced KFold with GroupKFold(groups=num_cochon) so that
  all measurements from any one piglet stay entirely in train OR test for every fold.
  Original code used KFold on 527 rows from only 35 piglets (~15 rows/piglet), meaning
  the same animal appeared in both train and test sets — inflating reported performance.
- [R1/R2 - METRICS] Added MAE and RMSE/MAE in actual mL (back-transformed from
  StandardScaler) so reviewers can interpret error in clinically meaningful units.
- [R1 - AGREEMENT PLOT] Added Bland-Altman plot function as requested.
- [R2 - THRESHOLD] Fixed the 500 mL cutoff: original code used median of non-zero
  values (518.75 mL) while the paper stated 500 mL. Now using 500 mL consistently,
  matching the 15 mL/kg threshold stated in the Methods section.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

# ── PATHS ──────────────────────────────────────────────────────────────────────
DATA_PATH = "../value_to_improve_prediction.csv"
RESULTS_REG = "results/regression/"
RESULTS_CAT = "results/categorical/"
FIGS_REG    = "figures/regression/"
FIGS_CAT    = "figures/categorical/"

# ── THRESHOLD ──────────────────────────────────────────────────────────────────
# [R2 - THRESHOLD FIX] Paper states 500 mL = 15 mL/kg in a 31 kg piglet.
# Original code used median of non-zero values (518.75 mL). Fixed to 500 mL.
ABUNDANT_THRESHOLD_ML = 500.0

# ── DATA LOADING ───────────────────────────────────────────────────────────────
def load_data():
    """
    Load and prepare the dataset.

    Returns
    -------
    df_features : pd.DataFrame
        Feature matrix (16 variables, same as original code).
    y_reg : pd.Series
        Continuous blood depletion target in mL.
    y_cat : pd.Series
        Binary category: 1 = abundant (>500 mL), 0 = not abundant.
    groups : np.ndarray
        Piglet identifier (num_cochon) used as GroupKFold groups.
        [R1/R2] Kept separate so GroupKFold can prevent animal-level leakage.
    target_std_ml : float
        Std of the raw target in mL — used to back-transform scaled errors.
    """
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=["vol_depl (mL/kg)", "Unnamed: 0"])
    df_dummy = pd.get_dummies(df, columns=["sexe"], drop_first=True) * 1

    # [R1/R2 - DATA LEAKAGE] Save piglet IDs BEFORE dropping num_cochon
    groups = df_dummy["num_cochon"].values

    # Feature columns — identical to original code (cell 7 in Models.ipynb)
    feature_cols = [
        "poids", "diam_ao", "itv_moy", "itv_max", "itv_min",
        "dc_echo", "e", "e_a", "eprime", "e_eprime",
        "pas", "pad", "pam", "fc", "dc_picco", "sexe_M",
    ]
    df_features = df_dummy[feature_cols]

    y_reg = df_dummy["depletion mL"]
    target_std_ml = float(y_reg.std())  # [R1] used to convert scaled RMSE → mL

    # [R2 - THRESHOLD FIX] Binary label using 500 mL (paper-stated threshold)
    y_cat = (y_reg > ABUNDANT_THRESHOLD_ML).astype(int)

    return df_features, y_reg, y_cat, groups, target_std_ml


def make_full_df(df_features, y):
    """Concatenate features + target into one DataFrame for splitting."""
    return pd.concat([df_features, y.rename("target")], axis=1)


# ── CROSS-VALIDATION ───────────────────────────────────────────────────────────
def get_group_kfold(n_splits=5):
    """
    [R1/R2 - DATA LEAKAGE FIX]
    Return GroupKFold splitter. Must be called with groups=piglet_ids so that
    all time-points from a single animal stay in the same fold.

    Original code used: KFold(n_splits=5, shuffle=True, random_state=42)
    on 527 rows from 35 piglets → ~15 rows per piglet scattered across folds.
    """
    return GroupKFold(n_splits=n_splits)


# ── REGRESSION METRICS ─────────────────────────────────────────────────────────
def regression_metrics(y_true_sc, y_pred_sc, y_true_ml, y_pred_ml, fold_k):
    """
    Compute R², MSE, RMSE on the normalised scale (consistent with original code)
    and MAE, RMSE directly in mL on back-transformed values (for reviewers).

    [R1/R2] Added MAE and mL-scale metrics — original code only saved R², MSE, RMSE
    on the StandardScaler-normalised target.

    BUG FIX — clipping: original code clipped y_pred at 0 in NORMALISED space,
    where 0 = the mean of the target (~503 mL), NOT 0 mL. This forced all
    predictions below the population mean up to ~503 mL. Clipping is now applied
    after back-transforming to mL, and mL metrics are computed on those values.
    """
    r2   = r2_score(y_true_sc, y_pred_sc)
    mse  = mean_squared_error(y_true_sc, y_pred_sc)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true_sc, y_pred_sc)

    # [R1/R2] mL metrics computed directly in mL space (more accurate than rmse×std)
    rmse_ml = float(np.sqrt(mean_squared_error(y_true_ml, y_pred_ml)))
    mae_ml  = float(mean_absolute_error(y_true_ml, y_pred_ml))

    return {
        "fold":    fold_k,
        "r2":      r2,
        "mse":     mse,
        "rmse":    rmse,
        "mae":     mae,
        "rmse_ml": rmse_ml,
        "mae_ml":  mae_ml,
    }


# ── CLASSIFICATION METRICS ─────────────────────────────────────────────────────
def classification_metrics(y_true, y_pred, y_proba, fold_k):
    """
    Compute AUC-ROC, accuracy, F1, sensitivity, specificity, PPV, NPV, PLR, NLR.
    Already in the original Cat_res_tot_*_2CAT.csv files — kept unchanged.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    se   = tp / (tp + fn) if (tp + fn) else 0
    sp   = tn / (tn + fp) if (tn + fp) else 0
    ppv  = tp / (tp + fp) if (tp + fp) else 0
    npv  = tn / (tn + fn) if (tn + fn) else 0
    plr  = se / (1 - sp)  if (1 - sp)  else np.inf
    nlr  = (1 - se) / sp  if sp        else np.inf
    auc  = roc_auc_score(y_true, y_proba)

    return {
        "fold":     fold_k,
        "auc":      auc,
        "accuracy": accuracy_score(y_true, y_pred),
        "f1":       f1_score(y_true, y_pred),
        "sensitivity": se,
        "specificity": sp,
        "PPV": ppv, "NPV": npv, "PLR": plr, "NLR": nlr,
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    }


# ── PLOTS ──────────────────────────────────────────────────────────────────────
def bland_altman_plot(y_true_ml, y_pred_ml, model_name, save_path):
    """
    Bland-Altman agreement plot (real mL values).

    [R1] Requested by Reviewer 1: 'provide calibration or agreement plots'
    with errors expressed in mL.
    """
    mean_vals = (y_true_ml + y_pred_ml) / 2
    diff_vals = y_pred_ml - y_true_ml
    md   = diff_vals.mean()
    sd   = diff_vals.std()

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(mean_vals, diff_vals, alpha=0.4, s=20, color="steelblue")
    ax.axhline(md,         color="red",    ls="--", lw=1.5, label=f"Bias = {md:.0f} mL")
    ax.axhline(md + 1.96*sd, color="gray", ls=":",  lw=1.2, label=f"+1.96 SD = {md+1.96*sd:.0f} mL")
    ax.axhline(md - 1.96*sd, color="gray", ls=":",  lw=1.2, label=f"−1.96 SD = {md-1.96*sd:.0f} mL")
    ax.set_xlabel("Mean of actual and predicted blood loss (mL)", fontsize=12)
    ax.set_ylabel("Predicted − Actual (mL)", fontsize=12)
    ax.set_title(f"Bland-Altman — {model_name}", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def real_vs_predicted_plot(y_true_ml, y_pred_ml, model_name, save_path):
    """Scatter plot of actual vs. predicted values in mL."""
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(y_true_ml, y_pred_ml, alpha=0.35, s=20, color="steelblue")
    lims = [min(y_true_ml.min(), y_pred_ml.min()) - 50,
            max(y_true_ml.max(), y_pred_ml.max()) + 50]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual blood loss (mL)", fontsize=12)
    ax.set_ylabel("Predicted blood loss (mL)", fontsize=12)
    ax.set_title(f"Real vs. Predicted — {model_name}", fontsize=13)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def print_summary(results_df, model_name):
    """Print fold-level and mean ± std summary for regression results."""
    print(f"\n{'='*55}")
    print(f"  {model_name}")
    print(f"{'='*55}")
    print(results_df.to_string(index=False))
    means = results_df.drop(columns="fold").mean()
    stds  = results_df.drop(columns="fold").std()
    print("\nMean ± SD:")
    for col in means.index:
        unit = " mL" if col.endswith("_ml") else ""
        print(f"  {col:10s}: {means[col]:.4f} ± {stds[col]:.4f}{unit}")


def print_summary_cat(results_df, model_name):
    """Print fold-level and mean ± std summary for classification results."""
    print(f"\n{'='*55}")
    print(f"  {model_name} (categorical)")
    print(f"{'='*55}")
    num_cols = results_df.select_dtypes(include=np.number).columns.tolist()
    num_cols = [c for c in num_cols if c != "fold"]
    means = results_df[num_cols].mean()
    stds  = results_df[num_cols].std()
    print("Mean ± SD:")
    for col in num_cols:
        print(f"  {col:15s}: {means[col]:.4f} ± {stds[col]:.4f}")
