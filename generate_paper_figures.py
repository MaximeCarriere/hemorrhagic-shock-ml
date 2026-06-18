"""
Reproduce paper Figures 2, 3, 4 using revised GroupKFold results.

Run AFTER apply_new_params.py has completed.
Saves all figures to figures/paper/
"""

import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import sem
from scipy.ndimage import uniform_filter1d

from scipy.stats import pearsonr as scipy_pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, roc_curve, auc as auc_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
import xgboost as xgb

from utils import load_data, make_full_df, get_group_kfold

os.makedirs("figures/paper", exist_ok=True)
OPTUNA_DIR = "results/optuna/"

# ── Colour palette matching the paper ──────────────────────────────────────────
MODEL_COLORS = {
    "Random Forest":      "#E63946",  # red
    "KNeighbor":          "#F4A261",  # orange/yellow
    "MLP":                "#2DC653",  # green
    "Multi-Correlation":  "#48CAE4",  # teal
    "XGBoost":            "#4361EE",  # blue
    "SVM":                "#7B2D8B",  # purple
    "Ensemble":           "#F72585",  # pink/magenta
}


def load_params(name):
    path = OPTUNA_DIR + name + "_best_params.json"
    with open(path) as f:
        p = json.load(f)
    p.pop("_best_value", None)
    return p


# ── COLLECT ALL PREDICTIONS (regression) ──────────────────────────────────────
def collect_regression_predictions(df, groups, models_dict):
    """
    Run GroupKFold for each model, return dict:
      {model_name: {"y_true": [...], "y_pred": [...], "fold": [...]}}
    """
    kfold = get_group_kfold(5)
    splits = list(kfold.split(df, groups=groups))

    all_preds = {name: {"y_true": [], "y_pred": [], "fold": []} for name in models_dict}

    for fold_k, (train_idx, test_idx) in enumerate(splits, start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        scaler = StandardScaler()
        scaler.fit(train)
        tr = pd.DataFrame(scaler.transform(train), columns=df.columns)
        te = pd.DataFrame(scaler.transform(test),  columns=df.columns)
        X_tr, y_tr = tr.drop(columns=["target"]), tr["target"]
        X_te, y_te = te.drop(columns=["target"]), te["target"]

        ti = list(df.columns).index("target")
        t_mean, t_std = scaler.mean_[ti], scaler.scale_[ti]

        for name, model_fn in models_dict.items():
            m = model_fn()
            m.fit(X_tr, y_tr)
            y_pred = m.predict(X_te)
            y_true_ml = y_te.values * t_std + t_mean
            y_pred_ml = np.clip(y_pred * t_std + t_mean, 0, None)
            all_preds[name]["y_true"].extend(y_true_ml)
            all_preds[name]["y_pred"].extend(y_pred_ml)
            all_preds[name]["fold"].extend([fold_k] * len(y_true_ml))

        print(f"  Fold {fold_k} done", flush=True)

    return all_preds


def collect_classification_predictions(df, groups, models_dict):
    """
    Return dict: {model_name: {"y_true": [], "y_pred_proba": [], "fold": []}}
    """
    kfold = get_group_kfold(5)
    splits = list(kfold.split(df, groups=groups))

    all_preds = {name: {"y_true": [], "y_pred_proba": [], "fold": []} for name in models_dict}

    for fold_k, (train_idx, test_idx) in enumerate(splits, start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        X_tr, y_tr = train.drop(columns=["target"]), train["target"]
        X_te, y_te = test.drop(columns=["target"]),  test["target"]
        scaler = StandardScaler()
        scaler.fit(X_tr)
        X_tr_sc = scaler.transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        for name, model_fn in models_dict.items():
            m = model_fn()
            m.fit(X_tr_sc, y_tr)
            y_proba = m.predict_proba(X_te_sc)[:, 1]
            all_preds[name]["y_true"].extend(y_te.values)
            all_preds[name]["y_pred_proba"].extend(y_proba)
            all_preds[name]["fold"].extend([fold_k] * len(y_te))

        print(f"  Fold {fold_k} done", flush=True)

    return all_preds


# ── FIGURE 2 — Real vs Predicted, all models overlaid ─────────────────────────
def figure2(all_preds, save_path="figures/paper/Figure2_real_vs_predicted.png"):
    """
    Scatter of predicted vs actual (mL) for all models, with per-model
    OLS regression line + 95% CI band. Matches paper Figure 2.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#EEF2F7")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="white", linewidth=0.8)

    for name, color in MODEL_COLORS.items():
        if name not in all_preds:
            continue
        y_true = np.array(all_preds[name]["y_true"])
        y_pred = np.array(all_preds[name]["y_pred"])

        ax.scatter(y_true, y_pred, alpha=0.25, s=12, color=color, zorder=2)

        # OLS regression line with CI
        coeffs = np.polyfit(y_true, y_pred, 1)
        x_line = np.linspace(y_true.min(), y_true.max(), 300)
        y_line = np.polyval(coeffs, x_line)

        # Bootstrap CI
        n = len(y_true)
        boot_lines = []
        rng = np.random.default_rng(42)
        for _ in range(200):
            idx = rng.integers(0, n, n)
            c = np.polyfit(y_true[idx], y_pred[idx], 1)
            boot_lines.append(np.polyval(c, x_line))
        boot_arr = np.array(boot_lines)
        lo, hi = np.percentile(boot_arr, [2.5, 97.5], axis=0)

        ax.plot(x_line, y_line, color=color, linewidth=1.8, zorder=3)
        ax.fill_between(x_line, lo, hi, color=color, alpha=0.15, zorder=2)

    ax.set_xlabel("Real Depletion (mL)", fontsize=13)
    ax.set_ylabel("Predicted Depletion (mL)", fontsize=13)
    ax.set_title("Real vs Predicted Values", fontsize=14, fontweight="bold")

    legend_handles = [Patch(color=c, label=n) for n, c in MODEL_COLORS.items()
                      if n in all_preds]
    ax.legend(handles=legend_handles, title="Model", fontsize=10,
              loc="upper left", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ── FIGURE 3 — R², MSE, RMSE, Error% over real values ────────────────────────
def rolling_metrics(y_true, y_pred, window_ml=200):
    """
    Reproduce original paper Figure 3 exactly.
    For each unique actual value val, take all points where val <= real <= val+200 mL,
    compute Pearson r (labelled R² in paper), MSE, RMSE, and mean absolute % error.
    """
    unique_vals = np.unique(y_true)
    x_vals = []
    r2_vals, mse_vals, rmse_vals, err_vals = [], [], [], []

    for val in unique_vals:
        mask = (y_true >= val) & (y_true <= val + window_ml)
        yt_w = y_true[mask]
        yp_w = y_pred[mask]
        if len(yt_w) < 5:
            continue
        try:
            r, _ = scipy_pearsonr(yt_w, yp_w)
        except Exception:
            continue
        mse = mean_squared_error(yt_w, yp_w)
        valid = yt_w > 0
        if valid.sum() == 0:
            continue
        err = np.mean(np.abs(yt_w[valid] - yp_w[valid]) / yt_w[valid]) * 100
        x_vals.append(val)
        r2_vals.append(r)
        mse_vals.append(mse)
        rmse_vals.append(np.sqrt(mse))
        err_vals.append(err)

    x = np.array(x_vals)
    return x, np.array(r2_vals), np.array(mse_vals), np.array(rmse_vals), np.array(err_vals)


def figure3(all_preds, save_path="figures/paper/Figure3_metrics_over_real_values.png"):
    """
    2×2 grid: R², MSE, RMSE (mL), Error% as function of actual blood loss.
    Matches paper Figure 3.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor("white")
    panel_labels = ["A.", "B.", "C.", "D."]
    titles = [
        "R² (Pearson r) over Real Values (Depletion mL)",
        "MSE over Real Values (Depletion mL)",
        "RMSE over Real Values (Depletion mL)",
        "Error (%) over Real Values (Depletion mL)",
    ]

    for ax, label, title in zip(axes.flat, panel_labels, titles):
        ax.set_facecolor("#EEF2F7")
        ax.grid(True, color="white", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.text(-0.07, 1.04, label, transform=ax.transAxes,
                fontsize=14, fontweight="bold")
        ax.set_xlabel("Real Values (Depletion mL)", fontsize=11)

    axes[0,0].set_ylabel("R²",        fontsize=11)
    axes[0,1].set_ylabel("MSE",       fontsize=11)
    axes[1,0].set_ylabel("RMSE",      fontsize=11)
    axes[1,1].set_ylabel("Error (%)", fontsize=11)

    legend_handles = []
    for name, color in MODEL_COLORS.items():
        if name not in all_preds:
            continue
        y_true = np.array(all_preds[name]["y_true"])
        y_pred = np.array(all_preds[name]["y_pred"])

        xt, r2v, msev, rmsev, errv = rolling_metrics(y_true, y_pred)

        for ax, vals in zip(axes.flat, [r2v, msev, rmsev, errv]):
            ax.plot(xt, vals, color=color, linewidth=1.4, alpha=0.85)

        legend_handles.append(Patch(color=color, label=name))

    axes[0,0].axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    axes[0,0].set_ylim(-1.0, 1.0)

    fig.legend(handles=legend_handles, title="Model", fontsize=10,
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               framealpha=0.9)
    plt.suptitle("", y=1.0)
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ── FIGURE 4 — ROC curves with standard error bands ──────────────────────────
def figure4(all_cat_preds, save_path="figures/paper/Figure4_ROC_curves.png"):
    """
    ROC curve per model, mean across folds with ±1 SD shaded band.
    Matches paper Figure 4.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.set_facecolor("#EEF2F7")
    ax.grid(True, color="white", linewidth=0.8)

    # Common FPR grid for interpolation
    mean_fpr = np.linspace(0, 1, 200)
    legend_handles = []

    cat_colors = {k: v for k, v in MODEL_COLORS.items() if k != "Ensemble"}

    for name, color in cat_colors.items():
        if name not in all_cat_preds:
            continue

        data = all_cat_preds[name]
        y_true_all = np.array(data["y_true"])
        y_proba_all = np.array(data["y_pred_proba"])
        folds = np.array(data["fold"])

        tprs = []
        aucs = []
        for fold_k in np.unique(folds):
            mask = folds == fold_k
            yt = y_true_all[mask]
            yp = y_proba_all[mask]
            if len(np.unique(yt)) < 2:
                continue
            fpr, tpr, _ = roc_curve(yt, yp)
            tprs.append(np.interp(mean_fpr, fpr, tpr))
            tprs[-1][0] = 0.0
            aucs.append(auc_score(fpr, tpr))

        mean_tpr = np.mean(tprs, axis=0)
        mean_tpr[-1] = 1.0
        std_tpr = np.std(tprs, axis=0)
        mean_auc = np.mean(aucs)

        ax.plot(mean_fpr, mean_tpr, color=color, linewidth=2.0,
                label=f"{name} (AUC={mean_auc:.2f})")
        ax.fill_between(mean_fpr,
                        np.clip(mean_tpr - std_tpr, 0, 1),
                        np.clip(mean_tpr + std_tpr, 0, 1),
                        color=color, alpha=0.15)

    ax.plot([0, 1], [0, 1], "r--", linewidth=1.5, label="Random (AUC=0.50)")
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("Receiver Operating Characteristic (ROC) Curve with Standard Error",
                 fontsize=13, fontweight="bold")
    ax.legend(title="Model", fontsize=10, loc="lower right", framealpha=0.9)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ── BONUS — Bland-Altman all models overlaid (new figure for reviewers) ───────
def figure_bland_altman_all(all_preds,
                             save_path="figures/paper/Figure_BlandAltman_all.png"):
    """
    Bland-Altman for all regression models on one figure.
    New figure — addresses Reviewer 1 request for agreement plots in mL.
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.patch.set_facecolor("white")

    model_order = list(MODEL_COLORS.keys())
    ax_flat = axes.flat

    for name, color in [(n, MODEL_COLORS[n]) for n in model_order if n in all_preds]:
        ax = next(ax_flat)
        ax.set_facecolor("#EEF2F7")
        ax.grid(True, color="white", linewidth=0.8)

        y_true = np.array(all_preds[name]["y_true"])
        y_pred = np.array(all_preds[name]["y_pred"])
        mean_v = (y_true + y_pred) / 2
        diff_v = y_pred - y_true
        md, sd = diff_v.mean(), diff_v.std()

        ax.scatter(mean_v, diff_v, alpha=0.3, s=10, color=color)
        ax.axhline(md,             color="red",  ls="--", lw=1.5,
                   label=f"Bias={md:.0f} mL")
        ax.axhline(md + 1.96 * sd, color="gray", ls=":",  lw=1.2,
                   label=f"+1.96SD={md+1.96*sd:.0f} mL")
        ax.axhline(md - 1.96 * sd, color="gray", ls=":",  lw=1.2,
                   label=f"−1.96SD={md-1.96*sd:.0f} mL")
        ax.set_title(name, fontsize=11, fontweight="bold", color=color)
        ax.set_xlabel("Mean (mL)", fontsize=9)
        ax.set_ylabel("Pred − Actual (mL)", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")

    # hide empty subplot
    for ax in ax_flat:
        ax.set_visible(False)

    plt.suptitle("Bland-Altman Agreement Plots — All Models", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ── SUPPLEMENTARY — Calibration plots (TRIPOD-AI requirement) ────────────────
def figure_calibration(all_cat_preds,
                        save_path="figures/paper/FigureS2_calibration_plots.png"):
    """
    Reliability diagram (calibration plot) for each classification model.
    Predicted probability vs. observed fraction of positives in 10 bins.
    Addresses TRIPOD-AI calibration requirement (Reviewer 2).
    """
    from sklearn.calibration import calibration_curve

    model_order = [n for n in MODEL_COLORS if n in all_cat_preds and n != "Ensemble"]
    n_models = len(model_order)
    ncols = 3
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 5 * nrows))
    fig.patch.set_facecolor("white")
    axes_flat = axes.flat

    for name in model_order:
        ax = next(axes_flat)
        ax.set_facecolor("#EEF2F7")
        ax.grid(True, color="white", linewidth=0.8)
        color = MODEL_COLORS[name]

        y_true = np.array(all_cat_preds[name]["y_true"])
        y_prob = np.array(all_cat_preds[name]["y_pred_proba"])

        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10,
                                                  strategy="quantile")

        ax.plot(prob_pred, prob_true, marker="o", color=color,
                linewidth=2, markersize=6, label=name)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.6, label="Perfect calibration")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xlabel("Mean predicted probability", fontsize=10)
        ax.set_ylabel("Observed fraction of positives", fontsize=10)
        ax.set_title(name, fontsize=11, fontweight="bold", color=color)
        ax.legend(fontsize=8)

    for ax in axes_flat:
        ax.set_visible(False)

    plt.suptitle("Calibration Plots — Classification Models", fontsize=14,
                 fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  Saved {save_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    df_features, y_reg, y_cat, groups, _ = load_data()
    df_reg = make_full_df(df_features, y_reg)
    df_cat = make_full_df(df_features, y_cat)

    # ── Build regression model factories from new params ──────────────────────
    def _mlp_reg():
        p = load_params("reg_mlp")
        layers = (p.pop("n1"), p.pop("n2"), p.pop("n3"), p.pop("n4"))
        return MLPRegressor(hidden_layer_sizes=layers, **p, max_iter=1000, random_state=42)

    reg_models = {
        "Multi-Correlation": LinearRegression,
        "Random Forest":     lambda: RandomForestRegressor(**load_params("reg_rf"), random_state=42),
        "SVM":               lambda: SVR(**load_params("reg_svm")),
        "XGBoost":           lambda: xgb.XGBRegressor(**load_params("reg_xgb"),
                                                       random_state=42, verbosity=0),
        "KNeighbor":         lambda: KNeighborsRegressor(**load_params("reg_knn")),
        "MLP":               _mlp_reg,
    }

    # Ensemble: meta-XGB on stacked base predictions
    def _ensemble():
        # placeholder — handled separately below
        pass

    print("\n=== Collecting regression predictions ===")
    all_reg = collect_regression_predictions(df_reg, groups, reg_models)

    # Add ensemble manually — run ensemble KFold inline
    print("\n=== Collecting ensemble predictions ===")
    kfold = get_group_kfold(5)
    ens_true, ens_pred = [], []
    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df_reg, groups=groups), start=1):
        train, test = df_reg.iloc[train_idx], df_reg.iloc[test_idx]
        scaler = StandardScaler()
        scaler.fit(train)
        tr = pd.DataFrame(scaler.transform(train), columns=df_reg.columns)
        te = pd.DataFrame(scaler.transform(test),  columns=df_reg.columns)
        X_tr, y_tr = tr.drop(columns=["target"]), tr["target"]
        X_te, y_te = te.drop(columns=["target"]), te["target"]
        ti = list(df_reg.columns).index("target")
        t_mean, t_std = scaler.mean_[ti], scaler.scale_[ti]

        base_tr, base_te = {}, {}
        for name, mf in reg_models.items():
            m = mf(); m.fit(X_tr, y_tr)
            base_tr[name] = m.predict(X_tr)
            base_te[name] = m.predict(X_te)

        meta = xgb.XGBRegressor(**load_params("reg_xgb"), random_state=42, verbosity=0)
        meta.fit(pd.DataFrame(base_tr), y_tr)
        y_pred_ens = meta.predict(pd.DataFrame(base_te))
        ens_true.extend(y_te.values * t_std + t_mean)
        ens_pred.extend(np.clip(y_pred_ens * t_std + t_mean, 0, None))
        print(f"  Ensemble fold {fold_k} done", flush=True)

    all_reg["Ensemble"] = {"y_true": ens_true, "y_pred": ens_pred, "fold": []}

    # ── Build classification model factories from new params ──────────────────
    def _mlp_cat():
        p = load_params("cat_mlp")
        layers = (p.pop("n1"), p.pop("n2"), p.pop("n3"), p.pop("n4"))
        return MLPClassifier(hidden_layer_sizes=layers, **p, max_iter=1000, random_state=42)

    cat_models = {
        "Multi-Correlation": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":     lambda: RandomForestClassifier(**load_params("cat_rf"), random_state=42),
        "SVM":               lambda: SVC(**load_params("cat_svm"), probability=True, random_state=42),
        "XGBoost":           lambda: xgb.XGBClassifier(**load_params("cat_xgb"),
                                                        random_state=42, verbosity=0,
                                                        use_label_encoder=False,
                                                        eval_metric="logloss"),
        "KNeighbor":         lambda: KNeighborsClassifier(**load_params("cat_knn")),
        "MLP":               _mlp_cat,
    }

    print("\n=== Collecting classification predictions ===")
    all_cat = collect_classification_predictions(df_cat, groups, cat_models)

    # ── Generate figures ───────────────────────────────────────────────────────
    print("\n=== Generating figures ===")
    figure2(all_reg)
    figure3(all_reg)
    figure4(all_cat)
    figure_bland_altman_all(all_reg)

    figure_calibration(all_cat)

    print("\nAll figures saved to figures/paper/")
