"""
Random Forest Regressor — Blood depletion quantification (regression)

REVIEWER CHANGES vs. original code (Models.ipynb, cells 33-43):
- [R1/R2 - DATA LEAKAGE] GroupKFold(groups=num_cochon) replaces KFold.
  Original: KFold on 527 rows → same piglet's measurements in train+test.
  Fixed:    GroupKFold ensures all rows of one piglet stay in the same fold.
- [R1/R2 - METRICS] Added MAE and RMSE/MAE in actual mL.
  Original RMSE = 0.53 (normalised). Now also reports ~212 mL.
- BUG FIX — clipping: original code clipped y_pred at 0 in normalised space
  (= the target mean ~503 mL, not 0 mL). Clipping is now applied after
  back-transforming to mL.
- [R1 - AGREEMENT PLOT] Bland-Altman plot added.
- Hyperparameters: best found by Bayesian optimisation (100 trials, Optuna TPE).
  n_estimators=492, max_depth=16, min_samples_split=2  [R²=0.710 on original folds]
  NOTE: Results will differ from the paper because GroupKFold prevents leakage.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from utils import (
    load_data, make_full_df, get_group_kfold,
    regression_metrics, bland_altman_plot, real_vs_predicted_plot,
    print_summary, RESULTS_REG, FIGS_REG,
)

MODEL_NAME = "Random_Forest"

# Best hyperparameters from Bayesian optimisation (random_forest_optimizer.csv)
# [R1/R2] These were found with the original (leaky) KFold — values may shift
#         when re-optimised under GroupKFold, but we keep them here to reproduce
#         the original paper results as a baseline before the corrected analysis.
BEST_PARAMS = dict(
    n_estimators=492,
    max_depth=16,
    min_samples_split=2,
    random_state=42,
)


def run():
    df_features, y_reg, _, groups, _ = load_data()
    df = make_full_df(df_features, y_reg)

    kfold = get_group_kfold(n_splits=5)  # [R1/R2] GroupKFold by piglet

    results    = []
    y_true_all = []
    y_pred_all = []
    importances_all = []

    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df, groups=groups), start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]

        scaler = StandardScaler()
        scaler.fit(train)
        train_scaled = pd.DataFrame(scaler.transform(train), columns=df.columns)
        test_scaled  = pd.DataFrame(scaler.transform(test),  columns=df.columns)

        X_train = train_scaled.drop(columns=["target"])
        X_test  = test_scaled.drop(columns=["target"])
        y_train = train_scaled["target"]
        y_test  = test_scaled["target"]

        model = RandomForestRegressor(**BEST_PARAMS)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        # NO clip in normalised space — would clip at mean (~503 mL), not 0 mL

        # [BUG FIX] Back-transform to mL first, then clip at 0 mL
        target_idx = list(df.columns).index("target")
        t_mean = scaler.mean_[target_idx]
        t_std  = scaler.scale_[target_idx]
        y_true_ml = y_test.values * t_std + t_mean
        y_pred_ml = y_pred        * t_std + t_mean
        y_pred_ml = np.clip(y_pred_ml, 0, None)

        results.append(regression_metrics(y_test, y_pred, y_true_ml, y_pred_ml, fold_k))

        # Feature importances (unchanged from original code)
        importances_all.append(
            pd.Series(model.feature_importances_, index=X_train.columns, name=f"fold_{fold_k}")
        )

        y_true_all.extend(y_true_ml)
        y_pred_all.extend(y_pred_ml)

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_REG}{MODEL_NAME}_results.csv", index=False)
    print_summary(results_df, MODEL_NAME)

    # Feature importances table
    imp_df = pd.concat(importances_all, axis=1)
    imp_df["mean"] = imp_df.mean(axis=1)
    imp_df.sort_values("mean", ascending=False, inplace=True)
    imp_df.to_csv(f"{RESULTS_REG}{MODEL_NAME}_feature_importance.csv")
    print("\nTop 5 features by importance:")
    print(imp_df["mean"].head(5).to_string())

    y_true_ml = np.array(y_true_all)
    y_pred_ml = np.array(y_pred_all)

    bland_altman_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                      f"{FIGS_REG}{MODEL_NAME}_bland_altman.png")
    real_vs_predicted_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                           f"{FIGS_REG}{MODEL_NAME}_real_vs_pred.png")

    print(f"\nResults saved to {RESULTS_REG}{MODEL_NAME}_results.csv")


if __name__ == "__main__":
    run()
