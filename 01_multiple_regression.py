"""
Multiple Linear Regression — Blood depletion quantification (regression)

REVIEWER CHANGES vs. original code (Models.ipynb, cells 9-19):
- [R1/R2 - DATA LEAKAGE] GroupKFold(groups=num_cochon) replaces KFold so all
  time-points from one piglet never appear in both train and test simultaneously.
- [R1/R2 - METRICS] Added MAE and back-transformed RMSE/MAE in actual mL.
  Original code reported MSE/RMSE on the StandardScaler-normalised scale (e.g. 0.46),
  which is not interpretable clinically. Now also reports values in mL.
- [R1 - AGREEMENT PLOT] Bland-Altman plot saved alongside real-vs-predicted scatter.
- BUG FIX — clipping: original code applied y_pred[y_pred<0]=0 in NORMALISED space,
  where 0 corresponds to the mean of the target (~503 mL), not 0 mL. This forced all
  predictions below the population mean up to 503 mL, creating a dense artefact band
  in the scatter plot. Clipping is now applied AFTER back-transforming to mL.
- No hyperparameter optimisation for linear regression (unchanged — none needed).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from utils import (
    load_data, make_full_df, get_group_kfold,
    regression_metrics, bland_altman_plot, real_vs_predicted_plot,
    print_summary, RESULTS_REG, FIGS_REG,
)

MODEL_NAME = "Multiple_Regression"


def run():
    df_features, y_reg, _, groups, _ = load_data()
    df = make_full_df(df_features, y_reg)

    # [R1/R2] GroupKFold — groups ensures no piglet spans train and test
    kfold = get_group_kfold(n_splits=5)

    results    = []
    y_true_all = []
    y_pred_all = []

    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df, groups=groups), start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]

        # Scale on train only — target is scaled together with features
        # (same approach as original code)
        scaler = StandardScaler()
        scaler.fit(train)
        train_scaled = pd.DataFrame(scaler.transform(train), columns=df.columns)
        test_scaled  = pd.DataFrame(scaler.transform(test),  columns=df.columns)

        X_train = train_scaled.drop(columns=["target"])
        X_test  = test_scaled.drop(columns=["target"])
        y_train = train_scaled["target"]
        y_test  = test_scaled["target"]

        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        # NO clip here — clipping in normalised space clips at the mean (~503 mL), not 0

        # [BUG FIX] Back-transform to mL FIRST, then clip at 0 mL
        target_idx  = list(df.columns).index("target")
        t_mean = scaler.mean_[target_idx]
        t_std  = scaler.scale_[target_idx]
        y_true_ml = y_test.values * t_std + t_mean
        y_pred_ml = y_pred        * t_std + t_mean
        y_pred_ml = np.clip(y_pred_ml, 0, None)  # clip at 0 mL, not 0 normalised

        results.append(regression_metrics(y_test, y_pred, y_true_ml, y_pred_ml, fold_k))

        y_true_all.extend(y_true_ml)
        y_pred_all.extend(y_pred_ml)

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_REG}{MODEL_NAME}_results.csv", index=False)
    print_summary(results_df, MODEL_NAME)

    y_true_ml = np.array(y_true_all)
    y_pred_ml = np.array(y_pred_all)

    # [R1] Bland-Altman agreement plot (new — requested by Reviewer 1)
    bland_altman_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                      f"{FIGS_REG}{MODEL_NAME}_bland_altman.png")

    real_vs_predicted_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                           f"{FIGS_REG}{MODEL_NAME}_real_vs_pred.png")

    print(f"\nResults saved to {RESULTS_REG}{MODEL_NAME}_results.csv")
    print(f"Figures saved to {FIGS_REG}")


if __name__ == "__main__":
    run()
