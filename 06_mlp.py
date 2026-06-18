"""
Multilayer Perceptron Regressor (MLP) — Blood depletion quantification

REVIEWER CHANGES vs. original code (Models.ipynb, cells 80-95):
- [R1/R2 - DATA LEAKAGE] GroupKFold(groups=num_cochon) replaces KFold.
- [R1/R2 - METRICS] Added MAE and RMSE/MAE in actual mL.
- [R1 - AGREEMENT PLOT] Bland-Altman plot added.
- Hyperparameters: best from Bayesian optimisation (MLP_optimizers.csv, 200 trials).
  4 hidden layers: (91, 194, 169, 118), activation='relu', solver='adam'  [R²=0.732]
"""

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from utils import (
    load_data, make_full_df, get_group_kfold,
    regression_metrics, bland_altman_plot, real_vs_predicted_plot,
    print_summary, RESULTS_REG, FIGS_REG,
)

MODEL_NAME = "MLP"

# Best hyperparameters from Bayesian optimisation (MLP_optimizers.csv)
# 4-layer architecture found across 200 Optuna TPE trials
BEST_PARAMS = dict(
    hidden_layer_sizes=(91, 194, 169, 118),
    activation="relu",
    solver="adam",
    max_iter=1000,
    random_state=42,
)


def run():
    df_features, y_reg, _, groups, _ = load_data()
    df = make_full_df(df_features, y_reg)

    kfold = get_group_kfold(n_splits=5)  # [R1/R2] GroupKFold by piglet

    results    = []
    y_true_all = []
    y_pred_all = []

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

        model = MLPRegressor(**BEST_PARAMS)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        # NO clip in normalised space — [BUG FIX] back-transform first

        target_idx = list(df.columns).index("target")
        t_mean = scaler.mean_[target_idx]
        t_std  = scaler.scale_[target_idx]
        y_true_ml = y_test.values * t_std + t_mean
        y_pred_ml = y_pred        * t_std + t_mean
        y_pred_ml = np.clip(y_pred_ml, 0, None)

        results.append(regression_metrics(y_test, y_pred, y_true_ml, y_pred_ml, fold_k))

        y_true_all.extend(y_true_ml)
        y_pred_all.extend(y_pred_ml)

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_REG}{MODEL_NAME}_results.csv", index=False)
    print_summary(results_df, MODEL_NAME)

    y_true_ml = np.array(y_true_all)
    y_pred_ml = np.array(y_pred_all)

    bland_altman_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                      f"{FIGS_REG}{MODEL_NAME}_bland_altman.png")
    real_vs_predicted_plot(y_true_ml, y_pred_ml, MODEL_NAME,
                           f"{FIGS_REG}{MODEL_NAME}_real_vs_pred.png")

    print(f"\nResults saved to {RESULTS_REG}{MODEL_NAME}_results.csv")


if __name__ == "__main__":
    run()
