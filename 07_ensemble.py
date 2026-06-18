"""
Ensemble model — XGBoost meta-learner stacking all 5 base regressors

REVIEWER CHANGES vs. original code (Models.ipynb, cells after XGBoost section):
- [R1/R2 - DATA LEAKAGE] GroupKFold replaces KFold throughout — both the inner
  base-model training and the meta-learner use the same animal-level fold splits.
  Original approach: each fold's base predictions were computed with leaky KFold,
  then fed to a second XGBoost. The leak propagated into the meta-learner too.
- [R1/R2 - METRICS] Added MAE and RMSE/MAE in actual mL.
- [R1 - AGREEMENT PLOT] Bland-Altman plot added.
- Architecture: predictions from RF, SVM, XGB, KNN, MLP fed into a second XGB.
  Meta-learner hyperparameters: best from ensemble_optimizers.csv.
  n_estimators=491, learning_rate=0.241, max_depth=3, min_child_weight=4
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from utils import (
    load_data, make_full_df, get_group_kfold,
    regression_metrics, bland_altman_plot, real_vs_predicted_plot,
    print_summary, RESULTS_REG, FIGS_REG,
)

MODEL_NAME = "Ensemble"

# Base model hyperparameters (from individual model optimisations)
BASE_MODELS = {
    "RF":  RandomForestRegressor(n_estimators=492, max_depth=16, min_samples_split=2, random_state=42),
    "SVM": SVR(kernel="linear", C=0.9999510064988154, gamma=0.7581637911246681),
    "XGB": xgb.XGBRegressor(n_estimators=845, learning_rate=0.08306845860691689,
                             max_depth=3, min_child_weight=1, random_state=42, verbosity=0),
    "KNN": KNeighborsRegressor(n_neighbors=14, weights="distance", p=1),
    "MLP": MLPRegressor(hidden_layer_sizes=(91, 194, 169, 118),
                        activation="relu", solver="adam", max_iter=1000, random_state=42),
    "MCM": LinearRegression(),
}

# Meta-learner hyperparameters (from ensemble_optimizers.csv)
META_PARAMS = dict(
    n_estimators=491,
    learning_rate=0.2413293244576496,
    max_depth=3,
    min_child_weight=4,
    random_state=42,
    verbosity=0,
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

        # Train each base model and collect predictions (no clip in scaled space)
        base_train_preds = {}
        base_test_preds  = {}
        for name, base_model in BASE_MODELS.items():
            import copy
            m = copy.deepcopy(base_model)
            m.fit(X_train, y_train)
            base_train_preds[name] = m.predict(X_train)
            base_test_preds[name]  = m.predict(X_test)

        # Meta-learner: XGBoost on stacked base predictions
        X_meta_train = pd.DataFrame(base_train_preds)
        X_meta_test  = pd.DataFrame(base_test_preds)

        meta_model = xgb.XGBRegressor(**META_PARAMS)
        meta_model.fit(X_meta_train, y_train)
        y_pred = meta_model.predict(X_meta_test)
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
