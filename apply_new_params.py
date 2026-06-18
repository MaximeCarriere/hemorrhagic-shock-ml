"""
Re-run all model evaluations using the newly optimised GroupKFold hyperparameters.
Run this after optuna_search.py has completed.

Usage: python apply_new_params.py
"""

import json, os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
import xgboost as xgb
import copy

from utils import (
    load_data, make_full_df, get_group_kfold,
    regression_metrics, classification_metrics,
    bland_altman_plot, real_vs_predicted_plot,
    print_summary, print_summary_cat,
    RESULTS_REG, RESULTS_CAT, FIGS_REG, FIGS_CAT,
)

OPTUNA_DIR = "results/optuna/"


def load_params(name):
    path = OPTUNA_DIR + name + "_best_params.json"
    with open(path) as f:
        p = json.load(f)
    p.pop("_best_value", None)
    return p


def run_regression(name, model_fn, df, groups, target_std_ml):
    kfold = get_group_kfold(5)
    results, y_true_all, y_pred_all = [], [], []

    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df, groups=groups), start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        scaler = StandardScaler()
        scaler.fit(train)
        tr = pd.DataFrame(scaler.transform(train), columns=df.columns)
        te = pd.DataFrame(scaler.transform(test),  columns=df.columns)
        X_tr, y_tr = tr.drop(columns=["target"]), tr["target"]
        X_te, y_te = te.drop(columns=["target"]), te["target"]

        m = model_fn()
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_te)

        ti = list(df.columns).index("target")
        t_mean, t_std = scaler.mean_[ti], scaler.scale_[ti]
        y_true_ml = y_te.values * t_std + t_mean
        y_pred_ml = np.clip(y_pred * t_std + t_mean, 0, None)

        results.append(regression_metrics(y_te, y_pred, y_true_ml, y_pred_ml, fold_k))
        y_true_all.extend(y_true_ml)
        y_pred_all.extend(y_pred_ml)

    df_res = pd.DataFrame(results)
    df_res.to_csv(f"{RESULTS_REG}{name}_results.csv", index=False)
    print_summary(df_res, name)

    y_tm, y_pm = np.array(y_true_all), np.array(y_pred_all)
    bland_altman_plot(y_tm, y_pm, name, f"{FIGS_REG}{name}_bland_altman.png")
    real_vs_predicted_plot(y_tm, y_pm, name, f"{FIGS_REG}{name}_real_vs_pred.png")
    return df_res


def run_classification(name, model_fn, df, groups):
    kfold = get_group_kfold(5)
    results = []

    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df, groups=groups), start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        X_tr, y_tr = train.drop(columns=["target"]), train["target"]
        X_te, y_te = test.drop(columns=["target"]),  test["target"]
        scaler = StandardScaler()
        scaler.fit(X_tr)
        X_tr_sc = scaler.transform(X_tr)
        X_te_sc = scaler.transform(X_te)

        m = model_fn()
        m.fit(X_tr_sc, y_tr)
        y_pred  = m.predict(X_te_sc)
        y_proba = m.predict_proba(X_te_sc)[:, 1]
        results.append(classification_metrics(y_te, y_pred, y_proba, fold_k))

    df_res = pd.DataFrame(results)
    df_res.to_csv(f"{RESULTS_CAT}{name}_results.csv", index=False)
    print_summary_cat(df_res, name)
    return df_res


if __name__ == "__main__":
    df_features, y_reg, y_cat, groups, target_std_ml = load_data()
    df_reg = make_full_df(df_features, y_reg)
    df_cat = make_full_df(df_features, y_cat)

    # ── REGRESSION ──────────────────────────────────────────────────────────────
    print("\n" + "="*55 + "\n  REGRESSION WITH NEW PARAMS\n" + "="*55)

    p = load_params("reg_rf")
    run_regression("Random_Forest", lambda: RandomForestRegressor(**p, random_state=42),
                   df_reg, groups, target_std_ml)

    p = load_params("reg_svm")
    run_regression("SVM", lambda: SVR(**p), df_reg, groups, target_std_ml)

    p = load_params("reg_xgb")
    run_regression("XGBoost", lambda: xgb.XGBRegressor(**p, random_state=42, verbosity=0),
                   df_reg, groups, target_std_ml)

    p = load_params("reg_knn")
    run_regression("KNN", lambda: KNeighborsRegressor(**p), df_reg, groups, target_std_ml)

    p = load_params("reg_mlp")
    layers = (p.pop("n1"), p.pop("n2"), p.pop("n3"), p.pop("n4"))
    run_regression("MLP", lambda: MLPRegressor(hidden_layer_sizes=layers,
                   **p, max_iter=1000, random_state=42), df_reg, groups, target_std_ml)

    run_regression("Multiple_Regression", LinearRegression, df_reg, groups, target_std_ml)

    # ── CATEGORICAL ─────────────────────────────────────────────────────────────
    print("\n" + "="*55 + "\n  CATEGORICAL WITH NEW PARAMS\n" + "="*55)

    run_classification("Logistic_Regression",
                       lambda: LogisticRegression(max_iter=1000, random_state=42),
                       df_cat, groups)

    p = load_params("cat_rf")
    run_classification("Cat_Random_Forest",
                       lambda: RandomForestClassifier(**p, random_state=42),
                       df_cat, groups)

    p = load_params("cat_svm")
    run_classification("Cat_SVM",
                       lambda: SVC(**p, probability=True, random_state=42),
                       df_cat, groups)

    p = load_params("cat_xgb")
    run_classification("Cat_XGBoost",
                       lambda: xgb.XGBClassifier(**p, random_state=42, verbosity=0,
                                                 use_label_encoder=False, eval_metric="logloss"),
                       df_cat, groups)

    p = load_params("cat_knn")
    run_classification("Cat_KNN", lambda: KNeighborsClassifier(**p), df_cat, groups)

    p = load_params("cat_mlp")
    layers = (p.pop("n1"), p.pop("n2"), p.pop("n3"), p.pop("n4"))
    run_classification("Cat_MLP",
                       lambda: MLPClassifier(hidden_layer_sizes=layers,
                                             **p, max_iter=1000, random_state=42),
                       df_cat, groups)

    print("\nAll done — results in results/regression/ and results/categorical/")
