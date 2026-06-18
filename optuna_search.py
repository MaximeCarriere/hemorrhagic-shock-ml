"""
Bayesian hyperparameter search (Optuna TPE) with GroupKFold.

REASON FOR RERUN: The original hyperparameters (in random_forest_optimizer.csv etc.)
were found by optimising R² using KFold on measurement rows. With GroupKFold the
objective landscape is different — a param set that looks good on animal-leaky folds
may not be optimal when tested on truly unseen animals. We redo all searches here.

Saves best params as results/optuna/<model>_best_params.json
and full trial history as results/optuna/<model>_trials.csv
"""

import json, os, time
import numpy as np
import pandas as pd
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVR, SVC
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
import xgboost as xgb

from utils import load_data, make_full_df

OPTUNA_DIR = "results/optuna/"
N_TRIALS   = 100   # same as original paper
N_FOLDS    = 5

df_features, y_reg, y_cat, groups, _ = load_data()
df_reg = make_full_df(df_features, y_reg)
df_cat = make_full_df(df_features, y_cat)


# ── SHARED INNER CV LOOP ───────────────────────────────────────────────────────
def cv_score_reg(model_fn, df, metric="r2"):
    """5-fold GroupKFold mean R² for a regression model factory."""
    kfold = GroupKFold(n_splits=N_FOLDS)
    scores = []
    for train_idx, test_idx in kfold.split(df, groups=groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        scaler = StandardScaler()
        scaler.fit(train)
        tr = pd.DataFrame(scaler.transform(train), columns=df.columns)
        te = pd.DataFrame(scaler.transform(test),  columns=df.columns)
        X_tr, y_tr = tr.drop(columns=["target"]), tr["target"]
        X_te, y_te = te.drop(columns=["target"]), te["target"]
        m = model_fn()
        m.fit(X_tr, y_tr)
        scores.append(r2_score(y_te, m.predict(X_te)))
    return float(np.mean(scores))


def cv_score_cat(model_fn, df):
    """5-fold GroupKFold mean accuracy for a classifier factory."""
    kfold = GroupKFold(n_splits=N_FOLDS)
    scores = []
    for train_idx, test_idx in kfold.split(df, groups=groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        X_tr = train.drop(columns=["target"])
        X_te = test.drop(columns=["target"])
        y_tr, y_te = train["target"], test["target"]
        scaler = StandardScaler()
        scaler.fit(X_tr)
        X_tr_sc = scaler.transform(X_tr)
        X_te_sc = scaler.transform(X_te)
        m = model_fn()
        m.fit(X_tr_sc, y_tr)
        scores.append(accuracy_score(y_te, m.predict(X_te_sc)))
    return float(np.mean(scores))


def run_study(name, objective_fn, n_trials=N_TRIALS, timeout_per_trial=120):
    out_json = OPTUNA_DIR + name + "_best_params.json"
    if os.path.exists(out_json):
        print(f"  SKIP {name} — already done")
        return json.load(open(out_json))

    print(f"\n{'─'*55}")
    print(f"  Optimising: {name}  ({n_trials} trials, {timeout_per_trial}s/trial max)")
    print(f"{'─'*55}")
    t0 = time.time()
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective_fn, n_trials=n_trials,
                   timeout=timeout_per_trial * n_trials,
                   show_progress_bar=False)
    elapsed = time.time() - t0

    best = study.best_params
    best["_best_value"] = study.best_value
    out = OPTUNA_DIR + name + "_best_params.json"
    with open(out, "w") as f:
        json.dump(best, f, indent=2)

    trials_df = study.trials_dataframe()
    trials_df.to_csv(OPTUNA_DIR + name + "_trials.csv", index=False)

    print(f"  Best value : {study.best_value:.4f}")
    print(f"  Best params: {best}")
    print(f"  Time       : {elapsed/60:.1f} min")
    return best


# ═══════════════════════════════════════════════════════════════════════════════
# REGRESSION MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def obj_rf(trial):
    return cv_score_reg(lambda: RandomForestRegressor(
        n_estimators     = trial.suggest_int("n_estimators", 10, 500),
        max_depth        = trial.suggest_int("max_depth", 2, 16),
        min_samples_split= trial.suggest_int("min_samples_split", 2, 20),
        random_state=42,
    ), df_reg)

def obj_svm(trial):
    return cv_score_reg(lambda: SVR(
        kernel = trial.suggest_categorical("kernel", ["linear", "rbf"]),
        C      = trial.suggest_float("C", 1e-3, 10.0, log=True),
        gamma  = trial.suggest_float("gamma", 1e-3, 10.0, log=True),
    ), df_reg)

def obj_xgb(trial):
    return cv_score_reg(lambda: xgb.XGBRegressor(
        n_estimators    = trial.suggest_int("n_estimators", 100, 1000),
        learning_rate   = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth       = trial.suggest_int("max_depth", 2, 8),
        min_child_weight= trial.suggest_int("min_child_weight", 1, 6),
        random_state=42, verbosity=0,
    ), df_reg)

def obj_knn(trial):
    return cv_score_reg(lambda: KNeighborsRegressor(
        n_neighbors = trial.suggest_int("n_neighbors", 1, 50),
        weights     = trial.suggest_categorical("weights", ["uniform", "distance"]),
        p           = trial.suggest_int("p", 1, 2),
    ), df_reg)

def obj_mlp(trial):
    # Cap layer sizes — large lbfgs layers caused hours-long trials previously
    n1 = trial.suggest_int("n1", 16, 128)
    n2 = trial.suggest_int("n2", 16, 128)
    n3 = trial.suggest_int("n3", 16, 128)
    n4 = trial.suggest_int("n4", 16, 128)
    # Exclude lbfgs — too slow on this dataset size
    return cv_score_reg(lambda: MLPRegressor(
        hidden_layer_sizes = (n1, n2, n3, n4),
        activation = trial.suggest_categorical("activation", ["relu", "tanh"]),
        solver     = "adam",
        max_iter=500, random_state=42,
    ), df_reg)


# ═══════════════════════════════════════════════════════════════════════════════
# CATEGORICAL MODELS
# ═══════════════════════════════════════════════════════════════════════════════

def obj_cat_rf(trial):
    return cv_score_cat(lambda: RandomForestClassifier(
        n_estimators     = trial.suggest_int("n_estimators", 10, 500),
        max_depth        = trial.suggest_int("max_depth", 2, 16),
        min_samples_split= trial.suggest_int("min_samples_split", 2, 20),
        random_state=42,
    ), df_cat)

def obj_cat_svm(trial):
    return cv_score_cat(lambda: SVC(
        kernel     = trial.suggest_categorical("kernel", ["linear", "rbf"]),
        C          = trial.suggest_float("C", 1e-3, 10.0, log=True),
        gamma      = trial.suggest_float("gamma", 1e-3, 10.0, log=True),
        probability=True, random_state=42,
    ), df_cat)

def obj_cat_xgb(trial):
    return cv_score_cat(lambda: xgb.XGBClassifier(
        n_estimators    = trial.suggest_int("n_estimators", 100, 1000),
        learning_rate   = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth       = trial.suggest_int("max_depth", 2, 8),
        min_child_weight= trial.suggest_int("min_child_weight", 1, 6),
        random_state=42, verbosity=0, use_label_encoder=False, eval_metric="logloss",
    ), df_cat)

def obj_cat_knn(trial):
    return cv_score_cat(lambda: KNeighborsClassifier(
        n_neighbors = trial.suggest_int("n_neighbors", 1, 50),
        weights     = trial.suggest_categorical("weights", ["uniform", "distance"]),
        p           = trial.suggest_int("p", 1, 2),
    ), df_cat)

def obj_cat_mlp(trial):
    n1 = trial.suggest_int("n1", 16, 128)
    n2 = trial.suggest_int("n2", 16, 128)
    n3 = trial.suggest_int("n3", 16, 128)
    n4 = trial.suggest_int("n4", 16, 128)
    return cv_score_cat(lambda: MLPClassifier(
        hidden_layer_sizes = (n1, n2, n3, n4),
        activation = trial.suggest_categorical("activation", ["relu", "tanh"]),
        solver     = "adam",
        max_iter=500, random_state=42,
    ), df_cat)


# ═══════════════════════════════════════════════════════════════════════════════
# RUN ALL
# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  REGRESSION HYPERPARAMETER SEARCH")
    print("="*55)
    run_study("reg_rf",  obj_rf)
    run_study("reg_svm", obj_svm)
    run_study("reg_xgb", obj_xgb)
    run_study("reg_knn", obj_knn)
    run_study("reg_mlp", obj_mlp, n_trials=50)

    print("\n" + "="*55)
    print("  CATEGORICAL HYPERPARAMETER SEARCH")
    print("="*55)
    run_study("cat_rf",  obj_cat_rf)
    run_study("cat_svm", obj_cat_svm)
    run_study("cat_xgb", obj_cat_xgb)
    run_study("cat_knn", obj_cat_knn)
    run_study("cat_mlp", obj_cat_mlp, n_trials=50)

    print("\n\nAll done — best params saved to results/optuna/")
