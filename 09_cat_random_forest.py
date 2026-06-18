"""
Random Forest Classifier — Blood loss classification (abundant vs. not abundant)

REVIEWER CHANGES vs. original code (Models_Categorical.ipynb, cells 45-57):
- [R1/R2 - DATA LEAKAGE] GroupKFold(groups=num_cochon) replaces KFold.
- [R2 - THRESHOLD FIX] 500 mL threshold (not 518.75 mL median).
- Hyperparameters: best from Cat_random_forest_optimizer_2CAT.csv.
  n_estimators=358, max_depth=7, min_samples_split=18  [accuracy=0.822]
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from utils import (
    load_data, make_full_df, get_group_kfold,
    classification_metrics, print_summary_cat,
    RESULTS_CAT, FIGS_CAT,
)

MODEL_NAME = "Cat_Random_Forest"

# Best hyperparameters from Bayesian optimisation (Cat_random_forest_optimizer_2CAT.csv)
BEST_PARAMS = dict(
    n_estimators=358,
    max_depth=7,
    min_samples_split=18,
    random_state=42,
)


def run():
    df_features, _, y_cat, groups, _ = load_data()
    df = make_full_df(df_features, y_cat)

    kfold = get_group_kfold(n_splits=5)  # [R1/R2] GroupKFold by piglet

    results = []

    for fold_k, (train_idx, test_idx) in enumerate(kfold.split(df, groups=groups), start=1):
        train, test = df.iloc[train_idx], df.iloc[test_idx]

        scaler = StandardScaler()
        X_train = train.drop(columns=["target"])
        X_test  = test.drop(columns=["target"])
        y_train = train["target"]
        y_test  = test["target"]

        scaler.fit(X_train)
        X_train_sc = scaler.transform(X_train)
        X_test_sc  = scaler.transform(X_test)

        model = RandomForestClassifier(**BEST_PARAMS)
        model.fit(X_train_sc, y_train)
        y_pred  = model.predict(X_test_sc)
        y_proba = model.predict_proba(X_test_sc)[:, 1]

        results.append(classification_metrics(y_test, y_pred, y_proba, fold_k))

    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_CAT}{MODEL_NAME}_results.csv", index=False)
    print_summary_cat(results_df, MODEL_NAME)
    print(f"\nResults saved to {RESULTS_CAT}{MODEL_NAME}_results.csv")


if __name__ == "__main__":
    run()
