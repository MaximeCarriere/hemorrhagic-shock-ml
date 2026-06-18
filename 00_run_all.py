"""
Run all models sequentially and collect a final summary table.

Usage (from Code_Reviews/ directory):
    python 00_run_all.py

Produces:
    results/regression/ALL_regression_summary.csv
    results/categorical/ALL_categorical_summary.csv
"""

import importlib
import pandas as pd
import numpy as np
import os

REGRESSION_SCRIPTS = [
    ("01_multiple_regression",  "Multiple Regression (MCM)"),
    ("02_random_forest",        "Random Forest"),
    ("03_svm",                  "SVM"),
    ("04_xgboost",              "XGBoost"),
    ("05_knn",                  "KNN"),
    ("06_mlp",                  "MLP"),
    ("07_ensemble",             "Ensemble"),
]

CATEGORICAL_SCRIPTS = [
    ("08_cat_logistic_regression", "Logistic Regression"),
    ("09_cat_random_forest",       "Cat Random Forest"),
    ("10_cat_svm",                 "Cat SVM"),
    ("11_cat_xgboost",             "Cat XGBoost"),
    ("12_cat_knn",                 "Cat KNN"),
    ("13_cat_mlp",                 "Cat MLP"),
]


def load_and_run(script_name, label):
    mod_name = script_name.replace("-", "_")
    mod = importlib.import_module(mod_name)
    print(f"\n{'#'*60}")
    print(f"# Running: {label}")
    print(f"{'#'*60}")
    mod.run()


def build_summary(script_list, result_dir, kind="regression"):
    rows = []
    for script_name, label in script_list:
        model_key = script_name.split("_", 1)[1]  # strip leading number
        csv_candidates = [
            f for f in os.listdir(result_dir)
            if f.endswith("_results.csv")
        ]
        # match by MODEL_NAME pattern in filename
        match = [c for c in csv_candidates
                 if model_key.replace("cat_", "Cat_").lower() in c.lower()
                 or label.lower().replace(" ", "_") in c.lower()]
        if not match:
            continue
        df = pd.read_csv(result_dir + match[0])
        num = df.select_dtypes(include=np.number).drop(columns=["fold"], errors="ignore")
        row = {"model": label}
        for col in num.columns:
            row[f"{col}_mean"] = round(num[col].mean(), 4)
            row[f"{col}_std"]  = round(num[col].std(),  4)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Run all regression models
    for script_name, label in REGRESSION_SCRIPTS:
        load_and_run(script_name, label)

    # Run all categorical models
    for script_name, label in CATEGORICAL_SCRIPTS:
        load_and_run(script_name, label)

    # Build summary tables
    reg_summary = build_summary(REGRESSION_SCRIPTS, "results/regression/", "regression")
    cat_summary = build_summary(CATEGORICAL_SCRIPTS, "results/categorical/", "categorical")

    reg_summary.to_csv("results/regression/ALL_regression_summary.csv", index=False)
    cat_summary.to_csv("results/categorical/ALL_categorical_summary.csv", index=False)

    print("\n\n" + "="*60)
    print("REGRESSION SUMMARY (Mean ± SD across folds)")
    print("="*60)
    print(reg_summary.to_string(index=False))

    print("\n\n" + "="*60)
    print("CATEGORICAL SUMMARY (Mean ± SD across folds)")
    print("="*60)
    print(cat_summary.to_string(index=False))
