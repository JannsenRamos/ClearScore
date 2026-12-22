"""
Reproducible training entry point for Explainable Credit Scorer.

Rebuilds features via features.py (adds the 4 previously-unused Home Credit
tables plus engineered credit/annuity/income ratio features), does a proper
3-way train/calibration/test split (the original pipeline only ever did an
80/20 train/calibration split, so evaluate.py had to reuse the calibration
set as its only evaluation set too), tunes LightGBM hyperparameters with
monotone constraints on the features a diagnostic sweep found behaving
backwards, fits + calibrates the final model, and saves all artifacts
including a genuinely held-out test set with persisted labels.

Requires the raw Kaggle "Home Credit Default Risk" CSVs, not included in this
repo. Pass their directory with --data-dir (or set HOME_CREDIT_DATA_DIR).

Usage:
    python train.py --data-dir "C:\\path\\to\\Home Credit"
"""
import argparse
import os
import sys

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import LabelEncoder

from features import build_features, monotone_constraints_for

LGBM_PATH = "credit_scorer_lgbm.pkl"
CALIBRATED_PATH = "credit_scorer_calibrated.pkl"
ENCODERS_PATH = "credit_scorer_encoders.pkl"
X_CAL_PATH = "credit_scorer_X_cal.parquet"
X_TEST_PATH = "credit_scorer_X_test.parquet"
Y_TEST_PATH = "credit_scorer_y_test.parquet"


def encode_categoricals(X: pd.DataFrame):
    X_encoded = X.copy()
    label_encoders = {}
    for col in X_encoded.select_dtypes(include=["object", "category"]).columns:
        X_encoded[col] = X_encoded[col].fillna("missing").astype(str)
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col])
        label_encoders[col] = le
    return X_encoded, label_encoders


def load_raw(data_dir: str):
    def p(name):
        return os.path.join(data_dir, name)

    print("Loading raw CSVs (the larger tables can take a few minutes)...")
    train = pd.read_csv(p("HC_application_train.csv"))
    bureau = pd.read_csv(p("HC_bureau.csv"))
    prev = pd.read_csv(p("HC_previous_application.csv"))
    print("  application_train, bureau, previous_application loaded")
    bureau_balance = pd.read_csv(p("HC_bureau_balance.csv"))
    print(f"  bureau_balance loaded ({len(bureau_balance):,} rows)")
    pos_cash = pd.read_csv(p("HC_POS_CASH_balance.csv"))
    print(f"  POS_CASH_balance loaded ({len(pos_cash):,} rows)")
    credit_card = pd.read_csv(p("HC_credit_card_balance.csv"))
    print(f"  credit_card_balance loaded ({len(credit_card):,} rows)")
    installments = pd.read_csv(p("HC_installments_payments.csv"))
    print(f"  installments_payments loaded ({len(installments):,} rows)")
    return train, bureau, prev, bureau_balance, pos_cash, credit_card, installments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("HOME_CREDIT_DATA_DIR"),
        help="Directory containing the raw Home Credit CSVs",
    )
    parser.add_argument(
        "--n-iter", type=int, default=40,
        help="RandomizedSearchCV budget (number of hyperparameter combinations tried)",
    )
    args = parser.parse_args()
    if not args.data_dir:
        sys.exit(
            "Pass --data-dir pointing at the raw Home Credit CSVs "
            "(or set HOME_CREDIT_DATA_DIR). These are not included in the repo."
        )

    train, bureau, prev, bureau_balance, pos_cash, credit_card, installments = load_raw(args.data_dir)

    print("\nBuilding features (application + bureau + previous + bureau_balance "
          "+ POS_CASH + credit_card + installments + ratios)...")
    X, y = build_features(bureau, prev, bureau_balance, pos_cash, credit_card, installments, train)
    print(f"X shape: {X.shape}")

    print("Encoding categoricals...")
    X_encoded, label_encoders = encode_categoricals(X)
    print(f"  {len(label_encoders)} categorical columns encoded")

    print("\nSplitting: 20% test / 60% train / 20% calibration (stratified)...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_encoded, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=42, stratify=y_trainval
    )
    print(f"  train={len(X_train):,}  cal={len(X_cal):,}  test={len(X_test):,}")

    constraints = monotone_constraints_for(X_train.columns.tolist())
    constrained = [
        col for col, c in zip(X_train.columns, constraints) if c != 0
    ]
    print(f"\nMonotone constraints applied to {len(constrained)} features: {constrained}")

    base_estimator = LGBMClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        monotone_constraints=constraints,
        monotone_constraints_method="basic",
    )
    param_distributions = {
        "num_leaves": [15, 21, 31, 41, 63, 90],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08, 0.1],
        "min_child_samples": [10, 20, 30, 50, 80, 120],
        "reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda": [0.0, 0.01, 0.1, 0.5, 1.0],
    }

    print(f"\nRandomizedSearchCV: n_iter={args.n_iter}, cv=3, scoring=roc_auc, on TRAIN only...")
    search = RandomizedSearchCV(
        base_estimator,
        param_distributions=param_distributions,
        n_iter=args.n_iter,
        cv=3,
        scoring="roc_auc",
        random_state=42,
        n_jobs=1,  # LGBMClassifier already parallelizes internally (n_jobs=-1)
        refit=True,
        verbose=2,
    )
    search.fit(X_train, y_train)
    print(f"\nBest CV AUC: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    final_model = search.best_estimator_

    print("\nCalibrating on CAL split (sigmoid / Platt scaling)...")
    frozen = FrozenEstimator(final_model)
    calibrated_model = CalibratedClassifierCV(frozen, method="sigmoid")
    calibrated_model.fit(X_cal, y_cal)

    print("\nSaving artifacts...")
    joblib.dump(final_model, LGBM_PATH)
    joblib.dump(calibrated_model, CALIBRATED_PATH)
    joblib.dump(label_encoders, ENCODERS_PATH)
    X_cal.to_parquet(X_CAL_PATH)
    X_test.to_parquet(X_TEST_PATH)
    y_test.to_frame(name="TARGET").to_parquet(Y_TEST_PATH)
    print(f"  {LGBM_PATH}, {CALIBRATED_PATH}, {ENCODERS_PATH}")
    print(f"  {X_CAL_PATH} (n={len(X_cal)})")
    print(f"  {X_TEST_PATH} + {Y_TEST_PATH} (n={len(X_test)}, held out from training AND calibration)")

    print("\nDone. Run `python evaluate.py` next to validate on the held-out test set.")


if __name__ == "__main__":
    main()
