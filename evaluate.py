"""
Held-out evaluation of the saved ClearScore model artifacts.

The training notebook (eda-credit.ipynb) fits `clearscore_lgbm.pkl` on an 80%
split (X_train) and fits the sigmoid calibration in `clearscore_calibrated.pkl`
on the remaining 20% (X_cal, saved as clearscore_X_cal.parquet). X_cal's
labels were never saved, so the only metric ever computed was the training
CV mean AUC (0.7592) — never a real held-out score, and the 0.1636 decision
threshold was never derived anywhere.

This script rebuilds features from the raw Home Credit CSVs using the exact
same feature-engineering code as the notebook, recovers the true labels for
the rows in clearscore_X_cal.parquet (via their preserved row index), and
scores the *already-saved* models against them. No retraining happens here.

Requires the raw Kaggle "Home Credit Default Risk" CSVs, not included in this
repo. Pass their directory with --data-dir (or set HOME_CREDIT_DATA_DIR).

Honest limitation: X_cal's rows were never used to fit the LightGBM tree
ensemble, so AUC/ranking metrics here are clean out-of-sample. But the same
rows *were* used to fit the sigmoid calibration curve (a 2-parameter Platt
scaling fit), so the calibration metrics (Brier score, ECE) are mildly
optimistic rather than fully independent. This is disclosed in metrics.json
and README rather than glossed over.

Usage:
    python evaluate.py --data-dir "C:\\path\\to\\Home Credit"
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from app import THRESHOLD_HIGH, THRESHOLD_LOW, THRESHOLD_MEDIUM

X_CAL_PATH = "clearscore_X_cal.parquet"
LGBM_PATH = "clearscore_lgbm.pkl"
CALIBRATED_PATH = "clearscore_calibrated.pkl"
ENCODERS_PATH = "clearscore_encoders.pkl"
METRICS_PATH = "metrics.json"


# =========================================================================
# FEATURE ENGINEERING — mirrors eda-credit.ipynb cells 5, 7, 9, 12 exactly,
# so the reproduced X/y line up row-for-row with what produced the saved
# artifacts.
# =========================================================================
def bureau_aggregate(bureau: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {
        "CREDIT_DAY_OVERDUE": ["count", "max", "min", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum", "mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
    }
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(agg_dict)
    bureau_agg.columns = [
        f"BUREAU_{col[0]}_{col[1].upper()}" for col in bureau_agg.columns.values
    ]
    return bureau_agg.reset_index()


def aggregate_previous(prev: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {
        "AMT_CREDIT": ["mean", "sum", "max", "min"],
        "AMT_APPLICATION": ["mean", "sum", "max", "min"],
        "DAYS_DECISION": ["mean", "min", "max"],
        "CNT_PAYMENT": ["mean", "sum"],
    }
    num_agg = prev.groupby("SK_ID_CURR").agg(agg_dict)
    num_agg.columns = [f"PREV_{col[0]}_{col[1].upper()}" for col in num_agg.columns]
    num_agg = num_agg.reset_index()

    status_agg = pd.get_dummies(prev["NAME_CONTRACT_STATUS"])
    status_counts = pd.concat([prev[["SK_ID_CURR"]], status_agg], axis=1)
    status_counts = status_counts.groupby("SK_ID_CURR").sum().reset_index()
    status_counts.columns = ["SK_ID_CURR"] + [
        f"PREV_STATUS_{c}" for c in status_counts.columns if c != "SK_ID_CURR"
    ]

    prev_agg = num_agg.merge(status_counts, on="SK_ID_CURR", how="left")
    prev_agg.columns = [col.replace(" ", "_") for col in prev_agg.columns]
    return prev_agg


def build_features(bureau: pd.DataFrame, prev: pd.DataFrame, train: pd.DataFrame):
    bureau_features = bureau_aggregate(bureau)
    prev_features = aggregate_previous(prev)

    df = train.merge(bureau_features, on="SK_ID_CURR", how="left")
    df = df.merge(prev_features, on="SK_ID_CURR", how="left")

    y = df["TARGET"]
    X = df.drop(columns=["TARGET", "SK_ID_CURR"])
    return X, y


def encode_with_saved_encoders(X: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply the already-fit LabelEncoders (same ones the model was trained
    with) instead of refitting new ones, so evaluation uses the exact
    training-time encoding."""
    X_encoded = X.copy()
    for col, encoder in encoders.items():
        if col not in X_encoded.columns:
            continue
        X_encoded[col] = X_encoded[col].fillna("missing").astype(str)
        unseen = ~X_encoded[col].isin(encoder.classes_)
        if unseen.any():
            print(
                f"  warning: {unseen.sum()} unseen values in {col}, "
                f"mapping to '{encoder.classes_[0]}'"
            )
            X_encoded.loc[unseen, col] = encoder.classes_[0]
        X_encoded[col] = encoder.transform(X_encoded[col])
    return X_encoded


def expected_calibration_error(y_true, y_prob, n_bins=10) -> float:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bin_edges[1:-1])
    weights = np.array([np.mean(bin_ids == b) for b in range(len(mean_pred))])
    return float(np.sum(weights * np.abs(frac_pos - mean_pred)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("HOME_CREDIT_DATA_DIR"),
        help="Directory containing HC_application_train.csv, HC_bureau.csv, "
        "HC_previous_application.csv (Kaggle Home Credit Default Risk dataset)",
    )
    args = parser.parse_args()

    if not args.data_dir:
        sys.exit(
            "Pass --data-dir pointing at the raw Home Credit CSVs "
            "(or set HOME_CREDIT_DATA_DIR). These are not included in the repo."
        )

    print(f"Loading raw data from {args.data_dir} ...")
    train = pd.read_csv(os.path.join(args.data_dir, "HC_application_train.csv"))
    bureau = pd.read_csv(os.path.join(args.data_dir, "HC_bureau.csv"))
    prev = pd.read_csv(os.path.join(args.data_dir, "HC_previous_application.csv"))

    print("Rebuilding features (mirrors eda-credit.ipynb build_features)...")
    X, y = build_features(bureau, prev, train)

    print("Loading saved artifacts...")
    encoders = joblib.load(ENCODERS_PATH)
    lgbm_model = joblib.load(LGBM_PATH)
    calibrated_model = joblib.load(CALIBRATED_PATH)
    X_cal_saved = pd.read_parquet(X_CAL_PATH)
    required_features = X_cal_saved.columns.tolist()

    print("Encoding categoricals with the saved encoders...")
    X_encoded = encode_with_saved_encoders(X, encoders)
    X_encoded = X_encoded.reindex(columns=required_features)

    # Recover the held-out rows via the index preserved in clearscore_X_cal.parquet
    cal_index = X_cal_saved.index
    missing = cal_index.difference(X_encoded.index)
    if len(missing) > 0:
        sys.exit(
            f"{len(missing)} rows from clearscore_X_cal.parquet were not found "
            "in the reproduced feature set — raw data may not match what "
            "produced the saved artifacts."
        )

    X_cal_reproduced = X_encoded.loc[cal_index]
    y_cal = y.loc[cal_index]

    # Sanity check: reproduced features must match the saved calibration parquet
    diffs = (X_cal_reproduced.fillna(-999) - X_cal_saved.fillna(-999)).abs()
    max_diff = float(diffs.to_numpy().max())
    if max_diff > 1e-6:
        sys.exit(
            f"Reproduced X_cal does not match clearscore_X_cal.parquet "
            f"(max abs diff {max_diff}) — aborting, evaluation would be invalid."
        )
    print(f"Reproduced held-out set matches saved parquet exactly (n={len(y_cal)}).")

    print(f"Default rate in held-out set: {y_cal.mean():.4f}")

    raw_probs = lgbm_model.predict_proba(X_cal_saved)[:, 1]
    cal_probs = calibrated_model.predict_proba(X_cal_saved)[:, 1]

    auc_raw = roc_auc_score(y_cal, raw_probs)
    auc_cal = roc_auc_score(y_cal, cal_probs)
    brier_raw = brier_score_loss(y_cal, raw_probs)
    brier_cal = brier_score_loss(y_cal, cal_probs)
    ece_raw = expected_calibration_error(y_cal, raw_probs)
    ece_cal = expected_calibration_error(y_cal, cal_probs)

    fpr, tpr, roc_thresholds = roc_curve(y_cal, cal_probs)
    youden_j = tpr - fpr
    derived_threshold = float(roc_thresholds[np.argmax(youden_j)])

    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_cal, cal_probs)
    f1_curve = np.divide(
        2 * precision_curve * recall_curve,
        precision_curve + recall_curve,
        out=np.zeros_like(precision_curve),
        where=(precision_curve + recall_curve) > 0,
    )
    f1_optimal_threshold = float(pr_thresholds[np.argmax(f1_curve[:-1])])

    def metrics_at(threshold):
        preds = (cal_probs >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_cal, preds, average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y_cal, preds).ravel()
        return {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    current_threshold_metrics = metrics_at(THRESHOLD_MEDIUM)
    youden_threshold_metrics = metrics_at(derived_threshold)
    f1_threshold_metrics = metrics_at(f1_optimal_threshold)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "held_out_n": int(len(y_cal)),
        "held_out_default_rate": float(y_cal.mean()),
        "auc_raw": float(auc_raw),
        "auc_calibrated": float(auc_cal),
        "brier_raw": float(brier_raw),
        "brier_calibrated": float(brier_cal),
        "ece_raw": float(ece_raw),
        "ece_calibrated": float(ece_cal),
        "current_threshold_0_1636": current_threshold_metrics,
        "youden_j_derived_threshold": youden_threshold_metrics,
        "f1_optimal_derived_threshold": f1_threshold_metrics,
        "existing_tier_thresholds": {
            "low": THRESHOLD_LOW,
            "medium": THRESHOLD_MEDIUM,
            "high": THRESHOLD_HIGH,
        },
        "caveat": (
            "This held-out set (clearscore_X_cal.parquet) was never used to fit "
            "the LightGBM tree ensemble, so AUC/ranking metrics above are clean "
            "out-of-sample. The same rows WERE used to fit the sigmoid "
            "calibration curve (a 2-parameter Platt scaling fit), so the Brier "
            "score and ECE for the calibrated model are mildly optimistic "
            "rather than from a fully independent set. A future retrain should "
            "use a proper 3-way train/calibration/test split."
        ),
    }

    print(json.dumps(report, indent=2))
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
