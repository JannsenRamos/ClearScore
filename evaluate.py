"""
Held-out evaluation of the saved Explainable Credit Scorer model artifacts.

train.py carves out a TEST split (credit_scorer_X_test.parquet /
credit_scorer_y_test.parquet) that is never used for fitting the LightGBM
ensemble NOR for fitting the sigmoid calibration curve — a genuinely
independent set. This replaces the earlier version of this script, which had
to reproduce features from the raw CSVs to recover labels for the
calibration set (the only split that existed before train.py's 3-way split),
making its Brier/ECE numbers mildly optimistic since that set was also used
to fit calibration. That caveat no longer applies.

No raw data dependency — just loads the persisted artifacts.

Usage:
    python evaluate.py
"""
import json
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

X_TEST_PATH = "credit_scorer_X_test.parquet"
Y_TEST_PATH = "credit_scorer_y_test.parquet"
LGBM_PATH = "credit_scorer_lgbm.pkl"
CALIBRATED_PATH = "credit_scorer_calibrated.pkl"
METRICS_PATH = "metrics.json"


def expected_calibration_error(y_true, y_prob, n_bins=10) -> float:
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bin_edges[1:-1])
    weights = np.array([np.mean(bin_ids == b) for b in range(len(mean_pred))])
    return float(np.sum(weights * np.abs(frac_pos - mean_pred)))


def main():
    print("Loading held-out test set and saved artifacts...")
    X_test = pd.read_parquet(X_TEST_PATH)
    y_test = pd.read_parquet(Y_TEST_PATH)["TARGET"]
    lgbm_model = joblib.load(LGBM_PATH)
    calibrated_model = joblib.load(CALIBRATED_PATH)

    print(f"Held-out test set: n={len(y_test)}, default rate={y_test.mean():.4f}")

    raw_probs = lgbm_model.predict_proba(X_test)[:, 1]
    cal_probs = calibrated_model.predict_proba(X_test)[:, 1]

    auc_raw = roc_auc_score(y_test, raw_probs)
    auc_cal = roc_auc_score(y_test, cal_probs)
    brier_raw = brier_score_loss(y_test, raw_probs)
    brier_cal = brier_score_loss(y_test, cal_probs)
    ece_raw = expected_calibration_error(y_test, raw_probs)
    ece_cal = expected_calibration_error(y_test, cal_probs)

    fpr, tpr, roc_thresholds = roc_curve(y_test, cal_probs)
    youden_j = tpr - fpr
    derived_threshold = float(roc_thresholds[np.argmax(youden_j)])

    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, cal_probs)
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
            y_test, preds, average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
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
        "held_out_n": int(len(y_test)),
        "held_out_default_rate": float(y_test.mean()),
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
            "This test set (credit_scorer_X_test.parquet) was carved out before "
            "both training and calibration and used for neither — a genuinely "
            "independent held-out set. All metrics above, including Brier "
            "score and ECE, are clean out-of-sample."
        ),
    }

    print(json.dumps(report, indent=2))
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nWrote {METRICS_PATH}")


if __name__ == "__main__":
    main()
