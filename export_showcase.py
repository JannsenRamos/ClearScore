"""
Export the data behind the case-study site's charts to web/public/results.json.

Everything is computed from the held-out test set (clearscore_X_test.parquet /
clearscore_y_test.parquet) and the saved model artifacts — the same inputs as
evaluate.py. Re-run after any retrain:

    .venv\\Scripts\\python.exe export_showcase.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from app import THRESHOLD_HIGH, THRESHOLD_LOW, THRESHOLD_MEDIUM, _artifact_fingerprint
from feature_labels import feature_label
from showcase_core import TIME_COLUMNS, TIERS, ShowcaseScorer

OUT = os.path.join("web", "public", "results.json")


def quantile_reliability(y, p, n_bins=20):
    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    g = df.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return [{"pred": round(r.pred, 5), "obs": round(r.obs, 5), "n": int(r.n)} for r in g.itertuples()]


def downsample(points, k=160):
    if len(points) <= k:
        return points
    idx = np.unique(np.linspace(0, len(points) - 1, k).round().astype(int))
    return [points[i] for i in idx]


def main():
    X = pd.read_parquet("clearscore_X_test.parquet")
    y = pd.read_parquet("clearscore_y_test.parquet")["TARGET"].astype(int)
    lgbm = joblib.load("clearscore_lgbm.pkl")
    cal = joblib.load("clearscore_calibrated.pkl")
    encoders = joblib.load("clearscore_encoders.pkl")
    explainer = shap.TreeExplainer(lgbm)
    scorer = ShowcaseScorer(lgbm, cal, explainer, X, y, encoders)

    with open("metrics.json") as f:
        metrics = json.load(f)
    with open("metrics_before.json") as f:
        before = json.load(f)

    raw = lgbm.predict_proba(X)[:, 1]
    p = cal.predict_proba(X)[:, 1]
    yv = y.values

    # --- ranking curves
    fpr, tpr, roc_t = roc_curve(yv, p)
    roc = downsample([{"fpr": round(a, 4), "tpr": round(b, 4)} for a, b in zip(fpr, tpr)])
    prec, rec, pr_t = precision_recall_curve(yv, p)
    pr = downsample([{"recall": round(r, 4), "precision": round(q, 4)} for r, q in zip(rec[::-1], prec[::-1])])

    # --- threshold sweep (confusion matrix at each cutoff)
    sweep = []
    grid = set(np.round(np.arange(0.01, 0.5001, 0.0025), 4)) | {THRESHOLD_LOW, THRESHOLD_MEDIUM, THRESHOLD_HIGH}
    for t in sorted(grid):
        pred = p >= t
        tp = int((pred & (yv == 1)).sum()); fp = int((pred & (yv == 0)).sum())
        fn = int((~pred & (yv == 1)).sum()); tn = int((~pred & (yv == 0)).sum())
        sweep.append({"t": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn})

    # --- tiers on the held-out set
    tiers = []
    for name, lo, hi in TIERS:
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo)
        tiers.append({"tier": name, "lo": lo, "hi": hi, "n": int(m.sum()),
                      "default_rate": round(float(yv[m].mean()), 5) if m.any() else None,
                      "mean_pred": round(float(p[m].mean()), 5) if m.any() else None})

    # --- global drivers (mean |SHAP| over a fixed sample)
    sample = X.sample(5000, random_state=0)
    sv = explainer.shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = np.abs(sv).mean(0)
    order = np.argsort(imp)[::-1][:12]
    drivers = []
    for i in order:
        col = X.columns[i]
        x = sample[col].values.astype(float)
        ok = ~np.isnan(x)
        corr = float(np.corrcoef(x[ok], sv[ok, i])[0, 1]) if ok.sum() > 10 and np.std(x[ok]) > 0 else 0.0
        if col in TIME_COLUMNS or col.startswith("DAYS_"):
            corr = -corr  # report in terms of "more time", not the stored negative day count
        drivers.append({"feature": col, "label": feature_label(col), "mean_abs_shap": round(float(imp[i]), 4),
                        "direction": "higher_raises" if corr > 0.2 else "higher_lowers" if corr < -0.2 else "mixed",
                        "categorical": col in encoders})

    # --- presets: real held-out applicants near three target probabilities
    complete = X["EXT_SOURCE_2"].notna() & X["EXT_SOURCE_3"].notna() & (X["DAYS_EMPLOYED"] < 0) \
        & X["AMT_ANNUITY"].notna() & X["AMT_GOODS_PRICE"].notna()
    presets = []
    used = set()
    for key, label, target in [("strong", "Strong", 0.025), ("borderline", "Borderline", 0.12), ("high", "High risk", 0.33)]:
        cand = pd.Series(np.abs(p - target), index=X.index)[complete.values].sort_values()
        row_id = next(int(i) for i in cand.index if int(i) not in used)
        used.add(row_id)
        res = scorer.score_row(row_id)
        res.update({"key": key, "label": label, "outcome": "defaulted" if int(y.loc[row_id]) == 1 else "repaid"})
        presets.append(res)

    # --- monotonicity: risk vs loan amount for the borderline applicant,
    # at three bureau-score levels
    base_row = presets[1]["row_id"]
    income = presets[1]["fields"]["income"]
    loans = np.round(np.linspace(0.5, 8, 31) * income, -3)
    mono = []
    for level in (0.25, 0.5, 0.75):
        pts = []
        for loan in loans:
            Xo = scorer.apply_overrides(scorer.row(base_row), {"loan": loan, "bureau2": level, "bureau3": level})
            pts.append({"loan": float(loan), "p": round(float(cal.predict_proba(Xo)[0, 1]), 5)})
        mono.append({"bureau": level, "points": pts})

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": _artifact_fingerprint("clearscore_lgbm.pkl", "clearscore_calibrated.pkl", "clearscore_encoders.pkl"),
        "n": int(len(y)),
        "default_rate": round(float(yv.mean()), 5),
        "thresholds": {"low": THRESHOLD_LOW, "medium": THRESHOLD_MEDIUM, "high": THRESHOLD_HIGH},
        "metrics": {k: metrics[k] for k in ["auc_raw", "auc_calibrated", "brier_raw", "brier_calibrated", "ece_raw", "ece_calibrated"]},
        "at_threshold": metrics["current_threshold_0_1636"],
        "auc_check": round(float(roc_auc_score(yv, p)), 5),
        "before_protected_removal": {k: before[k] for k in ["auc_calibrated", "brier_calibrated", "ece_calibrated"]}
            | {"f1_threshold": before["f1_optimal_derived_threshold"]["threshold"]},
        "reliability": {"raw": quantile_reliability(yv, raw), "calibrated": quantile_reliability(yv, p)},
        "roc": roc,
        "pr": pr,
        "sweep": sweep,
        "tiers": tiers,
        "drivers": drivers,
        "presets": presets,
        "monotonic": {"row_id": base_row, "income": income, "series": mono},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Wrote {OUT}")
    for pr_ in presets:
        print(pr_["label"], pr_["row_id"], pr_["probability"], pr_["tier"], pr_["outcome"],
              [(fa["label"], fa["points"]) for fa in pr_["factors"][:3]])
    for s in mono:
        ps = [q["p"] for q in s["points"]]
        print("bureau", s["bureau"], "min", min(ps), "max", max(ps), "monotone", all(b >= a - 1e-9 for a, b in zip(ps, ps[1:])))


if __name__ == "__main__":
    main()
