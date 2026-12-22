"""
Scoring helpers for the case-study site (web/), shared by showcase_api.py
(live scoring) and export_showcase.py (precomputed results).

The site scores REAL held-out applicants from clearscore_X_test.parquet,
optionally with a few fields edited, instead of a hand-typed profile: the
form-based /score endpoint can only fill ~40 of the model's 178 features,
leaving the bureau / instalment history the model relies on as missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app import THRESHOLD_HIGH, THRESHOLD_LOW, THRESHOLD_MEDIUM, map_to_risk_tier
from feature_labels import feature_label
from features import add_ratio_features

# Editable fields: site key -> (column, to_model, from_model)
EDITABLE = {
    "income": ("AMT_INCOME_TOTAL", lambda v: float(v), lambda v: float(v)),
    "loan": ("AMT_CREDIT", lambda v: float(v), lambda v: float(v)),
    "bureau2": ("EXT_SOURCE_2", lambda v: float(v), lambda v: float(v)),
    "bureau3": ("EXT_SOURCE_3", lambda v: float(v), lambda v: float(v)),
    "age_years": ("DAYS_BIRTH", lambda v: -float(v) * 365.25, lambda v: -float(v) / 365.25),
    "years_employed": ("DAYS_EMPLOYED", lambda v: -float(v) * 365.25, lambda v: -float(v) / 365.25),
}

LIMITS = {
    "income": (10_000, 5_000_000),
    "loan": (20_000, 5_000_000),
    "bureau2": (0.0, 1.0),
    "bureau3": (0.0, 1.0),
    "age_years": (18, 75),
    "years_employed": (0, 50),
}


# DAYS_* columns are stored as negative day counts: a HIGHER stored value
# means LESS time (younger, newer job). Display code flips them.
TIME_COLUMNS = {"DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_ID_PUBLISH", "DAYS_REGISTRATION",
                "DAYS_LAST_PHONE_CHANGE", "PREV_DAYS_DECISION_MIN", "PREV_DAYS_DECISION_MAX",
                "PREV_DAYS_DECISION_MEAN"}


def format_value(col: str, val, encoders: dict | None = None) -> str | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "not on file"
    encoders = encoders or {}
    if col in encoders:
        try:
            return str(encoders[col].classes_[int(val)])
        except (IndexError, ValueError):
            return str(val)
    if "PAYMENT_DELAY" in col:
        d = float(val)
        return f"{abs(d):.0f} days {'late' if d > 0 else 'early'}" if d else "on time"
    if col in TIME_COLUMNS or col.startswith("DAYS_"):
        return f"{abs(float(val)) / 365.25:.1f} yrs"
    if col.startswith("EXT_SOURCE"):
        return f"{float(val):.2f}"
    if col.endswith("_RATIO"):
        return f"{float(val):.2f}×"
    if col.endswith("_RATE") or col.endswith("UTILIZATION_MEAN"):
        return f"{float(val) * 100:.0f}%"
    if col.startswith("AMT_") or "AMT_" in col:
        return f"{float(val):,.0f}"
    v = float(val)
    return f"{v:,.0f}" if abs(v) >= 100 or v == int(v) else f"{v:.2f}"


class ShowcaseScorer:
    def __init__(self, lgbm_model, calibrated_model, explainer, X_test: pd.DataFrame,
                 y_test: pd.Series | None = None, encoders: dict | None = None):
        self.lgbm = lgbm_model
        self.cal = calibrated_model
        self.explainer = explainer
        self.X_test = X_test
        self.y_test = y_test
        self.encoders = encoders or {}
        self.columns = list(X_test.columns)
        self._calibrator = calibrated_model.calibrated_classifiers_[0].calibrators[0]
        # sklearn feeds the calibrator decision_function output when the base
        # model has one (LightGBM >= 4.7) and predict_proba otherwise (4.6).
        # Detect which, so removing a feature's contribution is calibrated the
        # same way the real prediction is.
        probe = X_test.iloc[:50]
        margin = self.lgbm.predict_proba(probe, raw_score=True)
        target = self.cal.predict_proba(probe)[:, 1]
        as_margin = self._calibrator.predict(margin)
        as_proba = self._calibrator.predict(1 / (1 + np.exp(-margin)))
        self._use_margin = np.abs(as_margin - target).max() < np.abs(as_proba - target).max()
        assert min(np.abs(as_margin - target).max(), np.abs(as_proba - target).max()) < 1e-6

    def _calibrate_margin(self, margin: np.ndarray) -> np.ndarray:
        x = margin if self._use_margin else 1 / (1 + np.exp(-margin))
        return self._calibrator.predict(x)

    def row(self, row_id: int) -> pd.DataFrame:
        return self.X_test.loc[[row_id]].copy()

    def apply_overrides(self, X: pd.DataFrame, overrides: dict) -> pd.DataFrame:
        X = X.copy()
        for key, value in (overrides or {}).items():
            if key not in EDITABLE or value is None:
                continue
            lo, hi = LIMITS[key]
            value = min(max(float(value), lo), hi)
            col, to_model, _ = EDITABLE[key]
            if key == "loan":
                # A bigger loan means a bigger repayment and a pricier purchase:
                # scale them together instead of holding the repayment fixed.
                old = float(X["AMT_CREDIT"].iloc[0])
                scale = value / old if old else 1.0
                for c in ("AMT_ANNUITY", "AMT_GOODS_PRICE"):
                    if pd.notna(X[c].iloc[0]):
                        X[c] = float(X[c].iloc[0]) * scale
            X[col] = to_model(value)
        X = add_ratio_features(X)
        return X[self.columns]

    def fields(self, X: pd.DataFrame) -> dict:
        r = X.iloc[0]
        out = {}
        for key, (col, _, from_model) in EDITABLE.items():
            v = r[col]
            out[key] = None if pd.isna(v) else round(from_model(v), 4)
        out["repayment"] = None if pd.isna(r["AMT_ANNUITY"]) else round(float(r["AMT_ANNUITY"]), 2)
        enc = self.encoders.get("NAME_EDUCATION_TYPE")
        if enc is not None and pd.notna(r["NAME_EDUCATION_TYPE"]):
            out["education"] = str(enc.classes_[int(r["NAME_EDUCATION_TYPE"])])
        return out

    def score(self, X: pd.DataFrame, n_factors: int = 6) -> dict:
        prob = float(self.cal.predict_proba(X)[0, 1])
        tier, rec = map_to_risk_tier(prob)
        sv = self.explainer.shap_values(X)
        sv = (sv[1] if isinstance(sv, list) else sv)[0]
        margin = float(self.lgbm.predict_proba(X, raw_score=True)[0])
        order = np.argsort(np.abs(sv))[::-1][:n_factors]
        removed = self._calibrate_margin(margin - sv[order])
        factors = []
        for i, p_without in zip(order, removed):
            col = self.columns[i]
            val = X.iloc[0, i]
            factors.append({
                "feature": col,
                "label": feature_label(col),
                "value": None if pd.isna(val) else float(val),
                "display": format_value(col, val, self.encoders),
                "shap": round(float(sv[i]), 5),
                # Percentage points this feature adds to the calibrated
                # probability: p(with it) - p(with its SHAP contribution removed).
                "points": round((prob - float(p_without)) * 100, 2),
            })
        return {
            "probability": round(prob, 5),
            "tier": tier,
            "recommendation": rec,
            "factors": factors,
        }

    def score_row(self, row_id: int, overrides: dict | None = None) -> dict:
        X = self.apply_overrides(self.row(row_id), overrides or {})
        result = self.score(X)
        result["fields"] = self.fields(X)
        result["row_id"] = int(row_id)
        return result


TIERS = [
    ("Low", 0.0, THRESHOLD_LOW),
    ("Medium", THRESHOLD_LOW, THRESHOLD_MEDIUM),
    ("High", THRESHOLD_MEDIUM, THRESHOLD_HIGH),
    ("Very High", THRESHOLD_HIGH, 1.0),
]
