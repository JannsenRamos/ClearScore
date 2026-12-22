# ClearScore Credit Scoring System

A credit risk assessment demo built with **FastAPI**, **Streamlit**, and a calibrated
LightGBM model. Scores loan applicants, produces a calibrated default probability,
maps it to a risk tier, and explains every decision with SHAP feature attributions.

Trained on the Kaggle "Home Credit Default Risk" dataset (application, bureau, and
previous-application tables), rebranded for this project.

## Features

- **Calibrated ML model**: LightGBM with sigmoid (Platt) calibration
- **Four-tier risk classification**: Low / Medium / High / Very High, with an
  F1-validated decision threshold (see [Model Validation](#model-validation))
- **SHAP explainability**: plain-English explanations citing the top decision factors
- **FastAPI backend**: `/score` endpoint, structured logging, env-configurable
  thresholds, artifact-fingerprint versioning
- **Streamlit demo UI**: interactive scoring form with a risk gauge and SHAP chart
- **Test suite**: `test_credit_scoring.py` — scenario/smoke tests plus a held-out
  model-quality regression gate (`TestHeldOutModelQuality`)

## Project Structure

```
ClearScore/
├── app.py                        # FastAPI backend (/score, /health)
├── streamlit_demo.py             # Streamlit demo UI
├── explain.py                    # SHAP-based plain-English explanation generation
├── features.py                   # Shared feature engineering (training + inference)
├── train.py                      # Reproducible training entry point
├── evaluate.py                   # Held-out evaluation of the saved model artifacts
├── metrics.json                  # Output of evaluate.py — the numbers below
├── test_credit_scoring.py        # pytest suite (scenario tests + model-quality gates)
├── requirements.txt              # Pinned Python dependencies
├── .streamlit/config.toml        # UI theme
├── clearscore_lgbm.pkl           # Base LightGBM model (used for SHAP)
├── clearscore_calibrated.pkl     # Sigmoid-calibrated classifier (used for prediction)
├── clearscore_encoders.pkl       # Fitted LabelEncoders (one per categorical feature)
├── clearscore_X_cal.parquet      # Calibration feature set
├── clearscore_X_test.parquet     # Held-out test features (never used in training or calibration)
├── clearscore_y_test.parquet     # Held-out test labels
├── eda-credit.ipynb              # Archival — original exploratory notebook, superseded by train.py
└── README.md                     # This file
```

## Installation

### Prerequisites
- Python 3.10+
- pip or conda

### Setup

```bash
cd ClearScore
python -m venv .venv
.venv\Scripts\Activate.ps1       # Windows
# source .venv/bin/activate      # macOS/Linux
pip install -r requirements.txt
```

## Running the System

### Streamlit demo

```bash
streamlit run streamlit_demo.py
```

Opens `http://localhost:8501`. Enter applicant details across three tabs (Personal,
Financial, Additional Features) and click **Score this applicant** for a probability,
risk tier, gauge, and SHAP explanation. Not every model feature is collected in the
form — fields the UI doesn't expose use representative fixed defaults, disclosed in
the app.

### FastAPI backend

```bash
uvicorn app:app --port 8000
```

Starts the API at `http://localhost:8000` (interactive docs at `/docs`).

Config is env-overridable: `THRESHOLD_LOW`, `THRESHOLD_MEDIUM`, `THRESHOLD_HIGH`,
`LGBM_MODEL_PATH`, `CALIBRATED_MODEL_PATH`, `ENCODERS_PATH`, `X_CAL_PATH`,
`CORS_ALLOW_ORIGINS`, `LOG_LEVEL`, `HOST`, `PORT`.

#### `POST /score`

Scores an applicant. Request body is the ~50-field `ApplicantRequest` schema defined
in [app.py](app.py) (mirrors the Home Credit feature set) — see `/docs` for the full
schema and an example payload, or the abridged example below.

**Request (abridged — see `/docs` for all fields):**
```json
{
  "name_contract_type": "Cash loans",
  "flag_own_car": "N",
  "flag_own_realty": "Y",
  "cnt_children": 0,
  "amt_income_total": 202500.0,
  "amt_credit": 406597.5,
  "amt_annuity": 24700.5,
  "amt_goods_price": 406597.5,
  "name_income_type": "Working",
  "name_education_type": "Secondary / secondary special",
  "name_housing_type": "House / apartment",
  "region_population_relative": 0.018850,
  "days_birth": -9461,
  "days_employed": -637.0,
  "days_registration": -3648.0,
  "days_id_publish": -2120.0,
  "flag_mobil": 1, "flag_emp_phone": 1, "flag_work_phone": 0,
  "flag_cont_mobile": 1, "flag_phone": 0, "flag_email": 0,
  "cnt_fam_members": 1.0,
  "region_rating_client": 2, "region_rating_client_w_city": 2,
  "weekday_appr_process_start": "WEDNESDAY", "hour_appr_process_start": 10,
  "reg_region_not_live_region": 0, "reg_region_not_work_region": 0,
  "live_region_not_work_region": 0, "reg_city_not_live_city": 0,
  "reg_city_not_work_city": 0, "live_city_not_work_city": 0
}
```

**Response:**
```json
{
  "sk_id_curr": null,
  "default_probability": 0.0421,
  "risk_tier": "Low",
  "recommendation": "APPROVE",
  "explanation": "Based on the analysis, this applicant has a 4.21% estimated probability of default. ...",
  "model_version": "a1b2c3d4e5f6",
  "warnings": []
}
```

`model_version` is a short SHA-256 fingerprint of the loaded model artifacts, so a
response can be traced back to the exact `.pkl` files that produced it. `warnings`
lists any input fields that didn't match a category seen during training (the model
falls back to a default encoding for those, which can reduce accuracy).

#### `GET /health`

Returns `status`, `models_loaded`, `model_version`, `model_loaded_at`, and
`uptime_seconds`.

---

## Risk Tiers

| Default Probability | Risk Tier | Recommendation |
|---|---|---|
| < 0.08 | Low | APPROVE |
| 0.08 – 0.1596 | Medium | REVIEW |
| 0.1596 – 0.25 | High | LIKELY REJECT |
| ≥ 0.25 | Very High | REJECT |

The Medium tier exists so a human reviews borderline cases rather than the model
deciding outright. Thresholds are env-overridable (see above) and defined in
[app.py](app.py#L38-L40).

## Model Validation

Numbers below come from [evaluate.py](evaluate.py), run against a held-out test set
(`clearscore_X_test.parquet` / `clearscore_y_test.parquet`, n=61,503) carved out
before both training and calibration and used for neither — a genuinely independent
set, not a reused calibration split. Full output in [metrics.json](metrics.json).

| Metric | Raw model | Calibrated model |
|---|---|---|
| AUC (held-out) | 0.7771 | 0.7771 (ranking unaffected by calibration) |
| Brier score | 0.1812 | **0.0666** |
| Expected calibration error | 0.3085 | **0.0037** |

Calibration measurably works: it cuts Brier score by nearly two-thirds and expected
calibration error by ~99%. This directly re-validates the fix from commit `158f856`
("fixed the demo, model not calibrated"), which shipped uncalibrated probabilities
by mistake — `TestHeldOutModelQuality.test_calibration_improves_on_raw` now guards
against that regression happening silently again.

**Threshold**: the F1-optimal threshold derived from the held-out set is **0.1596**
— matching the hardcoded `THRESHOLD_MEDIUM`. At that threshold: precision 25.4%,
recall 46.7%, F1 32.9% (held-out default rate is 8.1%, so this is a genuinely
imbalanced classification problem — precision in the 20–30% range at this recall is
expected, not a red flag).

### What changed in the feature-engineering retrain

A diagnostic sweep on the previous model (AUC 0.7684) found it wasn't just
mediocre at discrimination — it had a real behavioral defect: with a bad
`ext_source`, a *bigger* loan scored as *safer*, because the model had no
engineered credit/income ratio and had to infer one implicitly from raw
`AMT_CREDIT`/`AMT_INCOME_TOTAL` columns, extrapolating badly on combinations
sparse in training data.

The fix, implemented in [features.py](features.py) and [train.py](train.py):
- Added the 4 previously-unused Home Credit tables (`bureau_balance`,
  `POS_CASH_balance`, `credit_card_balance`, `installments_payments`) as
  aggregated features.
- Added explicit `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, and
  `CREDIT_GOODS_RATIO` features.
- Applied LightGBM `monotone_constraints` to those ratios and their
  contributing raw amounts (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`
  increasing; `EXT_SOURCE_1/2/3` decreasing) — constraining the ratio alone
  wasn't sufficient, since an unconstrained raw column could still let the
  tree route around it whenever the two moved together (e.g. income held
  fixed while credit rises). Every raw amount that feeds a constrained ratio
  is now constrained the same direction.
- Fixed the split to a genuine 3-way train/calibration/test (60/20/20),
  replacing the old 80/20 train/calibration split that had no true held-out
  evaluation set at all.
- `TestMonotonicity` in `test_credit_scoring.py` encodes the sweep that found
  the defect as a permanent regression gate — including a version tested
  directly at the feature-matrix level (isolating exactly what
  `monotone_constraints` guarantees) and one through the same realistic
  applicant-form path a demo user would hit.

Net result: AUC 0.7684 → 0.7785, and the loan-amount inversion is gone — an
applicant's predicted risk no longer decreases when their requested loan
amount increases, holding everything else fixed.

### Protected attributes removed

`CODE_GENDER` and `NAME_FAMILY_STATUS` are protected characteristics under
fair-lending rules (e.g. the US Equal Credit Opportunity Act), so they are no
longer model inputs. They are listed in `PROTECTED_ATTRIBUTES` in
[features.py](features.py) and dropped in `build_features`; the Streamlit form
no longer asks for them; the `/score` API still accepts them as optional fields
so older clients don't break, but ignores them.

Cost of removing them, measured on the same held-out set:

| Metric | With protected attributes | Without |
|---|---|---|
| AUC | 0.7785 | 0.7771 |
| Brier (calibrated) | 0.0665 | 0.0666 |
| ECE (calibrated) | 0.0032 | 0.0037 |
| F1-optimal threshold | 0.1829 | 0.1596 |

A 0.0014 AUC drop. `THRESHOLD_MEDIUM` was moved to the new F1-optimal value.
Note that dropping the columns does not by itself guarantee fair outcomes —
other features can act as proxies — and no disparate-impact analysis has been
run yet.

### Limitations

**Discrimination is closer to the achievable range now, not fully there.**
AUC 0.7771 is a solid result for a LightGBM model with real feature
engineering, and it's much closer to what public leaderboard solutions for
the Kaggle "Home Credit Default Risk" competition reach (~0.79–0.80 with
heavy feature engineering across all tables plus ensembling). Remaining gap
would need deeper feature interactions or model ensembling — out of scope for
this project's "moderate effort, no ensembling" target.

**Precision at the operating threshold is still low.** At 0.1596, precision
is 25.4% — most applicants flagged REVIEW/REJECT are false positives. This is
inherent to an 8.1% base rate at this recall level, not a bug, but it's a
real operational cost: a production deployment would route a lot of
"actually fine" applicants to manual review.

**`ANNUITY_CREDIT_RATIO` was tried and deliberately dropped.** Unlike
`CREDIT_INCOME_RATIO`/`ANNUITY_INCOME_RATIO`, its correct monotone direction
turned out not to be domain-obvious — it measures loan term/structure, not
affordability burden, and the model kept naturally learning a direction that
fought the other constraints even when left unconstrained. See
`add_ratio_features`' docstring in [features.py](features.py) for the full
story.

To reproduce: `train.py` and `evaluate.py` require the raw Kaggle "Home Credit
Default Risk" CSVs (not included in this repo — ~1.5GB, download separately) via
`--data-dir`. Run them from the project's pinned environment
(`requirements.txt`, notably `lightgbm==4.6.0`): LightGBM 4.7 added
`decision_function`, which changes what sklearn's sigmoid calibration feeds the
calibrator, so a model calibrated under 4.6 gives badly miscalibrated
probabilities when loaded under 4.7 (and vice versa).

## Testing

```bash
pytest test_credit_scoring.py -v
```

Three kinds of tests:
- **Scenario/smoke tests** (`TestLowRiskApplicants`, `TestHighRiskApplicants`,
  `TestRiskTierClassification`, `TestPreprocessing`, `TestSHAPExplainability`,
  `TestEdgeCases`, `TestIntegration`) — hand-crafted applicant profiles checked
  against the tier thresholds, verifying the pipeline runs correctly. These no
  longer swallow exceptions into `pytest.skip()` — a real failure now fails the run.
- **`TestHeldOutModelQuality`** — the model-quality gate. Loads `metrics.json`
  and asserts AUC/Brier/threshold haven't regressed past a tolerance band.
  Skipped automatically if `metrics.json` is missing.
- **`TestMonotonicity`** — regression gate for the loan-amount inversion defect
  described in [Model Validation](#model-validation). Checks the fix two ways:
  directly at the feature-matrix level (isolating exactly what
  `monotone_constraints` guarantees) and through the same realistic
  applicant-form path that originally surfaced the defect.

## Architecture

```
Applicant data
    -> FastAPI /score endpoint
    -> Pydantic input validation (incl. days_birth < 0, ext_source_* in [0,1])
    -> Feature preprocessing (categorical encoding, ratio features, column alignment)
    -> LightGBM prediction (monotone-constrained on ratio/ext_source features)
    -> Sigmoid probability calibration
    -> Risk tier assignment
    -> SHAP TreeExplainer -> plain-English explanation
    -> JSON response
```

## Operational notes

- **Latency**: ~24ms mean / ~29ms p95 per `/score` call end-to-end (preprocessing +
  prediction + SHAP + explanation), measured locally on a warm model with a single
  request at a time — not a load-tested figure.
- **Auth**: none. This is a portfolio demo with no auth or rate-limiting on `/score`;
  don't point it at untrusted traffic without adding some.
- **CORS**: open by default (`CORS_ALLOW_ORIGINS=*`), overridable via env var.
- **Logging**: structured logs via Python `logging`, with a request ID and timing
  per request (see the `X-Request-ID` response header).
- **Errors**: `/score` never leaks internal exception text to the client — failures
  are logged server-side with a traceback and returned as a generic 500.

## Troubleshooting

**Streamlit app won't start / port in use**
```bash
streamlit run streamlit_demo.py --server.port 8502
```

**FastAPI port in use**
```bash
uvicorn app:app --port 8001
```

**Model loading error** — ensure these files exist in the project root:
`clearscore_lgbm.pkl`, `clearscore_calibrated.pkl`, `clearscore_encoders.pkl`,
`clearscore_X_cal.parquet` (or set the corresponding `*_PATH` env vars).

**Validation error when calling `/score`** — `days_birth` must be negative;
`ext_source_1/2/3` must be between 0 and 1 if provided; see `/docs` for full field
constraints.

## License

Personal portfolio project — no license is granted for reuse. Contact the author if
you'd like to use this code.
