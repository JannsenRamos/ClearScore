"""
ClearScore Credit Scoring API

FastAPI service for credit risk assessment.
Scores loan applicants, calibrates probabilities, and generates
plain-English SHAP explanations for every decision.
"""

import hashlib
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from explain import generate_explanation
from features import add_ratio_features

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("clearscore")

# =========================================================================
# CONFIG
# Risk-tier thresholds and artifact paths are env-overridable so ops can
# change them without editing code. THRESHOLD_MEDIUM matches the F1-optimal
# threshold derived in evaluate.py on the held-out test set (see metrics.json
# / README). LOW and HIGH are business-rule boundaries, not data-derived.
# =========================================================================
THRESHOLD_LOW = float(os.getenv("THRESHOLD_LOW", "0.08"))
THRESHOLD_MEDIUM = float(os.getenv("THRESHOLD_MEDIUM", "0.1596"))
THRESHOLD_HIGH = float(os.getenv("THRESHOLD_HIGH", "0.25"))

LGBM_MODEL_PATH = os.getenv("LGBM_MODEL_PATH", "clearscore_lgbm.pkl")
CALIBRATED_MODEL_PATH = os.getenv("CALIBRATED_MODEL_PATH", "clearscore_calibrated.pkl")
ENCODERS_PATH = os.getenv("ENCODERS_PATH", "clearscore_encoders.pkl")
X_CAL_PATH = os.getenv("X_CAL_PATH", "clearscore_X_cal.parquet")

CORS_ALLOW_ORIGINS = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")]

# =========================================================================
# GLOBAL MODEL ARTIFACTS
# Loaded once at startup, reused for every request.
# Never reload inside an endpoint — that would add seconds of latency per call.
# =========================================================================
calibrated_model = None
lgbm_model = None
encoders = None
required_features = None
shap_explainer = None
model_version = None
model_loaded_at = None


def _artifact_fingerprint(*paths: str) -> str:
    """Short content hash of the model artifacts — a cheap stand-in for a
    real model registry version, still enough to tell callers which exact
    artifacts answered a request."""
    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()[:12]


# =========================================================================
# LIFESPAN — runs once at startup and once at shutdown
# =========================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global calibrated_model, lgbm_model, encoders, required_features, shap_explainer
    global model_version, model_loaded_at

    cal_data = pd.read_parquet(X_CAL_PATH)
    required_features = cal_data.columns.tolist()
    logger.info("Loaded feature list: %d features", len(required_features))

    lgbm_model = joblib.load(LGBM_MODEL_PATH)
    logger.info("Loaded LightGBM model from %s", LGBM_MODEL_PATH)

    calibrated_model = joblib.load(CALIBRATED_MODEL_PATH)
    logger.info("Loaded calibrated model from %s", CALIBRATED_MODEL_PATH)

    encoders = joblib.load(ENCODERS_PATH)
    logger.info("Loaded encoders: %d categorical features", len(encoders))

    shap_explainer = shap.TreeExplainer(lgbm_model)
    logger.info("Built SHAP explainer")

    model_version = _artifact_fingerprint(LGBM_MODEL_PATH, CALIBRATED_MODEL_PATH)
    model_loaded_at = time.time()
    logger.info("ClearScore API ready — model_version=%s", model_version)
    yield
    logger.info("ClearScore API shutting down")


# =========================================================================
# APP INIT
# =========================================================================
app = FastAPI(
    title="ClearScore Credit Scoring API",
    description="Calibrated credit risk scoring with SHAP explainability",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOW_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_id=%s method=%s path=%s status=%d duration_ms=%.1f",
        request_id, request.method, request.url.path, response.status_code, elapsed_ms,
    )
    return response


# =========================================================================
# PYDANTIC MODELS
# =========================================================================
class ApplicantRequest(BaseModel):
    """
    Applicant data submitted for scoring.
    Required fields must always be provided.
    Optional fields default to None — LightGBM handles missing values natively.
    Do NOT fill None with 0 — zero has meaning (e.g. EXT_SOURCE=0 means bad score).
    """

    sk_id_curr: Optional[int] = Field(None, description="Applicant ID")

    # Core application
    name_contract_type: str = Field(..., description="Cash loans or Revolving loans")
    # Protected attributes: accepted for backward compatibility with older clients,
    # but ignored — they are not model inputs (see features.PROTECTED_ATTRIBUTES).
    code_gender: Optional[str] = Field(None, description="Deprecated, ignored by the model")
    flag_own_car: str = Field(..., description="Y or N")
    flag_own_realty: str = Field(..., description="Y or N")
    cnt_children: int = Field(..., description="Number of children")

    # Financial
    amt_income_total: float = Field(..., description="Total annual income")
    amt_credit: float = Field(..., description="Loan amount requested")
    amt_annuity: float = Field(..., description="Monthly annuity payment")
    amt_goods_price: float = Field(..., description="Price of goods being financed")

    # Demographic
    name_type_suite: Optional[str] = Field(None, description="Who accompanies applicant")
    name_income_type: str = Field(..., description="Income source type")
    name_education_type: str = Field(..., description="Highest education level")
    name_family_status: Optional[str] = Field(None, description="Deprecated, ignored by the model")
    name_housing_type: str = Field(..., description="Housing situation")

    # Regional
    region_population_relative: float = Field(..., description="Region population density")

    # Time-based (stored as negative days in the dataset)
    days_birth: int = Field(..., description="Days since birth — must be negative")
    days_employed: float = Field(..., description="Days employed — negative means currently employed")
    days_registration: float = Field(..., description="Days since last registration change")
    days_id_publish: float = Field(..., description="Days since ID was issued")
    own_car_age: Optional[float] = Field(None, description="Car age in years — None if no car")

    # Contact flags
    flag_mobil: int = Field(..., description="Has mobile: 1 or 0")
    flag_emp_phone: int = Field(..., description="Has employment phone: 1 or 0")
    flag_work_phone: int = Field(..., description="Has work phone: 1 or 0")
    flag_cont_mobile: int = Field(..., description="Mobile reachable: 1 or 0")
    flag_phone: int = Field(..., description="Has phone: 1 or 0")
    flag_email: int = Field(..., description="Has email: 1 or 0")

    # Employment
    occupation_type: Optional[str] = Field(None, description="Occupation category")
    organization_type: Optional[str] = Field(None, description="Employer organization type")
    cnt_fam_members: float = Field(..., description="Total family members")

    # Geographic
    region_rating_client: int = Field(..., description="Client region rating 1-3")
    region_rating_client_w_city: int = Field(..., description="Client region rating with city")
    weekday_appr_process_start: str = Field(..., description="Weekday of application e.g. MONDAY")
    hour_appr_process_start: int = Field(..., description="Hour of application 0-23")

    # Address mismatch flags
    reg_region_not_live_region: int = Field(..., description="Registered region != living region")
    reg_region_not_work_region: int = Field(..., description="Registered region != work region")
    live_region_not_work_region: int = Field(..., description="Living region != work region")
    reg_city_not_live_city: int = Field(..., description="Registered city != living city")
    reg_city_not_work_city: int = Field(..., description="Registered city != work city")
    live_city_not_work_city: int = Field(..., description="Living city != work city")

    # External credit scores (most predictive features — None for unscored applicants)
    ext_source_1: Optional[float] = Field(None, description="External bureau score 1 (0-1)")
    ext_source_2: Optional[float] = Field(None, description="External bureau score 2 (0-1)")
    ext_source_3: Optional[float] = Field(None, description="External bureau score 3 (0-1)")

    # Building characteristics (optional)
    apartments_avg: Optional[float] = Field(None)
    basementarea_avg: Optional[float] = Field(None)
    years_beginexpluatation_avg: Optional[float] = Field(None)

    # Bureau history (None for first-time borrowers)
    bureau_credit_day_overdue_count: Optional[float] = Field(None)
    bureau_credit_day_overdue_max: Optional[float] = Field(None)
    bureau_amt_credit_sum_debt_sum: Optional[float] = Field(None)

    # Previous Home Credit history (None for new customers)
    prev_amt_credit_mean: Optional[float] = Field(None)
    prev_amt_credit_sum: Optional[float] = Field(None)
    prev_status_approved: Optional[float] = Field(None)

    @field_validator("days_birth")
    @classmethod
    def days_birth_must_be_negative(cls, v: int) -> int:
        if v >= 0:
            raise ValueError("days_birth must be negative (days before today)")
        return v

    @field_validator("ext_source_1", "ext_source_2", "ext_source_3")
    @classmethod
    def ext_source_in_unit_range(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("ext_source_* must be between 0 and 1")
        return v

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
                "flag_mobil": 1,
                "flag_emp_phone": 1,
                "flag_work_phone": 0,
                "flag_cont_mobile": 1,
                "flag_phone": 0,
                "flag_email": 0,
                "cnt_fam_members": 1.0,
                "region_rating_client": 2,
                "region_rating_client_w_city": 2,
                "weekday_appr_process_start": "WEDNESDAY",
                "hour_appr_process_start": 10,
                "reg_region_not_live_region": 0,
                "reg_region_not_work_region": 0,
                "live_region_not_work_region": 0,
                "reg_city_not_live_city": 0,
                "reg_city_not_work_city": 0,
                "live_city_not_work_city": 0,
            }
        }
    )


class ScoringResponse(BaseModel):
    """
    Scoring result returned to the caller.
    Includes probability, risk tier, recommendation, and plain-English explanation.
    """

    sk_id_curr: Optional[int] = Field(None)
    default_probability: float = Field(..., description="Calibrated default probability 0-1")
    risk_tier: str = Field(..., description="Low / Medium / High / Very High")
    recommendation: str = Field(..., description="APPROVE / REVIEW / LIKELY REJECT / REJECT")
    explanation: str = Field(..., description="Plain-English explanation of decision")
    model_version: str = Field(..., description="Fingerprint of the model artifacts used")
    warnings: list[str] = Field(default_factory=list, description="Data-quality notices, e.g. unseen categories")


# =========================================================================
# HELPERS
# =========================================================================
def detect_unseen_categories(applicant: ApplicantRequest) -> list[str]:
    """Check which categorical fields fall back to a default encoding
    because the value wasn't seen during training — surfaced to the caller
    instead of only logged, since it can silently mis-score an applicant."""
    warnings: list[str] = []
    data = {k.upper(): v for k, v in applicant.model_dump().items()}
    for col, encoder in encoders.items():
        if col not in data or data[col] is None:
            continue
        if str(data[col]) not in encoder.classes_:
            warnings.append(
                f"'{data[col]}' is not a recognized value for {col.lower()}; "
                f"scoring fell back to a default category, which may reduce accuracy."
            )
    return warnings


def preprocess_applicant(applicant: ApplicantRequest) -> pd.DataFrame:
    """
    Convert Pydantic request to a model-ready DataFrame.

    Steps:
    1. Convert to dict and uppercase all column names (match training schema)
    2. Compute the same credit/annuity/income ratio features used in training
       — the applicant already provides every input these need, so there's
       no reason to leave them NaN at inference time
    3. Apply saved LabelEncoders to categorical columns
       — handles missing and unseen values gracefully
    4. Reindex to the exact column order the model expects
       — columns not provided by the applicant become NaN (correct behavior)
    5. Convert all columns to numeric dtypes (required by LightGBM)

    Important: Do NOT fillna(0) anywhere in this function.
    NaN is semantically meaningful — LightGBM learned from NaN patterns during
    training and routes missing values correctly at each tree split.
    Filling with 0 corrupts the prediction (e.g. EXT_SOURCE=0 means very bad score).
    """
    data = {k.upper(): [v] for k, v in applicant.model_dump().items()}
    df = pd.DataFrame(data)
    df = add_ratio_features(df)

    for col, encoder in encoders.items():
        if col in df.columns:
            val = df[col].iloc[0]
            if pd.isna(val):
                df[col] = np.nan
            elif str(val) in encoder.classes_:
                df[col] = encoder.transform([str(val)])[0]
            else:
                logger.warning("Unseen value '%s' for %s, using first class", val, col)
                df[col] = encoder.transform([encoder.classes_[0]])[0]

    df = df.reindex(columns=required_features)

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def map_to_risk_tier(prob: float) -> tuple:
    """
    Map default probability to a risk tier and recommendation.

    Thresholds are defined as module-level constants at the top of this file.
    The REVIEW tier exists specifically for EU AI Act compliance —
    it signals that a human should make the final decision, not the model.
    """
    if prob < THRESHOLD_LOW:
        return "Low", "APPROVE"
    elif prob < THRESHOLD_MEDIUM:
        return "Medium", "REVIEW"
    elif prob < THRESHOLD_HIGH:
        return "High", "LIKELY REJECT"
    else:
        return "Very High", "REJECT"


# =========================================================================
# ENDPOINTS
# =========================================================================
@app.post("/score", response_model=ScoringResponse)
async def score_applicant(applicant: ApplicantRequest) -> ScoringResponse:
    """
    Score a loan applicant and return risk assessment with explanation.

    Flow:
    1. Preprocess → 152-feature DataFrame
    2. Calibrated model → default probability
    3. SHAP TreeExplainer → per-feature attributions
    4. generate_explanation → plain-English reasoning
    5. map_to_risk_tier → tier + recommendation
    """
    if calibrated_model is None or lgbm_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    try:
        warnings = detect_unseen_categories(applicant)

        X = preprocess_applicant(applicant)

        prob = float(calibrated_model.predict_proba(X)[0, 1])

        shap_vals = shap_explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        shap_single = shap_vals[0]

        risk_tier, recommendation = map_to_risk_tier(prob)

        top_indices = np.argsort(np.abs(shap_single))[-5:][::-1]
        top_features = [(required_features[i], float(shap_single[i])) for i in top_indices]

        explanation = generate_explanation(
            applicant_data=applicant.model_dump(),
            default_probability=prob,
            risk_tier=risk_tier,
            top_features=top_features,
        )

        return ScoringResponse(
            sk_id_curr=applicant.sk_id_curr,
            default_probability=round(prob, 4),
            risk_tier=risk_tier,
            recommendation=recommendation,
            explanation=explanation,
            model_version=model_version,
            warnings=warnings,
        )

    except Exception:
        logger.exception("Scoring failed for applicant sk_id_curr=%s", applicant.sk_id_curr)
        raise HTTPException(
            status_code=500,
            detail="Scoring failed due to an internal error. Please try again or contact support.",
        )


@app.get("/health")
async def health():
    """Health check — reports model load status, version, and uptime."""
    return {
        "status": "ok" if calibrated_model is not None else "unavailable",
        "models_loaded": calibrated_model is not None,
        "model_version": model_version,
        "model_loaded_at": model_loaded_at,
        "uptime_seconds": (time.time() - model_loaded_at) if model_loaded_at else None,
    }


@app.get("/")
async def root():
    return {
        "service": "ClearScore Credit Scoring API",
        "version": "1.0.0",
        "docs": "/docs",
    }


# =========================================================================
# ENTRY POINT
# =========================================================================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
