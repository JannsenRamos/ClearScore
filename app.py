"""
ClearScore Credit Scoring API

FastAPI service for credit risk assessment.
Scores loan applicants, calibrates probabilities, and generates
plain-English SHAP explanations for every decision.
"""

import joblib
import shap
import numpy as np
import pandas as pd
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from explain import generate_explanation

# =========================================================================
# RISK TIER THRESHOLDS
# These are business logic constants — change them here to affect all decisions.
# Optimal threshold = 0.1636 (model's best binary decision point)
# =========================================================================
THRESHOLD_LOW    = 0.08      # below this → Low Risk → APPROVE
THRESHOLD_MEDIUM = 0.1636    # below this → Medium Risk → REVIEW (optimal threshold)
THRESHOLD_HIGH   = 0.25      # below this → High Risk → LIKELY REJECT
                              # above 0.25 → Very High Risk → REJECT

# =========================================================================
# GLOBAL MODEL ARTIFACTS
# Loaded once at startup, reused for every request.
# Never reload inside an endpoint — that would add seconds of latency per call.
# =========================================================================
calibrated_model  = None
lgbm_model        = None
encoders          = None
required_features = None
shap_explainer    = None


# =========================================================================
# LIFESPAN — runs once at startup and once at shutdown
# =========================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    global calibrated_model, lgbm_model, encoders, required_features, shap_explainer

    # Load feature names from saved calibration parquet
    # This defines the exact column order the model expects
    cal_data = pd.read_parquet("clearscore_X_cal.parquet")
    required_features = cal_data.columns.tolist()
    print(f"Loaded feature list: {len(required_features)} features")

    # Load base LightGBM model (needed for SHAP — TreeExplainer requires the raw model)
    lgbm_model = joblib.load("clearscore_lgbm.pkl")
    print("Loaded LightGBM model")

    # Load calibrated model (used for probability prediction)
    calibrated_model = joblib.load("clearscore_calibrated.pkl")
    print("Loaded calibrated model")

    # Load fitted LabelEncoders (one per categorical column)
    # Critical: must use the same encoders as training to avoid training-serving skew
    encoders = joblib.load("clearscore_encoders.pkl")
    print(f"Loaded encoders: {len(encoders)} categorical features")

    # Build SHAP TreeExplainer from the base LightGBM model
    # TreeExplainer is fast because it uses the tree structure directly
    shap_explainer = shap.TreeExplainer(lgbm_model)
    print("Built SHAP explainer")

    print("ClearScore API ready")
    yield
    print("ClearScore API shutting down")


# =========================================================================
# APP INIT
# =========================================================================
app = FastAPI(
    title="ClearScore Credit Scoring API",
    description="Calibrated credit risk scoring with SHAP explainability",
    version="1.0.0",
    lifespan=lifespan
)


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
    name_contract_type:  str = Field(..., description="Cash loans or Revolving loans")
    code_gender:         str = Field(..., description="M or F")
    flag_own_car:        str = Field(..., description="Y or N")
    flag_own_realty:     str = Field(..., description="Y or N")
    cnt_children:        int = Field(..., description="Number of children")

    # Financial
    amt_income_total: float = Field(..., description="Total annual income")
    amt_credit:       float = Field(..., description="Loan amount requested")
    amt_annuity:      float = Field(..., description="Monthly annuity payment")
    amt_goods_price:  float = Field(..., description="Price of goods being financed")

    # Demographic
    name_type_suite:      Optional[str] = Field(None, description="Who accompanies applicant")
    name_income_type:     str           = Field(..., description="Income source type")
    name_education_type:  str           = Field(..., description="Highest education level")
    name_family_status:   str           = Field(..., description="Marital status")
    name_housing_type:    str           = Field(..., description="Housing situation")

    # Regional
    region_population_relative: float = Field(..., description="Region population density")

    # Time-based (stored as negative days in the dataset)
    days_birth:        int   = Field(..., description="Days since birth — must be negative")
    days_employed:     float = Field(..., description="Days employed — negative means currently employed")
    days_registration: float = Field(..., description="Days since last registration change")
    days_id_publish:   float = Field(..., description="Days since ID was issued")
    own_car_age:       Optional[float] = Field(None, description="Car age in years — None if no car")

    # Contact flags
    flag_mobil:       int = Field(..., description="Has mobile: 1 or 0")
    flag_emp_phone:   int = Field(..., description="Has employment phone: 1 or 0")
    flag_work_phone:  int = Field(..., description="Has work phone: 1 or 0")
    flag_cont_mobile: int = Field(..., description="Mobile reachable: 1 or 0")
    flag_phone:       int = Field(..., description="Has phone: 1 or 0")
    flag_email:       int = Field(..., description="Has email: 1 or 0")

    # Employment
    occupation_type:   Optional[str] = Field(None, description="Occupation category")
    organization_type: Optional[str] = Field(None, description="Employer organization type")
    cnt_fam_members:   float         = Field(..., description="Total family members")

    # Geographic
    region_rating_client:        int = Field(..., description="Client region rating 1-3")
    region_rating_client_w_city: int = Field(..., description="Client region rating with city")
    weekday_appr_process_start:  str = Field(..., description="Weekday of application e.g. MONDAY")
    hour_appr_process_start:     int = Field(..., description="Hour of application 0-23")

    # Address mismatch flags
    reg_region_not_live_region:  int = Field(..., description="Registered region != living region")
    reg_region_not_work_region:  int = Field(..., description="Registered region != work region")
    live_region_not_work_region: int = Field(..., description="Living region != work region")
    reg_city_not_live_city:      int = Field(..., description="Registered city != living city")
    reg_city_not_work_city:      int = Field(..., description="Registered city != work city")
    live_city_not_work_city:     int = Field(..., description="Living city != work city")

    # External credit scores (most predictive features — None for unscored applicants)
    ext_source_1: Optional[float] = Field(None, description="External bureau score 1 (0-1)")
    ext_source_2: Optional[float] = Field(None, description="External bureau score 2 (0-1)")
    ext_source_3: Optional[float] = Field(None, description="External bureau score 3 (0-1)")

    # Building characteristics (optional)
    apartments_avg:              Optional[float] = Field(None)
    basementarea_avg:            Optional[float] = Field(None)
    years_beginexpluatation_avg: Optional[float] = Field(None)

    # Bureau history (None for first-time borrowers)
    bureau_credit_day_overdue_count: Optional[float] = Field(None)
    bureau_credit_day_overdue_max:   Optional[float] = Field(None)
    bureau_amt_credit_sum_debt_sum:  Optional[float] = Field(None)

    # Previous Home Credit history (None for new customers)
    prev_amt_credit_mean:  Optional[float] = Field(None)
    prev_amt_credit_sum:   Optional[float] = Field(None)
    prev_status_approved:  Optional[float] = Field(None)

    class Config:
        json_schema_extra = {
            "example": {
                "name_contract_type": "Cash loans",
                "code_gender": "M",
                "flag_own_car": "N",
                "flag_own_realty": "Y",
                "cnt_children": 0,
                "amt_income_total": 202500.0,
                "amt_credit": 406597.5,
                "amt_annuity": 24700.5,
                "amt_goods_price": 406597.5,
                "name_income_type": "Working",
                "name_education_type": "Secondary / secondary special",
                "name_family_status": "Single / not married",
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
                "live_city_not_work_city": 0
            }
        }


class ScoringResponse(BaseModel):
    """
    Scoring result returned to the caller.
    Includes probability, risk tier, recommendation, and plain-English explanation.
    """
    sk_id_curr:          Optional[int] = Field(None)
    default_probability: float         = Field(..., description="Calibrated default probability 0-1")
    risk_tier:           str           = Field(..., description="Low / Medium / High / Very High")
    recommendation:      str           = Field(..., description="APPROVE / REVIEW / LIKELY REJECT / REJECT")
    explanation:         str           = Field(..., description="Plain-English explanation of decision")


# =========================================================================
# HELPERS
# =========================================================================
def preprocess_applicant(applicant: ApplicantRequest) -> pd.DataFrame:
    """
    Convert Pydantic request to a model-ready DataFrame.

    Steps:
    1. Convert to dict and uppercase all column names (match training schema)
    2. Apply saved LabelEncoders to categorical columns
       — handles missing and unseen values gracefully
    3. Reindex to the exact 152-column order the model expects
       — columns not provided by the applicant become NaN (correct behavior)
    4. Convert all columns to numeric dtypes (required by LightGBM)

    Important: Do NOT fillna(0) anywhere in this function.
    NaN is semantically meaningful — LightGBM learned from NaN patterns during
    training and routes missing values correctly at each tree split.
    Filling with 0 corrupts the prediction (e.g. EXT_SOURCE=0 means very bad score).
    """
    # Step 1: dict → DataFrame with uppercase column names
    data = {k.upper(): [v] for k, v in applicant.dict().items()}
    df = pd.DataFrame(data)

    # Step 2: encode categorical columns using saved encoders
    for col, encoder in encoders.items():
        if col in df.columns:
            val = df[col].iloc[0]
            # Skip NaN values — LightGBM handles them natively
            if pd.isna(val):
                df[col] = np.nan
            elif str(val) in encoder.classes_:
                df[col] = encoder.transform([str(val)])[0]
            else:
                # Unseen category → use first class as fallback
                print(f"Warning: unseen value '{val}' for {col}, using first class")
                df[col] = encoder.transform([encoder.classes_[0]])[0]

    # Step 3: reindex to training column order
    # Columns the applicant didn't provide become NaN — correct, not 0
    df = df.reindex(columns=required_features)
    
    # Step 4: ensure all columns are numeric (required by LightGBM)
    # This converts string/object columns to float, preserving NaN
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = pd.to_numeric(df[col], errors='coerce')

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
        # Step 1: preprocess
        X = preprocess_applicant(applicant)

        # Step 2: predict calibrated probability
        # predict_proba returns [[prob_class0, prob_class1]]
        # We want class 1 (default) — index [0, 1]
        prob = float(calibrated_model.predict_proba(X)[0, 1])

        # Step 3: compute SHAP values using base LightGBM model
        # shap_vals shape after extraction: (152,) — one value per feature
        shap_vals = shap_explainer.shap_values(X)

        # For binary classifiers, shap_vals may be a list [class0_vals, class1_vals]
        # We always want class 1 (default) attributions
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]

        shap_single = shap_vals[0]  # first (only) row → shape: (152,)

        # Step 4: map to risk tier
        risk_tier, recommendation = map_to_risk_tier(prob)

        # Step 5: generate plain-English explanation with SHAP insights
        # Get top 5 features by absolute SHAP value
        top_indices = np.argsort(np.abs(shap_single))[-5:][::-1]
        top_features = [(required_features[i], float(shap_single[i])) for i in top_indices]
        
        explanation = generate_explanation(
            applicant_data=applicant.dict(),
            default_probability=prob,
            risk_tier=risk_tier,
            top_features=top_features
        )

        return ScoringResponse(
            sk_id_curr=applicant.sk_id_curr,
            default_probability=round(prob, 4),
            risk_tier=risk_tier,
            recommendation=recommendation,
            explanation=explanation
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Scoring failed: {str(e)}")


@app.get("/health")
async def health():
    """Health check — returns model load status."""
    return {
        "status": "ok",
        "models_loaded": calibrated_model is not None
    }


@app.get("/")
async def root():
    return {
        "service": "ClearScore Credit Scoring API",
        "version": "1.0.0",
        "docs": "/docs"
    }


# =========================================================================
# ENTRY POINT
# =========================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)