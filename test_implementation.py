#!/usr/bin/env python3
"""
End-to-end test of the Explainable Credit Scorer implementation with SHAP explainability.
"""
import sys
import pandas as pd
import numpy as np

print("=" * 60)
print("TESTING EXPLAINABLE CREDIT SCORER FULL IMPLEMENTATION")
print("=" * 60)

# Step 1: Load models
print("\n[1/5] Loading models...")
import joblib
import shap
calibrated_model = joblib.load('credit_scorer_calibrated.pkl')
lgbm_model = joblib.load('credit_scorer_lgbm.pkl')
encoders = joblib.load('credit_scorer_encoders.pkl')
cal_data = pd.read_parquet('credit_scorer_X_cal.parquet')
required_features = cal_data.columns.tolist()
explainer = shap.TreeExplainer(lgbm_model)
print(f"   [OK] Models loaded ({len(encoders)} encoders, {len(required_features)} features)")

# Step 2: Initialize app globals
print("\n[2/5] Initializing app globals...")
import app
app.calibrated_model = calibrated_model
app.encoders = encoders
app.required_features = required_features
print("   [OK] Globals initialized")

# Step 3: Create test applicant
print("\n[3/5] Creating test applicant...")
from app import ApplicantRequest, preprocess_applicant, map_to_risk_tier
applicant = ApplicantRequest(
    name_contract_type='Cash loans',
    code_gender='M',
    flag_own_car='Y',
    flag_own_realty='Y',
    cnt_children=0,
    amt_income_total=202500.0,
    amt_credit=406597.0,
    amt_annuity=24700.0,
    amt_goods_price=406597.0,
    name_income_type='Working',
    name_education_type='Secondary / secondary special',
    name_family_status='Single / not married',
    name_housing_type='House / apartment',
    region_population_relative=0.018850,
    days_birth=-9461,
    days_employed=-637.0,
    days_registration=-3648.0,
    days_id_publish=-2120.0,
    flag_mobil=1,
    flag_emp_phone=1,
    flag_work_phone=0,
    flag_cont_mobile=1,
    flag_phone=0,
    flag_email=0,
    cnt_fam_members=1.0,
    region_rating_client=2,
    region_rating_client_w_city=2,
    weekday_appr_process_start='THURSDAY',
    hour_appr_process_start=10,
    reg_region_not_live_region=0,
    reg_region_not_work_region=0,
    live_region_not_work_region=0,
    reg_city_not_live_city=0,
    reg_city_not_work_city=0,
    live_city_not_work_city=0,
)
print("   [OK] Applicant created")

# Step 4: Preprocess and score
print("\n[4/5] Preprocessing and scoring...")
X = preprocess_applicant(applicant)
predictions = calibrated_model.predict_proba(X)
default_probability = float(predictions[0, 1])
risk_tier, recommendation = map_to_risk_tier(default_probability)
print(f"   [OK] Prediction: {default_probability*100:.2f}% default")
print(f"   [OK] Risk tier: {risk_tier}")
print(f"   [OK] Recommendation: {recommendation}")

# Step 5: Generate SHAP values
print("\n[5/5] Generating SHAP explanation...")
shap_values = explainer.shap_values(X)
if isinstance(shap_values, list):
    sv = shap_values[1][0]
else:
    sv = shap_values[0]
print(f"   [OK] SHAP values generated (shape: {sv.shape})")
print(f"   [OK] Top feature impact: {sv[np.argmax(np.abs(sv))]:.4f}")

print("\n" + "=" * 60)
print("SUCCESS! Full implementation works end-to-end [OK]")
print("=" * 60)
