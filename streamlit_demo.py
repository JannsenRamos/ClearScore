"""
ClearScore Streamlit Demo App

Interactive demonstration of the credit scoring system.
Run with: streamlit run streamlit_demo.py
"""
import joblib
import shap
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime, date

# Import the app module and functions
import app
from app import (
    ApplicantRequest,
    preprocess_applicant,
    map_to_risk_tier,
    THRESHOLD_LOW,
    THRESHOLD_MEDIUM,
    THRESHOLD_HIGH,
)
from explain import generate_explanation


# =========================================================================
# PAGE CONFIG
# =========================================================================

st.set_page_config(
    page_title="ClearScore Credit Scoring",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("💳 ClearScore Credit Scoring System")
st.markdown("Interactive demo for credit risk assessment")


# =========================================================================
# LOAD MODELS
# =========================================================================

@st.cache_resource
def load_models():
    """Load models once at app startup with SHAP support."""
    try:
        # Load from pkl files
        calibrated_model = joblib.load("clearscore_calibrated.pkl")
        encoders = joblib.load("clearscore_encoders.pkl")
        lgbm_model = joblib.load("clearscore_lgbm.pkl")
        
        # Load feature list from parquet
        cal_data = pd.read_parquet("clearscore_X_cal.parquet")
        required_features = cal_data.columns.tolist()
        
        # Initialize global variables in app module (needed for preprocess_applicant)
        app.calibrated_model = calibrated_model
        app.encoders = encoders
        app.required_features = required_features
        
        # Build SHAP explainer from base LightGBM model
        explainer = shap.TreeExplainer(lgbm_model)
        
        return calibrated_model, encoders, lgbm_model, explainer
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None, None


# =========================================================================
# SIDEBAR - NAVIGATION
# =========================================================================

st.sidebar.title("📋 Menu")
page = st.sidebar.radio(
    "Select an option:",
    ["📊 Score Applicant", "📖 Quick Guide", "⚙️ About"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**ClearScore** is an automated credit scoring system that assesses "
    "default risk for loan applicants based on historical credit data and demographics."
)


# =========================================================================
# PAGE: SCORE APPLICANT
# =========================================================================

if page == "📊 Score Applicant":
    st.header("Score an Applicant")
    
    # Load models
    calibrated_model, encoders, lgbm_model, explainer = load_models()
    
    if calibrated_model is None:
        st.error("Models could not be loaded.")
        st.stop()
    
    # Create tabs for different sections
    tab1, tab2, tab3 = st.tabs(["Personal Info", "Financial Info", "Additional Features"])
    
    with tab1:
        st.subheader("Personal Information")
        col1, col2 = st.columns(2)
        
        with col1:
            code_gender = st.selectbox("Gender", options=["M", "F"], key="gender")
            cnt_children = st.number_input("Number of children", min_value=0, max_value=20, value=0)
            name_family_status = st.selectbox(
                "Family status",
                options=["Single / not married", "Married", "Separated", "Divorced", "De facto union", "Widowed"],
                key="family_status"
            )
        
        with col2:
            birthday = st.date_input(
                "Birthday",
                value=date(1998, 1, 1),
                max_value=date.today(),
                help="Select your date of birth"
            )
            # Convert date to negative days since birth
            days_birth = -int((date.today() - birthday).days)
            
            name_education_type = st.selectbox(
                "Education level",
                options=["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary", "Academic degree"],
                key="education"
            )
            cnt_fam_members = st.number_input("Number of family members", min_value=1, max_value=10, value=1)
    
    with tab2:
        st.subheader("Financial Information")
        col1, col2 = st.columns(2)
        
        with col1:
            amt_income_total = st.number_input(
                "Annual income (in currency units)",
                min_value=0,
                value=202500,
                step=10000,
                help="Total household income"
            )
            amt_credit = st.number_input(
                "Loan amount requested",
                min_value=0,
                value=406597,
                step=10000
            )
        
        with col2:
            amt_annuity = st.number_input(
                "Loan annuity",
                min_value=0,
                value=24700,
                step=1000
            )
            amt_goods_price = st.number_input(
                "Price of goods",
                min_value=0,
                value=406597,
                step=10000
            )
        
        col1, col2 = st.columns(2)
        with col1:
            name_income_type = st.selectbox(
                "Income source",
                options=["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
                key="income_type"
            )
        
        with col2:
            name_contract_type = st.selectbox(
                "Contract type",
                options=["Cash loans", "Revolving loans"],
                key="contract_type"
            )
    
    with tab3:
        st.subheader("Additional Features")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            flag_own_car = st.selectbox("Own a car?", options=["Y", "N"], key="own_car")
            flag_own_realty = st.selectbox("Own real estate?", options=["Y", "N"], key="own_realty")
            flag_mobil = st.number_input("Has mobile phone?", min_value=0, max_value=1, value=1)
        
        with col2:
            flag_emp_phone = st.number_input("Employment phone?", min_value=0, max_value=1, value=1)
            flag_work_phone = st.number_input("Work phone?", min_value=0, max_value=1, value=0)
            flag_email = st.number_input("Has email?", min_value=0, max_value=1, value=0)
        
        with col3:
            flag_cont_mobile = st.number_input("Mobile contact?", min_value=0, max_value=1, value=1)
            flag_phone = st.number_input("Has phone?", min_value=0, max_value=1, value=0)
            has_employment = st.checkbox("I have employment history", value=True)
            
            if has_employment:
                employment_start_date = st.date_input(
                    "Employment Start Date",
                    value=date(2020, 1, 1),
                    max_value=date.today(),
                    help="When did you start your current employment?"
                )
                # Convert date to negative days employed
                days_employed = -float((date.today() - employment_start_date).days)
            else:
                days_employed = None
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            region_population_relative = st.slider(
                "Relative region population",
                min_value=0.0,
                max_value=1.0,
                value=0.018850
            )
        
        with col2:
            region_rating_client = st.number_input(
                "Region rating",
                min_value=1,
                max_value=4,
                value=2
            )
        
        with col3:
            weekday_number = st.slider(
                "Weekday application",
                min_value=0,
                max_value=6,
                value=3,
                format=None
            )
            # Map to day name
            weekday_map = {0: "MONDAY", 1: "TUESDAY", 2: "WEDNESDAY", 3: "THURSDAY", 4: "FRIDAY", 5: "SATURDAY", 6: "SUNDAY"}
            weekday_appr_process_start = weekday_map[weekday_number]
            st.caption(f"Selected: {weekday_appr_process_start}")
    
    # Submit button
    st.markdown("---")
    if st.button("🎯 Score This Applicant", use_container_width=True, type="primary"):
        
        try:
            # Create applicant request
            applicant = ApplicantRequest(
                name_contract_type=name_contract_type,
                code_gender=code_gender,
                flag_own_car=flag_own_car,
                flag_own_realty=flag_own_realty,
                cnt_children=int(cnt_children),
                amt_income_total=float(amt_income_total),
                amt_credit=float(amt_credit),
                amt_annuity=float(amt_annuity),
                amt_goods_price=float(amt_goods_price),
                name_income_type=name_income_type,
                name_education_type=name_education_type,
                name_family_status=name_family_status,
                name_housing_type="House / apartment",  # Default
                region_population_relative=float(region_population_relative),
                days_birth=int(days_birth),
                days_employed=float(days_employed),
                days_registration=float(-3648),  # Default
                days_id_publish=float(-2120),  # Default
                flag_mobil=int(flag_mobil),
                flag_emp_phone=int(flag_emp_phone),
                flag_work_phone=int(flag_work_phone),
                flag_cont_mobile=int(flag_cont_mobile),
                flag_phone=int(flag_phone),
                flag_email=int(flag_email),
                cnt_fam_members=float(cnt_fam_members),
                region_rating_client=int(region_rating_client),
                region_rating_client_w_city=int(region_rating_client),
                weekday_appr_process_start=weekday_appr_process_start,
                hour_appr_process_start=10,  # Default
                reg_region_not_live_region=0,  # Default
                reg_region_not_work_region=0,  # Default
                live_region_not_work_region=0,  # Default
                reg_city_not_live_city=0,  # Default
                reg_city_not_work_city=0,  # Default
                live_city_not_work_city=0,  # Default
            )
            
            # Preprocess
            X = preprocess_applicant(applicant)
            
            # Score
            predictions = calibrated_model.predict_proba(X)
            default_probability = float(predictions[0, 1])
            
            # Map to risk tier (uses thresholds from app module)
            risk_tier, recommendation = map_to_risk_tier(default_probability)
            
            # Generate explanation
            applicant_data = applicant.dict()
            explanation = generate_explanation(
                applicant_data=applicant_data,
                default_probability=default_probability,
                risk_tier=risk_tier
            )
            
            # Display results
            st.markdown("---")
            st.subheader("📈 Scoring Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Default Probability", f"{default_probability*100:.2f}%")
            
            with col2:
                st.metric("Risk Tier", risk_tier)
            
            with col3:
                st.metric("Recommendation", recommendation)
            
            # Show risk gauge
            st.markdown("**Risk Assessment Gauge**")
            col1, col2, col3 = st.columns([0.2, 0.6, 0.2])
            with col2:
                # Create a simple gauge-like display using app.py thresholds
                if default_probability < THRESHOLD_LOW:
                    st.success(f"✅ {default_probability*100:.2f}% - LOW RISK", icon="✅")
                elif default_probability < THRESHOLD_MEDIUM:
                    st.warning(f"⚠️ {default_probability*100:.2f}% - MEDIUM RISK", icon="⚠️")
                elif default_probability < THRESHOLD_HIGH:
                    st.error(f"❌ {default_probability*100:.2f}% - HIGH RISK", icon="❌")
                else:
                    st.error(f"🚫 {default_probability*100:.2f}% - VERY HIGH RISK", icon="🚫")
            
            # Show explanation
            st.markdown("**Decision Explanation**")
            st.info(explanation)
            
            # =========================================================================
            # SHAP EXPLANATION
            # =========================================================================
            st.markdown("---")
            st.subheader("🔍 Why This Score? (SHAP Explanation)")
            
            # Compute SHAP values for this applicant
            shap_values = explainer.shap_values(X)
            
            # TreeExplainer on a binary classifier returns a list of 2 arrays
            # Index 1 = SHAP values for class 1 (default)
            if isinstance(shap_values, list):
                sv = shap_values[1][0]   # shape: (n_features,)
            else:
                sv = shap_values[0]      # some versions return single array
            
            feature_names = X.columns.tolist()
            
            # Build a sorted DataFrame of SHAP values
            shap_df = pd.DataFrame({
                "feature": feature_names,
                "shap_value": sv
            })
            shap_df["abs_shap"] = shap_df["shap_value"].abs()
            shap_df = shap_df.sort_values("abs_shap", ascending=False).head(10)
            shap_df = shap_df.sort_values("shap_value", ascending=True)  # for horizontal bar
            
            # Plot
            fig, ax = plt.subplots(figsize=(8, 5))
            
            colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in shap_df["shap_value"]]
            
            ax.barh(shap_df["feature"], shap_df["shap_value"], color=colors)
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
            ax.set_xlabel("SHAP Value (impact on default probability)")
            ax.set_title("Top 10 Features Driving This Decision")
            ax.tick_params(axis="y", labelsize=9)
            
            # Annotate bars with values
            for i, (val, name) in enumerate(zip(shap_df["shap_value"], shap_df["feature"])):
                ax.text(
                    val + (0.001 if val >= 0 else -0.001),
                    i,
                    f"{val:+.4f}",
                    va="center",
                    ha="left" if val >= 0 else "right",
                    fontsize=8
                )
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)  # prevent memory leak across reruns
            
            st.caption("🔴 Red bars push toward default risk. 🟢 Green bars push toward approval.")
            
            # Summary table
            st.markdown("**Applicant Summary**")
            summary_data = {
                "Feature": ["Income", "Requested Credit", "Credit-to-Income Ratio", "Age (years)", "Family Members", "Education"],
                "Value": [
                    f"${amt_income_total:,.0f}",
                    f"${amt_credit:,.0f}",
                    f"{(amt_credit/amt_income_total):.2f}x",
                    f"{abs(days_birth)//365}",
                    f"{cnt_fam_members}",
                    name_education_type
                ]
            }
            st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)
        
        except Exception as e:
            st.error(f"❌ Error during scoring: {str(e)}")


# =========================================================================
# PAGE: QUICK GUIDE
# =========================================================================

elif page == "📖 Quick Guide":
    st.header("📖 Quick Guide")
    
    st.markdown("""
    ### About ClearScore
    
    ClearScore is an automated credit scoring system that predicts the probability of 
    loan default for applicants. It uses machine learning (LightGBM) trained on historical 
    credit data to assess credit risk.
    
    ### Risk Tiers
    
    The system classifies applicants into four risk tiers:
    
    - **🟢 Low Risk (< 5%)**: Favorable lending candidate - Approval recommended
    - **🟡 Medium Risk (5-15%)**: Moderate risk - Further review recommended
    - **🔴 High Risk (15-30%)**: Elevated risk - Careful review needed
    - **⚫ Very High Risk (> 30%)**: Very high risk - Approval not recommended
    
    ### Key Features Used in Scoring
    
    **Personal Information:**
    - Age (calculated from days of birth)
    - Family status and education
    - Number of dependents
    
    **Financial Information:**
    - Annual income
    - Loan amount requested
    - Income-to-debt ratio
    - Credit history (bureau data)
    
    **Digital Presence:**
    - Contact information availability
    - Phone and email verification
    
    **Application Details:**
    - Contract type (cash vs. revolving)
    - Property ownership
    - Employment status
    
    ### How Scoring Works
    
    1. **Data Collection** - Applicant information is gathered
    2. **Feature Engineering** - Data is processed and encoded
    3. **Model Prediction** - LightGBM model estimates default probability
    4. **Calibration** - Probability is calibrated for accuracy
    5. **Risk Classification** - Probability is mapped to risk tier
    6. **Explanation Generation** - Human-readable explanation is created
    
    ### Model Accuracy
    
    The model achieves robust performance on historical credit data with proper 
    calibration to ensure reliable probability estimates.
    """)


# =========================================================================
# PAGE: ABOUT
# =========================================================================

elif page == "⚙️ About":
    st.header("⚙️ About")
    
    st.markdown("""
    ### ClearScore API
    
    **Version:** 1.0.0
    
    **Technology Stack:**
    - Backend: FastAPI + Uvicorn
    - ML Framework: LightGBM + Scikit-learn
    - Frontend Demo: Streamlit
    - Data Processing: Pandas + NumPy
    
    ### System Architecture
    
    ```
    Customer Request
        ↓
    FastAPI Endpoint (/score)
        ↓
    Input Validation (Pydantic)
        ↓
    Feature Preprocessing
        ↓
    Model Prediction (LightGBM)
        ↓
    Probability Calibration
        ↓
    Risk Tier Assignment
        ↓
    Explanation Generation
        ↓
    JSON Response
    ```
    
    ### Files
    
    - **app.py** - Main FastAPI application
    - **explain.py** - Explanation generation module
    - **streamlit_demo.py** - This demo interface
    - **clearscore_calibrated.pkl** - Calibrated classifier model
    - **clearscore_lgbm.pkl** - LightGBM base model
    - **clearscore_encoders.pkl** - Categorical feature encoders
    - **requirements.txt** - Python dependencies
    
    ### Running the System
    
    **Start the API:**
    ```bash
    python app.py
    # or
    uvicorn app:app --reload --port 8000
    ```
    
    **Run this demo:**
    ```bash
    streamlit run streamlit_demo.py
    ```
    
    **API Documentation:**
    After starting the API, visit `http://localhost:8000/docs`
    
    ### Contact & Support
    
    For issues or questions, please refer to the project documentation or contact the development team.
    """)
    
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📊 **API Endpoint**\nhttp://localhost:8000")
    with col2:
        st.info("📚 **API Docs**\nhttp://localhost:8000/docs")
    with col3:
        st.info("🎮 **Demo App**\nhttp://localhost:8501")
