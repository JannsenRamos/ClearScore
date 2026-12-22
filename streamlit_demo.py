"""
Explainable Credit Scorer Streamlit Demo App

Interactive demonstration of the credit scoring system.
Run with: streamlit run streamlit_demo.py
"""
import joblib
import shap
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import date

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

RISK_COLORS = {
    "Low": "#16a34a",
    "Medium": "#f59e0b",
    "High": "#ea580c",
    "Very High": "#dc2626",
}
GAUGE_MAX = 0.5  # display range; probabilities above this are clipped and labeled

# =========================================================================
# PAGE CONFIG
# =========================================================================

st.set_page_config(
    page_title="Explainable Credit Scorer",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Explainable Credit Scorer")
st.caption(
    "Calibrated default-probability scoring for loan applicants, with "
    "SHAP-based explanations for every decision."
)


# =========================================================================
# LOAD MODELS
# =========================================================================

@st.cache_resource
def load_models():
    """Load models once at app startup with SHAP support."""
    try:
        calibrated_model = joblib.load("credit_scorer_calibrated.pkl")
        encoders = joblib.load("credit_scorer_encoders.pkl")
        lgbm_model = joblib.load("credit_scorer_lgbm.pkl")

        cal_data = pd.read_parquet("credit_scorer_X_cal.parquet")
        required_features = cal_data.columns.tolist()

        # Initialize global variables in app module (needed for preprocess_applicant)
        app.calibrated_model = calibrated_model
        app.encoders = encoders
        app.required_features = required_features

        explainer = shap.TreeExplainer(lgbm_model)

        return calibrated_model, encoders, lgbm_model, explainer
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None


def render_gauge(probability: float) -> plt.Figure:
    """Horizontal risk meter: colored tier bands with a marker at the
    applicant's probability. Replaces the old 3x-repeated metric/box/text
    display with a single visual."""
    fig, ax = plt.subplots(figsize=(8, 1.6))

    bands = [
        (0.0, THRESHOLD_LOW, RISK_COLORS["Low"]),
        (THRESHOLD_LOW, THRESHOLD_MEDIUM, RISK_COLORS["Medium"]),
        (THRESHOLD_MEDIUM, THRESHOLD_HIGH, RISK_COLORS["High"]),
        (THRESHOLD_HIGH, GAUGE_MAX, RISK_COLORS["Very High"]),
    ]
    for start, end, color in bands:
        ax.barh(0, end - start, left=start, height=0.6, color=color, edgecolor="white")

    marker_x = min(probability, GAUGE_MAX)
    ax.plot([marker_x, marker_x], [-0.45, 0.45], color="#0f172a", linewidth=2.5, zorder=5)
    label = f"{probability * 100:.2f}%"
    if probability > GAUGE_MAX:
        label += " (off scale)"
    ax.annotate(
        label,
        xy=(marker_x, 0.45),
        xytext=(marker_x, 0.9),
        ha="center",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        arrowprops=dict(arrowstyle="-", color="#0f172a", linewidth=1),
    )

    ax.set_xlim(0, GAUGE_MAX)
    ax.set_ylim(-1, 1.3)
    ax.set_yticks([])
    ax.set_xticks([0, THRESHOLD_LOW, THRESHOLD_MEDIUM, THRESHOLD_HIGH, GAUGE_MAX])
    ax.set_xticklabels([f"{t*100:.0f}%" for t in [0, THRESHOLD_LOW, THRESHOLD_MEDIUM, THRESHOLD_HIGH, GAUGE_MAX]])
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="x", labelsize=9, colors="#475569")
    plt.tight_layout()
    return fig


def render_shap_chart(shap_df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [RISK_COLORS["Very High"] if v > 0 else "#2563eb" for v in shap_df["shap_value"]]
    ax.barh(shap_df["feature"], shap_df["shap_value"], color=colors)
    ax.axvline(0, color="#94a3b8", linewidth=0.8, linestyle="--")
    ax.set_xlabel("SHAP value (impact on default probability)")
    ax.set_title("Top 10 features driving this decision")
    ax.tick_params(axis="y", labelsize=9)
    for i, val in enumerate(shap_df["shap_value"]):
        ax.text(
            val + (0.001 if val >= 0 else -0.001),
            i,
            f"{val:+.4f}",
            va="center",
            ha="left" if val >= 0 else "right",
            fontsize=8,
        )
    plt.tight_layout()
    return fig


def render_results(result: dict) -> None:
    """Render a single, non-redundant results block from a stored scoring result."""
    st.divider()
    st.subheader("Scoring result")

    col1, col2, col3 = st.columns(3)
    col1.metric("Default probability", f"{result['probability'] * 100:.2f}%")
    col2.metric("Risk tier", result["risk_tier"])
    col3.metric("Recommendation", result["recommendation"])

    st.pyplot(render_gauge(result["probability"]))
    plt.close("all")

    st.markdown("**Decision explanation**")
    st.write(result["explanation"])

    st.divider()
    st.subheader("Why this score")
    st.pyplot(render_shap_chart(result["shap_df"]))
    plt.close("all")
    st.caption("Red bars push the score toward default risk. Blue bars push toward approval.")

    st.markdown("**Applicant summary**")
    st.dataframe(result["summary_df"], use_container_width=True, hide_index=True)


# =========================================================================
# SIDEBAR - NAVIGATION
# =========================================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a page",
    ["Score Applicant", "Quick Guide", "About"],
    label_visibility="collapsed",
)

st.sidebar.divider()
st.sidebar.caption(
    "Explainable Credit Scorer assesses loan-default risk from applicant financial and "
    "demographic data using a calibrated LightGBM model."
)


# =========================================================================
# PAGE: SCORE APPLICANT
# =========================================================================

if page == "Score Applicant":
    st.header("Score an applicant")

    calibrated_model, encoders, lgbm_model, explainer = load_models()

    if calibrated_model is None:
        st.error("Models could not be loaded.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["Personal Info", "Financial Info", "Additional Features"])

    with tab1:
        st.subheader("Personal information")
        col1, col2 = st.columns(2)

        with col1:
            code_gender = st.selectbox(
                "Gender", options=["M", "F"], key="gender",
                help="Applicant's gender, as recorded on the application.",
            )
            cnt_children = st.number_input(
                "Number of children", min_value=0, max_value=20, value=0,
                help="Number of children the applicant has.",
            )
            name_family_status = st.selectbox(
                "Family status",
                options=["Single / not married", "Married", "Separated", "Divorced", "De facto union", "Widowed"],
                key="family_status",
                help="Applicant's marital/family status.",
            )

        with col2:
            birthday = st.date_input(
                "Birthday",
                value=date(1998, 1, 1),
                max_value=date.today(),
                help="Date of birth — used to calculate the applicant's age at "
                     "application, one of the model's inputs.",
            )
            days_birth = -int((date.today() - birthday).days)

            name_education_type = st.selectbox(
                "Education level",
                options=["Secondary / secondary special", "Higher education", "Incomplete higher", "Lower secondary", "Academic degree"],
                key="education",
                help="Highest level of education the applicant has completed.",
            )
            cnt_fam_members = st.number_input(
                "Number of family members", min_value=1, max_value=10, value=1,
                help="Total people in the applicant's household, including the applicant.",
            )

    with tab2:
        st.subheader("Financial information")
        col1, col2 = st.columns(2)

        with col1:
            amt_income_total = st.number_input(
                "Annual income (in currency units)",
                min_value=0,
                value=202500,
                step=10000,
                help="Total household income.",
            )
            amt_credit = st.number_input(
                "Loan amount requested", min_value=0, value=406597, step=10000,
                help="The total credit amount being requested for this loan.",
            )

        with col2:
            amt_annuity = st.number_input(
                "Loan annuity", min_value=0, value=24700, step=1000,
                help="The fixed periodic (annuity-style) repayment amount for this loan.",
            )
            amt_goods_price = st.number_input(
                "Price of goods", min_value=0, value=406597, step=10000,
                help="For a consumer loan, the price of the goods being financed. "
                     "Often close to the loan amount.",
            )

        col1, col2 = st.columns(2)
        with col1:
            name_income_type = st.selectbox(
                "Income source",
                options=["Working", "Commercial associate", "Pensioner", "State servant", "Student"],
                key="income_type",
                help="Where the applicant's income comes from.",
            )
        with col2:
            name_contract_type = st.selectbox(
                "Contract type", options=["Cash loans", "Revolving loans"], key="contract_type",
                help="Cash loans are a lump-sum installment loan; revolving loans "
                     "work like a credit line you draw down and repay repeatedly.",
            )

    with tab3:
        st.subheader("Additional features")
        col1, col2, col3 = st.columns(3)

        with col1:
            flag_own_car = st.selectbox(
                "Owns a car?", options=["Y", "N"], key="own_car",
                help="Whether the applicant owns a car.",
            )
            flag_own_realty = st.selectbox(
                "Owns real estate?", options=["Y", "N"], key="own_realty",
                help="Whether the applicant owns a house or flat.",
            )
            flag_mobil = st.checkbox(
                "Has a mobile phone", value=True,
                help="Whether the applicant provided a mobile phone number.",
            )

        with col2:
            flag_emp_phone = st.checkbox(
                "Has an employment phone", value=True,
                help="Whether the applicant provided a phone number for their employer.",
            )
            flag_work_phone = st.checkbox(
                "Has a work phone", value=False,
                help="Whether the applicant provided a work-related contact phone number.",
            )
            flag_email = st.checkbox(
                "Has an email on file", value=False,
                help="Whether the applicant provided an email address.",
            )

        with col3:
            flag_cont_mobile = st.checkbox(
                "Mobile phone is reachable", value=True,
                help="Whether the applicant's mobile phone number could actually be reached.",
            )
            flag_phone = st.checkbox(
                "Has a home phone", value=False,
                help="Whether the applicant provided a home phone number.",
            )
            has_employment = st.checkbox(
                "Has employment history", value=True,
                help="Whether the applicant is currently employed. If unchecked, "
                     "employment length is left unknown rather than assumed to be zero.",
            )

            if has_employment:
                employment_start_date = st.date_input(
                    "Employment start date",
                    value=date(2020, 1, 1),
                    max_value=date.today(),
                    help="When did you start your current employment?",
                )
                days_employed = -float((date.today() - employment_start_date).days)
            else:
                days_employed = None

        col1, col2, col3 = st.columns(3)
        with col1:
            region_population_relative = st.slider(
                "Relative region population", min_value=0.0, max_value=1.0, value=0.018850,
                help="Normalized population density of the region the applicant lives "
                     "in — a higher value means a more densely populated region.",
            )
        with col2:
            region_rating_client = st.number_input(
                "Region rating", min_value=1, max_value=4, value=2,
                help="Home Credit's own rating of the applicant's region (1 = best).",
            )
        with col3:
            weekday_number = st.slider(
                "Weekday application", min_value=0, max_value=6, value=3,
                help="Day of the week the loan application is being submitted.",
            )
            weekday_map = {0: "MONDAY", 1: "TUESDAY", 2: "WEDNESDAY", 3: "THURSDAY", 4: "FRIDAY", 5: "SATURDAY", 6: "SUNDAY"}
            weekday_appr_process_start = weekday_map[weekday_number]
            st.caption(f"Selected: {weekday_appr_process_start}")

        st.caption(
            "Housing type, registration/ID recency, and address-mismatch flags "
            "are not collected here and use representative fixed defaults — "
            "the model was trained on them but this demo doesn't expose every field."
        )

    st.divider()
    if st.button("Score this applicant", use_container_width=True, type="primary"):
        try:
            with st.spinner("Scoring applicant..."):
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
                    name_housing_type="House / apartment",  # not collected — see caption above
                    region_population_relative=float(region_population_relative),
                    days_birth=int(days_birth),
                    days_employed=float(days_employed) if days_employed is not None else 0.0,
                    days_registration=float(-3648),  # not collected — see caption above
                    days_id_publish=float(-2120),  # not collected — see caption above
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
                    hour_appr_process_start=10,  # not collected — see caption above
                    reg_region_not_live_region=0,  # not collected — see caption above
                    reg_region_not_work_region=0,
                    live_region_not_work_region=0,
                    reg_city_not_live_city=0,
                    reg_city_not_work_city=0,
                    live_city_not_work_city=0,
                )

                X = preprocess_applicant(applicant)

                predictions = calibrated_model.predict_proba(X)
                default_probability = float(predictions[0, 1])
                risk_tier, recommendation = map_to_risk_tier(default_probability)

                # SHAP values, computed before the explanation so the plain-English
                # text can actually cite the top drivers (previously computed after,
                # so the UI's explanation always fell back to the generic sentence).
                shap_values = explainer.shap_values(X)
                sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
                feature_names = X.columns.tolist()

                shap_df = pd.DataFrame({"feature": feature_names, "shap_value": sv})
                shap_df["abs_shap"] = shap_df["shap_value"].abs()
                shap_df = shap_df.sort_values("abs_shap", ascending=False).head(10)
                shap_df = shap_df.sort_values("shap_value", ascending=True)

                top_indices = np.argsort(np.abs(sv))[-5:][::-1]
                top_features = [(feature_names[i], float(sv[i])) for i in top_indices]

                explanation = generate_explanation(
                    applicant_data=applicant.model_dump(),
                    default_probability=default_probability,
                    risk_tier=risk_tier,
                    top_features=top_features,
                )

                income_safe = amt_income_total if amt_income_total > 0 else None
                summary_df = pd.DataFrame(
                    {
                        "Feature": ["Income", "Requested Credit", "Credit-to-Income Ratio", "Age (years)", "Family Members", "Education"],
                        "Value": [
                            f"${amt_income_total:,.0f}",
                            f"${amt_credit:,.0f}",
                            f"{(amt_credit / income_safe):.2f}x" if income_safe else "n/a (income is 0)",
                            f"{abs(days_birth) // 365}",
                            f"{cnt_fam_members}",
                            name_education_type,
                        ],
                    }
                )

                st.session_state["result"] = {
                    "probability": default_probability,
                    "risk_tier": risk_tier,
                    "recommendation": recommendation,
                    "explanation": explanation,
                    "shap_df": shap_df,
                    "summary_df": summary_df,
                }
        except Exception as e:
            st.error(f"Error during scoring: {e}")

    if "result" in st.session_state:
        render_results(st.session_state["result"])


# =========================================================================
# PAGE: QUICK GUIDE
# =========================================================================

elif page == "Quick Guide":
    st.header("Quick guide")

    st.markdown("""
Explainable Credit Scorer predicts the probability of loan default from applicant financial
and demographic data, using a LightGBM model with sigmoid-calibrated
probabilities.

**Risk tiers**

| Tier | Probability | Recommendation |
|---|---|---|
| Low | below 8% | APPROVE |
| Medium | 8%–16.4% | REVIEW |
| High | 16.4%–25% | LIKELY REJECT |
| Very High | above 25% | REJECT |

The Medium tier exists so a human reviews the decision rather than the model
deciding outright — see the About page for how these thresholds were set.

**Pipeline**: applicant data → feature encoding → LightGBM prediction →
sigmoid calibration → risk tier → SHAP explanation.
""")


# =========================================================================
# PAGE: ABOUT
# =========================================================================

elif page == "About":
    st.header("About")

    st.markdown("""
**Stack**: FastAPI backend, Streamlit demo UI, LightGBM + scikit-learn model,
SHAP for explainability.

**Architecture**

```
Applicant data
    -> FastAPI /score endpoint
    -> Pydantic input validation
    -> Feature preprocessing (encoding, column alignment)
    -> LightGBM prediction
    -> Sigmoid probability calibration
    -> Risk tier assignment
    -> SHAP-based explanation
    -> JSON response
```

**Model validation**: see `metrics.json` / the README for held-out AUC,
precision/recall, Brier score, and how the decision threshold was derived.

**Running locally**
```bash
uvicorn app:app --port 8000      # API
streamlit run streamlit_demo.py  # this demo
```
""")

    st.divider()
    col1, col2 = st.columns(2)
    col1.info("API endpoint\n\nhttp://localhost:8000")
    col2.info("API docs\n\nhttp://localhost:8000/docs")
