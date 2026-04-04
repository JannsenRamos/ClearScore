"""
Generate human-readable explanations for credit scoring decisions.
Includes SHAP-based feature importance analysis.
"""

def generate_explanation(
    applicant_data: dict,
    default_probability: float,
    risk_tier: str,
    top_features: list = None
) -> str:
    """
    Generate a narrative explanation for the credit decision.
    
    Args:
        applicant_data: Dictionary of applicant features (uppercase keys)
        default_probability: Model's predicted default probability (0-1)
        risk_tier: Risk category (Low, Medium, High, Very High)
        top_features: List of (feature_name, shap_value) tuples sorted by importance
    
    Returns:
        Human-readable explanation string with SHAP insights
    """
    
    prob_pct = default_probability * 100
    
    # Build the narrative
    explanation = f"Based on the analysis, this applicant has a {prob_pct:.2f}% estimated probability of default. "
    explanation += f"This corresponds to a '{risk_tier}' risk tier. "
    
    # Add key decision factors from applicant data
    if applicant_data.get("amt_income_total"):
        income = applicant_data["amt_income_total"]
        explanation += f"The applicant has a stated income of {income:,.0f}. "
    
    if applicant_data.get("amt_credit"):
        credit = applicant_data["amt_credit"]
        explanation += f"The requested credit amount is {credit:,.0f}. "
    
    # Add top SHAP features if available
    if top_features:
        explanation += "\n\nKey factors influencing this score:\n"
        for i, (feature_name, shap_value) in enumerate(top_features, 1):
            direction = "increases" if shap_value > 0 else "decreases"
            feature_display = feature_name.lower().replace("_", " ").title()
            explanation += f"  {i}. {feature_display}: {abs(shap_value):.4f} ({direction} default risk)\n"
    
    # Add decision context
    explanation += "\n"
    if risk_tier == "Low":
        explanation += "This applicant appears to be a favorable lending candidate with strong indicators."
    elif risk_tier == "Medium":
        explanation += "This applicant presents moderate credit risk. Further assessment may be warranted."
    elif risk_tier == "High":
        explanation += "This applicant presents elevated credit risk and should be reviewed carefully."
    else:  # Very High
        explanation += "This applicant presents very high credit risk and approval is not recommended."
    
    return explanation
