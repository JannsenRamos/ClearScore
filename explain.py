"""
Generate human-readable explanations for credit scoring decisions.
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
        applicant_data: Dictionary of applicant features
        default_probability: Model's predicted default probability
        risk_tier: Risk category (Low, Medium, High, Very High)
        top_features: List of (feature_name, importance) tuples
    
    Returns:
        Human-readable explanation string
    """
    
    prob_pct = default_probability * 100
    
    # Build the narrative
    explanation = f"Based on the analysis, this applicant has a {prob_pct:.1f}% estimated probability of default. "
    explanation += f"This corresponds to a '{risk_tier}' risk tier. "
    
    # Add key decision factors
    if applicant_data.get("AMT_INCOME_TOTAL"):
        income = applicant_data["AMT_INCOME_TOTAL"]
        explanation += f"The applicant has a stated income of {income:,.0f}. "
    
    if applicant_data.get("AMT_CREDIT"):
        credit = applicant_data["AMT_CREDIT"]
        explanation += f"The requested credit amount is {credit:,.0f}. "
    
    # Context based on risk tier
    if risk_tier == "Low":
        explanation += "This applicant appears to be a favorable lending candidate with strong indicators."
    elif risk_tier == "Medium":
        explanation += "This applicant presents moderate credit risk. Further assessment may be warranted."
    elif risk_tier == "High":
        explanation += "This applicant presents elevated credit risk and should be reviewed carefully."
    else:  # Very High
        explanation += "This applicant presents very high credit risk and approval is not recommended."
    
    return explanation
