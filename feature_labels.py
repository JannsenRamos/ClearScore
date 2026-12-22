"""
Plain-English names for model features, shared by the showcase API
(showcase_api.py) and the results export (export_showcase.py).

Features without an entry fall back to a tidied version of the column name.
"""

FEATURE_LABELS = {
    "EXT_SOURCE_1": "Bureau score 1",
    "EXT_SOURCE_2": "Bureau score 2",
    "EXT_SOURCE_3": "Bureau score 3",
    "CREDIT_GOODS_RATIO": "Loan vs. price of goods",
    "CREDIT_INCOME_RATIO": "Loan vs. income",
    "ANNUITY_INCOME_RATIO": "Repayment vs. income",
    "INSTAL_LATE_RATE": "Share of past instalments paid late",
    "INSTAL_PAYMENT_DELAY_MAX": "Longest past payment delay",
    "INSTAL_PAYMENT_DELAY_MEAN": "Average past payment delay",
    "INSTAL_SHORTFALL_MEAN": "Average past payment shortfall",
    "INSTAL_COUNT": "Past instalments on record",
    "DAYS_EMPLOYED": "Time at current job",
    "DAYS_BIRTH": "Age",
    "DAYS_ID_PUBLISH": "Time since ID was issued",
    "DAYS_REGISTRATION": "Time since registration change",
    "POS_CNT_INSTALMENT_FUTURE_MEAN": "Instalments left on past loans",
    "POS_RECORD_COUNT": "Point-of-sale loan records",
    "AMT_ANNUITY": "Repayment amount",
    "AMT_CREDIT": "Loan amount",
    "AMT_GOODS_PRICE": "Price of goods financed",
    "AMT_INCOME_TOTAL": "Income",
    "PREV_CNT_PAYMENT_MEAN": "Average term of past applications",
    "PREV_CNT_PAYMENT_SUM": "Total term of past applications",
    "PREV_STATUS_Refused": "Past applications refused",
    "PREV_AMT_APPLICATION_MEAN": "Average past amount applied for",
    "PREV_DAYS_DECISION_MIN": "Time since oldest past application",
    "BUREAU_AMT_CREDIT_SUM_DEBT_MEAN": "Average debt at other lenders",
    "BUREAU_AMT_CREDIT_MAX_OVERDUE_MEAN": "Largest overdue amount at other lenders",
    "BUREAU_CREDIT_DAY_OVERDUE_MAX": "Longest overdue at other lenders",
    "NAME_EDUCATION_TYPE": "Education",
    "NAME_INCOME_TYPE": "Income type",
    "OCCUPATION_TYPE": "Occupation",
    "ORGANIZATION_TYPE": "Employer type",
    "OWN_CAR_AGE": "Age of car owned",
    "CC_UTILIZATION_MEAN": "Credit card utilisation",
    "CC_TOTAL_DRAWINGS_MEAN": "Credit card drawings",
    "CNT_FAM_MEMBERS": "Family size",
    "FLAG_DOCUMENT_3": "Provided document 3",
    "REGION_RATING_CLIENT": "Region rating",
    "REGION_RATING_CLIENT_W_CITY": "Region rating (with city)",
    "REGION_POPULATION_RELATIVE": "Region population density",
    "NAME_CONTRACT_TYPE": "Loan type",
}


def feature_label(name: str) -> str:
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    return name.replace("_", " ").capitalize()
