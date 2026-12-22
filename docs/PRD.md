# Explainable Credit Scorer

*Explainable Alternative Credit Scoring Engine*

| | |
|---|---|
| **Document Type** | Product Requirements Document v1.0 |
| **Status** | Planning Phase |
| **Date** | March 2026 |
| **Regulatory Lens** | EU AI Act (High-Risk AI System Classification) |

## 1. Executive Summary

Explainable Credit Scorer is an explainable alternative credit scoring engine designed for fintech lenders and financial institutions that serve thin-file or credit-invisible customers. It combines behavioral time series features with gradient boosting models, then wraps every score in a SHAP-driven plain-language narrative explaining exactly why that score was assigned.

> *"Most credit scoring projects stop at AUC. Explainable Credit Scorer stops at the explanation — producing the kind of human-readable risk narrative that regulators are now demanding in production systems."*

| Attribute | Detail |
|---|---|
| Project Name | Explainable Credit Scorer |
| Version | 1.0 |
| Project Type | Side project / DS-MLE portfolio piece |
| Data Source | Home Credit Default Risk dataset (Kaggle) |
| Target Audience | Fintech lenders, traditional banks, RegTech teams |
| Regulatory Lens | EU AI Act — High-Risk AI System (credit scoring) |
| Target Completion | 10–12 weeks |
| Deployment | FastAPI backend + Streamlit or React frontend |

## 2. Problem Statement

### 2.1 The Credit Invisibility Gap

Traditional credit scoring relies almost exclusively on historical credit bureau data. This structurally excludes an estimated 49 million individuals who lack sufficient credit history — not because they are high risk, but because they are invisible to the system. Fintech lenders increasingly need models that use alternative signals to assess these customers fairly.

### 2.2 The Explainability Deficit

Even where alternative credit models exist, they are typically black boxes. A score is returned with no explanation. This creates two compounding problems:

- **Regulatory exposure** — the EU AI Act classifies credit scoring as a high-risk AI system, requiring transparency, bias documentation, and human-readable justifications for automated decisions.
- **Business risk** — a lender that cannot explain a rejection cannot defend it legally or operationally.

Explainable Credit Scorer solves both: better signal coverage through alternative features, and built-in explainability that satisfies regulatory requirements by design.

## 3. Product Vision

Explainable Credit Scorer answers a question that existing systems cannot: not just *what* is this applicant's risk score, but *why* — in plain language, per applicant, in a format that a credit officer, a regulator, or the applicant themselves can understand.

The output is not a number. It is a confidence-annotated risk profile:

- A probability of default score (0–1)
- A risk tier classification (Low / Medium / High / Declined)
- A SHAP-driven narrative: the top 3 factors driving the score, expressed in plain English
- A fairness audit flag: whether protected attributes correlate with score variance

## 4. Novel Contribution

> *The novelty is not the model. It is the explainability architecture — converting SHAP values into structured, human-readable narratives rather than static waterfall charts.*

Most portfolio credit scoring projects produce a trained XGBoost model and a SHAP summary plot. Explainable Credit Scorer goes further in three ways:

| Layer | What Most Projects Do | What Explainable Credit Scorer Does |
|---|---|---|
| Features | Static application data only | Behavioral time series: income regularity, spending volatility, balance trends over 12 months |
| Model | XGBoost or LightGBM, tuned for AUC | Same — but with calibrated probabilities (Platt scaling) so scores are meaningful, not just ordinal |
| Explainability | SHAP waterfall chart | SHAP values → structured narrative template → plain-English per-applicant explanation |
| Fairness | Not addressed | Disparate impact audit across age/gender proxies using Aequitas or Fairlearn |
| Output | Score | Score + risk tier + narrative + fairness flag |

## 5. Functional Requirements

| ID | Requirement | Detail |
|---|---|---|
| FR-01 | Data Ingestion & Feature Engineering | Load Home Credit dataset. Engineer time series features from bureau balance and credit card balance tables: 12-month income stability score, spending volatility index, balance trajectory slope. |
| FR-02 | Baseline Model | Train LightGBM classifier. Optimize for AUC-ROC with class imbalance handled via SMOTE or scale_pos_weight. Target: AUC > 0.78 on held-out test set. |
| FR-03 | Probability Calibration | Apply Platt scaling or isotonic regression so output probabilities are calibrated. A score of 0.72 should mean 72% default likelihood — not just a relative rank. |
| FR-04 | SHAP Explainability Layer ★ | Compute SHAP values per prediction. Extract top 3 contributing features. Map feature names and directions to a plain-English narrative template. Output: human-readable paragraph per applicant. |
| FR-05 | Fairness Audit Module | Use Fairlearn or Aequitas to compute disparate impact ratio across gender and age proxies. Flag predictions where protected attribute correlation exceeds threshold. |
| FR-06 | Risk Tier Classification | Segment calibrated probability into 4 tiers: Low (0–0.25), Medium (0.25–0.5), High (0.5–0.75), Declined (>0.75). Thresholds configurable. |
| FR-07 | API Serving | FastAPI endpoint accepting applicant feature JSON. Returns: score, tier, narrative, fairness flag, and top SHAP features. |
| FR-08 | Demo Interface | Streamlit dashboard: input applicant features manually or upload CSV. Displays score profile, narrative, and SHAP visualization side by side. |

★ *FR-04 is the primary novel contribution. The explainability narrative layer is what separates this from standard portfolio credit models.*

## 6. Explainability Narrative — Design Spec

The narrative engine converts raw SHAP values into structured text using a template system. This is not LLM generation — it is deterministic, auditable, and reproducible, which is exactly what regulators require.

### 6.1 Template Logic

For each applicant, the system:

1. Identifies the top 3 SHAP features by absolute magnitude
2. Determines direction: positive SHAP = increases default risk, negative = decreases it
3. Selects from a pre-written phrase bank keyed to feature name + direction + magnitude bucket
4. Assembles phrases into a coherent 2–3 sentence paragraph

### 6.2 Example Output

> **Risk Score:** 0.61 | **Tier:** HIGH
>
> **Narrative:** This applicant's risk profile is primarily driven by high spending volatility over the past 12 months, which significantly increases estimated default likelihood. This is partially offset by a stable employment history. Additionally, the applicant's external bureau balance trend shows a gradual increase that adds moderate risk.

## 7. Technical Architecture

| Stage | Component | Output Artifact |
|---|---|---|
| 1. Data Prep | Pandas — merge 7 Home Credit tables | Flat feature matrix per applicant |
| 2. Time Series Features | Rolling window aggregations (3 / 6 / 12 month) | Stability, volatility, and trend features |
| 3. Model Training | LightGBM + Optuna hyperparameter search | Trained model, AUC / F1 eval report |
| 4. Calibration | Platt scaling on validation set | Calibrated probability output |
| 5. SHAP Layer | shap.TreeExplainer | Per-applicant SHAP values |
| 6. Narrative Engine | Template system (Python) | Plain-English explanation paragraph |
| 7. Fairness Audit | Fairlearn / Aequitas | Disparate impact report |
| 8. API | FastAPI | JSON risk profile endpoint |
| 9. Demo UI | Streamlit | Interactive scoring dashboard |

## 8. Data Strategy

### 8.1 Primary Dataset

Home Credit Default Risk (Kaggle, 2018). ~300,000 loan applications with 7 relational tables including bureau history, credit card balances, and installment payments. Target variable: binary default flag.

### 8.2 Key Feature Groups

| Feature Group | Source Table | Engineering Approach |
|---|---|---|
| Application static | application_train.csv | Direct use + ratio features (income/credit, annuity/income) |
| Income stability | bureau_balance.csv | 12-month rolling std of monthly balance — low std = stable |
| Spending volatility | credit_card_balance.csv | Rolling coefficient of variation on monthly spend |
| Balance trajectory | installments_payments.csv | Linear slope of balance over 12 months (positive = growing debt) |
| Payment behavior | installments_payments.csv | Days past due rate, payment ratio |

### 8.3 Honest Limitations

- The dataset is from 2018 and reflects a specific Eastern European lending market — model may not generalise to other geographies without retraining.
- Protected attributes (age, gender) are present in the data and must be handled explicitly in the fairness audit rather than simply dropped.
- Synthetic or real-world data gaps in bureau tables should be documented as part of the evaluation write-up.

## 9. Build Timeline (10–12 Weeks)

| Weeks | Phase | Key Deliverable |
|---|---|---|
| 1–2 | Data Exploration & Feature Engineering | EDA notebook, engineered feature matrix, time series features validated |
| 3–4 | Model Training & Calibration | Trained LightGBM, AUC report, calibration curve, Optuna sweep results |
| 5–6 | SHAP Layer & Narrative Engine | SHAP values computed, phrase bank drafted, narrative output tested on 50 applicants |
| 7 | Fairness Audit | Disparate impact report, protected attribute correlation analysis |
| 8 | API Development | FastAPI endpoint live, returns full risk profile JSON |
| 9–10 | Demo UI & Deployment | Streamlit dashboard deployed on Hugging Face Spaces or Render |
| 11–12 | Write-up & Portfolio Polish | README, blog post, interview one-pager explaining design decisions |

## 10. Evaluation Strategy

A rigorous evaluation section is what separates a portfolio project from a tutorial replication. Explainable Credit Scorer evaluates across four dimensions:

| Dimension | Metric | Target |
|---|---|---|
| Predictive performance | AUC-ROC on held-out test set | > 0.78 |
| Calibration quality | Brier Score + reliability diagram | Brier < 0.18 |
| Narrative accuracy | Manual review of 50 generated narratives — does the text match the SHAP values? | > 90% factually correct |
| Fairness | Disparate impact ratio (gender, age proxy) | Ratio between 0.80 and 1.25 (4/5ths rule) |

## 11. Portfolio Framing

The one-sentence pitch for interviews:

> *"I built an alternative credit scoring engine that produces calibrated default probabilities, a plain-English explanation of every decision, and a fairness audit — designed from the ground up to satisfy EU AI Act requirements for high-risk automated systems."*

Skills demonstrated:

- Feature engineering on relational tabular data across multiple joined tables
- Gradient boosting (LightGBM) with hyperparameter optimisation (Optuna)
- Probability calibration (Platt scaling)
- SHAP explainability applied to a regulated domain
- Deterministic narrative generation from model outputs
- Fairness auditing (disparate impact analysis)
- End-to-end ML deployment with FastAPI + Streamlit
- Regulatory awareness — EU AI Act framing in write-up

How this pairs with the e-wallet project:

| | E-Wallet Attack Simulation | Explainable Credit Scorer |
|---|---|---|
| Domain | Fraud / transaction security | Credit risk / lending |
| Core technique | Adaptive threshold adjustment | Calibrated gradient boosting |
| Novel layer | Dynamic risk-based thresholds | SHAP narrative engine + fairness audit |
| Regulatory angle | Transaction monitoring | EU AI Act compliance |
| Target audience | Fraud ops, security teams | Credit risk, RegTech, lending teams |

Together these two projects cover fraud and credit risk — the two largest DS domains in financial services — with no technical overlap and complementary regulatory angles.

## 12. Open Questions

- Should the narrative engine use a deterministic phrase bank (auditable, regulator-friendly) or a prompted LLM for more natural language? Recommend phrase bank for v1.0 — add LLM option as a stretch goal.
- What threshold triggers the fairness flag? Recommend the 4/5ths rule (disparate impact ratio < 0.80) as a starting point, documented explicitly.
- Should the demo UI allow threshold adjustment per risk tier, mirroring the adaptive threshold mechanic from the e-wallet project? This would create a nice narrative bridge between the two projects in interviews.
- Minimum sample size per demographic group for fairness audit to be statistically meaningful — document this limitation explicitly if groups are too small.
