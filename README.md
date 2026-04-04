# ClearScore: Credit Risk Scoring System

**ClearScore** is a production-ready credit scoring API that uses calibrated machine learning to assess loan applicant default risk. It combines LightGBM's predictive power with probability calibration and SHAP-based explainability to provide transparent, interpretable credit decisions.

## Features

- **Calibrated Credit Scoring**: LightGBM model with probability calibration for reliable risk estimates
- **Risk Tier Classification**: Automatic categorization (Low, Medium, High, Very High risk)
- **SHAP Explainability**: Feature importance analysis and human-readable decision explanations
- **FastAPI Service**: Production-grade REST API with comprehensive documentation
- **Streamlit Dashboard**: Interactive demo interface for testing and visualization
- **Data Validation**: Pydantic schemas with detailed field documentation
- **Comprehensive Features**: 100+ features spanning demographics, financials, employment, credit history, and external scores

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI Server

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000` with interactive docs at `/docs`.

### 3. Run the Streamlit Demo

In a separate terminal:

```bash
streamlit run streamlit_demo.py
```

Opens an interactive dashboard at `http://localhost:8501`.

## API Documentation

### Score an Applicant

**Endpoint**: `POST /score`

**Request Example**:
```json
{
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
  "flag_emp_phone": 0,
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
  "ext_source_1": 0.5,
  "ext_source_2": 0.6,
  "ext_source_3": 0.7
}
```

**Response**:
```json
{
  "default_probability": 0.045,
  "risk_tier": "Low",
  "decision": "APPROVE",
  "explanation": "Based on the analysis, this applicant has a 4.5% estimated probability of default...",
  "feature_importance": [
    {"feature": "ext_source_1", "importance": 0.25},
    {"feature": "amt_income_total", "importance": 0.18}
  ]
}
```

## Risk Tier Thresholds

| Tier | Probability | Decision |
|------|-------------|----------|
| **Low Risk** | < 8.0% | APPROVE |
| **Medium Risk** | 8.0% - 16.36% | REVIEW |
| **High Risk** | 16.36% - 25.0% | LIKELY REJECT |
| **Very High Risk** | > 25.0% | REJECT |

*Optimal threshold: 0.1636 (16.36%) - model's statistically best binary decision point*

## Model Architecture

### Training & Calibration Pipeline

1. **LightGBM Base Model**: Trained on historical loan data for default prediction
2. **Probability Calibration**: Applies Platt scaling to adjust model outputs for reliable probability estimates
3. **SHAP Explainer**: TreeExplainer built from LightGBM for efficient feature importance calculation
4. **Label Encoders**: Handles categorical feature encoding (consistent training-serving)

### Model Artifacts

```
clearscore_lgbm.pkl              # Base LightGBM model (for SHAP)
clearscore_calibrated.pkl        # Calibrated model (for predictions)
clearscore_encoders.pkl          # LabelEncoder objects (one per categorical feature)
clearscore_X_cal.parquet         # Calibration data (defines feature order)
```

## Feature Categories

### Demographics
- Age (days_birth), Education, Family Status, Housing Type

### Financial
- Income, Credit Amount, Annuity, Goods Price

### Employment
- Employment Duration, Occupation, Organization Type

### Contact Information
- Mobile, Email, Work Phone availability

### Credit History
- External bureau scores (most predictive)
- Bureau delinquency and debt information
- Previous Home Credit approval rate

### Geographic
- Region information, Population density

### Temporal
- Application day/hour, Registration age, ID issue date

## Development Files

- **app.py**: FastAPI server with scoring endpoint and model loading
- **streamlit_demo.py**: Interactive Streamlit dashboard for testing
- **explain.py**: Human-readable explanation generation
- **test_implementation.py**: Test suite validating model behavior
- **eda.ipynb**: Exploratory data analysis
- **eda-credit.ipynb**: Credit-specific analysis
- **requirements.txt**: Python dependencies

## Key Considerations

### Feature Handling
- **Missing Values**: LightGBM handles `None` natively — do NOT fill with 0
- **External Scores**: If applicant is unscored, set `ext_source_*` to `None`
- **Time Features**: All date fields are stored as negative days (e.g., `days_birth: -9461`)
- **Categorical Encoding**: Uses fitted LabelEncoders — keep same encoders for training/serving

### Production Deployment
- Models loaded once at startup via FastAPI lifespan — no per-request reload overhead
- SHAP TreeExplainer is fast due to tree structure analysis
- All predictions include both probability and human-readable explanation
- Comprehensive input validation via Pydantic

## Testing

Run tests to validate model behavior:

```bash
python test_implementation.py
```

## Contributing

When modifying risk tier thresholds or decision logic, update the constants in `app.py`:

```python
THRESHOLD_LOW    = 0.08      # Business-defined threshold
THRESHOLD_MEDIUM = 0.1636    # Optimal threshold (binary decision point)
THRESHOLD_HIGH   = 0.25      # High risk boundary
```

## License

[Specify your license here]

## Contact

For questions or issues, please open an issue or contact the development team.