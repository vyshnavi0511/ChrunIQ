# ChurnIQ — Customer Churn Prediction & Analytics

**A research-oriented churn analytics project with a Streamlit dashboard and a
separate FastAPI prediction service.**

ChurnIQ explores customer churn in a static telecom sample, compares saved
classification models, presents model explanations and exploratory customer
segments, and exposes the improved model through a REST API. It is an educational
analytics project, not a production telecom integration.

## Problem statement

Customer churn is a useful classification problem for studying customer account
profiles and service usage. This project evaluates whether the available features
can identify customers labeled as churned in the source data. The dataset is a
static sample from a fictional telecom context: its associations are descriptive,
not causal conclusions, and its test results do not guarantee future performance.

## Features

- **Churn Prediction:** Predict customer churn using a trained Gradient Boosting model.
- **Batch Prediction:** Upload customer data and generate churn predictions for multiple customers.
- **Customer Segmentation:** Group customers into three segments using K-Means clustering.
- **Model Explainability:** Use SHAP to understand which features influence churn predictions.
- **Interactive Dashboard:** Explore churn statistics, customer risk, model performance and segmentation insights.
- **REST API:** FastAPI backend provides prediction endpoints and model information.

## Dataset

The project uses the **IBM Telco Customer Churn** sample, commonly distributed as
`WA_Fn-UseC_-Telco-Customer-Churn.csv` through the
[Kaggle Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
The local source file is `data/raw/Telco-Customer-Churn.csv`. It contains 7,043
customer rows, 21 columns, 19 model features, the `customerID` identifier, and the
`Churn` target.

The source is a static sample, not a live feed or representative future cohort.
`customerID` is excluded from model inputs. The target is used for model training
and evaluation and is never sent as a prediction feature. Observed churn rates,
SHAP contributions, and cluster associations do not demonstrate causation.

## Technology stack

- Python, pandas, NumPy, scikit-learn, joblib
- Streamlit and Plotly
- FastAPI, Pydantic, and Uvicorn
- pytest and FastAPI `TestClient`
- SHAP and Matplotlib for saved explainability outputs
- Jupyter notebooks for EDA and exploratory segmentation

## Project architecture

```text
api/                 FastAPI routes, schemas, API dependencies and inference service
app/                 Streamlit pages, styles, assets and FastAPI HTTP client
data/raw/            Source Telco customer CSV
models/              Saved fitted estimators and preprocessing artifacts
notebooks/            EDA and K-Means analysis
reports/              Evaluation summaries, SHAP outputs, cluster results and figures
src/                  Preprocessing, training, evaluation and explainability code
tests/                API, API-client, dashboard, model and preprocessing tests
```

The Streamlit application and FastAPI service run as separate processes. The
dashboard uses `CHURNIQ_API_URL` (default `http://127.0.0.1:8000`) for individual
and batch predictions. Model and data paths are resolved relative to the project
files, not the process's current working directory. Both saved model artifacts
must be present in `models/`.

## Data preprocessing

`src/preprocessing.py` converts `TotalCharges` to numeric and keeps blank values
as missing. The 11 blank source values occur at zero tenure and are retained.
The numerical preprocessing imputes medians learned from training data and adds
missingness indicators; categorical values use most-frequent imputation and
one-hot encoding. The stratified train/test split uses an 80/20 ratio and seed 42.
Preprocessing is fitted within each training fold during cross-validation and on
the full training partition for final estimators.

## Feature engineering

The improved model's saved end-to-end pipeline adds:

- `active_service_count`: count of the explicitly selected active service fields.
- `has_internet_service`: indicator for DSL or fiber internet service.
- `average_total_charge_per_tenure_month`: total charges divided by tenure, with
  undefined cases left missing for pipeline imputation.

The model artifact contains feature engineering, preprocessing, and the fitted
classifier. The API sends raw customer features through that pipeline exactly
once. The separate saved preprocessing artifact is loaded for schema-consistency
checks; it is not applied a second time.

## Models and evaluation

The original model comparison includes Logistic Regression, Decision Tree, Random
Forest, and Gradient Boosting. The improved candidate is a Gradient Boosting
pipeline with engineered features and balanced sample weights. No model is
retrained at application startup.

The following baseline metrics are from the fixed 1,409-row held-out test split
using each classifier's default prediction decision. The improved model row uses
the training-only selected threshold of 0.575. Metrics are copied from
`reports/model_evaluation.md` and `reports/model_improvement.md`.

| Model / operating point | Accuracy | Precision (Yes) | Recall (Yes) | F1 (Yes) | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression / default | 0.7388 | 0.5052 | 0.7834 | 0.6143 | 0.8418 | 0.6331 |
| Decision Tree / default | 0.7289 | 0.4932 | 0.7701 | 0.6013 | 0.7989 | 0.6024 |
| Random Forest / default | 0.7835 | 0.5844 | 0.6390 | 0.6105 | 0.8336 | 0.6326 |
| Gradient Boosting baseline / default | 0.7466 | 0.5149 | 0.7834 | 0.6214 | 0.8431 | 0.6574 |
| Improved Gradient Boosting / 0.575 | 0.7729 | 0.5527 | 0.7567 | 0.6388 | 0.8448 | 0.6576 |

These are results on one saved test split, not guarantees of future or population
performance. On that split, the improved 0.575 operating point has 229 false
positives and 91 false negatives; the baseline at 0.50 has 276 and 81,
respectively. The modest F1 difference reflects a precision/recall trade-off.

## Threshold optimization

The improved model's **0.575 threshold** was selected by maximizing F1 over
out-of-fold probability predictions from training rows only. The held-out test
set was not used for threshold selection. At 0.575, the saved test precision is
0.5527, recall 0.7567, and F1 0.6388. The API uses `probability >= 0.575` for
the positive `Yes` class. This threshold is not optimized for business costs,
outreach capacity, or calibrated probabilities.

## SHAP explainability

Saved SHAP plots and tables explain the **original baseline Gradient Boosting
pipeline**, not the improved model used by the prediction API. The explanations
use a reproducible sample of held-out test rows and a training-only background
sample. The top grouped features by mean absolute raw-output contribution are
Contract (0.6676), tenure (0.3456), InternetService (0.2329), OnlineSecurity
(0.2279), and TotalCharges (0.2040).

SHAP values are additive contributions on the classifier's raw log-odds output
scale, not changes in churn probability. They describe the fitted model's
behavior and do not establish causal churn reasons. See
`reports/shap/README.md` and `reports/figures/shap/`.

## K-Means customer segmentation

The saved exploratory notebook evaluated K=2 through K=10 and selected K=3 by
the highest sampled silhouette score in that range (0.2393). The saved dashboard
profiles contain 2,328, 3,189, and 1,526 customers in clusters 0, 1, and 2.
Clustering excludes `customerID` and `Churn` from its inputs; churn is joined
only afterward for descriptive comparison. These clusters depend on feature and
preprocessing choices and are not objective customer categories.

The project includes the segmentation reports and visualizations, but does not
persist a fitted K-Means estimator and fitted clustering transformer. The
dashboard therefore displays saved analyses and does not assign new customers
to clusters.

## Streamlit dashboard

The dashboard pages provide:

1. **Overview:** dataset counts, descriptive metrics, model summaries, and saved
   segment profiles.
2. **Churn Prediction:** customer form sent to `POST /predict`; displays API
   probability, class, threshold, and model name.
3. **Model Analytics:** saved baseline and improved evaluation results and plots.
4. **Explainable AI:** saved baseline Gradient Boosting SHAP outputs.
5. **Customer Segments:** saved clustering figures and profiles.
6. **Batch Prediction:** CSV sent to `POST /predict/batch`; shows successful and
   invalid rows and downloads the full results.

If FastAPI is unavailable, the dashboard shows a backend status message; other
non-prediction pages remain available.

## FastAPI service

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | API and artifact load status |
| GET | `/model-info` | Model name, threshold, features, and metadata |
| POST | `/predict` | Validate and score one customer |
| POST | `/predict/batch` | Validate and score records with row-level errors |

`customerID` is optional, preserved in responses, and excluded from inference.
Batch predictions preserve input order; an invalid record is reported without
preventing valid records in the same request from being scored. Interactive API
documentation is available at `/docs`.

Example request from PowerShell:

```powershell
$customer = @{
    customerID = "7590-VHVEG"
    gender = "Female"; SeniorCitizen = 0; Partner = "Yes"; Dependents = "No"
    tenure = 1; PhoneService = "No"; MultipleLines = "No phone service"
    InternetService = "DSL"; OnlineSecurity = "No"; OnlineBackup = "Yes"
    DeviceProtection = "No"; TechSupport = "No"; StreamingTV = "No"
    StreamingMovies = "No"; Contract = "Month-to-month"
    PaperlessBilling = "Yes"; PaymentMethod = "Electronic check"
    MonthlyCharges = 29.85; TotalCharges = 29.85
}
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" `
    -Method Post -ContentType "application/json" `
    -Body ($customer | ConvertTo-Json -Depth 5)

$batch = @{ customers = @($customer, $customer) }
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict/batch" `
    -Method Post -ContentType "application/json" `
    -Body ($batch | ConvertTo-Json -Depth 5)
```

## Installation and startup

Use Python 3.11 or newer. From the project root, create and activate a virtual
environment in PowerShell, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project tests were run with Python 3.14.5. The saved estimators were produced
with scikit-learn 1.9.1; the requirements pin that version because serialized
scikit-learn objects are version-sensitive.
The required CSV, model files, reports, and figures are kept in the project tree.

Start the API in one PowerShell terminal:

```powershell
.\.venv\Scripts\Activate.ps1
$env:CHURNIQ_API_URL = "http://127.0.0.1:8000"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in a second terminal from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
$env:CHURNIQ_API_URL = "http://127.0.0.1:8000"
python -m streamlit run app\main.py
```

Open the dashboard at <http://localhost:8501> and the Swagger UI at
<http://127.0.0.1:8000/docs>. For a remote or separately hosted API, set
`CHURNIQ_API_URL` to its base URL before starting Streamlit. Do not commit
credentials or local secrets.

## Run tests

From the project root:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

The API tests use the saved artifacts; API-client integration tests route
Streamlit's HTTP client through the FastAPI application and verify returned
predictions and partial batch validation.

## Limitations and future improvements

- The dataset is a static sample from a fictional telecom context; there is no
  real telecom system integration or live customer feed.
- One held-out split limits the certainty of the reported metrics. Performance
  can change under population or prevalence shift.
- Probability calibration, temporal validation, intervention costs, and
  production monitoring have not been established.
- SHAP values and observed segment differences are not causal explanations.
- New-customer cluster assignment is not available without the fitted clustering
  artifacts.
- Deployment should add authentication, HTTPS, request limits, health monitoring,
  artifact versioning, and an operational review of data handling before any
  real-world use. This repository is deployment-prepared for evaluation; it is
  not deployed or production-certified.

## GitHub repository description

**Suggested description:** Customer churn analytics with a Streamlit dashboard,
saved scikit-learn models, SHAP explanations, exploratory K-Means segmentation,
and a separate FastAPI prediction service.

**Suggested topics:** `customer-churn`, `machine-learning`, `scikit-learn`,
`streamlit`, `fastapi`, `explainable-ai`, `shap`, `data-science`, `python`.
