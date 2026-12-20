# ChurnIQ — Customer Churn Prediction & Intelligence Platform

ChurnIQ is a machine learning-based customer intelligence platform designed to predict customer churn, identify customers at risk of leaving, and uncover patterns in customer behaviour.

Built using the IBM Telco Customer Churn dataset, the platform combines predictive modelling, explainable AI, and customer segmentation to turn customer data into actionable insights.

## Features

- **Churn Prediction:** Predict customer churn using a trained Gradient Boosting model.
- **Batch Prediction:** Upload customer data and generate predictions for multiple customers.
- **Customer Segmentation:** Group customers into three segments using K-Means clustering.
- **Model Explainability:** Use SHAP to understand factors influencing churn predictions.
- **Interactive Dashboard:** Explore churn statistics, customer risk, model performance and segmentation insights.
- **REST API:** FastAPI backend provides prediction endpoints and model information.

## Tech Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Explainable AI:** SHAP
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Frontend:** Streamlit
- **Backend:** FastAPI
- **API Communication:** HTTPX
- **Testing:** Pytest
- **Development:** Jupyter Notebook, VS Code

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- 7,043 customer records
- 21 original columns
- 19 customer input features
- Target variable: `Churn`

The dataset contains customer demographics, subscribed services, account information and billing details.

## Machine Learning

Multiple classification algorithms were trained and evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Gradient Boosting was selected as the final model.

### Final Model Performance

Evaluated on a held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 74.66% |
| Precision | 55.27% |
| Recall | 75.67% |
| F1-Score | 63.88% |
| ROC-AUC | 84.48% |
| Average Precision | 65.76% |

The final model uses a tuned classification threshold of **0.575**.

## Customer Segmentation

K-Means clustering was used to identify three customer segments based on customer characteristics and service usage.

The segmentation helps explore differences in customer tenure, monthly charges, contract types and churn behaviour.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to examine feature contributions and understand how customer attributes influence model predictions.

## System Architecture

```text
          Customer
             |
             v
     Streamlit Dashboard
             |
             v
       API Client
             |
             v
       FastAPI Backend
             |
             v
    Trained ML Pipeline
             |
             v
      Churn Prediction
             |
             v
    Results to Dashboard
```

## Project Structure

```text
ChurnIQ/
├── api/
├── app/
├── data/
│   └── raw/
├── models/
├── notebooks/
├── reports/
├── src/
├── tests/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/vyshnavi0511/ChrunIQ.git
cd ChrunIQ
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

```bash
uvicorn api.main:app --reload
```

### 5. Start the Streamlit dashboard

Open another terminal:

```bash
streamlit run app/streamlit_app.py
```

The dashboard and API should now be available locally. Check the project files for the exact entry-point paths if they differ.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/model-info` | Model information |
| POST | `/predict` | Individual prediction |
| POST | `/predict/batch` | Batch predictions |
| GET | `/docs` | Interactive API documentation |

## Testing

Run the test suite using:

```bash
pytest
```

## Project Status

ChurnIQ is a completed local machine learning and dashboard project, with integrated Streamlit and FastAPI components and automated tests.

It is intended for educational and portfolio purposes.

---

**Author:** Vyshnavi Pastam  
**GitHub:** [vyshnavi0511](https://github.com/vyshnavi0511)
