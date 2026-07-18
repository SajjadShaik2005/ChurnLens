# ChurnLens - Customer Churn Prediction

An end-to-end, portfolio-ready telecom churn project: synthetic but realistic data generation, EDA, feature engineering, model comparison, evaluation, and a Streamlit prediction UI with explainable churn drivers.

## Live demo

Try the deployed application: **[ChurnLens on Streamlit](https://churnlens-aczbatskbxjp9s8nwpvadt.streamlit.app/)**

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/train.py
python -m streamlit run app.py
```

The training script creates the data, charts, metrics, and `models/churn_pipeline.joblib`. The app loads that model locally; no API key or paid service is required.

## Project structure

```
app.py                 # Streamlit UI and individual SHAP explanation
src/data.py             # Reproducible realistic dataset generator
src/train.py            # EDA, preprocessing, model comparison, evaluation
models/                 # Generated trained model
reports/figures/        # Generated EDA and evaluation charts
reports/metrics.json    # Model results for the UI
```

## What demonstrates ML readiness

- Leakage-aware train/test split and preprocessing inside a `Pipeline`
- Numeric scaling and categorical one-hot encoding with `ColumnTransformer`
- Comparison of Logistic Regression, Random Forest, and HistGradientBoosting
- Recall, precision, F1, ROC-AUC, confusion matrix, and threshold-friendly churn probabilities
- Practical derived features (`avg_monthly_spend`, `is_month_to_month`, `support_usage`)
- Local SHAP-based explanation with readable customer-level churn drivers

> The included data is synthetic and intentionally includes relationships common in churn settings. Replace `data/churn_customers.csv` with an equivalent real dataset and rerun training for a production-like exercise.
