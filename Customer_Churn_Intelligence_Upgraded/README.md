# Customer Churn Intelligence

A Streamlit educational decision-support app for bank customer churn analysis using the existing Random Forest + XGBoost equal-weight probability ensemble.

## Features
- Portfolio overview and dataset quality summary
- Customer 360° individual scoring
- Bulk CSV/Excel customer scoring and CSV export
- Retention prioritization for historically retained rows
- Customer-level SHAP explanation for Random Forest (global RF importance fallback)
- Test-set model metrics, confusion matrix, ROC curve and individual model comparison
- Downloadable PDF customer risk report

## Run locally
1. Use Python 3.10–3.12 for broad package compatibility.
2. Create and activate a virtual environment.
3. Install: `pip install -r requirements.txt`
4. Run: `streamlit run app.py`

## Dataset
Upload a labelled CSV or Excel file with one row per customer and a churn target column (for example `Exited` or `Churn`). Labels should be 1/Yes/Churn for churn and 0/No/Retained for non-churn. The app excludes common ID columns from model features.

## Model behaviour and limitations
- The app preserves the existing Random Forest and XGBoost models and averages their class-1 probabilities equally.
- Metrics are measured on a held-out test split. The comparison is descriptive, not proof that one model is universally better.
- SHAP explains the Random Forest component, not the full two-model ensemble. If SHAP cannot run, the UI explicitly labels global Random Forest importance as a fallback.
- Retention recommendations are transparent rule-based examples based on available columns; they are not learned causal interventions.
- Risk thresholds (80% high, 40% medium) are initial settings and should be calibrated using validation data and business costs.
- Existing-customer risk scoring uses historical rows labelled retained. It does not represent a live bank portfolio.
- Do not upload real personal banking data to a public demo. This is an educational prototype, not a production banking system.

## Streamlit Community Cloud deployment
Push the complete project folder to GitHub, then create a Streamlit app using repository, branch `main`, and main file `app.py`. Upload the training dataset in the app and train the models. For persistent pre-trained models, include the generated `models/` artifacts in the repository only if appropriate and safe; never commit customer data or secrets.
