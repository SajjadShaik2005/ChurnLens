"""Interactive Streamlit application for customer churn prediction."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from src.train import engineer_features, main as train_model

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models/churn_pipeline.joblib"

st.set_page_config(page_title="ChurnLens | Customer Churn Intelligence", page_icon="CL", layout="wide")
st.markdown("""<style>
    .block-container {max-width: 1250px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {background: linear-gradient(115deg,#12355b,#1d72b8); border-radius: 18px; padding: 28px 32px; color: white; margin-bottom: 24px;}
    .hero h1 {margin: 0 0 4px 0; font-size: 2.2rem;}.hero p {margin: 0; opacity: .86; font-size: 1.05rem;}
    .driver {border-left: 5px solid #ff4b4b; background: #fff6f6; border-radius: 8px; padding: 12px 14px; margin: 7px 0; color: #242424;}
    .driver.good {border-left-color: #20a464; background: #f1fbf5;}.muted {color: #697386;}
</style><div class="hero"><h1>ChurnLens</h1><p>Customer churn intelligence for proactive retention decisions.</p></div>""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    # Cloud deployments start from the Git repository, where generated models
    # are excluded. Build the reproducible model once on first launch.
    with st.spinner("Preparing the churn model for first use..."):
        train_model()
    st.rerun()

@st.cache_resource
def load_model(): return joblib.load(MODEL_PATH)
@st.cache_data
def load_metrics(): return json.loads((ROOT / "reports/metrics.json").read_text())

model, metrics = load_model(), load_metrics()
with st.sidebar:
    st.header("Model health")
    st.caption("Selected after comparing three classifiers")
    st.write(f"**{metrics['best_model']}**")
    best = metrics["models"][metrics["best_model"]]
    st.metric("Test ROC-AUC", best["roc_auc"])
    st.metric("Test recall", best["recall"])
    st.caption("Higher recall catches more customers likely to churn.")

st.subheader("Create a customer profile")
st.caption("Enter the details available to your support or retention team, then calculate the risk score.")
c1, c2, c3 = st.columns(3)
with c1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
    partner = st.selectbox("Partner", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["No", "Yes"])
    tenure_months = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
with c2:
    internet_service = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    phone_service = st.selectbox("Phone service", ["Yes", "No"])
    multiple_lines = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
    online_backup = st.selectbox("Online backup", ["No", "Yes", "No internet service"])
    device_protection = st.selectbox("Device protection", ["No", "Yes", "No internet service"])
with c3:
    tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    streaming_movies = st.selectbox("Streaming movies", ["No", "Yes", "No internet service"])
    paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
    payment_method = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly_charges = st.number_input("Monthly charges ($)", 18.0, 150.0, 75.0)
    num_support_tickets = st.slider("Support tickets", 0, 8, 1)

total_charges = round(monthly_charges * tenure_months, 2)

def readable_name(name: str) -> str:
    return name.replace("num__", "").replace("cat__", "").replace("_", " ").replace("-", " ").title()

def local_explanation(features: pd.DataFrame) -> pd.DataFrame:
    """Return the strongest local SHAP effects, robust across SHAP versions."""
    preprocessor, classifier = model.named_steps["preprocessor"], model.named_steps["model"]
    transformed, names = preprocessor.transform(features), preprocessor.get_feature_names_out()
    try:
        explainer = shap.LinearExplainer(classifier, transformed) if classifier.__class__.__name__ == "LogisticRegression" else shap.TreeExplainer(classifier)
        values = explainer.shap_values(transformed)
        values = values[1] if isinstance(values, list) else values
        values = np.asarray(getattr(values, "values", values))
        if values.ndim == 3:
            values = values[:, :, 1]
        effects = values[0]
    except Exception:
        effects = np.zeros(len(names))
    if np.allclose(effects, 0) and hasattr(classifier, "coef_"):
        effects = np.asarray(transformed)[0] * classifier.coef_[0]
    output = pd.DataFrame({"feature": [readable_name(n) for n in names], "effect": effects})
    return output.reindex(output.effect.abs().sort_values(ascending=False).index).head(6)

customer = pd.DataFrame([locals()])[['gender','senior_citizen','partner','dependents','tenure_months','phone_service','multiple_lines','internet_service','online_security','online_backup','device_protection','tech_support','streaming_tv','streaming_movies','contract','paperless_billing','payment_method','monthly_charges','total_charges','num_support_tickets']]

if st.button("Calculate churn risk", type="primary", use_container_width=True):
    features = engineer_features(customer)
    probability = float(model.predict_proba(features)[0, 1])
    risk, level = ("High risk", "high") if probability >= .60 else (("Moderate risk", "medium") if probability >= .35 else ("Low risk", "low"))
    st.divider()
    left, right = st.columns([1, 1.7])
    with left:
        st.subheader("Risk assessment")
        st.metric("Churn probability", f"{probability:.1%}", delta=risk, delta_color="inverse" if level == "high" else "normal")
        st.progress(int(probability * 100))
        if level == "high": st.error("Prioritise a retention offer or a proactive support call.")
        elif level == "medium": st.warning("Monitor this customer and consider a targeted engagement offer.")
        else: st.success("This customer currently has a lower predicted churn risk.")
        st.caption(f"Estimated lifetime billings: ${total_charges:,.2f}")
    with right:
        st.subheader("Key prediction drivers")
        st.caption("Local SHAP/model contributions: red increases risk, green reduces it.")
        for _, item in local_explanation(features).iterrows():
            increases = item.effect > 0
            css = "driver" if increases else "driver good"
            direction = "increases" if increases else "reduces"
            st.markdown(f'<div class="{css}"><b>{item.feature}</b> <span class="muted">{direction} the predicted churn risk</span></div>', unsafe_allow_html=True)

with st.expander("Model comparison and exploratory analysis"):
    st.caption("Results are from the held-out test set; the highest ROC-AUC model was selected.")
    st.dataframe(pd.DataFrame(metrics["models"]).T, use_container_width=True)
    a, b = st.columns(2)
    a.image(str(ROOT / "reports/figures/eda_overview.png"), caption="Exploratory data analysis")
    b.image(str(ROOT / "reports/figures/evaluation.png"), caption="Best model evaluation")
