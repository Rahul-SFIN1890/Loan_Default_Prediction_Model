import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import joblib
import time

from shap_utils import explain_customer
from src.logger import logger
import uuid

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Loan Default Prediction",
    page_icon="🏦",
    layout="wide"
)

if "app_started" not in st.session_state:

    logger.info("Streamlit Application Started")

    st.session_state.app_started = True

# ==========================================
# LOAD FILES
# ==========================================

@st.cache_resource
def load_feature_importance():
    logger.info("Loading feature importance...")
    feature_importance = joblib.load(
        "models/lgbm_feature_importance.pkl"
    )
    logger.info("Feature importance loaded successfully.")
    return feature_importance


lgbm_feature_importance = load_feature_importance()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title(
    "🏦 Model Information"
)

st.sidebar.metric(
    "Model",
    "LightGBM"
)

st.sidebar.metric(
    "ROC-AUC",
    "0.768"
)

st.sidebar.metric(
    "Recall",
    "68.7%"
)

st.sidebar.metric(
    "Features",
    "241"
)

st.sidebar.metric(
    "Dataset Size",
    "307K"
)

# ==========================================
# HEADER
# ==========================================

st.title(
    "🏦 Loan Default Prediction System"
)

st.markdown(
    """
Upload customer data and predict loan default probability.
"""
)

st.divider()

# ==========================================
# FILE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Customer Dataset",
    type=["csv"]
)

# ==========================================
# SESSION STATE
# ==========================================

if "result" not in st.session_state:
    st.session_state["result"] = None

if "uploaded_df" not in st.session_state:
    st.session_state["uploaded_df"] = None

# ==========================================
# PREDICTION
# ==========================================

if uploaded_file is not None:

    st.success("File uploaded successfully")

    if st.button("🚀 Predict"):

        start_time = time.time()

        request_id = str(uuid.uuid4())[:8]
        st.session_state["request_id"] = request_id

        logger.info(f"[{request_id}] Prediction button clicked")
        logger.info(f"[{request_id}] Uploaded File: {uploaded_file.name}")

        uploaded_df = pd.read_csv(uploaded_file)

        logger.info(f"[{request_id}] Uploaded Dataset Shape: {uploaded_df.shape}")
        logger.info(f"[{request_id}] Number of Features: {len(uploaded_df.columns)}")

        st.session_state["uploaded_df"] = uploaded_df

        uploaded_file.seek(0)

        files = {
            "file": uploaded_file
        }

        headers = {
            "X-Request-ID": request_id
        }

        try:

            logger.info(f"[{request_id}] Calling FastAPI Prediction API")

            response = requests.post(
                "http://127.0.0.1:8000/batch_predict",
                files=files,
                headers=headers
            )

            response.raise_for_status()

            result = pd.DataFrame(response.json())

            st.session_state["result"] = result

            execution_time = round(time.time() - start_time, 2)

            logger.info(f"[{request_id}] Prediction received successfully")
            logger.info(f"[{request_id}] End-to-End Prediction Time: {execution_time} sec")

            logger.info(f"[{request_id}] Customers Processed: {len(result)}")
            logger.info(f"[{request_id}] High Risk Customers: {(result['risk_level']=='High Risk').sum()}")
            logger.info(f"[{request_id}] Medium Risk Customers: {(result['risk_level']=='Medium Risk').sum()}")
            logger.info(f"[{request_id}] Low Risk Customers: {(result['risk_level']=='Low Risk').sum()}")

        except Exception as e:

            logger.exception(f"[{request_id}] Prediction API failed: {e}")

            st.error("Prediction failed. Check API logs.")

    # ==========================================
    # SHOW RESULTS
    # ==========================================

    if st.session_state["result"] is not None:

        result = st.session_state["result"]

        request_id = st.session_state.get("request_id", "UNKNOWN")

        # ==========================================
        # KPI CARDS
        # ==========================================

        st.subheader("📊 Prediction Summary")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Customers", len(result))

        col2.metric(
            "Predicted Defaulters",
            int(result["prediction"].sum())
        )

        col3.metric(
            "Average Risk %",
            round(
                result["default_probability"].mean() * 100,
                2
            )
        )

        col4.metric(
            "High Risk Customers",
            len(result[result["risk_level"] == "High Risk"])
        )

        st.divider()

        # ==========================================
        # PIE CHART
        # ==========================================

        st.subheader("📈 Risk Distribution")

        risk_counts = (
            result["risk_level"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = ["Risk Level", "Count"]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Count",
            hole=0.4,
            title="Customer Risk Segmentation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # ==========================================
        # TOP RISK DRIVERS
        # ==========================================

        st.subheader("⚠️ Top Default Risk Drivers")

        st.dataframe(
            lgbm_feature_importance[
                ["Feature", "Importance"]
            ].head(10),
            hide_index=True,
            use_container_width=True
        )

        st.divider()

        # ==========================================
        # ALL PREDICTIONS
        # ==========================================

        st.subheader("📋 All Predictions")

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        st.divider()

        # ==========================================
        # CUSTOMER EXPLANATION
        # ==========================================

        st.subheader("🔍 Customer Explanation")

        customer_display = st.selectbox(
            "Select Customer",
            [f"Customer {i+1}" for i in range(len(result))]
        )

        customer_id = int(customer_display.split()[-1]) - 1

        risk_level = result.iloc[customer_id]["risk_level"]

        probability = (
            result.iloc[customer_id]["default_probability"] * 100
        )

        if risk_level == "High Risk":
            st.error(f"🔴 {risk_level}")
        elif risk_level == "Medium Risk":
            st.warning(f"🟡 {risk_level}")
        else:
            st.success(f"🟢 {risk_level}")

        st.metric(
            "Default Probability %",
            round(probability, 2)
        )

        customer_row = st.session_state["uploaded_df"].iloc[[customer_id]]

        customer_explanation = explain_customer(customer_row)

        st.write("### Top Features Influencing Prediction")

        st.dataframe(
            customer_explanation[
                ["Feature", "Impact"]
            ].head(10),
            hide_index=True,
            use_container_width=True
        )

        top_features = (
            customer_explanation["Feature"]
            .head(3)
            .tolist()
        )

        st.info(
            f"""
Customer Risk Level: {risk_level}

Main Risk Drivers:

1. {top_features[0]}
2. {top_features[1]}
3. {top_features[2]}
"""
        )

        st.divider()

        csv = result.to_csv(index=False)

        st.download_button(
            "⬇️ Download Predictions",
            csv,
            "loan_default_predictions.csv",
            "text/csv"
        )

# ==========================================
# SYSTEM MONITORING LOGS
# ==========================================

st.divider()

with st.expander("📜 System Monitoring Logs", expanded=False):

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🔄 Refresh Logs"):
            st.rerun()

    with col2:
        if st.button("🗑 Clear Logs"):

            with open("logs/app.log", "w") as f:
                f.write("")

            st.success("Logs cleared successfully.")
            st.rerun()

    try:

        with open("logs/app.log", "r") as f:
            logs = f.readlines()

        if len(logs) == 0:
            st.info("No logs available.")

        else:

            st.markdown("### 📊 Log Summary")

            info_logs = sum(
                "INFO" in log
                for log in logs
            )

            warning_logs = sum(
                "WARNING" in log
                for log in logs
            )

            error_logs = sum(
                "ERROR" in log
                for log in logs
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("INFO", info_logs)
            c2.metric("WARNING", warning_logs)
            c3.metric("ERROR", error_logs)

            st.divider()

            st.code(
                "".join(logs[-50:]),
                language="text"
            )

            st.download_button(
                "⬇ Download Logs",
                data="".join(logs),
                file_name="application_logs.txt",
                mime="text/plain"
            )

    except FileNotFoundError:

        st.warning("Log file not found.")


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "Loan Default Prediction System | LightGBM + FastAPI + Streamlit + SHAP"
)