
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UPI Fraud Detection Dashboard",
    page_icon="💳",
    layout="wide"
)

st.title("💳 AI-Based Fraud Detection in Digital Payment Gateways")
st.markdown(
    "### UPI Transaction Analysis using Random Forest and XGBoost"
)

st.caption(
    "Academic research prototype | Transaction classification and model comparison"
)

# --------------------------------------------------
# LOAD TRAINED MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():
    base_path = Path(__file__).parent

    rf_model = joblib.load(base_path / "random_forest_upi.pkl")
    xgb_model = joblib.load(base_path / "xgboost_upi.pkl")
    preprocessor = joblib.load(base_path / "upi_preprocessor.pkl")
    feature_columns = joblib.load(base_path / "upi_feature_columns.pkl")

    return rf_model, xgb_model, preprocessor, feature_columns


try:
    rf_model, xgb_model, preprocessor, feature_columns = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"Unable to load model files: {e}")

# --------------------------------------------------
# MODEL INFORMATION
# --------------------------------------------------

st.sidebar.title("Project Information")
st.sidebar.write("**Dataset:** Indian Banking Transactions 2019–2024")
st.sidebar.write("**Transaction Type:** UPI")
st.sidebar.write("**Algorithms:** Random Forest and XGBoost")

st.sidebar.info(
    "This is an academic research prototype. "
    "Its current evaluation results do not establish reliable "
    "real-world fraud detection performance."
)

# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------

if models_loaded:

    st.success("Both trained machine learning models loaded successfully.")

    st.divider()

    st.subheader("Enter UPI Transaction Details")

    # Extract categorical options from fitted preprocessing pipeline
    def get_category_options():
        options = {}

        try:
            for name, transformer, columns in preprocessor.transformers_:
                if name == "remainder" or transformer == "drop":
                    continue

                steps = getattr(transformer, "named_steps", {})
                for step in steps.values():
                    if hasattr(step, "categories_"):
                        for col, categories in zip(columns, step.categories_):
                            clean_categories = [
                                value for value in categories
                                if pd.notna(value)
                            ]
                            options[col] = clean_categories
        except Exception:
            pass

        return options

    category_options = get_category_options()

    # Fallback options if encoder categories cannot be read
    fallback_options = {
        "account_type": ["Savings", "Current", "Salary", "NRI", "Fixed Deposit"],
        "transaction_direction": ["Debit", "Credit"],
        "merchant_category": [
            "Food & Dining", "Healthcare", "Fuel",
            "Real Estate", "Salary", "Shopping"
        ],
        "state": [
            "Andhra Pradesh", "Delhi", "Maharashtra",
            "Punjab", "Rajasthan", "Telangana", "Karnataka"
        ],
        "channel": [
            "Mobile_App", "Web", "ATM", "API",
            "Branch", "POS_Terminal"
        ],
        "kyc_status": ["Verified", "Pending", "Expired"],
        "loan_type": ["Personal", "Business", "Home", "Education"],
        "has_loan": ["Yes", "No"]
    }

    def choose_value(column, label):
        choices = category_options.get(
            column,
            fallback_options.get(column, [])
        )

        if choices:
            return st.selectbox(label, choices, key=column)

        return st.text_input(label, key=column)

    with st.form("transaction_form"):

        col1, col2 = st.columns(2)

        with col1:
            transaction_amount = st.number_input(
                "Transaction Amount (₹)",
                min_value=0.0,
                value=1000.0,
                step=100.0
            )

            account_balance = st.number_input(
                "Account Balance (₹)",
                min_value=0.0,
                value=10000.0,
                step=500.0
            )

            credit_score = st.number_input(
                "Credit Score",
                min_value=0.0,
                max_value=1000.0,
                value=700.0
            )

            emi_amount = st.number_input(
                "EMI Amount (₹)",
                min_value=0.0,
                value=0.0,
                step=100.0
            )

            transaction_hour = st.slider(
                "Transaction Hour",
                min_value=0,
                max_value=23,
                value=12
            )

            account_type = choose_value(
                "account_type", "Account Type"
            )

            transaction_direction = choose_value(
                "transaction_direction", "Transaction Direction"
            )

        with col2:
            merchant_category = choose_value(
                "merchant_category", "Merchant Category"
            )

            state = choose_value("state", "State")

            channel = choose_value("channel", "Transaction Channel")

            kyc_status = choose_value("kyc_status", "KYC Status")

            has_loan = choose_value("has_loan", "Has Loan")

            loan_type = choose_value("loan_type", "Loan Type")

        submitted = st.form_submit_button(
            "🔍 Analyze UPI Transaction",
            use_container_width=True
        )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if submitted:

        input_data = {
            "account_type": account_type,
            "transaction_amount": transaction_amount,
            "transaction_direction": transaction_direction,
            "account_balance": account_balance,
            "merchant_category": merchant_category,
            "state": state,
            "credit_score": credit_score,
            "has_loan": has_loan,
            "loan_type": loan_type,
            "emi_amount": emi_amount,
            "channel": channel,
            "kyc_status": kyc_status,
            "transaction_hour": transaction_hour
        }

        input_df = pd.DataFrame([input_data])

        try:
            input_df = input_df.reindex(
                columns=feature_columns
            )

            processed_data = preprocessor.transform(input_df)

            rf_prediction = int(rf_model.predict(processed_data)[0])
            xgb_prediction = int(xgb_model.predict(processed_data)[0])

            rf_classes = list(rf_model.classes_)
            xgb_classes = list(xgb_model.classes_)

            rf_probability = rf_model.predict_proba(processed_data)[0][
                rf_classes.index(1)
            ]

            xgb_probability = xgb_model.predict_proba(processed_data)[0][
                xgb_classes.index(1)
            ]

            st.divider()
            st.header("Prediction Results")

            result1, result2 = st.columns(2)

            with result1:
                st.subheader("🌳 Random Forest")

                if rf_prediction == 1:
                    st.error("Model Prediction: Potential Fraud")
                else:
                    st.success("Model Prediction: Legitimate")

                st.metric(
                    "Estimated Fraud Probability",
                    f"{rf_probability * 100:.2f}%"
                )

                st.progress(float(rf_probability))

            with result2:
                st.subheader("⚡ XGBoost")

                if xgb_prediction == 1:
                    st.error("Model Prediction: Potential Fraud")
                else:
                    st.success("Model Prediction: Legitimate")

                st.metric(
                    "Estimated Fraud Probability",
                    f"{xgb_probability * 100:.2f}%"
                )

                st.progress(float(xgb_probability))

            st.divider()

            st.subheader("Model Comparison")

            comparison = pd.DataFrame({
                "Model": ["Random Forest", "XGBoost"],
                "Prediction": [
                    "Potential Fraud" if rf_prediction == 1 else "Legitimate",
                    "Potential Fraud" if xgb_prediction == 1 else "Legitimate"
                ],
                "Fraud Probability (%)": [
                    round(rf_probability * 100, 2),
                    round(xgb_probability * 100, 2)
                ]
            })

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True
            )

            chart = px.bar(
                comparison,
                x="Model",
                y="Fraud Probability (%)",
                color="Model",
                title="Fraud Probability Comparison"
            )

            st.plotly_chart(chart, use_container_width=True)

            if rf_prediction != xgb_prediction:
                st.warning(
                    "The two models disagree. This transaction needs "
                    "further review; neither prediction should be "
                    "treated as a confirmed fraud decision."
                )
            else:
                st.info(
                    "Both models returned the same predicted class. "
                    "This agreement does not prove that the transaction "
                    "is actually fraudulent or legitimate."
                )

            st.caption(
                "Probabilities are model outputs, not verified real-world "
                "fraud probabilities. The models require further validation."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

    # --------------------------------------------------
    # FOOTER
    # --------------------------------------------------

    st.divider()
    st.subheader("About This Project")

    st.write(
        "This project explores UPI transaction classification using "
        "Random Forest and XGBoost machine learning algorithms."
    )

    st.write(
        "The application uses a Kaggle banking transaction dataset "
        "and a trained preprocessing pipeline."
    )

    st.caption(
        "Academic project | AI-Based Fraud Detection in Digital Payment Gateways"
    )

else:
    st.error(
        "Model files could not be loaded. "
        "Please verify that all four .pkl files are present in the repository."
    )
