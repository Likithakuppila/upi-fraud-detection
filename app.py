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
st.markdown("### UPI Transaction Analysis using Random Forest and XGBoost")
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

    # Convert saved feature names into a normal Python list.
    feature_columns = list(feature_columns)

    return rf_model, xgb_model, preprocessor, feature_columns


try:
    rf_model, xgb_model, preprocessor, feature_columns = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False
    st.error(f"Unable to load model files: {e}")

# --------------------------------------------------
# DETECT WHICH COLUMNS THE PREPROCESSOR TREATS AS NUMERIC
# --------------------------------------------------
def get_numeric_columns(fitted_preprocessor):
    """
    Finds columns passed through a median-imputation pipeline.
    These columns must contain numeric values before transform().
    """
    numeric_columns = []

    for name, transformer, columns in getattr(
        fitted_preprocessor, "transformers_", []
    ):
        if name == "remainder" or transformer == "drop":
            continue

        steps = getattr(transformer, "named_steps", None)

        if steps:
            for step in steps.values():
                if (
                    hasattr(step, "strategy")
                    and getattr(step, "strategy", None) == "median"
                ):
                    numeric_columns.extend(list(columns))
                    break
        elif (
            hasattr(transformer, "strategy")
            and getattr(transformer, "strategy", None) == "median"
        ):
            numeric_columns.extend(list(columns))

    return list(dict.fromkeys(numeric_columns))


# --------------------------------------------------
# CATEGORY OPTIONS FROM THE FITTED ONE-HOT ENCODER
# --------------------------------------------------
def get_category_options(fitted_preprocessor):
    options = {}

    for name, transformer, columns in getattr(
        fitted_preprocessor, "transformers_", []
    ):
        if name == "remainder" or transformer == "drop":
            continue

        steps = getattr(transformer, "named_steps", {})
        for step in steps.values():
            if hasattr(step, "categories_"):
                for col, categories in zip(columns, step.categories_):
                    options[col] = [
                        value for value in categories if pd.notna(value)
                    ]

    return options


def convert_numeric_inputs(input_df, numeric_columns):
    """
    Convert Yes/No text values to 1/0 only when the fitted
    preprocessor expects that particular column to be numeric.
    Other categorical columns remain unchanged.
    """
    yes_no_mapping = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0
    }

    for column in numeric_columns:
        if column not in input_df.columns:
            continue

        value = input_df.at[0, column]

        if isinstance(value, str):
            cleaned = value.strip().lower()

            if cleaned in yes_no_mapping:
                input_df.at[0, column] = yes_no_mapping[cleaned]
            else:
                converted = pd.to_numeric(value, errors="coerce")
                input_df.at[0, column] = converted
        else:
            input_df.at[0, column] = pd.to_numeric(
                value, errors="coerce"
            )

    return input_df


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("Project Information")
st.sidebar.write("**Dataset:** Indian Banking Transactions 2019–2024")
st.sidebar.write("**Transaction Type:** UPI")
st.sidebar.write("**Algorithms:** Random Forest and XGBoost")

st.sidebar.info(
    "This is an academic research prototype. Its current evaluation "
    "results do not establish reliable real-world fraud detection performance."
)

# --------------------------------------------------
# MAIN DASHBOARD
# --------------------------------------------------
if models_loaded:
    st.success("Both trained machine learning models loaded successfully.")

    numeric_columns = get_numeric_columns(preprocessor)
    category_options = get_category_options(preprocessor)

    # Fallback values are used only when the fitted encoder does not
    # expose categories for a field.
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
        # If this column is numeric in the fitted pipeline, collect
        # Yes/No as readable choices and convert it before preprocessing.
        if column in numeric_columns and column == "has_loan":
            return st.selectbox(label, ["Yes", "No"], key=column)

        choices = category_options.get(
            column,
            fallback_options.get(column, [])
        )

        if choices:
            return st.selectbox(label, choices, key=column)

        return st.text_input(label, key=column)

    st.divider()
    st.subheader("Enter UPI Transaction Details")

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

            account_type = choose_value("account_type", "Account Type")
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

        try:
            input_df = pd.DataFrame([input_data])

            # Match the exact feature order used during model training.
            input_df = input_df.reindex(columns=feature_columns)

            # Important fix:
            # If has_loan belongs to the numeric/median-imputation branch,
            # convert "Yes"/"No" into 1/0 before calling transform().
            input_df = convert_numeric_inputs(input_df, numeric_columns)

            # Ensure numeric pipeline columns really are numeric.
            for column in numeric_columns:
                if column in input_df.columns:
                    input_df[column] = pd.to_numeric(
                        input_df[column], errors="coerce"
                    )

            processed_data = preprocessor.transform(input_df)

            rf_prediction = int(rf_model.predict(processed_data)[0])
            xgb_prediction = int(xgb_model.predict(processed_data)[0])

            rf_classes = list(rf_model.classes_)
            xgb_classes = list(xgb_model.classes_)

            if 1 not in rf_classes or 1 not in xgb_classes:
                raise ValueError(
                    "The loaded models do not contain class label 1. "
                    "Please verify the target labels used during training."
                )

            rf_probability = float(
                rf_model.predict_proba(processed_data)[0][
                    rf_classes.index(1)
                ]
            )

            xgb_probability = float(
                xgb_model.predict_proba(processed_data)[0][
                    xgb_classes.index(1)
                ]
            )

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
                st.progress(float(np.clip(rf_probability, 0, 1)))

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
                st.progress(float(np.clip(xgb_probability, 0, 1)))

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
                title="Fraud Probability Comparison",
                range_y=[0, 100]
            )
            st.plotly_chart(chart, use_container_width=True)

            if rf_prediction != xgb_prediction:
                st.warning(
                    "The two models disagree. This transaction needs "
                    "further review; neither prediction should be treated "
                    "as a confirmed fraud decision."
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
            st.warning(
                "If this error continues, the input data types and the "
                "preprocessor used during model training must be checked "
                "together."
            )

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
        "Model files could not be loaded. Please verify that all four "
        ".pkl files are present in the repository."
    )
