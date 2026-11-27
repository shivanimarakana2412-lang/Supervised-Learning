
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Risk Alert Classifier",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: #F5F7FA;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #FFFFFF;
}

.subtitle {
    font-size: 17px;
    color: #AAB4C3;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #65B9FF;
    margin-top: 15px;
}

div[data-testid="stMetric"] {
    background-color: #192331;
    border: 1px solid #29384B;
    padding: 18px;
    border-radius: 12px;
}

.stButton > button {
    width: 100%;
    border-radius: 8px;
    height: 48px;
    font-weight: 700;
}

div[data-testid="stForm"] {
    border: 1px solid #29384B;
    border-radius: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. LOAD SAVED MODEL
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "Model" / "final_risk_classifier.pkl"

try:
    model = joblib.load(MODEL_PATH)
    model_loaded = True

except Exception as e:
    model_loaded = False
    st.error(f"Unable to load model: {e}")

# =====================================================
# 4. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🏦 Risk Alert Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Digital Banking Risk Prediction System</div>',
    unsafe_allow_html=True
)

st.write(
    "An intelligent machine learning application "
    "to identify potentially high-risk banking customers."
)

st.divider()

# =====================================================
# 5. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🏦 Risk Dashboard")

    st.markdown("---")

    st.subheader("About the Project")

    st.write(
        "This application uses a trained Logistic Regression "
        "model to classify banking customers into Low Risk "
        "and High Risk categories."
    )

    st.markdown("---")

    st.subheader("Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Problem Type:** Binary Classification")
    st.write("**Target:** risk_status")

    st.markdown("---")

    if model_loaded:
        st.success("Model Loaded Successfully")
    else:
        st.error("Model Not Available")

    st.caption("Risk Alert Classifier | Machine Learning Project")

# =====================================================
# 6. CUSTOMER INPUT FORM
# =====================================================

st.markdown(
    '<div class="section-title">👤 Customer Information</div>',
    unsafe_allow_html=True
)

st.write("Enter the customer's details below to predict their risk category.")

with st.form("customer_form"):

    # ---------------- CATEGORICAL FEATURES ----------------

    st.markdown("### Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Female", "Male", "Other"],
            key="gender"
        )

    with col2:
        region = st.selectbox(
            "Region",
            ["Central", "East", "North", "South", "West"],
            key="region"
        )

    with col3:
        employment_type = st.selectbox(
            "Employment Type",
            [
                "Retired",
                "Salaried",
                "Self-Employed",
                "Student",
                "Unemployed"
            ],
            key="employment_type"
        )

    st.divider()

    # ---------------- FINANCIAL FEATURES ----------------

    st.markdown("### Financial Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age",
            min_value=18,
            max_value=75,
            value=35,
            step=1,
            key="age"
        )

        annual_income_inr = st.number_input(
            "Annual Income (INR)",
            min_value=15000,
            max_value=163002,
            value=50000,
            step=1000,
            key="annual_income_inr"
        )

        credit_score = st.number_input(
            "Credit Score",
            min_value=440,
            max_value=850,
            value=650,
            step=1,
            key="credit_score"
        )

        credit_utilization_ratio = st.number_input(
            "Credit Utilization Ratio",
            min_value=0.0,
            max_value=0.98,
            value=0.30,
            step=0.01,
            format="%.2f",
            key="credit_utilization_ratio"
        )

    with col2:
        missed_payments_12m = st.number_input(
            "Missed Payments (12 Months)",
            min_value=0,
            max_value=10,
            value=0,
            step=1,
            key="missed_payments_12m"
        )

        avg_late_payment_days = st.number_input(
            "Average Late Payment Days",
            min_value=0.1,
            max_value=47.1,
            value=2.0,
            step=0.1,
            key="avg_late_payment_days"
        )

        monthly_transaction_count = st.number_input(
            "Monthly Transaction Count",
            min_value=5,
            max_value=153,
            value=30,
            step=1,
            key="monthly_transaction_count"
        )

        monthly_spend_inr = st.number_input(
            "Monthly Spend (INR)",
            min_value=3769,
            max_value=87389,
            value=15000,
            step=1000,
            key="monthly_spend_inr"
        )

    with col3:
        cash_advance_count_6m = st.number_input(
            "Cash Advances (6 Months)",
            min_value=0,
            max_value=7,
            value=0,
            step=1,
            key="cash_advance_count_6m"
        )

        complaints_last_6m = st.number_input(
            "Complaints (6 Months)",
            min_value=0,
            max_value=7,
            value=0,
            step=1,
            key="complaints_last_6m"
        )

        failed_login_attempts_3m = st.number_input(
            "Failed Login Attempts (3 Months)",
            min_value=0,
            max_value=12,
            value=0,
            step=1,
            key="failed_login_attempts_3m"
        )

        account_tenure_months = st.number_input(
            "Account Tenure (Months)",
            min_value=2,
            max_value=180,
            value=24,
            step=1,
            key="account_tenure_months"
        )

    debt_balance_inr = st.number_input(
        "Debt Balance (INR)",
        min_value=3791,
        max_value=213601,
        value=10000,
        step=1000,
        key="debt_balance_inr"
    )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Predict Customer Risk",
        use_container_width=True
    )

# =====================================================
# 7. PREDICTION
# =====================================================

if submitted:

    if model_loaded:

        # Create input DataFrame in exact training feature order
        customer_data = pd.DataFrame([{
            "age": age,
            "gender": gender,
            "region": region,
            "employment_type": employment_type,
            "annual_income_inr": annual_income_inr,
            "credit_score": credit_score,
            "credit_utilization_ratio": credit_utilization_ratio,
            "missed_payments_12m": missed_payments_12m,
            "avg_late_payment_days": avg_late_payment_days,
            "monthly_transaction_count": monthly_transaction_count,
            "monthly_spend_inr": monthly_spend_inr,
            "cash_advance_count_6m": cash_advance_count_6m,
            "complaints_last_6m": complaints_last_6m,
            "failed_login_attempts_3m": failed_login_attempts_3m,
            "account_tenure_months": account_tenure_months,
            "debt_balance_inr": debt_balance_inr
        }])

        try:
            prediction = model.predict(customer_data)[0]

            probabilities = model.predict_proba(customer_data)[0]

            low_risk_probability = probabilities[0] * 100
            high_risk_probability = probabilities[1] * 100

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "low_probability": low_risk_probability,
                "high_probability": high_risk_probability
            }

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# =====================================================
# 8. DISPLAY PREDICTION RESULT
# =====================================================

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]

    prediction = result["prediction"]
    low_probability = result["low_probability"]
    high_probability = result["high_probability"]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Risk Prediction Result</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    if prediction == 1:

        with col1:
            st.error("🚨 HIGH RISK CUSTOMER")
            st.write("Predicted Category: High Risk")

        with col2:
            st.metric(
                "High Risk Probability",
                f"{high_probability:.2f}%"
            )

    else:

        with col1:
            st.success("✅ LOW RISK CUSTOMER")
            st.write("Predicted Category: Low Risk")

        with col2:
            st.metric(
                "Low Risk Probability",
                f"{low_probability:.2f}%"
            )

    st.markdown("### Prediction Probabilities")

    col1, col2 = st.columns(2)

    with col1:
        st.write(f"Low Risk: {low_probability:.2f}%")
        st.progress(int(round(low_probability)))

    with col2:
        st.write(f"High Risk: {high_probability:.2f}%")
        st.progress(int(round(high_probability)))

    st.info(
        "This prediction is a machine learning decision-support result. "
        "It should not be used as the sole basis for financial decisions."
    )

# =====================================================
# 9. RESET BUTTON
# =====================================================

def reset_application():

    input_keys = [
        "gender",
        "region",
        "employment_type",
        "age",
        "annual_income_inr",
        "credit_score",
        "credit_utilization_ratio",
        "missed_payments_12m",
        "avg_late_payment_days",
        "monthly_transaction_count",
        "monthly_spend_inr",
        "cash_advance_count_6m",
        "complaints_last_6m",
        "failed_login_attempts_3m",
        "account_tenure_months",
        "debt_balance_inr",
        "prediction_result"
    ]

    for key in input_keys:
        st.session_state.pop(key, None)


st.divider()

st.button(
    "🔄 Reset Application",
    on_click=reset_application,
    use_container_width=True
)

# =====================================================
# 10. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "Risk Alert Classifier | Powered by Python, "
    "Streamlit and Machine Learning"
)
