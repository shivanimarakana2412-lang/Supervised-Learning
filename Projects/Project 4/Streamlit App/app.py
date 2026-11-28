import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page Configuration
st.set_page_config(
    page_title="Message Intelligence System",
    page_icon="📩",
    layout="wide"
)

# Load saved models and preprocessing objects
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "Models"

@st.cache_resource
def load_models():
    return {
        "KNN": joblib.load(MODEL_DIR / "knn_model.pkl"),
        "SVM Linear": joblib.load(MODEL_DIR / "svm_linear_model.pkl"),
        "SVM RBF": joblib.load(MODEL_DIR / "svm_rbf_model.pkl"),
        "Naive Bayes": joblib.load(MODEL_DIR / "naive_bayes_model.pkl")
    }

@st.cache_resource
def load_preprocessing():
    imputer = joblib.load(MODEL_DIR / "imputer.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    features = joblib.load(MODEL_DIR / "feature_columns.pkl")
    return imputer, scaler, features

models = load_models()
imputer, scaler, feature_columns = load_preprocessing()

# Header
st.title("📩 Message Intelligence System")
st.write("Machine Learning Based Spam Message Detection")
st.divider()

# Model Selection
st.sidebar.header("Model Selection")

selected_model = st.sidebar.selectbox(
    "Choose Classification Model",
    list(models.keys())
)

# Input Section
st.subheader("Enter Message Features")
st.write("Provide the numerical features for message classification.")

col1, col2, col3 = st.columns(3)

with col1:
    message_length = st.number_input("Message Length", min_value=0, value=100)
    word_count = st.number_input("Word Count", min_value=0, value=15)
    num_urls = st.number_input("Number of URLs", min_value=0, value=0)
    num_digits = st.number_input("Number of Digits", min_value=0, value=0)

with col2:
    num_special_chars = st.number_input("Special Characters", min_value=0, value=2)
    spam_keyword_score = st.number_input("Spam Keyword Score", value=0.0)
    legit_keyword_score = st.number_input("Legitimate Keyword Score", value=0.0)
    sender_activity_score = st.number_input("Sender Activity Score", value=0.0)

with col3:
    sender_account_age_days = st.number_input(
        "Sender Account Age (Days)", min_value=0, value=180
    )
    messages_sent_last_24h = st.number_input(
        "Messages Sent in Last 24 Hours", min_value=0, value=5
    )
    hour_of_day = st.number_input(
        "Hour of Day", min_value=0, max_value=23, value=12
    )
    day_of_week = st.number_input(
        "Day of Week", min_value=0, max_value=6, value=1
    )

st.divider()

# Prediction
if st.button("Predict Message", type="primary", use_container_width=True):

    input_values = {
        "message_length": message_length,
        "word_count": word_count,
        "num_urls": num_urls,
        "num_digits": num_digits,
        "num_special_chars": num_special_chars,
        "spam_keyword_score": spam_keyword_score,
        "legit_keyword_score": legit_keyword_score,
        "sender_activity_score": sender_activity_score,
        "sender_account_age_days": sender_account_age_days,
        "messages_sent_last_24h": messages_sent_last_24h,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week
    }

    input_df = pd.DataFrame([input_values])[feature_columns]

    # Apply saved preprocessing
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)

    # Model Prediction
    model = models[selected_model]
    prediction = model.predict(input_scaled)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🚨 Spam Message Detected")
        st.write("The selected model classified this message as Spam.")
    else:
        st.success("✅ Legitimate Message")
        st.write("The selected model classified this message as Legitimate.")

    # Probability display when supported
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_scaled)[0]

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Legitimate Probability",
                f"{probabilities[0] * 100:.2f}%"
            )

        with result_col2:
            st.metric(
                "Spam Probability",
                f"{probabilities[1] * 100:.2f}%"
            )
    else:
        st.info(
            "Probability scores are not available for this SVM model "
            "because it was trained without probability estimation."
        )

    st.caption(f"Selected Model: {selected_model}")