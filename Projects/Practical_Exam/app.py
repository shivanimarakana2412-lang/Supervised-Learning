
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ---------------- CURRENCY RATE ----------------
# Example rate only. Update this value when exchange rate changes.
USD_TO_INR = 89.5

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model_path = os.path.join("Model", "house_price_model.pkl")
    return joblib.load(model_path)

model = load_model()

# ---------------- LOAD DATASET ----------------
@st.cache_data
def load_data():
    return pd.read_csv(
        os.path.join("Dataset", "train.csv")
    )

df = load_data()

# ---------------- FEATURE ENGINEERING ----------------
df["TotalSF"] = (
    df["TotalBsmtSF"].fillna(0)
    + df["1stFlrSF"].fillna(0)
    + df["2ndFlrSF"].fillna(0)
)

df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]

df["HasGarage"] = (
    df["GarageArea"].fillna(0) > 0
).astype(int)

df["HasPool"] = (
    df["PoolArea"].fillna(0) > 0
).astype(int)

# ---------------- MODEL FEATURES ----------------
input_features = [
    "MSSubClass", "MSZoning", "LotFrontage", "LotArea", "Street", "Alley",
    "LotShape", "LandContour", "Utilities", "LotConfig", "LandSlope",
    "Neighborhood", "Condition1", "Condition2", "BldgType", "HouseStyle",
    "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd", "RoofStyle",
    "RoofMatl", "Exterior1st", "Exterior2nd", "MasVnrType", "MasVnrArea",
    "ExterQual", "ExterCond", "Foundation", "BsmtQual", "BsmtCond",
    "BsmtExposure", "BsmtFinType1", "BsmtFinSF1", "BsmtFinType2",
    "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "Heating", "HeatingQC",
    "CentralAir", "Electrical", "1stFlrSF", "2ndFlrSF", "LowQualFinSF",
    "GrLivArea", "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath",
    "BedroomAbvGr", "KitchenAbvGr", "KitchenQual", "TotRmsAbvGrd",
    "Functional", "Fireplaces", "FireplaceQu", "GarageType", "GarageYrBlt",
    "GarageFinish", "GarageCars", "GarageArea", "GarageQual", "GarageCond",
    "PavedDrive", "WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch",
    "ScreenPorch", "PoolArea", "PoolQC", "Fence", "MiscFeature", "MiscVal",
    "MoSold", "YrSold", "SaleType", "SaleCondition", "TotalSF", "HouseAge",
    "RemodAge", "HasGarage", "HasPool"
]

# Automatically calculated features
engineered_features = [
    "TotalSF",
    "HouseAge",
    "RemodAge",
    "HasGarage",
    "HasPool"
]

form_features = [
    feature for feature in input_features
    if feature not in engineered_features
]

# ---------------- INDIAN PRICE FORMAT ----------------
def format_inr(amount):
    amount = int(round(amount))
    number = str(abs(amount))

    if len(number) <= 3:
        formatted = number
    else:
        last_three = number[-3:]
        remaining = number[:-3]
        parts = []

        while len(remaining) > 2:
            parts.insert(0, remaining[-2:])
            remaining = remaining[:-2]

        if remaining:
            parts.insert(0, remaining)

        formatted = ",".join(parts + [last_three])

    sign = "-" if amount < 0 else ""
    return f"{sign}₹{formatted}"


def price_in_words(amount):
    if amount >= 10000000:
        return f"{amount / 10000000:.2f} Crore"
    elif amount >= 100000:
        return f"{amount / 100000:.2f} Lakh"
    else:
        return f"{amount:,.0f} Rupees"


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}
h1, h2, h3 {
    color: #60a5fa;
}
div[data-testid="stMetric"] {
    background: #172554;
    padding: 18px;
    border-radius: 12px;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🏠 House Price Prediction")
st.caption(
    "Machine Learning Powered Real Estate Price Estimator"
)
st.divider()

# ---------------- SIDEBAR ----------------
st.sidebar.title("Project Information")
st.sidebar.write("**Model:** XGBoost Regressor")
st.sidebar.write("**Model Features:** 84")
st.sidebar.write("**Test R² Score:** 0.9298")
st.sidebar.write("**Test RMSE:** $19,692.56")
st.sidebar.divider()

st.sidebar.write("**Currency:** USD to INR")
st.sidebar.write(f"**Conversion Rate:** 1 USD = ₹{USD_TO_INR}")

st.sidebar.info(
    "The exchange rate is an example value. "
    "Update USD_TO_INR in app.py when required."
)

# ---------------- INPUT FORM ----------------
st.subheader("🏡 Enter House Details")

categorical_columns = df.select_dtypes(
    include=["object"]
).columns.tolist()

default_row = df.iloc[0]
user_input = {}

with st.form("house_prediction_form"):

    st.markdown("### Property Details")

    col1, col2, col3 = st.columns(3)

    for i, feature in enumerate(form_features):

        current_col = [col1, col2, col3][i % 3]

        with current_col:

            if feature in categorical_columns:

                options = sorted(
                    df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if df[feature].isna().any():
                    options.append("None")

                if not options:
                    options = ["None"]

                default_value = default_row[feature]

                if pd.isna(default_value):
                    default_value = "None"
                else:
                    default_value = str(default_value)

                if default_value not in options:
                    default_value = options[0]

                user_input[feature] = st.selectbox(
                    feature,
                    options,
                    index=options.index(default_value)
                )

            else:

                default_value = default_row[feature]

                if pd.isna(default_value):
                    default_value = df[feature].median()

                if pd.isna(default_value):
                    default_value = 0

                user_input[feature] = st.number_input(
                    feature,
                    value=float(default_value),
                    step=1.0
                )

    submitted = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submitted:

    input_df = pd.DataFrame(
        [user_input],
        columns=form_features
    )

    # Handle categorical missing values
    for col in categorical_columns:
        if col in input_df.columns:
            input_df[col] = input_df[col].replace(
                "None", np.nan
            )

    # Calculate engineered features
    input_df["TotalSF"] = (
        input_df["TotalBsmtSF"].fillna(0)
        + input_df["1stFlrSF"].fillna(0)
        + input_df["2ndFlrSF"].fillna(0)
    )

    input_df["HouseAge"] = (
        input_df["YrSold"] - input_df["YearBuilt"]
    )

    input_df["RemodAge"] = (
        input_df["YrSold"] - input_df["YearRemodAdd"]
    )

    input_df["HasGarage"] = (
        input_df["GarageArea"].fillna(0) > 0
    ).astype(int)

    input_df["HasPool"] = (
        input_df["PoolArea"].fillna(0) > 0
    ).astype(int)

    # Arrange columns in training order
    input_df = input_df[input_features]

    try:

        # Model prediction in original dataset currency (USD)
        prediction_usd = model.predict(input_df)[0]

        # Convert USD to INR
        prediction_inr = prediction_usd * USD_TO_INR

        st.divider()
        st.success("Prediction Generated Successfully!")

        st.metric(
            label="Estimated House Price (INR)",
            value=format_inr(prediction_inr)
        )

        st.subheader(
            f"Approximately {price_in_words(prediction_inr)}"
        )

        with st.expander("View Prediction Details"):
            st.write(
                f"**Predicted Price (USD):** ${prediction_usd:,.2f}"
            )
            st.write(
                f"**Conversion Rate:** 1 USD = ₹{USD_TO_INR}"
            )
            st.write(
                f"**Converted Price (INR):** {format_inr(prediction_inr)}"
            )

        st.caption(
            "This is an estimated price converted from the "
            "dataset currency into Indian Rupees."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# ---------------- FOOTER ----------------
st.divider()

st.caption(
    "House Price Prediction | Python | Scikit-learn | "
    "XGBoost | Streamlit"
)
