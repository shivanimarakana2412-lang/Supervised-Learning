
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="House Price AI Predictor",
    page_icon="🏡",
    layout="wide"
)

# ---------------- MODEL PATH ----------------
PROJECT_FOLDER = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_FOLDER / "Models" / "best_model.pkl"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error(
        f"Model file not found: {MODEL_PATH}\n\n"
        "Please check that Models/best_model.pkl exists."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# ---------------- DARK NAVY THEME ----------------

st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #07111f, #0b1b33);
    color: #f1f5f9;
}

/* Reduce excessive page spacing */
.block-container {
    max-width: 1100px;
    padding: 1.5rem 2rem 3rem 2rem;
}

/* Compact hero header */
.hero {
    background: linear-gradient(120deg, #102b50, #164e8a);
    padding: 24px 30px;
    border-radius: 16px;
    border: 1px solid #2563a6;
    margin-top: 0;
    margin-bottom: 18px;
}

.hero h1 {
    color: #ffffff;
    font-size: clamp(28px, 3vw, 42px);
    line-height: 1.2;
    margin: 0 0 10px 0;
}

.hero p {
    color: #c7ddf8;
    font-size: 16px;
    margin: 0;
}

/* Section headings */
.section-title {
    color: #60a5fa;
    font-size: 21px;
    font-weight: 700;
    margin: 12px 0;
}

/* Form card */
div[data-testid="stForm"] {
    background: #0d1b2d;
    border: 1px solid #233b58;
    padding: 20px;
    border-radius: 16px;
}

/* Prediction card */
.price-card {
    background: linear-gradient(135deg, #102d4d, #123e68);
    border: 1px solid #3288dc;
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    margin: 15px 0 20px 0;
}

.price-label {
    color: #bfdbfe;
    font-size: 16px;
}

.price-value {
    color: #60a5fa;
    font-size: clamp(26px, 4vw, 38px);
    font-weight: 800;
    margin-top: 8px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #10233a;
    border: 1px solid #26476c;
    padding: 15px;
    border-radius: 12px;
}

/* Buttons */
div.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    min-height: 42px;
    font-weight: 600;
}

div.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #3b82f6;
    color: white;
    border: 1px solid #93c5fd;
}

/* Input text */
div[data-baseweb="input"] input {
    color: #f8fafc;
}

/* Divider */
hr {
    border-color: #29415f;
}

/* Mobile responsiveness */
@media (max-width: 700px) {
    .block-container {
        padding: 1rem 1rem 2rem 1rem;
    }

    .hero {
        padding: 20px;
    }
}
</style>
""", unsafe_allow_html=True)



# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🏡 House Price AI Predictor</h1>
    <p>Smart property valuation powered by your trained Machine Learning model.</p>
</div>
""", unsafe_allow_html=True)

st.caption("AI-powered estimate • Regression model • Interactive property analysis")

st.warning(
    "This prediction is an estimate based on your model and dataset. "
    "It is not a guaranteed market valuation."
)


# ---------------- SESSION STATE ----------------
if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "property_input" not in st.session_state:
    st.session_state.property_input = None


# ---------------- INPUT FORM ----------------
st.markdown(
    '<div class="section-title">🏠 Property Information</div>',
    unsafe_allow_html=True
)
st.write("Enter the property details to estimate its price.")

with st.form("house_prediction_form"):

    st.subheader("Property Size & Rooms")

    col1, col2, col3 = st.columns(3)

    with col1:
        area_sqft = st.number_input(
            "Area (sq. ft.)",
            min_value=1.0,
            max_value=100000.0,
            value=500.0,
            step=50.0
        )

    with col2:
        bedrooms = st.number_input(
            "Bedrooms",
            min_value=0,
            max_value=50,
            value=3,
            step=1
        )

    with col3:
        bathrooms = st.number_input(
            "Bathrooms",
            min_value=0,
            max_value=50,
            value=2,
            step=1
        )

    st.divider()
    st.subheader("Location & Property Condition")

    col4, col5, col6 = st.columns(3)

    with col4:
        location_score = st.number_input(
            "Location Score",
            min_value=0.0,
            value=8.0,
            step=0.5
        )

    with col5:
        property_age = st.number_input(
            "Property Age (years)",
            min_value=0.0,
            value=5.0,
            step=1.0
        )

    with col6:
        distance_city_km = st.number_input(
            "Distance from City (km)",
            min_value=0.0,
            value=5.0,
            step=0.5
        )

    st.divider()
    st.subheader("Nearby Facilities & Safety")

    col7, col8, col9 = st.columns(3)

    with col7:
        near_school = st.selectbox(
            "School Nearby?",
            options=[1, 0],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

    with col8:
        near_metro = st.selectbox(
            "Metro Nearby?",
            options=[1, 0],
            format_func=lambda value: "Yes" if value == 1 else "No"
        )

    with col9:
        crime_rate_index = st.number_input(
            "Crime Rate Index",
            min_value=0.0,
            value=2.0,
            step=0.1
        )

    submitted = st.form_submit_button(
        "🔍 Predict House Price",
        use_container_width=True
    )


# ---------------- VALIDATION & PREDICTION ----------------
if submitted:

    errors = []

    if bedrooms > 0 and area_sqft < bedrooms * 50:
        errors.append(
            "Area seems too small for the selected number of bedrooms. "
            "Please review your inputs."
        )

    if bathrooms > bedrooms + 2:
        errors.append(
            "Please review the number of bathrooms compared with bedrooms."
        )

    if location_score < 0 or property_age < 0 or distance_city_km < 0:
        errors.append("Location score, age, and distance cannot be negative.")

    if crime_rate_index < 0:
        errors.append("Crime Rate Index cannot be negative.")

    if errors:
        st.session_state.prediction = None
        st.session_state.property_input = None

        for error in errors:
            st.error(error)

    else:
        input_data = pd.DataFrame([{
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "location_score": location_score,
            "property_age": property_age,
            "distance_city_km": distance_city_km,
            "near_school": near_school,
            "near_metro": near_metro,
            "crime_rate_index": crime_rate_index
        }])

        try:
            predicted_price = float(model.predict(input_data)[0])

            if not pd.notna(predicted_price):
                st.error("The model returned an invalid prediction.")
                st.session_state.prediction = None
                st.session_state.property_input = None

            elif predicted_price <= 0:
                st.warning(
                    "The model predicted a non-positive price. "
                    "Please review the input values and model limitations."
                )
                st.session_state.prediction = None
                st.session_state.property_input = None

            else:
                st.session_state.prediction = predicted_price
                st.session_state.property_input = input_data.copy()

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ---------------- RESULTS DASHBOARD ----------------
if st.session_state.prediction is not None:

    predicted_price = st.session_state.prediction
    input_data = st.session_state.property_input

    st.divider()
    st.markdown(
        '<div class="section-title">📊 Prediction Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(f"""
    <div class="price-card">
        <div class="price-label">Estimated House Price</div>
        <div class="price-value">₹{predicted_price:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Property Summary")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Area", f"{area_sqft:,.0f} sq. ft.")

    with col2:
        st.metric("Bedrooms", int(bedrooms))

    with col3:
        st.metric("Bathrooms", int(bathrooms))

    with col4:
        st.metric("Location Score", f"{location_score:g}")

    with st.expander("View all 9 model input features"):
        st.dataframe(input_data, use_container_width=True)

    st.caption(
        "The result is generated by your saved model. "
        "Actual market prices may differ."
    )


# ---------------- RESET BUTTON ----------------
st.divider()

if st.button("🔄 Reset Prediction", use_container_width=True):
    st.session_state.prediction = None
    st.session_state.property_input = None
    st.rerun()


# ---------------- FOOTER ----------------
st.divider()

st.markdown(
    "<p style='text-align:center; color:#94a3b8;'>"
    "House Price AI Predictor | Machine Learning Portfolio Project"
    "</p>",
    unsafe_allow_html=True
)
