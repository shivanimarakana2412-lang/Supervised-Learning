
import streamlit as st
import pandas as pd
import pickle
import os

# =========================================================
# 1. PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "Models")

# =========================================================
# 2. LOAD SAVED MODELS
# =========================================================

@st.cache_resource
def load_models():

    with open(os.path.join(MODEL_DIR, "xgb_classifier.pkl"), "rb") as file:
        classifier = pickle.load(file)

    with open(os.path.join(MODEL_DIR, "xgb_regressor.pkl"), "rb") as file:
        regressor = pickle.load(file)

    with open(os.path.join(MODEL_DIR, "preprocessor.pkl"), "rb") as file:
        preprocessor = pickle.load(file)

    return classifier, regressor, preprocessor


classifier, regressor, preprocessor = load_models()

# =========================================================
# 3. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart Outcome Predictor",
    page_icon="🎓",
    layout="wide"
)

# =========================================================
# 4. MAIN HEADER
# =========================================================

st.title("🎓 Smart Outcome Predictor")

st.subheader("AI-Powered Student Performance Analysis")

st.markdown("""
This Machine Learning application predicts:

- 🎯 Student Course Completion
- 📊 Student Final Score

It uses Ensemble Learning models to analyze student
learning activities and provide predictive insights.
""")

st.divider()

# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Home",
        "Course Completion Prediction",
        "Final Score Prediction",
        "About Project"
    ]
)

# =========================================================
# 6. STUDENT INPUT FORM FUNCTION
# =========================================================

def student_input_form(form_key):

    with st.form(form_key):

        st.subheader("👤 Student Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=100,
                value=20
            )

            country_region = st.text_input(
                "Country / Region",
                value="India"
            )

            device_type = st.selectbox(
                "Device Type",
                ["Laptop", "Mobile", "Tablet", "Desktop"]
            )

        with col2:

            education_background = st.selectbox(
                "Education Background",
                [
                    "High School",
                    "Undergraduate",
                    "Graduate",
                    "Postgraduate",
                    "Other"
                ]
            )

            course_level = st.selectbox(
                "Course Level",
                ["Beginner", "Intermediate", "Advanced"]
            )

            course_category = st.selectbox(
                "Course Category",
                [
                    "Technology",
                    "Business",
                    "Science",
                    "Arts",
                    "Health",
                    "Other"
                ]
            )

        with col3:

            week_of_year = st.number_input(
                "Week of Year",
                min_value=1,
                max_value=53,
                value=1
            )

            sessions = st.number_input(
                "Sessions",
                min_value=0,
                value=10
            )

            time_spent_hours = st.number_input(
                "Time Spent (Hours)",
                min_value=0.0,
                value=5.0,
                step=0.5
            )

        st.divider()

        st.subheader("📚 Learning Activity")

        col1, col2, col3 = st.columns(3)

        with col1:

            videos_watched = st.number_input(
                "Videos Watched",
                min_value=0,
                value=10
            )

            quiz_attempts = st.number_input(
                "Quiz Attempts",
                min_value=0,
                value=5
            )

        with col2:

            assignments_submitted = st.number_input(
                "Assignments Submitted",
                min_value=0,
                value=3
            )

            forum_posts = st.number_input(
                "Forum Posts",
                min_value=0,
                value=2
            )

        with col3:

            avg_quiz_score = st.number_input(
                "Average Quiz Score",
                min_value=0.0,
                max_value=100.0,
                value=70.0
            )

            attendance_rate = st.number_input(
                "Attendance Rate",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )

        submitted = st.form_submit_button(
            "🔮 Predict",
            use_container_width=True
        )

    # Input Data
    input_data = pd.DataFrame([{
        "age": age,
        "country_region": country_region,
        "device_type": device_type,
        "education_background": education_background,
        "course_level": course_level,
        "course_category": course_category,
        "week_of_year": week_of_year,
        "sessions": sessions,
        "time_spent_hours": time_spent_hours,
        "videos_watched": videos_watched,
        "quiz_attempts": quiz_attempts,
        "assignments_submitted": assignments_submitted,
        "forum_posts": forum_posts,
        "avg_quiz_score": avg_quiz_score,
        "attendance_rate": attendance_rate
    }])

    return submitted, input_data

# =========================================================
# 7. HOME PAGE
# =========================================================

if page == "Home":

    st.header("🏠 Dashboard")

    col1, col2 = st.columns(2)

    with col1:

        st.info("🎯 Course Completion Prediction")

        st.write("""
        Predict whether a student is likely to complete
        their online course based on learning activities.
        """)

    with col2:

        st.info("📊 Final Score Prediction")

        st.write("""
        Estimate a student's final academic score
        using Machine Learning.
        """)

    st.divider()

    st.subheader("📈 Project Models")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Classification Model",
            "XGBoost Classifier"
        )

    with col2:

        st.metric(
            "Regression Model",
            "XGBoost Regressor"
        )

# =========================================================
# 8. COURSE COMPLETION PREDICTION
# =========================================================

elif page == "Course Completion Prediction":

    st.header("🎯 Course Completion Prediction")

    st.write(
        "Enter student details to predict course completion."
    )

    submitted, input_data = student_input_form(
        "completion_form"
    )

    if submitted:

        try:

            # Preprocessing
            input_processed = preprocessor.transform(input_data)

            # Classification Prediction
            prediction = classifier.predict(input_processed)[0]

            st.divider()

            st.subheader("📊 Prediction Result")

            if prediction == 1:

                st.success(
                    "🎉 Student is predicted to complete the course!"
                )

            else:

                st.warning(
                    "⚠️ Student is predicted not to complete the course."
                )

            # Prediction Probabilities
            probabilities = classifier.predict_proba(
                input_processed
            )[0]

            classes = classifier.classes_

            col1, col2 = st.columns(2)

            for i, cls in enumerate(classes):

                with [col1, col2][i]:

                    st.metric(
                        f"Class {cls} Probability",
                        f"{probabilities[i] * 100:.2f}%"
                    )

            st.caption(
                "Prediction is an estimate and should not be "
                "used as the sole basis for academic decisions."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

# =========================================================
# 9. FINAL SCORE PREDICTION
# =========================================================

elif page == "Final Score Prediction":

    st.header("📊 Final Score Prediction")

    st.write(
        "Enter student details to estimate the final score."
    )

    submitted, input_data = student_input_form(
        "score_form"
    )

    if submitted:

        try:

            # Preprocessing
            input_processed = preprocessor.transform(input_data)

            # Regression Prediction
            prediction = regressor.predict(input_processed)[0]

            st.divider()

            st.subheader("📈 Predicted Final Score")

            st.metric(
                label="Estimated Final Score",
                value=f"{prediction:.2f} / 100"
            )

            st.progress(
                max(0, min(100, int(round(prediction))))
            )

            st.caption(
                "This score is an ML-based estimate, not a "
                "guaranteed actual result."
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

# =========================================================
# 10. ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.header("ℹ️ About Project")

    st.markdown("""
    ### Smart Outcome Predictor

    Smart Outcome Predictor is a Machine Learning project
    designed to analyze student learning activities.

    ### Objectives

    - Predict course completion.
    - Estimate final academic scores.
    - Analyze student learning patterns.
    - Support educational insights.

    ### Machine Learning Models

    **Classification:**
    - XGBoost Classifier

    **Regression:**
    - XGBoost Regressor

    ### Preprocessing

    - Missing Value Imputation
    - StandardScaler
    - OneHotEncoder

    ### Technologies Used

    - Python
    - Pandas
    - Scikit-learn
    - XGBoost
    - Streamlit

    ### Disclaimer

    Predictions are estimates and should be used
    as supportive insights only.
    """)
