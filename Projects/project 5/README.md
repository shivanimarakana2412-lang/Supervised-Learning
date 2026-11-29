

# 🎓 Smart Outcome Predictor
### AI-Powered Student Performance Analysis using Ensemble Learning

<p align="center">

**Predict Course Completion • Estimate Final Scores • Analyze Learning Outcomes**

</p>

------
## 🎥 Project Explanation Video

Want to understand how this project works?

Watch the complete project walkthrough to explore the Machine Learning workflow, Python code, regression algorithms, model evaluation, best model selection, and Streamlit web application.

[![Project Explanation Video](https://img.shields.io/badge/▶%20Watch%20Project%20Video-video-red?style=for-the-badge&logo=video)](https://drive.google.com/drive/folders/1RtoG6g5l8kG0JZHUmU_maYNw-BOgVVjq?usp=sharing)
---


## 📌 Project Overview

**Smart Outcome Predictor** is a Machine Learning project designed to analyze students' learning activities and predict their educational outcomes.

The project uses Ensemble Learning techniques to build two predictive models:

- 🎯 **Classification:** Predict whether a student will complete an online course.
- 📊 **Regression:** Estimate a student's final academic score.

The goal is to transform student learning data into meaningful insights that can support educational analysis and decision-making.

---

## 🎯 Project Objectives

- Predict student course completion.
- Estimate students' final scores.
- Analyze learning activity patterns.
- Perform data preprocessing and feature preparation.
- Implement multiple Ensemble Learning algorithms.
- Compare model performance using evaluation metrics.
- Develop an interactive Streamlit application.

---

## 📂 Dataset Information

The project uses a dataset containing **5,200 student records**.

### Dataset Features

| Feature | Description |
|---|---|
| `student_id` | Unique student identifier |
| `age` | Student age |
| `country_region` | Country or region |
| `device_type` | Device used for learning |
| `education_background` | Educational background |
| `course_level` | Course difficulty level |
| `course_category` | Course category |
| `course_start_date` | Course starting date |
| `week_of_year` | Week number of the year |
| `sessions` | Number of learning sessions |
| `time_spent_hours` | Total learning time |
| `videos_watched` | Number of videos watched |
| `quiz_attempts` | Number of quiz attempts |
| `assignments_submitted` | Assignments submitted |
| `forum_posts` | Number of forum posts |
| `avg_quiz_score` | Average quiz score |
| `attendance_rate` | Student attendance rate |
| `completion_status` | Course completion target |
| `final_score` | Final score target |

---

## 🎯 Prediction Tasks

### 1️⃣ Classification – Course Completion

**Target Variable:** `completion_status`

Predicts whether a student is likely to complete the course.

| Class | Meaning |
|---|---|
| 0 | Course Not Completed |
| 1 | Course Completed |

**Best Model:** XGBoost Classifier

### 2️⃣ Regression – Final Score Prediction

**Target Variable:** `final_score`

Predicts the expected final academic score of a student on a scale of 0–100.

**Best Model:** XGBoost Regressor

---

## ⚙️ Project Workflow

```text
Raw Dataset
     │
     ▼
Data Understanding
     │
     ▼
Data Cleaning
     │
     ▼
Exploratory Data Analysis (EDA)
     │
     ▼
Feature Preparation
     │
     ▼
Train-Test Split
     │
     ▼
Data Preprocessing
     │
     ▼
Ensemble Learning Models
     │
     ▼
Model Evaluation & Comparison
     │
     ▼
Best Model Selection
     │
     ▼
Streamlit Application
     │
     ▼
Student Outcome Predictions
```

---

## 🧹 Data Preprocessing

### Numerical Features

- Missing value imputation using **Median**.
- Feature scaling using **StandardScaler**.

### Categorical Features

- Missing value imputation using **Most Frequent**.
- Categorical encoding using **OneHotEncoder**.
- `handle_unknown="ignore"` to handle unseen categories.

### Preprocessing Pipeline

The preprocessing process was implemented using:

- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- `Pipeline`
- `ColumnTransformer`

Preprocessing was fitted on the training dataset and then applied to the testing dataset to avoid data leakage.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training Data | 4,160 |
| Testing Data | 1,040 |
| Total | 5,200 |

---

## 🤖 Machine Learning Algorithms

### A. Baseline Model

- Decision Tree Classifier
- Decision Tree Regressor

### B. Bagging

- Bagging Classifier
- Bagging Regressor

### C. Boosting

- AdaBoost Classifier
- AdaBoost Regressor
- XGBoost Classifier
- XGBoost Regressor

### D. Voting

- Hard Voting Classifier
- Soft Voting Classifier

### E. Stacking

- Stacking Classifier
- Stacking Regressor

---

## 📊 Model Evaluation

### Classification Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

### Regression Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 🏆 Classification Model Comparison

Models are compared using their F1 Score.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| 🥇 XGBoost Classifier | 74.13% | 67.44% | 60.00% | **63.50%** | 78.70% |
| Stacking Classifier | 74.33% | 69.04% | 57.18% | 62.55% | **79.06%** |
| AdaBoost Classifier | 73.27% | 67.07% | 56.41% | 61.28% | 78.86% |
| Hard Voting | **74.42%** | **71.83%** | 52.31% | 60.53% | 70.00% |
| Bagging Classifier | 71.15% | 63.16% | 55.38% | 59.02% | 75.97% |
| Soft Voting | 68.85% | 59.48% | 53.08% | 56.10% | 75.06% |
| Single Decision Tree | 62.98% | 50.62% | 52.56% | 51.57% | 60.90% |

### Classification Result

**XGBoost Classifier** achieved the highest F1 Score among the evaluated models.

- Accuracy: **74.13%**
- Precision: **67.44%**
- Recall: **60.00%**
- F1 Score: **63.50%**
- ROC-AUC: **78.70%**

Stacking Classifier achieved the highest ROC-AUC of approximately 79.06%.

---

## 📈 Regression Model Comparison

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| 🥇 XGBoost Regressor | **7.8568** | **9.7883** | **0.4872** |
| Stacking Regressor | 7.9010 | 9.8197 | 0.4839 |
| Bagging Regressor | 8.0262 | 10.0191 | 0.4627 |
| AdaBoost Regressor | 8.5677 | 10.4949 | 0.4105 |
| Single Decision Tree | 11.2070 | 14.2813 | -0.0916 |

### Regression Result

**XGBoost Regressor** performed best among the evaluated regression models.

- MAE: **7.86**
- RMSE: **9.79**
- R² Score: **48.72%**

The model's predictions have an average absolute error of approximately 7.86 score points on the 0–100 scale.

---

## 🥇 Final Model Selection

| Prediction Task | Selected Model | Selection Criteria |
|---|---|---|
| Course Completion | XGBoost Classifier | Highest F1 Score |
| Final Score | XGBoost Regressor | Lowest MAE & RMSE and Highest R² |

XGBoost was selected because it delivered the strongest overall results for both prediction tasks in this experiment.

---

## 📉 Visualizations

The project includes visualizations for model evaluation and performance analysis.

Visual outputs are stored in the `Outputs/` folder.

Examples of analysis:

- Model Performance Comparison
- Classification Evaluation
- Regression Evaluation
- Prediction Analysis
- Residual Analysis
- Feature Importance

---

## 💻 Streamlit Application

The project includes an interactive Streamlit application.

### Application Features

🏠 **Home Dashboard**
- Project overview
- Classification and regression information

🎯 **Course Completion Prediction**
- Enter student learning information.
- Predict course completion.
- Display prediction probabilities.

📊 **Final Score Prediction**
- Enter student learning information.
- Estimate final academic score.
- Display predicted score.

ℹ️ **About Project**
- Project objectives
- Models
- Technologies
- Methodology

---

## 📁 Project Structure

```text
Smart Outcome Predictor/
│
├── App/
│   └── app.py
│
├── Dataset/
│   └── Smart_Outcome_Predictor_Dataset_5200.xlsx
│
├── Models/
│   ├── xgb_classifier.pkl
│   ├── xgb_regressor.pkl
│   └── preprocessor.pkl
│
├── Notebook/
│   └── Smart_Outcome_Predictor.ipynb
│
├── Outputs/
│   └── Model Evaluation Plots
│
├── Reports/
│   └── Smart_Outcome_Predictor_Theory.pdf
│
├── README.md
└── requirements.txt
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Computation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning & Preprocessing |
| XGBoost | Ensemble Learning |
| Streamlit | Interactive Web Application |
| Jupyter Notebook | Model Development |

---

### Run Streamlit Application

```bash
py -3.14 -m streamlit run App/app.py
```

The application will open in your browser.

---

## 📦 Saved Models

The trained models are stored in the `Models/` folder.

| File | Description |
|---|---|
| `xgb_classifier.pkl` | Course completion prediction model |
| `xgb_regressor.pkl` | Final score prediction model |
| `preprocessor.pkl` | Data preprocessing object |

These files allow the application to load the trained models without retraining them every time.

---

## 💡 Business Interpretation

The Smart Outcome Predictor can help identify student learning patterns and provide supportive insights.

- Students with stronger learning engagement may show different completion patterns.
- Learning activity data can help analyze academic performance.
- Course completion predictions may help identify students who could benefit from additional academic support.
- Final score estimates may provide an approximate view of student performance.

The system is intended to support analysis and educational planning—not replace teachers or human decision-making.

---

## 🔮 Future Improvements

- Hyperparameter tuning and model optimization.
- Better handling of class imbalance.
- Feature importance analysis using SHAP.
- More advanced feature engineering.
- Improved user interface and dashboard design.
- Deployment to Streamlit Cloud.
- Add historical student performance analysis.
- Improve model performance using additional relevant data.

---

## 📝 Conclusion

This project demonstrates the application of Ensemble Learning techniques to student performance prediction.

Multiple Classification and Regression algorithms were implemented, evaluated, and compared.

**XGBoost Classifier** achieved the best F1 Score for course completion prediction, while **XGBoost Regressor** achieved the best overall regression performance.

The project combines data preprocessing, Machine Learning, model evaluation, and an interactive Streamlit application into a complete predictive analytics workflow.

---

## 👩‍💻 Author

**Shivani Marakana**

Machine Learning | Data Science | Python | Power BI

---

⭐ If you find this project interesting, feel free to explore the repository.

