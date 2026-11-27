# 🏦 Risk Alert Classifier
### Intelligent Digital Banking Risk Prediction System

<p align="center">
  <strong>An End-to-End Machine Learning Project for Identifying High-Risk Banking Customers</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Classification-orange" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.9.1-F7931E?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Streamlit-1.58.0-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---
## 🎥 Project Explanation Video

Want to understand how this project works?

Watch the complete project walkthrough to explore the Machine Learning workflow, Python code, regression algorithms, model evaluation, best model selection, and Streamlit web application.

[![Project Explanation Video](https://img.shields.io/badge/▶%20Watch%20Project%20Video-video-red?style=for-the-badge&logo=video)](https://drive.google.com/file/d/1K1U5IT_KnbtF4MDpGBys-vUdFGqwbJvZ/view?usp=sharing)
---

## 📌 Project Overview

The **Risk Alert Classifier** is an end-to-end machine learning project designed to identify potentially high-risk customers in a digital banking environment.

The system analyzes customer demographics, financial information, transaction activity, and credit behavior to classify customers into two categories:

- **Low Risk (0):** Customers with relatively lower predicted financial risk.
- **High Risk (1):** Customers who may require additional risk assessment or monitoring.

The project focuses on building a reliable classification workflow, handling imbalanced data, comparing multiple machine learning approaches, and developing an interactive web application using Streamlit.

The final selected model is a **Logistic Regression classification pipeline**, integrated into a Streamlit application for real-time customer risk prediction.

## 🎯 Business Problem

Digital banking platforms process a large volume of customer transactions and financial activities. Identifying customers who may present elevated financial risk is an important part of risk monitoring.

Traditional manual assessment can be time-consuming and may not efficiently process multiple customer indicators.

This project addresses the problem by developing a machine learning-based classification system that:

- Analyzes customer financial and behavioral indicators.
- Identifies potentially high-risk customers.
- Handles class imbalance during model development.
- Evaluates classification performance using multiple metrics.
- Prioritizes minimizing False Negatives.
- Provides an interactive interface for customer-level predictions.

## 🎯 Project Objectives

1. Perform exploratory data analysis and understand customer risk patterns.
2. Identify missing values and handle them using suitable imputation techniques.
3. Prepare numerical and categorical features for machine learning.
4. Handle target class imbalance using multiple resampling techniques.
5. Train and compare classification algorithms.
6. Optimize model hyperparameters using Randomized Search and Grid Search.
7. Evaluate models using classification metrics and ROC-AUC analysis.
8. Select the final model based on business requirements.
9. Save the trained model and integrate it into a Streamlit application.

## 📂 Dataset Information

| Property | Description |
|---|---|
| Dataset Name | Risk Alert Classifier Dataset |
| Total Records | 4,600 |
| Total Columns | 19 |
| Input Features | 16 |
| Target Variable | `risk_status` |
| Problem Type | Binary Classification |
| Dataset Format | CSV |

### Target Variable

| Value | Class | Meaning |
|---|---|---|
| 0 | Low Risk | Lower predicted risk |
| 1 | High Risk | Higher predicted risk |

### Target Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Low Risk (0) | 4,043 | 87.89% |
| High Risk (1) | 557 | 12.11% |
| **Total** | **4,600** | **100%** |

The dataset contains an imbalanced target distribution, with High-Risk customers representing approximately 12.11% of the records.

### Input Features

**Customer Demographics**
- `age`
- `gender`
- `region`
- `employment_type`

**Financial Indicators**
- `annual_income_inr`
- `credit_score`
- `credit_utilization_ratio`
- `debt_balance_inr`

**Credit Behavior**
- `missed_payments_12m`
- `avg_late_payment_days`

**Transaction Activity**
- `monthly_transaction_count`
- `monthly_spend_inr`
- `cash_advance_count_6m`

**Account and Security Indicators**
- `complaints_last_6m`
- `failed_login_attempts_3m`
- `account_tenure_months`

The columns `customer_id` and `last_transaction_date` were excluded from model training.

## ⚙️ Project Workflow

The project follows a structured machine learning pipeline:

1. Dataset Loading and Initial Inspection
2. Exploratory Data Analysis (EDA)
3. Target Distribution Analysis
4. Feature and Target Separation
5. Stratified Train-Test Split
6. Missing Value Analysis
7. Numerical and Categorical Imputation
8. Feature Scaling and Encoding
9. Class Imbalance Handling
10. Classification Model Training
11. Model Performance Comparison
12. Hyperparameter Optimization
13. ROC Curve and AUC Analysis
14. Final Model Selection
15. Model Serialization
16. Streamlit Application Development

## 🧹 Data Preprocessing

Data preprocessing was performed to prepare the dataset for machine learning.

### Missing Value Handling

The following techniques were explored:

- Mean and Median Imputation
- Most Frequent Imputation
- KNN Imputation
- Multivariate Imputation using MICE

KNN Imputation was used for numerical missing values, while categorical missing values were handled using mode imputation.

### Feature Transformation

A ColumnTransformer-based preprocessing pipeline was developed.

| Feature Type | Technique |
|---|---|
| Numerical Features | StandardScaler |
| Categorical Features | OneHotEncoder |

The preprocessing pipeline was fitted on training data to avoid test-data leakage during transformation.

## ⚖️ Handling Class Imbalance

The dataset contains significantly more Low-Risk customers than High-Risk customers.

To address this imbalance, multiple techniques were evaluated:

| Technique | Purpose |
|---|---|
| Random Under-Sampling | Reduces majority-class observations |
| Random Over-Sampling | Increases minority-class observations |
| SMOTE | Generates synthetic minority-class observations |
| ADASYN | Generates adaptive synthetic minority-class observations |

### Impact of Imbalance Handling

The experiments demonstrated that resampling techniques can influence the balance between Precision, Recall, and F1-Score.

Observed High-Risk classification results:

| Technique | Recall | F1-Score | AUC-ROC |
|---|---:|---:|---:|
| Original Dataset | 1.0000 | 1.0000 | 1.0000 |
| Under-Sampling | 1.0000 | 0.9867 | 1.0000 |
| Over-Sampling | 1.0000 | 0.9911 | 1.0000 |
| SMOTE | 1.0000 | 0.9911 | 1.0000 |
| ADASYN | 1.0000 | 0.9823 | 1.0000 |

*These are the previously observed experimental test results. They should be interpreted in the context of the dataset and validation procedure.*

## 🤖 Machine Learning Models

Multiple classification algorithms were trained and compared.

### Models Evaluated

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Model Optimization

Hyperparameter tuning was performed using:

- RandomizedSearchCV
- GridSearchCV
- Stratified Cross-Validation
- Recall as an important optimization metric

The optimization process focused on improving the identification of High-Risk customers.

## 📊 Model Evaluation

Models were evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of High-Risk predictions |
| Recall | Ability to identify actual High-Risk customers |
| F1-Score | Balance between Precision and Recall |
| AUC-ROC | Ability to distinguish between risk classes |
| Confusion Matrix | Analysis of correct and incorrect predictions |

### ROC-AUC Comparison

Observed ROC-AUC results:

| Model | AUC-ROC |
|---|---:|
| Logistic Regression | 1.0000 |
| Untuned Random Forest | 0.9999 |
| Tuned Random Forest | 0.9999 |
| Tuned Decision Tree | 0.9875 |
| Untuned Decision Tree | 0.9287 |

Logistic Regression achieved the highest observed AUC-ROC score among the compared models.

## 🏆 Final Model Selection

**Selected Model: Logistic Regression**

The final model was selected based on the project's primary business requirement: minimizing False Negatives.

Observed evaluation results:

| Evaluation Metric | Result |
|---|---:|
| False Negatives | 0 |
| False Positives | 0 |
| Recall | 1.0000 |
| AUC-ROC | 1.0000 |

### Why Logistic Regression?

- Achieved zero False Negatives in the reported test evaluation.
- Achieved zero False Positives in the reported test evaluation.
- Achieved a Recall score of 1.0000.
- Achieved an AUC-ROC score of 1.0000.
- Provides class probability estimates.
- Can be integrated into a complete preprocessing and prediction pipeline.

The complete fitted preprocessing and classification pipeline was saved as a single model file.

**Important:** These exceptionally high evaluation scores should be independently validated on a separate, representative dataset before any real-world banking deployment. They do not guarantee future customer prediction performance.

## 💼 Business Interpretation

False Positives and False Negatives have different business consequences.

| Prediction Error | Business Meaning | Potential Impact |
|---|---|---|
| False Positive | A Low-Risk customer is classified as High Risk | Unnecessary investigation, additional verification, and customer inconvenience |
| False Negative | A High-Risk customer is classified as Low Risk | Potential risk exposure and missed monitoring opportunities |

For this project, minimizing False Negatives was treated as a major model-selection priority because missing a potentially high-risk customer can have important business consequences.

However, actual banking decisions should also consider customer fairness, regulatory requirements, human review, and operational costs.

## 🌐 Streamlit Web Application

The trained model was integrated into an interactive web application using Streamlit.

### Application Features

- Professional dark-themed banking dashboard
- Customer demographic input fields
- Financial information input fields
- Credit behavior and transaction indicators
- Dropdowns for categorical features
- Numerical input validation
- Real-time risk prediction
- Low-Risk and High-Risk classification
- Prediction probability visualization
- Reset Application functionality

### Prediction Testing

The saved model was tested using actual records from the test dataset.

**Low-Risk Customer Test**

| Result | Value |
|---|---:|
| Actual Class | Low Risk (0) |
| Predicted Class | Low Risk (0) |
| Low-Risk Probability | 93.16% |
| High-Risk Probability | 6.84% |

**High-Risk Customer Test**

| Result | Value |
|---|---:|
| Actual Class | High Risk (1) |
| Predicted Class | High Risk (1) |
| Low-Risk Probability | 0.10% |
| High-Risk Probability | 99.90% |

Both example customer records were classified correctly during application testing.

## 🖥️ Application Preview

Add your actual Streamlit screenshots to the repository and display them below.

```text
Outputs/
├── app_low_risk.png
└── app_high_risk.png
```

### Low-Risk Prediction

![Low Risk Prediction](Outputs/app_low_risk.png)

### High-Risk Prediction

![High Risk Prediction](Outputs/app_high_risk.png)

### Evaluation Visualizations

![ROC Curve](Outputs/roc_curve_comparison.png)

![Confusion Matrices](Outputs/confusion_matrices.png)

## 🛠️ Technology Stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing and machine learning |
| Imbalanced-learn | Class imbalance techniques |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Jupyter Notebook | Model development and experimentation |

## 📁 Project Structure

```text
Risk_Alert_Classifier/
│
├── Dataset/
│   └── Risk_Alert_Classifier_Dataset.csv
│
├── Notebook/
│   └── Risk_Alert_Classifier.ipynb
│
├── Model/
│   └── final_risk_classifier.pkl
│
├── Streamlit_App/
│   ├── app.py
│   └── requirements.txt
│
├── Outputs/
│   ├── model_comparison.csv
│   ├── classification_reports.csv
│   ├── confusion_matrices.png
│   ├── roc_curve_comparison.png
│   ├── final_evaluation_summary.txt
│
└── README.md
```

### Run the Streamlit Application

```bash
py -m streamlit run Streamlit_App/app.py
```

## 📦 Saved Model

The final trained model is stored at:

```text
Model/final_risk_classifier.pkl
```

The saved artifact contains the complete fitted machine learning pipeline:

- Numerical preprocessing
- Categorical preprocessing
- Logistic Regression classifier

This allows the application to accept raw customer input and perform preprocessing and prediction through the same fitted pipeline.

## 🔮 Future Improvements

Potential future enhancements include:

- Validation on larger and independent real-world datasets.
- Explainable AI using SHAP or feature importance analysis.
- Model monitoring and data drift detection.
- Automated model retraining.
- Customer risk trend dashboards.
- Threshold optimization based on business costs.
- API-based integration with banking systems.
- Deployment to a cloud hosting platform.
- Fairness and bias evaluation across customer groups.

## ⚠️ Disclaimer

This project is developed for educational, portfolio, and machine learning demonstration purposes.

The predictions are model-generated risk estimates, not confirmed financial outcomes. The application should not be used as the sole basis for credit decisions, customer restrictions, or other high-impact financial actions.

Real-world deployment requires independent validation, regulatory compliance, privacy protection, fairness assessment, and appropriate human oversight.

## 👩‍💻 Author

**Shivani Marakana**

Aspiring Data Analyst | Machine Learning & Data Science Enthusiast

### Areas of Interest

- Data Analytics
- Python Programming
- Machine Learning
- SQL and MySQL
- Power BI
- Business Case Studies

---

<p align="center">
  <strong>Built with Python, Machine Learning and Streamlit.</strong>
  <br/>
  <em>Turning customer data into actionable risk insights.</em>
</p>