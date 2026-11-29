# 📩 Message Intelligence System
### Machine Learning Based Spam Message Detection

A machine learning project that identifies messages as **Legitimate or Spam** using engineered message features and multiple classification algorithms.

The system implements K-Nearest Neighbors (KNN), Support Vector Machine (SVM), and Gaussian Naive Bayes to classify messages, compare model performance, and demonstrate probability-based predictions through an interactive Streamlit application.

------
## 🎥 Project Explanation Video

Want to understand how this project works?

Watch the complete project walkthrough to explore the Machine Learning workflow, Python code, regression algorithms, model evaluation, best model selection, and Streamlit web application.

[![Project Explanation Video](https://img.shields.io/badge/▶%20Watch%20Project%20Video-video-red?style=for-the-badge&logo=video)](https://drive.google.com/drive/folders/1Hng1caUOmEbfSoZbjV87nwRS1NPhX0Al?usp=sharing)
---


## 📌 Project Overview

The Message Intelligence System is designed to analyze message-related numerical features and classify messages into two categories:

- **Legitimate (0):** Genuine and normal messages.
- **Spam (1):** Unwanted or suspicious messages.

The project follows a complete machine learning workflow, including data exploration, preprocessing, feature selection, model training, probability analysis, model evaluation, and interactive deployment.

## 🎯 Project Objectives

- Analyze message-related features for spam detection.
- Perform data preprocessing and missing-value treatment.
- Implement multiple classification algorithms.
- Understand probability calculations using Bayes' Theorem.
- Compare classification models using evaluation metrics.
- Develop an interactive Streamlit application.
- Evaluate the practical considerations of deploying spam detection models.

## 📂 Dataset Information

**Dataset:** `Message_Intelligence_Dataset_5200.xlsx`

| Dataset Information | Details |
|---|---|
| Total Records | 5,200 |
| Total Columns | 16 |
| Input Features | 12 |
| Target Variable | `spam_label` |
| Classification Type | Binary Classification |
| Missing Values | 381 in input features |
| Duplicate Records | 0 |

### Target Variable

| Value | Class |
|---|---|
| 0 | Legitimate |
| 1 | Spam |

### Input Features

| Feature | Description |
|---|---|
| `message_length` | Total message length |
| `word_count` | Number of words |
| `num_urls` | Number of URLs |
| `num_digits` | Number of digits |
| `num_special_chars` | Number of special characters |
| `spam_keyword_score` | Spam-related keyword score |
| `legit_keyword_score` | Legitimate keyword score |
| `sender_activity_score` | Sender activity score |
| `sender_account_age_days` | Sender account age |
| `messages_sent_last_24h` | Messages sent in the last 24 hours |
| `hour_of_day` | Message hour |
| `day_of_week` | Day of the week |

## ⚙️ Technologies Used

- **Programming Language:** Python
- **Development Environment:** VS Code, Jupyter Notebook
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Data Visualization:** Matplotlib
- **Model Serialization:** Joblib
- **Web Application:** Streamlit

## 🤖 Machine Learning Algorithms

Four classification models were implemented and evaluated.

### 1. K-Nearest Neighbors (KNN)

- Distance-based classification algorithm.
- Tested different K values.
- Compared Euclidean, Manhattan, and Minkowski distance metrics.
- Analyzed misclassified messages.

### 2. Support Vector Machine (SVM)

Two kernel configurations were implemented:

- **Linear SVM:** Uses a linear decision boundary.
- **RBF SVM:** Handles non-linear decision boundaries.

Support vector analysis was also performed for Linear SVM.

### 3. Gaussian Naive Bayes

- Implemented Gaussian Naive Bayes classification.
- Calculated conditional probability densities.
- Applied Bayes' Theorem manually.
- Compared theoretical posterior probabilities with model-generated probabilities.

## 🔬 Project Workflow

1. Dataset loading and exploration.
2. Feature selection and target identification.
3. Missing-value analysis and preprocessing.
4. Train-test split with stratification.
5. Feature imputation and standardization.
6. KNN model implementation and optimization.
7. SVM Linear and RBF implementation.
8. Support vector analysis.
9. Gaussian Naive Bayes implementation.
10. Conditional probability calculations.
11. Manual application of Bayes' Theorem.
12. Model probability comparison.
13. Classification metrics evaluation.
14. Model comparison and final recommendations.
15. Model serialization using Joblib.
16. Interactive Streamlit application development.

## 📊 Model Evaluation

The models were evaluated using four classification metrics:

- Accuracy
- Precision
- Recall
- F1 Score

### Model Performance Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| KNN | 100% | 100% | 100% | 100% |
| SVM Linear | 100% | 100% | 100% | 100% |
| SVM RBF | 100% | 100% | 100% | 100% |
| Naive Bayes | 100% | 100% | 100% | 100% |

**Observation:** All four models achieved identical performance on the current testing dataset. No single classifier outperformed the others.

### Evaluation Visualizations

**Model Performance Comparison**

![Model Comparison](Outputs/model_comparison.png)

**Confusion Matrices**

![Confusion Matrices](Outputs/confusion_matrices.png)

**Evaluation Metrics:** `Outputs/model_evaluation_metrics.csv`

> **Validation Note:** The 100% test scores are unusually high. Potential data leakage, feature-target relationships, and dataset separability should be investigated. Independent validation on newly collected messages is necessary before making real-world performance claims.

## 🌐 Streamlit Application

An interactive Streamlit application was developed to demonstrate message classification using the saved machine learning models.

### Application Features

- Select between KNN, SVM Linear, SVM RBF, and Naive Bayes.
- Enter the 12 numerical message features.
- Generate Legitimate or Spam predictions.
- Display class probabilities for models supporting `predict_proba()`.
- Use saved preprocessing objects for consistent input transformation.

### Run the Application

Run the application from the project root directory:

```bash
py -m streamlit run "Streamlit App/app.py"
```


**Note:** The current application accepts engineered numerical features rather than automatically analyzing raw message text. SVM models were trained without probability estimation, so their probability scores are not displayed.

## 📁 Project Structure

```text
Project 4/
│
├── Dataset/
│   └── Message_Intelligence_Dataset_5200.xlsx
│
├── Models/
│   ├── feature_columns.pkl
│   ├── imputer.pkl
│   ├── scaler.pkl
│   ├── knn_model.pkl
│   ├── svm_linear_model.pkl
│   ├── svm_rbf_model.pkl
│   └── naive_bayes_model.pkl
│
├── Notebook/
│   └── Message_Intelligence_System.ipynb
│
├── Outputs/
│   ├── confusion_matrices.png
│   ├── model_comparison.png
│   └── model_evaluation_metrics.csv
│
├── Streamlit App/
│   └── app.py
│
├── Theory/
│   └── Message_Intelligence_Theory.pdf
│
└── README.md
```

## 💼 Business Recommendations

For potential real-world use:

- Use Naive Bayes as a lightweight probability-based baseline.
- Evaluate Linear SVM as an alternative classification model.
- Consider RBF SVM when non-linear patterns provide measurable improvements.
- Monitor false positives and false negatives.
- Periodically evaluate and retrain models using updated message data.
- Validate model performance using independent datasets before deployment.

## 🏁 Final Conclusion

The Message Intelligence System demonstrates the practical implementation of multiple machine learning classification algorithms for spam message detection.

The project covers the complete machine learning workflow, from data preprocessing and model development to probability analysis, performance evaluation, and interactive application development.

All four classifiers achieved 100% Accuracy, Precision, Recall, and F1 Score on the current testing dataset.

This project strengthened practical understanding of classification algorithms, feature engineering, probability-based learning, model evaluation, and machine learning deployment using Streamlit.

---

**Project:** Message Intelligence System  
**Domain:** Machine Learning | Data Science | Classification  
**Application:** Spam Message Detection