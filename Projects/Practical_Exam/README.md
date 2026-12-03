# 🏡 House Price Prediction

### Advanced Supervised Learning | Regression | XGBoost | Streamlit

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Supervised-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Model-XGBoost-EC6B23?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Deployment-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-2EA44F?style=for-the-badge" />
</p>

<p align="center">
&#x20; \<b>Turning housing data into smarter property price predictions.\</b>
&#x20; \<br>
&#x20; An end-to-end Machine Learning regression project that analyzes residential property characteristics, develops predictive models, and deploys the final XGBoost model through an interactive Streamlit application.
</p>

------
## 🎥 Project Explanation Video

Want to understand how this project works?

Watch the complete project walkthrough to explore the Machine Learning workflow, Python code, regression algorithms, model evaluation, best model selection, and Streamlit web application.

[![Project Explanation Video](https://img.shields.io/badge/▶%20Watch%20Project%20Video-video-red?style=for-the-badge&logo=video)](https://drive.google.com/drive/folders/1cwul0q_u1CnVJfmPfpe3zEivID2rZYDy?usp=sharing)
---


## ✦ Project Overview

House Price Prediction is an end-to-end Supervised Machine Learning project built to estimate residential property prices using housing characteristics.

The project covers the complete Machine Learning workflow, including data exploration, preprocessing, feature engineering, model development, hyperparameter tuning, evaluation, model serialization, and web application deployment.

The final XGBoost model is integrated into a Streamlit application where users can enter property details and receive an estimated house price.

### Project Snapshot

| Category              | Details                     |
| :-------------------- | :-------------------------- |
| Problem Type          | Supervised Machine Learning |
| Learning Task         | Regression                  |
| Dataset               | Kaggle – House Prices       |
| Original Dataset Size | 1,460 records               |
| Original Columns      | 81                          |
| Model Input Features  | 84                          |
| Best Algorithm        | XGBoost Regressor           |
| Deployment            | Streamlit Web Application   |
| Model Storage         | Joblib (`.pkl`)             |
| Evaluation Metrics    | RMSE, MAE, R²               |
| Final Test R²         | **0.9298**                  |

**Main Objective:** Build a reliable regression model that estimates residential property prices and make the trained model accessible through an interactive web interface.

---

## 🌐 Streamlit Web Application

The trained XGBoost model is deployed through a Streamlit application.

Users can enter house characteristics through an interactive prediction form and generate an estimated property price.

### Application Features

- Interactive house details input form.
- Categorical dropdowns and numerical input fields.
- Automatic calculation of engineered features.
- Integration with the saved XGBoost model.
- Real-time prediction through the trained pipeline.
- Estimated house price displayed in Indian Rupees (₹).
- Indian numbering format for prices, including Lakhs and Crores.
- Dark navy and blue user interface.
- Project performance information in the sidebar.

### Currency Conversion

The original Kaggle dataset contains house prices in USD.

For Indian Rupee display, the application converts the model prediction using a configurable USD-to-INR exchange rate.

```python

# Example USD to INR conversion rate
USD_TO_INR = 89.5  # Example rate only; update when required

prediction_usd = model.predict(input_df)[0]
prediction_inr = prediction_usd * USD_TO_INR


**Note:** ₹89.50 is an example conversion rate used in the application, not a live exchange rate. Update the value when required. The model itself is trained on the original dataset prices; currency conversion is applied only after prediction.

### Example Prediction Display

```text
Estimated House Price (INR)

₹1,51,00,000

Approximately 1.51 Crore
```

*Illustrative example only.*

---

## 📊 Model Performance

Five regression algorithms were evaluated to identify the strongest-performing model.

### Final Model — XGBoost Regressor


<p align="center">
  <img src="https://img.shields.io/badge/R²%20Score-92.98%25-16A34A?style=for-the-badge" />
  <img src="https://img.shields.io/badge/RMSE-19%2C692.56-2563EB?style=for-the-badge" />
  <img src="https://img.shields.io/badge/MAE-14%2C332.06-7C3AED?style=for-the-badge" />
</p>


| Metric         | Test Result |
| :------------- | ----------: |
| RMSE           |   19,692.56 |
| MAE            |   14,332.06 |
| R² Score       |      0.9298 |
| 5-Fold CV RMSE |   23,633.95 |
| Training Time  |    0.48 sec |

### Algorithm Benchmark

| Model             |        RMSE ↓ |         MAE ↓ |       R² ↑ |
| :---------------- | ------------: | ------------: | ---------: |
| 🥇 **XGBoost**    | **19,692.56** | **14,332.06** | **0.9298** |
| Lasso Regression  |     19,876.44 |     14,575.29 |     0.9285 |
| Ridge Regression  |     20,378.43 |     14,619.38 |     0.9248 |
| Random Forest     |     23,034.57 |     16,263.33 |     0.9039 |
| Linear Regression |     23,355.17 |     16,032.75 |     0.9013 |

### Why XGBoost?

- Achieved the lowest test RMSE.
- Achieved the lowest test MAE.
- Achieved the highest test R² score.
- Captured complex relationships between property characteristics and sale prices.
- Delivered the strongest overall test performance among the evaluated algorithms.

*Note: The tuned XGBoost model did not outperform the original configuration, so the original XGBoost model was retained as the final model.*

---

## 🧠 What Drives House Prices?

Feature importance analysis helps identify which features contributed most to the XGBoost model's predictions.

### Top 5 Predictive Features

| Rank | Feature       | Importance |
| :--: | :------------ | ---------: |
|  01  | OverallQual   |     24.98% |
|  02  | TotalSF       |     12.76% |
|  03  | CentralAir_Y  |      4.94% |
|  04  | GarageCond_TA |      3.77% |
|  05  | CentralAir_N  |      3.62% |

### Business Perspective

**01 — Overall Quality**

The strongest predictive feature. Construction materials, finishing, and overall property quality are important factors in estimating property value.

**02 — Total Living Area**

The combined basement, first-floor, and second-floor area provides useful information about property size and potential market value.

**03 — Central Air Conditioning**

The presence or absence of central air conditioning helps the model distinguish between different property characteristics.

> Feature importance describes predictive contribution, not causation. It does not independently establish whether a feature increases or decreases the sale price.

---

## ⚙️ Machine Learning Workflow

The project follows a structured end-to-end Machine Learning pipeline.

```text
              RAW HOUSING DATA
                     |
                     ▼
          EXPLORATORY DATA ANALYSIS
                     |
                     ▼
         DATA CLEANING & PREPROCESSING
                     |
          ┌──────────┴──────────┐
          ▼                     ▼
    Missing Values        Outlier Treatment
          └──────────┬──────────┘
                     |
                     ▼
             FEATURE ENGINEERING
                     |
                     ▼
            ENCODING & SCALING
                     |
                     ▼
              TRAIN / TEST SPLIT
                     |
                     ▼
             MODEL DEVELOPMENT
                     |
        ┌────────────┼────────────┐
        ▼            ▼            ▼
      Linear       Ridge        Lasso
        └────────────┼────────────┘
                     |
                Random Forest
                     |
                  XGBoost
                     |
                     ▼
              MODEL EVALUATION
                     |
                     ▼
               MODEL SELECTION
                     |
                     ▼
               FINAL PIPELINE
                     |
                     ▼
             MODEL SERIALIZATION
                     |
                     ▼
              STREAMLIT APP
                     |
                     ▼
             HOUSE PRICE PREDICTION
                     |
                     ▼
              USD TO INR DISPLAY
```

---

## 🔬 Technical Implementation

### 01. Exploratory Data Analysis

- Statistical summaries and data inspection.
- Missing value distribution analysis.
- Univariate and bivariate analysis.
- Correlation heatmap.
- Numerical feature distributions.
- Scatter plots and boxplots.
- Identification of unusual property observations.

### 02. Data Preprocessing

- Numerical missing value imputation.
- Categorical missing value imputation.
- Outlier identification and treatment.
- Ordinal and nominal categorical encoding.
- Standardization of numerical features.
- Log transformation of the target variable.
- Train-test separation to support reliable evaluation.

### 03. Feature Engineering

Five meaningful features were created from existing columns.

| Engineered Feature | Calculation / Logic               |
| :----------------- | :-------------------------------- |
| `TotalSF`          | TotalBsmtSF + 1stFlrSF + 2ndFlrSF |
| `HouseAge`         | YrSold − YearBuilt                |
| `RemodAge`         | YrSold − YearRemodAdd             |
| `HasGarage`        | Garage availability indicator     |
| `HasPool`          | Pool availability indicator       |

The final model receives 84 input features, including these five engineered features.

### 04. Model Development

Implemented and compared:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Random Forest Regressor
- XGBoost Regressor

Additional experiments:

- 5-Fold Cross-Validation.
- RandomizedSearchCV.
- Hyperparameter optimization.
- Actual vs Predicted analysis.
- Residual analysis.
- Feature importance analysis.

### 05. Model Persistence

The final preprocessing and prediction pipeline was combined using `Pipeline` and `TransformedTargetRegressor`.

The complete trained model was serialized using Joblib.

Saved model:

```text
Model/house_price_model.pkl
```

The saved pipeline performs the required preprocessing and prediction when compatible input features are provided.

### 06. Streamlit Deployment

The saved model is loaded into a Streamlit application using Joblib.

The application:

1. Loads the trained model and dataset.
2. Collects house details from users.
3. Calculates engineered features automatically.
4. Arranges input columns in the training order.
5. Generates predictions using XGBoost.
6. Converts the predicted USD value into INR.
7. Displays the estimated price using Indian number formatting.

---

## 🗂️ Repository Architecture

```text
house-price-regression-supervised-learning/
│
├── 📁 Dataset/
│   └── train.csv
│
├── 📁 Model/
│   └── house_price_model.pkl
│
├── 📁 Notebook/
│   └── HousePrice_SupervisedLearning.ipynb
│   ├── 📄 summary_report.md   
│
├── 📁 Images/
│   ├── 01_Correlation_Heatmap.png
│   ├── 02_SalePrice_Distribution.png
│   ├── 03_Top_Feature_Correlation.png
│   ├── 04_Model_RMSE_Comparison.png
│   ├── 05_Actual_vs_Predicted.png
│   └── 06_Feature_Importance.png
│
├── 📁 Documentation/
│   └── House_Price_Prediction_Theory.pdf
│
├── 📄 app.py
├── 📄 requirements.txt
└── 📄 README.md
```

| Directory / File    | Purpose                                      |
| :------------------ | :------------------------------------------- |
| `Dataset/`          | Original housing dataset                     |
| `Notebook/`         | Complete analysis and model development      |
| `Model/`            | Serialized final ML pipeline                 |
| `Outputs/`           | EDA, evaluation and feature importance plots |
| `Theory/`    | Project theory and learning documentation    |
| `app.py`            | Streamlit prediction application             |
| `requirements.txt`  | Project dependencies                         |
| `summary_report.md` | Business and technical summary               |
| `README.md`         | Project documentation                        |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- VS Code or Jupyter Notebook
- Git
- Basic knowledge of Python and Machine Learning


### Run the Streamlit Application

```bash
py -m streamlit run app.py
```

---

## 💻 Using the Saved Model

The trained model can also be loaded directly using Joblib.

```python
import joblib

# Load trained pipeline
model = joblib.load("Model/house_price_model.pkl")

# Generate predictions
predictions = model.predict(X_test)

print("Predicted House Prices:")
print(predictions)
```

**Important:** `X_test` must contain the same 84 input features, in a compatible format, that were used during model training. The saved pipeline handles the fitted preprocessing and target inverse transformation automatically.

---

## 📦 Dependencies

The project uses the following Python libraries:

```text
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
xgboost
joblib
jupyter
ipykernel
streamlit
```

---

## 🔮 Future Roadmap

| Area              | Planned Improvement                                      |
| :---------------- | :------------------------------------------------------- |
| Dataset           | Add more recent and geographically diverse property data |
| Optimization      | Explore Bayesian Optimization                            |
| Ensemble Learning | Experiment with Stacking and Blending                    |
| Explainability    | Integrate SHAP analysis                                  |
| Currency          | Use a live USD-to-INR exchange rate                      |
| Deployment        | Deploy the Streamlit application online                  |
| Monitoring        | Track prediction errors and market changes               |
| Production        | Establish a model retraining workflow                    |

---

## 📚 Documentation & Dataset

For additional methodology, detailed evaluation results, business interpretation, and recommendations:

[**View Project Summary Report →**](../Practical%20Exam/Notebook/summary_report.md)

[**Kaggle Dataset – House Prices: Advanced Regression Techniques**](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

---

## 👩‍💻 Author

### Shivani Marakana

**Aspiring Data Analyst | Machine Learning Enthusiast**

Interested in transforming raw data into meaningful insights and building practical Machine Learning solutions.

**Technical Skills**

`Python` · `SQL` · `Excel` · `Power BI` · `Pandas` · `Scikit-learn` · `XGBoost` · `Machine Learning` · `Streamlit`

---

\<p align="center">
&#x20; \<b>Built with Python, Machine Learning & curiosity.\</b>
&#x20; \<br>
&#x20; ⭐ If you find this project interesting, consider giving it a star!
\</p>
