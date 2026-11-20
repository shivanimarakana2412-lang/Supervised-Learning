# 🏡 Robust Regression Engine — House Price Prediction

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&height=230&color=0:0F172A,50:1D4ED8,100:06B6D4&text=HOUSE%20PRICE%20PREDICTION&fontSize=34&fontColor=FFFFFF&fontAlignY=40&desc=Regression%20Modeling%20%7C%20Optimization%20%7C%20Evaluation&descAlignY=62&descSize=15" width="100%" alt="House Price Prediction Banner"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3B82F6?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook"/>
</p>

<p align="center">
  <b>An end-to-end regression project focused on predicting house prices through data analysis, feature scaling, regularization, cross-validation, hyperparameter tuning, and comparative model evaluation.</b>
</p>

---
## 🎥 Project Explanation Video

Want to understand how this project works?

Watch the complete project walkthrough to explore the Machine Learning workflow, Python code, regression algorithms, model evaluation, best model selection, and Streamlit web application.

[![Project Explanation Video](https://img.shields.io/badge/▶%20Watch%20Project%20Video-YouTube-red?style=for-the-badge&logo=video)](https://drive.google.com/file/d/1Kfx7O6vz_SkJ1zOiS6M-R3y5Nf_Aiymz/view?usp=drive_link)

## 📌 Video Covers
- Project Introduction and Structure
- Data Loading and Exploratory Data Analysis
- Feature Selection and Data Preprocessing
- Regression Algorithms
- Model Evaluation and Cross Validation
- Hyperparameter Tuning
- Final Model Performance
- Model Saving and Streamlit Deployment

## 📌 Project Overview

**Robust Regression Engine** is a Machine Learning project designed to estimate house prices from property characteristics.

The project explores multiple regression algorithms, compares their predictive performance, investigates overfitting and underfitting, and selects a suitable model using evaluation metrics.

Instead of relying on a single algorithm, this project follows a systematic modeling workflow to understand how different regression techniques behave on the same prediction problem.

### 🎯 Project Objectives

- Understand the dataset and prepare features for Machine Learning.
- Explore relationships between property characteristics and house prices.
- Implement and compare linear and non-linear regression models.
- Apply feature scaling where required.
- Study regularization and its impact on model complexity.
- Evaluate model stability using cross-validation.
- Tune model hyperparameters using Grid Search.
- Compare training and testing performance to identify overfitting.
- Select the best-performing model based on the reported test results.
- Prepare evaluation visualizations and a foundation for deployment.

---

## 📊 Project at a Glance

| Component | Details |
|---|---|
| Project Type | Supervised Machine Learning |
| Problem Type | Regression |
| Prediction Target | `house_price_inr` |
| Input Data | Property characteristics |
| Main Language | Python |
| Development Environment | VS Code and Jupyter Notebook |
| Algorithms | Linear Regression, Ridge, Lasso, Polynomial Regression, Decision Tree, Random Forest, SVR |
| Evaluation | MAE, MSE, RMSE, R² |
| Model Selection | Test performance and cross-validation |
| Best Model in Reported Run | Tuned RBF SVR |
| Best Reported Test R² | 0.9371 |

---

## 🗂️ Dataset Description

The project uses a house-price dataset containing property-related information. The selected input features represent property size, room configuration, location quality, age, accessibility, and surrounding conditions.

### Feature Overview

| Feature | Description |
|---|---|
| `property_id` | Unique property identifier |
| `sale_date` | Date associated with the property sale |
| `area_sqft` | Property area in square feet |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `location_score` | Numerical representation of location quality |
| `property_age` | Age of the property |
| `distance_city_km` | Distance from the city |
| `near_school` | Indicator for proximity to a school |
| `near_metro` | Indicator for proximity to a metro station |
| `crime_rate_index` | Numerical indicator of the surrounding crime rate |
| `house_price_inr` | Target variable representing house price in INR |

**Target variable:** `house_price_inr`

The objective is to learn a relationship between the input features and the target variable, then use that relationship to estimate prices for unseen properties.

> Note: `property_id` is an identifier rather than a meaningful predictive feature. The final feature set should exclude identifiers and any columns that would not be available at prediction time. `sale_date` also requires appropriate handling depending on the modeling objective.

---

## ⚙️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data loading, inspection, and manipulation |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization and evaluation plots |
| Scikit-learn | Model training, preprocessing, validation, and metrics |
| Jupyter Notebook | Interactive experimentation and documentation |
| VS Code | Development environment |
| Streamlit | Optional deployment interface for interactive predictions |

---

## 🔄 End-to-End Machine Learning Workflow

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&height=65&color=0F172A&text=DATA%20%E2%86%92%20PREPROCESSING%20%E2%86%92%20TRAINING%20%E2%86%92%20EVALUATION&fontColor=FFFFFF&fontSize=16" width="100%" alt="Machine Learning workflow"/>
</p>

### 1. Data Loading and Understanding

The dataset was loaded into a Pandas DataFrame and inspected to understand its structure.

The initial analysis focused on:

- Dataset shape and column names.
- Data types and numerical summaries.
- Missing values and duplicate records.
- Feature distributions and target-variable behavior.
- Relationships between input variables and house prices.

**Why this step matters:** Understanding the dataset helps identify data-quality issues before model training begins.

### 2. Exploratory Data Analysis (EDA)

Exploratory analysis was used to investigate how property characteristics relate to house prices.

The analysis included correlation comparisons and visual inspection of numerical relationships.

A correlation heatmap helps identify positive and negative linear associations between numerical variables. Correlation can guide feature investigation, but it does not establish causation.

### 3. Feature Selection and Data Splitting

The target variable was separated from the input features.

- **X:** selected property-related input features.
- **y:** `house_price_inr`.

The data was split into training and testing subsets.

The training data was used to fit the models, while the test data was reserved for evaluating predictions on unseen observations.

**Important:** Hyperparameter tuning should be performed using training data and cross-validation. The final test set should not be used to choose model parameters.

### 4. Feature Scaling

Feature scaling was used where required to put numerical features on comparable scales.

Standardization follows the formula:

`z = (x - mean) / standard deviation`

Scaling is especially important for Support Vector Regression because feature magnitudes affect its distance calculations.

Ridge and Lasso were trained using scaled features in the reported workflow. Tree-based models were trained using the original feature values because Decision Trees and Random Forest generally do not require scaling.

### 5. Regression Model Development

Multiple regression algorithms were trained to compare different modeling approaches.

The models included:

- Simple Linear Regression
- Multiple Linear Regression
- Polynomial Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regression
- Controlled Decision Tree Regression
- Random Forest Regression
- Linear Support Vector Regression
- RBF Support Vector Regression

The objective was to understand which approaches produced the best predictive performance and which showed signs of overfitting or underfitting.

### 6. Regularization

Ridge and Lasso Regression were used to investigate regularization.

**Ridge Regression — L2 penalty**

Ridge penalizes large coefficient values, which can help reduce model complexity.

**Lasso Regression — L1 penalty**

Lasso penalizes the absolute coefficient values and can shrink some coefficients to zero.

The regularization parameter `alpha` controls the strength of the penalty. Cross-validated alpha selection helps identify a suitable balance between model fit and complexity.

### 7. Cross-Validation

Different validation strategies were investigated to assess model stability.

| Strategy | Purpose |
|---|---|
| K-Fold Cross-Validation | Evaluates performance across multiple folds |
| Stratified K-Fold with Binned Target | Attempts to balance target-price ranges across folds |
| Leave-One-Out Cross-Validation (LOOCV) | Uses one observation as the validation sample in each fold |
| Time Series Split | Trains on earlier observations and validates on later observations |

Cross-validation provides additional information about model stability beyond a single train-test split.

For regression, Stratified K-Fold is not directly designed for continuous targets. Binning the target into ranges provides an approximation of stratification. LOOCV also requires care because R² is undefined when each validation fold contains only one observation.

### 8. Tree-Based Modeling

Decision Tree and Random Forest models were compared.

An unrestricted Decision Tree can fit the training data extremely closely, but this may reduce its ability to generalize.

Tree complexity was controlled using parameters such as:

- `max_depth`
- `min_samples_split`
- `min_samples_leaf`

Random Forest combines predictions from multiple trees, which often improves stability compared with a single unrestricted tree.

### 9. Support Vector Regression and Hyperparameter Tuning

Linear SVR and RBF SVR were evaluated.

RBF SVR can model non-linear relationships by using the Radial Basis Function kernel.

Hyperparameter tuning was performed using Grid Search with cross-validation.

The parameters investigated included:

| Parameter | Role |
|---|---|
| `C` | Controls the penalty for errors outside the SVR margin |
| `epsilon` | Defines the error tolerance around the prediction function |
| `gamma` | Controls the influence range of observations for the RBF kernel |
| `kernel` | Specifies the linear or non-linear kernel |

The best configuration was selected using a cross-validation scoring criterion based on RMSE.

### 10. Final Model Evaluation

The models were compared using training and test predictions.

The evaluation included:

- Training RMSE.
- Test MSE.
- Test MAE.
- Test RMSE.
- Test R² score.

Comparing training and test errors helped identify models that may be overfitting or underfitting.

---

## 📐 Evaluation Metrics

### Mean Absolute Error (MAE)

MAE calculates the average absolute difference between actual and predicted prices.

`MAE = mean(|actual - predicted|)`

Lower MAE indicates a smaller average absolute prediction error.

### Mean Squared Error (MSE)

MSE calculates the average squared prediction error.

`MSE = mean((actual - predicted)²)`

Large prediction errors receive a greater penalty because errors are squared.

### Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

`RMSE = sqrt(MSE)`

RMSE is expressed in the same units as the target variable. For this project, it represents an error scale in INR.

### R² Score

R² measures predictive performance relative to a baseline that predicts the mean target value.

`R² = 1 - (Residual Sum of Squares / Total Sum of Squares)`

An R² score of 1 indicates a perfect fit. A score of 0 corresponds to the mean-prediction baseline, and a negative score indicates worse performance than that baseline.

---

## 🏆 Model Comparison and Results

The following table summarizes the reported evaluation run.

| Model | Test RMSE (approx.) | Test MAE (approx.) | Test R² |
|---|---:|---:|---:|
| **Tuned RBF SVR** | **2.25 million** | **1.65 million** | **0.9371** |
| Random Forest | 2.41 million | 1.78 million | 0.9279 |
| Lasso Regression | 2.56 million | 1.96 million | 0.9187 |
| Ridge Regression | 2.56 million | 1.96 million | 0.9187 |
| Controlled Decision Tree | 2.79 million | 2.05 million | 0.9033 |
| Decision Tree | 3.38 million | 2.48 million | 0.8582 |
| Linear SVR | 8.98 million | 6.99 million | -0.0019 |

*Values are rounded from the reported test results. Actual results may vary if the dataset, split, or model configuration changes.*

### 📊 Model Comparison Plot

This plot compares the test RMSE of the evaluated models. Lower RMSE indicates smaller prediction errors on the same test set.

![Model Comparison](./Outputs/model_comparison.png)

### 🎯 Actual vs. Predicted Plot

This plot compares actual house prices with prices predicted by the selected Tuned RBF SVR model.

Points closer to the diagonal reference line indicate more accurate predictions.

![Actual vs Predicted](./Outputs/actual_vs_predicted.png)

---

## 🔍 Key Findings

### 1. Tuned RBF SVR Performed Best

Tuned RBF SVR achieved the lowest reported test RMSE of approximately 2.25 million INR and the highest test R² of approximately 0.9371.

It was the preferred model based on the current test comparison.

### 2. Random Forest Was a Strong Alternative

Random Forest achieved a test R² of approximately 0.9279. Its performance shows that tree ensembles can capture useful non-linear patterns in property data.

### 3. Ridge and Lasso Produced Similar Results

Both regularized linear models achieved test R² scores close to 0.9187.

They provided useful linear baselines, although their reported test performance was below that of Tuned RBF SVR and Random Forest.

### 4. The Unrestricted Decision Tree Overfit

The unrestricted Decision Tree achieved zero training RMSE but a much higher test RMSE.

This gap indicates that the model fitted the training data extremely closely without achieving equally strong performance on unseen observations.

### 5. Linear SVR Performed Poorly

Linear SVR achieved a negative test R² in the reported run.

This suggests that its predictions performed worse than the test-set mean baseline. Its suitability, preprocessing, and hyperparameters should be investigated further.

---

## 🧠 Final Model Selection

**Selected model: Tuned RBF SVR**

The selection was based on three reported test metrics:

- Lowest test RMSE: approximately 2.25 million INR.
- Lowest test MAE: approximately 1.65 million INR.
- Highest test R²: approximately 0.9371.

Random Forest is a strong alternative, particularly when inference speed, operational simplicity, and feature-importance analysis are important considerations.

The selected model should still be validated on genuinely unseen data before deployment. A strong score on one test split does not guarantee identical performance on future house sales.

---

## 💼 Business Interpretation

The model can estimate house prices using property characteristics such as area, bedrooms, bathrooms, location score, property age, distance from the city, and nearby facilities.

Potential applications include:

- Preliminary property valuation.
- Comparing similar properties.
- Supporting initial investment screening.
- Exploring the relationship between property characteristics and prices.
- Providing a starting estimate for further human review.

For example, a property platform could allow a user to enter property details and receive an estimated price from the trained model.

**Important limitation:** The predicted price is an estimate, not a guaranteed market value or professional appraisal. Accuracy depends on the quality, representativeness, and freshness of the data.

---


## 🌐 Streamlit Web Application

The trained Tuned RBF SVR model is integrated into an interactive web application using **Streamlit**.

The application allows users to enter property details and receive an estimated house price in Indian Rupees (INR).

### Application Features

- Dark Navy and Blue user interface.
- Interactive property input form.
- House price prediction using the trained model.
- Estimated price display.
- Property details summary.
- Basic input validation.
- Reset functionality.

### Application Workflow

1. The user enters nine property features.
2. The application validates the input values.
3. The input data is prepared using the same feature names expected by the trained model.
4. The saved preprocessing and prediction pipeline generates the estimated house price.
5. The predicted price is displayed in INR.

### Run the Application

Install the required libraries:

```bash
pip install streamlit pandas scikit-learn joblib
```

Start the application:

```bash
python -m streamlit run Streamlit_app.py
```

The application will open locally, usually at:

`http://localhost:8501`

**Note:** The saved model and its preprocessing pipeline must be available in the expected project directory. The application uses the trained model rather than training a new model during prediction.


## 📁 Project Structure

The current project organization is:

```text
Project 2/
│
├── Dataset/
│   └── Advanced_Regression_HousePrice_...xlsx
│
├── Models/
│   └── best_model.pkl
│
├── Notebook/
│   └── Robust_Regression_Engine.ipynb
│
├── Outputs/
│   ├── model_comparison.png
│   └── actual_vs_predicted.png
│
├── Theory/
│   └── House_Price_Regression_Theory.pdf
│
├── Streamlit_app.py
├── README.md
└── .gitignore
```



## ⚠️ Limitations and Future Improvements

Although the reported results are promising, several improvements can strengthen the project:

- Validate performance on a separate, genuinely unseen test set.
- Use chronological validation when predicting future property sales.
- Compare results across multiple random seeds or appropriate cross-validation folds.
- Investigate the poor performance of Linear SVR.
- Check residuals for systematic prediction errors.
- Evaluate prediction errors across different price ranges and locations.
- Add robust input validation and clear error messages to the Streamlit app.
- Monitor model performance when new property data becomes available.
- Document the exact dataset source, license, and data-cleaning decisions.

---

## 🔮 Future Scope

Possible extensions include:

- Building a complete Streamlit prediction dashboard.
- Adding interactive charts and property-price comparisons.
- Exploring feature importance and model explainability.
- Comparing additional ensemble methods.
- Testing alternative feature-engineering approaches.
- Tracking model performance as market data changes.
- Packaging the application for easier deployment.

---

## ✅ Final Conclusion

The **Robust Regression Engine — House Price Prediction** project demonstrates a structured Machine Learning workflow, from dataset exploration and preprocessing to model training, cross-validation, hyperparameter tuning, and evaluation.

Multiple regression algorithms were compared to understand their strengths and limitations. In the reported evaluation, Tuned RBF SVR achieved the best test performance, with an R² score of approximately 0.9371, while Random Forest provided a strong alternative.

The project highlights the importance of appropriate preprocessing, regularization, model complexity control, and reliable validation when building predictive models.

The next stage is to complete and test the Streamlit application, verify predictions on unseen data, and document the final deployment workflow.

---

<p align="center">
  <b>Built with Python, Scikit-learn, and Machine Learning.</b>
  <br/>
  <sub>House Price Prediction • Regression Analysis • Model Evaluation</sub>
</p>
