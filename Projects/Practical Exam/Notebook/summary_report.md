# House Price Prediction – Summary Report

## 1. Business Problem and Dataset

The objective of this project was to develop a Machine Learning model that predicts residential house prices based on different property characteristics. Accurate house price prediction can help real estate professionals, property buyers, and sellers make better pricing decisions.

The project uses the **House Prices – Advanced Regression Techniques** dataset from Kaggle. The original dataset contains 1,460 records and 81 columns, including property size, quality, location, construction year, garage details, and other housing attributes. The target variable is `SalePrice`, which represents the actual sale price of each house.

## 2. Data Preprocessing and Feature Engineering

Several preprocessing steps were applied to improve data quality and model performance.

- **Missing Value Treatment:** Categorical missing values representing the absence of a facility were filled with `"None"`, while numerical missing values representing the absence of a feature were filled with zero. Remaining numerical and categorical missing values were handled using median and mode imputation.
- **Outlier Removal:** Two extreme observations with unusually large living areas and relatively low sale prices were removed to reduce their influence on model training.
- **Feature Engineering:** New features such as `TotalSF`, `HouseAge`, `RemodAge`, `HasGarage`, and `HasPool` were created to capture useful property information.
- **Categorical Encoding:** Ordinal encoding and one-hot encoding were applied to convert categorical variables into numerical representations.
- **Feature Scaling:** StandardScaler was used for continuous numerical features, while skewed numerical features were log-transformed and scaled.
- **Target Transformation:** The `SalePrice` target was transformed using `log1p()` to reduce skewness and improve model learning. Predictions were converted back using `expm1()`.

Finally, the dataset was divided into 80% training data and 20% testing data.

## 3. Model Selection and Performance

Five regression models were evaluated: Linear Regression, Ridge Regression, Lasso Regression, Random Forest, and XGBoost.

**XGBoost performed best** among the evaluated models, achieving the following test results:

| Metric | Score |
|---|---:|
| RMSE | 19,692.56 |
| MAE | 14,332.06 |
| R² Score | 0.9298 |
| 5-Fold CV RMSE | 23,633.95 |

XGBoost achieved the lowest test RMSE and MAE and the highest R² score. It explained approximately 92.98% of the variation in house prices on the test dataset. Therefore, it was selected as the final model.

## 4. Top 3 Predictive Features and Business Insights

According to the XGBoost feature importance results, the top three features were:

1. **OverallQual (24.98%):** Overall material and finish quality is the strongest predictor. Real estate professionals should carefully evaluate construction quality and finishing when estimating property value.
2. **TotalSF (12.76%):** Total property area has a major influence on predicted prices. Larger usable areas generally contribute to higher property values.
3. **CentralAir_Y (4.94%):** The presence of central air conditioning contributes useful predictive information and may help distinguish properties with additional comfort features.

Feature importance indicates predictive contribution, not necessarily a causal relationship or the direction of the effect.

## 5. Future Improvements

The model can be improved further before production deployment by:

- Collecting more recent and geographically diverse housing data.
- Applying Bayesian Optimization or more extensive hyperparameter tuning.
- Experimenting with ensemble techniques such as stacking and blending.
- Using SHAP values for better model explainability.
- Monitoring prediction errors and retraining the model as market conditions change.
- Deploying the model through a Streamlit or web application for practical use.

## Conclusion

This project successfully developed an XGBoost-based house price prediction pipeline. With an R² score of 0.9298, the model demonstrated strong predictive performance on the test dataset. The complete preprocessing and prediction pipeline was saved as `Model/house_price_model.pkl` for future use and deployment.
