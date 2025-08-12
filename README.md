# Credit Card Fraud Detection

## 1. Project Goal
The goal of this project was to build a machine learning model to detect fraudulent credit card transactions. The main challenge was dealing with a highly imbalanced dataset where fraudulent cases are extremely rare.

## 2. Dataset
The dataset used is the "Credit Card Fraud Detection" dataset from Kaggle, which contains transactions made by European cardholders in September 2013.
[Link to Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## 3. Methodology
My approach involved the following steps:
* **Data Preprocessing:** Scaled the `Time` and `Amount` columns using `RobustScaler` to handle outliers.
* **Handling Imbalance:** Used the **SMOTE** (Synthetic Minority Over-sampling Technique) on the training data to create a balanced set for the model to learn from.
* **Model Training:** Trained and compared two models:
    1.  A baseline `Logistic Regression` model.
    2.  A more advanced `XGBoost` classifier.
* **Evaluation:** Evaluated the models on the original, untouched test set, focusing on **Precision**, **Recall**, and **F1-Score**.

## 4. Results
The XGBoost model performed significantly better than the baseline.

| Model | Precision (for Fraud) | Recall (for Fraud) | F1-Score (for Fraud) |
| :--- | :--- | :--- | :--- |
| Logistic Regression | 6% | 92% | 0.11 |
| **XGBoost** | **72%** | **86%** | **0.78** |

The final model successfully catches 86% of all fraudulent transactions while keeping false alarms to a minimum.

## 5. How to Run
1.  Clone this repository.
2.  Install the required libraries: `pip install pandas numpy scikit-learn jupyterlab matplotlib seaborn xgboost imblearn`
3.  Run the `analysis.ipynb` notebook.