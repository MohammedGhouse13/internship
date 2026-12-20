# CodeAlpha Credit Scoring Model

## Project Introduction

This project is part of the CodeAlpha ML Internship application. It builds a machine learning pipeline to predict creditworthiness using historical financial data.

## Problem Statement

Credit scoring is a critical banking function that assesses the creditworthiness of individuals applying for loans. The objective is to predict whether a borrower is likely to default on their payment or repay successfully based on their financial history and personal information.

## Objectives

- Predict creditworthiness using the German Credit Dataset from UCI/OpenML
- Compare multiple classification models (Logistic Regression, Decision Tree, Random Forest)
- Provide a user-friendly web interface (Streamlit) for credit risk prediction
- Demonstrate proper ML workflow: data preprocessing, model training, evaluation, and deployment
- Handle class imbalance appropriately using appropriate evaluation metrics

## Dataset Description

- **Source**: German Credit Dataset from UCI Machine Learning Repository / OpenML (Dataset ID: 31)
- **Size**: 1,000 records with 20 features
- **Task**: Binary classification
- **Target Variable**: `class`
  - `good`: Good credit risk (70% of data)
  - `bad`: Bad credit risk (30% of data)
- **Features**: A mix of categorical and numerical features including:
  - Duration of credit (month)
  - Credit amount
  - Age
  - Payment status
  - Purpose of loan
  - Savings account/bonds
  - Employment duration
  - Personal status
  - Other categorical and numerical attributes

**Licensing**: The dataset is derived from the UCI Machine Learning Repository and is freely available for academic and research purposes.

## Algorithms Used

1. **Logistic Regression** - Baseline linear model for binary classification
2. **Decision Tree** - Non-linear model that captures decision boundaries
3. **Random Forest** - Ensemble of decision trees (Best Performing), ROC-AUC: 0.825

## System Architecture

The project follows a modular ML pipeline architecture with components for data loading, preprocessing, model training, evaluation, and Streamlit deployment.

## Installation Instructions

1. Install dependencies: `pip install -r requirements.txt`
2. Ensure Python 3.8+ is installed

## How to Train

Run `python train.py` to load data, preprocess, train models, and save the best model.

## How to Run the Application

Run `streamlit run app.py` to start the dashboard.

## Evaluation Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | 0.7250 | 0.8707 | 0.7163 | 0.7860 | 0.8116 |
| Decision Tree | 0.7050 | 0.7887 | 0.7943 | 0.7915 | 0.6429 |
| **Random Forest** | **0.7800** | **0.8647** | **0.8156** | **0.8394** | **0.8250** |

## Limitations

The German Credit Dataset is a historical dataset and may not reflect current credit patterns. Features are limited; real-world credit scoring uses many more variables.

## Future Improvements

Implement hyperparameter tuning, add more sophisticated models, incorporate additional features, and deploy as a production API.
