# Disease Prediction from Medical Data

**CodeAlpha – Machine Learning Internship – Project 3**

A complete Machine Learning application that classifies breast cancer diagnostic data into **Benign** or **Malignant** using the Breast Cancer Wisconsin Diagnostic dataset from Scikit-learn.

> ⚠️ **Educational Disclaimer:** This project is strictly an educational demonstration and is NOT a medical diagnostic tool. Always consult qualified healthcare professionals for medical advice.

## Table of Contents
- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Dataset Information](#dataset-information)
- [Algorithms Used](#algorithms-used)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Installation Instructions](#installation-instructions)
- [Training Instructions](#training-instructions)
- [CLI Instructions](#cli-instructions)
- [Gradio Instructions](#gradio-instructions)
- [Evaluation Results](#evaluation-results)
- [Testing](#testing)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Dataset Attribution](#dataset-attribution)

## Project Overview

This project implements a machine learning pipeline for breast cancer classification. It includes:

- Data loading and exploration using the Breast Cancer Wisconsin Diagnostic dataset
- Data preprocessing with train/test splitting and feature scaling
- Training and comparison of three ML models: Logistic Regression, Random Forest, and SVM
- Model evaluation with comprehensive metrics and visualizations
- Command-line interface (CLI) for interactive use
- Gradio web interface with 5 tabs for easy demonstration
- Automated testing with Pytest

## Problem Statement

Breast cancer is one of the most common cancers among women worldwide. Early detection and accurate classification of breast tumors as benign or malignant is critical for effective treatment planning. This project demonstrates how machine learning can assist in classifying breast cancer diagnostic data using features computed from fine needle aspirate (FNA) images.

## Objectives

1. Load and explore the Breast Cancer Wisconsin Diagnostic dataset
2. Preprocess data including missing value handling, duplicate detection, feature scaling, and train/test splitting
3. Train and compare three classification algorithms
4. Select the best model based on evaluation metrics (ROC-AUC, accuracy, precision, recall, F1-score)
5. Provide a CLI application for interactive predictions
6. Provide a Gradio web interface with 5 professional tabs
7. Implement automated testing with Pytest

## Dataset Information

**Source:** Breast Cancer Wisconsin Diagnostic Dataset (Scikit-learn)

| Property | Value |
|----------|-------|
| Samples | 569 |
| Features | 30 (all numerical) |
| Target Classes | 2 (Benign, Malignant) |
| Missing Values | 0 |
| Feature Types | All numeric, describing cell nuclei characteristics |

### Feature Groups
The 30 features include measurements of:
- Radius (mean, standard error, worst)
- Texture (mean, standard error, worst)
- Perimeter (mean, standard error, worst)
- Area (mean, standard error, worst)
- Smoothness (mean, standard error, worst)
- Compactness (mean, standard error, worst)
- Concavity (mean, standard error, worst)
- Concave points (mean, standard error, worst)
- Symmetry (mean, standard error, worst)
- Fractal dimension (mean, standard error, worst)

## Algorithms Used

1. **Logistic Regression** - Linear classification with L2 regularization, max_iter=10000
2. **Random Forest Classifier** - 100 decision trees with bootstrap sampling
3. **Support Vector Machine** - RBF kernel with probability estimates enabled

All models use stratified 5-fold cross-validation and are evaluated on a held-out test set (20%).

## Technology Stack

| Component | Library | Version |
|-----------|---------|---------|
| Language | Python | 3.x |
| Data Processing | Pandas, NumPy | Latest |
| Machine Learning | Scikit-learn | 1.10.0 |
| Visualization | Matplotlib, Seaborn | Latest |
| Web Interface | Gradio | 6.34.0 |
| Model Serialization | Joblib | 1.6.0 |
| Logging | Python Logging | Built-in |
| Testing | Pytest | 9.2.0 |

## Project Architecture

```
Task4_Disease_Prediction/
├── app.py              # Gradio web interface
├── cli.py              # Command-line interface
├── train.py            # Model training script
├── data_loader.py      # Dataset loading
├── preprocessing.py    # Data preprocessing
├── model_utils.py      # Shared prediction engine
├── evaluate.py         # Evaluation and plotting
├── requirements.txt    # Dependencies
├── README.md           # Documentation
├── models/             # Saved model artifacts
├── reports/            # Metrics and plots
├── logs/               # Application logs
└── tests/              # Pytest test suite
```

## Installation Instructions

```bash
# Navigate to project directory
cd Task4_Disease_Prediction

# Install dependencies
pip install -r requirements.txt
```

## Training Instructions

```bash
# Train all models and save the best one
python train.py
```

This will:
1. Load the Breast Cancer Wisconsin Diagnostic dataset
2. Split data into train/test (80/20, stratified)
3. Scale features using StandardScaler
4. Train Logistic Regression, Random Forest, and SVM
5. Perform 5-fold stratified cross-validation
6. Select the best model based on ROC-AUC
7. Save the best model to `models/best_model.joblib`
8. Save metrics to `reports/model_metrics.json`
9. Generate evaluation plots in `reports/evaluation_plots/`

## CLI Instructions

```bash
# Run the interactive command-line interface
python cli.py
```

### CLI Menu Options:

1. **Train Models** - Train and compare all models
2. **Evaluate Models** - Display model metrics and plots
3. **View Dataset Information** - Show dataset statistics and feature info
4. **Predict Using Sample Data** - Test prediction on dataset samples
5. **Enter Custom Patient Data** - Input custom feature values for prediction
6. **Exit** - Quit the application

## Gradio Instructions

```bash
# Launch the Gradio web application
python app.py
```

The application will be available at: **http://127.0.0.1:7860**

### Five Tabs:

1. **🏠 Home** - Project introduction, objectives, technology stack, dataset info, methodology
2. **📊 Data Exploration** - Dataset preview, shape, feature info, statistical summary, missing-value report, class distribution, correlation heatmap
3. **🎯 Model Performance** - Model comparison, accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curve
4. **🔬 Disease Prediction** - Input fields for all 30 features, sample data loading, prediction, probabilities, educational disclaimer
5. **ℹ️ About** - Algorithms, dataset, architecture, limitations, future scope, ethical considerations

### Prediction Tab Features:
- Load benign or malignant sample data with one click
- Enter custom values for all 30 features
- Reset form to default values
- View predicted classification with probabilities
- Read clear explanation of results

## Evaluation Results

After training, the following metrics are computed and saved:

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correctness of predictions |
| Precision | True positives / (True positives + False positives) |
| Recall | True positives / (True positives + False negatives) |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Area under the Receiver Operating Characteristic curve |

Results are saved to:
- `reports/model_metrics.json` - JSON metrics file
- `reports/evaluation_plots/` - PNG visualizations
- Terminal output during training

Logs are saved to `logs/project.log`.

## Testing

Run the test suite:

```bash
pytest -v
```

Tests cover:
- Dataset loading
- Feature consistency
- Preprocessing (splitting, scaling)
- Model training
- Model saving and loading
- Prediction output
- Probability calculation
- Invalid input handling

## Limitations

- Educational demonstration only, not for clinical use
- Dataset is from 1995 and may not reflect current medical standards
- Model predictions should never replace professional medical advice
- Performance depends on data quality and preprocessing choices

## Future Improvements

- Add model explainability (SHAP values, LIME)
- Deploy as a cloud-based service
- Add patient data encryption and privacy features
- Integrate with electronic health record systems
- Add more classification algorithms (XGBoost, Neural Networks)
- Implement model drift monitoring

## Dataset Attribution

Breast Cancer Wisconsin Diagnostic Dataset from Scikit-learn.
Original source: UCI Machine Learning Repository.