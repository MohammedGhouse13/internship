"""
CLI Application
Interactive command-line interface for the Disease Prediction system.
"""
import logging
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_breast_cancer_data, get_dataset_info
from preprocessing import preprocess_pipeline
from model_utils import (
    load_model, save_model, predict, predict_single,
    get_feature_importance
)
from train import train_models, save_metrics

log_dir = os.path.join(os.path.dirname(__file__), 'logs')
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(log_dir, 'project.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'best_model.joblib')
METRICS_PATH = os.path.join(os.path.dirname(__file__), 'reports', 'model_metrics.json')


def print_header(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_menu():
    print("\n" + "=" * 60)
    print("  DISEASE PREDICTION - BREAST CANCER CLASSIFICATION")
    print("  Interactive CLI Menu")
    print("=" * 60)
    print("  1. Train Models")
    print("  2. Evaluate Models")
    print("  3. View Dataset Information")
    print("  4. Predict Using Sample Data")
    print("  5. Enter Custom Patient Data")
    print("  6. Exit")
    print("=" * 60)


def option_train_models():
    print_header("TRAINING MODELS")
    logger.info("User selected: Train Models")

    try:
        X, y, feature_names, target_names, dataset_info = load_breast_cancer_data()
        processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)

        results, best_model = train_models(
            processed['X_train'], processed['X_test'],
            processed['y_train'], processed['y_test'],
            feature_names
        )

        save_metrics(results, METRICS_PATH)

        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Best Model: {results['best_model']}")
        print("\nModel Comparison:")
        for name, metrics in results['models'].items():
            print(f"  {name}:")
            print(f"    Accuracy:  {metrics['accuracy']:.4f}")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall:    {metrics['recall']:.4f}")
            print(f"    F1-Score:  {metrics['f1_score']:.4f}")
            print(f"    ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"\nModel saved to: {MODEL_PATH}")
        print("=" * 60)
        logger.info("Training completed successfully.")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        print(f"Error: {e}")


def option_evaluate_models():
    print_header("MODEL EVALUATION")
    logger.info("User selected: Evaluate Models")

    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Please train models first (Option 1).")
        logger.warning("No model found for evaluation.")
        return

    try:
        from evaluate import run_evaluation
        run_evaluation()
        logger.info("Evaluation completed successfully.")
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        print(f"Error: {e}")


def option_view_dataset_info():
    print_header("DATASET INFORMATION")
    logger.info("User selected: View Dataset Information")

    try:
        X, y, feature_names, target_names, dataset_info = load_breast_cancer_data()
        info = get_dataset_info(X, y, feature_names, target_names)

        print(f"\nDataset: Breast Cancer Wisconsin Diagnostic")
        print(f"Shape: {info['shape'][0]} samples, {info['shape'][1]} features")
        print(f"\nTarget Classes:")
        for name, count in info['class_distribution'].items():
            print(f"  {name}: {count} samples")
        print(f"\nMissing Values: {info['missing_values']}")
        print(f"Duplicate Rows: {info['duplicate_rows']}")
        print(f"\nFeature Names ({len(info['feature_names'])}):")
        for i, name in enumerate(info['feature_names'], 1):
            print(f"  {i:2d}. {name}")
        print("\nStatistical Summary:")
        print(X.describe().to_string())
        logger.info("Dataset information displayed.")
    except Exception as e:
        logger.error(f"Failed to load dataset info: {e}")
        print(f"Error: {e}")


def option_predict_sample():
    print_header("PREDICTION USING SAMPLE DATA")
    logger.info("User selected: Predict Using Sample Data")

    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Please train models first (Option 1).")
        logger.warning("No model found for prediction.")
        return

    try:
        model = load_model(MODEL_PATH)
        X, y, feature_names, target_names, _ = load_breast_cancer_data()

        print("\nAvailable samples (first 5):")
        for i in range(min(5, len(X))):
            actual = target_names[y.iloc[i]] if hasattr(y, 'iloc') else target_names[int(y[i])]
            print(f"  Sample {i+1}: {actual}")

        choice = input("\nEnter sample number (1-5) or 'q' to quit: ").strip()
        if choice.lower() == 'q':
            return

        idx = int(choice) - 1
        if idx < 0 or idx >= len(X):
            print("Invalid sample number.")
            return

        # Get the sample row with its column names (pandas DataFrame)
        sample_df = X.iloc[idx:idx+1]
        actual_label_idx = int(y.iloc[idx]) if hasattr(y, 'iloc') else int(y[idx])
        # sklearn target_names are ['malignant', 'benign'], convert to display format
        actual_label = 'Malignant' if actual_label_idx == 0 else 'Benign'

        # Use column names directly from the DataFrame for proper feature order
        sample_features = list(sample_df.columns)
        result = predict_single(model, sample_df.values[0].tolist(), sample_features)
        result['actual_class'] = actual_label

        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"Actual Class:      {result['actual_class']}")
        print(f"Predicted Class:   {result['predicted_class']}")
        print(f"Correct:           {result['actual_class'] == result['predicted_class']}")
        print(f"Confidence:        {result['confidence'] * 100:.2f}%")
        print(f"Benign Probability: {result['probability_benign'] * 100:.2f}%")
        print(f"Malignant Probability: {result['probability_malignant'] * 100:.2f}%")
        print(f"\nExplanation: {result['explanation']}")
        print("=" * 60)

        logger.info(f"Sample prediction: {result['predicted_class']} (Actual: {result['actual_class']})")
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        print(f"Error: {e}")


def option_custom_prediction():
    print_header("CUSTOM PATIENT DATA PREDICTION")
    logger.info("User selected: Enter Custom Patient Data")

    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Please train models first (Option 1).")
        logger.warning("No model found for prediction.")
        return

    try:
        model = load_model(MODEL_PATH)
        X, y, feature_names, target_names, _ = load_breast_cancer_data()

        print(f"\nEnter values for {len(feature_names)} features:")
        print("(Press Enter to skip and use mean value, or type 'q' to quit)")

        feature_means = X.mean().to_dict() if hasattr(X, 'mean') else {}
        feature_values = []

        for i, fname in enumerate(feature_names):
            mean_val = feature_means.get(fname, 0)
            prompt = f"  {i+1:2d}. {fname} (mean={mean_val:.2f}): "
            user_input = input(prompt).strip()

            if user_input.lower() == 'q':
                print("Prediction cancelled.")
                return

            if user_input == '':
                feature_values.append(mean_val)
            else:
                try:
                    feature_values.append(float(user_input))
                except ValueError:
                    print(f"Invalid input '{user_input}', using mean value {mean_val:.2f}")
                    feature_values.append(mean_val)

        result = predict_single(model, feature_values, feature_names)

        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"Predicted Class:   {result['predicted_class']}")
        print(f"Confidence:        {result['confidence'] * 100:.2f}%")
        print(f"Benign Probability: {result['probability_benign'] * 100:.2f}%")
        print(f"Malignant Probability: {result['probability_malignant'] * 100:.2f}%")
        print(f"\nExplanation: {result['explanation']}")
        print("\nIMPORTANT: This is an educational demonstration, not a medical diagnosis.")
        print("=" * 60)

        logger.info(f"Custom prediction: {result['predicted_class']} (confidence: {result['confidence']:.4f})")
    except Exception as e:
        logger.error(f"Custom prediction failed: {e}")
        print(f"Error: {e}")


def main():
    print_header("WELCOME TO DISEASE PREDICTION SYSTEM")
    print("Breast Cancer Classification - CodeAlpha ML Internship")
    print("Educational demonstration - Not a medical diagnostic tool")

    while True:
        print_menu()
        choice = input("\nSelect an option (1-6): ").strip()

        if choice == '1':
            option_train_models()
        elif choice == '2':
            option_evaluate_models()
        elif choice == '3':
            option_view_dataset_info()
        elif choice == '4':
            option_predict_sample()
        elif choice == '5':
            option_custom_prediction()
        elif choice == '6':
            print("\nThank you for using the Disease Prediction System. Goodbye!")
            logger.info("User exited the application.")
            break
        else:
            print("Invalid option. Please select 1-6.")
            logger.warning(f"Invalid menu option: {choice}")


if __name__ == "__main__":
    main()