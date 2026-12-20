"""
Evaluation Module
Generates evaluation plots and metrics reports.
"""
import logging
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, classification_report,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_breast_cancer_data
from preprocessing import preprocess_pipeline
from model_utils import load_model

logger = logging.getLogger(__name__)


def generate_plots(y_test, y_pred, y_proba, model, X_test, feature_names, output_dir):
    """Generate and save evaluation plots."""
    os.makedirs(output_dir, exist_ok=True)

    # Confusion Matrix
    # sklearn convention: 0 = Malignant, 1 = Benign
    # We need to swap labels for display
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Malignant', 'Benign'],  # row 0=malignant, row 1=benign
                yticklabels=['Malignant', 'Benign'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    logger.info("Saved confusion matrix plot.")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curve.png'), dpi=150)
    plt.close()
    logger.info("Saved ROC curve plot.")

    # Feature Importance (if available)
    try:
        if hasattr(model, 'named_steps'):
            classifier = model.named_steps.get('classifier', list(model.named_steps.values())[-1])
        else:
            classifier = model

        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
        else:
            importances = None

        if importances is not None:
            feat_imp = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)

            plt.figure(figsize=(10, 8))
            sns.barplot(data=feat_imp.head(15), x='importance', y='feature', palette='viridis')
            plt.title('Top 15 Feature Importances')
            plt.xlabel('Importance')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=150)
            plt.close()
            logger.info("Saved feature importance plot.")
    except Exception as e:
        logger.warning(f"Could not generate feature importance plot: {e}")


def run_evaluation():
    """Run full evaluation and generate reports."""
    logger.info("Starting model evaluation...")

    # Load data
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)

    # Load model
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'best_model.joblib')
    model = load_model(model_path)

    # Evaluate
    X_test = processed['X_test']
    y_test = processed['y_test']
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, average='binary')),
        'recall': float(recall_score(y_test, y_pred, average='binary')),
        'f1_score': float(f1_score(y_test, y_pred, average='binary')),
        'roc_auc': float(roc_auc_score(y_test, y_proba)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'])
    }

    # Save metrics
    metrics_path = os.path.join(os.path.dirname(__file__), 'reports', 'model_metrics.json')
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Generate plots
    plot_dir = os.path.join(os.path.dirname(__file__), 'reports', 'evaluation_plots')
    generate_plots(y_test, y_pred, y_proba, model, X_test, feature_names, plot_dir)

    # Print results
    print("\n" + "=" * 60)
    print("MODEL EVALUATION RESULTS")
    print("=" * 60)
    for key, value in metrics.items():
        if key != 'classification_report' and key != 'confusion_matrix':
            print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")
    print(f"\nClassification Report:\n{metrics['classification_report']}")
    print("=" * 60)

    logger.info("Evaluation complete.")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_evaluation()