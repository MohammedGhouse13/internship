"""
Training Script
Trains and compares multiple ML models on the Breast Cancer dataset.
Selects and saves the best performing model.
"""
import logging
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_breast_cancer_data
from preprocessing import preprocess_pipeline
from model_utils import save_model, get_feature_importance

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(__file__), 'logs', 'project.log')),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def train_models(X_train, X_test, y_train, y_test, feature_names):
    logger.info("=" * 60)
    logger.info("STARTING MODEL TRAINING AND COMPARISON")
    logger.info("=" * 60)

    models = {
        'Logistic Regression': LogisticRegression(max_iter=10000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Support Vector Machine': SVC(probability=True, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Training: {name}")
        logger.info(f"{'='*60}")

        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', model)
        ])

        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=cv, scoring='accuracy'
        )
        logger.info(f"CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='binary')
        recall = recall_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')
        roc_auc = roc_auc_score(y_test, y_proba)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=['Benign', 'Malignant'])

        logger.info(f"Test Accuracy:  {accuracy:.4f}")
        logger.info(f"Test Precision: {precision:.4f}")
        logger.info(f"Test Recall:    {recall:.4f}")
        logger.info(f"Test F1-Score:  {f1:.4f}")
        logger.info(f"Test ROC-AUC:   {roc_auc:.4f}")
        logger.info(f"Confusion Matrix:\n{cm}")
        logger.info(f"Classification Report:\n{report}")

        results[name] = {
            'model': pipeline,
            'cv_accuracy_mean': float(cv_scores.mean()),
            'cv_accuracy_std': float(cv_scores.std()),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'roc_auc': float(roc_auc),
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }

    best_model_name = max(results, key=lambda k: results[k]['roc_auc'])
    best_model = results[best_model_name]['model']

    logger.info(f"\n{'='*60}")
    logger.info(f"BEST MODEL: {best_model_name}")
    logger.info(f"{'='*60}")

    model_path = os.path.join(os.path.dirname(__file__), 'models', 'best_model.joblib')
    save_model(best_model, model_path)

    feature_importance = get_feature_importance(best_model, feature_names)

    final_results = {
        'best_model': best_model_name,
        'models': {k: {kk: vv for kk, vv in v.items() if kk != 'model'} for k, v in results.items()},
        'feature_importance': feature_importance
    }

    return final_results, best_model


def save_metrics(results, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Metrics saved to {output_path}")


if __name__ == "__main__":
    X, y, feature_names, target_names, dataset_info = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    X_train = processed['X_train']
    X_test = processed['X_test']
    y_train = processed['y_train']
    y_test = processed['y_test']

    results, best_model = train_models(X_train, X_test, y_train, y_test, feature_names)

    metrics_path = os.path.join(os.path.dirname(__file__), 'reports', 'model_metrics.json')
    save_metrics(results, metrics_path)

    logger.info("\nTraining complete! Best model saved.")
    print(f"\nBest Model: {results['best_model']}")
    print(f"Metrics saved to: {metrics_path}")