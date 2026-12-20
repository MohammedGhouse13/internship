import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import joblib
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix, roc_curve)
from preprocessing import prepare_data

def evaluate_models():
    X_train, X_test, y_train, y_test, preprocessor = prepare_data()
    
    models = {
        'LogisticRegression': joblib.load('Task1_Credit_Scoring/models/best_model.joblib')
        # Wait, let's train all models and evaluate them properly here!
    }
    
    # We can train pipelines for all 3 models to get complete evaluation reports!
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    all_models = {
        'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
    }

    metrics_results = {}
    best_auc = 0
    best_model_name = None
    best_pipeline = None

    plt.figure(figsize=(8, 6))

    for name, model in all_models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        metrics_results[name] = {
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1 Score': round(f1, 4),
            'ROC AUC': round(auc, 4)
        }

        # Plot ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

        # Save Confusion Matrix plot
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Bad Risk', 'Good Risk'], yticklabels=['Bad Risk', 'Good Risk'])
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig(f'Task1_Credit_Scoring/reports/evaluation_plots/confusion_matrix_{name.replace(" ", "_").lower()}.png')
        plt.close()

        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_pipeline = pipeline

    # Complete ROC Curve Plot
    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig('Task1_Credit_Scoring/reports/evaluation_plots/roc_curves.png')
    plt.close()

    # Save metrics to JSON
    with open('Task1_Credit_Scoring/reports/model_metrics.json', 'w') as f:
        json.dump(metrics_results, f, indent=4)

    # Save the absolute best model based on ROC-AUC
    joblib.dump(best_pipeline, 'Task1_Credit_Scoring/models/best_model.joblib')
    print(f"Evaluation complete. Best model: {best_model_name} with ROC-AUC: {best_auc:.4f}")
    return metrics_results

if __name__ == "__main__":
    evaluate_models()
