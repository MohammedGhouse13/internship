import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import tensorflow as tf
from model_utils import load_mnist_data

def evaluate_model():
    print("Loading test data...")
    _, _, (X_test, y_test) = load_mnist_data()
    
    model_path = os.path.join("models", "mnist_cnn_model.keras")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Please run train.py first.")
        
    print(f"Loading model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print("Evaluating model on test dataset...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    
    print(f"\n--- Evaluation Results ---")
    print(f"Test Accuracy: {acc * 100:.2f}%")
    print(f"Precision (Weighted): {precision:.4f}")
    print(f"Recall (Weighted): {recall:.4f}")
    print(f"F1-Score (Weighted): {f1:.4f}")
    
    report = classification_report(y_test, y_pred, digits=4)
    print("\nClassification Report:\n")
    print(report)
    
    os.makedirs("reports", exist_ok=True)
    os.makedirs(os.path.join("reports", "evaluation_plots"), exist_ok=True)
    
    metrics_summary = {
        "test_accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classification_report": report
    }
    
    with open(os.path.join("reports", "evaluation_metrics.json"), "w") as f:
        json.dump(metrics_summary, f, indent=4)
        
    # Generate Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.title(f'Confusion Matrix (Test Accuracy: {acc*100:.2f}%)', fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    cm_path = os.path.join("reports", "evaluation_plots", "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")
    
    # Generate Training & Validation Plots if history exists
    history_path = os.path.join("reports", "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            history = json.load(f)
            
        epochs_range = range(1, len(history['accuracy']) + 1)
        
        # Accuracy Plot
        plt.figure(figsize=(9, 6))
        plt.plot(epochs_range, history['accuracy'], 'o-', label='Training Accuracy', color='#2563eb', linewidth=2)
        plt.plot(epochs_range, history['val_accuracy'], 's-', label='Validation Accuracy', color='#16a34a', linewidth=2)
        plt.title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        acc_plot_path = os.path.join("reports", "evaluation_plots", "accuracy_plot.png")
        plt.savefig(acc_plot_path, dpi=300)
        plt.close()
        
        # Loss Plot
        plt.figure(figsize=(9, 6))
        plt.plot(epochs_range, history['loss'], 'o-', label='Training Loss', color='#dc2626', linewidth=2)
        plt.plot(epochs_range, history['val_loss'], 's-', label='Validation Loss', color='#ea580c', linewidth=2)
        plt.title('Training and Validation Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Loss', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        loss_plot_path = os.path.join("reports", "evaluation_plots", "loss_plot.png")
        plt.savefig(loss_plot_path, dpi=300)
        plt.close()
        print("Saved training & validation accuracy/loss plots.")

    return metrics_summary

if __name__ == "__main__":
    evaluate_model()
