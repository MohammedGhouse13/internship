"""
Tests for model training and saving/loading
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data_loader import load_breast_cancer_data
from preprocessing import preprocess_pipeline
from train import train_models
from model_utils import save_model, load_model, MODEL_PATH


def test_model_training():
    """Test that models can be trained."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    results, best_model = train_models(
        processed['X_train'], processed['X_test'],
        processed['y_train'], processed['y_test'],
        feature_names
    )
    
    assert results is not None
    assert 'best_model' in results
    assert 'models' in results
    assert len(results['models']) == 3  # Logistic Regression, Random Forest, SVM
    
    # Check that each model has metrics
    for name, metrics in results['models'].items():
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1_score'] <= 1
        assert 0 <= metrics['roc_auc'] <= 1


def test_model_save_load():
    """Test model saving and loading."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    results, best_model = train_models(
        processed['X_train'], processed['X_test'],
        processed['y_train'], processed['y_test'],
        feature_names
    )
    
    # Save model
    save_model(best_model, MODEL_PATH)
    assert os.path.exists(MODEL_PATH)
    
    # Load model
    loaded_model = load_model(MODEL_PATH)
    assert loaded_model is not None
    
    # Clean up - remove saved model so it doesn't interfere with other tests
    # os.remove(MODEL_PATH)  # Keep it for prediction tests