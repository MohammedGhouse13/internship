"""
Tests for prediction functionality
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data_loader import load_breast_cancer_data
from preprocessing import preprocess_pipeline
from train import train_models
from model_utils import save_model, load_model, predict_single, predict, MODEL_PATH


def test_prediction_output():
    """Test that predictions produce valid output."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    results, best_model = train_models(
        processed['X_train'], processed['X_test'],
        processed['y_train'], processed['y_test'],
        feature_names
    )
    
    save_model(best_model, MODEL_PATH)
    
    # Test prediction on first sample
    sample = X.iloc[0:1].values[0].tolist()
    result = predict_single(best_model, sample, feature_names)
    
    assert 'prediction' in result
    assert 'predicted_class' in result
    assert 'probability_benign' in result
    assert 'probability_malignant' in result
    assert 'confidence' in result
    assert 'explanation' in result
    
    assert result['predicted_class'] in ['Benign', 'Malignant']
    assert 0 <= result['probability_benign'] <= 1
    assert 0 <= result['probability_malignant'] <= 1
    assert abs(result['probability_benign'] + result['probability_malignant'] - 1.0) < 0.001
    assert 0 <= result['confidence'] <= 1


def test_prediction_with_loaded_model():
    """Test prediction using loaded model from disk."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    results, best_model = train_models(
        processed['X_train'], processed['X_test'],
        processed['y_train'], processed['y_test'],
        feature_names
    )
    
    save_model(best_model, MODEL_PATH)
    loaded_model = load_model(MODEL_PATH)
    
    # Test prediction
    sample = X.iloc[0:1].values[0].tolist()
    result = predict_single(loaded_model, sample, feature_names)
    
    assert result['predicted_class'] in ['Benign', 'Malignant']


def test_invalid_input_handling():
    """Test that invalid input raises appropriate errors."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    processed = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    results, best_model = train_models(
        processed['X_train'], processed['X_test'],
        processed['y_train'], processed['y_test'],
        feature_names
    )
    
    # Test with wrong number of features
    try:
        predict_single(best_model, [1.0, 2.0], feature_names)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass  # Expected