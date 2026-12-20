"""
Tests for Gradio application
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np


def test_init_globals():
    """Test that global variables are initialized correctly."""
    import app as app_module
    
    app_module.init_globals()
    
    assert len(app_module.FEATURE_NAMES) == 30
    assert app_module.MODEL_PATH
    assert app_module.METRICS_PATH


def test_model_path_exists():
    """Test that model path exists."""
    import app as app_module
    
    app_module.init_globals()
    
    assert os.path.exists(app_module.MODEL_PATH), f"Model file not found at {app_module.MODEL_PATH}"
    assert os.path.getsize(app_module.MODEL_PATH) > 0, "Model file is empty"


def test_metrics_path_exists():
    """Test that metrics path exists."""
    import app as app_module
    
    app_module.init_globals()
    
    assert os.path.exists(app_module.METRICS_PATH), f"Metrics file not found at {app_module.METRICS_PATH}"
    import json
    with open(app_module.METRICS_PATH, 'r') as f:
        metrics = json.load(f)
    assert 'accuracy' in metrics
    assert 'precision' in metrics
    assert metrics['accuracy'] > 0.9


def test_sample_data_loading():
    """Test that sample data can be loaded from the dataset."""
    from data_loader import load_breast_cancer_data
    
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    
    # Find a benign sample (y=1)
    benign_idx = int(np.where(y == 1)[0][0])
    benign_sample = X.iloc[benign_idx]
    assert len(benign_sample) == 30
    assert len(benign_sample.values) == 30
    assert not np.isnan(benign_sample.values).any()


def test_prediction_functionality():
    """Test that the prediction function works correctly with sample data."""
    from data_loader import load_breast_cancer_data
    from model_utils import load_model, predict_single
    
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    model = load_model()
    
    # Test with first sample - use tolist() to get all 30 features
    test_values = X.iloc[0].tolist()
    # Convert numpy strings to regular strings for DataFrame compatibility
    clean_feature_names = [str(f) for f in feature_names]
    result = predict_single(model, test_values, clean_feature_names)
    
    assert 'predicted_class' in result
    assert 'probability_benign' in result
    assert 'probability_malignant' in result
    assert 0 <= result['probability_benign'] <= 1
    assert 0 <= result['probability_malignant'] <= 1
    assert abs(result['probability_benign'] + result['probability_malignant'] - 1.0) < 0.001