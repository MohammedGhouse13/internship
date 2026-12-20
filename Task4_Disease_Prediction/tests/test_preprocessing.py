"""
Tests for preprocessing module
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np

from data_loader import load_breast_cancer_data
from preprocessing import split_data, scale_features, preprocess_pipeline


def test_split_data():
    """Test train-test split with stratification."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)
    # Check stratification - both classes should be present in both splits
    assert len(set(y_train)) == 2
    assert len(set(y_test)) == 2


def test_scale_features():
    """Test feature scaling."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    # Check that scaled features have approximately zero mean and unit variance
    if isinstance(X_train_scaled, pd.DataFrame):
        means = X_train_scaled.mean()
        stds = X_train_scaled.std()
        for col in X_train_scaled.columns:
            assert abs(means[col]) < 0.1, f"Mean of {col} should be near 0"
            assert 0.9 < stds[col] < 1.1, f"Std of {col} should be near 1"


def test_preprocess_pipeline():
    """Test complete preprocessing pipeline."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    result = preprocess_pipeline(X, y, test_size=0.2, random_state=42)
    
    assert 'X_train' in result
    assert 'X_test' in result
    assert 'y_train' in result
    assert 'y_test' in result
    assert 'scaler' in result
    assert 'feature_names' in result
    assert len(result['feature_names']) == 30