"""
Tests for data_loader module
"""
import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data_loader import load_breast_cancer_data, get_dataset_info


def test_load_breast_cancer_data():
    """Test that dataset loads correctly."""
    X, y, feature_names, target_names, info = load_breast_cancer_data()
    
    assert X is not None
    assert y is not None
    assert len(feature_names) == 30
    assert len(target_names) == 2
    assert target_names[0] == 'benign' or target_names[0] == 'malignant'
    assert info['n_samples'] == 569
    assert info['n_features'] == 30


def test_get_dataset_info():
    """Test dataset info extraction."""
    X, y, feature_names, target_names, _ = load_breast_cancer_data()
    info = get_dataset_info(X, y, feature_names, target_names)
    
    assert 'shape' in info
    assert 'n_samples' in info
    assert 'n_features' in info
    assert 'class_distribution' in info
    assert 'missing_values' in info
    assert 'duplicate_rows' in info
    assert info['missing_values'] == 0  # Breast cancer dataset has no missing values