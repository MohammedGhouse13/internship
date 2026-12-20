"""
Data Loader Module
Handles loading and exploration of the Breast Cancer Wisconsin Diagnostic dataset.
"""
import logging
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

logger = logging.getLogger(__name__)


def load_breast_cancer_data():
    """
    Load the Breast Cancer Wisconsin Diagnostic dataset from scikit-learn.
    
    Returns:
        tuple: (X, y, feature_names, target_names, dataset_info)
    """
    logger.info("Loading Breast Cancer Wisconsin Diagnostic dataset...")
    data = load_breast_cancer(as_frame=True)
    
    X = data.data
    y = data.target
    feature_names = data.feature_names
    target_names = data.target_names
    
    logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    logger.info(f"Target classes: {target_names}")
    logger.info(f"Feature names: {list(feature_names)}")
    
    dataset_info = {
        'n_samples': X.shape[0],
        'n_features': X.shape[1],
        'feature_names': list(feature_names),
        'target_names': list(target_names),
        'description': data.DESCR[:500] + "..." if len(data.DESCR) > 500 else data.DESCR
    }
    
    return X, y, feature_names, target_names, dataset_info


def get_dataset_info(X, y, feature_names, target_names):
    """
    Get comprehensive dataset information for display.
    
    Returns:
        dict: Dataset statistics and metadata
    """
    class_counts = pd.Series(y).value_counts().sort_index()
    
    info = {
        'shape': X.shape,
        'n_samples': X.shape[0],
        'n_features': X.shape[1],
        'feature_names': list(feature_names),
        'target_names': list(target_names),
        'class_distribution': {
            target_names[i]: int(class_counts.get(i, 0)) for i in range(len(target_names))
        },
        'missing_values': int(X.isnull().sum().sum()),
        'duplicate_rows': int(X.duplicated().sum()),
        'numeric_features': list(X.select_dtypes(include=[np.number]).columns),
        'statistical_summary': X.describe().to_dict()
    }
    return info


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    X, y, feature_names, target_names, info = load_breast_cancer_data()
    print(f"Dataset Info: {info}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Classes: {target_names}")