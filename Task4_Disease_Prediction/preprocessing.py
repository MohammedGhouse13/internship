"""
Preprocessing Module
Handles data splitting, feature scaling, and leakage prevention.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def split_data(X, y, test_size=0.2, random_state=42):
    """
    Split dataset into training and testing sets with stratification.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of test set
        random_state: Random seed for reproducibility
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    logger.info(f"Splitting data: test_size={test_size}, random_state={random_state}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(f"Training set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Scale features using StandardScaler (fit on train only to prevent leakage).
    
    Args:
        X_train: Training feature matrix
        X_test: Test feature matrix
    
    Returns:
        tuple: (X_train_scaled, X_test_scaled, scaler)
    """
    logger.info("Scaling features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Preserve feature names
    if hasattr(X_train, 'columns'):
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    if hasattr(X_test, 'columns'):
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
    
    logger.info("Feature scaling complete.")
    return X_train_scaled, X_test_scaled, scaler


def preprocess_pipeline(X, y, test_size=0.2, random_state=42):
    """
    Complete preprocessing pipeline: split and scale.
    
    Returns:
        dict: Contains X_train, X_test, y_train, y_test, scaler, feature_names
    """
    X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    
    feature_names = list(X.columns) if hasattr(X, 'columns') else None
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': feature_names
    }