"""
Model Utils Module
Shared prediction engine for both CLI and Gradio interfaces.
Handles model loading, prediction, and probability calculation.
"""
import logging
import os
import numpy as np
import pandas as pd
import joblib

logger = logging.getLogger(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model.joblib")


def load_model(model_path=MODEL_PATH):
    """
    Load the trained model pipeline from disk.
    
    Args:
        model_path: Path to the saved model file
    
    Returns:
        The loaded model pipeline object
    """
    logger.info(f"Loading model from {model_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    
    model = joblib.load(model_path)
    logger.info("Model loaded successfully.")
    return model


def save_model(model, model_path=MODEL_PATH):
    """
    Save the trained model pipeline to disk.
    
    Args:
        model: Trained model pipeline
        model_path: Path to save the model
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")


def predict(model, X):
    """
    Make predictions using the model.
    
    Args:
        model: Trained model pipeline
        X: Feature matrix (DataFrame or array)
    
    Returns:
        tuple: (predictions, probabilities)
    """
    logger.info(f"Making prediction for {X.shape[0] if hasattr(X, 'shape') else 1} sample(s)")
    
    # Ensure X is a DataFrame with correct feature names if model was trained with them
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X)
    
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    logger.info(f"Predictions: {predictions}")
    logger.info(f"Probabilities: {probabilities}")
    
    return predictions, probabilities


def predict_single(model, feature_values, feature_names):
    """
    Make a prediction for a single patient sample.
    
    Args:
        model: Trained model pipeline
        feature_values: List or array of 30 feature values
        feature_names: List of feature names in correct order
    
    Returns:
        dict: Prediction result with class, probabilities, and explanation
    """
    logger.info(f"Single prediction requested with {len(feature_values)} features")
    
    # Validate input length
    if len(feature_values) != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} features, got {len(feature_values)}"
        )
    
    # Create DataFrame with correct feature order
    X = pd.DataFrame([feature_values], columns=feature_names)
    
    prediction, probabilities = predict(model, X)
    
    pred_class = int(prediction[0])
    # sklearn breast cancer dataset: 0 = malignant, 1 = benign
    # Probability: index 0 = P(malignant), index 1 = P(benign)
    prob_malignant = float(probabilities[0][0])  # Class 0 = Malignant
    prob_benign = float(probabilities[0][1])  # Class 1 = Benign
    
    # sklearn target_names are ['malignant', 'benign']
    # Our class_names mapping: 0 = Malignant, 1 = Benign
    class_names = ['Malignant', 'Benign']
    predicted_class_name = class_names[pred_class]
    
    result = {
        'prediction': pred_class,
        'predicted_class': predicted_class_name,
        'probability_benign': prob_benign,
        'probability_malignant': prob_malignant,
        'confidence': float(max(prob_benign, prob_malignant)),
        'explanation': (
            f"The model predicts '{predicted_class_name}' with "
            f"{max(prob_benign, prob_malignant) * 100:.2f}% confidence. "
            f"Benign probability: {prob_benign * 100:.2f}%, "
            f"Malignant probability: {prob_malignant * 100:.2f}%."
        )
    }
    
    logger.info(f"Prediction result: {result}")
    return result


def get_feature_importance(model, feature_names):
    """
    Extract feature importance from the model if available.
    
    Args:
        model: Trained model pipeline
        feature_names: List of feature names
    
    Returns:
        dict or None: Feature importance dictionary
    """
    try:
        # Try to access the underlying estimator's feature_importances_
        if hasattr(model, 'named_steps'):
            # It's a pipeline
            classifier = model.named_steps.get('classifier', None)
            if classifier is None:
                # Try to find the last step
                steps = list(model.named_steps.values())
                classifier = steps[-1]
        else:
            classifier = model
        
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            return dict(zip(feature_names, importances))
        elif hasattr(classifier, 'coef_'):
            importances = np.abs(classifier.coef_[0])
            return dict(zip(feature_names, importances))
        else:
            logger.warning("Model does not support feature importance extraction.")
            return None
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")
        return None