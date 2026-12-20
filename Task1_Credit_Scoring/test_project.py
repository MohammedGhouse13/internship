import os
import joblib
import pandas as pd
import numpy as np

def test_model_loading():
    model_path = 'Task1_Credit_Scoring/models/best_model.joblib'
    preprocessor_path = 'Task1_Credit_Scoring/models/preprocessor.joblib'
    
    assert os.path.exists(model_path), "Model file not found"
    assert os.path.exists(preprocessor_path), "Preprocessor file not found"
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    
    print("Models loaded successfully.")
    return model, preprocessor

def test_prediction_pipeline():
    model, preprocessor = test_model_loading()
    
    # Let's load the data to get correct column names
    df = pd.read_csv('Task1_Credit_Scoring/data/german_credit.csv')
    X = df.drop(columns=['class'])
    
    sample_input = X.iloc[[0]] # Use first row (20 features)
    
    # The model loaded from best_model.joblib is the FULL PIPELINE
    # which includes the preprocessor. So we should pass raw X to it.
    
    # Predict directly using the pipeline
    prediction = model.predict(sample_input)
    probabilities = model.predict_proba(sample_input)
    
    assert len(prediction) == 1, "Prediction failed"
    assert probabilities.shape == (1, 2), "Probabilities shape incorrect"
    
    print(f"Prediction: {prediction[0]}, Probabilities: {probabilities[0]}")
    print("Prediction pipeline test passed.")

if __name__ == "__main__":
    try:
        test_prediction_pipeline()
        print("\nAll tests passed successfully!")
    except Exception as e:
        print(f"\nTests failed: {e}")
        exit(1)
