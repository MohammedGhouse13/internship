import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml

def load_data():
    """Load German Credit dataset."""
    # Fetching dataset from OpenML
    # Dataset ID 31 is German Credit
    try:
        credit_data = fetch_openml(data_id=31, as_frame=True, parser='auto')
        df = credit_data.frame
        print("Dataset loaded successfully.")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

if __name__ == "__main__":
    df = load_data()
    if df is not None:
        df.to_csv('Task1_Credit_Scoring/data/german_credit.csv', index=False)
        print("Dataset saved to Task1_Credit_Scoring/data/german_credit.csv")
