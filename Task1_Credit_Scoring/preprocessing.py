import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

def get_preprocessing_pipeline(categorical_features, numerical_features):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    return preprocessor

def prepare_data(data_path='Task1_Credit_Scoring/data/german_credit.csv'):
    df = pd.read_csv(data_path)
    
    # Target column is 'class'
    target = 'class'
    X = df.drop(columns=[target])
    y = df[target].apply(lambda x: 1 if x == 'good' else 0)
    
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    numerical_features = X.select_dtypes(exclude=['object']).columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    preprocessor = get_preprocessing_pipeline(categorical_features, numerical_features)
    
    # Fit on training data only
    preprocessor.fit(X_train)
    
    joblib.dump(preprocessor, 'Task1_Credit_Scoring/models/preprocessor.joblib')
    
    return X_train, X_test, y_train, y_test, preprocessor

if __name__ == "__main__":
    prepare_data()
    print("Preprocessing completed.")
