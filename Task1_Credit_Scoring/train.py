import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from preprocessing import prepare_data

def train_models():
    X_train, X_test, y_train, y_test, preprocessor = prepare_data()
    
    models = {
        'LogisticRegression': LogisticRegression(),
        'DecisionTree': DecisionTreeClassifier(),
        'RandomForest': RandomForestClassifier()
    }
    
    best_model = None
    best_score = 0
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                  ('classifier', model)])
        pipeline.fit(X_train, y_train)
        
        score = pipeline.score(X_test, y_test)
        print(f"{name} accuracy: {score:.4f}")
        
        if score > best_score:
            best_score = score
            best_model = pipeline
            
    joblib.dump(best_model, 'Task1_Credit_Scoring/models/best_model.joblib')
    print("Best model saved.")

if __name__ == "__main__":
    from sklearn.pipeline import Pipeline
    train_models()
