import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

st.set_page_config(page_title="CodeAlpha Credit Scoring", page_icon="🏦", layout="wide")
st.markdown("<style>.main{padding:2rem;}</style>", unsafe_allow_html=True)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Overview", "Dataset", "Models", "Predict", "About"])

import os

@st.cache_resource
def load_assets():
    try:
        model_path = 'models/best_model.joblib' if os.path.exists('models/best_model.joblib') else 'Task1_Credit_Scoring/models/best_model.joblib'
        prep_path = 'models/preprocessor.joblib' if os.path.exists('models/preprocessor.joblib') else 'Task1_Credit_Scoring/models/preprocessor.joblib'
        model = joblib.load(model_path)
        preprocessor = joblib.load(prep_path)
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

model, preprocessor = load_assets()

if page == "Home":
    st.title("🏦 CodeAlpha Credit Scoring Model")
    st.header("Predicting Individual Creditworthiness")
    st.markdown("""
    This project predicts creditworthiness using the German Credit Dataset from UCI/OpenML. 
    Multiple models are trained and compared to identify the best performer for credit risk assessment.
    """)
    if st.button("Run Training & Evaluation"):
        import subprocess
        script_prefix = "" if os.path.exists("train.py") else "Task1_Credit_Scoring/"
        with st.spinner("Training models..."):
            result = subprocess.run(["python", f"{script_prefix}train.py"], capture_output=True, text=True)
            st.text(result.stdout)
            if result.returncode != 0:
                st.error(result.stderr)
        with st.spinner("Evaluating models..."):
            result2 = subprocess.run(["python", f"{script_prefix}evaluate.py"], capture_output=True, text=True)
            st.text(result2.stdout)
            if result2.returncode != 0:
                st.error(result2.stderr)

elif page == "Overview":
    st.title("📋 Project Overview")
    st.markdown("**Problem Statement:** Predict creditworthiness using historical financial data.")
    st.markdown("**Objectives:** Compare Logistic Regression, Decision Tree, and Random Forest models. Deploy a Streamlit dashboard for credit risk prediction.")
    st.markdown("**Dataset:** German Credit Dataset (UCI/OpenML, 1000 records, 20 features)")
    st.markdown("**Algorithms:** Logistic Regression, Decision Tree, Random Forest")
    st.markdown("**Best Model:** Random Forest with ROC-AUC: 0.8250")

elif page == "Dataset":
    st.title("📊 Dataset Insights")
    import pandas as pd
    data_path = 'data/german_credit.csv' if os.path.exists('data/german_credit.csv') else 'Task1_Credit_Scoring/data/german_credit.csv'
    df = pd.read_csv(data_path)
    st.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    st.write("Class distribution:")
    st.write(df['class'].value_counts())
    st.write("Features:", df.columns.tolist())

elif page == "Models":
    st.title("📈 Model Performance")
    import json
    try:
        metrics_path = 'reports/model_metrics.json' if os.path.exists('reports/model_metrics.json') else 'Task1_Credit_Scoring/reports/model_metrics.json'
        plot_path = 'reports/evaluation_plots/roc_curves.png' if os.path.exists('reports/evaluation_plots/roc_curves.png') else 'Task1_Credit_Scoring/reports/evaluation_plots/roc_curves.png'
        with open(metrics_path) as f:
            metrics = json.load(f)
        st.dataframe(pd.DataFrame(metrics).T)
        st.image(plot_path, caption="ROC Curves Comparison")
    except Exception as e:
        st.error(f"Error loading metrics: {e}")

elif page == "Predict":
    st.title("💳 Credit Risk Prediction")
    if model and preprocessor:
        st.markdown("Enter financial attributes below to receive a creditworthiness prediction.")
        
        # Load dataset to get feature names and categories
        data_path = 'data/german_credit.csv' if os.path.exists('data/german_credit.csv') else 'Task1_Credit_Scoring/data/german_credit.csv'
        df = pd.read_csv(data_path)
        X = df.drop(columns=['class'])
        categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        numerical_features = X.select_dtypes(exclude=['object']).columns.tolist()

        with st.form("prediction_form"):
            st.subheader("Financial and Personal Attributes")
            col1, col2 = st.columns(2)
            
            input_data = {}
            
            # Numerical features
            for i, feat in enumerate(numerical_features):
                with col1 if i % 2 == 0 else col2:
                    min_val = int(X[feat].min())
                    max_val = int(X[feat].max())
                    mean_val = int(X[feat].mean())
                    input_data[feat] = st.number_input(
                        feat.replace('_', ' ').title(), 
                        min_value=min_val, 
                        max_value=max_val, 
                        value=mean_val
                    )
            
            # Categorical features
            for i, feat in enumerate(categorical_features):
                with col1 if i % 2 == 0 else col2:
                    options = X[feat].unique().tolist()
                    input_data[feat] = st.selectbox(
                        feat.replace('_', ' ').title(), 
                        options=options
                    )
            
            submit = st.form_submit_button("Predict Credit Risk", use_container_width=True)
            
        if submit:
            try:
                # Create DataFrame from inputs
                input_df = pd.DataFrame([input_data])
                
                # The model is a pipeline, so it handles preprocessing!
                prediction = model.predict(input_df)[0]
                probabilities = model.predict_proba(input_df)[0]
                
                # Display Results
                st.markdown("---")
                if prediction == 1:
                    st.success(f"### ✅ Prediction: Good Credit Risk")
                    confidence = probabilities[1] * 100
                else:
                    st.error(f"### ⚠️ Prediction: Bad Credit Risk")
                    confidence = probabilities[0] * 100
                
                st.write(f"**Model Confidence:** {confidence:.2f}%")
                
                col1, col2 = st.columns(2)
                col1.metric("Good Risk Probability", f"{probabilities[1]*100:.2f}%")
                col2.metric("Bad Risk Probability", f"{probabilities[0]*100:.2f}%")
                
                st.warning("⚠️ **Disclaimer**: This prediction is for demonstration purposes only.")
            except Exception as e:
                st.error(f"Error making prediction: {e}")
    else:
        st.warning("Please run training first.")

elif page == "About":
    st.title("ℹ️ About")
    st.markdown("CodeAlpha ML Internship Project - Credit Scoring Model")
    st.markdown("Built with Python, Scikit-learn, and Streamlit.")
    st.markdown("""
    - **Data**: German Credit Dataset from OpenML (ID: 31)
    - **Models Trained**: Logistic Regression, Decision Tree, Random Forest
    - **Best Model**: Random Forest (ROC-AUC: 0.825)
    - **Preprocessing**: One-hot encoding for categorical, StandardScaler for numerical
    - **Evaluation Metrics**: Accuracy, Precision, Recall, F1 Score, ROC-AUC, Confusion Matrix, ROC Curve
    """)