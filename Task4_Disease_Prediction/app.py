"""
Gradio Web Application
Professional dashboard for Breast Cancer Disease Prediction.
Five tabs: Home, Data Exploration, Model Performance, Disease Prediction, About.
"""
import logging
import os
import sys
import json

import numpy as np
import pandas as pd
import gradio as gr

sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_breast_cancer_data, get_dataset_info
from preprocessing import preprocess_pipeline
from model_utils import (
    load_model, predict_single, get_feature_importance,
    MODEL_PATH
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

METRICS_PATH = os.path.join(os.path.dirname(__file__), 'reports', 'model_metrics.json')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'reports', 'evaluation_plots')

FEATURE_NAMES = []


def init_globals():
    global FEATURE_NAMES
    try:
        X, y, feature_names, target_names, _ = load_breast_cancer_data()
        FEATURE_NAMES = list(feature_names)
    except Exception as e:
        logger.error(f"Failed to init globals: {e}")


def get_sample_data(sample_type="benign"):
    try:
        X, y, feature_names, target_names, _ = load_breast_cancer_data()
        # sklearn target: 0 = malignant, 1 = benign
        if sample_type == "benign":
            idx = int(np.where(y == 1)[0][0])  # y==1 is benign
        else:
            idx = int(np.where(y == 0)[0][0])  # y==0 is malignant
        sample = X.iloc[idx].to_dict()
        # Convert to display format
        actual = "Benign" if y.iloc[idx] == 1 else "Malignant"
        return sample, actual
    except Exception as e:
        logger.error(f"Failed to get sample: {e}")
        return {}, "Unknown"


# ---------------------------------------------------------------------------
# Tab 1: Home
# ---------------------------------------------------------------------------
def home_tab():
    md = """
# 🏥 Disease Prediction from Medical Data

## Breast Cancer Classification (Benign vs Malignant)

**Organization:** CodeAlpha – Machine Learning Internship  
**Project:** Disease Prediction from Medical Data  
**Dataset:** Breast Cancer Wisconsin Diagnostic (Scikit-learn)

---

## Objectives
- Classify breast cancer diagnostic data into **Benign** or **Malignant**
- Train and compare multiple ML algorithms
- Provide both CLI and web-based interfaces for prediction
- Demonstrate complete ML pipeline: data loading, preprocessing, training, evaluation, and deployment

---

## Technology Stack
| Component | Technology |
|-----------|------------|
| Language | Python 3.x |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Web Interface | Gradio |
| Model Serialization | Joblib |
| Logging | Python Logging |
| Testing | Pytest |

---

## Dataset Information
The Breast Cancer Wisconsin Diagnostic dataset contains 569 samples with 30 numerical features computed from digitized images of fine needle aspirates (FNA) of breast masses. Features describe characteristics of the cell nuclei such as radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

**Target Classes:**
- **0: Benign** (non-cancerous)
- **1: Malignant** (cancerous)

---

## Working Methodology
1. **Data Loading**: Load the Breast Cancer Wisconsin Diagnostic dataset
2. **Data Exploration**: Analyze features, check for missing values and duplicates
3. **Preprocessing**: Split data (stratified) and scale features using StandardScaler
4. **Model Training**: Train Logistic Regression, Random Forest, and SVM
5. **Model Evaluation**: Compare accuracy, precision, recall, F1-score, ROC-AUC
6. **Prediction**: Use the best model for classification with probability scores

---

⚠️ **Educational Disclaimer:** This project is strictly an educational demonstration and is NOT a medical diagnostic tool. Always consult qualified healthcare professionals for medical advice.
"""
    return gr.Markdown(md)


# ---------------------------------------------------------------------------
# Tab 2: Data Exploration
# ---------------------------------------------------------------------------
def data_exploration_tab():
    with gr.Column():
        gr.Markdown("## 📊 Data Exploration")

        with gr.Row():
            btn_load = gr.Button("Load Dataset Info", variant="primary")
            btn_corr = gr.Button("Show Correlation Heatmap", variant="secondary")

        dataset_info_display = gr.JSON(label="Dataset Summary")
        shape_display = gr.Textbox(label="Dataset Shape")
        missing_display = gr.Textbox(label="Missing Values Report")
        class_dist_display = gr.JSON(label="Class Distribution")
        stats_display = gr.DataFrame(label="Statistical Summary")
        corr_plot = gr.Image(label="Correlation Heatmap")

        def load_info():
            try:
                X, y, feature_names, target_names, _ = load_breast_cancer_data()
                info = get_dataset_info(X, y, feature_names, target_names)
                return (
                    json.dumps(info, indent=2, default=str),
                    f"{info['n_samples']} samples × {info['n_features']} features",
                    f"Missing: {info['missing_values']}, Duplicates: {info['duplicate_rows']}",
                    info['class_distribution'],
                    pd.DataFrame(info['statistical_summary']),
                    None
                )
            except Exception as e:
                logger.error(f"Data exploration error: {e}")
                return str(e), "", "", {}, pd.DataFrame(), None

        def show_correlation():
            try:
                X, y, feature_names, target_names, _ = load_breast_cancer_data()
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                import seaborn as sns

                plt.figure(figsize=(12, 10))
                corr = X.corr()
                sns.heatmap(corr, cmap='coolwarm', center=0, square=True,
                            linewidths=0.5, cbar_kws={"shrink": 0.8})
                plt.title('Feature Correlation Heatmap')
                plt.tight_layout()

                plot_path = os.path.join(PLOTS_DIR, 'correlation_heatmap.png')
                os.makedirs(PLOTS_DIR, exist_ok=True)
                plt.savefig(plot_path, dpi=150, bbox_inches='tight')
                plt.close()
                return plot_path
            except Exception as e:
                logger.error(f"Correlation plot error: {e}")
                return None

        btn_load.click(
            fn=load_info,
            outputs=[dataset_info_display, shape_display, missing_display,
                     class_dist_display, stats_display, corr_plot]
        )
        btn_corr.click(
            fn=show_correlation,
            outputs=corr_plot
        )

    return gr.Column()


# ---------------------------------------------------------------------------
# Tab 3: Model Performance
# ---------------------------------------------------------------------------
def model_performance_tab():
    with gr.Column():
        gr.Markdown("## 🎯 Model Performance")

        with gr.Row():
            btn_eval = gr.Button("Load Model Metrics", variant="primary")

        metrics_display = gr.JSON(label="Model Metrics")
        confusion_matrix_plot = gr.Image(label="Confusion Matrix")
        roc_plot = gr.Image(label="ROC Curve")
        comparison_plot = gr.Image(label="Feature Importance / Comparison")

        def load_metrics():
            try:
                if os.path.exists(METRICS_PATH):
                    with open(METRICS_PATH, 'r') as f:
                        metrics = json.load(f)
                    return json.dumps(metrics, indent=2)
                else:
                    return "No metrics found. Please train models first."
            except Exception as e:
                logger.error(f"Metrics load error: {e}")
                return str(e)

        def load_plots():
            cm_path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')
            roc_path = os.path.join(PLOTS_DIR, 'roc_curve.png')
            fi_path = os.path.join(PLOTS_DIR, 'feature_importance.png')
            return (cm_path if os.path.exists(cm_path) else None,
                    roc_path if os.path.exists(roc_path) else None,
                    fi_path if os.path.exists(fi_path) else None)

        btn_eval.click(
            fn=load_metrics,
            outputs=metrics_display
        )
        btn_eval.click(
            fn=load_plots,
            outputs=[confusion_matrix_plot, roc_plot, comparison_plot]
        )

    return gr.Column()


# ---------------------------------------------------------------------------
# Tab 4: Disease Prediction
# ---------------------------------------------------------------------------
def disease_prediction_tab():
    with gr.Column():
        gr.Markdown("## 🔬 Disease Prediction")

        feature_inputs = []
        with gr.Group():
            gr.Markdown("### Enter Patient Feature Values")
            for i in range(0, len(FEATURE_NAMES), 3):
                with gr.Row():
                    for j in range(3):
                        if i + j < len(FEATURE_NAMES):
                            fname = FEATURE_NAMES[i + j]
                            inp = gr.Number(label=fname, value=0.0, precision=4)
                            feature_inputs.append(inp)

        with gr.Row():
            btn_load_benign = gr.Button("Load Benign Sample", variant="secondary")
            btn_load_malignant = gr.Button("Load Malignant Sample", variant="secondary")
            btn_predict = gr.Button("Predict", variant="primary", size="lg")
            btn_reset = gr.Button("Reset", variant="secondary")

        with gr.Row():
            pred_result = gr.Textbox(label="Predicted Classification", interactive=False)
            prob_benign = gr.Number(label="Benign Probability", interactive=False)
            prob_malignant = gr.Number(label="Malignant Probability", interactive=False)

        confidence_display = gr.Textbox(label="Confidence", interactive=False)
        explanation_display = gr.Textbox(label="Explanation", interactive=False, lines=4)
        disclaimer = gr.Markdown("""
⚠️ **Educational Disclaimer:** This prediction is generated by a machine learning model for educational purposes only. It is NOT a medical diagnosis. Please consult a qualified healthcare professional for medical advice.
""")

        def load_sample(sample_type):
            sample, actual = get_sample_data(sample_type)
            values = []
            for fname in FEATURE_NAMES:
                values.append(sample.get(fname, 0.0))
            return values

        def reset_fields():
            return [0.0] * len(FEATURE_NAMES)

        def predict_disease(*args):
            values = list(args)
            try:
                if not os.path.exists(MODEL_PATH):
                    return ("Model not trained. Please train first.", 0.0, 0.0,
                            "N/A", "No trained model available.")

                model = load_model(MODEL_PATH)
                result = predict_single(model, values, FEATURE_NAMES)

                logger.info(f"Gradio prediction: {result['predicted_class']} "
                           f"(Benign: {result['probability_benign']:.4f}, "
                           f"Malignant: {result['probability_malignant']:.4f})")

                return (
                    result['predicted_class'],
                    result['probability_benign'],
                    result['probability_malignant'],
                    f"{result['confidence'] * 100:.2f}%",
                    result['explanation']
                )
            except Exception as e:
                logger.error(f"Prediction error: {e}")
                return (f"Error: {e}", 0.0, 0.0, "N/A", str(e))

        btn_load_benign.click(
            fn=lambda: load_sample("benign"),
            outputs=feature_inputs
        )
        btn_load_malignant.click(
            fn=lambda: load_sample("malignant"),
            outputs=feature_inputs
        )
        btn_predict.click(
            fn=predict_disease,
            inputs=feature_inputs,
            outputs=[pred_result, prob_benign, prob_malignant,
                     confidence_display, explanation_display]
        )
        btn_reset.click(
            fn=reset_fields,
            outputs=feature_inputs
        )

    return gr.Column()


# ---------------------------------------------------------------------------
# Tab 5: About
# ---------------------------------------------------------------------------
def about_tab():
    md = """
# ℹ️ About

## Algorithms Used
1. **Logistic Regression** - Linear classification algorithm with probabilistic output
2. **Random Forest Classifier** - Ensemble of decision trees for robust classification
3. **Support Vector Machine (SVM)** - Maximum margin classifier with RBF kernel

## Dataset
**Breast Cancer Wisconsin Diagnostic Dataset** from Scikit-learn
- 569 samples, 30 features
- Binary classification: Benign (0) vs Malignant (1)
- Features derived from digitized images of fine needle aspirates

## Project Architecture
```
Task4_Disease_Prediction/
├── app.py              # Gradio web interface
├── cli.py              # Command-line interface
├── train.py            # Model training script
├── data_loader.py      # Dataset loading
├── preprocessing.py    # Data preprocessing
├── model_utils.py      # Shared prediction engine
├── evaluate.py         # Evaluation and plotting
├── requirements.txt    # Dependencies
├── README.md           # Documentation
├── models/             # Saved model artifacts
├── reports/            # Metrics and plots
├── logs/               # Application logs
└── tests/              # Pytest test suite
```

## Limitations
- Educational demonstration only, not for clinical use
- Dataset is from 1995 and may not reflect current medical standards
- Model performance depends on data quality and preprocessing

## Future Scope
- Integrate with electronic health record systems
- Add more classification algorithms
- Implement model explainability (SHAP, LIME)
- Add patient data encryption and privacy features

## Ethical Considerations
- This tool is for educational purposes only
- Predictions should never replace professional medical advice
- Model bias and fairness should be evaluated before clinical use
- Patient data privacy must be respected in any deployment
"""
    return gr.Markdown(md)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def create_app():
    init_globals()

    with gr.Blocks(title="Disease Prediction - Breast Cancer Classification") as app:
        gr.Markdown("# 🏥 Disease Prediction System")
        gr.Markdown("Breast Cancer Classification - CodeAlpha ML Internship")

        with gr.Tabs():
            with gr.TabItem("🏠 Home"):
                home_tab()

            with gr.TabItem("📊 Data Exploration"):
                data_exploration_tab()

            with gr.TabItem("🎯 Model Performance"):
                model_performance_tab()

            with gr.TabItem("🔬 Disease Prediction"):
                disease_prediction_tab()

            with gr.TabItem("ℹ️ About"):
                about_tab()

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)