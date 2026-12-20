import os
import sys
import streamlit as st
import numpy as np
import pandas as pd
import json
from PIL import Image
import tensorflow as tf

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from preprocessing import preprocess_image

st.set_page_config(
    page_title="Handwritten Digit Recognition | CodeAlpha ML",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1e3a8a; font-weight: 800; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.2rem; color: #475569; font-weight: 500; margin-bottom: 2rem; }
    .metric-card { background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%); color: white; padding: 1.5rem; border-radius: 0.75rem; text-align: center; }
    .prediction-banner { background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 1.5rem; border-radius: 0.75rem; text-align: center; font-size: 2rem; font-weight: bold; margin-bottom: 1.5rem; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_trained_model():
    model_path = os.path.join(current_dir, "models", "mnist_cnn_model.keras")
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

# Sidebar navigation
st.sidebar.markdown("### ✍️ CodeAlpha ML Internship")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["🏠 Home", "🔍 Digit Recognition", "📊 Model Performance", "ℹ️ About"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Project:** Handwritten Recognition")
st.sidebar.markdown("**Tech Stack:** TensorFlow, Keras, Streamlit")

# Load model
model = load_trained_model()


# Page routing
if page == "🏠 Home":
    st.markdown('<p class="main-header">✍️ Handwritten Character Recognition System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">CodeAlpha Machine Learning Internship – Project 02</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        ### 🎯 Project Objective
        Develop an intelligent handwritten digit recognition system using a Convolutional Neural Network (CNN).
        Recognize handwritten digits from 0 to 9 using uploaded images.
        """)
        st.markdown("""
        ### 🛠️ Technology Stack
        - Python & TensorFlow / Keras
        - NumPy, Pandas, Scikit-learn
        - Matplotlib & Seaborn, OpenCV, Pillow
        - Streamlit
        """)
    with col2:
        st.markdown("""
        ### 🔄 How the System Works
        1. **Upload Image:** User uploads handwritten digit (JPG/PNG).
        2. **Preprocessing:** Grayscale conversion, background standardization, contour bounding-box cropping, and resizing to $28 \\times 28$.
        3. **CNN Inference:** Forward pass through trained convolutional layers.
        4. **Prediction:** Display predicted digit and probability distribution.
        """)
    st.markdown("---")
    st.info("🚀 Head to **Digit Recognition** in the sidebar to test custom handwritten digits!")

elif page == "🔍 Digit Recognition":
    st.markdown('<p class="main-header">🔍 Handwritten Digit Recognition</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload a handwritten digit image for real-time CNN classification.</p>', unsafe_allow_html=True)

    if model is None:
        st.error("⚠️ Trained model not found. Please run `python train.py` first.")
    else:
        uploaded_file = st.file_uploader("Upload handwritten digit image", type=["jpg", "jpeg", "png"])
        if uploaded_file is not None:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("#### 📷 Uploaded Image")
                try:
                    original_image = Image.open(uploaded_file)
                    st.image(original_image, use_container_width=True)
                except Exception as e:
                    st.error(f"Error: {e}")
                    original_image = None

            if original_image is not None:
                try:
                    tensor, pil_img = preprocess_image(original_image)
                    with col2:
                        st.markdown("#### ⚙️ Processed ($28\\times28$)")
                        st.image(pil_img, use_container_width=True, clamp=True, output_format="PNG")

                    preds = model.predict(np.expand_dims(tensor, axis=0))[0]
                    pred_digit = int(np.argmax(preds))
                    conf = float(preds[pred_digit] * 100)

                    with col3:
                        st.markdown("#### 🎯 Prediction")
                        st.markdown(f'<div class="prediction-banner">Digit: {pred_digit}<br><span style="font-size:1.1rem">Confidence: {conf:.2f}%</span></div>', unsafe_allow_html=True)

                    st.markdown("---")
                    st.markdown("### 📊 Probability Distribution (0-9)")
                    prob_df = pd.DataFrame({"Digit": [str(i) for i in range(10)], "Probability": preds * 100})
                    st.bar_chart(prob_df.set_index("Digit"), color="#2563eb", height=280)
                except Exception as ex:
                    st.error(f"Processing error: {ex}")

elif page == "📊 Model Performance":
    st.markdown('<p class="main-header">📊 Model Performance & Evaluation</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Evaluation results on the official MNIST test dataset.</p>', unsafe_allow_html=True)

    m_path = os.path.join(current_dir, "reports", "evaluation_metrics.json")
    if os.path.exists(m_path):
        with open(m_path, "r") as f:
            m = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Test Accuracy", f"{m['test_accuracy']*100:.2f}%")
        c2.metric("Precision", f"{m['precision']*100:.4f}")
        c3.metric("Recall", f"{m['recall']*100:.4f}")
        c4.metric("F1-Score", f"{m['f1_score']*100:.4f}")

        st.markdown("---")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### 📉 Confusion Matrix")
            cm_p = os.path.join(current_dir, "reports", "evaluation_plots", "confusion_matrix.png")
            if os.path.exists(cm_p):
                st.image(cm_p, use_container_width=True)
        with col_b:
            st.markdown("### 📋 Classification Report")
            st.text(m['classification_report'])

        st.markdown("---")
        st.markdown("### 📈 Training & Validation Curves")
        ca, cb = st.columns(2)
        with ca:
            ap = os.path.join(current_dir, "reports", "evaluation_plots", "accuracy_plot.png")
            if os.path.exists(ap):
                st.image(ap, use_container_width=True, caption="Accuracy Curves")
        with cb:
            lp = os.path.join(current_dir, "reports", "evaluation_plots", "loss_plot.png")
            if os.path.exists(lp):
                st.image(lp, use_container_width=True, caption="Loss Curves")
    else:
        st.warning("Evaluation metrics not found. Run `evaluate.py` first.")

elif page == "ℹ️ About":
    st.markdown('<p class="main-header">ℹ️ About the Project</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Technical specifications and CNN architecture.</p>', unsafe_allow_html=True)
    st.markdown("""
    ### 📦 Dataset
    - Official MNIST handwritten digit dataset (60k train, 10k test).
    - $28 \\times 28$ grayscale images normalized to $[0, 1]$.

    ### 🏗️ CNN Architecture
    - Two convolutional blocks with BatchNormalization, MaxPooling2D, and Dropout.
    - Fully connected dense layers with Softmax output for 10 digit classes.

    ### 🚀 Future Scope
    - Extend to full alphanumeric character recognition.
    - Add real-time canvas drawing in Streamlit.
    """)