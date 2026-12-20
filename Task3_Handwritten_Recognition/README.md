# ✍️ CodeAlpha_Handwritten_Recognition
## Project 02 – Handwritten Character Recognition System

An end-to-end Machine Learning and Deep Learning web application developed for the CodeAlpha ML Internship. The project builds and deploys an intelligent Convolutional Neural Network (CNN) to recognize handwritten digits ($0-9$) using uploaded images.

---

## 🚀 Project Overview & Objectives
- **Core Goal:** Recognize handwritten digits from $0$ to $9$ with high accuracy using deep learning.
- **Dataset:** Official MNIST database loaded via TensorFlow/Keras (60,000 training, 10,000 testing images).
- **Preprocessing:** Advanced grayscale conversion, background inversion/normalization, contour bounding-box isolation, and $28 \times 28$ resizing.
- **Model:** Deep CNN with Convolutional layers, ReLU activation, Batch Normalization, Max Pooling, Dropout, and Softmax classification.
- **Web Interface:** Modern, professional Streamlit dashboard featuring Home, Digit Recognition, Model Performance, and About sections.

---

## 🛠️ Technology Stack
- **Python 3.10+**
- **TensorFlow / Keras 2.x/3.x**
- **NumPy & Pandas**
- **Scikit-learn**
- **OpenCV & Pillow**
- **Matplotlib & Seaborn**
- **Streamlit**

---

## 📁 Repository Structure
```
CodeAlpha_Handwritten_Recognition/
├── app.py                      # Streamlit interactive web dashboard
├── train.py                    # CNN model training script with callbacks
├── preprocessing.py            # Robust image preprocessing pipeline
├── model_utils.py              # MNIST dataset loader & normalization
├── evaluate.py                 # Evaluation metrics & visualization generator
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules
├── models/
│   └── mnist_cnn_model.keras   # Saved best trained CNN weights
├── reports/
│   ├── evaluation_metrics.json # Exact test evaluation results
│   ├── training_history.json   # Training & validation history
│   └── evaluation_plots/       # Confusion matrix & accuracy/loss plots
├── samples/                    # Sample handwritten digit images
├── screenshots/                # Application screenshots
└── tests/
    └── test_app.py             # Automated pytest suite
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/CodeAlpha_Handwritten_Recognition.git
   cd CodeAlpha_Handwritten_Recognition
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏋️ Training & Evaluation Instructions

1. **Train the CNN Model:**
   ```bash
   python train.py
   ```
   *(Early stopping and model checkpointing will save the best model weights to `models/mnist_cnn_model.keras`)*

2. **Run Model Evaluation & Generate Reports:**
   ```bash
   python evaluate.py
   ```

3. **Run Automated Tests:**
   ```bash
   pytest tests/test_app.py
   ```

---

## 🚀 Launching the Streamlit Web App

Launch the interactive dashboard:
```bash
streamlit run app.py
```
Open your local browser at: **`http://localhost:8501`**

---

## 📊 Actual Evaluation Results

- **Test Accuracy:** `98.76%`
- **Precision (Weighted):** `0.9877`
- **Recall (Weighted):** `0.9876`
- **F1-Score (Weighted):** `0.9876`

---

## ⚠️ Limitations & Future Scope
- **Limitations:** Performance can degrade on heavily distorted or cursive handwritten inputs with poor lighting contrast.
- **Future Scope:** Extend to full alphanumeric character recognition ($A-Z, a-z$) and integrate live canvas drawing.

---
*Developed for CodeAlpha ML Internship.*
