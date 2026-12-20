import os
import sys
import pytest
import numpy as np
from PIL import Image

# Add root folder and subfolder to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)
sys.path.insert(0, current_dir)

from model_utils import load_mnist_data
from preprocessing import preprocess_image
from train import build_cnn_model

def test_dataset_loading():
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_mnist_data()
    assert X_train.shape[1:] == (28, 28, 1)
    assert X_test.shape[1:] == (28, 28, 1)
    assert len(X_train) > 0
    assert len(X_test) > 0
    assert np.min(X_train) >= 0.0 and np.max(X_train) <= 1.0

def test_model_architecture():
    model = build_cnn_model(input_shape=(28, 28, 1), num_classes=10)
    assert model.output_shape == (None, 10)

def test_image_preprocessing():
    # Create a test image with a white digit on black background
    arr = np.zeros((100, 100), dtype=np.uint8)
    arr[30:70, 40:60] = 255 # draw a vertical block
    img = Image.fromarray(arr)
    
    processed_arr, resized_img = preprocess_image(img, target_size=(28, 28))
    assert processed_arr.shape == (28, 28, 1)
    assert np.min(processed_arr) >= 0.0 and np.max(processed_arr) <= 1.0
    assert isinstance(resized_img, Image.Image)
    assert resized_img.size == (28, 28)

def test_invalid_image_handling():
    # Test blank image handling
    blank_arr = np.ones((50, 50), dtype=np.uint8) * 128
    blank_img = Image.fromarray(blank_arr)
    
    try:
        preprocess_image(blank_img)
        assert False, "Should have raised ValueError for blank image"
    except ValueError as e:
        assert "blank" in str(e).lower() or "uniform" in str(e).lower()

