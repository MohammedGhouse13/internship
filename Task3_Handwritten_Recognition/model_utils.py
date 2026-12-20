import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, utils

def load_mnist_data():
    """
    Load official MNIST dataset from TensorFlow / Keras.
    Returns normalized training and testing data.
    """
    (X_train, y_train), (X_test, y_test) = datasets.mnist.load_data()
    
    # Normalize pixel values to range [0, 1]
    X_train = X_train.astype('float32') / 255.0
    X_test = X_test.astype('float32') / 255.0
    
    # Reshape to include channel dimension (28, 28, 1)
    X_train = np.expand_dims(X_train, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)
    
    # Prepare validation split (e.g. last 10,000 of training data)
    val_split = 10000
    X_val = X_train[-val_split:]
    y_val = y_train[-val_split:]
    X_train_sub = X_train[:-val_split]
    y_train_sub = y_train[:-val_split]
    
    return (X_train_sub, y_train_sub), (X_val, y_val), (X_test, y_test)
