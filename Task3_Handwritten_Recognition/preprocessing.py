import numpy as np
from PIL import Image, ImageOps
import cv2

def preprocess_image(image_file_or_path, target_size=(28, 28)):
    """
    Robust image preprocessing module for handwritten digit recognition:
    - Accepts PIL Image, numpy array, uploaded file or file path.
    - Converts to grayscale.
    - Detects and crops digit region (bounding box centering).
    - Resizes to target_size (default 28x28).
    - Normalizes pixel values [0, 1].
    - Handles black/white backgrounds (ensures digit is white on black background like MNIST).
    - Handles unsuitable or blank images gracefully.
    """
    try:
        # Load image
        if isinstance(image_file_or_path, (str, bytes)):
            img = Image.open(image_file_or_path)
        elif hasattr(image_file_or_path, "read"):
            img = Image.open(image_file_or_path)
        elif isinstance(image_file_or_path, Image.Image):
            img = image_file_or_path
        elif isinstance(image_file_or_path, np.ndarray):
            img = Image.fromarray(image_file_or_path.astype('uint8'))
        else:
            raise ValueError("Unsupported image format/type.")

        # Convert to grayscale
        img = img.convert('L')
        
        # Check if image is blank / uniform
        img_np = np.array(img)
        if np.std(img_np) < 2.0:
            raise ValueError("Image appears to be blank or uniform. Please provide a handwritten digit.")

        # Determine background color (check corners)
        corners = [img_np[0,0], img_np[0,-1], img_np[-1,0], img_np[-1,-1]]
        avg_corner = np.mean(corners)
        
        # MNIST has black background (0) and white digit (255).
        # If image has white background (avg_corner > 127), invert it.
        if avg_corner > 127:
            img = ImageOps.invert(img)
            img_np = np.array(img)

        # Thresholding to isolate digit
        _, thresh = cv2.threshold(img_np, 40, 255, cv2.THRESH_BINARY)
        
        # Find contours of the digit
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find largest contour by area
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            
            if area > 10:  # Minimum pixel area for a digit
                x, y, w, h = cv2.boundingRect(largest_contour)
                cropped = img_np[y:y+h, x:x+w]
            else:
                cropped = img_np
        else:
            cropped = img_np

        # Pad to square maintaining aspect ratio
        h_c, w_c = cropped.shape
        max_dim = max(h_c, w_c)
        
        # Add padding (20% padding or at least 4 pixels)
        pad_size = int(max_dim * 0.3)
        padded = np.pad(cropped, pad_size, mode='constant', constant_values=0)
        
        # Resize to 28x28 using high-quality resampling
        padded_img = Image.fromarray(padded.astype('uint8'))
        resized = padded_img.resize(target_size, Image.Resampling.LANCZOS)
        
        # Final array normalization
        processed_arr = np.array(resized, dtype='float32') / 255.0
        
        # Ensure shape is (28, 28, 1)
        processed_arr = np.expand_dims(processed_arr, axis=-1)
        
        return processed_arr, resized

    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {str(e)}")
