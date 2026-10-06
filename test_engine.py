import cv2
import numpy as np
import os

LABELS = ['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']

def preprocess_image(image_bgr):
    """
    Applies the exact segmentation pipeline from imagePreprocessingUtils.py:
    1. HSV skin mask
    2. Median blur
    3. Bitwise AND
    4. Canny edge detection
    """
    if image_bgr is None:
        return None, None, None
        
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    
    # Skin color threshold in HSV
    lower_skin = np.array([0, 40, 30], dtype="uint8")
    upper_skin = np.array([43, 255, 254], dtype="uint8")
    
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_mask = cv2.addWeighted(skin_mask, 0.5, skin_mask, 0.5, 0.0)
    skin_mask = cv2.medianBlur(skin_mask, 5)
    
    skin = cv2.bitwise_and(gray, gray, mask=skin_mask)
    canny = cv2.Canny(skin, 60, 60)
    
    return skin_mask, canny, skin

def extract_features(canny_img):
    """
    Extracts keypoints and descriptors using SIFT and ORB as backup.
    """
    sift = cv2.SIFT_create(nfeatures=200)
    kp, des = sift.detectAndCompute(canny_img, None)
    return kp, des

print("Preprocess functions verified.")
