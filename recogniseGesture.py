# Real-Time Automatic Gesture Recognition (No keypress required)
import cv2
import numpy as np
import os
from isl_engine import ISLEngine, LABELS

START = (300, 75)
END = (600, 400)
IMG_SIZE = 128

def recognise():
    engine = ISLEngine()
    
    # Try default camera index 0, fallback to 1
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera = cv2.VideoCapture(1)
        
    if not camera.isOpened():
        print("Error: Could not open webcam.")
        return

    print("=" * 60)
    print("Indian Sign Language - Automatic Real-Time Recognition")
    print("Automatic detection is ACTIVE (no keys needed to take photo).")
    print("Place your hand gesture inside the green ROI rectangle.")
    print("Press ESC key to exit.")
    print("=" * 60)

    # Optional gesture reference tile guide
    gestures_img = None
    if os.path.exists("all_gestures.jpg"):
        gestures_img = cv2.imread("all_gestures.jpg")
        cv2.imshow("ISL Gesture Guide", gestures_img)

    while True:
        ret, frame = camera.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        
        # Draw ROI Rectangle
        cv2.rectangle(frame, START, END, (0, 255, 0), 2)
        cv2.putText(frame, "ROI: Hand Gesture Here", (START[0], START[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Automatic Region of Interest extraction
        roi = frame[START[1] + 5:END[1], START[0] + 5:END[0]]
        
        if roi is not None and roi.size > 0:
            roi_resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
            
            # Predict automatically
            try:
                res = engine.predict(roi_resized)
                pred_label = res["prediction"]
                conf_pct = res["confidence"] * 100.0

                # Draw overlay HUD
                cv2.rectangle(frame, (40, 20), (450, 95), (0, 0, 0), cv2.FILLED)
                cv2.rectangle(frame, (40, 20), (450, 95), (0, 255, 0), 2)
                cv2.putText(frame, f"Sign: {pred_label}", (60, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(frame, f"Conf: {conf_pct:.1f}%", (240, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, "[AUTO-DETECTING]", (60, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                
                # Show edge preview
                cv2.imshow("Canny Edges", res["stages"]["canny"])
            except Exception as e:
                pass

        cv2.imshow("Indian Sign Language - Live Detection", frame)
        
        key = cv2.waitKey(1)
        if key == 27: # ESC
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognise()
