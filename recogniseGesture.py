import threading
import pyttsx3
import cv2
import numpy as np
import os
from isl_engine import ISLEngine, LABELS

START = (300, 75)
END = (600, 400)
IMG_SIZE = 128

def speak_text(text: str):
    """Speak text in a non-blocking background thread."""
    def _run():
        try:
            tts = pyttsx3.init()
            tts.setProperty("rate", 150)
            tts.say(text)
            tts.runAndWait()
        except Exception as e:
            print("Speech error:", e)
    threading.Thread(target=_run, daemon=True).start()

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
    print("Automatic detection is ACTIVE.")
    print("Controls:")
    print("  [A / ENTER] : Add current recognised letter to typed word")
    print("  [S]         : Read out formed word loud (Speech)")
    print("  [C]         : Clear the typed word box")
    print("  [SPACE]     : Add space to formed word")
    print("  [BACKSPACE] : Delete last letter")
    print("  [ESC]       : Exit")
    print("=" * 60)

    # Optional gesture reference tile guide
    gestures_img = None
    if os.path.exists("all_gestures.jpg"):
        gestures_img = cv2.imread("all_gestures.jpg")
        cv2.imshow("ISL Gesture Guide", gestures_img)

    formed_text = ""
    current_prediction = ""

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
                current_prediction = res["prediction"]
                conf_pct = res["confidence"] * 100.0

                # Draw overlay HUD
                cv2.rectangle(frame, (40, 20), (480, 95), (0, 0, 0), cv2.FILLED)
                cv2.rectangle(frame, (40, 20), (480, 95), (0, 255, 0), 2)
                cv2.putText(frame, f"Sign: {current_prediction}", (60, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 3, cv2.LINE_AA)
                cv2.putText(frame, f"Conf: {conf_pct:.1f}%", (240, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, "[AUTO-DETECTING]", (60, 85),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                
                # Show edge preview
                cv2.imshow("Canny Edges", res["stages"]["canny"])
            except Exception as e:
                pass

        # Draw Word Builder HUD
        cv2.rectangle(frame, (40, 105), (580, 165), (20, 28, 45), cv2.FILLED)
        cv2.rectangle(frame, (40, 105), (580, 165), (59, 130, 246), 2)
        display_word = formed_text if formed_text else "(empty - press A to add)"
        cv2.putText(frame, f"Word: {display_word}", (55, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "[A] Add | [S] Speak | [C] Clear | [SPACE] Space | [ESC] Exit",
                    (55, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 200, 230), 1, cv2.LINE_AA)

        cv2.imshow("Indian Sign Language - Live Detection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27: # ESC
            break
        elif key in (ord('a'), ord('A'), 13): # A or ENTER
            if current_prediction:
                formed_text += current_prediction
                print(f"Typed '{current_prediction}' ➔ Current word: {formed_text}")
        elif key in (ord('s'), ord('S')): # S: Speak
            if formed_text.strip():
                print(f"Speaking aloud: {formed_text}")
                speak_text(formed_text)
            else:
                print("Word is empty, nothing to speak!")
        elif key in (ord('c'), ord('C')): # C: Clear
            formed_text = ""
            print("Word cleared.")
        elif key == 32: # SPACE
            formed_text += " "
            print(f"Added space ➔ Current word: '{formed_text}'")
        elif key == 8: # BACKSPACE
            formed_text = formed_text[:-1]
            print(f"Backspace ➔ Current word: '{formed_text}'")

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognise()
