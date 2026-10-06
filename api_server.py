import base64
import io
import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from isl_engine import ISLEngine, LABELS, LABEL_NAMES

app = FastAPI(title="ISL Live Detection Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = ISLEngine()

class ImagePayload(BaseModel):
    image: str

def encode_img_b64(img_bgr):
    _, buffer = cv2.imencode('.png', img_bgr)
    return "data:image/png;base64," + base64.b64encode(buffer).decode('utf-8')

@app.post("/api/predict")
async def predict_gesture(payload: ImagePayload):
    try:
        raw_b64 = payload.image
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        img_bytes = base64.b64decode(raw_b64)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            return JSONResponse(status_code=400, content={"error": "Could not decode image"})

        res = engine.predict(img)
        
        # Include base64 for pipeline inspection
        canny_b64 = encode_img_b64(res["stages"]["canny"])
        skin_b64 = encode_img_b64(res["stages"]["skin_mask"])
        kp_b64 = encode_img_b64(res["stages"]["keypoints"])
        
        return {
            "prediction": res["prediction"],
            "prediction_name": res["prediction_name"],
            "confidence": float(res["confidence"]),
            "num_keypoints": res["num_keypoints"],
            "top_candidates": res["top_candidates"],
            "stages": {
                "canny": canny_b64,
                "skin_mask": skin_b64,
                "keypoints": kp_b64
            }
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.get("/api/health")
def health():
    return {"status": "ok", "classes": len(LABELS)}
