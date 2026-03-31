"""
FastAPI REST API for Hand Gesture Recognition.
Accepts a base64-encoded image frame and returns predicted gesture + description.
"""

import base64
import io
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from utils.landmark_extractor import extract_landmarks, normalize_landmarks
from utils.genai_client import describe_gesture

app = FastAPI(title="Hand Gesture Recognition API", version="1.0.0")

MODEL_PATH = "models/gesture_model.h5"
CLASSES = ["thumbs_up", "thumbs_down", "peace", "fist", "open_hand",
           "pointing", "ok", "call_me", "rock", "stop"]
CONFIDENCE_THRESHOLD = 0.75

model = tf.keras.models.load_model(MODEL_PATH)
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(static_image_mode=True, max_num_hands=1,
                                 min_detection_confidence=0.7)


class PredictRequest(BaseModel):
    image_base64: str   # base64-encoded JPEG/PNG frame
    describe: bool = False


class PredictResponse(BaseModel):
    gesture: str
    confidence: float
    description: str = ""


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        img_bytes = base64.b64decode(req.image_base64)
        arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image data.")

    result = hands_detector.process(rgb)
    if not result.multi_hand_landmarks:
        return PredictResponse(gesture="no_hand", confidence=0.0)

    hand_lm = result.multi_hand_landmarks[0]
    raw = extract_landmarks(hand_lm)
    norm = normalize_landmarks(raw)

    probs = model.predict(norm.reshape(1, -1), verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    gesture = CLASSES[idx] if confidence >= CONFIDENCE_THRESHOLD else "unknown"

    description = ""
    if req.describe and gesture not in ("unknown", "no_hand"):
        description = describe_gesture(gesture)

    return PredictResponse(gesture=gesture, confidence=confidence, description=description)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH, "classes": CLASSES}
