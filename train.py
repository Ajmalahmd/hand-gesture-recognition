"""
Hand Gesture Recognition - Real-Time Inference
Captures webcam feed, extracts MediaPipe hand landmarks,
runs classifier, and optionally calls GenAI for description.
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from utils.landmark_extractor import extract_landmarks, normalize_landmarks
from utils.genai_client import describe_gesture

# ── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_PATH = "models/gesture_model.h5"
CLASSES = ["thumbs_up", "thumbs_down", "peace", "fist", "open_hand",
           "pointing", "ok", "call_me", "rock", "stop"]
CONFIDENCE_THRESHOLD = 0.75
GENAI_DESCRIBE = True          # Set False to skip GenAI calls

# ── SETUP ────────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

model = tf.keras.models.load_model(MODEL_PATH)
print(f"[INFO] Model loaded from {MODEL_PATH}")


def predict_gesture(landmarks: np.ndarray):
    inp = landmarks.reshape(1, -1)
    probs = model.predict(inp, verbose=0)[0]
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    label = CLASSES[idx] if confidence >= CONFIDENCE_THRESHOLD else "unknown"
    return label, confidence


def draw_overlay(frame, label: str, confidence: float, description: str = ""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 80), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, f"{label}  ({confidence * 100:.1f}%)",
                (12, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
    if description:
        cv2.putText(frame, description[:80],
                    (12, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return frame


def run():
    cap = cv2.VideoCapture(0)
    last_label = ""
    description = ""

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    ) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            label, confidence = "no hand", 0.0

            if result.multi_hand_landmarks:
                for hand_lm in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)
                    raw = extract_landmarks(hand_lm)
                    norm = normalize_landmarks(raw)
                    label, confidence = predict_gesture(norm)

                    # Only call GenAI when gesture changes
                    if GENAI_DESCRIBE and label != last_label and label != "unknown":
                        description = describe_gesture(label)
                        last_label = label

            draw_overlay(frame, label, confidence, description)
            cv2.imshow("Hand Gesture Recognition — Press Q to quit", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
