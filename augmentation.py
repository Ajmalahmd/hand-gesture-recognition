"""Extracts and normalises MediaPipe hand landmarks into a flat feature vector."""

import numpy as np


def extract_landmarks(hand_landmarks) -> np.ndarray:
    """Returns (63,) array — 21 landmarks × (x, y, z)."""
    coords = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return np.array(coords, dtype=np.float32)


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalises landmarks relative to wrist (landmark 0).
    Makes the representation translation-invariant.
    """
    base = landmarks[:3].copy()          # wrist x, y, z
    norm = landmarks.copy()
    for i in range(0, len(norm), 3):
        norm[i]     -= base[0]
        norm[i + 1] -= base[1]
        norm[i + 2] -= base[2]

    # Scale by max absolute value to be scale-invariant
    scale = np.max(np.abs(norm)) + 1e-8
    return norm / scale
