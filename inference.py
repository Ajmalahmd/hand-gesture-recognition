"""Landmark augmentation to improve model generalisation."""

import numpy as np
from typing import Tuple


def augment_landmarks(X: np.ndarray, y: np.ndarray,
                      factor: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Augments dataset by adding Gaussian noise and random scaling.
    factor: how many augmented copies per original sample.
    """
    X_aug, y_aug = [X], [y]

    for _ in range(factor):
        noise = np.random.normal(0, 0.01, X.shape).astype(np.float32)
        scale = np.random.uniform(0.9, 1.1, (X.shape[0], 1)).astype(np.float32)
        X_new = X * scale + noise
        X_aug.append(X_new)
        y_aug.append(y)

    return np.concatenate(X_aug), np.concatenate(y_aug)
