"""Loads saved landmark .npy files from dataset directory."""

import os
import numpy as np
from typing import List, Tuple


def load_landmark_dataset(dataset_dir: str, classes: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Expects directory structure:
        dataset_dir/
            thumbs_up/  *.npy
            peace/      *.npy
            ...
    Returns X: (N, 63), y: (N,) string labels
    """
    X, y = [], []
    for label in classes:
        class_dir = os.path.join(dataset_dir, label)
        if not os.path.exists(class_dir):
            print(f"[WARN] Missing class folder: {class_dir}")
            continue
        for fname in os.listdir(class_dir):
            if not fname.endswith(".npy"):
                continue
            vec = np.load(os.path.join(class_dir, fname))
            X.append(vec)
            y.append(label)

    return np.array(X, dtype=np.float32), np.array(y)
