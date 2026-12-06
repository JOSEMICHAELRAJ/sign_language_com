"""
landmark_features.py
────────────────────
Turn 21 MediaPipe hand landmarks into a fixed-length feature vector for the
landmark-based sign classifier.

KEEP IN SYNC with emergency_alert_system/modules/landmark_features.py — the
model is trained on features from this copy and served with features from that
one.  emergency_alert_system/tests/test_landmark_features.py checks they match.

Normalisation makes the features independent of where the hand is in the frame,
how far it is from the camera, and which hand is used:
  1. translate so the wrist is the origin
  2. mirror the x axis for left hands (so left and right hands look the same)
  3. scale so the largest landmark distance from the wrist is 1
"""

from __future__ import annotations

import numpy as np

NUM_LANDMARKS = 21
FEATURE_DIM = NUM_LANDMARKS * 3


def landmarks_to_features(points, handedness: str = "Right") -> np.ndarray:
    """
    points     : iterable of 21 objects with .x .y .z, or an array of shape (21, 3)
    handedness : "Left" or "Right" as reported by MediaPipe
    returns    : float32 array of shape (63,)
    """
    if hasattr(points, "shape"):
        arr = np.asarray(points, dtype=np.float32).reshape(NUM_LANDMARKS, 3)
    else:
        arr = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
    if arr.shape != (NUM_LANDMARKS, 3):
        raise ValueError(f"expected 21 landmarks, got {arr.shape}")

    arr = arr - arr[0]                       # wrist at origin
    if handedness == "Left":
        arr[:, 0] = -arr[:, 0]               # mirror left hands
    scale = float(np.max(np.linalg.norm(arr, axis=1)))
    if scale > 1e-6:
        arr = arr / scale
    return arr.reshape(-1).astype(np.float32)
