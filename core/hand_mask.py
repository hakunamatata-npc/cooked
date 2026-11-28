"""Skin detection for the page detector.

Students hold the page with their fingers, which can break page-edge detection.
``skin_mask`` marks skin-coloured pixels in a raw camera frame so the detector treats
them as neutral (neither edge support nor penalty). Fingers are *not* removed from the
scan: the image itself is never changed here.
"""
from __future__ import annotations

import cv2
import numpy as np

from .imgutils import odd


def skin_mask(bgr: np.ndarray) -> np.ndarray:
    """Boolean skin mask for an uncalibrated camera frame."""
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = cv2.split(ycrcb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    m = ((Cr >= 138) & (Cr <= 180) & (Cb >= 77) & (Cb <= 130) & (Y >= 45)
         & ((H <= 22) | (H >= 165)) & (S >= 35) & (S <= 215) & (V >= 50))
    m = m.astype(np.uint8)
    k = odd(max(bgr.shape[:2]) / 200.0, 3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k + 2, k + 2), np.uint8))
    return m > 0
