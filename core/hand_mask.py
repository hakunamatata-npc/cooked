"""Finger / hand detection and "blank sheet" replacement.

Students hold the page with their fingers, which (1) breaks page-edge detection and
(2) leaves skin-coloured blobs in the scan. Two tools:

* ``skin_mask``  - colour rule for raw camera frames (YCrCb + HSV), used by the page
  detector to ignore skin when looking for paper.
* ``detect_fingers`` / ``remove_fingers`` - on the rectified page: white-balance to the
  paper colour, find skin-hued blobs that are thick (not pen strokes) and enter the page
  from its border, and replace them with paper continued from the surroundings
  (Telea inpainting on a low-resolution copy + paper grain).
"""
from __future__ import annotations

import cv2
import numpy as np

from .imgutils import odd, resize_long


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


def _paper_white_balance(img: np.ndarray) -> np.ndarray:
    """Global white balance to the paper colour (85th percentile per channel)."""
    f = img.astype(np.float32)
    white = np.percentile(f[::3, ::3].reshape(-1, 3), 85, axis=0)
    return np.clip(f / np.maximum(white, 1.0) * 235.0, 0, 255).astype(np.uint8)


def detect_fingers(page_bgr: np.ndarray, work_long: int = 640):
    """Mask (uint8 0/255, full size) of fingers/hands entering the page from its border."""
    h0, w0 = page_bgr.shape[:2]
    small, s = resize_long(page_bgr, work_long)
    h, w = small.shape[:2]
    wb = _paper_white_balance(small)
    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.sqrt(a * a + b * b)
    hue = np.degrees(np.arctan2(b, a))
    # Skin is red-orange (a* clearly > 0). Aged / recycled / cream paper is yellow
    # (a* ~ 0, b* > 0) and must NOT count - it fills whole pages of old copybooks.
    skin = (a > 6) & (chroma > 10) & (chroma < 75) & (hue > 15) & (hue < 68) & (L > 55) & (L < 240)
    # Also accept the raw-frame rule (helps with strongly tinted lighting), same redness test.
    skin |= skin_mask(small) & (a > 5) & (chroma > 8)
    m = skin.astype(np.uint8)
    # Pen strokes, highlighter lines and coloured text are thinner than a finger.
    k = odd(0.018 * max(h, w), 5)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    margin = max(3, int(0.03 * max(h, w)))
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < 0.0015 * h * w or area > 0.30 * h * w:     # too small: noise; too big: not a hand
            continue
        touches = x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin
        if not touches:
            continue
        # must reach into the page (a finger, not desk residue along the edge)
        depth = max(min(bw, bh), 1)
        if depth < 0.02 * min(h, w):
            continue
        keep[i] = True
    mask = np.zeros((h, w), np.uint8)
    for i in np.flatnonzero(keep):
        # convex hull of each finger also covers the (pale, non-skin) fingernail
        pts = cv2.findNonZero((labels == i).astype(np.uint8))
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    info = {"finger_blobs": int(keep.sum()), "finger_frac": round(float((mask > 0).mean()), 4)}
    if not keep.any():
        return np.zeros((h0, w0), np.uint8), info
    # include the contact shadow / darker anti-aliased rim around the fingers
    d = odd(0.03 * max(h, w), 3)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)))
    mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return np.where(mask > 127, 255, 0).astype(np.uint8), info


def remove_fingers(page_bgr: np.ndarray, mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """Replace masked pixels with blank paper continued from the surrounding sheet."""
    if mask is None or not mask.any():
        return page_bgr
    h, w = page_bgr.shape[:2]
    f = 4 if max(h, w) > 1200 else 2
    small = cv2.resize(page_bgr, (w // f, h // f), interpolation=cv2.INTER_AREA)
    msmall = cv2.resize(mask, (w // f, h // f), interpolation=cv2.INTER_NEAREST)
    msmall = cv2.dilate(msmall, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, msmall, 5, cv2.INPAINT_TELEA)
    filled = cv2.GaussianBlur(filled, (0, 0), 1.5)
    big = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    # paper grain so the patch does not look airbrushed
    paper = (mask == 0)
    g = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    sigma = float(np.std(hp[paper][::7])) if paper.any() else 2.0
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)
    big += (grain * min(sigma, 6.0) * 0.8)[:, :, None]
    alpha = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), max(1.5, 0.002 * max(h, w)))
    out = page_bgr.astype(np.float32) * (1 - alpha[:, :, None]) + big * alpha[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def finger_coverage(mask: np.ndarray | None) -> float:
    return 0.0 if mask is None else float((mask > 0).mean())
