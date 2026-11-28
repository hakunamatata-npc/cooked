"""Small shared image helpers."""
from __future__ import annotations

import math

import cv2
import numpy as np


def odd(n: float, minimum: int = 3) -> int:
    """Nearest odd integer >= minimum (OpenCV kernel sizes)."""
    n = max(int(round(n)), minimum)
    return n if n % 2 == 1 else n + 1


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_long(img: np.ndarray, long_side: int) -> tuple[np.ndarray, float]:
    """Downscale so the longest side is <= long_side. Returns (image, scale)."""
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return img, 1.0
    out = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return out, s


def rotate90(img: np.ndarray | None, rotation: int) -> np.ndarray | None:
    """Rotate clockwise by 0/90/180/270 degrees."""
    if img is None:
        return None
    r = rotation % 360
    if r == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if r == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def laplacian_var(gray: np.ndarray) -> float:
    """Variance of the Laplacian - the classic focus measure Var(nabla^2 I)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise estimate.

    sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * N|,  N = [[1,-2,1],[-2,4,-2],[1,-2,1]]
    """
    g = gray.astype(np.float32)
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(g, -1, kernel, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2.0) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_thumb(img: np.ndarray | None, max_side: int = 240) -> np.ndarray | None:
    """BGR uint8 thumbnail."""
    if img is None:
        return None
    small, _ = resize_long(img, max_side)
    if small.ndim == 2:
        small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(small)


def colorize_field(field: np.ndarray | None) -> np.ndarray | None:
    """False-colour visualisation of an illumination field L(x, y)."""
    if field is None:
        return None
    f = field.astype(np.float32)
    lo, hi = float(f.min()), float(f.max())
    norm = ((f - lo) / max(hi - lo, 1e-6) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
