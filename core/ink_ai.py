"""Offline AI handwriting enhancer (deblur + slightly thinner, crisper strokes).

A small residual CNN (dilated convolutions, ~27k parameters) trained by
``tools/train_ink_net.py`` on synthetic webcam-degraded handwriting, exported to ONNX
and executed here with OpenCV's DNN module - no internet, no API, no PyTorch at runtime.

The network works at the page's native camera resolution: the (2x supersampled)
rectified page is brought down to ~1300 px on the long side, enhanced in overlapping
tiles, and the *correction* is upsampled and added back to the full-resolution page,
so nothing is lost by the round trip.
"""
from __future__ import annotations

import os
import threading
import time

import cv2
import numpy as np

from .resources import resource_path

MODEL_REL = os.path.join("models", "ink_enhancer.onnx")
TILE = 256
PAD = 16
WORK_LONG = 1300

_lock = threading.Lock()
_net = None
_status = "not loaded"


def model_path() -> str:
    return resource_path(MODEL_REL)


def available() -> bool:
    return _load() is not None


def status() -> str:
    _load()
    return _status


def _load():
    global _net, _status
    if _net is not None or _status.startswith("missing") or _status.startswith("error"):
        return _net
    p = model_path()
    if not os.path.exists(p):
        _status = f"missing ({MODEL_REL})"
        return None
    try:
        net = cv2.dnn.readNetFromONNX(p)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        _net = net
        _status = "ready"
    except cv2.error as exc:  # pragma: no cover - corrupt model
        _status = f"error: {exc}"
    return _net


def _run_tiles(x: np.ndarray) -> np.ndarray:
    """x: float32 HxW in [0,1] -> enhanced float32 HxW."""
    h, w = x.shape
    xp = cv2.copyMakeBorder(x, PAD, PAD + TILE, PAD, PAD + TILE, cv2.BORDER_REFLECT)
    out = np.empty_like(x)
    coords = [(y, xx) for y in range(0, h, TILE) for xx in range(0, w, TILE)]
    net = _load()
    for i in range(0, len(coords), 8):
        chunk = coords[i:i + 8]
        blob = np.stack([xp[y:y + TILE + 2 * PAD, xx:xx + TILE + 2 * PAD] for y, xx in chunk])[:, None]
        with _lock:                                   # cv2.dnn.Net is not thread-safe
            net.setInput(np.ascontiguousarray(blob, dtype=np.float32))
            res = net.forward()
        for (y, xx), r in zip(chunk, res[:, 0]):
            hh, ww = min(TILE, h - y), min(TILE, w - xx)
            out[y:y + hh, xx:xx + ww] = r[PAD:PAD + hh, PAD:PAD + ww]
    return out


def enhance_ink(gray_u8: np.ndarray, strength: float = 1.0, work_long: int = WORK_LONG):
    """Return (enhanced uint8 grey page, info). Paper should be ~255 (illumination-normalised)."""
    info = {"ai": "off"}
    if strength <= 0.01:
        return gray_u8, info
    if _load() is None:
        info["ai"] = _status
        return gray_u8, info
    t0 = time.perf_counter()
    h, w = gray_u8.shape
    s = min(1.0, work_long / float(max(h, w)))
    small = cv2.resize(gray_u8, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA) \
        if s < 1 else gray_u8
    x = small.astype(np.float32) / 255.0
    y = _run_tiles(x)
    delta = (y - x) * 255.0 * float(np.clip(strength, 0.0, 1.0))
    if s < 1:
        delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.clip(gray_u8.astype(np.float32) + delta, 0, 255).astype(np.uint8)
    info = {"ai": "ink-net", "ai_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "ai_res": [int(small.shape[1]), int(small.shape[0])]}
    return out, info
