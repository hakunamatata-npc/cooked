"""Offline AI handwriting enhancer (deblur, super-resolve, thinner and separated strokes).

The model ("InkSR", ~115k parameters) is a small 2x super-resolution U-Net trained by
``tools/train_ink_net.py`` on open-source handwriting fonts (Latin + Cyrillic) rendered,
crowded and degraded like a laptop webcam. It is exported to ONNX and executed here with
OpenCV's DNN module - no internet, no API, no PyTorch at runtime.

The rectified page is warped at ~2x the camera resolution, so the network gets the page
at camera resolution and its 2x output *is* the full-resolution page: strokes are rebuilt
with real detail instead of being sharpened after upscaling. Models that work at 1x
(older versions) are detected automatically and applied as a correction.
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
MAX_IN_LONG = 1300          # cap on the network's input size (speed)
MIN_IN_LONG = 700

_lock = threading.Lock()
_net = None
_scale = 1
_status = "not loaded"


def model_path() -> str:
    return resource_path(MODEL_REL)


def available() -> bool:
    return _load() is not None


def status() -> str:
    _load()
    return _status


def model_scale() -> int:
    _load()
    return _scale


def _load():
    global _net, _status, _scale
    if _net is not None or _status.startswith("missing") or _status.startswith("error"):
        return _net
    p = model_path()
    if not os.path.exists(p):
        _status = f"missing ({MODEL_REL})"
        return None
    try:
        net = cv2.dnn.readNetFromONNX(p)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        probe = np.ones((1, 1, 32, 32), np.float32)
        net.setInput(probe)
        _scale = int(round(net.forward().shape[-1] / 32))
        _net = net
        _status = f"ready ({_scale}x)"
    except cv2.error as exc:  # pragma: no cover - corrupt model
        _status = f"error: {exc}"
    return _net


def run_native(x: np.ndarray) -> np.ndarray:
    """Raw network on float32 HxW in [0,1]; returns (scale*H)x(scale*W) float32."""
    net = _load()
    sc = _scale
    h, w = x.shape
    xp = cv2.copyMakeBorder(x, PAD, PAD + TILE, PAD, PAD + TILE, cv2.BORDER_REFLECT)
    out = np.empty((h * sc, w * sc), np.float32)
    coords = [(y, xx) for y in range(0, h, TILE) for xx in range(0, w, TILE)]
    for i in range(0, len(coords), 8):
        chunk = coords[i:i + 8]
        blob = np.stack([xp[y:y + TILE + 2 * PAD, xx:xx + TILE + 2 * PAD] for y, xx in chunk])[:, None]
        with _lock:                                   # cv2.dnn.Net is not thread-safe
            net.setInput(np.ascontiguousarray(blob, dtype=np.float32))
            res = net.forward()
        for (y, xx), r in zip(chunk, res[:, 0]):
            hh, ww = min(TILE, h - y), min(TILE, w - xx)
            out[y * sc:(y + hh) * sc, xx * sc:(xx + ww) * sc] = r[PAD * sc:(PAD + hh) * sc, PAD * sc:(PAD + ww) * sc]
    return out


def enhance_ink(gray_u8: np.ndarray, strength: float = 1.0):
    """Return (enhanced uint8 grey page, same size, info). Paper should be ~255."""
    info = {"ai": "off"}
    if strength <= 0.01:
        return gray_u8, info
    if _load() is None:
        info["ai"] = _status
        return gray_u8, info
    t0 = time.perf_counter()
    h, w = gray_u8.shape
    long_in = float(np.clip(max(h, w) / float(_scale), MIN_IN_LONG, MAX_IN_LONG))
    s = min(1.0, long_in / float(max(h, w)))
    small = cv2.resize(gray_u8, (max(8, round(w * s)), max(8, round(h * s))), interpolation=cv2.INTER_AREA) \
        if s < 1 else gray_u8
    x = small.astype(np.float32) / 255.0
    y = run_native(x)
    st = float(np.clip(strength, 0.0, 1.0))
    if _scale >= 2:
        interp = cv2.INTER_CUBIC if y.shape[1] < w else cv2.INTER_AREA
        full = cv2.resize(y, (w, h), interpolation=interp) * 255.0 if y.shape[:2] != (h, w) else y * 255.0
        out = gray_u8.astype(np.float32) * (1 - st) + full * st
    else:
        delta = (y - x) * 255.0 * st
        if s < 1:
            delta = cv2.resize(delta, (w, h), interpolation=cv2.INTER_CUBIC)
        out = gray_u8.astype(np.float32) + delta
    info = {"ai": "ink-net", "ai_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "ai_res": [int(small.shape[1]), int(small.shape[0])], "ai_scale": _scale}
    return np.clip(out, 0, 255).astype(np.uint8), info
