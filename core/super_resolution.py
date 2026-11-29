"""Page super-resolution: a small neural network that enlarges a flattened page 2x.

A webcam sees a page at roughly 650-900 pixels tall; the scan is written at about twice
that. Plain cubic interpolation only spreads the camera's blur over more pixels. This
network was trained on homework-like pages degraded the way a webcam degrades them (lens
blur, half resolution, sensor noise, MJPG blocks - see tools/train_super_resolution.py),
so while it doubles the resolution it puts back crisp stroke edges and leaves noise and
compression blocks behind.

It runs on the CPU through OpenCV's DNN module (no extra dependency), works on lightness
only (colour is upsampled smoothly, so hues never change), and processes the page in
horizontal strips so memory stays small. If the model file is missing or cannot be
loaded, ``upscale`` falls back to cubic interpolation and the app works as before.
"""
from __future__ import annotations

import os
import threading
import time
import traceback

import cv2
import numpy as np

from .resources import log_error, resource_path

MODEL_FILE = os.path.join("core", "models", "page_sr_x2.onnx")
SCALE = 2
MIN_UPSAMPLE = 1.2              # below this the page already has enough pixels: no network
_STRIP = 160                    # input rows per pass (keeps activations ~50 MB on a large page)
_PAD = 12                       # > the network's receptive radius (9 px): strips join seamlessly

_lock = threading.Lock()        # one cv2.dnn.Net is not safe to use from two threads at once
_net = None
_load_failed = False


def _load():
    global _net, _load_failed
    if _net is None and not _load_failed:
        try:
            _net = cv2.dnn.readNetFromONNX(resource_path(MODEL_FILE))
        except Exception:  # noqa: BLE001 - fall back to interpolation, never break a scan
            _load_failed = True
            log_error(traceback.format_exc(), "super-resolution model not loaded; using cubic upscaling")
    return _net


def available() -> bool:
    """True when the network is loaded and ready."""
    with _lock:
        return _load() is not None


def _pixel_shuffle(res: np.ndarray) -> np.ndarray:
    """(1, 4, h, w) sub-pixel channels -> (2h, 2w)."""
    _, _, h, w = res.shape
    return res[0].reshape(SCALE, SCALE, h, w).transpose(2, 0, 3, 1).reshape(h * SCALE, w * SCALE)


def _upscale_lightness(y: np.ndarray, net) -> np.ndarray:
    """2x super-resolution of one uint8 channel, strip by strip. Returns float32 0..255."""
    h, w = y.shape
    padded = cv2.copyMakeBorder(y, _PAD, _PAD, _PAD, _PAD, cv2.BORDER_REFLECT_101)
    out = np.empty((h * SCALE, w * SCALE), np.float32)
    rows = _STRIP + 2 * _PAD
    for r0 in range(0, h, _STRIP):
        r1 = min(h, r0 + _STRIP)
        block = padded[r0:r1 + 2 * _PAD]
        if block.shape[0] < rows:                   # same input shape on every pass
            block = cv2.copyMakeBorder(block, 0, rows - block.shape[0], 0, 0, cv2.BORDER_REFLECT_101)
        net.setInput((block.astype(np.float32) / 255.0 - 0.5)[None, None])
        detail = _pixel_shuffle(net.forward())
        base = cv2.resize(block, (block.shape[1] * SCALE, block.shape[0] * SCALE),
                          interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        sr = (base + detail) * 255.0
        out[r0 * SCALE:r1 * SCALE] = sr[_PAD * SCALE:(_PAD + r1 - r0) * SCALE, _PAD * SCALE:(_PAD + w) * SCALE]
    # No bright halos: a pixel may not be lighter than the local paper (the lightest camera
    # pixel within 3 px)
    # (sharpening overshoot would draw a white ring around every letter on tinted paper).
    # Darker is allowed - a thin stroke really is darker than the camera could resolve.
    ceiling = cv2.resize(cv2.dilate(y, np.ones((7, 7), np.uint8)), (w * SCALE, h * SCALE),
                         interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return np.clip(np.minimum(out, ceiling), 0, 255)


def upscale(img: np.ndarray, size: tuple[int, int] | None = None):
    """Enlarge ``img`` (BGR or grey uint8) 2x with the network, then resize to ``size``
    (w, h) if given. Returns (image, info). Falls back to cubic interpolation."""
    h, w = img.shape[:2]
    target = size or (w * SCALE, h * SCALE)
    t0 = time.perf_counter()
    net = None
    with _lock:
        net = _load()
        if net is not None:
            try:
                if img.ndim == 2:
                    big = _upscale_lightness(img, net).astype(np.uint8)
                else:
                    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
                    y2 = _upscale_lightness(ycc[:, :, 0], net)
                    chroma = cv2.resize(ycc[:, :, 1:], (w * SCALE, h * SCALE), interpolation=cv2.INTER_CUBIC)
                    big = cv2.cvtColor(np.dstack([y2.round().astype(np.uint8), chroma]), cv2.COLOR_YCrCb2BGR)
            except Exception:  # noqa: BLE001 - a failed pass must not lose the page
                log_error(traceback.format_exc(), "super-resolution failed; using cubic upscaling")
                net = None
    if net is None:
        return cv2.resize(img, target, interpolation=cv2.INTER_CUBIC), {"method": "cubic",
                                                                         "ms": round((time.perf_counter() - t0) * 1000, 1)}
    if big.shape[1] != target[0] or big.shape[0] != target[1]:
        shrink = target[0] < big.shape[1]
        big = cv2.resize(big, target, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
    return big, {"method": "network x2", "ms": round((time.perf_counter() - t0) * 1000, 1)}
