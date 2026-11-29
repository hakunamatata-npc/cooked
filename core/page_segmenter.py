"""Learned page segmentation: which pixels of a camera frame belong to the page.

A small U-Net (tools/train_page_segmenter.py) trained on real phone-camera videos of
documents on desks (SmartDoc 2015 Challenge 1, CC BY 4.0). It runs on a ~256 px wide copy
of the frame through OpenCV's DNN module (~15 ms) and returns a probability map that the
page detector uses to propose and to verify page outlines - this finds the sheet on light
desks and among clutter, where "the page is the bright, clean region" does not hold.
Without the model file the detector simply works as before.
"""
from __future__ import annotations

import os
import threading
import traceback

import cv2
import numpy as np

from .resources import log_error, resource_path

MODEL_FILE = os.path.join("core", "models", "page_segmenter.onnx")
WIDTH = 256

_lock = threading.Lock()
_net = None
_failed = False


def _load():
    global _net, _failed
    if _net is None and not _failed:
        try:
            _net = cv2.dnn.readNetFromONNX(resource_path(MODEL_FILE))
        except Exception:  # noqa: BLE001 - the classical detector still works
            _failed = True
            log_error(traceback.format_exc(), "page segmenter not loaded; using edge-based detection only")
    return _net


def available() -> bool:
    with _lock:
        return _load() is not None


def page_probability(img: np.ndarray) -> np.ndarray | None:
    """Probability (0..1) that each pixel is page, on a WIDTH-wide copy of ``img``
    (height a multiple of 16, aspect kept). None if the model is unavailable."""
    h, w = img.shape[:2]
    oh = max(64, int(round(WIDTH * h / float(w) / 16.0)) * 16)
    small = cv2.resize(img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), (WIDTH, oh),
                       interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0 - 0.5).transpose(2, 0, 1)[None]
    with _lock:
        net = _load()
        if net is None:
            return None
        try:
            net.setInput(np.ascontiguousarray(x))
            return net.forward()[0, 0].astype(np.float32)
        except Exception:  # noqa: BLE001
            log_error(traceback.format_exc(), "page segmenter failed on a frame")
            return None
