"""Handwriting recognition for searchable PDFs.

A fully convolutional CTC network (tools/train_text_recognizer.py) trained on real
handwriting - the IAM handwriting database, 657 writers - reads each text line of a scanned
page. The PDF exporter puts the result behind the page image as invisible text, so the PDF
can be searched and text can be selected and copied. English letters, digits and common
punctuation (the IAM character set). Runs on the CPU through OpenCV's DNN module; without
the model file PDFs are written exactly as before.
"""
from __future__ import annotations

import os
import threading
import traceback

import cv2
import numpy as np

from .resources import log_error, resource_path

MODEL_FILE = os.path.join("core", "models", "handwriting_ctc.onnx")
HEIGHT = 40
MAX_W = 1024
CHARSET = " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
MIN_CONFIDENCE = 0.45            # lines read with less confidence are left out of the text layer

_lock = threading.Lock()
_net = None
_failed = False


def normalise_line(gray: np.ndarray) -> np.ndarray:
    """uint8 line crop (dark ink on light paper) -> float32 HEIGHT x w, ink 1, paper 0.
    Training (tools/train_text_recognizer.py) uses this very function."""
    h, w = gray.shape
    nw = max(8, min(MAX_W, int(round(w * HEIGHT / float(h)))))
    g = cv2.resize(gray, (nw, HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(g, 2), np.percentile(g, 95)
    x = (hi - g) / max(hi - lo, 16.0)
    return np.clip(x, 0.0, 1.0)


def greedy_decode(scores_tc: np.ndarray):
    """CTC best path: (text, confidence = mean probability of the emitted characters)."""
    e = np.exp(scores_tc - scores_tc.max(axis=1, keepdims=True))
    prob = e / e.sum(axis=1, keepdims=True)
    best = prob.argmax(axis=1)
    out, conf, prev = [], [], 0
    for t, k in enumerate(best):
        if k != prev and k != 0:
            out.append(CHARSET[k - 1])
            conf.append(prob[t, k])
        prev = k
    return "".join(out), float(np.mean(conf)) if conf else 0.0


def _load():
    global _net, _failed
    if _net is None and not _failed:
        try:
            _net = cv2.dnn.readNetFromONNX(resource_path(MODEL_FILE))
        except Exception:  # noqa: BLE001 - PDFs are still written, just without text
            _failed = True
            log_error(traceback.format_exc(), "handwriting recogniser not loaded; PDFs without text layer")
    return _net


def available() -> bool:
    with _lock:
        return _load() is not None


def recognize_line(gray: np.ndarray):
    """(text, confidence) for one line crop, or ("", 0) if the model is unavailable."""
    x = normalise_line(gray)
    with _lock:
        net = _load()
        if net is None:
            return "", 0.0
        net.setInput(np.ascontiguousarray(x[None, None]))
        scores = net.forward()[0, :, 0, :].T
    return greedy_decode(scores[: max(1, x.shape[1] // 4)])


# --------------------------------------------------------------------------- layout
def find_lines(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Text-line boxes (x, y, w, h) on a scanned page: ink rows from a horizontal projection,
    then each row split where the gap between words is very wide (columns, side notes)."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    paper = float(np.percentile(gray, 90))
    ink = (gray < paper - 70).astype(np.uint8)
    # notebook lines and long rules are not text
    rule = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, W // 12), 1)))
    ink[rule > 0] = 0
    vrule = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, H // 12))))
    ink[vrule > 0] = 0
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = max(2, int(0.02 * min(H, W)))
    ink[:m] = ink[-m:] = 0
    ink[:, :m] = ink[:, -m:] = 0
    prof = np.convolve(ink.sum(axis=1).astype(np.float32), np.ones(5) / 5.0, mode="same")
    level = float(np.percentile(prof[prof > 0], 90)) if (prof > 0).any() else 0.0
    on = prof > max(2.0, 0.08 * level)
    boxes = []
    y = 0
    while y < H:
        if not on[y]:
            y += 1
            continue
        y0 = y
        while y < H and on[y]:
            y += 1
        y1 = y
        lh = y1 - y0
        if lh < 0.006 * H:
            continue
        band = ink[y0:y1]
        cols = band.sum(axis=0) > 0
        xs = np.flatnonzero(cols)
        if len(xs) < 3:
            continue
        # split at gaps wider than ~2.5 line heights
        gap = max(12, int(2.5 * lh))
        start = xs[0]
        prev = xs[0]
        for x in list(xs[1:]) + [None]:
            if x is None or x - prev > gap:
                x0, x1 = start, prev + 1
                if x1 - x0 >= 0.8 * lh:
                    pad_y, pad_x = int(0.25 * lh), int(0.3 * lh)
                    boxes.append((max(0, x0 - pad_x), max(0, y0 - pad_y),
                                  min(W, x1 + pad_x) - max(0, x0 - pad_x), min(H, y1 + pad_y) - max(0, y0 - pad_y)))
                if x is not None:
                    start = x
            if x is not None:
                prev = x
    return boxes


def recognize_page(img: np.ndarray) -> list[dict]:
    """[{"text", "box": (x, y, w, h), "confidence"}] for every confidently read line."""
    if not available():
        return []
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    out = []
    try:
        for x, y, w, h in find_lines(gray):
            text, conf = recognize_line(gray[y:y + h, x:x + w])
            text = text.strip()
            if text and conf >= MIN_CONFIDENCE:
                out.append({"text": text, "box": (x, y, w, h), "confidence": round(conf, 3)})
    except Exception:  # noqa: BLE001 - a page without text is better than no PDF
        log_error(traceback.format_exc(), "text recognition failed on a page")
    return out
