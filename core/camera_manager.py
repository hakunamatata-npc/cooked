"""Threaded webcam capture, live condition checking and burst capture."""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from .condition_checker import ConditionChecker


class CameraError(RuntimeError):
    pass


def open_camera(index: int = 0, resolutions=((1920, 1080), (1280, 720))):
    """Open a camera at the highest supported resolution. Returns (cap, info str)."""
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        # MJPG unlocks 1080p @ 30 fps on most UVC webcams (raw YUY2 is often 5 fps).
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        frame = None
        for w, h in resolutions:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok, frame = cap.read()
            if ok and frame is not None and frame.shape[1] >= 0.9 * w:
                break
        ok, frame = cap.read()
        if ok and frame is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = cap.get(cv2.CAP_PROP_FPS)
            name = {cv2.CAP_DSHOW: "DirectShow", cv2.CAP_MSMF: "MediaFoundation"}.get(backend, "default")
            # Many DirectShow drivers report -1 / 0 fps; only show a plausible value.
            rate = f" @ {fps:.0f} fps" if 1 <= (fps or 0) <= 240 else ""
            return cap, f"{frame.shape[1]}×{frame.shape[0]}{rate} ({name})"
        cap.release()
    raise CameraError(f"No camera found at index {index}. Plug in a webcam or use Import Photos.")


class CameraWorker(QThread):
    """Reads frames continuously; runs the condition checker; captures bursts on request."""

    opened = Signal(str)
    failed = Signal(str)
    frame_ready = Signal(object, object)        # preview frame (<= 960 px wide), CheckReport
    burst_progress = Signal(int, int)
    burst_done = Signal(object, object)         # list[np.ndarray] full-res frames, last CheckReport

    def __init__(self, index: int = 0, preview_width: int = 960, parent=None):
        super().__init__(parent)
        self.index = index
        self.preview_width = preview_width
        self._stop = False
        self._paused = False
        self._burst_request = 0
        self._pending = False
        self.checker = ConditionChecker()

    # ---- control (called from the GUI thread)
    def stop(self):
        self._stop = True

    def set_paused(self, paused: bool):
        self._paused = paused
        if not paused:
            self.checker.reset()

    def set_page_checks(self, enabled: bool):
        """Crop mode 'off' has no page to look for - skip the page-geometry checks."""
        self.checker.page_checks = bool(enabled)
        self.checker.reset()

    def request_burst(self, n: int):
        self._burst_request = int(n)

    def frame_consumed(self):
        self._pending = False

    # ---- thread body
    def run(self):
        try:
            cap, info = open_camera(self.index)
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            self.failed.emit(str(exc))
            return
        self.opened.emit(info)
        failures, last_report = 0, None
        try:
            while not self._stop:
                if self._burst_request:
                    n, self._burst_request = self._burst_request, 0
                    frames, tries = [], 0
                    while len(frames) < n and tries < n * 3 and not self._stop:
                        tries += 1
                        ok, f = cap.read()
                        if ok and f is not None:
                            frames.append(f)
                            self.burst_progress.emit(len(frames), n)
                    self.burst_done.emit(frames, last_report)
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    failures += 1
                    if failures > 60:
                        self.failed.emit("The camera stopped sending frames. Reconnect it or pick another camera.")
                        return
                    self.msleep(15)
                    continue
                failures = 0
                if self._paused:
                    continue                    # keep the driver buffer fresh, skip analysis
                last_report = self.checker.analyze(frame)
                if not self._pending:
                    self._pending = True
                    s = min(1.0, self.preview_width / frame.shape[1])
                    preview = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
                    self.frame_ready.emit(np.ascontiguousarray(preview), last_report)
        finally:
            cap.release()
