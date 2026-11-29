"""Threaded webcam capture, live condition checking and burst capture."""
from __future__ import annotations

import sys
import threading
import time
import traceback

import cv2
import numpy as np
from PySide6.QtCore import QObject, Signal

from .condition_checker import ConditionChecker
from .resources import log_error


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
    raise CameraError(f"Camera {index} was not found. Connect a webcam or use Import photos.")


class CameraWorker(QObject):
    """Reads frames continuously; runs the condition checker; captures bursts on request.

    The capture loop runs on a daemon Python thread, not a QThread. A webcam driver can block
    inside open()/read() for seconds - or forever when a camera hangs - and Qt aborts the
    whole process if a QThread object is destroyed while still running (on a camera switch or
    at exit), losing every unsaved page. A stuck daemon thread can simply be abandoned. The
    signals below are delivered to the GUI thread as queued calls.

    Create it without a Qt parent: the thread keeps the object alive while it runs.
    """

    opened = Signal(str)
    failed = Signal(str)
    frame_ready = Signal(object, object)        # preview frame (<= 960 px wide), CheckReport
    burst_progress = Signal(int, int)
    burst_done = Signal(object, object)         # list[np.ndarray] full-res frames, last CheckReport

    MAX_BAD_FRAMES = 30                         # consecutive analysis failures before giving up

    def __init__(self, index: int = 0, preview_width: int = 960, parent=None):
        super().__init__(parent)
        self.index = index
        self.preview_width = preview_width
        self._stop = False
        self._paused = False
        self._burst_request = 0
        self._pending = False
        self._page_checks = True
        self._reset_requested = True            # applied by the camera thread, see _apply_reset
        self._thread: threading.Thread | None = None
        self.checker = ConditionChecker()

    # ---- control (called from the GUI thread)
    def start(self):
        self._thread = threading.Thread(target=self.run, name=f"camera-{self.index}", daemon=True)
        self._thread.start()

    def isRunning(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def wait(self, ms: int | None = None) -> bool:
        """Join the capture thread for up to ``ms`` milliseconds. True once it has finished."""
        if self._thread is None:
            return True
        self._thread.join(None if ms is None else ms / 1000.0)
        return not self._thread.is_alive()

    def stop(self):
        self._stop = True

    def set_paused(self, paused: bool):
        self._paused = paused
        if not paused:
            self._reset_requested = True

    def set_page_checks(self, enabled: bool):
        """Crop mode 'off' has no page to look for - skip the page-geometry checks."""
        self._page_checks = bool(enabled)
        self._reset_requested = True

    def request_burst(self, n: int):
        self._burst_request = int(n)

    def frame_consumed(self):
        self._pending = False

    # ---- camera thread
    def _apply_reset(self):
        # The checker is only ever touched by the camera thread. Resetting it from the GUI
        # thread while analyze() runs could empty its vote history between append and count.
        if self._reset_requested:
            self._reset_requested = False
            self.checker.page_checks = self._page_checks
            self.checker.reset()

    def run(self):
        try:
            cap, info = open_camera(self.index)
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            if not self._stop:
                self.failed.emit(str(exc))
            return
        try:
            if self._stop:                      # switched camera / closed while the driver opened
                return
            self.opened.emit(info)
            self._loop(cap)
        except Exception:  # noqa: BLE001 - never die silently: log it and tell the UI
            log_error(traceback.format_exc(), "camera thread")
            if not self._stop:
                self.failed.emit("The camera stopped unexpectedly. Select it again or use Import photos.")
        finally:
            cap.release()

    def _loop(self, cap):
        failures, bad_frames, last_report = 0, 0, None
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
                time.sleep(0.015)
                continue
            failures = 0
            if self._paused:
                continue                        # keep the driver buffer fresh, skip analysis
            self._apply_reset()
            try:
                last_report = self.checker.analyze(frame)
            except Exception:  # noqa: BLE001 - one odd frame must not kill the live preview
                bad_frames += 1
                if bad_frames == 1:
                    log_error(traceback.format_exc(), "live frame analysis")
                if bad_frames >= self.MAX_BAD_FRAMES:
                    self.failed.emit("Live page checking stopped working. Select the camera again "
                                     "or use Import photos.")
                    return
                self._reset_requested = True
                continue
            bad_frames = 0
            if not self._pending:
                self._pending = True
                s = min(1.0, self.preview_width / frame.shape[1])
                preview = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
                self.frame_ready.emit(np.ascontiguousarray(preview), last_report)
