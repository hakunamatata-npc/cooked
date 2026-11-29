"""Real-time capture-condition checker with a prioritised coaching message.

Runs in the camera thread. Cheap photometric checks (exposure, glare, shadow, motion,
focus) run on every frame; the page detector (hypothesis-and-verify, see
document_detector) runs every few frames and its corners are tracked in between.
A 5-frame majority vote (hysteresis) keeps the HUD message from flickering.

With ``page_checks=False`` (crop mode "Off") the page-geometry checks are skipped and
exposure/glare/shadow/focus are measured on the whole frame.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .document_detector import A4_RATIO, estimate_tilt_deg, find_document_quad, quad_area

MESSAGES = {
    "no_page": ("Place the full page inside the frame against a contrasting surface.", "error"),
    "too_small": ("Move closer. The page is too small.", "warn"),
    "cut_off": ("Move back a little. The page edges are cut off.", "warn"),
    "skew": ("Hold the page flatter under the camera.", "warn"),
    "dark": ("Too dark. Move closer to a lamp or a window.", "warn"),
    "glare": ("Glare on the page. Tilt it slightly.", "warn"),
    "shadow": ("Strong shadow on the page. Move your hand or the screen.", "warn"),
    "motion": ("Hold still…", "warn"),
    "blur": ("The picture is blurry. Hold steady.", "warn"),
    "ready": ("Ready to scan!", "ok"),
}


@dataclass
class Thresholds:
    min_coverage: float = 0.35      # page area / largest same-aspect page that fits the frame
    border_margin: float = 0.012    # fraction of frame size
    max_tilt_deg: float = 30.0
    min_luma: float = 70.0
    glare_level: int = 245
    max_glare_pct: float = 5.0
    max_shadow_rel: float = 0.38    # (max - min) / max of the 3x3 grid means
    max_motion: float = 4.5         # mean |I_t - I_{t-1}| on a 160-px proxy
    min_sharpness_abs: float = 20.0
    sharpness_rel: float = 0.45     # floor = rel * p90(recent history)
    show_confidence: float = 0.12   # detector score needed to draw the outline


@dataclass
class CheckReport:
    code: str
    message: str
    level: str
    corners: np.ndarray | None          # full-resolution [TL, TR, BR, BL]
    frame_size: tuple[int, int]
    metrics: dict = field(default_factory=dict)
    all_ok: bool = False
    ready_for: float = 0.0              # seconds the green state has been held
    elapsed_ms: float = 0.0
    confidence: float = 0.0             # page detector score (0..~0.6)


class ConditionChecker:
    def __init__(self, thresholds: Thresholds | None = None, work_width: int = 640, history: int = 5,
                 detect_every: int = 4):
        self.t = thresholds or Thresholds()
        self.work_width = work_width
        self.detect_every = max(1, detect_every)
        self.page_checks = True
        self.codes: deque[str] = deque(maxlen=history)
        self.sharp_hist: deque[float] = deque(maxlen=90)
        self.prev_tiny: np.ndarray | None = None
        self.quad: np.ndarray | None = None          # work-resolution corners
        self.quad_score = 0.0
        self.frame_no = 0
        self.ready_since: float | None = None

    def reset(self):
        self.codes.clear()
        self.prev_tiny = None
        self.quad = None
        self.quad_score = 0.0
        self.ready_since = None
        self.frame_no = 0

    # ------------------------------------------------------------------ analysis
    def _page_stats(self, gray: np.ndarray, quad: np.ndarray | None):
        if quad is not None:
            dst = np.float32([[0, 0], [319, 0], [319, 319], [0, 319]])
            Hm = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
            pg = cv2.warpPerspective(gray, Hm, (320, 320), flags=cv2.INTER_LINEAR)
            inner = pg[8:-8, 8:-8]
        else:
            inner = cv2.resize(gray, (320, max(1, round(320 * gray.shape[0] / gray.shape[1]))),
                               interpolation=cv2.INTER_AREA)
        glare = float((inner >= self.t.glare_level).mean() * 100.0)
        if quad is not None:
            luma = float(inner.mean())
            grid = cv2.resize(inner, (3, 3), interpolation=cv2.INTER_AREA).astype(np.float32)
            shadow_delta = float(grid.max() - grid.min())
            shadow_rel = shadow_delta / max(float(grid.max()), 1.0)
        else:
            # Whole frame (crop "off" / no page): the desk around the paper is not a shadow,
            # and a dark desk must not make a well-lit page look "too dark".
            luma = float(np.percentile(inner, 75))
            shadow_delta, shadow_rel = 0.0, 0.0
        sharp = float(cv2.Laplacian(inner, cv2.CV_64F).var())
        return luma, glare, shadow_delta, shadow_rel, sharp

    def analyze(self, frame: np.ndarray) -> CheckReport:
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        s = min(1.0, self.work_width / float(W))
        small = cv2.resize(frame, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        tiny = cv2.resize(gray, (160, max(1, round(160 * h / w))), interpolation=cv2.INTER_AREA)
        motion = float(cv2.absdiff(tiny, self.prev_tiny).mean()) if self.prev_tiny is not None \
            and self.prev_tiny.shape == tiny.shape else 0.0
        self.prev_tiny = tiny
        m: dict = {"motion": round(motion, 2), "page_checks": self.page_checks}

        quad = None
        if self.page_checks:
            # Page detection every N frames (and immediately after big motion), tracked in between.
            if self.frame_no % self.detect_every == 0 or self.quad is None or motion > 8:
                q, info = find_document_quad(small, fast=True, work_width=400)
                self.quad = q
                self.quad_score = float(info.get("score", 0.0)) if q is not None else 0.0
            quad = self.quad
        self.frame_no += 1

        luma, glare, shadow_delta, shadow_rel, sharp = self._page_stats(gray, quad)
        self.sharp_hist.append(sharp)
        floor = max(self.t.min_sharpness_abs, self.t.sharpness_rel * float(np.percentile(self.sharp_hist, 90)))
        m.update({"luma": round(luma, 1), "glare_pct": round(glare, 2), "shadow_delta": round(shadow_delta, 1),
                  "shadow_rel": round(shadow_rel, 3), "sharpness": round(sharp, 1),
                  "sharpness_floor": round(floor, 1), "page_score": round(self.quad_score, 3)})

        code = None
        if self.page_checks:
            if quad is None:
                code = "no_page"
            else:
                area = quad_area(quad)
                ar = A4_RATIO if (quad[1, 0] - quad[0, 0]) < (quad[3, 1] - quad[0, 1]) else 1 / A4_RATIO
                fit_h = min(h, w / ar)
                coverage = area / max(fit_h * fit_h * ar, 1.0)
                mx, my = self.t.border_margin * w, self.t.border_margin * h
                touching = bool((quad[:, 0] < mx).any() or (quad[:, 0] > w - 1 - mx).any()
                                or (quad[:, 1] < my).any() or (quad[:, 1] > h - 1 - my).any())
                tilt = estimate_tilt_deg(quad)
                m.update({"coverage": round(coverage, 3), "tilt_deg": round(tilt, 1), "touching_border": touching})
                if coverage < self.t.min_coverage:
                    code = "too_small"
                elif touching:
                    code = "cut_off"
                elif tilt > self.t.max_tilt_deg:
                    code = "skew"
        if code is None:
            if luma < self.t.min_luma:
                code = "dark"
            elif glare > self.t.max_glare_pct:
                code = "glare"
            elif shadow_rel > self.t.max_shadow_rel:
                code = "shadow"
            elif motion > self.t.max_motion:
                code = "motion"
            elif sharp < floor:
                code = "blur"
            else:
                code = "ready"

        # Hysteresis: majority vote over the last N raw verdicts.
        self.codes.append(code)
        shown = Counter(self.codes).most_common(1)[0][0]
        now = time.perf_counter()
        all_ok = shown == "ready" and code == "ready"
        if all_ok:
            self.ready_since = self.ready_since or now
        else:
            self.ready_since = None
        msg, level = MESSAGES[shown]
        corners = None if quad is None else (quad / s).astype(np.float32)
        elapsed = (time.perf_counter() - t0) * 1000.0
        m["check_ms"] = round(elapsed, 2)
        return CheckReport(code=shown, message=msg, level=level, corners=corners, frame_size=(W, H),
                           metrics=m, all_ok=all_ok,
                           ready_for=(now - self.ready_since) if self.ready_since else 0.0,
                           elapsed_ms=elapsed, confidence=self.quad_score)


class AutoCaptureGate:
    """Decides when auto-capture may fire.

    Fires after the checks have been green for ``hold_s``; after a capture it is
    *disarmed* until the scene clearly changes (the page leaves the frame, or there is
    a burst of motion while a new page is put down). This prevents the same page from
    being captured again right after the student accepts it.
    """

    def __init__(self, hold_s: float = 0.6):
        self.hold_s = hold_s
        self.armed = True
        self._change_frames = 0

    def disarm(self):
        self.armed = False
        self._change_frames = 0

    def update(self, report: CheckReport) -> bool:
        if not self.armed:
            if report.code in ("no_page",) or report.metrics.get("motion", 0.0) > 8.0:
                self._change_frames += 1
                if self._change_frames >= 3:
                    self.armed = True
            return False
        return report.all_ok and report.ready_for >= self.hold_s

    def progress(self, report: CheckReport) -> float:
        if not self.armed or not report.all_ok:
            return 0.0
        return min(1.0, report.ready_for / self.hold_s)
