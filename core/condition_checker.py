"""Real-time capture-condition checker with a prioritised coaching message.

Runs on a 640-px-wide copy of every live frame (a few ms per frame) and evaluates, in
priority order: page found, page size, page cut off, perspective tilt, exposure, glare,
uneven shadow, motion and focus. A 5-frame majority vote (hysteresis) keeps the HUD
message from flickering.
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
    "too_small": ("Move camera closer—page is too small.", "warn"),
    "cut_off": ("Pull back slightly—page edges are cut off.", "warn"),
    "skew": ("Angle too steep—hold the camera flatter over the page.", "warn"),
    "dark": ("Too dark—move closer to a lamp or window.", "warn"),
    "glare": ("Glare detected—tilt the page slightly.", "warn"),
    "shadow": ("Heavy shadow on page—shift your hand or laptop screen.", "warn"),
    "motion": ("Hold still for a second...", "warn"),
    "blur": ("Image looks blurry—hold steady or refocus.", "warn"),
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


class ConditionChecker:
    def __init__(self, thresholds: Thresholds | None = None, work_width: int = 640, history: int = 5):
        self.t = thresholds or Thresholds()
        self.work_width = work_width
        self.codes: deque[str] = deque(maxlen=history)
        self.sharp_hist: deque[float] = deque(maxlen=90)
        self.prev_tiny: np.ndarray | None = None
        self.prev_quad: np.ndarray | None = None
        self.ready_since: float | None = None

    def reset(self):
        self.codes.clear()
        self.prev_tiny = None
        self.prev_quad = None
        self.ready_since = None

    # ------------------------------------------------------------------ analysis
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

        quad, _ = find_document_quad(small, fast=True, work_width=self.work_width)
        m: dict = {"motion": round(motion, 2)}
        code = None
        if quad is None:
            code = "no_page"
            m.update({"luma": round(float(gray.mean()), 1), "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)})
            self.prev_quad = None
        else:
            # Smooth corners over time for a calm on-screen contour.
            if self.prev_quad is not None and np.abs(quad - self.prev_quad).mean() < 0.03 * w:
                quad = 0.5 * quad + 0.5 * self.prev_quad
            self.prev_quad = quad
            area = quad_area(quad)
            ar = A4_RATIO if (quad[1, 0] - quad[0, 0]) < (quad[3, 1] - quad[0, 1]) else 1 / A4_RATIO
            fit_h = min(h, w / ar)
            coverage = area / max(fit_h * fit_h * ar, 1.0)
            mx, my = self.t.border_margin * w, self.t.border_margin * h
            touching = bool((quad[:, 0] < mx).any() or (quad[:, 0] > w - 1 - mx).any()
                            or (quad[:, 1] < my).any() or (quad[:, 1] > h - 1 - my).any())
            tilt = estimate_tilt_deg(quad)

            dst = np.float32([[0, 0], [319, 0], [319, 319], [0, 319]])
            Hm = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
            pg = cv2.warpPerspective(gray, Hm, (320, 320), flags=cv2.INTER_LINEAR)
            inner = pg[8:-8, 8:-8]
            luma = float(inner.mean())
            glare = float((inner >= self.t.glare_level).mean() * 100.0)
            grid = cv2.resize(inner, (3, 3), interpolation=cv2.INTER_AREA).astype(np.float32)
            shadow_delta = float(grid.max() - grid.min())
            shadow_rel = shadow_delta / max(float(grid.max()), 1.0)
            sharp = float(cv2.Laplacian(inner, cv2.CV_64F).var())
            self.sharp_hist.append(sharp)
            floor = max(self.t.min_sharpness_abs,
                        self.t.sharpness_rel * float(np.percentile(self.sharp_hist, 90)))
            m.update({"coverage": round(coverage, 3), "tilt_deg": round(tilt, 1), "luma": round(luma, 1),
                      "glare_pct": round(glare, 2), "shadow_delta": round(shadow_delta, 1),
                      "shadow_rel": round(shadow_rel, 3), "sharpness": round(sharp, 1),
                      "sharpness_floor": round(floor, 1), "touching_border": touching})
            if coverage < self.t.min_coverage:
                code = "too_small"
            elif touching:
                code = "cut_off"
            elif tilt > self.t.max_tilt_deg:
                code = "skew"
            elif luma < self.t.min_luma:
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
                           elapsed_ms=elapsed)
