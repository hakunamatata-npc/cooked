"""End-to-end page pipeline: burst/photo -> fused master -> warp -> optimise -> enhance."""
from __future__ import annotations

import itertools
import time

import cv2
import numpy as np

from .auto_optimizer import DEFAULT_OVERRIDES, Decision, apply_overrides, optimize
from .burst_fusion import fuse_burst
from .document_detector import find_document_quad, full_image_quad, order_corners, warp_document
from .imgutils import rotate90
from .photometric_engine import enhance

_ids = itertools.count(1)


class ScanPage:
    """One scanned page plus everything needed to re-render it non-destructively."""

    def __init__(self, source: np.ndarray, quad: np.ndarray | None, reference: np.ndarray | None = None,
                 fusion_stats: dict | None = None, origin: str = "camera", name: str = ""):
        self.id = next(_ids)
        self.source = source                       # fused master (full resolution, BGR)
        self.reference = reference if reference is not None else source
        self.quad = order_corners(quad) if quad is not None else full_image_quad(source.shape)
        self.auto_quad = self.quad.copy()
        self.detected = quad is not None
        self.fusion_stats = fusion_stats or {}
        self.origin = origin
        self.name = name
        self.rotation = 0
        self.profile = "auto"
        self.overrides = dict(DEFAULT_OVERRIDES)
        # render products (unrotated)
        self.warped: np.ndarray | None = None
        self.warp_info: dict = {}
        self.result: np.ndarray | None = None
        self.illumination: np.ndarray | None = None
        self.decision: Decision | None = None
        self.timings: dict = {}
        self._warp_key = None
        self._decisions: dict[str, Decision] = {}
        # UI bookkeeping
        self.ui_rendering = False
        self.ui_dirty = False

    def set_quad(self, quad: np.ndarray):
        self.quad = order_corners(quad)

    def final_image(self) -> np.ndarray | None:
        return rotate90(self.result, self.rotation)

    def before_image(self) -> np.ndarray | None:
        return rotate90(self.warped, self.rotation)


def render(page: ScanPage) -> ScanPage:
    """(Re)compute the warped page and enhanced result. Safe to call from a worker thread."""
    t = {}
    key = page.quad.tobytes()
    if page.warped is None or key != page._warp_key:
        t0 = time.perf_counter()
        detect = page.warp_info.get("detect")
        page.warped, page.warp_info = warp_document(page.source, page.quad)
        if detect is not None:
            page.warp_info["detect"] = detect
        page._warp_key = key
        page._decisions.clear()
        t["warp_ms"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    dec = page._decisions.get(page.profile)
    if dec is None:
        dec = optimize(page.warped, None if page.profile == "auto" else page.profile)
        page._decisions[page.profile] = dec
        t["optimize_ms"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    params = apply_overrides(dec.params, page.overrides)
    out, dbg = enhance(page.warped, params)
    t["enhance_ms"] = (time.perf_counter() - t0) * 1000.0
    page.result, page.decision, page.illumination = out, dec, dbg.get("illumination")
    page.timings.update({k: round(v, 1) for k, v in t.items()})
    return page


def process_burst(frames: list[np.ndarray], keep: int = 7, hint_quad: np.ndarray | None = None) -> ScanPage:
    t_start = time.perf_counter()
    fusion = fuse_burst(frames, keep=keep)
    frames.clear()                                  # release burst memory early
    t0 = time.perf_counter()
    quad, info = find_document_quad(fusion.master)
    detect_ms = (time.perf_counter() - t0) * 1000.0
    if quad is None and hint_quad is not None:
        quad = np.asarray(hint_quad, np.float32)
    page = ScanPage(fusion.master, quad, fusion.reference, fusion.stats, origin="camera")
    page.timings["fusion_ms"] = fusion.stats["elapsed_ms"]
    page.timings["detect_ms"] = round(detect_ms, 1)
    page.warp_info["detect"] = info
    render(page)
    page.timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return page


def process_image(img: np.ndarray, name: str = "") -> ScanPage:
    """Imported photo (camera / SD card) through the same pipeline (no fusion)."""
    t_start = time.perf_counter()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    t0 = time.perf_counter()
    quad, info = find_document_quad(img)
    page = ScanPage(img, quad, img, {"captured": 1, "kept": 1, "fused": 1, "source": "import"},
                    origin="import", name=name)
    page.timings["detect_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    page.warp_info["detect"] = info
    render(page)
    page.timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return page


def read_image(path: str) -> np.ndarray | None:
    """cv2.imread that copes with non-ASCII Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None
