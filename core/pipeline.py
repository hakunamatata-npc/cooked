"""End-to-end page pipeline.

burst/photo -> fused master -> page geometry (auto / manual / off) -> finger removal
            -> auto-optimiser -> photometric engine
"""
from __future__ import annotations

import itertools
import time

import cv2
import numpy as np

from .auto_optimizer import DEFAULT_OVERRIDES, Decision, apply_overrides, optimize
from .burst_fusion import fuse_burst
from .document_detector import (find_document_quad, full_image_quad, order_corners, resize_full_frame,
                                warp_document, warp_multiframe)
from .hand_mask import detect_fingers, remove_fingers
from .imgutils import resize_long, rotate90, to_gray
from .photometric_engine import enhance

CROP_MODES = ("auto", "manual", "off")
DEFAULT_PROFILE = "natural"    # keeps every colour; other styles are one click away
AUTO_CONFIDENT = 0.25          # detector score above which Auto crops without asking
_ids = itertools.count(1)


class ScanPage:
    """One scanned page plus everything needed to re-render it non-destructively."""

    def __init__(self, source: np.ndarray, quad: np.ndarray | None, reference: np.ndarray | None = None,
                 fusion_stats: dict | None = None, origin: str = "camera", name: str = "",
                 crop_mode: str = "auto", detect_info: dict | None = None):
        self.id = next(_ids)
        self.source = source                       # fused master (full resolution, BGR)
        self.reference = reference if reference is not None else source
        self.detected = quad is not None
        self.quad = order_corners(quad) if quad is not None else full_image_quad(source.shape)
        self.auto_quad = self.quad.copy()
        self.crop_mode = crop_mode if crop_mode in CROP_MODES else "auto"
        self.detect_info = detect_info or {}
        self.fusion_stats = fusion_stats or {}
        self.origin = origin
        self.name = name
        self.rotation = 0
        self.profile = DEFAULT_PROFILE
        self.overrides = dict(DEFAULT_OVERRIDES)
        # render products (unrotated)
        self.warped: np.ndarray | None = None      # geometry only ("before")
        self.cleaned: np.ndarray | None = None     # after finger removal
        self.hand_mask: np.ndarray | None = None
        self.hand_info: dict = {}
        self.warp_info: dict = {}
        self.result: np.ndarray | None = None
        self.illumination: np.ndarray | None = None
        self.decision: Decision | None = None
        self.lines_found = 0
        self.ai_info: dict = {}
        self.blur_sigma: float | None = None
        self.sr_info: dict = {}
        self.burst: list | None = None             # (frame, homography-to-master) for multi-frame SR
        self.timings: dict = {}
        self._warp_key = None
        self._clean_key = None
        self._decisions: dict[str, Decision] = {}
        # UI bookkeeping
        self.ui_rendering = False
        self.ui_dirty = False

    @property
    def confident(self) -> bool:
        return self.detected and float(self.detect_info.get("score", 0.0) or 0.0) >= AUTO_CONFIDENT

    @property
    def needs_manual_crop(self) -> bool:
        """Manual mode always asks; Auto asks only when the page was not found confidently."""
        return self.crop_mode == "manual" or (self.crop_mode == "auto" and not self.confident)

    def set_quad(self, quad: np.ndarray):
        self.quad = order_corners(quad)
        if self.crop_mode == "off":
            self.crop_mode = "manual"                # user drew corners -> use them

    def final_image(self) -> np.ndarray | None:
        return rotate90(self.result, self.rotation)

    def before_image(self) -> np.ndarray | None:
        return rotate90(self.warped, self.rotation)


# --------------------------------------------------------------------------- helpers
def estimate_skew_deg(gray: np.ndarray, max_deg: float = 6.0) -> float:
    """Dominant text-line angle (projection-profile variance maximisation)."""
    small, _ = resize_long(gray, 700)
    ink = cv2.adaptiveThreshold(small, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12)
    if ink.mean() < 0.005:
        return 0.0
    h, w = ink.shape
    c = (w / 2, h / 2)

    def score(a):
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1).astype(np.float64)
        return float(prof.var())

    angles = np.arange(-max_deg, max_deg + 1e-6, 0.5)
    scores = [score(a) for a in angles]
    best = float(angles[int(np.argmax(scores))])
    fine = np.arange(best - 0.4, best + 0.41, 0.1)
    best = float(fine[int(np.argmax([score(a) for a in fine]))])
    return best if abs(best) >= 0.3 else 0.0


def _geometry(page: ScanPage):
    if page.burst and page.crop_mode != "off" and len(page.burst) >= 2:
        img, info = warp_multiframe(page.burst, page.quad, page.source.shape)
        page.sr_info = {"frames": info.get("sr_frames"), "mean_weight": info.get("sr_mean_weight")}
        return img, info
    page.sr_info = {}
    if page.crop_mode == "off":
        img, info = resize_full_frame(page.source)
        ang = estimate_skew_deg(to_gray(img))
        if ang:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        info["deskew_deg"] = round(ang, 2)
        return img, info
    return warp_document(page.source, page.quad)


def render(page: ScanPage) -> ScanPage:
    """(Re)compute geometry, finger removal and the enhanced result. Worker-thread safe
    as long as the UI does not start two renders of the same page at once."""
    t = {}
    key = (page.crop_mode, page.quad.tobytes())
    if page.warped is None or key != page._warp_key:
        t0 = time.perf_counter()
        detect = page.warp_info.get("detect")
        page.warped, page.warp_info = _geometry(page)
        if detect is not None:
            page.warp_info["detect"] = detect
        page._warp_key = key
        page.cleaned = None
        t["warp_ms"] = (time.perf_counter() - t0) * 1000.0
    fingers = bool(page.overrides.get("fingers", True))
    if page.cleaned is None or page._clean_key != fingers:
        t0 = time.perf_counter()
        if fingers:
            page.hand_mask, page.hand_info = detect_fingers(page.warped)
            page.cleaned = remove_fingers(page.warped, page.hand_mask)
        else:
            page.hand_mask, page.hand_info = None, {}
            page.cleaned = page.warped
        page._clean_key = fingers
        page._decisions.clear()
        t["fingers_ms"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    dec = page._decisions.get(page.profile)
    if dec is None:
        dec = optimize(page.cleaned, None if page.profile == "auto" else page.profile)
        page._decisions[page.profile] = dec
        t["optimize_ms"] = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    params = apply_overrides(dec.params, page.overrides)
    out, dbg = enhance(page.cleaned, params)
    t["enhance_ms"] = (time.perf_counter() - t0) * 1000.0
    page.result, page.decision, page.illumination = out, dec, dbg.get("illumination")
    page.lines_found = int(dbg.get("lines", 0))
    page.ai_info = dbg.get("ai", {"ai": "off"})
    page.blur_sigma = dbg.get("blur_sigma")
    page.timings.update({k: round(v, 1) for k, v in t.items()})
    return page


def _detect(img: np.ndarray, crop_mode: str, hint_quad=None):
    if crop_mode == "off":
        return None, {"method": "off"}, 0.0
    t0 = time.perf_counter()
    quad, info = find_document_quad(img)
    if quad is None and hint_quad is not None:
        quad, info = np.asarray(hint_quad, np.float32), {"method": "live-hint", "score": 0.0}
    return quad, info, (time.perf_counter() - t0) * 1000.0


def process_burst(frames: list[np.ndarray], keep: int = 7, hint_quad: np.ndarray | None = None,
                  crop_mode: str = "auto") -> ScanPage:
    t_start = time.perf_counter()
    fusion = fuse_burst(frames, keep=keep)
    frames.clear()                                  # release burst memory early
    quad, info, detect_ms = _detect(fusion.master, crop_mode, hint_quad)
    page = ScanPage(fusion.master, quad, fusion.reference, fusion.stats, origin="camera",
                    crop_mode=crop_mode, detect_info=info)
    page.burst = fusion.aligned if crop_mode != "off" else None   # multi-frame SR source
    page.timings["fusion_ms"] = fusion.stats["elapsed_ms"]
    page.timings["detect_ms"] = round(detect_ms, 1)
    page.warp_info["detect"] = info
    render(page)
    page.timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return page


def process_image(img: np.ndarray, name: str = "", crop_mode: str = "auto") -> ScanPage:
    """Imported photo (camera / SD card) through the same pipeline (no fusion)."""
    t_start = time.perf_counter()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    quad, info, detect_ms = _detect(img, crop_mode)
    page = ScanPage(img, quad, img, {"captured": 1, "kept": 1, "fused": 1, "source": "import"},
                    origin="import", name=name, crop_mode=crop_mode, detect_info=info)
    page.timings["detect_ms"] = round(detect_ms, 1)
    page.warp_info["detect"] = info
    render(page)
    page.timings["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
    return page


def read_image(path: str) -> np.ndarray | None:
    """Load a photo honouring its EXIF orientation (phones/cameras store sideways pixels)."""
    try:
        from PIL import Image, ImageOps
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            arr = np.asarray(im)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        return np.ascontiguousarray(arr[:, :, ::-1])
    except Exception:  # noqa: BLE001 - fall back to OpenCV's decoder
        try:
            data = np.fromfile(path, dtype=np.uint8)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except OSError:
            return None


__all__ = ["CROP_MODES", "ScanPage", "render", "process_burst", "process_image", "read_image",
           "estimate_skew_deg"]
