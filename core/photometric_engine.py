"""Physics-inspired photometric enhancement.

Image formation model (Lambertian page, slowly varying light):

    I(x, y) = R(x, y) * L(x, y)

R is the page reflectance (what we want: white paper, dark ink) and L is the incident
illumination (desk lamp gradients, hand/laptop shadows, vignetting). L is smooth, R
contains the high-frequency strokes, so a large-kernel morphological *closing* (which
replaces thin dark strokes by the surrounding paper brightness) followed by median and
Gaussian smoothing gives an estimate of L. Dividing it out recovers R:

    R = clip(I / (L + eps) * 255)

Division (not subtraction) preserves *relative* contrast, so a faint graphite stroke that
reflects 80 % of the light stays at 80 % of paper white whether it lies in shadow or not.

All spatial parameters are expressed in pixels at a reference page size of 2000 px on the
long side and scaled to the actual image, so the auto-optimizer can tune them on a small
proxy image and apply them to the full-resolution page.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import cv2
import numpy as np

from .imgutils import odd, smoothstep, to_gray

REF_LONG = 2000.0
PROFILES = ("color", "pencil", "bw", "original")


@dataclass
class EnhanceParams:
    profile: str = "pencil"         # color | pencil | bw | original
    illum_strength: float = 1.0     # 0 = keep lighting, 1 = full reflectance recovery
    white_pct: float = 60.0         # percentile of R used as the paper-white reference
    white_margin: float = 0.97
    black_pct: float = 0.5
    gamma: float = 1.3              # >1 darkens faint mid-tones (graphite), paper stays white
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    denoise_sigma: float = 18.0     # bilateral range sigma
    unsharp_sigma: float = 1.2      # px @ REF_LONG
    unsharp_amount: float = 0.8
    unsharp_threshold: float = 3.0
    saturation: float = 1.25
    sauvola_window: int = 35        # px @ REF_LONG
    sauvola_k: float = 0.22
    despeckle_area: float = 8.0     # px^2 @ REF_LONG
    brightness: float = 0.0         # manual override, -100..100
    contrast: float = 0.0           # manual override, -100..100

    def copy(self, **changes) -> "EnhanceParams":
        return replace(self, **changes)

    def as_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


# --------------------------------------------------------------------------- building blocks
def estimate_illumination(channel: np.ndarray, work_long: int = 512) -> np.ndarray:
    """Smooth illumination field L(x, y) of one channel (float32, same size as input)."""
    h, w = channel.shape[:2]
    s = min(1.0, work_long / float(max(h, w)))
    small = cv2.resize(channel, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA) if s < 1 else channel.copy()
    k = odd(max(small.shape) / 45.0, 7)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)        # erase strokes
    bg = cv2.medianBlur(bg, odd(2 * k + 1))                      # erase leftover blobs
    bg = cv2.GaussianBlur(bg, (0, 0), k * 0.8)                   # smooth light field
    field = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    return np.maximum(field, 1.0)


def divide_illumination(channel: np.ndarray, field: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """R = I / L * 255 with partial strength (blend L towards its mean)."""
    I = channel.astype(np.float32)
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength < 1.0:
        field = field * strength + float(field.mean()) * (1.0 - strength)
    return np.clip(I / (field + 1e-3) * 255.0, 0, 255)


def percentile_stretch(img: np.ndarray, black_pct: float, white_pct: float,
                       white_margin: float = 0.97, ref: np.ndarray | None = None) -> np.ndarray:
    """Linear black/white point stretch (float in, float 0..255 out)."""
    sample = (ref if ref is not None else img)[::4, ::4]
    white = float(np.percentile(sample, white_pct)) * white_margin
    black = float(np.percentile(sample, black_pct))
    black = min(black, white * 0.55)                 # never more than ~2.2x gain
    if white - black < 20:
        return np.clip(img, 0, 255)
    return np.clip((img - black) * (255.0 / (white - black)), 0, 255)


def gamma_lut(img_u8: np.ndarray, gamma: float) -> np.ndarray:
    if abs(gamma - 1.0) < 1e-3:
        return img_u8
    lut = (np.power(np.arange(256) / 255.0, gamma) * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img_u8, lut)


def ink_selective_clahe(gray_u8: np.ndarray, clip: float, grid: int = 8,
                        lo: float = 205.0, hi: float = 245.0) -> np.ndarray:
    """CLAHE that only ever *darkens* ink-range pixels.

    Plain CLAHE on a normalised page redistributes the huge paper histogram spike and
    turns paper noise into grey blotches. Here CLAHE's output is used only for pixels
    darker than paper (intensity-weighted blend) and only where it increases contrast.
    """
    if clip <= 0:
        return gray_u8
    cl = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(grid, grid)).apply(gray_u8)
    g = gray_u8.astype(np.float32)
    w = 1.0 - smoothstep(lo, hi, g)                  # 1 for ink, 0 for paper
    out = g + w * (np.minimum(cl.astype(np.float32), g) - g)
    return np.clip(out, 0, 255).astype(np.uint8)


def unsharp_mask(gray_u8: np.ndarray, sigma: float, amount: float, threshold: float = 3.0,
                 overshoot: float = 10.0) -> np.ndarray:
    """Frequency-controlled unsharp mask with noise threshold and halo (overshoot) clamp."""
    if amount <= 0:
        return gray_u8
    g = gray_u8.astype(np.float32)
    blur = cv2.GaussianBlur(g, (0, 0), max(sigma, 0.3))
    detail = g - blur
    if threshold > 0:
        detail *= np.clip((np.abs(detail) - threshold) / threshold, 0.0, 1.0)
    out = g + amount * detail
    k = np.ones((3, 3), np.uint8)
    lo = cv2.erode(g, k) - overshoot
    hi = cv2.dilate(g, k) + overshoot
    return np.clip(np.clip(out, lo, hi), 0, 255).astype(np.uint8)


def sauvola_threshold(gray_u8: np.ndarray, window: int, k: float = 0.22, R: float = 128.0) -> np.ndarray:
    """Sauvola local threshold T = m * (1 + k (s / R - 1)); white paper = 255, ink = 0."""
    g = gray_u8.astype(np.float32)
    win = (window, window)
    mean = cv2.boxFilter(g, -1, win, borderType=cv2.BORDER_REPLICATE)
    sqmean = cv2.boxFilter(g * g, -1, win, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(sqmean - mean * mean, 0))
    T = mean * (1.0 + k * (std / R - 1.0))
    return np.where(g > T, 255, 0).astype(np.uint8)


def despeckle(binary: np.ndarray, min_area: int) -> np.ndarray:
    """Remove isolated ink blobs smaller than min_area pixels."""
    if min_area <= 1:
        return binary
    ink = (binary < 128).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n <= 1:
        return binary
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return np.where(keep[labels], 0, 255).astype(np.uint8)


def apply_brightness_contrast(img: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    if abs(brightness) < 0.5 and abs(contrast) < 0.5:
        return img
    alpha = 1.0 + contrast / 100.0
    beta = brightness * 1.28
    out = (img.astype(np.float32) - 128.0) * alpha + 128.0 + beta
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- pipeline
def enhance(page_bgr: np.ndarray, params: EnhanceParams):
    """Run the selected profile. Returns (output image, debug dict)."""
    h, w = page_bgr.shape[:2]
    f = max(h, w) / REF_LONG                      # spatial scale factor
    p = params
    debug: dict = {}

    if p.profile == "original":
        out = apply_brightness_contrast(page_bgr, p.brightness, p.contrast)
        debug["illumination"] = estimate_illumination(to_gray(page_bgr))
        return out, debug

    sigma = p.unsharp_sigma * f
    if p.profile == "color":
        chans = cv2.split(page_bgr)
        fields = [estimate_illumination(c) for c in chans]
        R = cv2.merge([divide_illumination(c, fl, p.illum_strength) for c, fl in zip(chans, fields)])
        lum = R.mean(axis=2)
        R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin, ref=lum).astype(np.uint8)
        if p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        lab = cv2.cvtColor(R, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        L = gamma_lut(L, p.gamma)
        L = ink_selective_clahe(L, p.clahe_clip, p.clahe_grid)
        L = unsharp_mask(L, sigma, p.unsharp_amount, p.unsharp_threshold)
        lab[:, :, 0] = L
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * p.saturation, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        # "Magic colour": near-white, unsaturated pixels become pure paper white.
        S, V = hsv[:, :, 1], hsv[:, :, 2]
        t = smoothstep(215.0, 240.0, V) * (1.0 - smoothstep(25.0, 55.0, S))
        out = (out.astype(np.float32) + t[:, :, None] * (255.0 - out.astype(np.float32))).astype(np.uint8)
        debug["illumination"] = np.mean(fields, axis=0)
        debug["reflectance"] = R
    else:
        L = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        field = estimate_illumination(L)
        R = divide_illumination(L, field, p.illum_strength)
        R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin).astype(np.uint8)
        if p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        g = gamma_lut(R, p.gamma)
        g = ink_selective_clahe(g, p.clahe_clip, p.clahe_grid)
        g = unsharp_mask(g, sigma, p.unsharp_amount, p.unsharp_threshold)
        if p.profile == "bw":
            win = odd(p.sauvola_window * f, 11)
            out = sauvola_threshold(g, win, p.sauvola_k)
            out = despeckle(out, int(round(p.despeckle_area * f * f)))
        else:
            out = g
        debug["illumination"] = field
        debug["reflectance"] = R

    out = apply_brightness_contrast(out, p.brightness, p.contrast)
    return out, debug
