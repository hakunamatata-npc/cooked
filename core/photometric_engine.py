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
PROFILES = ("natural", "color", "pencil", "bw", "original")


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
    stroke_weight: float = -1.0     # px @ REF_LONG; < 0 thinner strokes, > 0 bolder
    lines: str = "fade"             # ruled/grid lines: keep | fade | remove
    ai_strength: float = 1.0        # offline AI handwriting enhancer (deblur + thin), 0 = off
    deblur: bool = True             # measured-blur Richardson-Lucy deconvolution (Natural Color)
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


_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def adjust_stroke_weight(gray_u8: np.ndarray, delta_px: float) -> np.ndarray:
    """Thin (delta < 0) or embolden (delta > 0) dark strokes by a fractional pixel amount.

    Grey-level morphology (max filter = paper grows into the stroke) blended for the
    fractional part. Hairlines (<= 2 px, e.g. faint pencil) are protected so thinning
    never deletes them.
    """
    if abs(delta_px) < 0.05:
        return gray_u8
    r = abs(delta_px)
    k = int(r)
    frac = r - k
    op = cv2.dilate if delta_px < 0 else cv2.erode

    def morph(rad):
        if rad == 0:
            return gray_u8
        return op(gray_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))

    out = morph(k).astype(np.float32) * (1 - frac) + morph(k + 1).astype(np.float32) * frac
    if delta_px < 0:
        hair = (cv2.morphologyEx(gray_u8, cv2.MORPH_CLOSE, _K3).astype(np.int16) - gray_u8) > 25
        out[hair] = gray_u8[hair]
    return np.clip(out, 0, 255).astype(np.uint8)


def binarize_smooth(gray_u8: np.ndarray, window: int, k: float, stroke_delta_px: float) -> np.ndarray:
    """Sauvola at 2x supersampling + stroke-weight + contour smoothing, back to 1x.

    Working at twice the resolution and median-filtering the binary contour averages the
    stroke boundary positions, so edges come out smooth instead of pixel-jagged, and the
    stroke weight can be changed in half-pixel steps.
    """
    h, w = gray_u8.shape
    up = cv2.resize(gray_u8, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    ink = (sauvola_threshold(up, odd(window * 2, 21), k) == 0).astype(np.uint8)
    ink = (cv2.medianBlur(ink * 255, 3) > 0).astype(np.uint8)     # smooth contours first
    steps = min(4, int(round(abs(stroke_delta_px) * 2)))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for _ in range(steps):
        if stroke_delta_px < 0:
            # strokes <= 4 px at 2x (<= 2 px at 1x, e.g. pencil lines) are never thinned,
            # so they cannot break into dashes; only bold strokes lose weight
            thin_parts = ink & (1 - cv2.morphologyEx(ink, cv2.MORPH_OPEN, k5))
            ink = cv2.erode(ink, _K3) | thin_parts
        else:
            ink = cv2.dilate(ink, _K3)
    down = cv2.resize(ink * 255, (w, h), interpolation=cv2.INTER_AREA)
    return np.where(down >= 110, 0, 255).astype(np.uint8)


def ruled_line_mask(gray_u8: np.ndarray):
    """Pixels of ruled / grid / margin lines that are lighter than handwriting.

    Long thin straight structures are found by morphological opening with long
    horizontal and vertical kernels on a half-resolution 'not paper' mask; pixels much
    darker than the typical line tone are treated as ink crossing the line and kept.
    Returns (mask bool, number of line structures).
    """
    h, w = gray_u8.shape
    small = cv2.resize(gray_u8, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    faint = (small < 238).astype(np.uint8)
    sh, sw = small.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(0.035 * sw)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(0.035 * sh))))
    hl = cv2.morphologyEx(faint, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(faint, cv2.MORPH_OPEN, vk)

    def long_only(m, axis_len, horizontal):
        # Printed rules / grid / margin lines run across most of the sheet; a drawn box,
        # fraction bar or underline does not - keep only structures spanning > 50 %.
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return m, 0
        ext = st[:, cv2.CC_STAT_WIDTH] if horizontal else st[:, cv2.CC_STAT_HEIGHT]
        keep = ext >= 0.5 * axis_len
        keep[0] = False
        return keep[lab].astype(np.uint8), int(keep.sum())

    hl, n_h = long_only(hl, sw, True)
    vl, n_v = long_only(vl, sh, False)
    lines = hl | vl
    if n_h + n_v == 0 or lines.mean() < 0.001:
        return np.zeros((h, w), bool), 0
    lines = cv2.resize(lines * 255, (w, h), interpolation=cv2.INTER_NEAREST)
    core = (lines > 0) & (gray_u8 < 238)
    if not core.any():
        return np.zeros((h, w), bool), 0
    # Typical line darkness, measured on the line pixels themselves (not the paper around).
    tone = float(np.percentile(gray_u8[core], 35))
    ink_cut = tone - max(28.0, 0.45 * (255.0 - tone))
    lines = cv2.dilate(lines, _K3) > 0
    return lines & (gray_u8 >= ink_cut), int(n_h + n_v)


def suppress_lines(img: np.ndarray, gray_u8: np.ndarray, mode: str):
    """Fade or remove ruled/grid lines (img may be grey or BGR). Returns (img, n_lines)."""
    if mode not in ("fade", "remove"):
        return img, 0
    mask, n = ruled_line_mask(gray_u8)
    if n == 0 or not mask.any():
        return img, 0
    out = img.astype(np.float32)
    amount = 1.0 if mode == "remove" else 0.7
    out[mask] = out[mask] + amount * (255.0 - out[mask])
    return np.clip(out, 0, 255).astype(np.uint8), n


def ink_black_point(gray_u8: np.ndarray, target: float = 30.0, max_gain: float = 2.5) -> np.ndarray:
    """Make writing more visible: bring the darkest ink to a solid near-black level.

    Darkness (255 - value) is scaled so the 5th percentile of ink pixels reaches `target`.
    The gain fades out for pixels close to paper white (blur halo, paper grain), so letters
    get darker without getting fatter.
    """
    ink = gray_u8 < 200
    if ink.mean() < 0.002:
        return gray_u8
    p = float(np.percentile(gray_u8[ink][::3], 5))
    if p <= target + 5:
        return gray_u8
    k = min(max_gain, (255.0 - target) / max(255.0 - p, 1.0))
    g = gray_u8.astype(np.float32)
    w = smoothstep(150.0, 232.0, g)                   # 0 = ink (full gain), 1 = near paper (no gain)
    gain = k * (1 - w) + w
    return np.clip(255.0 - (255.0 - g) * gain, 0, 255).astype(np.uint8)


def apply_brightness_contrast(img: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    if abs(brightness) < 0.5 and abs(contrast) < 0.5:
        return img
    alpha = 1.0 + contrast / 100.0
    beta = brightness * 1.28
    out = (img.astype(np.float32) - 128.0) * alpha + 128.0 + beta
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- deblurring
def estimate_blur_sigma(gray_u8: np.ndarray, probe: float = 1.5) -> float:
    """Gaussian blur radius of the page, measured on its own edges (re-blur ratio method).

    For an edge blurred by sigma, re-blurring with `probe` lowers its gradient peak by
    R = sqrt((sigma^2 + probe^2) / sigma^2), so sigma = probe / sqrt(R^2 - 1). The
    median over strong edges is robust to texture and noise (Zhuo & Sim, 2011).
    """
    h, w = gray_u8.shape
    s = min(1.0, 1400.0 / max(h, w))
    if s < 1:                                         # measure at a fixed scale, report at page scale
        gray_u8 = cv2.resize(gray_u8, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    g = gray_u8.astype(np.float32)
    edges = cv2.Canny(gray_u8, 40, 120) > 0
    m1 = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gb = cv2.GaussianBlur(g, (0, 0), probe)
    m2 = cv2.magnitude(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3))
    sel = edges & (m1 > 40)
    if sel.sum() < 200:
        return 0.0
    R = m1[sel] / np.maximum(m2[sel], 1e-3)
    R = R[(R > 1.02) & (R < 8.0)]
    if R.size < 200:
        return 0.0
    raw = float(np.median(probe / np.sqrt(R * R - 1.0)))
    # Calibrated on rendered handwriting blurred by known Gaussians (sigma 0..2.6 px):
    # anti-aliased sharp strokes already read ~0.6 (Sobel + stroke width), and thin
    # strokes compress the scale, so true sigma ~= 2.3 * (raw - 0.6).
    sig = max(0.0, 2.3 * (raw - 0.6))
    return float(np.clip(sig / s, 0.0, 6.0))


def deconvolve_rl(img: np.ndarray, sigma: float, iters: int = 12) -> np.ndarray:
    """Richardson-Lucy deconvolution with a Gaussian PSF, halo-clamped.

    img: float32 in ~[0, 1] (paper ~1). Bright overshoot ("ringing" above the paper
    level) is clamped to the local maximum of the input; darkening of strokes is allowed.
    """
    x = np.clip(img, 1e-3, 1.5).astype(np.float32)
    est = x.copy()
    for _ in range(iters):
        c = cv2.GaussianBlur(est, (0, 0), sigma)
        est *= cv2.GaussianBlur(x / np.maximum(c, 1e-3), (0, 0), sigma)
    k = odd(2 * sigma + 1, 3)
    hi = cv2.dilate(x, np.ones((k, k), np.uint8)) + 0.02
    lo = cv2.erode(x, np.ones((k, k), np.uint8)) - 0.35
    return np.clip(np.clip(est, lo, hi), 0.0, 1.2)


NATURAL_AI_SHARE = 0.3          # AI share on top of deconvolution (best fidelity, measured)
NATURAL_STROKE_ZERO = -1.0      # slider value that means "no thinning" in Natural Color


def enhance_natural(page_bgr: np.ndarray, p: "EnhanceParams", f: float, use_ai: bool, debug: dict):
    """Natural Color: keeps every colour (paper, ink, highlighter, grid, margin).

    Processing happens on luminance normalised by the illumination field (paper ~1):
    measured-blur Richardson-Lucy deconvolution does the real deblurring, the AI ink
    enhancer adds a gentle 30 % polish (more drifts from the true stroke shapes), and
    faint ink is darkened. The new luminance is applied to the photo as a per-pixel
    gain on all three channels - exactly how light acts on a surface - so hue AND
    saturation are preserved, also where shadows are lifted. The page is re-lit with its
    own paper brightness (Shadow-removal slider), never bleached to white.
    """
    bgr = page_bgr.astype(np.float32)
    Y8 = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2GRAY)
    Y = Y8.astype(np.float32)
    field = estimate_illumination(Y8)
    paper = float(np.percentile(Y[::4, ::4], 85))
    Rn = Y / field                                            # paper ~1
    sigma = estimate_blur_sigma(Y8) if p.deblur else 0.0
    debug["blur_sigma"] = round(sigma, 2)
    if sigma >= 0.6:
        iters = int(np.clip(6 + 5 * sigma, 8, 25))
        Rn = deconvolve_rl(Rn, min(sigma, 4.0), iters)
        debug["deblur_iters"] = iters
    R8 = np.clip(Rn * 255.0, 0, 255).astype(np.uint8)
    if p.lines == "remove":
        R8, debug["lines"] = suppress_lines(R8, R8, "remove")
    if use_ai:
        from .ink_ai import enhance_ink
        R8, debug["ai"] = enhance_ink(R8, p.ai_strength * NATURAL_AI_SHARE)
    R8 = adjust_stroke_weight(R8, (p.stroke_weight - NATURAL_STROKE_ZERO) * f)
    R8 = ink_black_point(R8, target=45.0, max_gain=1.8)
    Rn2 = R8.astype(np.float32) / 255.0
    s = float(np.clip(p.illum_strength, 0.0, 1.0))
    light = field * (1.0 - s) + paper * s
    Y_out = Rn2 * light
    gain = np.clip(Y_out / np.maximum(Y, 1.0), 0.1, 4.0)
    out = bgr * gain[:, :, None]
    # Where a blur halo became paper again, give it the paper's own colour (otherwise a
    # faint coloured fringe of the ink would remain).
    Rn0 = np.clip(Y / field, 0, 1)
    wpap = np.clip((Rn2 - Rn0) / np.maximum(1.0 - Rn0, 0.05), 0.0, 1.0)
    paper_mask = Rn0 > 0.92
    if paper_mask.any():
        chroma = np.median((bgr / np.maximum(Y, 1.0)[:, :, None])[paper_mask][::7], axis=0)
        out = out * (1 - wpap[:, :, None]) + (Y_out[:, :, None] * chroma[None, None, :]) * wpap[:, :, None]
    debug["illumination"] = field
    debug["reflectance"] = R8
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- pipeline
def enhance(page_bgr: np.ndarray, params: EnhanceParams, proxy: bool = False):
    """Run the selected profile. Returns (output image, debug dict).

    ``proxy=True`` is the optimiser's fast path on a small copy: no line suppression,
    no supersampled binarisation, no stroke-weight change (they do not affect the
    ink/paper separation the optimiser scores).
    """
    h, w = page_bgr.shape[:2]
    f = max(h, w) / REF_LONG                      # spatial scale factor
    p = params.copy(lines="keep", stroke_weight=0.0, ai_strength=0.0) if proxy else params
    debug: dict = {}
    use_ai = p.ai_strength > 0.01 and p.profile != "original"
    if use_ai:
        from .ink_ai import enhance_ink
        # the network already deblurs/denoises: soften the classical sharpening + denoise
        p = p.copy(unsharp_amount=p.unsharp_amount * 0.4, denoise_sigma=min(p.denoise_sigma, 10.0))

    if p.profile == "original":
        out = apply_brightness_contrast(page_bgr, p.brightness, p.contrast)
        debug["illumination"] = estimate_illumination(to_gray(page_bgr))
        return out, debug

    if p.profile == "natural":
        out = enhance_natural(page_bgr, params if not proxy else p, f, use_ai, debug)
        return apply_brightness_contrast(out, p.brightness, p.contrast), debug

    sigma = p.unsharp_sigma * f
    if p.profile == "color":
        chans = cv2.split(page_bgr)
        fields = [estimate_illumination(c) for c in chans]
        R = cv2.merge([divide_illumination(c, fl, p.illum_strength) for c, fl in zip(chans, fields)])
        lum = R.mean(axis=2)
        R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin, ref=lum).astype(np.uint8)
        if p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        R, debug["lines"] = suppress_lines(R, cv2.cvtColor(R, cv2.COLOR_BGR2GRAY), p.lines)
        lab = cv2.cvtColor(R, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        if use_ai:
            L, debug["ai"] = enhance_ink(L, p.ai_strength)
        if not proxy:
            L = ink_black_point(L)
        L = gamma_lut(L, p.gamma)
        L = ink_selective_clahe(L, p.clahe_clip, p.clahe_grid)
        L = unsharp_mask(L, sigma, p.unsharp_amount, p.unsharp_threshold)
        L = adjust_stroke_weight(L, p.stroke_weight * f)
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
        # Grid/ruled lines are faded first, while they are still smooth and continuous;
        # the AI would otherwise sharpen them into crisp (darker, dotted) lines.
        R, debug["lines"] = suppress_lines(R, R, "remove" if (p.lines == "fade" and p.profile == "bw") else p.lines)
        if use_ai:
            R, debug["ai"] = enhance_ink(R, p.ai_strength)
        elif p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        if not proxy:
            R = ink_black_point(R)
        g = gamma_lut(R, p.gamma)
        g = ink_selective_clahe(g, p.clahe_clip, p.clahe_grid)
        g = unsharp_mask(g, sigma, p.unsharp_amount, p.unsharp_threshold)
        if p.profile == "bw":
            win = odd(p.sauvola_window * f, 11)
            if proxy:
                out = sauvola_threshold(g, win, p.sauvola_k)
            else:
                out = binarize_smooth(g, win, p.sauvola_k, p.stroke_weight * f)
            out = despeckle(out, int(round(p.despeckle_area * f * f)))
        else:
            out = adjust_stroke_weight(g, p.stroke_weight * f)
        debug["illumination"] = field
        debug["reflectance"] = R

    out = apply_brightness_contrast(out, p.brightness, p.contrast)
    return out, debug
