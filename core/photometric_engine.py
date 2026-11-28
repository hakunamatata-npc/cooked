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

from .imgutils import estimate_noise_sigma, odd, smoothstep, to_gray

REF_LONG = 2000.0
PROFILES = ("color", "natural", "pencil", "bw", "original")


@dataclass
class EnhanceParams:
    profile: str = "pencil"         # color | natural | pencil | bw | original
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
    ink_threshold: float = 0.5      # B&W: ink if darker than this share of its stroke's contrast
    separation: float = 1.0         # letter separation strength (0 = off)
    despeckle_area: float = 8.0     # px^2 @ REF_LONG
    stroke_weight: float = -0.6     # px @ REF_LONG; < 0 thinner strokes, > 0 bolder
    lines: str = "thin"             # ruled/grid lines: thin | fade | remove | keep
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




# --------------------------------------------------------------------------- letter separation
def stroke_radius(blur_px: float) -> int:
    """How far to look for a stroke's dark core: the blur spread (~2 sigma) plus a half stroke."""
    return int(np.clip(round(2.2 * max(blur_px, 0.6) + 1.0), 3, 14))


def contrast_floor(gray_u8: np.ndarray) -> float:
    """Smallest stroke contrast that is not noise (levels)."""
    return max(16.0, 4.0 * estimate_noise_sigma(gray_u8[::2, ::2]))


def local_stroke_contrast(gray_u8: np.ndarray, radius: int):
    """Relative darkness of every pixel: t = 0 at the local paper level, 1 at the darkest
    stroke core within ``radius``. Returns (t, span) with span = paper - core (levels).

    A webcam blurs every stroke into a grey skirt that reaches into the gaps between
    letters. Thresholds tied to paper white (Sauvola, gamma, CLAHE) count that skirt as ink,
    which fattens strokes until neighbouring letters fuse. The edge of a blurred stroke lies
    where it is half as dark as its own core, whatever the blur - so judging each pixel
    against its own stroke keeps the true stroke width and keeps the gaps open.
    """
    g = gray_u8.astype(np.float32)
    k = 2 * radius + 1
    core = cv2.erode(g, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    core = np.minimum(cv2.GaussianBlur(core, (0, 0), max(1.0, radius / 2.0)), g)
    h, w = g.shape                                   # paper level: smooth local maximum
    s = 4
    small = cv2.resize(g, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_AREA)
    kp = odd(4 * radius / s + 1, 3)
    paper = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (kp, kp)))
    paper = cv2.resize(cv2.GaussianBlur(paper, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    paper = np.maximum(paper, g)
    span = paper - core
    t = (paper - g) / np.maximum(span, 1.0)
    return t, span


def separate_strokes(gray_u8: np.ndarray, radius: int, floor: float, softness: float = 0.2) -> np.ndarray:
    """Clarity: steepen every stroke edge around its half-darkness point.

    The grey blur skirt between letters goes back to paper, stroke cores keep their own
    darkness (faint pencil stays faint), edges stay anti-aliased. Areas without a real
    stroke (span below the noise floor) are left untouched.
    """
    g = gray_u8.astype(np.float32)
    t, span = local_stroke_contrast(gray_u8, radius)
    paper = g + t * span                              # local paper level per pixel
    s = smoothstep(0.5 - softness, 0.5 + softness, t)
    sharp = paper - s * span
    w = smoothstep(0.6 * floor, floor, span)
    return np.clip(g + w * (sharp - g), 0, 255).astype(np.uint8)


def binarize_strokes(gray_u8: np.ndarray, radius: int, floor: float, threshold: float,
                     stroke_delta_px: float, supersample: bool = True) -> np.ndarray:
    """Ink where a pixel is darker than ``threshold`` of its own stroke's contrast (0.5 = the
    edge of a blurred stroke). The decision is made on a smooth map upsampled 2x, so contours
    come out smooth and stroke weight can change in half-pixel steps."""
    t, span = local_stroke_contrast(gray_u8, radius)
    h, w = gray_u8.shape
    if not supersample:
        return np.where((t > threshold) & (span > floor), np.uint8(0), np.uint8(255))
    t2 = cv2.resize(t, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    s2 = cv2.resize(span, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
    ink = ((t2 > threshold) & (s2 > floor)).astype(np.uint8)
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
    return np.where(down >= 110, np.uint8(0), np.uint8(255))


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
    return np.where(keep[labels], np.uint8(0), np.uint8(255))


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


# --------------------------------------------------------------------------- notebook lines
LINE_MODES = ("thin", "fade", "remove", "keep")


def find_rule_lines(gray_u8: np.ndarray, band_px: float = 4.0):
    """Printed ruled / grid / margin lines of a notebook page.

    Webcam views of a notebook show the printed lines faint, blurred and broken by noise
    and compression, so they are found by evidence that adds up along a line: a directional
    black-hat (closing across the line minus the image) keeps dark structures thinner than
    a few pixels, and averaging it along the line direction lets a long line accumulate
    while short pen strokes wash out. Bands thicker than a printed line (rows of text) are
    rejected. Pieces of the same line (broken by handwriting or a fold) are merged, each
    line gets a smooth fit (a gentle curve is allowed for pages that bow), and it must span
    > 50 % of the sheet - a drawn box, fraction bar or underline does not.

    Returns (removal mask bool at full size, list of lines). The mask is a band of
    ``band_px`` along each fitted line; pixels much darker than the line tone are ink
    crossing the line and are not in it.
    """
    h, w = gray_u8.shape
    small = cv2.resize(gray_u8, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA).astype(np.float32)
    sh, sw = small.shape
    noise = estimate_noise_sigma(small)
    lines: list[dict] = []
    for horizontal in (True, False):
        along, across = (sw, sh) if horizontal else (sh, sw)
        kh = odd(max(7, 0.012 * across))
        across_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh) if horizontal else (kh, 1))
        blackhat = cv2.morphologyEx(small, cv2.MORPH_CLOSE, across_k) - small
        L = max(15, int(0.05 * along))
        resp = cv2.blur(blackhat, (L, 1) if horizontal else (1, L))
        thr = float(np.median(resp)) + max(2.0, 5.0 * noise / np.sqrt(L))
        m = (resp > thr).astype(np.uint8)
        lk = max(15, int(0.035 * along))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (lk, 1) if horizontal else (1, lk)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        found: list[dict] = []
        if n <= 1:
            continue
        ext = st[:, cv2.CC_STAT_WIDTH] if horizontal else st[:, cv2.CC_STAT_HEIGHT]
        thick = st[:, cv2.CC_STAT_AREA] / np.maximum(ext, 1)
        cand = np.flatnonzero((ext >= 0.12 * along) & (thick <= max(4.0, 0.008 * across)))
        cand = cand[cand > 0]
        if cand.size == 0:
            continue
        ys, xs = np.nonzero(np.isin(lab, cand))
        labs = lab[ys, xs]
        u, v = (xs, ys) if horizontal else (ys, xs)
        order = np.argsort(labs, kind="stable")
        u, v, labs = u[order], v[order], labs[order]
        cuts = np.flatnonzero(np.diff(labs)) + 1
        segs = []
        for uu, vv in zip(np.split(u, cuts), np.split(v, cuts)):
            a, b = np.polyfit(uu.astype(np.float64), vv.astype(np.float64), 1)
            segs.append({"u": uu, "v": vv, "a": a, "vc": a * along / 2.0 + b})
        segs.sort(key=lambda sg: sg["vc"])
        groups: list[list[dict]] = []
        tol = max(2.0, 0.004 * across)
        for sg in segs:
            if groups and abs(sg["vc"] - groups[-1][-1]["vc"]) < tol and abs(sg["a"] - groups[-1][-1]["a"]) < 0.02:
                groups[-1].append(sg)
            else:
                groups.append([sg])
        for grp in groups:
            uu = np.concatenate([g["u"] for g in grp])
            vv = np.concatenate([g["v"] for g in grp])
            u0, u1 = int(uu.min()), int(uu.max())
            covered = np.zeros(along, bool)
            covered[uu] = True
            if u1 - u0 < 0.5 * along or covered.mean() < 0.3:
                continue
            coef = np.polyfit(uu.astype(np.float64), vv.astype(np.float64), 1)
            coef = _refine_on_ridge(coef, u0, u1, blackhat, horizontal, across, noise)
            found.append({"horizontal": horizontal, "coef": coef, "u0": u0, "u1": u1})
        lines += _complete_grid(found, resp, thr, along, across, horizontal, blackhat, noise)
    if not lines:
        return np.zeros((h, w), bool), []
    band = np.zeros((h, w), np.uint8)
    centre = []
    for ln in lines:
        pts = _line_points(ln)
        cv2.polylines(band, [np.rint(pts * 16).astype(np.int32).reshape(-1, 1, 2)], False, 255,
                      max(3, int(round(band_px))), cv2.LINE_8, 4)
        q = np.rint(pts).astype(np.int64)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        centre.append(gray_u8[q[ok, 1], q[ok, 0]])
    # Typical line darkness, measured on the line centres themselves (not the paper around).
    tone = float(np.median(np.concatenate(centre)))
    ink_cut = tone - max(28.0, 0.45 * (255.0 - tone))
    deep_cut = tone - max(60.0, 0.8 * (255.0 - tone))  # as dark as pen ink
    for ln in lines:
        ln["ink_cut"] = ink_cut
    in_band = band > 0
    # Darker-than-line pixels are ink crossing the line - if they belong to a stroke that
    # continues outside the line's band, or are as dark as pen ink (a decimal point on a
    # ruled line). Darker blotches confined to the band are just the blurred, compressed
    # line itself and are erased with it.
    dark = (gray_u8 < ink_cut) & cv2.dilate(band, _K3).astype(bool)
    n, lab = cv2.connectedComponents(dark.astype(np.uint8), connectivity=8)
    ink = np.zeros(n, bool)
    if n > 1:
        ink[np.unique(lab[dark & ~in_band])] = True
        mins = np.full(n, 255, np.int32)
        np.minimum.at(mins, lab[dark], gray_u8[dark].astype(np.int32))
        ink |= mins < deep_cut
        ink[0] = False
    return in_band & ~ink[lab], lines


def _line_centre(ln: dict, along: int) -> float:
    return float(np.polyval(ln["coef"], along / 2.0))


def _refine_on_ridge(coef: np.ndarray, u0: int, u1: int, blackhat: np.ndarray, horizontal: bool,
                     across: int, noise: float, slope: float | None = None, window: int = 4) -> np.ndarray:
    """Put a line exactly on the printed line: find the black-hat ridge (sub-pixel) at every
    step along it and fit a straight line robustly, so places where handwriting crosses the
    line (which pull a plain fit sideways) are dropped as outliers. With ``slope`` given
    (the shared slope of a parallel grid) only the line's position is fitted."""
    us = np.arange(u0, u1 + 1, 2, dtype=np.float64)
    base = np.polyval(coef, us)
    offs = np.arange(-window, window + 1)
    vv = np.clip(np.rint(base[:, None] + offs[None, :]).astype(np.int64), 0, across - 1)
    ui = np.rint(us).astype(np.int64)[:, None]
    vals = blackhat[vv, ui] if horizontal else blackhat[ui, vv]
    k = np.argmax(vals, axis=1)
    peak = vals[np.arange(len(k)), k]
    inner = (k > 0) & (k < len(offs) - 1) & (peak > max(2.0, 3.0 * noise))
    if inner.sum() < max(20, 0.3 * len(us)):              # too little ridge to improve on the fit
        if slope is None:
            return coef
        mid = (u0 + u1) / 2.0
        return np.array([slope, float(np.polyval(coef, mid)) - slope * mid])
    i = np.flatnonzero(inner)
    a, b, c = vals[i, k[i] - 1], vals[i, k[i]], vals[i, k[i] + 1]
    den = a - 2 * b + c
    delta = np.where(np.abs(den) > 1e-6, 0.5 * (a - c) / den, 0.0)
    pos = base[i] + offs[k[i]] + np.clip(delta, -0.5, 0.5)
    u = us[i]
    keep = np.ones(len(u), bool)

    def fit(m):
        if slope is None:
            return np.polyfit(u[m], pos[m], 1)
        return np.array([slope, float(np.median(pos[m] - slope * u[m]))])

    cf = fit(keep)
    for _ in range(5):                                 # fit, drop outliers, refit
        res = np.abs(np.polyval(cf, u) - pos)
        new_keep = res < max(0.75, 2.5 * float(np.median(res[keep])))
        if new_keep.sum() < 10 or (new_keep == keep).all():
            break
        keep = new_keep
        cf = fit(keep)
    return cf


def _complete_grid(found: list, resp: np.ndarray, thr: float, along: int, across: int, horizontal: bool,
                   blackhat: np.ndarray, noise: float) -> list:
    """Notebook rulings and grids are evenly spaced and parallel. When the lines found so far
    share a spacing, they get the grid's common slope (one line crossed by handwriting cannot
    tilt), the ones that dense handwriting hid are predicted and kept where the image
    supports them (weaker evidence is enough once the spacing is known), and the whole set
    gets one common extent - a regular, complete grid instead of a few broken lines."""
    # One or two irregular lines are margin lines - keep them. Three or more lines that do
    # not form a regular set are a grid the camera could not resolve: redrawing a few of
    # them would leave the page half clean, half blotchy, so that direction stays as it is.
    irregular = found if len(found) <= 2 else []
    if len(found) < 4:
        return irregular
    pos = np.array(sorted(_line_centre(ln, along) for ln in found))
    gaps = np.diff(pos)
    spacing = float(np.median(gaps))
    if spacing < 4:
        return irregular
    ratio = gaps / spacing
    on_lattice = np.abs(ratio - np.round(ratio)) < 0.15
    if on_lattice.mean() < 0.7:
        return irregular
    k = np.round((pos - pos[0]) / spacing)
    resid_ok = np.abs(pos - (pos[0] + k * spacing)) < 0.2 * spacing
    A = np.stack([np.ones(int(resid_ok.sum())), k[resid_ok]], axis=1)
    p0, sp = np.linalg.lstsq(A, pos[resid_ok], rcond=None)[0]

    def slot_err(ln):
        q = (_line_centre(ln, along) - p0) / sp
        return abs(q - round(q))

    # one line per grid slot: the closest; a margin line beside a grid line stays separate
    by_slot: dict[int, dict] = {}
    for ln in found:
        if slot_err(ln) < 0.2:
            slot = int(round((_line_centre(ln, along) - p0) / sp))
            if slot not in by_slot or slot_err(ln) < slot_err(by_slot[slot]):
                by_slot[slot] = ln
    on_grid = list(by_slot.values())
    if len(on_grid) < 4:
        return irregular
    slope = float(np.median([ln["coef"][-2] for ln in on_grid]))
    u0 = int(np.median([ln["u0"] for ln in on_grid]))
    u1 = int(np.median([ln["u1"] for ln in on_grid]))
    for ln in on_grid:                                 # common slope and extent: a fixed, regular grid
        ln["coef"] = _refine_on_ridge(ln["coef"], ln["u0"], ln["u1"], blackhat, horizontal, across, noise,
                                      slope=slope, window=2)
        ln["u0"], ln["u1"] = u0, u1
    out = list(found)
    have = np.array([_line_centre(ln, along) for ln in found])
    us = np.arange(u0, u1 + 1, 3)
    for kk in range(int(np.floor(-p0 / sp)), int(np.ceil((across - p0) / sp)) + 1):
        if kk in by_slot:
            continue
        c = p0 + kk * sp
        if c < 0.4 * sp or c > across - 1 - 0.4 * sp:
            continue
        best, best_score = None, 0.0
        for off in np.arange(-0.25 * sp, 0.25 * sp + 0.5, 1.0):
            if np.min(np.abs(have - (c + off))) < 1.5:
                continue                               # that ridge is a line we already have
            vv = np.rint(slope * (us - along / 2.0) + c + off).astype(np.int64)
            ok = (vv >= 0) & (vv < across)
            if ok.sum() < 0.5 * len(us):
                continue
            r = resp[vv[ok], us[ok]] if horizontal else resp[us[ok], vv[ok]]
            score = float((r > 0.7 * thr).mean())
            if score > best_score:
                best, best_score = off, score
        if best is not None and best_score >= 0.25:
            coef = np.array([slope, c + best - slope * along / 2.0])
            coef = _refine_on_ridge(coef, u0, u1, blackhat, horizontal, across, noise, slope=slope, window=2)
            if np.min(np.abs(have - _line_centre({"coef": coef}, along))) < 1.5:
                continue                               # snapped onto a line we already have
            out.append({"horizontal": horizontal, "coef": coef, "u0": u0, "u1": u1})
            have = np.append(have, _line_centre({"coef": coef}, along))
    return out


def _line_points(ln: dict, step: float = 2.0) -> np.ndarray:
    """Full-resolution (x, y) points along a fitted line (fit is at half resolution)."""
    u = np.arange(ln["u0"], ln["u1"] + step, step, dtype=np.float64)
    v = np.polyval(ln["coef"], u)
    u, v = 2.0 * u + 0.5, 2.0 * v + 0.5
    return np.stack([u, v] if ln["horizontal"] else [v, u], axis=1)


def handle_lines(img: np.ndarray, gray_u8: np.ndarray, mode: str, blur_px: float = 1.0):
    """Apply a lines mode to img (grey or BGR). Returns (img, lines to redraw, lines found).

    keep: untouched. fade / remove: printed lines lightened / erased (ink crossing them is
    kept). thin: erased here and redrawn at the very end by ``draw_rule_lines`` - after all
    stroke processing, so every line comes out with the same thin width and the same tone.
    """
    if mode not in ("fade", "remove", "thin"):
        return img, [], 0
    mask, lines = find_rule_lines(gray_u8, band_px=2.0 * blur_px + 3.0)
    if not lines or not mask.any():
        return img, [], 0
    if mode == "thin":                                # remember each line's own colour
        hh, ww = gray_u8.shape
        for ln in lines:
            pts = np.rint(_line_points(ln, 3.0)).astype(np.int64)
            ok = (pts[:, 0] >= 0) & (pts[:, 0] < ww) & (pts[:, 1] >= 0) & (pts[:, 1] < hh)
            xs, ys = pts[ok, 0], pts[ok, 1]
            on = gray_u8[ys, xs] >= ln["ink_cut"]
            px = img[ys[on], xs[on]] if on.any() else img[ys, xs]
            ln["color"] = np.median(px.reshape(len(px), -1), axis=0) if len(px) else np.array([200.0])
    # Erase towards the local paper colour (a closing wipes thin dark lines out), not towards
    # pure white - Natural Color keeps cream or grey paper as it is.
    k = 2 * max(3, int(round(max(img.shape[:2]) / 400.0))) + 1
    paper = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    out = img.astype(np.float32)
    amount = 0.7 if mode == "fade" else 1.0
    out[mask] = out[mask] + amount * (paper[mask].astype(np.float32) - out[mask])
    return np.clip(out, 0, 255).astype(np.uint8), (lines if mode == "thin" else []), len(lines)


def draw_rule_lines(out: np.ndarray, lines: list, f: float, binary: bool = False,
                    paper_level: float = 255.0) -> np.ndarray:
    """Redraw notebook lines thin, straight-or-smooth, all with the same width and lightness,
    underneath the handwriting (ink crossing a line stays on top)."""
    if not lines:
        return out
    thickness = max(1, int(round(1.0 * f)))           # ~0.15 mm on A4, identical for every line
    line_type = cv2.LINE_8 if (binary or thickness == 1) else cv2.LINE_AA
    shift = 4
    layer = np.full(out.shape, 255, np.uint8)
    if out.ndim == 2:
        tones = [float(np.mean(ln["color"])) for ln in lines]
        tone = 0 if binary else int(np.clip(np.median(tones), 150, min(190, paper_level - 35)))
        for ln in lines:
            pts = np.rint(_line_points(ln) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(layer, [pts], False, tone, thickness, line_type, shift)
        if binary:
            # In black & white a line is as dark as the ink: stop it just short of the
            # handwriting (as if it ran behind the writing) so letters stay readable.
            gap = 2 * max(1, int(round(1.5 * f))) + 1
            near_ink = cv2.dilate((out < 128).astype(np.uint8),
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap, gap))) > 0
            layer[near_ink] = 255
    else:
        cols = np.array([ln["color"] if np.size(ln["color"]) == 3 else np.repeat(np.mean(ln["color"]), 3)
                         for ln in lines], np.float32)
        lab = cv2.cvtColor(np.clip(cols, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)
        lab = lab.reshape(-1, 3).astype(np.float32)
        target = float(np.clip(np.median(lab[:, 0]), 150, min(190, paper_level - 35)))
        lab[:, 0] = target                             # same lightness for every line ...
        lab[:, 1:] = 128 + (lab[:, 1:] - 128) * 1.3    # ... each keeps its own (slightly richer) hue
        bgr = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2BGR).reshape(-1, 3)
        for ln, c in zip(lines, bgr):
            pts = np.rint(_line_points(ln) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(layer, [pts], False, tuple(int(x) for x in c), thickness, line_type, shift)
    return np.minimum(out, layer)


def apply_brightness_contrast(img: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    if abs(brightness) < 0.5 and abs(contrast) < 0.5:
        return img
    alpha = 1.0 + contrast / 100.0
    beta = brightness * 1.28
    out = (img.astype(np.float32) - 128.0) * alpha + 128.0 + beta
    return np.clip(out, 0, 255).astype(np.uint8)


def _gamma_below(L: np.ndarray, gamma: float, level: float) -> np.ndarray:
    """Gamma for tones darker than ``level`` (the paper); paper and brighter stay unchanged."""
    if abs(gamma - 1.0) < 1e-3:
        return L
    x = np.clip(L.astype(np.float32) / max(level, 1.0), 0, None)
    y = np.where(x < 1.0, np.power(x, gamma), x) * level
    return np.clip(y, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- pipeline
def enhance(page_bgr: np.ndarray, params: EnhanceParams, proxy: bool = False, blur_px: float = 1.0):
    """Run the selected profile. Returns (output image, debug dict).

    ``blur_px`` is the camera blur in pixels of ``page_bgr`` (about one capture pixel times
    the warp's upsampling); it sets how far letter separation looks for a stroke's core.
    ``proxy=True`` is the optimiser's fast path on a small copy: no line handling, no
    supersampled binarisation, no stroke-weight change.
    """
    h, w = page_bgr.shape[:2]
    f = max(h, w) / REF_LONG                      # spatial scale factor
    p = params.copy(lines="keep", stroke_weight=0.0) if proxy else params
    debug: dict = {}
    radius = stroke_radius(blur_px)

    if p.profile == "original":
        out = apply_brightness_contrast(page_bgr, p.brightness, p.contrast)
        debug["illumination"] = estimate_illumination(to_gray(page_bgr))
        return out, debug

    sigma = p.unsharp_sigma * f
    if p.profile in ("color", "natural"):
        if p.profile == "color":
            # Magic Color: per-channel reflectance -> white paper, vivid ink.
            chans = cv2.split(page_bgr)
            fields = [estimate_illumination(c) for c in chans]
            R = cv2.merge([divide_illumination(c, fl, p.illum_strength) for c, fl in zip(chans, fields)])
            lum = R.mean(axis=2)
            R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin, ref=lum).astype(np.uint8)
            field = np.mean(fields, axis=0)
            paper_level = 255.0
        else:
            # Natural Color: one brightness gain per pixel, the same for B, G and R, evens out
            # the lighting while every colour (paper tint, ink, highlighter) keeps its hue
            # and saturation. No white balancing, no saturation boost.
            # A dim exposure is lifted (paper to at least ~225) with that same common gain.
            field = estimate_illumination(cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)[:, :, 0])
            paper_level = float(np.clip(np.percentile(field, 95), 225.0, 245.0))
            mean_field = float(field.mean())
            gain = (paper_level / field) * p.illum_strength + (paper_level / max(mean_field, 1.0)) * (1.0 - p.illum_strength)
            R = np.clip(page_bgr.astype(np.float32) * np.clip(gain, 0.6, 3.0)[:, :, None], 0, 255).astype(np.uint8)
        if p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma * (0.7 if p.profile == "natural" else 1.0), 3)
        gray = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY)
        if p.profile == "natural":                    # line detection expects paper at ~255
            gray = np.clip(gray.astype(np.float32) * (255.0 / max(paper_level, 1.0)), 0, 255).astype(np.uint8)
        R, lines, n_lines = handle_lines(R, gray, p.lines, blur_px)
        lab = cv2.cvtColor(R, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        if p.separation > 0:
            L = separate_strokes(L, radius, contrast_floor(L), 0.2 / max(p.separation, 0.25))
        if p.profile == "color":
            L = gamma_lut(L, p.gamma)
            L = ink_selective_clahe(L, p.clahe_clip, p.clahe_grid)
        else:
            paper_L = float(np.percentile(L[::4, ::4], 90))
            L = _gamma_below(L, p.gamma, paper_L)
            L = ink_selective_clahe(L, p.clahe_clip, p.clahe_grid, lo=paper_L - 50.0, hi=paper_L - 10.0)
        L = unsharp_mask(L, sigma, p.unsharp_amount, p.unsharp_threshold)
        L = adjust_stroke_weight(L, p.stroke_weight * f)
        lab[:, :, 0] = L
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if p.profile == "color":
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * p.saturation, 0, 255)
            out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            # "Magic colour": near-white, unsaturated pixels become pure paper white.
            S, V = hsv[:, :, 1], hsv[:, :, 2]
            t = smoothstep(215.0, 240.0, V) * (1.0 - smoothstep(25.0, 55.0, S))
            out = (out.astype(np.float32) + t[:, :, None] * (255.0 - out.astype(np.float32))).astype(np.uint8)
        else:
            paper_level = float(np.percentile(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[::4, ::4], 90))
        out = apply_brightness_contrast(out, p.brightness, p.contrast)
        out = draw_rule_lines(out, lines, f, paper_level=paper_level)
        debug["illumination"] = field
        debug["reflectance"] = R
    else:
        L = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        field = estimate_illumination(L)
        R = divide_illumination(L, field, p.illum_strength)
        R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin).astype(np.uint8)
        if p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        R, lines, n_lines = handle_lines(R, R, "remove" if (p.lines == "fade" and p.profile == "bw") else p.lines,
                                         blur_px)
        floor = contrast_floor(R)
        if p.profile == "bw":
            # Brightness/contrast act on the grey image *before* thresholding: afterwards they
            # would turn black ink grey, the page would no longer be pure black/white, and the
            # PDF would store it as a large lossy JPEG instead of a tiny lossless 1-bit image.
            g = apply_brightness_contrast(R, p.brightness, p.contrast)
            g = ink_selective_clahe(g, p.clahe_clip, p.clahe_grid)
            out = binarize_strokes(g, radius, floor, p.ink_threshold, p.stroke_weight * f, supersample=not proxy)
            out = despeckle(out, int(round(p.despeckle_area * f * f)))
            out = draw_rule_lines(out, lines, f, binary=True)
        else:
            g = separate_strokes(R, radius, floor, 0.2 / max(p.separation, 0.25)) if p.separation > 0 else R
            g = gamma_lut(g, p.gamma)
            g = ink_selective_clahe(g, p.clahe_clip, p.clahe_grid)
            g = unsharp_mask(g, sigma, p.unsharp_amount, p.unsharp_threshold)
            out = adjust_stroke_weight(g, p.stroke_weight * f)
            out = apply_brightness_contrast(out, p.brightness, p.contrast)
            out = draw_rule_lines(out, lines, f)
        debug["illumination"] = field
        debug["reflectance"] = R
    debug["lines"] = n_lines
    return out, debug
