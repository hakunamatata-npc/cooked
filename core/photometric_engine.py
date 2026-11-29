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
PROFILES = ("natural", "color", "pencil", "original")


@dataclass
class EnhanceParams:
    profile: str = "pencil"         # color | natural | pencil | original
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
    separation: float = 1.0         # letter separation strength (0 = off)
    stroke_weight: float = -0.6     # px @ REF_LONG; < 0 thinner strokes, > 0 bolder
    lines: str = "thin"             # ruled/grid lines: thin | fade | remove | keep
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


SOFT_LINE_CONTRAST = 38.0       # Vivid Color / Grayscale: lines this many levels below the paper


def draw_rule_lines(out: np.ndarray, lines: list, f: float, paper_level: float = 255.0,
                    soft: bool = False) -> np.ndarray:
    """Redraw notebook lines straight, all with the same width and lightness, underneath the
    handwriting (ink crossing a line stays on top).

    ``soft`` (Vivid Color, Grayscale): a one-pixel hairline, light and without a colour
    boost, so the grid stays in the background and the handwriting stands out. Otherwise
    (Natural Color) the lines keep a tone close to the printed grid and a slightly richer hue.
    """
    if not lines:
        return out
    thickness = 1 if soft else max(1, int(round(1.0 * f)))   # ~0.15 mm on A4, same for every line
    line_type = cv2.LINE_8 if thickness == 1 else cv2.LINE_AA
    shift = 4
    layer = np.full(out.shape, 255, np.uint8)
    if out.ndim == 2:
        tones = [float(np.mean(ln["color"])) for ln in lines]
        if soft:
            tone = int(round(paper_level - SOFT_LINE_CONTRAST))
        else:
            tone = int(np.clip(np.median(tones), 150, min(190, paper_level - 35)))
        for ln in lines:
            pts = np.rint(_line_points(ln) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(layer, [pts], False, tone, thickness, line_type, shift)
    else:
        cols = np.array([ln["color"] if np.size(ln["color"]) == 3 else np.repeat(np.mean(ln["color"]), 3)
                         for ln in lines], np.float32)
        lab = cv2.cvtColor(np.clip(cols, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)
        lab = lab.reshape(-1, 3).astype(np.float32)
        if soft:
            target, chroma = paper_level - SOFT_LINE_CONTRAST, 1.0
        else:
            target, chroma = float(np.clip(np.median(lab[:, 0]), 150, min(190, paper_level - 35))), 1.3
        lab[:, 0] = target                             # same lightness for every line ...
        lab[:, 1:] = 128 + (lab[:, 1:] - 128) * chroma  # ... each keeps its own hue
        bgr = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_LAB2BGR).reshape(-1, 3)
        for ln, c in zip(lines, bgr):
            pts = np.rint(_line_points(ln) * (1 << shift)).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(layer, [pts], False, tuple(int(x) for x in c), thickness, line_type, shift)
    return np.minimum(out, layer)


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


# Measured on handwriting blurred by known Gaussians (ink PSNR vs the sharp original):
# deconvolution + letter separation + a 10 % AI touch is best overall (sigma 2: 17.1 ->
# 26.7 dB; 30 % AI alone on top of deconvolution gave 19.8 dB).
NATURAL_AI_SHARE = 0.1
NATURAL_STROKE_ZERO = -0.6      # slider value that means "no thinning" in Natural Color
NATURAL_SEPARATE_AFTER_DEBLUR = True
NATURAL_SEP_SOFTNESS = 0.2
NATURAL_GAMMA = 1.3


def _gamma_below(L: np.ndarray, gamma: float, level: float) -> np.ndarray:
    """Gamma for tones darker than ``level`` (the paper); paper and brighter stay unchanged."""
    if abs(gamma - 1.0) < 1e-3:
        return L
    x = np.clip(L.astype(np.float32) / max(level, 1.0), 0, None)
    y = np.where(x < 1.0, np.power(x, gamma), x) * level
    return np.clip(y, 0, 255).astype(np.uint8)


def enhance_natural(page_bgr: np.ndarray, p: "EnhanceParams", f: float, use_ai: bool, debug: dict,
                    blur_px: float = 1.0):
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
    # Re-lit at the paper's own brightness; a dim exposure is lifted to at least ~225
    # (same common gain on B, G and R, so the paper keeps its tint).
    paper = float(np.clip(np.percentile(field[::4, ::4], 95), 225.0, 245.0))
    Rn = Y / field                                            # paper ~1
    sigma = estimate_blur_sigma(Y8) if p.deblur else 0.0
    debug["blur_sigma"] = round(sigma, 2)
    if sigma >= 0.6:
        iters = int(np.clip(6 + 5 * sigma, 8, 25))
        Rn = deconvolve_rl(Rn, min(sigma, 4.0), iters)
        debug["deblur_iters"] = iters
    R8 = np.clip(Rn * 255.0, 0, 255).astype(np.uint8)
    # Notebook lines are found on the reflectance (paper ~255) and erased BEFORE the AI and
    # letter separation (which would otherwise turn them crisp and dotted); "thin" redraws
    # them at the very end, straight and even, in their own colour.
    R8, lines, debug["lines"] = handle_lines(R8, R8, p.lines, blur_px)
    if lines:
        hh, ww = Y8.shape
        for ln in lines:
            pts = np.rint(_line_points(ln, 3.0)).astype(np.int64)
            ok = (pts[:, 0] >= 0) & (pts[:, 0] < ww) & (pts[:, 1] >= 0) & (pts[:, 1] < hh)
            xs, ys = pts[ok, 0], pts[ok, 1]
            if len(xs):
                relit = bgr[ys, xs] * (paper / field[ys, xs])[:, None]
                ln["color"] = np.median(relit, axis=0)
            else:
                ln["color"] = np.array([200.0, 200.0, 200.0])
    R8_ref = R8
    if use_ai:
        from .ink_ai import enhance_ink
        R8, debug["ai"] = enhance_ink(R8, p.ai_strength * NATURAL_AI_SHARE)
    if p.separation > 0 and (sigma < 0.6 or NATURAL_SEPARATE_AFTER_DEBLUR):
        # Letter separation takes the grey blur skirt out of the gaps between letters.
        R8 = separate_strokes(R8, stroke_radius(blur_px), contrast_floor(R8), NATURAL_SEP_SOFTNESS / max(p.separation, 0.25))
    # The AI and letter separation may only lighten pixels next to real (dark) ink - the
    # blur skirt of a stroke. Light colour areas such as highlighter are not a blur skirt
    # and keep their own lightness (and so their colour).
    rad = stroke_radius(blur_px)
    near_ink = cv2.dilate((R8_ref < 150).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))) > 0
    R8 = np.where(near_ink, R8, np.minimum(R8, R8_ref)).astype(np.uint8)
    R8 = adjust_stroke_weight(R8, (p.stroke_weight - NATURAL_STROKE_ZERO) * f)
    R8 = ink_black_point(R8, target=45.0, max_gain=1.8)
    # Faint pencil: a gentle gamma below the paper level makes light strokes readable
    # (measured on a blurry webcam view: stroke recall 78 -> 85 %, letter gaps stay clean).
    # Grey (pencil-like) pixels only: darkening coloured ink would make it look dull.
    mx, mn = bgr.max(axis=2), bgr.min(axis=2)
    grey = 1.0 - smoothstep(0.12, 0.3, (mx - mn) / np.maximum(mx, 1.0))
    R8g = _gamma_below(R8, NATURAL_GAMMA, 250.0).astype(np.float32)
    R8 = np.clip(R8 + grey * (R8g - R8), 0, 255).astype(np.uint8)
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
    out = np.clip(out, 0, 255).astype(np.uint8)
    return draw_rule_lines(out, lines, f, paper_level=paper, soft=False)


# --------------------------------------------------------------------------- pipeline
def enhance(page_bgr: np.ndarray, params: EnhanceParams, proxy: bool = False, blur_px: float = 1.0):
    """Run the selected profile. Returns (output image, debug dict).

    ``blur_px`` is the camera blur in pixels of ``page_bgr`` (about one capture pixel times
    the warp's upsampling); it sets how far letter separation looks for a stroke's core.
    ``proxy=True`` is the optimiser's fast path on a small copy: no line handling and no
    stroke-weight change.
    """
    h, w = page_bgr.shape[:2]
    f = max(h, w) / REF_LONG                      # spatial scale factor
    p = params.copy(lines="keep", stroke_weight=0.0, ai_strength=0.0) if proxy else params
    debug: dict = {}
    radius = stroke_radius(blur_px)
    use_ai = p.ai_strength > 0.01 and p.profile != "original"
    if use_ai:
        from .ink_ai import enhance_ink
        # the network already deblurs/denoises: soften the classical sharpening + denoise
        p = p.copy(unsharp_amount=p.unsharp_amount * 0.4, denoise_sigma=min(p.denoise_sigma, 10.0))
    n_lines = 0

    if p.profile == "original":
        out = apply_brightness_contrast(page_bgr, p.brightness, p.contrast)
        debug["illumination"] = estimate_illumination(to_gray(page_bgr))
        return out, debug

    if p.profile == "natural":
        out = enhance_natural(page_bgr, params if not proxy else p, f, use_ai, debug, blur_px)
        return apply_brightness_contrast(out, p.brightness, p.contrast), debug

    sigma = p.unsharp_sigma * f
    if p.profile in ("color", "natural"):
        if p.profile == "color":
            # Vivid Color: per-channel reflectance -> white paper, vivid ink.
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
        if use_ai:
            L, debug["ai"] = enhance_ink(L, p.ai_strength)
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
            # Near-white, unsaturated pixels become pure paper white.
            S, V = hsv[:, :, 1], hsv[:, :, 2]
            t = smoothstep(215.0, 240.0, V) * (1.0 - smoothstep(25.0, 55.0, S))
            out = (out.astype(np.float32) + t[:, :, None] * (255.0 - out.astype(np.float32))).astype(np.uint8)
        else:
            paper_level = float(np.percentile(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)[::4, ::4], 90))
        out = apply_brightness_contrast(out, p.brightness, p.contrast)
        out = draw_rule_lines(out, lines, f, paper_level=paper_level, soft=p.profile == "color")
        debug["illumination"] = field
        debug["reflectance"] = R
    else:
        L = cv2.cvtColor(page_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
        field = estimate_illumination(L)
        R = divide_illumination(L, field, p.illum_strength)
        R = percentile_stretch(R, p.black_pct, p.white_pct, p.white_margin).astype(np.uint8)
        # Grid/ruled lines are handled first, while they are still smooth and continuous;
        # the AI would otherwise sharpen them into crisp (darker, dotted) lines.
        R, lines, n_lines = handle_lines(R, R, p.lines, blur_px)
        if use_ai:
            R, debug["ai"] = enhance_ink(R, p.ai_strength)
        elif p.denoise_sigma > 0:
            R = cv2.bilateralFilter(R, 5, p.denoise_sigma, 3)
        floor = contrast_floor(R)
        g = separate_strokes(R, radius, floor, 0.2 / max(p.separation, 0.25)) if p.separation > 0 else R
        g = gamma_lut(g, p.gamma)
        g = ink_selective_clahe(g, p.clahe_clip, p.clahe_grid)
        g = unsharp_mask(g, sigma, p.unsharp_amount, p.unsharp_threshold)
        out = adjust_stroke_weight(g, p.stroke_weight * f)
        out = apply_brightness_contrast(out, p.brightness, p.contrast)
        out = draw_rule_lines(out, lines, f, soft=True)
        debug["illumination"] = field
        debug["reflectance"] = R
    debug["lines"] = n_lines
    return out, debug
