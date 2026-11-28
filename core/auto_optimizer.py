"""Autonomous self-optimisation: classify page content and tune enhancement parameters.

1. *Analyse* a small proxy of the cropped page: colour saturation of the white-balanced
   reflectance, ink density and ink reflectance (bold pen vs. faint graphite), illumination
   non-uniformity, sensor noise, stroke width and ruled/grid lines.
2. *Decide* a profile (Magic Color / Pencil & Math Safe / Crisp B&W) with a reason.
3. *Search*: evaluate a small grid of parameter candidates on the proxy and keep the one
   that maximises an ink/paper separation score without dirtying the paper or losing
   strokes. The winning parameters are resolution-independent and applied to the full page.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .imgutils import estimate_noise_sigma, odd, resize_long
from .photometric_engine import REF_LONG, EnhanceParams, divide_illumination, enhance, estimate_illumination

try:                                   # scipy is used for connected-line labelling
    from scipy import ndimage as _ndi
except Exception:                      # pragma: no cover - graceful degradation
    _ndi = None

PROFILE_LABELS = {
    "natural": "Natural Color (keeps all colours)",
    "auto": "Auto-Optimal",
    "color": "Magic Color",
    "pencil": "Pencil & Math Safe",
    "bw": "Crisp B&W",
    "original": "Original (Cropped Only)",
}

# stroke: tenths of a pixel at the reference size (-10 = thinner strokes that separate
# letters merged by blur, tuned on real webcam handwriting; hairlines are protected)
# lines: keep | fade | remove   fingers: replace hands/fingers with blank paper
DEFAULT_OVERRIDES = {"brightness": 0, "contrast": 0, "sharpness": 100, "shadow": 100,
                     "ai": 100, "stroke": -10, "lines": "fade", "fingers": True}


@dataclass
class Decision:
    profile: str
    params: EnhanceParams
    metrics: dict = field(default_factory=dict)
    reason: str = ""
    search: list = field(default_factory=list)
    auto: bool = True
    elapsed_ms: float = 0.0


# --------------------------------------------------------------------------- analysis
def _count_lines(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    if _ndi is not None:
        _, n = _ndi.label(mask)
        return int(n)
    n, _ = cv2.connectedComponents(mask.astype(np.uint8))
    return int(n - 1)


def analyze_content(page_bgr: np.ndarray, work_long: int = 640):
    small, _ = resize_long(page_bgr, work_long)
    h, w = small.shape[:2]
    L = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0]
    field_L = estimate_illumination(L)
    R = L.astype(np.float32) / field_L
    paper = float(np.percentile(R, 60))
    Rn = R / max(paper, 1e-3)

    ink = Rn < 0.80
    ink_px = int(ink.sum())
    ink_frac = ink_px / float(h * w)
    ink_med = float(np.median(Rn[ink])) if ink_px > 200 else 1.0
    strong = float((Rn < 0.5).sum()) / max(ink_px, 1)

    # White-balanced colour analysis (per-channel illumination division).
    chans = cv2.split(small)
    wb = cv2.merge([divide_illumination(c, estimate_illumination(c)) for c in chans]).astype(np.uint8)
    hsv = cv2.cvtColor(wb, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colorful = (S > 90) & (V > 60)
    color_ink = float((colorful & ink).sum()) / max(ink_px, 1)
    highlight = colorful & (V > 170) & ~ink
    highlight_frac = float(highlight.mean())
    n_hues = 0
    if colorful.sum() > 0.002 * h * w:
        hist = np.bincount((H[colorful] // 30).astype(np.int64), minlength=6)[:6]
        n_hues = int((hist > 0.12 * hist.sum()).sum())

    shadow_strength = float((np.percentile(field_L, 98) - np.percentile(field_L, 2))
                            / max(np.percentile(field_L, 98), 1.0))
    noise = estimate_noise_sigma(L)

    # Discrete distance transform of a w-px stroke takes values 1..w/2 (mean ~ (w/2+1)/2),
    # hence w ~ 4*mean - 2 (a 1-px line gives mean 1 -> ~1.5 px).
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    stroke_small = max(1.0, 4.0 * float(dt[ink].mean()) - 2.5) if ink_px > 200 else 1.5
    stroke_ref = stroke_small * (REF_LONG / float(max(h, w)))

    # Ruled / grid paper: long thin horizontal (vertical) structures.
    faint = (Rn < 0.93).astype(np.uint8)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 4), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 4)))
    h_lines = cv2.morphologyEx(faint, cv2.MORPH_OPEN, hk) > 0
    v_lines = cv2.morphologyEx(faint, cv2.MORPH_OPEN, vk) > 0
    n_h, n_v = _count_lines(h_lines), _count_lines(v_lines)

    metrics = {
        "ink_density": round(ink_frac, 4),
        "ink_reflectance_median": round(ink_med, 3),
        "strong_ink_ratio": round(strong, 3),
        "color_ink_ratio": round(color_ink, 3),
        "highlight_frac": round(highlight_frac, 4),
        "hues": n_hues,
        "shadow_strength": round(shadow_strength, 3),
        "noise_sigma": round(noise, 2),
        "stroke_width_px": round(stroke_ref, 2),
        "ruled_lines": n_h,
        "grid_lines": n_v,
    }
    paper_far = (Rn > 0.92) & ~(cv2.dilate(ink.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    ink_core = Rn < max(0.5, ink_med)
    aux = {"small": small, "ink": ink, "ink_core": ink_core & ink, "paper_far": paper_far}
    return metrics, aux


# --------------------------------------------------------------------------- decision + search
def _choose_profile(m: dict) -> tuple[str, str]:
    if m["color_ink_ratio"] > 0.25 or m["highlight_frac"] > 0.004 or (m["hues"] >= 2 and m["color_ink_ratio"] > 0.08):
        return "color", (f"coloured content detected (colour-ink {m['color_ink_ratio']:.0%}, "
                         f"highlighter {m['highlight_frac']:.1%}) - keeping colours on white paper")
    if m["ink_reflectance_median"] > 0.58 or m["strong_ink_ratio"] < 0.30:
        return "pencil", (f"faint graphite / light strokes (median ink reflectance "
                          f"{m['ink_reflectance_median']:.2f}) - preserving tones")
    if m["ruled_lines"] >= 4 or m["grid_lines"] >= 4:
        return "pencil", f"ruled/grid paper ({m['ruled_lines']} lines) - soft tones keep lines light"
    return "bw", (f"bold monochrome ink (strong-ink ratio {m['strong_ink_ratio']:.0%}) - "
                  "crisp black & white")


def _base_params(profile: str, m: dict) -> EnhanceParams:
    ink_med = m["ink_reflectance_median"]
    stroke = m["stroke_width_px"]
    # Capped: a strong gamma also darkens the blur halo around strokes and makes faint
    # pen look bloated; contrast recovery is left to CLAHE and the AI enhancer.
    gamma = float(np.clip(1.0 + (ink_med - 0.35) * 2.2, 1.0, 1.7))
    clahe = float(np.clip(1.5 + 3.0 * max(0.0, ink_med - 0.4), 1.5, 3.5))
    return EnhanceParams(
        profile=profile,
        illum_strength=1.0 if m["shadow_strength"] > 0.06 else 0.85,
        white_pct=float(np.clip(100.0 * (1.0 - m["ink_density"]) - 15.0, 40.0, 85.0)),
        gamma=gamma if profile != "color" else float(np.clip(gamma, 1.0, 1.4)),
        clahe_clip=clahe,
        denoise_sigma=float(np.clip(m["noise_sigma"] * 5.0, 8.0, 45.0)),
        unsharp_sigma=float(np.clip(stroke * 0.45, 0.8, 2.5)),
        unsharp_amount={"pencil": 0.9, "bw": 0.7, "color": 0.6}.get(profile, 0.8),
        sauvola_window=odd(float(np.clip(stroke * 9.0, 21, 91))),
        sauvola_k=0.16 if ink_med > 0.55 else 0.24,
        # Conservative: thin pencil strokes binarise into small fragments that must survive.
        despeckle_area=float(np.clip(stroke * stroke * 0.5, 3, 16)),
        saturation=1.25,
    )


def _candidates(base: EnhanceParams) -> list[EnhanceParams]:
    out = []
    if base.profile == "pencil":
        for dg in (-0.3, 0.0, 0.2):
            for dc in (-0.7, 0.0, 0.7):
                out.append(base.copy(gamma=max(1.0, base.gamma + dg), clahe_clip=max(1.0, base.clahe_clip + dc)))
    elif base.profile == "bw":
        for dk in (-0.06, 0.0, 0.06):
            for dg in (0.0, 0.3):
                out.append(base.copy(sauvola_k=float(np.clip(base.sauvola_k + dk, 0.08, 0.45)),
                                     gamma=base.gamma + dg))
    elif base.profile == "color":
        for c in (1.2, 1.8, 2.6):
            for dg in (0.0, 0.25):
                out.append(base.copy(clahe_clip=c, gamma=base.gamma + dg))
    else:
        out.append(base)
    return out


def _score(out: np.ndarray, aux: dict, profile: str) -> float:
    g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ink, core, paper = aux["ink"], aux["ink_core"], aux["paper_far"]
    if ink.sum() < 50 or paper.sum() < 50:
        return 0.0
    gp = g[paper].astype(np.float32)
    if profile == "bw":
        recall = float((g[core] < 128).mean()) if core.any() else 0.0
        fp = float((gp < 128).mean())
        return 2.0 * recall - 20.0 * fp
    gi = g[ink].astype(np.float32)
    sep = (gp.mean() - gi.mean()) / (gp.std() + gi.std() + 1.0)
    dirt = float((gp < 215).mean())
    crushed = float((gi < 8).mean())
    return float(sep - 25.0 * dirt - 0.5 * crushed + gp.mean() / 255.0)


def optimize(page_bgr: np.ndarray, force_profile: str | None = None) -> Decision:
    """Analyse the page and return the best profile + tuned parameters."""
    t0 = time.perf_counter()
    if force_profile == "original":
        return Decision("original", EnhanceParams(profile="original"), {}, "cropped only (manual choice)",
                        [], auto=False, elapsed_ms=0.0)
    metrics, aux = analyze_content(page_bgr)
    if force_profile == "natural":
        params = EnhanceParams(profile="natural", illum_strength=1.0)
        return Decision("natural", params, metrics,
                        "keeps every colour (paper, ink, highlighter, grid); measured-blur deconvolution "
                        "+ AI letter enhancement on lightness only", [], auto=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0)
    if force_profile in ("color", "pencil", "bw"):
        profile, reason, auto = force_profile, f"{PROFILE_LABELS[force_profile]} (manual choice, auto-tuned)", False
    else:
        (profile, reason), auto = _choose_profile(metrics), True
    base = _base_params(profile, metrics)
    best, best_score, log = base, -1e9, []
    for cand in _candidates(base):
        out, _ = enhance(aux["small"], cand, proxy=True)
        sc = _score(out, aux, profile)
        log.append({"gamma": round(cand.gamma, 2), "clahe": round(cand.clahe_clip, 2),
                    "k": round(cand.sauvola_k, 3), "score": round(sc, 3)})
        if sc > best_score:
            best, best_score = cand, sc
    return Decision(profile, best, metrics, reason, log, auto=auto,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0)


def apply_overrides(params: EnhanceParams, overrides: dict | None) -> EnhanceParams:
    """Manual sliders on top of the optimiser's parameters."""
    o = dict(DEFAULT_OVERRIDES)
    o.update(overrides or {})
    return params.copy(
        illum_strength=params.illum_strength * float(o["shadow"]) / 100.0,
        unsharp_amount=params.unsharp_amount * float(o["sharpness"]) / 100.0,
        brightness=float(o["brightness"]),
        contrast=float(o["contrast"]),
        stroke_weight=float(o["stroke"]) / 10.0,
        lines=str(o["lines"]),
        ai_strength=float(o["ai"]) / 100.0,
    )
