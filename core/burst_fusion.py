"""Lucky-imaging burst fusion.

A handheld 720p/1080p webcam burst contains frames of varying sharpness (hand shake,
motion blur) and independent sensor noise. We

1. score every frame (variance of the Laplacian, penalised for exposure jumps),
2. keep the top-K sharpest ("lucky") frames, rejecting anything much blurrier than the best,
3. register each kept frame onto the sharpest reference with an ORB + RANSAC homography,
   refined to sub-pixel accuracy by ECC (enhanced correlation coefficient) maximisation,
4. fuse them with a sharpness-weighted temporal mean that rejects per-pixel outliers
   (ghosts from moving hands, residual misalignment at stroke edges).

For N frames with independent noise the fused noise sigma drops by ~1/sqrt(N), i.e. an
SNR gain of 10*log10(N) dB.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .imgutils import estimate_noise_sigma, laplacian_var, to_gray


@dataclass
class FusionResult:
    master: np.ndarray
    reference: np.ndarray
    stats: dict = field(default_factory=dict)
    # (frame, 3x3 homography frame -> master) for every successfully aligned frame, reference
    # first; used for multi-frame super-resolution straight onto the rectified page
    aligned: list = field(default_factory=list)


def score_frames(frames: list[np.ndarray], scale: float = 0.5):
    sharp, expo = [], []
    for f in frames:
        g = to_gray(cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        sharp.append(laplacian_var(g))
        expo.append(float(g.mean()))
    sharp = np.asarray(sharp, np.float64)
    expo = np.asarray(expo, np.float64)
    med = float(np.median(expo))
    dev = np.abs(expo - med) / max(med, 1.0)
    penalty = np.clip(1.0 - dev / 0.10, 0.2, 1.0)        # >10 % exposure jump -> heavy penalty
    return sharp, expo, sharp * penalty


def _sane_homography(H: np.ndarray, w: int) -> bool:
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-9:
        return False
    H = H / H[2, 2]
    det = float(np.linalg.det(H[:2, :2]))
    return (0.8 < det < 1.25 and abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3
            and abs(H[0, 2]) < 0.15 * w and abs(H[1, 2]) < 0.15 * w)


def _align(ref_g, kp_r, des_r, img_g, orb, use_ecc: bool):
    """Homography mapping img -> ref (at working scale) or None."""
    H, method = None, None
    kp, des = orb.detectAndCompute(img_g, None)
    if des is not None and des_r is not None and len(kp) >= 30 and len(kp_r) >= 30:
        knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des, des_r, k=2)
        good = [p[0] for p in knn if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) >= 30:
            src = np.float32([kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp_r[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            Hc, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
            if Hc is not None and inl is not None and int(inl.sum()) >= 25 and _sane_homography(Hc, img_g.shape[1]):
                H, method = Hc / Hc[2, 2], "orb"
    if use_ecc:
        try:
            init = (np.linalg.inv(H) if H is not None else np.eye(3)).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25 if H is not None else 50, 1e-4)
            cc, warp = cv2.findTransformECC(ref_g, img_g, init, cv2.MOTION_HOMOGRAPHY, crit, None, 3)
            Hr = np.linalg.inv(warp.astype(np.float64))
            if cc > 0.85 and _sane_homography(Hr, img_g.shape[1]):
                H, method = Hr / Hr[2, 2], (method + "+ecc") if method else "ecc"
        except (cv2.error, np.linalg.LinAlgError):
            pass
    return H, (method or "fail")


def fuse_burst(frames: list[np.ndarray], keep: int = 7, min_rel_sharpness: float = 0.55,
               align_scale: float = 0.35, ghost_threshold: float = 40.0,
               time_budget_s: float = 0.7) -> FusionResult:
    t0 = time.perf_counter()
    frames = [f for f in frames if f is not None]
    if not frames:
        raise ValueError("empty burst")
    n = len(frames)
    sharp, expo, score = score_frames(frames, scale=0.35)
    order = np.argsort(-score)
    ref_idx = int(order[0])
    kept = [ref_idx]
    for i in order[1:]:
        if len(kept) >= keep:
            break
        if sharp[i] >= min_rel_sharpness * sharp[ref_idx]:
            kept.append(int(i))

    ref = frames[ref_idx]
    Hh, Ww = ref.shape[:2]
    S = np.diag([align_scale, align_scale, 1.0])
    Si = np.linalg.inv(S)

    def small_gray(img):
        return to_gray(cv2.resize(img, None, fx=align_scale, fy=align_scale, interpolation=cv2.INTER_AREA))

    ref_g = small_gray(ref)
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=12)
    kp_r, des_r = orb.detectAndCompute(ref_g, None)

    # Accumulate with native OpenCV ops (multi-threaded, no big numpy temporaries).
    acc = ref.astype(np.float32)
    wsum = np.ones((Hh, Ww), np.float32)
    ones = np.full((Hh, Ww), 255, np.uint8)
    # Edge-aware ghost threshold: on flat paper a large difference means a moving object
    # (reject); across a pen stroke a sub-pixel residual misalignment produces a large
    # difference too, so the tolerance grows with the local edge contrast. Stroke
    # boundaries are therefore averaged over all aligned frames ("average coordinates"
    # of the handwriting) instead of being copied from the single reference frame.
    grad = cv2.morphologyEx(to_gray(ref), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    thr_map = cv2.add(cv2.convertScaleAbs(grad, alpha=0.9), np.full((Hh, Ww), int(ghost_threshold), np.uint8))
    edge_px = grad > 40
    edge_avg = []
    methods, fused = [], 1
    aligned = [(ref, np.eye(3))]
    for i in kept[1:]:
        use_ecc = (time.perf_counter() - t0) < time_budget_s
        Hs, method = _align(ref_g, kp_r, des_r, small_gray(frames[i]), orb, use_ecc)
        methods.append(method)
        if Hs is None:
            continue
        H = Si @ Hs @ S
        aligned.append((frames[i], H))
        warped = cv2.warpPerspective(frames[i], H, (Ww, Hh), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.warpPerspective(ones, H, (Ww, Hh), flags=cv2.INTER_NEAREST, borderValue=0)
        b, g, r = cv2.split(cv2.absdiff(warped, ref))
        dmax = cv2.max(cv2.max(b, g), r)
        mask = cv2.bitwise_and(cv2.compare(dmax, thr_map, cv2.CMP_LT), valid)   # 255 = use pixel
        if edge_px.any():
            edge_avg.append(float((mask[edge_px] > 0).mean()))
        w = float(sharp[i] / sharp[ref_idx])                                            # sharpness weight
        warped = cv2.bitwise_and(warped, warped, mask=mask)
        cv2.scaleAdd(warped.astype(np.float32), w, acc, dst=acc)
        cv2.scaleAdd(mask.astype(np.float32), w / 255.0, wsum, dst=wsum)
        fused += 1

    master = cv2.divide(acc, cv2.merge([wsum, wsum, wsum]))
    master = np.clip(master + 0.5, 0, 255).astype(np.uint8)
    # Noise measured on a central crop (cheap, page content dominated).
    cy, cx, r = Hh // 2, Ww // 2, min(Hh, Ww) // 4
    noise_ref = estimate_noise_sigma(to_gray(ref[cy - r:cy + r, cx - r:cx + r]))
    noise_fused = estimate_noise_sigma(to_gray(master[cy - r:cy + r, cx - r:cx + r]))
    stats = {
        "captured": n,
        "kept": len(kept),
        "fused": fused,
        "reference_index": ref_idx,
        "kept_indices": kept,
        "sharpness": [round(float(s), 1) for s in sharp],
        "best_sharpness": round(float(sharp[ref_idx]), 1),
        "mean_sharpness": round(float(sharp.mean()), 1),
        "sharpness_gain_pct": round((float(sharp[ref_idx]) / max(float(sharp.mean()), 1e-6) - 1.0) * 100.0, 1),
        "noise_sigma_ref": round(noise_ref, 2),
        "noise_sigma_fused": round(noise_fused, 2),
        "snr_gain_db": round(20.0 * math.log10(max(noise_ref, 1e-6) / max(noise_fused, 1e-6)), 2),
        "snr_theory_db": round(10.0 * math.log10(fused), 2),
        "align_methods": methods,
        "stroke_edges_averaged_pct": round(100.0 * float(np.mean(edge_avg)), 1) if edge_avg else 0.0,
        "resolution": [int(Ww), int(Hh)],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
    return FusionResult(master=master, reference=ref.copy(), stats=stats, aligned=aligned)
