"""Build REAL low/high-resolution training pairs for the resolution enhancer from SmartDoc
2015 Challenge 1 videos (real phone camera, documents on desks; CC BY 4.0).

The same 30 printed documents (with real handwritten notes and signatures) were filmed on
several desks from different distances. With the annotated corners every view is flattened
onto the same page grid: one far view at its own resolution is the input; the target is the
median of up to 12 of the closest, sharpest views of that document (from any desk),
flattened at twice the input's resolution, aligned to it with sub-pixel accuracy (ECC
homography) and matched in brightness. Input and target are both real camera images - real
optics, sensor noise, video compression and lighting; nothing is simulated.

    python tools/real_sr_pairs.py --smartdoc DIR/testDataset --split train --docs 001,002,003 --out pairs_train.npz
    python tools/real_sr_pairs.py --smartdoc DIR/testDataset --split train --docs 004 --out pairs_val.npz
    python tools/real_sr_pairs.py --smartdoc DIR/testDataset --split test --per-doc 4 --out pairs_test.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smartdoc  # noqa: E402

ASPECT = 0.72            # page grid width / height (same for both views, value not critical)
BORDER = 0.04            # trimmed off every side (page edge, background, corner annotation error)


def page_height(q: np.ndarray) -> float:
    return 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))


def sharpness(gray: np.ndarray, q: np.ndarray) -> float:
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    m = cv2.erode(m, np.ones((15, 15), np.uint8)) > 0
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap[m].var()) if m.any() else 0.0


def flatten(frame_gray, q, h, prefilter=1.0):
    w = int(round(h * ASPECT))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    src = frame_gray
    if prefilter > 1.05:                       # anti-alias before shrinking the close view
        src = cv2.GaussianBlur(frame_gray, (0, 0), 0.45 * prefilter)
    H = cv2.getPerspectiveTransform(np.float32(q), dst)
    return cv2.warpPerspective(src, H, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _align(up, src):
    """ECC homography that maps src onto up (both grey, same size). Returns (aligned, cc)."""
    warp = np.eye(3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(up.astype(np.float32), src.astype(np.float32), warp, cv2.MOTION_HOMOGRAPHY,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error:
        return None, 0.0
    out = cv2.warpPerspective(src, warp, (up.shape[1], up.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
    return out, float(cc)


def _match_light(src, ref, sigma):
    """Local brightness match (camera exposure, lamp, desk reflections), detail untouched."""
    s = cv2.GaussianBlur(src.astype(np.float32), (0, 0), sigma)
    r = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), sigma)
    return np.clip(src.astype(np.float32) * (r / np.maximum(s, 1.0)), 0, 255)


def make_pair(lr_frame, lr_q, sources, min_sources=5):
    """Input: one real far view, flattened at its own resolution. Target: median of several
    real closer views of the same document, flattened at twice that resolution, each aligned
    to the input with sub-pixel accuracy and matched in brightness."""
    hl = int(round(page_height(lr_q)))
    lr = flatten(lr_frame, lr_q, hl)
    up = cv2.resize(lr, (lr.shape[1] * 2, lr.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    stack, ccs = [], []
    for f, q in sources:
        hr = flatten(f, q, 2 * hl, prefilter=page_height(q) / (2.0 * hl))
        hr, cc = _align(up, hr)
        if hr is None or cc < 0.90:
            continue
        stack.append(_match_light(hr, up, 0.06 * hl))
        ccs.append(cc)
    if len(stack) < min_sources:
        return None
    hr = np.clip(np.median(np.stack(stack), axis=0), 0, 255).astype(np.uint8)
    bl, bh = int(BORDER * lr.shape[0]), int(BORDER * lr.shape[1])
    lr = lr[bl:lr.shape[0] - bl, bh:lr.shape[1] - bh]
    hr = hr[2 * bl:2 * bl + 2 * lr.shape[0], 2 * bh:2 * bh + 2 * lr.shape[1]]
    return lr, hr, float(np.mean(ccs)), len(stack)


def build(root, split, per_doc, n_sources=12, seed=0, only=None):
    """Pairs per document across desks 01-04 (desk 05 has objects lying on the pages).
    ``only``: document numbers to use (e.g. {"001", "002", "003"}), default all of the split."""
    rng = np.random.default_rng(seed)
    docs: dict[str, list] = {}
    for avi, gt in smartdoc.videos(root, split):
        if "background05" in avi or (only and os.path.basename(avi)[:-4][-3:] not in only):
            continue
        docs.setdefault(os.path.basename(avi)[:-4], []).append((avi, gt))
    out = []
    for doc, vids in sorted(docs.items()):
        meta = []                                  # (video k, frame i, page height, sharpness, quad)
        for k, (avi, gt) in enumerate(vids):
            for i, f, q in smartdoc.frames(avi, gt, 3):
                g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
                meta.append((k, i, page_height(q), sharpness(g, q * 0.5), q))
        if not meta:
            continue
        hs = np.array([m[2] for m in meta])
        sh = np.array([m[3] for m in meta])
        # inputs: sharp-enough frames from the far end of the page-size range
        far = [j for j in np.argsort(hs)[: max(8, len(hs) // 6)] if sh[j] >= np.median(sh)]
        rng.shuffle(far)
        far = far[:per_doc]
        need: dict[int, set] = {}
        plans = []
        for j in far:
            cand = [c for c in range(len(meta)) if hs[c] >= 1.35 * hs[j]]
            cand = sorted(cand, key=lambda c: -sh[c] * hs[c])[:n_sources]
            if len(cand) < 5:
                continue
            plans.append((j, cand))
            for c in [j] + cand:
                need.setdefault(meta[c][0], set()).add(meta[c][1])
        frames = {}
        for k, idx in need.items():
            avi, gt = vids[k]
            for i, f, _q in smartdoc.frames(avi, gt, 1):
                if i in idx:
                    frames[(k, i)] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for j, cand in plans:
            k, i, _h, _s, q = meta[j]
            p = make_pair(frames[(k, i)], q, [(frames[(meta[c][0], meta[c][1])], meta[c][4]) for c in cand])
            if p is not None:
                out.append(p)
        print(f"{doc}: {len(out)} pairs so far", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smartdoc", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--per-doc", type=int, default=6)
    ap.add_argument("--docs", help="comma-separated document numbers, e.g. 001,002,003 (default: whole split)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pairs = build(args.smartdoc, args.split, args.per_doc, only=set(args.docs.split(",")) if args.docs else None)
    arrays = {}
    for k, (lr, hr, _cc, _n) in enumerate(pairs):
        arrays[f"lr{k}"], arrays[f"hr{k}"] = lr, hr
    np.savez_compressed(args.out, n=len(pairs), cc=np.float32([p[2] for p in pairs]), **arrays)
    print(f"wrote {len(pairs)} real pairs to {args.out}")


if __name__ == "__main__":
    main()
