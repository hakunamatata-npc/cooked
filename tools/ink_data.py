"""Synthetic training pairs for the handwriting enhancer (build-time only).

Each sample is a small greyscale patch at the *native* camera resolution of a page
(pen strokes ~1.5-5 px wide). The same random "handwriting recipe" is rendered twice:

* target - crisp, slightly thinner, darker strokes on paper (+ crisp grid/ruled lines)
* input  - slightly bolder strokes, then degraded like a laptop webcam: Gaussian /
           defocus / motion blur, down-up resampling, contrast loss, residual uneven
           light, sensor noise and JPEG artefacts.

Rendering happens at 4x and is area-downsampled, so strokes are anti-aliased with
sub-pixel thickness control.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

S = 4  # supersampling factor for rendering
# Script fonts dominate (handwriting); print fonts cover printed worksheets and digits.
FONTS = [cv2.FONT_HERSHEY_SCRIPT_SIMPLEX] * 3 + [cv2.FONT_HERSHEY_SCRIPT_COMPLEX] * 3 + [
    cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX]
CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-=()/{}<>.,:;?!*^%xyab"


def _recipe(rng, P):
    """Random list of drawing operations in hi-res coordinates."""
    ops = []
    W = P * S
    n_text = rng.integers(2, 6)
    for _ in range(n_text):
        txt = "".join(rng.choice(list(CHARS), size=rng.integers(2, 10)))
        font = int(rng.choice(FONTS)) | (cv2.FONT_ITALIC if rng.random() < 0.35 else 0)
        scale = float(rng.uniform(0.55, 1.6)) * S * 0.55       # glyphs ~8-28 px tall at native res
        thick = float(rng.uniform(1.0, 3.3))                  # native px (pen at webcam resolution)
        org = (int(rng.uniform(-0.4, 0.7) * W), int(rng.uniform(0.15, 1.05) * W))
        ops.append(("text", txt, org, font, scale, thick))
    for _ in range(rng.integers(0, 3)):
        pts = np.cumsum(rng.normal(0, P * S * 0.1, (rng.integers(3, 7), 2)), axis=0) + rng.uniform(0, W, 2)
        ops.append(("curve", pts.astype(np.int32), float(rng.uniform(1.0, 3.0))))
    if rng.random() < 0.35:                                   # underline / fraction bar / minus
        y = int(rng.uniform(0.2, 0.9) * W)
        ops.append(("line", (int(rng.uniform(0, 0.4) * W), y), (int(rng.uniform(0.6, 1.0) * W), y + int(rng.normal(0, 6))),
                    float(rng.uniform(1.0, 2.8))))
    # slant + rotation like real handwriting (applied identically to input and target)
    c = W / 2
    M = cv2.getRotationMatrix2D((c, c), float(rng.uniform(-10, 10)), 1.0)
    M[0, 1] += float(rng.uniform(-0.35, 0.1))                 # italic shear
    ops.append(("affine", M))
    return ops


def _render(ops, P, extra: float):
    """Ink coverage (float 0..1, native res) with thickness offset `extra` native px."""
    W = P * S
    m = np.zeros((W, W), np.uint8)
    M = None
    for op in ops:
        if op[0] == "text":
            _, txt, org, font, scale, th = op
            t = max(1, int(round((th + extra) * S)))
            cv2.putText(m, txt, org, font, scale, 255, t, cv2.LINE_AA)
        elif op[0] == "curve":
            _, pts, th = op
            t = max(1, int(round((th + extra) * S)))
            cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, 255, t, cv2.LINE_AA)
        elif op[0] == "line":
            _, p1, p2, th = op
            t = max(1, int(round((th + extra) * S)))
            cv2.line(m, p1, p2, 255, t, cv2.LINE_AA)
        elif op[0] == "affine":
            M = op[1]
    if M is not None:
        m = cv2.warpAffine(m, M, (W, W), flags=cv2.INTER_LINEAR)
    return cv2.resize(m, (P, P), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _grid(rng, P):
    """Light copybook grid / ruled lines, crisp (native res)."""
    W = P * S
    g = np.zeros((W, W), np.uint8)
    kind = rng.random()
    if kind < 0.45:
        step = rng.uniform(7, 18) * S
        off = rng.uniform(0, step)
        for x in np.arange(off, W, step):
            cv2.line(g, (int(x), 0), (int(x), W), 255, max(1, int(rng.uniform(0.7, 1.3) * S)))
        for y in np.arange(off, W, step):
            cv2.line(g, (0, int(y)), (W, int(y)), 255, max(1, int(rng.uniform(0.7, 1.3) * S)))
    elif kind < 0.7:
        step = rng.uniform(14, 30) * S
        for y in np.arange(rng.uniform(0, step), W, step):
            cv2.line(g, (0, int(y)), (W, int(y)), 255, max(1, int(rng.uniform(0.7, 1.4) * S)))
    else:
        return None
    return cv2.resize(g, (P, P), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _blur(rng, img):
    k = rng.random()
    if k < 0.5:
        return cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 2.3)))
    if k < 0.8:                                               # defocus disk
        r = float(rng.uniform(1.0, 3.0))
        n = int(math.ceil(r)) * 2 + 1
        ker = np.zeros((n, n), np.float32)
        cv2.circle(ker, (n // 2, n // 2), int(round(r)), 1.0, -1, cv2.LINE_AA)
        return cv2.filter2D(img, -1, ker / ker.sum())
    L = int(rng.integers(3, 8))                               # hand-shake motion
    ker = np.zeros((L, L), np.float32)
    a = rng.uniform(0, math.pi)
    c = L // 2
    cv2.line(ker, (int(c - math.cos(a) * c), int(c - math.sin(a) * c)),
             (int(c + math.cos(a) * c), int(c + math.sin(a) * c)), 1.0, 1, cv2.LINE_AA)
    out = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    return cv2.GaussianBlur(out, (0, 0), 0.6)


def make_pair(rng, P: int = 96):
    """Return (input, target) float32 arrays in [0,1], paper = 1."""
    ops = _recipe(rng, P)
    grid = _grid(rng, P)
    grid_ink = float(rng.uniform(0.72, 0.92))
    ink = float(rng.uniform(0.05, 0.68))                      # dark pen ... faint pencil / blue ballpoint
    extra = float(rng.uniform(0.0, 1.2))                      # input strokes are bolder by this
    paper_t = np.ones((P, P), np.float32)
    if grid is not None:
        paper_t = paper_t * (1 - grid * (1 - grid_ink))
    a_t = _render(ops, P, -0.15)
    a_in = _render(ops, P, extra)
    target = paper_t * (1 - a_t * (1 - min(ink * 0.6, 0.35) - 0.0))
    target = np.minimum(target, paper_t)
    x = paper_t * (1 - a_in * (1 - ink))
    x = _blur(rng, x)
    if rng.random() < 0.5:                                    # webcam resampling
        f = float(rng.uniform(0.55, 0.95))
        small = cv2.resize(x, (max(8, int(P * f)), max(8, int(P * f))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (P, P), interpolation=cv2.INTER_LINEAR)
    c = float(rng.uniform(0.65, 1.0))                         # washed-out contrast
    x = 1 - c * (1 - x)
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32) / P
    light = 1 - float(rng.uniform(0, 0.08)) * (rng.uniform(-1, 1) * xx + rng.uniform(-1, 1) * yy + 1) / 2
    x = x * light
    x = x + rng.normal(0, float(rng.uniform(0.0, 0.035)), x.shape).astype(np.float32)
    x = np.clip(x, 0, 1)
    if rng.random() < 0.7:
        q = int(rng.integers(35, 95))
        ok, enc = cv2.imencode(".jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    return x.astype(np.float32), np.clip(target, 0, 1).astype(np.float32)


def batch(rng, n: int, P: int = 96):
    xs, ys = zip(*(make_pair(rng, P) for _ in range(n)))
    return np.stack(xs)[:, None], np.stack(ys)[:, None]


def _worker(args):
    seed, n, P = args
    return batch(np.random.default_rng(seed), n, P)


def batch_stream(seed: int, n: int, P: int, workers: int = 4):
    """Endless stream of batches generated in parallel processes."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        k = 0
        while True:
            jobs = [(seed * 1_000_003 + k + i, n, P) for i in range(workers * 2)]
            k += workers * 2
            yield from pool.imap(_worker, jobs)
