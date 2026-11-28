"""Synthetic training pairs for the handwriting enhancer (build-time only).

Handwriting shapes come from open-source handwriting fonts (Google Fonts, SIL OFL - see
tools/get_fonts.py), Latin and Cyrillic, plus maths symbols, underlines and free strokes.
Words are written with deliberately tight letter / line spacing so that, once blurred,
neighbouring letters merge - the network must learn to separate them again.

Each sample:
* target - crisp, dark, slightly thin strokes at 2x the camera resolution (super-resolution)
* input  - the same handwriting at camera resolution, slightly bolder, degraded like a laptop
           webcam: Gaussian / defocus / motion blur, down-up resampling, contrast loss,
           uneven light, sensor noise, JPEG.

Rendering happens at 8x the input resolution (4x the target) and is area-downsampled, so
strokes are anti-aliased with sub-pixel width control.
"""
from __future__ import annotations

import glob
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = 8                                   # render scale relative to the input
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
CYRILLIC_FONTS = {"BadScript-Regular.ttf", "Caveat.ttf", "Comforter-Regular.ttf", "MarckScript-Regular.ttf",
                  "Neucha.ttf", "Pangolin-Regular.ttf"}
LAT = "abcdefghijklmnopqrstuvwxyz"
CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
MATH = ["2x+5=17", "x=6", "S=a*b", "1/2", "(a+b)", "y=kx+b", "3,14", "A={1,2,3}", "x>0", "n(A)=4",
        "12:4=3", "a^2+b^2", "F=ma", "45°", "v=s/t", "AcB", "-7", "100%"]

_fonts_cache: dict = {}


def _font_files():
    files = sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf")))
    if not files:
        raise SystemExit("No fonts found - run: python tools/get_fonts.py")
    return files


def _font(path, size):
    key = (path, size)
    f = _fonts_cache.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        _fonts_cache[key] = f
    return f


def _word(rng, cyr: bool):
    if rng.random() < 0.18:
        return str(rng.choice(MATH))
    alphabet = CYR if (cyr and rng.random() < 0.65) else LAT
    w = "".join(rng.choice(list(alphabet), size=rng.integers(2, 9)))
    if rng.random() < 0.15:
        w = w.capitalize()
    return w


def _render_layout(rng, P: int, files):
    """Return a list of drawing ops (hi-res coordinates)."""
    W = P * R
    ops = []
    path = files[rng.integers(len(files))]
    cyr = os.path.basename(path) in CYRILLIC_FONTS
    size = int(rng.uniform(0.18, 0.45) * W)              # x-height ~ 6-18 input px
    line_gap = rng.uniform(0.75, 1.15)                   # < 1: lines touch / overlap when blurred
    tracking = rng.uniform(-0.06, 0.04)                  # negative: letters crowd together
    y = rng.uniform(-0.25, 0.1) * W
    while y < W:
        x = rng.uniform(-0.3, 0.05) * W
        while x < W:
            word = _word(rng, cyr)
            ops.append(("word", path, size, word, x, y, tracking))
            x += size * (0.45 * len(word) + rng.uniform(0.25, 0.7))
        y += size * line_gap
    for _ in range(rng.integers(0, 3)):
        kind = rng.random()
        if kind < 0.5:                                   # underline / fraction bar
            yy = rng.uniform(0.1, 0.95) * W
            ops.append(("line", (rng.uniform(0, 0.5) * W, yy), (rng.uniform(0.5, 1.0) * W, yy + rng.normal(0, 4 * R))))
        else:                                            # free stroke (diagram, arrow, crossing out)
            pts = np.cumsum(rng.normal(0, W * 0.1, (rng.integers(3, 7), 2)), axis=0) + rng.uniform(0, W, 2)
            ops.append(("curve", pts))
    c = W / 2
    M = cv2.getRotationMatrix2D((c, c), float(rng.uniform(-8, 8)), 1.0)
    M[0, 1] += float(rng.uniform(-0.25, 0.08))           # slant
    return ops, M


def _rasterise(ops, M, P: int, stroke: float):
    """Coverage at hi-res with stroke thickening `stroke` (input px, may be < 0 for thinning)."""
    W = P * R
    img = Image.new("L", (W, W), 0)
    d = ImageDraw.Draw(img)
    sw = max(0, int(round(stroke * R)))
    for op in ops:
        if op[0] == "word":
            _, path, size, word, x, y, tracking = op
            f = _font(path, size)
            cx = x
            for ch in word:
                d.text((cx, y), ch, font=f, fill=255, stroke_width=sw, stroke_fill=255)
                cx += f.getlength(ch) + tracking * size
        elif op[0] == "line":
            _, p1, p2 = op
            d.line([p1, p2], fill=255, width=max(1, int(R * 1.6) + 2 * sw))
        else:
            pts = [tuple(p) for p in op[1]]
            d.line(pts, fill=255, width=max(1, int(R * 1.5) + 2 * sw), joint="curve")
    m = np.asarray(img)
    if stroke < 0:                                       # thinner than the font's own weight
        k = max(1, int(round(-stroke * R)))
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    return cv2.warpAffine(m, M, (W, W), flags=cv2.INTER_LINEAR)


def _grid(rng, size_px: int, scale: float):
    """Crisp copybook grid / ruled lines at `size_px` (scale = px per input px)."""
    g = np.zeros((size_px, size_px), np.float32)
    kind = rng.random()
    if kind > 0.75:
        return g
    step = rng.uniform(7, 16) * scale if kind < 0.5 else rng.uniform(14, 28) * scale
    off = rng.uniform(0, step)
    th = max(1, int(round(scale * rng.uniform(0.6, 1.1))))
    gi = np.zeros((size_px, size_px), np.uint8)
    for v in np.arange(off, size_px, step):
        cv2.line(gi, (0, int(v)), (size_px, int(v)), 255, th, cv2.LINE_AA)
        if kind < 0.5:
            cv2.line(gi, (int(v), 0), (int(v), size_px), 255, th, cv2.LINE_AA)
    return gi.astype(np.float32) / 255.0


def _blur(rng, img):
    k = rng.random()
    # capped so that the input still carries the information (no hallucinated letters)
    if k < 0.45:
        return cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.5, 2.0)))
    if k < 0.8:                                          # defocus disk
        r = float(rng.uniform(1.0, 2.6))
        n = int(math.ceil(r)) * 2 + 1
        ker = np.zeros((n, n), np.float32)
        cv2.circle(ker, (n // 2, n // 2), int(round(r)), 1.0, -1, cv2.LINE_AA)
        return cv2.filter2D(img, -1, ker / ker.sum())
    L = int(rng.integers(3, 8))                          # hand-shake motion
    ker = np.zeros((L, L), np.float32)
    a = rng.uniform(0, math.pi)
    c = L // 2
    cv2.line(ker, (int(c - math.cos(a) * c), int(c - math.sin(a) * c)),
             (int(c + math.cos(a) * c), int(c + math.sin(a) * c)), 1.0, 1, cv2.LINE_AA)
    out = cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))
    return cv2.GaussianBlur(out, (0, 0), 0.6)


def make_pair(rng, P: int = 48, files=None, scale: int = 2):
    """Return (input PxP, target (scale*P)^2) float32 in [0,1], paper = 1."""
    files = files or _font_files()
    ops, M = _render_layout(rng, P, files)
    ink = float(rng.uniform(0.05, 0.7))                  # dark pen ... faint pencil / blue ballpoint
    clean = rng.random() < 0.2                           # already-sharp page: keep strokes solid
    extra = 0.0 if clean else float(rng.uniform(0.0, 0.9))   # input strokes are bolder by this (px)
    # pen width: mostly fine pens, but also bold pens / markers up to ~5 px, which must stay
    # solid (never hollowed out) - only the blur-induced extra width is removed
    base = float(rng.uniform(-0.25, 0.0)) if rng.random() < 0.65 else float(rng.uniform(0.4, 2.2))
    grid_ink = float(rng.uniform(0.80, 0.97))            # often already faded by the app
    W = P * R
    hi_t = _rasterise(ops, M, P, base)
    hi_in = hi_t if extra < 0.1 else _rasterise(ops, M, P, base + extra)
    T = scale * P
    a_t = cv2.resize(hi_t, (T, T), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    a_in = cv2.resize(hi_in, (P, P), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    gseed = int(rng.integers(1 << 30))
    g_t = _grid(np.random.default_rng(gseed), T, float(scale))
    g_in = _grid(np.random.default_rng(gseed), P, 1.0)
    paper_t = 1 - g_t * (1 - grid_ink)
    paper_in = 1 - g_in * (1 - grid_ink)
    target = paper_t * (1 - a_t * (1 - min(ink * 0.45, 0.2)))  # darker, crisp: "more visible"
    x = paper_in * (1 - a_in * (1 - ink))
    if clean:                                            # sharp input: only mild noise / JPEG
        x = np.clip(x + rng.normal(0, 0.01, x.shape).astype(np.float32), 0, 1)
        return x.astype(np.float32), np.clip(target, 0, 1).astype(np.float32)
    x = _blur(rng, x)
    if rng.random() < 0.5:                               # webcam resampling
        f = float(rng.uniform(0.6, 0.95))
        small = cv2.resize(x, (max(8, int(P * f)), max(8, int(P * f))), interpolation=cv2.INTER_AREA)
        x = cv2.resize(small, (P, P), interpolation=cv2.INTER_LINEAR)
    c = float(rng.uniform(0.65, 1.0))                    # washed-out contrast
    x = 1 - c * (1 - x)
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32) / P
    x = x * (1 - float(rng.uniform(0, 0.08)) * (rng.uniform(-1, 1) * xx + rng.uniform(-1, 1) * yy + 1) / 2)
    x = x + rng.normal(0, float(rng.uniform(0.0, 0.035)), x.shape).astype(np.float32)
    x = np.clip(x, 0, 1)
    if rng.random() < 0.7:
        q = int(rng.integers(35, 95))
        _, enc = cv2.imencode(".jpg", (x * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    del W
    return x.astype(np.float32), np.clip(target, 0, 1).astype(np.float32)


def batch(rng, n: int, P: int = 48, scale: int = 2):
    files = _font_files()
    xs, ys = zip(*(make_pair(rng, P, files, scale) for _ in range(n)))
    return np.stack(xs)[:, None], np.stack(ys)[:, None]


def _worker(args):
    seed, n, P, scale = args
    return batch(np.random.default_rng(seed), n, P, scale)


def batch_stream(seed: int, n: int, P: int, workers: int = 4, scale: int = 2):
    """Endless stream of batches generated in parallel processes."""
    from multiprocessing import Pool
    with Pool(workers) as pool:
        k = 0
        while True:
            jobs = [(seed * 1_000_003 + k + i, n, P, scale) for i in range(workers * 2)]
            k += workers * 2
            yield from pool.imap(_worker, jobs)
