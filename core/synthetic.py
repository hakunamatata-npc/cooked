"""Synthetic homework pages, webcam scenes and bursts with known ground truth.

Used by test_pipeline.py and by the compiled app's ``--selftest`` so the whole pipeline
can be verified without a camera.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

SCRIPT = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
PLAIN = cv2.FONT_HERSHEY_SIMPLEX


def _blend(page: np.ndarray, mask: np.ndarray, color, opacity: float):
    a = (mask.astype(np.float32) / 255.0 * opacity)[:, :, None]
    page *= (1.0 - a)
    page += a * np.asarray(color, np.float32)


def render_page(width: int = 1240, seed: int = 0, ink: bool = True, pencil: bool = True,
                highlighter: bool = False, ruled: bool = False, ink_bgr=(40, 32, 30)):
    """A4 portrait homework page. Returns (BGR uint8, masks)."""
    rng = np.random.default_rng(seed)
    height = int(round(width * math.sqrt(2.0)))
    sc = width / 1240.0
    page = np.empty((height, width, 3), np.float32)
    page[:] = (236, 240, 243)
    tex = cv2.GaussianBlur(rng.normal(0, 4, (height, width)).astype(np.float32), (0, 0), 1.2)
    page += tex[:, :, None]
    masks = {}

    def P(x, y):
        return int(x * sc), int(y * sc)

    if ruled:
        m = np.zeros((height, width), np.uint8)
        for y in range(int(180 * sc), height - int(80 * sc), int(62 * sc)):
            cv2.line(m, (int(50 * sc), y), (width - int(50 * sc), y), 255, max(1, int(2 * sc)), cv2.LINE_AA)
        _blend(page, m, (215, 190, 160), 0.8)
        masks["ruled"] = m > 128

    hl = np.zeros((height, width), np.uint8)
    if highlighter:
        cv2.rectangle(hl, P(70, 255), P(700, 320), 255, -1)
        hl = cv2.GaussianBlur(hl, (0, 0), 3 * sc)
        a = (hl.astype(np.float32) / 255.0 * 0.85)[:, :, None]
        page *= 1.0 - a * (1.0 - np.float32([70, 235, 250]) / 255.0)
    masks["highlight"] = hl > 128

    ink_mask = np.zeros((height, width), np.uint8)
    if ink:
        lines = [("Homework 4 - Kinematics", SCRIPT, 1.8, 3), ("v = u + a t", PLAIN, 1.5, 3),
                 ("s = u t + 1/2 a t^2", PLAIN, 1.5, 3), ("x^2 + 5x + 6 = 0  ->  x = -2, -3", PLAIN, 1.3, 3),
                 ("F = m a = 4 kg x 3 m/s^2 = 12 N", SCRIPT, 1.5, 3), ("Answer: t = 2.5 s", SCRIPT, 1.6, 3)]
        y = 170
        for text, font, size, thick in lines:
            cv2.putText(ink_mask, text, P(80, y), font, size * sc, 255, max(1, round(thick * sc)), cv2.LINE_AA)
            y += 125
        cv2.rectangle(ink_mask, P(60, 760), P(560, 860), 255, max(1, round(3 * sc)), cv2.LINE_AA)
        _blend(page, ink_mask, ink_bgr, 0.95)
    masks["ink"] = ink_mask > 128

    pen = np.zeros((height, width), np.uint8)
    if pencil:
        y = 1020
        for text in ("check units: m/s^2", "a = (v - u) / t", "sketch: projectile path"):
            cv2.putText(pen, text, P(80, y), SCRIPT, 1.3 * sc, 255, max(1, round(2 * sc)), cv2.LINE_AA)
            y += 110
        ox, oy = 760, 1600
        cv2.arrowedLine(pen, P(ox, oy), P(ox + 400, oy), 255, max(1, round(2 * sc)), cv2.LINE_AA, tipLength=0.05)
        cv2.arrowedLine(pen, P(ox, oy), P(ox, oy - 520), 255, max(1, round(2 * sc)), cv2.LINE_AA, tipLength=0.05)
        xs = np.linspace(0, 380, 60)
        pts = np.int32([[int((ox + x) * sc), int((oy - 4.4 * x + 0.0115 * x * x * 1.0) * sc)] for x in xs])
        cv2.polylines(pen, [pts.reshape(-1, 1, 2)], False, 255, max(1, round(2 * sc)), cv2.LINE_AA)
        cv2.circle(pen, P(980, 1180), int(90 * sc), 255, max(1, round(2 * sc)), cv2.LINE_AA)
        _blend(page, pen, (150, 150, 150), 0.6)
    masks["pencil"] = pen > 128
    return np.clip(page, 0, 255).astype(np.uint8), masks


def _desk(W: int, H: int, rng) -> np.ndarray:
    low = rng.normal(0, 1, (H // 40 + 2, W // 40 + 2)).astype(np.float32)
    low = cv2.resize(low, (W, H), interpolation=cv2.INTER_CUBIC)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=12, sigmaY=1)
    desk = np.empty((H, W, 3), np.float32)
    desk[:] = (55, 80, 115)
    desk += (low * 12 + grain * 25)[:, :, None]
    return desk


def make_scene(page: np.ndarray, frame_size=(1920, 1080), seed: int = 0, fill: float = 0.86, tilt: float = 0.04,
               shadow: bool = True, gradient: float = 0.28, brightness: float = 1.0, with_page: bool = True):
    """Place the page on a desk with perspective, lighting gradient, shadow and vignetting.

    Returns (scene float32 0..255, page quad [TL, TR, BR, BL] in frame coordinates).
    """
    rng = np.random.default_rng(seed)
    W, H = frame_size
    scene = _desk(W, H, rng)
    quad = None
    if with_page:
        ph = fill * H
        pw = ph * page.shape[1] / page.shape[0]
        small = cv2.resize(page, (int(round(pw)), int(round(ph))), interpolation=cv2.INTER_AREA).astype(np.float32)
        cx, cy = W / 2.0, H / 2.0
        base = np.float32([[cx - pw / 2, cy - ph / 2], [cx + pw / 2, cy - ph / 2],
                           [cx + pw / 2, cy + ph / 2], [cx - pw / 2, cy + ph / 2]])
        quad = (base + rng.uniform(-tilt, tilt, (4, 2)).astype(np.float32) * ph).astype(np.float32)
        src = np.float32([[0, 0], [small.shape[1] - 1, 0], [small.shape[1] - 1, small.shape[0] - 1],
                          [0, small.shape[0] - 1]])
        M = cv2.getPerspectiveTransform(src, quad)
        warped = cv2.warpPerspective(small, M, (W, H), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones(small.shape[:2], np.float32), M, (W, H), flags=cv2.INTER_LINEAR)[:, :, None]
        scene = scene * (1 - mask) + warped * mask
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    illum = 0.95 - gradient * (1.0 - xx / W)
    illum *= 1.0 - 0.18 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2.0
    if shadow:
        sh = np.zeros((H, W), np.float32)
        cv2.ellipse(sh, (int(W * 0.42), int(H * 0.68)), (int(W * 0.13), int(H * 0.22)), 20, 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 35)
        illum *= 1.0 - 0.45 * sh
    scene *= (illum * brightness)[:, :, None]
    return np.clip(scene, 0, 255).astype(np.float32), quad


def make_burst(scene: np.ndarray, n: int = 18, seed: int = 0, noise: float = 7.0,
               blurry=(2, 5, 9, 13), jitter: float = 2.5):
    """Simulated handheld burst. Returns (frames uint8, 2x3 affine per frame)."""
    rng = np.random.default_rng(seed + 1000)
    H, W = scene.shape[:2]
    frames, transforms = [], []
    for i in range(n):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), float(rng.uniform(-0.3, 0.3)), 1.0)
        M[:, 2] += rng.uniform(-jitter, jitter, 2)
        f = cv2.warpAffine(scene, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if i in blurry:
            L = 15
            k = np.zeros((L, L), np.float32)
            ang = rng.uniform(0, math.pi)
            c = L // 2
            cv2.line(k, (int(c - math.cos(ang) * c), int(c - math.sin(ang) * c)),
                     (int(c + math.cos(ang) * c), int(c + math.sin(ang) * c)), 1.0, 1)
            f = cv2.filter2D(f, -1, k / k.sum())
        f = f + rng.normal(0, noise, f.shape).astype(np.float32)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
        transforms.append(M)
    return frames, transforms


def transform_quad(quad: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts = np.hstack([quad, np.ones((4, 1), np.float32)])
    return (pts @ M.T).astype(np.float32)


def apply_lighting(page: np.ndarray, seed: int = 0, noise: float = 3.0):
    """Flat page with a strong lighting gradient + shadow (for photometric tests)."""
    rng = np.random.default_rng(seed)
    h, w = page.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.55 + 0.4 * (xx / w)
    sh = np.zeros((h, w), np.float32)
    cv2.ellipse(sh, (int(w * 0.3), int(h * 0.62)), (int(w * 0.25), int(h * 0.18)), 30, 0, 360, 1.0, -1)
    illum *= 1.0 - 0.4 * cv2.GaussianBlur(sh, (0, 0), 40)
    out = page.astype(np.float32) * illum[:, :, None] + rng.normal(0, noise, page.shape).astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)
