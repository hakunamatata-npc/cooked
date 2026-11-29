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


def render_copybook_page(width: int = 1240, seed: int = 0, ink_bgr=(150, 62, 30), pencil: bool = True):
    """School copybook page: 5 mm grid, red margin line, blue ballpoint maths + pencil sketch."""
    rng = np.random.default_rng(seed)
    height = int(round(width * math.sqrt(2.0)))
    sc = width / 1240.0
    page = np.empty((height, width, 3), np.float32)
    page[:] = (238, 241, 243)
    page += cv2.GaussianBlur(rng.normal(0, 3.5, (height, width)).astype(np.float32), (0, 0), 1.2)[:, :, None]
    grid = np.zeros((height, width), np.uint8)
    step = int(round(42 * sc))
    for x in range(step // 2, width, step):
        cv2.line(grid, (x, 0), (x, height - 1), 255, 1, cv2.LINE_AA)
    for y in range(step // 2, height, step):
        cv2.line(grid, (0, y), (width - 1, y), 255, 1, cv2.LINE_AA)
    _blend(page, grid, (196, 186, 176), 0.85)
    margin = np.zeros((height, width), np.uint8)
    mx = int(width * 0.86)
    cv2.line(margin, (mx, 0), (mx, height - 1), 255, max(1, round(2 * sc)), cv2.LINE_AA)
    _blend(page, margin, (70, 70, 215), 0.9)
    ink = np.zeros((height, width), np.uint8)
    rows = ["28 November", "Classwork", "3x + 7 = 22", "3x = 15   x = 5",
            "S = a * b = 6 * 4 = 24 cm2", "Answer: 24", "(a + b)^2 = a^2 + 2ab + b^2"]
    y = int(3.5 * step)
    for i, text in enumerate(rows):
        x0 = int(2 * step) if i > 1 else int(5 * step)
        cv2.putText(ink, text, (x0, y), SCRIPT, 1.45 * sc, 255, max(1, round(2 * sc)), cv2.LINE_AA)
        y += int(2 * step)
    cv2.line(ink, (int(2 * step), y - int(1.2 * step)), (int(12 * step), y - int(1.2 * step)), 255,
             max(1, round(2 * sc)), cv2.LINE_AA)                 # underline (must survive line removal)
    _blend(page, ink, ink_bgr, 0.95)
    pen = np.zeros((height, width), np.uint8)
    if pencil:
        cx, cy = int(width * 0.45), int(height * 0.72)
        cv2.rectangle(pen, (cx - 6 * step, cy - 3 * step), (cx + 2 * step, cy + 3 * step), 255,
                      max(1, round(2 * sc)), cv2.LINE_AA)
        cv2.putText(pen, "a = 6", (cx - 3 * step, cy + 4 * step), SCRIPT, 1.1 * sc, 255, max(1, round(2 * sc)), cv2.LINE_AA)
        _blend(page, pen, (150, 150, 150), 0.6)
    masks = {"ink": ink > 128, "grid": grid > 100, "margin": margin > 128, "pencil": pen > 128}
    return np.clip(page, 0, 255).astype(np.uint8), masks


def add_fingers(scene: np.ndarray, quad: np.ndarray, seed: int = 0, sides=(3, 1), along=(0.55, 0.4)):
    """Paint fingers that hold the page: they come from outside and overlap the page edge.

    sides: 0=top 1=right 2=bottom 3=left. Returns (scene, finger mask bool in frame coords).
    """
    rng = np.random.default_rng(seed)
    out = scene.astype(np.float32).copy()
    H, W = out.shape[:2]
    full = np.zeros((H, W), np.uint8)
    q = np.asarray(quad, np.float64)
    c = q.mean(axis=0)
    page_w = float(np.linalg.norm(q[1] - q[0]))
    for side, t in zip(sides, along):
        p0, p1 = q[side], q[(side + 1) % 4]
        base = p0 + t * (p1 - p0)
        inward = c - base
        inward /= max(np.linalg.norm(inward), 1e-6)
        start = base - inward * 0.16 * page_w
        tip = base + inward * 0.075 * page_w
        width = 0.06 * page_w
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, tuple(np.int32(start)), tuple(np.int32(tip)), 255, int(width), cv2.LINE_AA)
        cv2.circle(m, tuple(np.int32(tip)), int(width / 2), 255, -1, cv2.LINE_AA)
        # cylindrical shading across the finger
        dist = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
        shade = 0.72 + 0.28 * np.clip(dist / (width / 2), 0, 1)
        skin = np.empty((H, W, 3), np.float32)
        skin[:] = (118 + rng.uniform(-8, 8), 150 + rng.uniform(-8, 8), 208 + rng.uniform(-6, 6))
        skin *= shade[:, :, None]
        nail = np.zeros((H, W), np.uint8)
        nc = tip - inward * width * 0.25
        cv2.ellipse(nail, tuple(np.int32(nc)), (int(width * 0.28), int(width * 0.36)),
                    float(np.degrees(np.arctan2(inward[1], inward[0]))) + 90, 0, 360, 255, -1, cv2.LINE_AA)
        skin = np.where((nail > 0)[:, :, None], np.float32([190, 196, 226]), skin)
        a = (m.astype(np.float32) / 255.0)[:, :, None]
        # soft contact shadow next to the finger
        sh = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), width * 0.25)
        out *= 1.0 - 0.25 * sh[:, :, None] * (1 - a)
        out = out * (1 - a) + skin * a
        full = np.maximum(full, m)
    return np.clip(out, 0, 255).astype(np.float32), full > 127


def add_distractor_sheet(scene: np.ndarray, seed: int = 0):
    """A second, smaller paper (e.g. a worksheet) lying next to the page."""
    rng = np.random.default_rng(seed)
    H, W = scene.shape[:2]
    out = scene.copy()
    pts = np.int32([[int(W * 0.02), int(H * 0.55)], [int(W * 0.2), int(H * 0.5)],
                    [int(W * 0.23), int(H * 0.95)], [int(W * 0.04), int(H * 0.98)]])
    m = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(m, pts, 255, cv2.LINE_AA)
    a = (m.astype(np.float32) / 255.0)[:, :, None]
    sheet = np.empty_like(out)
    sheet[:] = (214, 220, 224)
    sheet += rng.normal(0, 3, sheet.shape).astype(np.float32)
    return out * (1 - a) + sheet * a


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


def webcam_view(page: np.ndarray, page_px: int = 620, blur: float = 1.1, jpeg_quality: int = 60, seed: int = 0):
    """How a 720p webcam sees a flat page: ~620 px tall, lens blur, MJPG artefacts and noise,
    then resampled back to the page size the way the inverse-projection warp upsamples it.
    Returns (image, upsample factor)."""
    H, W = page.shape[:2]
    s = page_px / float(H)
    small = cv2.resize(page, (round(W * s), page_px), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = cv2.GaussianBlur(small, (0, 0), blur) + np.random.default_rng(seed).normal(0, 4, small.shape)
    _, enc = cv2.imencode(".jpg", np.clip(small, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    small = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC), H / float(page_px)


def tint_paper(page: np.ndarray, paper_bgr=(196, 228, 242)) -> np.ndarray:
    """Recolour the white paper of a rendered page (e.g. cream / recycled paper), ink unchanged."""
    f = page.astype(np.float32) / 255.0
    return np.clip(f * np.asarray(paper_bgr, np.float32), 0, 255).astype(np.uint8)
