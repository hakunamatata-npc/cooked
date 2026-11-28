"""Page boundary detection, corner ordering and inverse-projection warp.

The page is modelled as a planar rectangle seen through a pinhole camera; its image is
a quadrilateral related to the flat page by a 3x3 homography. We (1) find the
quadrilateral, (2) recover the page's true aspect ratio from the projective geometry
(Zhang & He, "Whiteboard scanning and image enhancement", 2007), and (3) apply the
inverse homography to project the page back onto a flat rectangle.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .imgutils import odd, to_gray

A4_RATIO = 1.0 / math.sqrt(2.0)      # width / height of a portrait A4 sheet
LETTER_RATIO = 8.5 / 11.0


# --------------------------------------------------------------------------- corners
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Return corners as float32 [TL, TR, BR, BL] (clockwise in image coordinates)."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError("need exactly 4 points")
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                      # clockwise because y points down
    start = int(np.argmin(pts.sum(axis=1)))         # TL has the smallest x + y
    return np.roll(pts, -start, axis=0).astype(np.float32)


def full_image_quad(shape, inset: float = 0.0) -> np.ndarray:
    h, w = shape[:2]
    dx, dy = w * inset, h * inset
    return np.float32([[dx, dy], [w - 1 - dx, dy], [w - 1 - dx, h - 1 - dy], [dx, h - 1 - dy]])


def quad_area(q: np.ndarray) -> float:
    return float(abs(cv2.contourArea(np.asarray(q, np.float32).reshape(-1, 1, 2))))


def estimate_tilt_deg(q: np.ndarray) -> float:
    """Rough out-of-plane tilt from opposite-edge ratios and interior-angle deviation."""
    tl, tr, br, bl = [np.asarray(p, np.float64) for p in q]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    r1 = min(top, bottom) / max(top, bottom, 1e-6)
    r2 = min(left, right) / max(left, right, 1e-6)
    tilt = math.degrees(math.acos(float(np.clip(min(r1, r2), 0.0, 1.0))))
    dev = 0.0
    pts = [tl, tr, br, bl]
    for i in range(4):
        v1 = pts[i - 1] - pts[i]
        v2 = pts[(i + 1) % 4] - pts[i]
        cosang = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6))
        dev = max(dev, abs(math.degrees(math.acos(np.clip(cosang, -1.0, 1.0))) - 90.0))
    return max(tilt, dev)


# --------------------------------------------------------------------------- detection
def _edge_maps(gray: np.ndarray, fast: bool) -> list[tuple[str, np.ndarray]]:
    maps = []
    if fast:
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
    else:
        blur = cv2.bilateralFilter(gray, 9, 60, 60)
    med = float(np.median(blur))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    maps.append(("canny-auto", cv2.Canny(blur, lo, max(hi, lo + 10))))
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maps.append(("otsu", otsu))
    if not fast:
        maps.append(("canny-low", cv2.Canny(blur, 30, 90)))
        # Paper is bright and unsaturated; desks usually are not.
        maps.append(("canny-strong", cv2.Canny(blur, 60, 180)))
    return maps


def _quad_from_contour(c: np.ndarray):
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in (0.015, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a
            break
    if approx is None:
        rect = cv2.minAreaRect(hull)
        rw, rh = rect[1]
        if rw * rh <= 0 or cv2.contourArea(hull) / (rw * rh) < 0.9:
            return None
        approx = cv2.boxPoints(rect)
    return order_corners(approx.reshape(4, 2))


def _paper_like(gray: np.ndarray, sat: np.ndarray | None, quad: np.ndarray, ring: int) -> bool:
    """Paper is unsaturated and brighter than what surrounds it (rejects desk blobs)."""
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    inside = mask > 0
    if sat is not None and float(sat[inside].mean()) > 90:
        return False
    outer = cv2.dilate(mask, np.ones((ring, ring), np.uint8)) > 0
    outside = outer & ~inside
    if outside.sum() < 0.002 * gray.size:            # page fills the frame - nothing to compare
        return True
    return float(gray[inside].mean()) > float(gray[outside].mean()) + 8.0


def find_document_quad(img: np.ndarray, fast: bool = False, work_width: int | None = None):
    """Locate the page. Returns (quad float32 [TL,TR,BR,BL] in image coords or None, info)."""
    h0, w0 = img.shape[:2]
    ww = work_width or (640 if fast else 1000)
    s = min(1.0, ww / float(w0))
    small = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    gray = to_gray(small)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1] if small.ndim == 3 else None
    h, w = gray.shape
    frame_area = float(h * w)
    k = odd(w / 160.0, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    ring = odd(w / 25.0, 9)

    best, best_score, best_method = None, 0.0, None
    for method, edges in _edge_maps(gray, fast):
        if method == "otsu":
            closed = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
            closed = cv2.morphologyEx(closed, cv2.MORPH_CLOSE, kernel, iterations=2)
        else:
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
            closed = cv2.dilate(closed, None, iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.06 * frame_area:
                break
            q = _quad_from_contour(c)
            if q is None:
                continue
            qa = quad_area(q)
            if qa < 0.06 * frame_area or qa > 0.995 * frame_area:
                continue
            if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
                continue
            rectangularity = min(1.0, cv2.contourArea(cv2.convexHull(c)) / max(qa, 1.0))
            score = (qa / frame_area) * (0.4 + 0.6 * rectangularity)
            if score > best_score and _paper_like(gray, sat, q, ring):
                best, best_score, best_method = q, score, method
    if best is None:
        return None, {"method": None, "score": 0.0, "area_frac": 0.0}
    quad = (best / s).astype(np.float32)
    return quad, {"method": best_method, "score": round(best_score, 3),
                  "area_frac": round(quad_area(quad) / float(h0 * w0), 3)}


# --------------------------------------------------------------------------- geometry
def estimate_aspect_ratio(quad: np.ndarray, img_shape, default_focal: float | None = None):
    """True width/height ratio of the planar rectangle behind a perspective quad.

    Zhang & He: with corners m1..m4 = TL, TR, BL, BR in homogeneous pixel coordinates
    and principal point (u0, v0) at the image centre, the focal length f and the
    aspect ratio follow in closed form from the vanishing geometry. When the page is
    almost fronto-parallel f is ill-conditioned, so we fall back to a typical laptop
    webcam focal length - the ratio is insensitive to f in that regime.
    """
    h, w = img_shape[:2]
    u0, v0 = w / 2.0, h / 2.0
    tl, tr, br, bl = [np.array([p[0], p[1], 1.0]) for p in quad]
    m1, m2, m3, m4 = tl, tr, bl, br
    try:
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    except ZeroDivisionError:
        return None, None
    if not (np.isfinite(k2) and np.isfinite(k3)):
        return None, None
    n2 = k2 * m2 - m1
    n3 = k3 * m3 - m1
    n21, n22, n23 = n2
    n31, n32, n33 = n3
    f = None
    if abs(n23 * n33) > 1e-12:
        f2 = -((n21 * n31 - (n21 * n33 + n23 * n31) * u0 + n23 * n33 * u0 * u0)
               + (n22 * n32 - (n22 * n33 + n23 * n32) * v0 + n23 * n33 * v0 * v0)) / (n23 * n33)
        if f2 > 0:
            f = math.sqrt(f2)
    if f is None or not (0.3 * w < f < 6.0 * w):
        f = default_focal or 0.7 * w            # ~70 deg HFOV laptop webcam
    A = np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]])
    Ai = np.linalg.inv(A)
    B = Ai.T @ Ai
    den = float(n3 @ B @ n3)
    num = float(n2 @ B @ n2)
    if den <= 0 or num <= 0:
        return None, f
    return math.sqrt(num / den), f


def compute_output_size(quad: np.ndarray, img_shape, max_long: int = 2400, snap: bool = True):
    tl, tr, br, bl = quad
    w_m = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h_m = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    simple = w_m / max(h_m, 1e-6)
    ratio, focal = estimate_aspect_ratio(quad, img_shape)
    method = "zhang-he"
    if ratio is None or not (0.25 < ratio < 4.0) or abs(math.log(ratio / simple)) > 0.5:
        ratio, method = simple, "edge-length"
    snapped = None
    if snap:
        for name, target in (("A4", A4_RATIO), ("A4-landscape", 1 / A4_RATIO),
                             ("Letter", LETTER_RATIO), ("Letter-landscape", 1 / LETTER_RATIO)):
            if abs(ratio / target - 1.0) < 0.07:
                ratio, snapped = target, name
                break
    # Sample at ~2x the measured resolution (smoother binarised strokes), capped for speed.
    long_side = int(np.clip(max(w_m, h_m) * 2.0, 1400, max_long))
    if ratio >= 1.0:
        out_w, out_h = long_side, int(round(long_side / ratio))
    else:
        out_h, out_w = long_side, int(round(long_side * ratio))
    return (out_w, out_h), {"aspect": round(ratio, 4), "aspect_method": method, "snapped": snapped,
                            "focal_px": None if focal is None else round(float(focal), 1)}


def warp_document(img: np.ndarray, quad: np.ndarray, max_long: int = 2400, trim: float = 0.012):
    """Inverse-projection: map the page quad onto a flat rectangle. Returns (page, info)."""
    quad = order_corners(quad)
    (out_w, out_h), info = compute_output_size(quad, img.shape, max_long=max_long)
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    H = cv2.getPerspectiveTransform(quad, dst)
    page = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    page = trim_border(page, trim)
    info.update({"size": [int(page.shape[1]), int(page.shape[0])],
                 "homography": np.round(H, 5).tolist()})
    return page, info


def trim_border(img: np.ndarray, frac: float = 0.012) -> np.ndarray:
    """Remove a thin frame (dark page-edge / desk residue left by imperfect corners)."""
    if frac <= 0:
        return img
    h, w = img.shape[:2]
    dy, dx = int(round(h * frac)), int(round(w * frac))
    return np.ascontiguousarray(img[dy:h - dy, dx:w - dx])
