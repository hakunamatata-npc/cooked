"""Page boundary detection, corner ordering and inverse-projection warp.

Detection (v2) is hypothesis-and-verify instead of "largest bright blob":

1. *Evidence maps* on a downscaled frame: blurred lightness, gradient magnitude of
   lightness and chroma, a dilated edge map, and a skin mask (fingers are not paper).
2. *Hypotheses*:
   - line-based: LSD line segments are merged into infinite lines (angle/offset
     clustering + least-squares refit); pairs of roughly parallel lines are combined
     into quadrilaterals. The four image borders are added as virtual lines so pages
     that run off the frame can still be represented.
   - region-based: contours of Canny / Otsu / "paper-likeness" masks (skin removed),
     reduced to quadrilaterals.
   - learned: the page map of a small network trained on real camera frames
     (core/page_segmenter.py) is reduced to quadrilaterals too.
3. *Verification*: every hypothesis is scored by edge support sampled along each side
   (skin-occluded samples count as neutral, so fingers do not break a side), contrast
   polarity (paper brighter inside than outside), paper-likeness of the interior
   (bright, unsaturated), geometry sanity and area. The union of two notebooks or a
   sheet plus a tablecloth gets low support on its fake sides and loses.
4. *Refinement* (capture path): each side is re-fitted at full resolution to the
   strongest correctly-polarised gradient along its normal (robust Huber line fit) and
   corners are re-intersected - sub-pixel corners even with fingers on the edge.

The page is modelled as a planar rectangle seen through a pinhole camera; its true
aspect ratio is recovered from the projective geometry (Zhang & He, "Whiteboard
scanning and image enhancement", 2007) before the inverse homography is applied.
"""
from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from . import page_segmenter
from .hand_mask import skin_mask
from .imgutils import odd, to_gray

A4_RATIO = 1.0 / math.sqrt(2.0)      # width / height of a portrait A4 sheet
LETTER_RATIO = 8.5 / 11.0
MIN_CONFIDENCE = 0.06
# Combining classical edge evidence with the learned page map (tuned with tools/tune_page_detector.py
# on real SmartDoc validation frames, document 004 - never on the test document 005):
# score = SEG_SCALE * page_iou ** SEG_POW * (SEG_FLOOR + (1 - SEG_FLOOR) * min(1, edge_score / SEG_EDGE_REF))
SEG_SCALE = 0.6
SEG_POW = 2.0
SEG_FLOOR = 0.35
SEG_EDGE_REF = 0.5
# The page map is used only when it sees a page somewhere (peak probability above this). The
# network was trained on well-lit real frames; on a very dark frame it sees nothing, and an empty
# map must not veto what the edge evidence finds - the detector then works exactly as before v1.6.
SEG_MIN_PEAK = 0.5
_T_SAMPLES = np.linspace(0.06, 0.94, 32)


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


def interior_angles(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    out = []
    for i in range(4):
        v1 = q[i - 1] - q[i]
        v2 = q[(i + 1) % 4] - q[i]
        c = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9))
        out.append(math.degrees(math.acos(np.clip(c, -1.0, 1.0))))
    return np.array(out)


def estimate_tilt_deg(q: np.ndarray) -> float:
    """Rough out-of-plane tilt from opposite-edge ratios and interior-angle deviation."""
    tl, tr, br, bl = [np.asarray(p, np.float64) for p in q]
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    r1 = min(top, bottom) / max(top, bottom, 1e-6)
    r2 = min(left, right) / max(left, right, 1e-6)
    tilt = math.degrees(math.acos(float(np.clip(min(r1, r2), 0.0, 1.0))))
    return max(tilt, float(np.abs(interior_angles(q) - 90.0).max()))


def border_sides(q: np.ndarray, shape, tol: float = 2.5) -> list[bool]:
    """Which sides of the quad lie on the image border (page continues off-frame)."""
    h, w = shape[:2]
    out = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        on = ((abs(p0[0]) < tol and abs(p1[0]) < tol) or (abs(p0[1]) < tol and abs(p1[1]) < tol)
              or (abs(p0[0] - (w - 1)) < tol and abs(p1[0] - (w - 1)) < tol)
              or (abs(p0[1] - (h - 1)) < tol and abs(p1[1] - (h - 1)) < tol))
        out.append(bool(on))
    return out


# --------------------------------------------------------------------------- evidence
class _Evidence:
    def __init__(self, img: np.ndarray, work_width: int, fast: bool):
        H0, W0 = img.shape[:2]
        self.scale = min(1.0, work_width / float(W0))
        s = self.scale
        small = cv2.resize(img, (round(W0 * s), round(H0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        self.small = small
        self.h, self.w = small.shape[:2]
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0]
        a = lab[:, :, 1].astype(np.float32) - 128.0
        b = lab[:, :, 2].astype(np.float32) - 128.0
        self.chroma = np.sqrt(a * a + b * b)
        # "Ink-free" lightness: a closing ~1 % of the frame wide erases thin dark structures
        # (handwriting, ruled/grid lines, staff lines, fold creases) but keeps the boundary
        # between the bright sheet and a darker background. All edge evidence uses this.
        kc = odd(0.012 * max(self.w, self.h), 5)
        L = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        self.L = cv2.GaussianBlur(L, (5, 5), 0) if fast else cv2.bilateralFilter(L, 7, 40, 5)
        Lf = self.L.astype(np.float32)
        gx = cv2.Sobel(Lf, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(Lf, cv2.CV_32F, 0, 1, ksize=3)
        cb = cv2.GaussianBlur(self.chroma, (5, 5), 0)
        cgx = cv2.Sobel(cb, cv2.CV_32F, 1, 0, ksize=3)
        cgy = cv2.Sobel(cb, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.maximum(cv2.magnitude(gx, gy), 1.5 * cv2.magnitude(cgx, cgy))
        thr = max(40.0, float(np.percentile(mag, 80)))
        self.edges = cv2.dilate((mag > thr).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        # Fingers/hands only: wooden desks and floors share skin chroma but are huge.
        sk = skin_mask(small).astype(np.uint8)
        n, lab_, st, _ = cv2.connectedComponentsWithStats(sk, connectivity=8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] < 0.12 * self.w * self.h
        self.skin = keep[lab_]
        self.ref_L = float(np.percentile(self.L, 95))
        # tiny copies for region statistics
        ts = 200.0 / max(self.w, self.h)
        self.ts = ts
        self.tL = cv2.resize(self.L, (max(1, round(self.w * ts)), max(1, round(self.h * ts))),
                             interpolation=cv2.INTER_AREA).astype(np.float32)
        self.tC = cv2.resize(self.chroma, (self.tL.shape[1], self.tL.shape[0]), interpolation=cv2.INTER_AREA)
        self.tSkin = cv2.resize(self.skin.astype(np.uint8), (self.tL.shape[1], self.tL.shape[0]),
                                interpolation=cv2.INTER_NEAREST) > 0
        self.tPaper = (self.tL > 0.72 * self.ref_L) & (self.tC < 24)
        self.L16 = self.L.astype(np.int16)
        self.seg = self.tSeg = None                    # learned page map (set by find_document_quad)

    def set_page_map(self, prob: np.ndarray):
        self.seg = cv2.resize(prob, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        self.tSeg = cv2.resize(prob, (self.tL.shape[1], self.tL.shape[0]), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- hypotheses
def _merge_segments(segs: np.ndarray, w: int, h: int, max_lines: int):
    """Cluster LSD segments into infinite lines. Returns list of dicts."""
    diag = math.hypot(w, h)
    min_len = 0.035 * min(w, h)
    lens = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lens)
    clusters: list[dict] = []
    for i in order:
        if lens[i] < min_len:
            break
        x1, y1, x2, y2 = segs[i]
        phi = math.atan2(y2 - y1, x2 - x1) % math.pi
        n = np.array([-math.sin(phi), math.cos(phi)])
        rho = float(n @ np.array([(x1 + x2) / 2, (y1 + y2) / 2]))
        for c in clusters:
            d = phi - c["phi"]
            r = rho
            if d > math.pi / 2:
                d -= math.pi
                r = -rho
            elif d < -math.pi / 2:
                d += math.pi
                r = -rho
            if abs(d) < math.radians(3.0) and abs(r - c["rho"]) < max(3.0, 0.008 * diag):
                c["len"] += float(lens[i])
                c["pts"].extend([(x1, y1), (x2, y2), ((x1 + x2) / 2, (y1 + y2) / 2)])
                break
        else:
            clusters.append({"phi": phi, "rho": rho, "len": float(lens[i]),
                             "pts": [(x1, y1), (x2, y2), ((x1 + x2) / 2, (y1 + y2) / 2)]})
    clusters.sort(key=lambda c: -c["len"])
    lines = []
    for c in clusters[:max_lines]:
        pts = np.float32(c["pts"]).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        phi = math.atan2(vy, vx) % math.pi
        n = np.array([-math.sin(phi), math.cos(phi)])
        lines.append({"phi": phi, "n": n, "rho": float(n @ np.array([x0, y0])), "len": c["len"], "border": False})
    return lines


def _border_lines(w: int, h: int):
    out = []
    for phi, p in ((0.0, (0, 0)), (0.0, (0, h - 1)), (math.pi / 2, (0, 0)), (math.pi / 2, (w - 1, 0))):
        n = np.array([-math.sin(phi), math.cos(phi)])
        out.append({"phi": phi, "n": n, "rho": float(n @ np.array(p)), "len": 0.0, "border": True})
    return out


def _intersect(l1, l2):
    A = np.array([l1["n"], l2["n"]])
    det = np.linalg.det(A)
    if abs(det) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([l1["rho"], l2["rho"]]))


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % math.pi
    return min(d, math.pi - d)


def _line_quads(ev: _Evidence, max_lines: int, max_quads: int):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    segs = lsd.detect(ev.L)[0]
    if segs is None:
        return []
    lines = _merge_segments(segs.reshape(-1, 4), ev.w, ev.h, max_lines) + _border_lines(ev.w, ev.h)
    min_sep = 0.12 * min(ev.w, ev.h)
    pairs = []
    for i, j in itertools.combinations(range(len(lines)), 2):
        a, b = lines[i], lines[j]
        if a["border"] and b["border"]:
            pass
        if _angle_diff(a["phi"], b["phi"]) > math.radians(32):
            continue
        # separation measured at the frame centre
        c = np.array([ev.w / 2, ev.h / 2])
        if abs((a["n"] @ c - a["rho"]) - (b["n"] @ c - b["rho"]) * (1 if a["n"] @ b["n"] > 0 else -1)) < min_sep:
            continue
        pairs.append((i, j))
    quads = []
    lim = np.array([-0.04 * ev.w, -0.04 * ev.h, 1.04 * ev.w, 1.04 * ev.h])
    # all pairwise intersections once (closed-form 2x2 solve)
    K = len(lines)
    X = {}
    for i, j in itertools.combinations(range(K), 2):
        (a1, b1), (a2, b2) = lines[i]["n"], lines[j]["n"]
        det = a1 * b2 - a2 * b1
        if abs(det) > 1e-6:
            r1, r2 = lines[i]["rho"], lines[j]["rho"]
            X[(i, j)] = X[(j, i)] = ((r1 * b2 - r2 * b1) / det, (a1 * r2 - a2 * r1) / det)
    for (i, j), (k, m) in itertools.combinations(pairs, 2):
        if len({i, j, k, m}) < 4:
            continue
        if _angle_diff(lines[i]["phi"], lines[k]["phi"]) < math.radians(50):
            continue
        if lines[i]["border"] + lines[j]["border"] + lines[k]["border"] + lines[m]["border"] > 2:
            continue
        keys = ((i, k), (i, m), (j, m), (j, k))
        if any(kk not in X for kk in keys):
            continue
        P = np.array([X[kk] for kk in keys])
        if (P[:, 0] < lim[0]).any() or (P[:, 1] < lim[1]).any() or (P[:, 0] > lim[2]).any() or (P[:, 1] > lim[3]).any():
            continue
        P[:, 0] = np.clip(P[:, 0], 0, ev.w - 1)
        P[:, 1] = np.clip(P[:, 1], 0, ev.h - 1)
        prior = sum(lines[x]["len"] for x in (i, j, k, m))
        quads.append((prior, P.astype(np.float32)))
    quads.sort(key=lambda t: -t[0])
    return [("lines", q) for _, q in quads[:max_quads]]


def _quad_from_contour(c: np.ndarray):
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.015, 0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            return order_corners(a.reshape(4, 2))
    rect = cv2.minAreaRect(hull)
    rw, rh = rect[1]
    if rw * rh <= 0 or cv2.contourArea(hull) / (rw * rh) < 0.85:
        return None
    return order_corners(cv2.boxPoints(rect))


def _region_quads(ev: _Evidence, fast: bool):
    gray = ev.L
    k = odd(ev.w / 160.0, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    maps = []
    med = float(np.median(gray))
    maps.append(("canny", cv2.Canny(gray, int(0.66 * med), int(min(255, max(1.33 * med, 0.66 * med + 10))))))
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu[ev.skin] = 0
    maps.append(("otsu", otsu))
    # paper-likeness: bright and unsaturated
    paper = ((ev.L.astype(np.float32) > 0.72 * ev.ref_L) & (ev.chroma < 22) & ~ev.skin).astype(np.uint8) * 255
    maps.append(("paper", paper))
    if not fast:
        maps.append(("canny-low", cv2.Canny(gray, 30, 90)))
        # Centre-seeded flood fill on the ink-free lightness: follows gradual shading
        # (folds, shadows) across the sheet and stops at real boundaries.
        for fx, fy in ((0.5, 0.5), (0.4, 0.45), (0.6, 0.55)):
            seed = (int(ev.w * fx), int(ev.h * fy))
            if ev.skin[seed[1], seed[0]]:
                continue
            ff = np.zeros((ev.h + 2, ev.w + 2), np.uint8)
            cv2.floodFill(gray.copy(), ff, seed, 255, 3, 3,
                          cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE * 0 | 4 | (255 << 8))
            maps.append(("flood", ff[1:-1, 1:-1]))
    out = []
    for method, m in maps:
        if method.startswith("canny"):
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
            m = cv2.dilate(m, None, iterations=1)
        elif method == "flood":
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=3)
        else:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:4]:
            if cv2.contourArea(c) < 0.05 * ev.w * ev.h:
                break
            q = _quad_from_contour(c)
            if q is not None:
                out.append((method, q))
    return out


def _mask_quads(ev: _Evidence):
    """Quadrilaterals from the learned page map (largest confident regions)."""
    out = []
    for thr in (0.5, 0.7):
        m = (ev.seg > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
            if cv2.contourArea(c) < 0.04 * ev.w * ev.h:
                break
            q = _quad_from_contour(c)
            if q is not None:
                out.append(("learned", q))
    return out


def _page_iou(q: np.ndarray, ev: _Evidence) -> float:
    """Soft intersection-over-union of a quad with the learned page map."""
    mask = np.zeros(ev.tSeg.shape, np.float32)
    cv2.fillConvexPoly(mask, np.round(q * ev.ts).astype(np.int32), 1.0)
    inter = float((mask * ev.tSeg).sum())
    return inter / max(float(mask.sum() + ev.tSeg.sum()) - inter, 1e-6)


def _combine(edge_score: float, page_iou: float) -> float:
    return SEG_SCALE * page_iou ** SEG_POW * (SEG_FLOOR + (1.0 - SEG_FLOOR) * min(1.0, edge_score / SEG_EDGE_REF))


# --------------------------------------------------------------------------- verification
def _score(q: np.ndarray, ev: _Evidence):
    """Return (score, details) for a quad in work coordinates, or (0, None) if implausible."""
    q = order_corners(q)
    area = quad_area(q)
    area_frac = area / float(ev.w * ev.h)
    if area_frac < 0.05 or area_frac > 0.998:
        return 0.0, None
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return 0.0, None
    ang = interior_angles(q)
    if ang.min() < 45 or ang.max() > 135:
        return 0.0, None
    sides = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    if min(sides[0], sides[2]) / max(sides[0], sides[2]) < 0.35 or min(sides[1], sides[3]) / max(sides[1], sides[3]) < 0.35:
        return 0.0, None
    bsides = border_sides(q, (ev.h, ev.w))
    nb = sum(bsides)
    if nb > 2:
        return 0.0, None
    # --- per-side evidence, all four sides vectorised: an edge is present AND the paper
    # side is brighter. A ruled line / text row has paper on both sides -> fails.
    P0 = q.astype(np.float64)
    V = np.roll(P0, -1, axis=0) - P0
    N = np.stack([-V[:, 1], V[:, 0]], axis=1) / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)
    mid = P0 + V / 2
    flip = np.einsum("ij,ij->i", q.mean(axis=0) - mid, N) < 0
    N[flip] *= -1                                          # inward normals
    t = _T_SAMPLES
    d = max(2.0, 0.006 * max(ev.w, ev.h))
    pts = P0[:, None, :] + t[None, :, None] * V[:, None, :]
    wmax, hmax = ev.w - 1, ev.h - 1

    def idx(P):
        return (np.clip(np.rint(P[..., 1]), 0, hmax).astype(np.intp), np.clip(np.rint(P[..., 0]), 0, wmax).astype(np.intp))

    i0 = idx(pts)
    iin = idx(pts + d * N[:, None, :])
    iout = idx(pts - d * N[:, None, :])
    good = (ev.edges[i0] & (ev.L16[iin] > ev.L16[iout] + 3)).astype(np.float32)
    good[ev.skin[i0] | ev.skin[iin] | ev.skin[iout]] = 0.5   # fingers: neither support nor penalty
    sup = good.mean(axis=1)
    sup[np.array(bsides)] = 0.35                               # page runs off-frame: weak evidence
    support = float(sup.mean())
    min_sup = float(sup.min())

    # --- region statistics on the tiny copy
    tq = np.round(q * ev.ts).astype(np.int32)
    mask = np.zeros(ev.tL.shape, np.uint8)
    cv2.fillConvexPoly(mask, tq, 1)
    m_in = mask.astype(bool)
    inside = m_in & ~ev.tSkin
    n_in = int(np.count_nonzero(inside))
    if n_in < 20:
        return 0.0, None
    outside = ~m_in & ~ev.tSkin
    n_out = int(np.count_nonzero(outside))
    Lin = float(ev.tL[inside].mean())
    Cin = float(ev.tC[inside].mean())
    Lout = float(ev.tL[outside].mean()) if n_out > 20 else Lin - 30
    bright = min(1.0, Lin / max(ev.ref_L, 1.0))
    contrast = min(1.0, max(0.0, (Lin - Lout) / 40.0 + 0.4))
    unsat = min(1.0, max(0.0, 1.0 - (Cin - 8.0) / 30.0))
    paper = 0.4 * bright + 0.35 * contrast + 0.25 * unsat
    # Fraction of the interior that looks like paper (handwriting is thin, so a real page
    # stays > ~0.75; a quad that swallows a desk, bag or second object does not).
    paper_frac = float(np.count_nonzero(ev.tPaper & inside)) / n_in
    pf = min(1.0, max(0.03, (paper_frac - 0.35) / 0.45))

    score = (math.sqrt(area_frac) * (0.05 + support) ** 1.5 * (0.2 + 0.8 * min(1.0, min_sup / 0.3))
             * (0.2 + 0.8 * paper) * pf * 0.9 ** nb)
    det = {"support": round(support, 3), "min_support": round(min_sup, 3),
           "paper": round(float(paper), 3), "paper_frac": round(paper_frac, 3),
           "area_frac": round(area_frac, 3), "border_sides": nb}
    if ev.tSeg is not None:
        iou = _page_iou(q, ev)
        det.update(edge_score=round(float(score), 3), page_iou=round(iou, 3))
        score = _combine(float(score), iou)
    return float(score), det


# --------------------------------------------------------------------------- refinement
def _refine(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Re-fit each non-border side at full resolution to the strongest inward-bright edge."""
    gray = to_gray(img)
    H, W = gray.shape
    g = cv2.GaussianBlur(gray, (0, 0), 1.2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    sk = skin_mask(img) if img.ndim == 3 else np.zeros_like(gray, bool)
    bsides = border_sides(q, img.shape, tol=3.0)
    c = q.mean(axis=0)
    r = max(4.0, 0.012 * math.hypot(W, H))
    offs = np.arange(-r, r + 1, 1.0)
    new_lines = []
    for i in range(4):
        p0, p1 = q[i].astype(np.float64), q[(i + 1) % 4].astype(np.float64)
        v = p1 - p0
        length = np.linalg.norm(v)
        n = np.array([-v[1], v[0]]) / max(length, 1e-6)
        if np.dot(c - (p0 + p1) / 2, n) < 0:
            n = -n
        if bsides[i]:
            new_lines.append((p0, v))
            continue
        ts = np.linspace(0.05, 0.95, 60)
        found = []
        for t in ts:
            base = p0 + t * v
            pts = base[None, :] + offs[:, None] * n[None, :]
            xi = np.round(pts[:, 0]).astype(int)
            yi = np.round(pts[:, 1]).astype(int)
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            if ok.sum() < len(offs) * 0.6:
                continue
            xi, yi = xi[ok], yi[ok]
            if sk[yi, xi].any():
                continue                                   # finger on this part of the edge
            grad_n = gx[yi, xi] * n[0] + gy[yi, xi] * n[1]  # >0: brighter inward
            k = int(np.argmax(grad_n))
            if grad_n[k] < 8.0:
                continue
            found.append(pts[ok][k])
        if len(found) < 10:
            new_lines.append((p0, v))
            continue
        P = np.float32(found).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        new_lines.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
    corners = []
    for i in range(4):
        (a0, av), (b0, bv) = new_lines[i - 1], new_lines[i]
        A = np.array([av, -bv]).T
        if abs(np.linalg.det(A)) < 1e-9:
            return q
        s = np.linalg.solve(A, b0 - a0)
        corners.append(a0 + s[0] * av)
    refined = np.float32(corners)
    if np.abs(refined - q).max() > 2.5 * r:
        return q
    refined[:, 0] = np.clip(refined[:, 0], 0, W - 1)
    refined[:, 1] = np.clip(refined[:, 1], 0, H - 1)
    return order_corners(refined)


# --------------------------------------------------------------------------- API
def find_document_quad(img: np.ndarray, fast: bool = False, work_width: int | None = None,
                       use_learned: bool = True):
    """Locate the page. Returns (quad float32 [TL,TR,BR,BL] in image coords or None, info).
    ``use_learned=False`` uses the classical edge evidence only."""
    h0, w0 = img.shape[:2]
    ww = work_width or (400 if fast else 900)
    ev = _Evidence(img, ww, fast)
    prob = page_segmenter.page_probability(img) if use_learned else None
    if prob is not None and float(prob.max()) < SEG_MIN_PEAK:
        prob = None                                    # the map sees no page: edge evidence only
    if prob is not None:
        ev.set_page_map(prob)
    hyps = _region_quads(ev, fast) + _line_quads(ev, max_lines=8 if fast else 14, max_quads=30 if fast else 160)
    if prob is not None:
        hyps += _mask_quads(ev)
    best, best_score, best_info, best_method = None, 0.0, None, None
    for method, q in hyps:
        sc, det = _score(q, ev)
        if sc > best_score:
            best, best_score, best_info, best_method = q, sc, det, method
    if best is None or best_score < MIN_CONFIDENCE:
        return None, {"method": None, "score": round(best_score, 3), "area_frac": 0.0,
                      "hypotheses": len(hyps)}
    quad = order_corners(best) / ev.scale
    if not fast:
        quad = _refine(img, quad.astype(np.float32))
    info = {"method": best_method, "score": round(best_score, 3), "hypotheses": len(hyps),
            "area_frac": round(quad_area(quad) / float(h0 * w0), 3)}
    info.update(best_info or {})
    return quad.astype(np.float32), info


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
    with np.errstate(divide="ignore", invalid="ignore"):
        k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
        k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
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


CAPTURE_BLUR_PX = 1.0          # lens + demosaic + MJPG blur of a webcam frame, in camera pixels


def capture_blur_px(upsample: float) -> float:
    """Blur (Gaussian sigma) in output pixels after the page is resampled by ``upsample``."""
    return round(float(max(0.8, CAPTURE_BLUR_PX * upsample)), 3)


def compute_output_size(quad: np.ndarray, img_shape, max_long: int = 2400, snap: bool = True):
    tl, tr, br, bl = quad
    w_m = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h_m = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    simple = w_m / max(h_m, 1e-6)
    cut = any(border_sides(quad, img_shape, tol=3.0))
    ratio, focal = (None, None) if cut else estimate_aspect_ratio(quad, img_shape)
    method = "zhang-he"
    if ratio is None or not (0.25 < ratio < 4.0) or abs(math.log(ratio / simple)) > 0.5:
        ratio, method = simple, "edge-length"
    snapped = None
    if snap and not cut:                      # a page running off-frame has no true aspect
        for name, target in (("A4", A4_RATIO), ("A4-landscape", 1 / A4_RATIO),
                             ("Letter", LETTER_RATIO), ("Letter-landscape", 1 / LETTER_RATIO)):
            if abs(ratio / target - 1.0) < 0.05:
                ratio, snapped = target, name
                break
    # Sample at ~2x the measured resolution (smoother binarised strokes), capped for speed.
    long_side = int(np.clip(max(w_m, h_m) * 2.0, 1400, max_long))
    if ratio >= 1.0:
        out_w, out_h = long_side, int(round(long_side / ratio))
    else:
        out_h, out_w = long_side, int(round(long_side * ratio))
    upsample = long_side / max(w_m, h_m, 1e-6)
    return (out_w, out_h), {"aspect": round(ratio, 4), "aspect_method": method, "snapped": snapped,
                            "focal_px": None if focal is None else round(float(focal), 1), "cut_off": cut,
                            "upsample": round(float(upsample), 3), "blur_px": capture_blur_px(upsample)}


def warp_document(img: np.ndarray, quad: np.ndarray, max_long: int = 2400, trim: float = 0.012,
                  sample_scale: float = 1.0):
    """Inverse-projection: map the page quad onto a flat rectangle. Returns (page, info).

    ``sample_scale`` < 1 samples the page at that fraction of the output size (the pipeline
    flattens at native resolution and lets the super-resolution network enlarge it).
    """
    quad = order_corners(quad)
    (out_w, out_h), info = compute_output_size(quad, img.shape, max_long=max_long)
    if sample_scale != 1.0:
        out_w, out_h = max(8, int(round(out_w * sample_scale))), max(8, int(round(out_h * sample_scale)))
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    H = cv2.getPerspectiveTransform(quad, dst)
    page = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    page = trim_border(page, trim)
    info.update({"size": [int(page.shape[1]), int(page.shape[0])],
                 "homography": np.round(H, 5).tolist()})
    return page, info


def warp_multiframe(aligned: list, quad: np.ndarray, img_shape, max_long: int = 2400, trim: float = 0.012,
                    ghost_threshold: float = 40.0):
    """Multi-frame super-resolution onto the rectified page.

    Instead of averaging the burst at camera resolution and then enlarging, every aligned
    frame is projected *directly* onto the final (~2x) page grid with its own composed
    homography (page warp o frame alignment) and the projections are averaged. Hand
    tremor shifts the frames by fractions of a pixel, so each one samples the strokes at a
    different phase; averaging them on the finer grid recovers detail a single frame
    cannot hold (classic interpolate-and-average super-resolution) and also cancels
    noise. Pixels that disagree with the reference projection beyond an edge-aware
    tolerance (moving hand, misalignment) are excluded. Returns (page, info).
    """
    quad = order_corners(quad)
    (out_w, out_h), info = compute_output_size(quad, img_shape, max_long=max_long)
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    Hp = cv2.getPerspectiveTransform(quad, dst).astype(np.float64)
    ref_frame, ref_H = aligned[0]
    ref = cv2.warpPerspective(ref_frame, Hp @ ref_H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
    grad = cv2.morphologyEx(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    thr = cv2.add(cv2.convertScaleAbs(grad, alpha=0.9), np.full(grad.shape, int(ghost_threshold), np.uint8))
    acc = ref.astype(np.float32)
    wsum = np.ones((out_h, out_w), np.float32)
    for frame, H in aligned[1:]:
        w = cv2.warpPerspective(frame, Hp @ H, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        b, g, r = cv2.split(cv2.absdiff(w, ref))
        mask = cv2.compare(cv2.max(cv2.max(b, g), r), thr, cv2.CMP_LT)
        w = cv2.bitwise_and(w, w, mask=mask)
        cv2.add(acc, w.astype(np.float32), dst=acc)
        cv2.scaleAdd(mask.astype(np.float32), 1.0 / 255.0, wsum, dst=wsum)
    page = np.clip(acc / wsum[:, :, None] + 0.5, 0, 255).astype(np.uint8)
    page = trim_border(page, trim)
    info.update({"size": [int(page.shape[1]), int(page.shape[0])], "homography": np.round(Hp, 5).tolist(),
                 "sr_frames": len(aligned), "sr_mean_weight": round(float(wsum.mean()), 2)})
    return page, info


def resize_full_frame(img: np.ndarray, max_long: int = 2400):
    """'Crop off': keep the whole frame, only bring it to working resolution."""
    h, w = img.shape[:2]
    s = min(max_long / float(max(h, w)), 2.0)
    s = max(s, 1400.0 / max(h, w)) if max(h, w) < 1400 else s
    out = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return out, {"aspect": round(w / float(h), 4), "aspect_method": "full-frame", "snapped": None,
                 "focal_px": None, "cut_off": False, "size": [int(out.shape[1]), int(out.shape[0])],
                 "upsample": round(float(s), 3), "blur_px": capture_blur_px(s)}


def trim_border(img: np.ndarray, frac: float = 0.012) -> np.ndarray:
    """Remove a thin frame (dark page-edge / desk residue left by imperfect corners)."""
    if frac <= 0:
        return img
    h, w = img.shape[:2]
    dy, dx = int(round(h * frac)), int(round(w * frac))
    return np.ascontiguousarray(img[dy:h - dy, dx:w - dx])
