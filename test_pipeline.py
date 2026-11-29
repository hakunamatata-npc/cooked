"""Headless smoke test: condition checker, burst fusion, warp, photometric engine,
auto-optimizer and PDF export on synthetic pages with known ground truth.

    python test_pipeline.py            # exits 0 when every check passes
    python test_pipeline.py --save DIR # also writes the intermediate images
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import synthetic  # noqa: E402
from core.auto_optimizer import optimize  # noqa: E402
from core.condition_checker import ConditionChecker  # noqa: E402
from core.pdf_exporter import build_filename, export_pdf  # noqa: E402
from core.photometric_engine import enhance  # noqa: E402
from core.pipeline import process_burst, process_image  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
# Real-photo thresholds, set from measured values with a margin (see README "What's new in 1.6")
REAL_JACCARD_MIN = 0.85          # measured 0.939 on the 6 fixture frames (0.962 on all 645 of doc 005)
REAL_JACCARD_GAIN = 0.40         # measured +0.554 over edge-only (0.385) on the fixture frames
REAL_SR_GAIN_DB = 0.2           # measured +0.44 dB on the 4 fixture pairs (+0.80 dB on all 13 of doc 005)


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def grid_delta(img: np.ndarray, mask: np.ndarray, n: int = 3) -> float:
    h, w = img.shape[:2]
    vals = []
    for i in range(n):
        for j in range(n):
            sl = (slice(i * h // n, (i + 1) * h // n), slice(j * w // n, (j + 1) * w // n))
            m = mask[sl]
            if m.sum() > 100:
                vals.append(float(img[sl][m].mean()))
    return max(vals) - min(vals) if vals else 0.0


def test_condition_checker():
    print("\n[1] Condition checker")
    page, _ = synthetic.render_page(seed=1)
    good, _ = synthetic.make_scene(page, seed=1, shadow=False, gradient=0.15)
    rng = np.random.default_rng(0)

    def noisy(scene):
        return np.clip(scene + rng.normal(0, 4, scene.shape), 0, 255).astype(np.uint8)

    cc = ConditionChecker()
    times = []
    for _ in range(8):
        r = cc.analyze(noisy(good))
        times.append(r.elapsed_ms)
    check("good scene -> 'Ready to scan!'", r.code == "ready" and r.all_ok, f"code={r.code} {r.metrics}")
    check("checker speed", float(np.median(times)) < 25.0, f"median {np.median(times):.1f} ms/frame")

    cases = {
        "dark": synthetic.make_scene(page, seed=1, shadow=False, gradient=0.1, brightness=0.25)[0],
        "no_page": synthetic.make_scene(page, seed=1, with_page=False)[0],
        "too_small": synthetic.make_scene(page, seed=1, shadow=False, gradient=0.1, fill=0.4)[0],
        "shadow": synthetic.make_scene(page, seed=1, shadow=True, gradient=0.55)[0],
    }
    for expected, scene in cases.items():
        cc = ConditionChecker()
        for _ in range(6):
            r = cc.analyze(noisy(scene))
        check(f"detects '{expected}'", r.code == expected, f"got {r.code}: {r.message}")

    cc = ConditionChecker()
    frame = noisy(good)
    for i in range(8):
        r = cc.analyze(np.roll(frame, 20 * (i % 2), axis=1))
    check("detects 'motion'", r.code == "motion", f"got {r.code} motion={r.metrics.get('motion')}")

    cc = ConditionChecker()
    for _ in range(10):
        cc.analyze(noisy(good))
    blurred = cv2.GaussianBlur(good, (0, 0), 3.5)
    for _ in range(6):
        r = cc.analyze(noisy(blurred))
    check("detects 'blur'", r.code == "blur", f"got {r.code} sharp={r.metrics.get('sharpness')} floor={r.metrics.get('sharpness_floor')}")


def test_burst_pipeline(save_dir):
    print("\n[2] Burst fusion + inverse projection + enhancement")
    page, masks = synthetic.render_page(seed=2)
    scene, quad = synthetic.make_scene(page, seed=2)
    blurry = (2, 5, 9, 13)
    frames, transforms = synthetic.make_burst(scene, n=18, seed=2, blurry=blurry)
    t0 = time.perf_counter()
    p = process_burst(frames, keep=7)
    total = time.perf_counter() - t0
    st = p.fusion_stats
    check("burst: 18 captured, 6-8 kept", st["captured"] == 18 and 1 <= st["kept"] <= 8,
          f"kept={st['kept']} fused={st['fused']} methods={st['align_methods']}")
    check("blurred frames rejected", not set(st["kept_indices"]) & set(blurry), f"kept={st['kept_indices']}")
    check("SNR gain from fusion", st["snr_gain_db"] > 2.0,
          f"{st['snr_gain_db']} dB (theory {st['snr_theory_db']} dB), sigma {st['noise_sigma_ref']} -> {st['noise_sigma_fused']}")
    expected = synthetic.transform_quad(quad, transforms[st["reference_index"]])
    err = float(np.linalg.norm(p.quad - expected, axis=1).mean())
    diag = math.hypot(*scene.shape[:2])
    check("page corners found", p.detected and err < 0.01 * diag, f"mean corner error {err:.1f}px")
    h, w = p.warped.shape[:2]
    check("A4 aspect recovered", abs(h / w - math.sqrt(2)) < 0.03,
          f"{w}x{h} ratio {h / w:.3f} snapped={p.warp_info.get('snapped')} via {p.warp_info.get('aspect_method')}")
    check("decision made", p.decision is not None, f"{p.decision.profile}: {p.decision.reason}")
    # Faint pencil written inside the hand shadow must stay visible in Grayscale after the full chain.
    p.profile = "pencil"
    from core.pipeline import render
    render(p)
    ph, pw = masks["pencil"].shape
    t = 0.012
    crop = masks["pencil"][int(ph * t):ph - int(ph * t), int(pw * t):pw - int(pw * t)].astype(np.uint8)
    pen = cv2.resize(crop, (p.result.shape[1], p.result.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    pen = cv2.erode(pen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    paper_level = float(np.percentile(p.result, 90))
    near_ink = cv2.erode(p.result, np.ones((7, 7), np.uint8)) < paper_level - 60
    recall = float(near_ink[pen].mean())
    check("burst Grayscale keeps shadowed pencil text", recall > 0.6,
          f"pencil recall {recall:.0%}, stroke {p.decision.metrics.get('stroke_width_px')} px")
    p.profile = "auto"
    render(p)
    # hard limit catches real regressions; also holds when the CPU is busy (e.g. the app is open)
    check("per-page processing time", total < 8.0, f"{total:.2f}s (typ. ~2.5 s on an idle laptop) {p.timings}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "burst_reference.jpg"), p.reference)
        cv2.imwrite(os.path.join(save_dir, "burst_master.jpg"), p.source)
        cv2.imwrite(os.path.join(save_dir, "burst_warped.jpg"), p.warped)
        cv2.imwrite(os.path.join(save_dir, "burst_final.png"), p.result)
    return p


def test_photometric(save_dir):
    print("\n[3] Photometric engine on a shadowed flat page")
    page, masks = synthetic.render_page(seed=3)
    lit = synthetic.apply_lighting(page, seed=3)
    strokes = masks["ink"] | masks["pencil"]
    paper = ~(cv2.dilate(strokes.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    raw_delta = grid_delta(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), paper)

    dec = optimize(lit, "pencil")
    out, dbg = enhance(lit, dec.params)
    out_delta = grid_delta(out, paper)
    check("shadow removed (3x3 paper delta)", raw_delta > 60 and out_delta < 12, f"{raw_delta:.0f} -> {out_delta:.1f} levels")
    pencil_core = cv2.erode(masks["pencil"].astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    pen_mean, paper_mean = float(out[pencil_core].mean()), float(out[paper].mean())
    check("faint pencil preserved & darkened", paper_mean - pen_mean > 50,
          f"paper {paper_mean:.0f}, pencil {pen_mean:.0f} (input contrast {np.mean(page[~strokes]) - np.mean(page[masks['pencil']]):.0f})")
    check("paper is clean white", paper_mean > 240 and float((out[paper] < 200).mean()) < 0.01,
          f"dirty px {(out[paper] < 200).mean():.2%}")

    dec_c = optimize(lit, "color")
    col, _ = enhance(lit, dec_c.params)
    g = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)
    ink_core = cv2.erode(masks["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    check("Vivid Color: 3-channel, white paper, dark ink", col.ndim == 3 and float(np.median(g[paper])) > 240
          and float(np.median(g[ink_core])) < 90 and float((g[paper] < 200).mean()) < 0.01,
          f"paper {np.median(g[paper]):.0f}, ink {np.median(g[ink_core]):.0f}, dirty px {(g[paper] < 200).mean():.2%}")
    check("Vivid Color keeps faint pencil visible", float(np.median(g[paper])) - float(np.median(g[pencil_core])) > 50,
          f"pencil {np.median(g[pencil_core]):.0f}")
    nat, _ = enhance(lit, optimize(lit, "natural").params)
    check("Natural Color output is 3-channel", nat.ndim == 3, f"{nat.shape}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "flat_input.jpg"), lit)
        cv2.imwrite(os.path.join(save_dir, "flat_pencil.png"), out)
        cv2.imwrite(os.path.join(save_dir, "flat_color.jpg"), col)
        cv2.imwrite(os.path.join(save_dir, "flat_natural.jpg"), nat)
    return out, col, nat


def test_optimizer():
    print("\n[4] Auto-optimizer content classification")
    cases = [
        ("pencil", dict(ink=True, pencil=False)),            # dark ink only: high-contrast gray
        ("pencil", dict(ink=False, pencil=True)),
        ("color", dict(ink=True, pencil=False, highlighter=True)),
    ]
    for expected, kw in cases:
        page, _ = synthetic.render_page(seed=4, **kw)
        lit = synthetic.apply_lighting(page, seed=4)
        d = optimize(lit)
        check(f"{kw} -> {expected}", d.profile == expected,
              f"got {d.profile} ({d.reason}); gamma={d.params.gamma:.2f} clahe={d.params.clahe_clip:.2f} "
              f"in {d.elapsed_ms:.0f} ms")
    page, _ = synthetic.render_page(seed=5, ink=True, pencil=False, ruled=True)
    d = optimize(synthetic.apply_lighting(page, seed=5))
    check("ruled paper -> pencil-safe", d.profile == "pencil", f"got {d.profile}: {d.reason}")


def test_import_and_pdf(burst_page, flat_outputs, save_dir):
    print("\n[5] Photo import + multi-page PDF")
    page, _ = synthetic.render_page(seed=6, highlighter=True)
    scene, _ = synthetic.make_scene(page, seed=6, frame_size=(3000, 2000), fill=0.9)
    imp = process_image(scene.astype(np.uint8), "photo.jpg")
    check("imported photo processed", imp.detected and imp.result is not None,
          f"profile={imp.decision.profile} size={imp.result.shape[1]}x{imp.result.shape[0]} {imp.timings}")
    out_dir = save_dir or tempfile.mkdtemp(prefix="scanin_")
    name = build_filename("Ada Lovelace", "Physics", "Homework", "2026-11-28")
    check("filename format", name == "AdaLovelace_Physics_Homework_2026-11-28.pdf", name)
    burst_page.rotation = 90
    pages = [burst_page.final_image(), *flat_outputs, imp.final_image()]
    info = export_pdf(pages, os.path.join(out_dir, name))
    with open(info["path"], "rb") as fh:
        data = fh.read()
    n_pages = len(re.findall(rb"/Type\s*/Page(?!s)", data))
    check("PDF written with all pages", n_pages == len(pages), f"{n_pages} pages, engine={info['engine']}")
    check("PDF compact (< 5 MB)", info["bytes"] < 5 * 1024 * 1024,
          f"{info['bytes'] / 1024:.0f} KB in {info['elapsed_ms']:.0f} ms -> {info['path']}")
    want = ["landscape" if pg.shape[1] > pg.shape[0] else "portrait" for pg in pages]
    orient = None
    try:
        import pikepdf
        with pikepdf.open(info["path"]) as pdf:
            orient = []
            for pg in pdf.pages:
                mb = [float(v) for v in pg.MediaBox]
                w, h = mb[2] - mb[0], mb[3] - mb[1]
                rot = int(pg.get("/Rotate", 0)) % 180
                orient.append("landscape" if (w > h) != (rot == 90) else "portrait")
    except Exception:                       # pikepdf missing / DLL not loadable: read the raw PDF
        boxes = re.findall(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
        rots = re.findall(rb"/Rotate\s+(\d+)", data)
        if len(boxes) == len(pages):
            orient = ["landscape" if (float(b[2]) - float(b[0]) > float(b[3]) - float(b[1])) != (bool(rots) and
                      int(rots[i]) % 180 == 90 if i < len(rots) else False) else "portrait" for i, b in enumerate(boxes)]
    if orient is None:
        print("  [SKIP] could not read page sizes from the PDF")
    else:
        check("PDF pages keep each page's rotation/orientation", orient == want, f"PDF {orient} vs pages {want}")
    # rotating by -90 / 180 is consistent (left = 3x right, 180 = 2x right)
    burst_page.rotation = 0
    from core.imgutils import rotate90
    r_left = rotate90(burst_page.result, (0 - 90) % 360)
    r_right3 = rotate90(rotate90(rotate90(burst_page.result, 90), 90), 90)
    r180 = rotate90(burst_page.result, 180)
    check("rotate left / right / 180 are consistent", np.array_equal(r_left, r_right3)
          and np.array_equal(r180, rotate90(rotate90(burst_page.result, 90), 90)), "")


def _noisy(scene, seed=0, sigma=4.0):
    rng = np.random.default_rng(seed)
    return np.clip(scene + rng.normal(0, sigma, scene.shape), 0, 255).astype(np.uint8)


def test_fingers_and_detection(save_dir):
    print("\n[6] Fingers on the page edge, distractor sheet, fingers kept")
    from core.document_detector import find_document_quad, warp_document
    page, _ = synthetic.render_page(seed=21)
    scene, quad = synthetic.make_scene(page, seed=21, shadow=False, gradient=0.2)
    held, fmask = synthetic.add_fingers(scene, quad, seed=21)
    img = _noisy(held, 21)
    diag = math.hypot(*img.shape[:2])
    q, info = find_document_quad(img)
    err = float(np.linalg.norm(q - quad, axis=1).mean()) if q is not None else 1e9
    check("page found despite fingers on two edges", q is not None and err < 0.012 * diag,
          f"corner error {err:.1f}px via {info.get('method')} score {info.get('score')}")
    dis = synthetic.add_distractor_sheet(scene, seed=22)
    q2, info2 = find_document_quad(_noisy(dis, 22))
    err2 = float(np.linalg.norm(q2 - quad, axis=1).mean()) if q2 is not None else 1e9
    check("picks the page, not a second sheet next to it", q2 is not None and err2 < 0.012 * diag,
          f"corner error {err2:.1f}px via {info2.get('method')}")
    p = process_image(img, "held")
    p.profile = "pencil"
    from core.pipeline import render
    render(p)
    # map the ground-truth finger mask into the rectified page
    fm, _ = warp_document(np.dstack([fmask.astype(np.uint8) * 255] * 3), p.quad)
    fm = cv2.erode((fm[:, :, 0] > 127).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fm = cv2.resize(fm.astype(np.uint8), (p.result.shape[1], p.result.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    res = p.result if p.result.ndim == 2 else cv2.cvtColor(p.result, cv2.COLOR_BGR2GRAY)
    det = p.hand_mask is not None and p.hand_mask.any()
    # "blank paper" = the page's own paper tone (Natural Color keeps the paper colour)
    paper_tone = float(np.percentile(res, 75))
    white = float((np.abs(res[fm].astype(np.float32) - paper_tone) < 25).mean()) if fm.any() else 0.0
    check("fingers detected in the rectified page", det, f"{p.hand_info}")
    check("fingers replaced by blank paper", white > 0.9, f"{white:.0%} of finger pixels now paper (tone {paper_tone:.0f})")
    p.overrides["fingers"] = False
    from core.pipeline import render
    render(p)
    res2 = p.result if p.result.ndim == 2 else cv2.cvtColor(p.result, cv2.COLOR_BGR2GRAY)
    white2 = float((np.abs(res2[fm].astype(np.float32) - paper_tone) < 25).mean())
    check("toggle off keeps the fingers (user choice)", white2 < white, f"{white2:.0%} paper-toned with removal off")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "fingers_input.jpg"), img)
        cv2.imwrite(os.path.join(save_dir, "fingers_result.png"), res)


def test_copybook_and_strokes(save_dir):
    print("\n[7] Copybook grid lines, stroke weight")
    from core.photometric_engine import enhance
    page, m = synthetic.render_copybook_page(seed=31)
    lit = synthetic.apply_lighting(page, seed=31)
    d = optimize(lit, "pencil")
    keep, _ = enhance(lit, d.params.copy(lines="keep", stroke_weight=0.0))
    rem, dbg = enhance(lit, d.params.copy(lines="remove", stroke_weight=0.0))
    grid_only = m["grid"] & ~cv2.dilate((m["ink"] | m["pencil"] | m["margin"]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ink_core = cv2.erode(m["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    paper_k, paper_r = float(np.percentile(keep, 90)), float(np.percentile(rem, 90))
    check("grid lines visible with 'As photographed'", float((keep[grid_only] < paper_k - 25).mean()) > 0.3,
          f"{(keep[grid_only] < paper_k - 25).mean():.0%} grid pixels visibly darker than paper")
    check("grid lines hidden with 'Hidden'", float((rem[grid_only] > paper_r - 12).mean()) > 0.97,
          f"{(rem[grid_only] > paper_r - 12).mean():.1%} grid pixels paper-white, {dbg.get('lines')} lines found")
    dark = lambda img: img < float(np.percentile(img, 90)) - 80                    # noqa: E731
    check("handwriting crossing the grid survives", float(dark(rem)[ink_core].mean()) > 0.9,
          f"ink recall {dark(rem)[ink_core].mean():.1%}")
    thin, _ = enhance(lit, d.params.copy(lines="remove", stroke_weight=-1.0))
    n0, n1 = int(dark(rem).sum()), int(dark(thin).sum())
    check("thinner ink setting reduces stroke width", n1 < 0.92 * n0, f"ink pixels {n0} -> {n1} ({n1 / n0:.0%})")
    pen_core = m["pencil"]
    pen_seen = float((cv2.erode(thin, np.ones((5, 5), np.uint8))[pen_core] < float(np.percentile(thin, 90)) - 50).mean())
    check("thin pencil survives thinning", pen_seen > 0.6, f"pencil recall {pen_seen:.0%}")
    dc = optimize(lit)
    check("copybook classified sensibly", dc.profile in ("color", "pencil"), f"{dc.profile}: {dc.reason}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "copybook_input.jpg"), lit)
        cv2.imwrite(os.path.join(save_dir, "copybook_keep.png"), keep)
        cv2.imwrite(os.path.join(save_dir, "copybook_remove_thin.png"), thin)


def _line_stats(out, positions, ok, horizontal=True):
    """Per printed line: width (px darker than paper-25 across it) and share of its length visible."""
    g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    paper = float(np.median(g))
    widths, seen = [], []
    for c in positions:
        idx = [u for u in range(30, (g.shape[1] if horizontal else g.shape[0]) - 30, 7)
               if (ok[c, u] if horizontal else ok[u, c])]
        win = (g[c - 6:c + 7, idx] if horizontal else g[idx, c - 6:c + 7].T).astype(np.float32)
        dark = win < paper - 25
        hit = dark.any(axis=0)
        seen.append(float(hit.mean()))
        widths.append(float(np.median(dark.sum(axis=0)[hit])) if hit.any() else 0.0)
    return np.array(widths), np.array(seen)


def test_thin_lines(save_dir):
    print("\n[10] Notebook lines: thin, even, complete (webcam view)")
    from core.document_detector import capture_blur_px
    page, m = synthetic.render_copybook_page(seed=31)
    lit = synthetic.apply_lighting(page, seed=31)
    view, up = synthetic.webcam_view(lit, page_px=900, blur=1.0, seed=31)       # 1080p webcam
    blur = capture_blur_px(up)
    H, W = page.shape[:2]
    step = int(round(42 * W / 1240.0))
    rows, cols = list(range(step // 2, H, step)), list(range(step // 2, W, step))
    n_true = len(rows) + len(cols) + 1                                           # + red margin line
    clear = cv2.dilate((m["ink"] | m["pencil"] | m["margin"]).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    for prof in ("pencil", "color", "natural"):
        d = optimize(view, prof, blur)
        out, dbg = enhance(view, d.params.copy(lines="thin"), blur_px=blur)
        wd, seen = _line_stats(out, rows[2:-2], clear)
        check(f"{prof}: every printed line found and redrawn", dbg["lines"] >= 0.95 * n_true,
              f"{dbg['lines']} of {n_true} lines")
        check(f"{prof}: lines thin and the same width", wd.max() <= 2 and np.median(wd) <= 1.5,
              f"width px median {np.median(wd):.0f}, max {wd.max():.0f}")
        check(f"{prof}: lines visible along their length", float(np.median(seen)) >= 0.95,
              f"visible median {np.median(seen):.0%}, worst line {seen.min():.0%}")
        if save_dir:
            cv2.imwrite(os.path.join(save_dir, f"thin_lines_{prof}.png"), out)
    test_soft_lines(lit, m, rows[2:-2], save_dir)
    plain, _ = synthetic.render_page(seed=9)
    for name, img in (("flat", synthetic.apply_lighting(plain, seed=9)),
                      ("webcam", synthetic.webcam_view(synthetic.apply_lighting(plain, seed=9), 620, 1.1, seed=9)[0])):
        _, dbg = enhance(img, optimize(img, "pencil").params.copy(lines="thin"), blur_px=2.8 if name == "webcam" else 1.0)
        check(f"no lines invented on a plain page ({name})", dbg["lines"] == 0, f"{dbg['lines']} lines")
    ruled, _ = synthetic.render_page(seed=5, ruled=True)
    n_ruled = len(range(180, ruled.shape[0] - 80, 62))
    _, dbg = enhance(synthetic.apply_lighting(ruled, seed=5), optimize(ruled, "pencil").params.copy(lines="thin"))
    check("ruled page: each ruled line found once", abs(dbg["lines"] - n_ruled) <= 1, f"{dbg['lines']} of {n_ruled}")


def _line_contrast(out, positions, ok):
    """Median darkness of each redrawn horizontal line below the paper level, in grey levels."""
    g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(g, 90))
    depth = []
    for c in positions:
        idx = [u for u in range(30, g.shape[1] - 30, 5) if ok[c, u]]
        depth.append(paper - float(np.median(g[c - 3:c + 4, idx].astype(np.float32).min(axis=0))))
    return np.array(depth)


def test_soft_lines(lit, m, rows, save_dir):
    """Vivid Color and Grayscale (what Auto picks) draw notebook lines light and thin behind the
    writing; Natural Color keeps its stronger lines; the handwriting itself is not weakened."""
    clear = cv2.dilate((m["ink"] | m["pencil"] | m["margin"]).astype(np.uint8), np.ones((15, 15), np.uint8)) == 0
    ink_core = cv2.erode(m["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    for prof in ("pencil", "color", "natural"):
        params = optimize(lit, prof).params.copy(stroke_weight=0.0)
        out, _ = enhance(lit, params.copy(lines="thin"))
        g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        d = _line_contrast(out, rows, clear)
        ink = float((g[ink_core] < float(np.percentile(g, 90)) - 80).mean())
        if prof != "natural":                        # Natural Color keeps its own line style
            photographed = float(np.median(_line_contrast(enhance(lit, params.copy(lines="keep"))[0], rows, clear)))
            check(f"{prof}: notebook lines light and even", 25 <= np.median(d) <= 50 and d.max() - d.min() <= 15
                  and np.median(d) < 0.6 * photographed,
                  f"line depth below paper median {np.median(d):.0f}, range {d.min():.0f}-{d.max():.0f} levels, "
                  f"as photographed {photographed:.0f}")
        check(f"{prof}: handwriting crossing the lines stays dark", ink > 0.9, f"ink recall {ink:.1%}")
        if save_dir:
            cv2.imwrite(os.path.join(save_dir, f"soft_lines_{prof}.png"), out)


def test_super_resolution(save_dir):
    print("\n[12] Resolution enhancer: 2x super-resolution network (fine-tuned on real camera pairs)")
    from core import super_resolution as sr
    check("super-resolution model loads", sr.available(), sr.MODEL_FILE)
    page, masks = synthetic.render_page(seed=12)
    flat = cv2.cvtColor(synthetic.apply_lighting(page, seed=12, noise=0), cv2.COLOR_BGR2GRAY)
    hi = flat[: flat.shape[0] // 2 * 2, : flat.shape[1] // 2 * 2]       # the sharp page, even size
    lo = cv2.resize(cv2.GaussianBlur(hi, (0, 0), 1.2), (hi.shape[1] // 2, hi.shape[0] // 2), interpolation=cv2.INTER_AREA)
    lo = np.clip(lo + np.random.default_rng(12).normal(0, 2.0, lo.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", lo, [cv2.IMWRITE_JPEG_QUALITY, 80])
    lo = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    t0 = time.perf_counter()
    net, info = sr.upscale(lo)
    ms = (time.perf_counter() - t0) * 1000
    cub = cv2.resize(lo, (hi.shape[1], hi.shape[0]), interpolation=cv2.INTER_CUBIC)

    def psnr(a):
        return 10 * math.log10(255.0 ** 2 / max(float(np.mean((a.astype(np.float32) - hi) ** 2)), 1e-6))

    def edge(a):                                    # mean gradient on stroke borders: sharpness
        gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
        return float(np.hypot(gx, gy)[cv2.Canny(hi, 60, 140) > 0].mean())

    check("network output has the right size", net.shape == hi.shape and info["method"] == "network x2", f"{info}")
    # Since v1.6 the network is fine-tuned on REAL camera pairs: on real held-out pages it beats
    # cubic (checked in [13]); on this synthetic page it is about level with cubic (-0.2 dB) and a
    # little sharper. (The old synthetic-trained model scored +3 dB here but -3 dB on real pages.)
    check("synthetic page: about as faithful as cubic", psnr(net) > psnr(cub) - 0.6,
          f"PSNR {psnr(net):.2f} dB vs cubic {psnr(cub):.2f} dB")
    check("stroke edges sharper than cubic", edge(net) > 1.05 * edge(cub),
          f"edge gradient {edge(net):.0f} vs cubic {edge(cub):.0f}, original {edge(hi):.0f}")
    check("enhancer is fast", ms < 1500, f"{ms:.0f} ms for {lo.shape[1]}x{lo.shape[0]} -> {net.shape[1]}x{net.shape[0]}")
    # strips are seamless: shifting the input by a few rows moves every strip boundary, yet
    # (away from the image's own top and bottom edge) gives the same pixels
    shifted, _ = sr.upscale(lo[7:])
    seam = float(np.abs(shifted[40:-40].astype(np.int16) - net[14:][40:-40].astype(np.int16)).max())
    check("no seams between processing strips", seam <= 2, f"max difference {seam:.0f} levels")
    col = cv2.cvtColor(synthetic.apply_lighting(page, seed=12, noise=0), cv2.COLOR_BGR2HSV)
    col[:, :, 1] = np.clip(col[:, :, 1].astype(np.int16) + 90, 0, 255).astype(np.uint8)
    col = cv2.resize(cv2.cvtColor(col, cv2.COLOR_HSV2BGR), (400, 560), interpolation=cv2.INTER_AREA)
    big, _ = sr.upscale(col)
    hue_in = np.median(cv2.cvtColor(col, cv2.COLOR_BGR2HSV)[:, :, 0])
    hue_out = np.median(cv2.cvtColor(big, cv2.COLOR_BGR2HSV)[:, :, 0])
    check("colours unchanged by the enhancer", big.shape == (1120, 800, 3) and abs(float(hue_in) - float(hue_out)) <= 2,
          f"hue {hue_in:.0f} -> {hue_out:.0f}")
    # automatic, no settings: a webcam-sized page is enhanced inside the normal pipeline
    scene, _ = synthetic.make_scene(page, seed=12, shadow=False)
    small = cv2.resize(np.clip(scene, 0, 255).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_AREA)
    pg = process_image(small, "auto")
    used = pg.warp_info.get("super_resolution", {}).get("method")
    check("webcam pages are enhanced automatically", used == "network x2" and pg.result.shape[0] > 1000,
          f"{used}, page {pg.result.shape[1]}x{pg.result.shape[0]}, upsample {pg.warp_info.get('upsample')}")
    # a missing model falls back to cubic interpolation, the scan still works
    saved = sr._net, sr._load_failed
    try:
        sr._net, sr._load_failed = None, True
        fb, finfo = sr.upscale(lo)
        check("missing model falls back to cubic", fb.shape == hi.shape and finfo["method"] == "cubic", f"{finfo}")
    finally:
        sr._net, sr._load_failed = saved
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "sr_input.png"), lo)
        cv2.imwrite(os.path.join(save_dir, "sr_cubic.png"), cub)
        cv2.imwrite(os.path.join(save_dir, "sr_network.png"), net)


REAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_data")


def _jaccard(gt_quad, quad, ref_size=(2100, 2970)):
    """SmartDoc's page-detection measure (same as tools/smartdoc.py)."""
    if quad is None:
        return 0.0
    w, h = ref_size
    ref = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    H = cv2.getPerspectiveTransform(np.float32(gt_quad), ref)
    q = cv2.perspectiveTransform(np.float32(quad).reshape(-1, 1, 2), H).reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        q = cv2.convexHull(q).reshape(-1, 2)
    inter, _ = cv2.intersectConvexConvex(ref, q)
    union = w * h + abs(cv2.contourArea(q)) - inter
    return float(inter / union) if union > 0 else 0.0


def test_real_photos(save_dir):
    print("\n[13] Real photos (SmartDoc 2015, held-out documents): page corners, resolution enhancer")
    import json

    from core import page_segmenter
    from core import super_resolution as sr
    from core.document_detector import find_document_quad
    check("page segmenter loads", page_segmenter.available(), page_segmenter.MODEL_FILE)
    meta = json.load(open(os.path.join(REAL_DIR, "smartdoc", "frames.json"), encoding="utf-8"))
    learned, edge = [], []
    for fr in meta["frames"]:
        img = cv2.imread(os.path.join(REAL_DIR, "smartdoc", fr["file"]))
        gt = np.float32(fr["quad_tl_tr_br_bl"])
        learned.append(_jaccard(gt, find_document_quad(img)[0]))
        edge.append(_jaccard(gt, find_document_quad(img, use_learned=False)[0]))
    detail = "  ".join(f"{fr['file'].split('_')[0][-2:]}:{a:.2f}/{b:.2f}" for fr, a, b in zip(meta["frames"], learned, edge))
    check("real frames: page found (learned page map)", np.mean(learned) >= REAL_JACCARD_MIN,
          f"mean Jaccard {np.mean(learned):.3f} (edge-only {np.mean(edge):.3f}); desk:learned/edge {detail}")
    check("learned page map beats edge-only detection", np.mean(learned) >= np.mean(edge) + REAL_JACCARD_GAIN,
          f"{np.mean(learned):.3f} vs {np.mean(edge):.3f}")
    cub_db, net_db = [], []
    for k in range(4):
        lo = cv2.imread(os.path.join(REAL_DIR, "real_sr", f"pair{k}_input.png"), cv2.IMREAD_GRAYSCALE)
        hi = cv2.imread(os.path.join(REAL_DIR, "real_sr", f"pair{k}_target.png"), cv2.IMREAD_GRAYSCALE)
        size = (hi.shape[1], hi.shape[0])
        out, info = sr.upscale(lo, size)

        def psnr(a):
            return 10 * math.log10(255.0 ** 2 / max(float(np.mean((a.astype(np.float32) - hi) ** 2)), 1e-6))
        cub_db.append(psnr(cv2.resize(lo, size, interpolation=cv2.INTER_CUBIC)))
        net_db.append(psnr(out) if info["method"] == "network x2" else 0.0)
    check("real camera pairs: enhancer beats cubic", np.mean(net_db) >= np.mean(cub_db) + REAL_SR_GAIN_DB,
          f"PSNR {np.mean(net_db):.2f} dB vs cubic {np.mean(cub_db):.2f} dB (per page "
          + ", ".join(f"{a:.1f}/{b:.1f}" for a, b in zip(net_db, cub_db)) + ")")


def test_searchable_pdf(save_dir):
    print("\n[14] Handwriting recogniser + searchable PDF (real handwriting)")
    from core import text_recognition as tr
    check("handwriting recogniser loads", tr.available(), tr.MODEL_FILE)
    crop = cv2.imread(os.path.join(REAL_DIR, "smartdoc", "letter005_handwritten_notes.png"))
    # the crop as it appears on a scanned page: enlarged 2x like the app's pages, white margin
    page = cv2.copyMakeBorder(cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                              60, 60, 60, 60, cv2.BORDER_REPLICATE)
    lines = tr.recognize_page(page)
    text = " ".join(ln["text"] for ln in lines)
    found = [w for w in ("letter", "data", "of") if w in text.lower()]
    check("real handwriting is read", len(found) >= 2, f"{len(lines)} lines: {text!r}, found {found}")
    path = os.path.join(save_dir or tempfile.mkdtemp(), "searchable.pdf")
    info = export_pdf([page, cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)], path)
    data = open(path, "rb").read()
    check("PDF gets an invisible text layer", info["engine"] == "searchable" and b"3 Tr" in data
          and info["pages"] == 2 and any(w.encode() in data for w in found),
          f"engine {info['engine']}, {info.get('text_lines', 0)} lines, {info['bytes']} bytes")
    blank = np.full((800, 600), 250, np.uint8)
    info2 = export_pdf([blank], os.path.join(os.path.dirname(path), "blank.pdf"))
    check("pages without text: plain image PDF", info2["engine"] in ("img2pdf", "pillow"), info2["engine"])


def test_clarity_and_natural(save_dir):
    print("\n[11] Blurry webcam handwriting stays legible; Natural Color keeps the colours")
    from core.auto_optimizer import apply_overrides, DEFAULT_OVERRIDES
    from core.document_detector import capture_blur_px
    page, masks = synthetic.render_page(seed=9)
    view, up = synthetic.webcam_view(synthetic.apply_lighting(page, seed=9, noise=0), 620, 1.1, 60, seed=9)
    blur = capture_blur_px(up)
    ink = (masks["ink"] | masks["pencil"]).astype(np.uint8)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))  # noqa: E731
    core = cv2.erode(ink, k(1)) > 0
    gaps = (cv2.dilate(ink, k(5)) > 0) & ~(cv2.dilate(ink, k(2)) > 0)        # gaps right next to strokes
    far = ~(cv2.dilate(ink, k(12)) > 0)
    for prof in ("pencil", "color", "natural"):
        d = optimize(view, prof, blur)
        out, _ = enhance(view, apply_overrides(d.params, DEFAULT_OVERRIDES), blur_px=blur)
        g = out if out.ndim == 2 else cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        paper = float(np.median(g[far]))
        recall = float((g[core] < paper - 60).mean())
        merged = float((g[gaps] < paper - 60).mean())
        # Natural Color: 0.85 with the AI ink net on, 0.78 with it off (the v1.6 default - on real
        # held-out photos the ink net moved pages away from the real page, see README)
        check(f"{prof}: letters stay apart (no overlapping strokes)", merged < 0.08 and recall >= (0.75 if prof == "natural" else 0.9),
              f"dark pixels in the gaps {merged:.1%} (was ~25 %), stroke recall {recall:.0%}")
        if save_dir:
            cv2.imwrite(os.path.join(save_dir, f"webcam_{prof}.png"), out)

    page, masks = synthetic.render_page(seed=8, highlighter=True)
    cream = synthetic.tint_paper(page)
    lit = synthetic.apply_lighting(cream, seed=8)
    strokes = masks["ink"] | masks["pencil"] | masks["highlight"]
    paper = ~(cv2.dilate(strokes.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    hl = cv2.erode(masks["highlight"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hl &= ~(cv2.dilate((masks["ink"] | masks["pencil"]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    nat, _ = enhance(lit, apply_overrides(optimize(lit, "natural").params, DEFAULT_OVERRIDES))
    mag, _ = enhance(lit, apply_overrides(optimize(lit, "color").params, DEFAULT_OVERRIDES))
    src_bgr, nat_bgr, mag_bgr = (np.median(x[paper], axis=0) for x in (cream, nat, mag))
    check("Natural Color keeps cream paper cream, Vivid Color whitens it",
          nat.ndim == 3 and np.abs(nat_bgr - src_bgr).max() < 20 and abs(mag_bgr[2] - mag_bgr[0]) < 8,
          f"paper BGR original {src_bgr} -> natural {nat_bgr}, vivid {mag_bgr}")
    lit_delta = grid_delta(cv2.cvtColor(lit, cv2.COLOR_BGR2GRAY), paper)
    nat_delta = grid_delta(cv2.cvtColor(nat, cv2.COLOR_BGR2GRAY), paper)
    check("Natural Color evens out the lighting", lit_delta > 60 and nat_delta < 15, f"{lit_delta:.0f} -> {nat_delta:.1f} levels")
    hue = lambda img: float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 0][hl]))  # noqa: E731
    check("Natural Color keeps the highlighter's hue", abs(hue(nat) - hue(cream)) <= 3,
          f"hue {hue(cream):.0f} -> {hue(nat):.0f}, Vivid Color {hue(mag):.0f}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "natural_input.jpg"), lit)
        cv2.imwrite(os.path.join(save_dir, "natural_color.jpg"), nat)


def test_modes_and_io():
    print("\n[8] Crop modes, deskew, EXIF orientation, auto-capture gate")
    from core.condition_checker import AutoCaptureGate, CheckReport
    from core.pipeline import estimate_skew_deg, read_image
    page, _ = synthetic.render_page(seed=41)
    scene, _ = synthetic.make_scene(page, seed=41, shadow=False)
    img = _noisy(scene, 41)
    off = process_image(img, "off", crop_mode="off")
    r = off.result.shape[1] / off.result.shape[0]
    check("crop 'off' keeps the whole frame", abs(r - img.shape[1] / img.shape[0]) < 0.01 and not off.needs_manual_crop,
          f"{off.result.shape[1]}x{off.result.shape[0]}")
    man = process_image(img, "manual", crop_mode="manual")
    check("crop 'manual' asks for corners (with auto suggestion)", man.needs_manual_crop and man.detected,
          f"suggestion via {man.detect_info.get('method')}")
    auto = process_image(img, "auto", crop_mode="auto")
    check("crop 'auto' crops without asking", auto.detected and not auto.needs_manual_crop, "")
    flat = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    M = cv2.getRotationMatrix2D((flat.shape[1] / 2, flat.shape[0] / 2), 3.0, 1.0)
    rot = cv2.warpAffine(flat, M, (flat.shape[1], flat.shape[0]), borderValue=240)
    ang = estimate_skew_deg(rot)
    check("deskew finds the text-line angle", abs(abs(ang) - 3.0) < 0.6, f"estimated {ang:.1f} deg (true 3.0)")
    from PIL import Image
    tmp = os.path.join(tempfile.mkdtemp(prefix="ss_exif_"), "sideways.jpg")
    pil = Image.fromarray(cv2.cvtColor(cv2.resize(page, (400, 566)), cv2.COLOR_BGR2RGB))
    exif = pil.getexif()
    exif[0x0112] = 6                                           # "rotate 90 CW to display"
    pil.save(tmp, exif=exif)
    loaded = read_image(tmp)
    check("EXIF orientation honoured on import", loaded is not None and loaded.shape[:2] == (400, 566),
          f"loaded {None if loaded is None else loaded.shape[:2]} (stored 566x400)")
    gate = AutoCaptureGate(0.6)

    def rep(code, ready_for=0.0, motion=0.0):
        return CheckReport(code, "", "ok", None, (1, 1), {"motion": motion}, code == "ready", ready_for)

    fired = gate.update(rep("ready", 0.7))
    gate.disarm()
    again = gate.update(rep("ready", 3.0))
    for _ in range(3):
        gate.update(rep("no_page"))
    rearmed = gate.update(rep("ready", 0.7))
    check("auto-capture does not re-fire on the same page", fired and not again and rearmed,
          f"fired={fired} same-page={again} after-change={rearmed}")


def test_ai_enhancer(save_dir):
    print("\n[9] Offline AI ink enhancer (deblur + thinner strokes)")
    from core import ink_ai
    ok = ink_ai.available()
    check("AI model bundled and loads with OpenCV DNN", ok, ink_ai.status())
    if not ok:
        return
    page, _ = synthetic.render_copybook_page(seed=91, width=1700)
    g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    ink_ai.enhance_ink(g[:300, :300])                               # warm-up
    t0 = time.perf_counter()
    out_page, info = ink_ai.enhance_ink(g)
    dt = time.perf_counter() - t0
    check("AI speed per page", dt < 4.0 and out_page.shape == g.shape,
          f"{dt:.2f}s for {g.shape[1]}x{g.shape[0]} (net {info.get('ai_scale')}x on {info.get('ai_res')})")

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
    import ink_data
    if not os.path.isdir(ink_data.FONT_DIR) or not os.listdir(ink_data.FONT_DIR):
        print("  [SKIP] quality checks need the training fonts: python tools/get_fonts.py")
        return
    sc = ink_ai.model_scale()
    x, y = ink_data.batch(np.random.default_rng(424242), 64, 64, sc)  # held-out seed, unseen handwriting
    x, y = x[:, 0], y[:, 0]                                          # y is at the model's output scale
    o = np.stack([ink_ai.run_native(xi) for xi in x])
    base = x if sc == 1 else np.stack([cv2.resize(xi, (y.shape[2], y.shape[1]), interpolation=cv2.INTER_CUBIC)
                                       for xi in x])
    base = np.clip(base, 0, 1)

    def psnr(a, b):
        return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-10))

    p_b, p_o = psnr(base, y), psnr(o, y)
    # targets here are the font-based ones (darker/thinner than the shipped model was trained
    # for), so the absolute PSNR gain is modest; legibility is checked by the metrics below
    check("AI restores unseen blurred handwriting", p_o > p_b + 0.5, f"PSNR plain upscale {p_b:.1f} -> AI {p_o:.1f} dB")

    def letters(img):
        # separate strokes / letters = connected dark components (merged letters count as one)
        counts = []
        for a in img:
            n = cv2.connectedComponentsWithStats((a < 0.5).astype(np.uint8), connectivity=8)[2]
            counts.append(int((n[1:, cv2.CC_STAT_AREA] >= 6).sum()))
        return int(np.sum(counts))

    n_t, n_b, n_o = letters(y), letters(base), letters(o)
    check("AI separates letters that blur merged", abs(n_o - n_t) < 0.5 * abs(n_b - n_t),
          f"separate strokes: target {n_t}, plain upscale {n_b}, AI {n_o}")
    t_ink = y < 0.5
    rec = float(((o < 0.7) & t_ink).sum()) / max(int(t_ink.sum()), 1)
    check("AI keeps every stroke (recall)", rec > 0.9, f"{rec:.1%} of target ink present")
    # Shipped chain: AI + default stroke weight (-1.0 px @ 2000 px page ~= -0.5 px at camera res)
    from core.auto_optimizer import DEFAULT_OVERRIDES
    from core.photometric_engine import adjust_stroke_weight
    d_native = DEFAULT_OVERRIDES["stroke"] / 10.0 * 0.5 * sc
    chain = np.stack([adjust_stroke_weight((oi * 255).astype(np.uint8), d_native) for oi in o]) / 255.0
    ratio = float((chain < 0.5).sum()) / max(int(t_ink.sum()), 1)
    rec_chain = float(((chain < 0.7) & t_ink).sum()) / max(int(t_ink.sum()), 1)
    check("AI + default thinning matches the thin target width", 0.8 <= ratio <= 1.25 and rec_chain > 0.85,
          f"dark stroke area {ratio:.2f}x target (AI alone {(o < 0.5).sum() / max(int(t_ink.sum()), 1):.2f}x), "
          f"recall {rec_chain:.1%}")
    dark_t = float(y[t_ink].mean()) if t_ink.any() else 0.0
    dark_o = float(o[t_ink].mean()) if t_ink.any() else 1.0
    dark_b = float(base[t_ink].mean()) if t_ink.any() else 1.0
    check("AI makes ink darker (more visible)", dark_o < dark_b - 0.1,
          f"mean ink level: target {dark_t:.2f}, plain upscale {dark_b:.2f}, AI {dark_o:.2f} (0 = black)")

    def edge_energy(a):
        gx = cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 0, 1)
        return float(np.sqrt(gx * gx + gy * gy).mean())

    e_b, e_o, e_t = (np.mean([edge_energy(a) for a in arr]) for arr in (base, o, y))
    check("AI sharpens edges", e_o > 1.3 * e_b, f"edge energy {e_b:.3f} -> {e_o:.3f} (target {e_t:.3f})")
    if save_dir:
        rows = [np.hstack([base[i], np.ones((y.shape[1], 4)), o[i], np.ones((y.shape[1], 4)), y[i]]) for i in range(6)]
        cv2.imwrite(os.path.join(save_dir, "ai_pairs_upscale_ai_target.png"),
                    (np.clip(np.vstack(rows), 0, 1) * 255).astype(np.uint8))


def test_natural_color_and_sr(save_dir):
    print("\n[10] Natural Color (keeps colours), measured deblurring, multi-frame super-resolution")
    from core.auto_optimizer import apply_overrides
    from core.burst_fusion import fuse_burst
    from core.document_detector import warp_document, warp_multiframe
    from core.photometric_engine import estimate_blur_sigma

    # colour fidelity on a cream page with blue ink + yellow highlighter
    page, m = synthetic.render_page(seed=61, highlighter=True, ink_bgr=(150, 62, 30))
    page = np.clip(page.astype(np.float32) * np.float32([0.86, 0.95, 1.0]), 0, 255).astype(np.uint8)   # cream paper
    lit = synthetic.apply_lighting(page, seed=61, noise=2.0)
    dec = optimize(lit, "natural")
    out, dbg = enhance(lit, apply_overrides(dec.params, None))
    # reference: the page as it would look evenly lit at the photo's own paper brightness
    lab_in = cv2.cvtColor(page, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_out = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    paper = ~cv2.dilate((m["ink"] | m["pencil"] | m["highlight"]).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    hue = lambda lab: np.degrees(np.arctan2(lab[:, 2] - 128, lab[:, 1] - 128)).mean()  # noqa: E731
    d_hue = abs(hue(lab_out[paper]) - hue(lab_in[paper]))
    check("paper keeps its own colour (not whitened)", d_hue < 8 and lab_out[paper][:, 0].mean() < 248
          and np.hypot(*(lab_out[paper][:, 1:].mean(0) - 128)) > 0.5 * np.hypot(*(lab_in[paper][:, 1:].mean(0) - 128)),
          f"paper hue shift {d_hue:.1f} deg, L {lab_out[paper][:, 0].mean():.0f}, chroma "
          f"{np.hypot(*(lab_in[paper][:, 1:].mean(0) - 128)):.1f} -> {np.hypot(*(lab_out[paper][:, 1:].mean(0) - 128)):.1f}")
    ink = cv2.erode(m["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    b_in, b_out = lab_in[ink][:, 2].mean(), lab_out[ink][:, 2].mean()
    check("blue ink stays blue", b_out < 128 - 15 and abs(b_out - b_in) < 15, f"ink b* {b_in - 128:.0f} -> {b_out - 128:.0f}")
    hl = cv2.erode(m["highlight"].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    hl &= ~cv2.dilate(m["ink"].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    hb_in, hb_out = lab_in[hl][:, 2].mean(), lab_out[hl][:, 2].mean()
    check("highlighter stays yellow", abs(hb_out - hb_in) < 12 and hb_out > 128 + 45,
          f"highlighter b* {hb_in - 128:.0f} -> {hb_out - 128:.0f}")
    pen = synthetic.apply_lighting(page, seed=62, noise=2.0)
    grid_in = grid_delta(cv2.cvtColor(pen, cv2.COLOR_BGR2GRAY), paper)
    grid_out = grid_delta(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), paper)
    check("shadows evened out (in the paper's own colour)", grid_out < 0.25 * grid_in,
          f"3x3 paper delta {grid_in:.0f} -> {grid_out:.0f} levels")

    # measured deblurring
    sharp, mk = synthetic.render_page(seed=63, width=1700)
    g = cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY)
    ink2 = cv2.dilate((mk["ink"] | mk["pencil"]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for true_s in (0.0, 2.0):
        blurred = cv2.GaussianBlur(sharp, (0, 0), true_s) if true_s else sharp.copy()
        est = estimate_blur_sigma(cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY))
        ok = est < 0.6 if true_s == 0 else 1.0 < est < 3.0
        check(f"blur measured correctly (true sigma {true_s})", ok, f"estimated {est:.2f}")
    blurred = cv2.GaussianBlur(sharp, (0, 0), 2.0)
    dn = optimize(blurred, "natural")
    off, _ = enhance(blurred, apply_overrides(dn.params, None).copy(deblur=False, ai_strength=0.0))
    on, dbg2 = enhance(blurred, apply_overrides(dn.params, None))

    def ink_psnr(im):
        x = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        k, c = np.polyfit(x[::5, ::5].ravel(), g[::5, ::5].astype(np.float32).ravel(), 1)
        x = np.clip(x * k + c, 0, 255)
        return 10 * np.log10(255.0 ** 2 / max(float(((x - g) ** 2)[ink2].mean()), 1e-6))

    p_off, p_on = ink_psnr(off), ink_psnr(on)
    check("deblur + AI recover blurred writing", p_on > p_off + 1.5,
          f"ink PSNR vs sharp original {p_off:.1f} -> {p_on:.1f} dB (blur sigma measured {dbg2.get('blur_sigma')})")

    # multi-frame SR on the page grid vs camera-resolution fusion
    gt_page, _ = synthetic.render_page(seed=64, width=1314)
    scene, quad = synthetic.make_scene(gt_page, seed=64, shadow=False, gradient=0.15)
    frames, Ms = synthetic.make_burst(cv2.GaussianBlur(scene, (0, 0), 1.0), n=18, seed=64, noise=6.0)
    fusion = fuse_burst(frames, keep=7)
    q = synthetic.transform_quad(quad, Ms[fusion.stats["reference_index"]])
    A, _ = warp_document(fusion.master, q)
    B, info = warp_multiframe(fusion.aligned, q, fusion.master.shape)

    def edge_energy(im):
        x = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)).mean())

    e_a, e_b = edge_energy(A), edge_energy(B)
    check("multi-frame SR adds detail over camera-res fusion", e_b > 1.08 * e_a and info["sr_frames"] >= 5,
          f"edge energy {e_a:.2f} -> {e_b:.2f} from {info['sr_frames']} frames")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "natural_color.jpg"), out)
        cv2.imwrite(os.path.join(save_dir, "deblur_off_on.jpg"), np.hstack([off, on]))


def test_regressions():
    print("\n[9] Regressions: render() settings snapshot, brightness")
    import threading

    from core import pdf_exporter, pipeline
    from core.auto_optimizer import apply_overrides
    page, _ = synthetic.render_page(seed=2)
    scene, _ = synthetic.make_scene(page, seed=2)
    p = process_burst(synthetic.make_burst(scene, n=18, seed=2)[0])
    # Replay the GUI interleaving deterministically: the user clicks Vivid Color, then Grayscale
    # while the optimiser search for Vivid Color (~150-250 ms) is still running.
    real_optimize, started, release = pipeline.optimize, threading.Event(), threading.Event()

    def paused_optimize(*args, **kwargs):
        started.set()
        release.wait(30)
        return real_optimize(*args, **kwargs)

    pipeline.optimize = paused_optimize
    try:
        p.profile = "color"
        t = threading.Thread(target=pipeline.render, args=(p,))
        t.start()
        replayed = started.wait(30)
        p.profile = "pencil"
        release.set()
        t.join()
    finally:
        pipeline.optimize = real_optimize
    cache = {k: v.profile for k, v in p._decisions.items()}
    pipeline.render(p)                                     # the UI re-renders (page was marked dirty)
    check("preset changed mid-optimisation: cache not mixed up",
          replayed and all(k in ("auto", v) for k, v in cache.items()) and p.decision.profile == "pencil"
          and p.result.ndim == 2, f"interleaving replayed={replayed}, cache {cache}, Grayscale selected -> "
          f"rendered {p.decision.profile}")
    fresh = not p.is_stale
    p.overrides = {**p.overrides, "stroke": 5}
    stale = p.is_stale
    pipeline.render(p)
    check("result records the settings it was rendered from", fresh and stale and not p.is_stale,
          f"fresh={fresh} after-edit-stale={stale} after-render-stale={p.is_stale}")

    lit = synthetic.apply_lighting(synthetic.render_page(seed=3)[0], seed=3)
    for prof in ("pencil", "color"):
        base = optimize(lit, prof).params
        outs = {b: enhance(lit, apply_overrides(base, {"brightness": b}))[0] for b in (-20, 0, 20)}
        mean = {b: float(o.mean()) for b, o in outs.items()}
        jpeg = all(pdf_exporter._encode(o, 82)[:2] == b"\xff\xd8" for o in outs.values())
        check(f"{prof}: brightness slider works (brighter -> lighter page), saved as JPEG",
              mean[-20] < mean[0] < mean[20] and jpeg, f"mean level {mean}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="folder for intermediate images and the PDF")
    args = ap.parse_args()
    if args.save:
        os.makedirs(args.save, exist_ok=True)
    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    test_condition_checker()
    burst_page = test_burst_pipeline(args.save)
    pencil, col, nat = test_photometric(args.save)
    test_optimizer()
    test_import_and_pdf(burst_page, [pencil, col, nat], args.save)
    test_fingers_and_detection(args.save)
    test_copybook_and_strokes(args.save)
    test_modes_and_io()
    test_ai_enhancer(args.save)
    test_natural_color_and_sr(args.save)
    test_regressions()
    test_thin_lines(args.save)
    test_clarity_and_natural(args.save)
    test_super_resolution(args.save)
    test_real_photos(args.save)
    test_searchable_pdf(args.save)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
