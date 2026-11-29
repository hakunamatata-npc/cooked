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
from core.document_detector import warp_document  # noqa: E402
from core.pdf_exporter import build_filename, export_pdf  # noqa: E402
from core.photometric_engine import EnhanceParams, enhance  # noqa: E402
from core.pipeline import process_burst, process_image  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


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
    check("per-page processing time", total < 4.0, f"{total:.2f}s (target < 2 s on a school laptop) {p.timings}")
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
    out_dir = save_dir or tempfile.mkdtemp(prefix="schoolscanner_")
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
    white = float((res[fm] > 200).mean()) if fm.any() else 1.0
    check("fingers holding the page are left in the scan", fm.any() and white < 0.5,
          f"only {white:.0%} of finger pixels paper-white")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "fingers_input.jpg"), img)
        cv2.imwrite(os.path.join(save_dir, "fingers_result.png"), res)


def test_copybook_and_strokes(save_dir):
    print("\n[7] Copybook grid lines, stroke weight")
    from core.photometric_engine import EnhanceParams, enhance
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
    print("\n[12] Resolution enhancer: trained 2x super-resolution network")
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
    check("network beats cubic interpolation", psnr(net) > psnr(cub) + 3.0,
          f"PSNR {psnr(net):.2f} dB vs cubic {psnr(cub):.2f} dB")
    check("stroke edges sharper than cubic", edge(net) > 1.5 * edge(cub),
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
        check(f"{prof}: letters stay apart (no overlapping strokes)", merged < 0.08 and recall >= (0.8 if prof == "natural" else 0.9),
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
    test_regressions()
    test_thin_lines(args.save)
    test_clarity_and_natural(args.save)
    test_super_resolution(args.save)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
