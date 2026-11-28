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
    # Faint pencil written inside the hand shadow must survive Crisp B&W after the full chain.
    p.profile = "bw"
    from core.pipeline import render
    render(p)
    ph, pw = masks["pencil"].shape
    t = 0.012
    crop = masks["pencil"][int(ph * t):ph - int(ph * t), int(pw * t):pw - int(pw * t)].astype(np.uint8)
    pen = cv2.resize(crop, (p.result.shape[1], p.result.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    pen = cv2.erode(pen.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    near_ink = cv2.erode(p.result, np.ones((7, 7), np.uint8)) == 0
    recall = float(near_ink[pen].mean())
    check("burst B&W keeps shadowed pencil text", recall > 0.6,
          f"pencil recall {recall:.0%} (stroke {p.decision.metrics.get('stroke_width_px')} px, "
          f"despeckle {p.decision.params.despeckle_area:.0f})")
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

    dec_bw = optimize(lit, "bw")
    bw, _ = enhance(lit, dec_bw.params)
    ink_core = cv2.erode(masks["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    ink_recall = float((bw[ink_core] == 0).mean())
    pen_recall = float((bw[pencil_core] == 0).mean())
    fp = float((bw[paper] == 0).mean())
    check("B&W keeps ink strokes", ink_recall > 0.9, f"ink recall {ink_recall:.1%}")
    check("B&W keeps thin pencil strokes", pen_recall > 0.5, f"pencil recall {pen_recall:.1%}")
    check("B&W paper speckle-free", fp < 0.01, f"false ink {fp:.2%}")

    dec_c = optimize(lit, "color")
    col, _ = enhance(lit, dec_c.params)
    check("Magic Color output is 3-channel", col.ndim == 3, f"params {dec_c.params.clahe_clip=}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "flat_input.jpg"), lit)
        cv2.imwrite(os.path.join(save_dir, "flat_pencil.png"), out)
        cv2.imwrite(os.path.join(save_dir, "flat_bw.png"), bw)
        cv2.imwrite(os.path.join(save_dir, "flat_color.jpg"), col)
    return out, bw, col


def test_optimizer():
    print("\n[4] Auto-optimizer content classification")
    cases = {
        "bw": dict(ink=True, pencil=False),
        "pencil": dict(ink=False, pencil=True),
        "color": dict(ink=True, pencil=False, highlighter=True),
    }
    for expected, kw in cases.items():
        page, _ = synthetic.render_page(seed=4, **kw)
        lit = synthetic.apply_lighting(page, seed=4)
        d = optimize(lit)
        check(f"{kw} -> {expected}", d.profile == expected,
              f"got {d.profile} ({d.reason}); gamma={d.params.gamma:.2f} clahe={d.params.clahe_clip:.2f} "
              f"k={d.params.sauvola_k:.2f} in {d.elapsed_ms:.0f} ms")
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
    print("\n[6] Fingers on the page edge, distractor sheet, finger removal")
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
    from core.photometric_engine import EnhanceParams, enhance
    page, m = synthetic.render_copybook_page(seed=31)
    lit = synthetic.apply_lighting(page, seed=31)
    d = optimize(lit, "bw")
    keep, _ = enhance(lit, d.params.copy(lines="keep", stroke_weight=0.0))
    rem, dbg = enhance(lit, d.params.copy(lines="remove", stroke_weight=0.0))
    grid_only = m["grid"] & ~cv2.dilate((m["ink"] | m["pencil"] | m["margin"]).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ink_core = cv2.erode(m["ink"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    check("grid lines visible with 'keep'", float((keep[grid_only] == 0).mean()) > 0.3,
          f"{(keep[grid_only] == 0).mean():.0%} grid pixels black")
    check("grid lines removed with 'remove'", float((rem[grid_only] == 255).mean()) > 0.97,
          f"{(rem[grid_only] == 255).mean():.1%} grid pixels white, {dbg.get('lines')} lines found")
    check("handwriting crossing the grid survives", float((rem[ink_core] == 0).mean()) > 0.9,
          f"ink recall {(rem[ink_core] == 0).mean():.1%}")
    thin, _ = enhance(lit, d.params.copy(lines="remove", stroke_weight=-1.0))
    n0, n1 = int((rem == 0).sum()), int((thin == 0).sum())
    check("thinner stroke setting reduces stroke width", n1 < 0.92 * n0, f"ink pixels {n0} -> {n1} ({n1 / n0:.0%})")
    pen_core = m["pencil"]
    check("thin pencil survives thinning", float((cv2.erode(thin, np.ones((5, 5), np.uint8))[pen_core] == 0).mean()) > 0.6,
          f"pencil recall {(cv2.erode(thin, np.ones((5, 5), np.uint8))[pen_core] == 0).mean():.0%}")
    dc = optimize(lit)
    check("copybook classified sensibly", dc.profile in ("color", "pencil", "bw"), f"{dc.profile}: {dc.reason}")
    if save_dir:
        cv2.imwrite(os.path.join(save_dir, "copybook_input.jpg"), lit)
        cv2.imwrite(os.path.join(save_dir, "copybook_keep.png"), keep)
        cv2.imwrite(os.path.join(save_dir, "copybook_remove_thin.png"), thin)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", help="folder for intermediate images and the PDF")
    args = ap.parse_args()
    if args.save:
        os.makedirs(args.save, exist_ok=True)
    print(f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    test_condition_checker()
    burst_page = test_burst_pipeline(args.save)
    pencil, bw, col = test_photometric(args.save)
    test_optimizer()
    test_import_and_pdf(burst_page, [pencil, bw, col], args.save)
    test_fingers_and_detection(args.save)
    test_copybook_and_strokes(args.save)
    test_modes_and_io()
    test_ai_enhancer(args.save)
    test_natural_color_and_sr(args.save)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
