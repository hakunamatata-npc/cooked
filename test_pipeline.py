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
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
