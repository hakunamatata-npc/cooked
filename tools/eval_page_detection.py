"""Measure page-corner detection on real photos: SmartDoc 2015 Challenge 1, held-out documents.

    python tools/eval_page_detection.py --smartdoc DIR/testDataset [--every 10] [--split test] [--no-learned]

Reports the SmartDoc Jaccard index (mean, and share of frames >= 0.90) per background.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from core.document_detector import find_document_quad  # noqa: E402
import smartdoc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smartdoc", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--fast", action="store_true", help="the live-preview detector (no refinement)")
    ap.add_argument("--no-learned", action="store_true", help="edge evidence only (no page segmenter)")
    args = ap.parse_args()
    per_bg: dict[str, list] = {}
    ms = []
    for avi, gt in smartdoc.videos(args.smartdoc, args.split):
        bg = os.path.basename(os.path.dirname(avi))
        for _i, frame, quad in smartdoc.frames(avi, gt, args.every):
            t0 = time.perf_counter()
            q, _info = find_document_quad(frame, fast=args.fast, use_learned=not args.no_learned)
            ms.append((time.perf_counter() - t0) * 1000)
            per_bg.setdefault(bg, []).append(smartdoc.jaccard(quad, q))
    allj = np.concatenate([np.array(v) for v in per_bg.values()])
    for bg, v in sorted(per_bg.items()):
        v = np.array(v)
        print(f"{bg}: {len(v):4d} frames  Jaccard mean {v.mean():.3f}  >=0.90: {(v >= 0.9).mean():.0%}  missed: {(v == 0).mean():.0%}")
    print(f"ALL      : {len(allj):4d} frames  Jaccard mean {allj.mean():.3f}  >=0.90: {(allj >= 0.9).mean():.0%}  "
          f"missed: {(allj == 0).mean():.0%}  ({np.mean(ms):.0f} ms per frame)")


if __name__ == "__main__":
    main()
