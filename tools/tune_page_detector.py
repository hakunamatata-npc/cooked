"""Tune how the page detector combines edge evidence with the learned page map, on REAL
validation frames (SmartDoc documents 004 - never used for training the segmenter, never
used for the final test).

    python tools/tune_page_detector.py --smartdoc DIR/testDataset [--model core/models/page_segmenter.onnx]

Prints the oracle (best hypothesis per frame), the edge-only choice and the best settings for
SEG_POW / SEG_FLOOR / SEG_EDGE_REF in core/document_detector.py.
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from core import document_detector as D  # noqa: E402
from core import page_segmenter as PS  # noqa: E402
import smartdoc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smartdoc", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, PS.MODEL_FILE))
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    PS._net, PS._failed = cv2.dnn.readNetFromONNX(args.model), False
    rows = []                                    # per frame: [(edge_score, page_iou, jaccard)]
    for avi, gt in smartdoc.videos(args.smartdoc, "train"):
        if not avi[:-4].endswith("004"):
            continue
        for _i, f, q in smartdoc.frames(avi, gt, args.every):
            ev = D._Evidence(f, 900, False)
            ev.set_page_map(PS.page_probability(f))
            hyps = D._region_quads(ev, False) + D._line_quads(ev, max_lines=14, max_quads=160) + D._mask_quads(ev)
            fr = []
            for _m, h in hyps:
                _sc, det = D._score(h, ev)
                if det is not None:
                    fr.append((det["edge_score"], det["page_iou"], smartdoc.jaccard(q, D.order_corners(h) / ev.scale)))
            rows.append(fr)
    print(f"{len(rows)} validation frames, {sum(map(len, rows))} hypotheses")
    print(f"oracle (best hypothesis per frame): Jaccard {np.mean([max([r[2] for r in fr], default=0) for fr in rows]):.3f}")
    print(f"edge score only: Jaccard {np.mean([max(fr, key=lambda r: r[0])[2] if fr else 0 for fr in rows]):.3f}")

    def run(p, f, r):
        # exactly D._combine, and a frame whose best score is below D.MIN_CONFIDENCE is a miss
        js = []
        for fr in rows:
            sc = [D.SEG_SCALE * x[1] ** p * (f + (1 - f) * min(1, x[0] / r)) for x in fr]
            k = int(np.argmax(sc)) if fr else -1
            js.append(fr[k][2] if fr and sc[k] >= D.MIN_CONFIDENCE else 0.0)
        return float(np.mean(js)), float(np.mean(np.array(js) >= 0.9))

    res = sorted(((run(p, f, r), p, f, r) for p, f, r in
                  itertools.product((1, 2, 4, 8), (0.0, 0.2, 0.35, 0.6, 1.0), (0.1, 0.25, 0.5))), reverse=True)
    for (m, g), p, f, r in res[:8]:
        print(f"SEG_POW {p}  SEG_FLOOR {f}  SEG_EDGE_REF {r}:  Jaccard {m:.3f}, frames >= 0.90: {g:.0%}")


if __name__ == "__main__":
    main()
