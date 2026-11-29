"""Measure the handwriting recogniser on the IAM test set (writers never seen in training),
through the app's own code path (core/text_recognition.recognize_line: OpenCV DNN).

    python tools/eval_text_recognizer.py --data DIR_WITH_IAM_PARQUET [--model core/models/handwriting_ctc.onnx]

Reports character and word error rates on the real scanned lines as they are, and on the same
lines made to look like a webcam crop (the training degradation, fixed seed), plus the share
of lines the app would put into the PDF text layer (confidence >= MIN_CONFIDENCE) and the
error rate on those lines only.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from core import text_recognition as TR  # noqa: E402
from train_text_recognizer import degrade, edit_distance, load_split  # noqa: E402


def score(imgs, texts):
    ce = cn = we = wn = 0
    kept_ce = kept_cn = kept = 0
    for g, ref in zip(imgs, texts):
        hyp, conf = TR.recognize_line(g)
        hyp = hyp.strip()
        e = edit_distance(hyp, ref)
        ce, cn = ce + e, cn + len(ref)
        we, wn = we + edit_distance(hyp.split(), ref.split()), wn + len(ref.split())
        if hyp and conf >= TR.MIN_CONFIDENCE:
            kept, kept_ce, kept_cn = kept + 1, kept_ce + e, kept_cn + len(ref)
    return {"cer": ce / max(cn, 1), "wer": we / max(wn, 1), "kept": kept / max(len(imgs), 1),
            "kept_cer": kept_ce / max(kept_cn, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, TR.MODEL_FILE))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    TR._net, TR._failed = cv2.dnn.readNetFromONNX(args.model), False
    imgs, texts = load_split(os.path.join(args.data, f"{args.split}.parquet"))
    if args.limit:
        imgs, texts = imgs[:args.limit], texts[:args.limit]
    rng = np.random.default_rng(7)
    webcam = [degrade(g, rng) for g in imgs]
    for name, data in (("scanned lines", imgs), ("webcam-degraded", webcam)):
        r = score(data, texts)
        print(f"IAM {args.split} ({len(imgs)} lines, unseen writers), {name}: CER {r['cer']:.1%}  WER {r['wer']:.1%}  "
              f"| text layer keeps {r['kept']:.0%} of lines, CER on those {r['kept_cer']:.1%}")


if __name__ == "__main__":
    main()
