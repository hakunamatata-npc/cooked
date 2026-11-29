"""Measure the resolution enhancer on REAL held-out camera pairs, through the app's own code
path (core/super_resolution.upscale: OpenCV DNN, strips, bright-halo ceiling).

    python tools/eval_super_resolution.py --pairs pairs_test.npz [--model core/models/page_sr_x2.onnx]

Pairs come from tools/real_sr_pairs.py (input: a real far view; target: the fused, aligned
closer real views at 2x). Reports mean PSNR of cubic interpolation and of the enhancer, and
the number of pages on which the enhancer beats cubic.

With ``--ink`` it also measures the AI ink enhancer (models/ink_enhancer.onnx) on the same
pages, the way the photometric engine uses it: on the illumination-normalised page
(reflectance, paper = 255) after the 2x enlargement, at full strength and at Natural Color's
share. Compared in reflectance against the target's reflectance.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import super_resolution as sr  # noqa: E402


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * math.log10(255.0 ** 2 / max(mse, 1e-10))


def load_pairs(path: str):
    z = np.load(path)
    return [(z[f"lr{k}"], z[f"hr{k}"]) for k in range(int(z["n"]))]


def evaluate(pairs, model: str | None = None):
    """[(psnr cubic, psnr enhancer)] per page, enhancer run exactly as in the app."""
    if model:
        sr._net, sr._load_failed = cv2.dnn.readNetFromONNX(model), False
    out = []
    for lr, hr in pairs:
        cub = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
        big, info = sr.upscale(lr, (hr.shape[1], hr.shape[0]))
        if info["method"] != "network x2":
            raise RuntimeError("enhancer model not loaded")
        out.append((psnr(cub, hr), psnr(big, hr)))
    return out


def evaluate_ink(pairs):
    """Reflectance PSNR per page: [cubic, enhancer, enhancer + ink net 100 %, enhancer + ink net
    at Natural Color's share]."""
    from core import ink_ai
    from core.photometric_engine import NATURAL_AI_SHARE, divide_illumination, estimate_illumination
    if not ink_ai.available():
        raise RuntimeError("ink enhancer not loaded")

    def refl(img):
        return divide_illumination(img, estimate_illumination(img)).astype(np.uint8)

    out = []
    for lr, hr in pairs:
        size = (hr.shape[1], hr.shape[0])
        ref = refl(hr)
        cub = refl(cv2.resize(lr, size, interpolation=cv2.INTER_CUBIC))
        net = refl(sr.upscale(lr, size)[0])
        row = [psnr(cub, ref), psnr(net, ref)]
        for strength in (1.0, NATURAL_AI_SHARE):
            row.append(psnr(ink_ai.enhance_ink(net, strength)[0], ref))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, sr.MODEL_FILE))
    ap.add_argument("--ink", action="store_true", help="also measure the AI ink enhancer")
    args = ap.parse_args()
    pairs = load_pairs(args.pairs)
    res = np.array(evaluate(pairs, args.model))
    wins = int((res[:, 1] > res[:, 0]).sum())
    print(f"{len(res)} real pages: cubic {res[:, 0].mean():.2f} dB, enhancer {res[:, 1].mean():.2f} dB "
          f"({res[:, 1].mean() - res[:, 0].mean():+.2f}), enhancer better on {wins}/{len(res)} pages")
    if args.ink:
        r = np.array(evaluate_ink(pairs))
        print(f"reflectance PSNR: cubic {r[:, 0].mean():.2f} dB, enhancer {r[:, 1].mean():.2f} dB, "
              f"enhancer + ink net 100 % {r[:, 2].mean():.2f} dB (better on {int((r[:, 2] > r[:, 1]).sum())}/{len(r)}), "
              f"+ ink net Natural Color share {r[:, 3].mean():.2f} dB (better on {int((r[:, 3] > r[:, 1]).sum())}/{len(r)})")


if __name__ == "__main__":
    main()
