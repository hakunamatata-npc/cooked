"""Train the offline handwriting enhancer and export it to ONNX (build-time only).

    python tools/train_ink_net.py [--steps 5000] [--out models/ink_enhancer.onnx]

The network is a small fully-convolutional residual CNN with dilated convolutions
(receptive field 23 px, ~27k parameters). It learns to undo webcam blur, restore stroke
contrast and make strokes slightly thinner, from synthetic pairs (tools/ink_data.py).
PyTorch is needed only here; the app runs the exported ONNX file with OpenCV's DNN
module, so the .exe stays free of PyTorch and works fully offline.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ink_data import batch, batch_stream  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


class InkNet(nn.Module):
    def __init__(self, ch: int = 24):
        super().__init__()
        dil = [1, 1, 2, 3, 2, 1]
        layers = [nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True)]
        for d in dil[1:]:
            layers += [nn.Conv2d(ch, ch, 3, padding=d, dilation=d), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(ch, 1, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return torch.clamp(x + self.body(x), 0.0, 1.0)


def weighted_l1(pred, target, inp):
    w = 1.0 + 6.0 * (target < 0.85).float() + 2.0 * (inp < 0.85).float()
    return (w * (pred - target).abs()).mean()


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patch", type=int, default=96)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "ink_enhancer.onnx"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    vrng = np.random.default_rng(12345)
    vx, vy = batch(vrng, 256, args.patch)
    vx_t, vy_t = torch.from_numpy(vx), torch.from_numpy(vy)

    net = InkNet()
    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps, pct_start=0.1)
    print(f"InkNet params={n_params}  steps={args.steps}  batch={args.batch}  patch={args.patch}  "
          f"input PSNR={psnr(vx, vy):.2f} dB")
    t0 = time.time()
    stream = batch_stream(args.seed, args.batch, args.patch, workers=max(2, (os.cpu_count() or 4) // 2))
    del rng
    for step in range(1, args.steps + 1):
        x, y = next(stream)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        pred = net(x)
        loss = weighted_l1(pred, y, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                vp = net(vx_t).numpy()
            net.train()
            print(f"step {step:5d}  loss {loss.item():.4f}  val PSNR {psnr(vp, vy):.2f} dB  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    net.eval()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    dummy = torch.ones(1, 1, 128, 128)
    torch.onnx.export(net, dummy, args.out, input_names=["input"], output_names=["output"], opset_version=13,
                      dynamic_axes={"input": {0: "n", 2: "h", 3: "w"}, "output": {0: "n", 2: "h", 3: "w"}},
                      dynamo=False)
    with torch.no_grad():
        vp = net(vx_t).numpy()
    print(f"exported {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)  "
          f"val PSNR input {psnr(vx, vy):.2f} -> output {psnr(vp, vy):.2f} dB")


if __name__ == "__main__":
    main()
