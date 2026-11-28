"""Train the offline handwriting enhancer and export it to ONNX (build-time only).

    python tools/get_fonts.py                          # open-source handwriting fonts (once)
    python tools/train_ink_net.py [--steps 6000] [--out models/ink_enhancer.onnx]

Model "InkSR": a small 2x super-resolution U-Net. It takes the illumination-normalised page at
camera resolution and returns it at twice the resolution with crisp, dark, slightly thin and
separated strokes:

    full-res branch : conv 1->24, conv 24->24
    half-res branch : stride-2 conv 24->48, 4 x conv 48->48 (dilation 1,2,3,1)  -> receptive field ~45 px
    merge           : transposed conv 48->24 (x2) + skip, 2 x conv 24->24
    output          : conv 24->4 + pixel shuffle (x2) + nearest-upsampled input (residual), clamp 0..1

Loss: ink-weighted L1 + L1 on image gradients (edge sharpness). PyTorch is only needed here;
the app runs the exported ONNX file with OpenCV's DNN module.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ink_data import batch, batch_stream  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


class InkNet(nn.Module):
    """1x model (shipped since v1.2): dilated residual CNN, receptive field 23 px."""

    scale = 1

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


class InkSR(nn.Module):
    scale = 2

    def __init__(self, c: int = 24, c2: int = 48):
        super().__init__()
        act = nn.ReLU(inplace=True)
        self.head = nn.Sequential(nn.Conv2d(1, c, 3, padding=1), act, nn.Conv2d(c, c, 3, padding=1), act)
        down = [nn.Conv2d(c, c2, 3, stride=2, padding=1), act]
        for d in (1, 2, 3, 1):
            down += [nn.Conv2d(c2, c2, 3, padding=d, dilation=d), act]
        self.down = nn.Sequential(*down)
        self.up = nn.ConvTranspose2d(c2, c, 2, stride=2)
        self.fuse = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), act, nn.Conv2d(c, c, 3, padding=1), act)
        self.tail = nn.Conv2d(c, 4, 3, padding=1)
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x):
        a = self.head(x)
        b = self.up(self.down(a))
        y = self.shuffle(self.tail(self.fuse(a + b)))
        return torch.clamp(F.interpolate(x, scale_factor=2, mode="nearest") + y, 0.0, 1.0)


def grad_l1(p, t):
    return ((p[..., :, 1:] - p[..., :, :-1]) - (t[..., :, 1:] - t[..., :, :-1])).abs().mean() + \
           ((p[..., 1:, :] - p[..., :-1, :]) - (t[..., 1:, :] - t[..., :-1, :])).abs().mean()


def loss_fn(pred, target, inp):
    up = inp if pred.shape[-1] == inp.shape[-1] else F.interpolate(inp, size=pred.shape[-2:], mode="nearest")
    w = 1.0 + 6.0 * (target < 0.85).float() + 2.0 * (up < 0.85).float()
    return (w * (pred - target).abs()).mean() + 2.0 * grad_l1(pred, target)


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--patch", type=int, default=48)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "ink_enhancer.onnx"))
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--arch", choices=("net", "sr"), default="net",
                    help="net = 1x InkNet (shipped); sr = experimental 2x InkSR")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    net = InkNet() if args.arch == "net" else InkSR()
    sc = net.scale
    vx, vy = batch(np.random.default_rng(12345), 192, args.patch, sc)
    vx_t = torch.from_numpy(vx)
    bicubic = vx if sc == 1 else F.interpolate(vx_t, scale_factor=sc, mode="bicubic", align_corners=False).clamp(0, 1).numpy()

    n_params = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps, pct_start=0.08)
    print(f"{type(net).__name__} params={n_params}  steps={args.steps}  batch={args.batch}  patch={args.patch}  "
          f"scale={sc}  baseline PSNR={psnr(bicubic, vy):.2f} dB", flush=True)
    t0 = time.time()
    stream = batch_stream(args.seed, args.batch, args.patch, workers=max(2, (os.cpu_count() or 4) // 2), scale=sc)
    for step in range(1, args.steps + 1):
        x, y = next(stream)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        loss = loss_fn(net(x), y, x)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 or step == args.steps:
            net.eval()
            with torch.no_grad():
                vp = net(vx_t).numpy()
            net.train()
            print(f"step {step:5d}  loss {loss.item():.4f}  val PSNR {psnr(vp, vy):.2f} dB  ({time.time() - t0:.0f}s)",
                  flush=True)
    net.eval()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.onnx.export(net, torch.ones(1, 1, 64, 64), args.out, input_names=["input"], output_names=["output"],
                      opset_version=13, dynamic_axes={"input": {0: "n", 2: "h", 3: "w"},
                                                      "output": {0: "n", 2: "h", 3: "w"}}, dynamo=False)
    with torch.no_grad():
        vp = net(vx_t).numpy()
    print(f"exported {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB)  val PSNR baseline {psnr(bicubic, vy):.2f}"
          f" -> {type(net).__name__} {psnr(vp, vy):.2f} dB", flush=True)


if __name__ == "__main__":
    main()
