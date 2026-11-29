"""Train SchoolScanner's handwriting recogniser on REAL handwriting and export it to ONNX.

Data: the IAM handwriting database, line level (657 writers, real pen-on-paper forms,
scanned), as published at https://huggingface.co/datasets/Teklia/IAM-line. Only real
handwriting is used. To make it behave like a laptop webcam picture, each real line is
degraded on the fly (slant, stroke weight, blur, down/up-sampling, noise, JPEG, uneven
light) - the writing itself is always a real person's.

IAM terms: free for non-commercial research and teaching use; cite U. Marti and H. Bunke,
"The IAM-database: an English sentence database for offline handwriting recognition",
IJDAR 5 (2002) 39-46.

Model (fully convolutional, CTC; ~0.9M weights; ONNX graph of Conv/Relu/MaxPool/Add only, so
OpenCV's DNN module runs it - no extra runtime):

    input 1 x 40 x W (ink = 1, paper = 0)
    conv3x3 32, pool 2x2 | conv3x3 64, pool 2x2 | conv3x3 96, conv3x3 96, pool 2x1
    | conv3x3 128, conv3x3 128, pool 2x1 | conv 2x1 192 (height -> 1)
    | 3 x residual conv 1x5 192 (dilation 1, 2, 4) | conv1x1 -> 80 classes (0 = CTC blank)
    output 1 x 80 x 1 x W/4 (one column of class scores per 4 input pixels)

    uv pip install -r requirements-train.txt pyarrow
    python tools/train_text_recognizer.py --data DIR_WITH_IAM_PARQUET --out core/models/handwriting_ctc.onnx
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import threading
import time

import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.text_recognition import CHARSET, HEIGHT, MAX_W, normalise_line  # noqa: E402  (shared with the app)

BUCKETS = (256, 384, 512, 640, 768, 896, 1024)
NUM_CLASSES = len(CHARSET) + 1                     # + CTC blank (index 0)
BN_EPS = 1e-5

# (name, kind, kh, kw, cin, cout, dilation_w, pool_after)
LAYERS = [
    ("c1", "conv", 3, 3, 1, 32, 1, (2, 2)),
    ("c2", "conv", 3, 3, 32, 64, 1, (2, 2)),
    ("c3", "conv", 3, 3, 64, 96, 1, None),
    ("c4", "conv", 3, 3, 96, 96, 1, (2, 1)),
    ("c5", "conv", 3, 3, 96, 128, 1, None),
    ("c6", "conv", 3, 3, 128, 128, 1, (2, 1)),
    ("c7", "collapse", 2, 1, 128, 192, 1, None),
    ("t1", "res", 1, 5, 192, 192, 1, None),
    ("t2", "res", 1, 5, 192, 192, 2, None),
    ("t3", "res", 1, 5, 192, 192, 4, None),
]


# --------------------------------------------------------------------------- data
def text_to_labels(text: str) -> list[int]:
    return [CHARSET.index(c) + 1 for c in text if c in CHARSET]


def load_split(path: str, height: int = 64):
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    imgs, texts = [], []
    for row in t.to_pylist():
        g = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        g = cv2.resize(g, (max(8, int(round(w * height / h))), height), interpolation=cv2.INTER_AREA)
        imgs.append(g)
        texts.append(row["text"])
    return imgs, texts


def degrade(g: np.ndarray, rng) -> np.ndarray:
    """A real handwritten line, made to look like a laptop-webcam crop of it."""
    h, w = g.shape
    g = g.astype(np.float32)
    # slant, width and slight rotation
    shear = rng.uniform(-0.35, 0.35)
    sx = rng.uniform(0.8, 1.15)
    ang = math.radians(rng.uniform(-1.5, 1.5))
    M = np.array([[sx * math.cos(ang), shear - math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0]], np.float32)
    nw = int(w * sx + abs(shear) * h) + 4
    M[0, 2] = -min(0.0, shear * h) + 2
    g = cv2.warpAffine(g, M, (nw, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # stroke weight
    r = rng.random()
    if r < 0.25:
        g = cv2.erode(g, np.ones((2, 2), np.uint8))          # bolder ink
    elif r < 0.45:
        g = cv2.dilate(g, np.ones((2, 2), np.uint8))         # thinner ink
    # contrast / paper tone / uneven light
    paper = rng.uniform(150, 255)
    ink = rng.uniform(0, min(120, paper - 40))
    g = ink + (g / 255.0) * (paper - ink)
    grad = np.linspace(rng.uniform(-25, 0), rng.uniform(0, 25), g.shape[1], dtype=np.float32)[None, :]
    g = g + grad
    # camera: blur, resolution loss, noise, JPEG
    if rng.random() < 0.8:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.3, 1.6))
    if rng.random() < 0.6:
        f = rng.uniform(1.2, 2.6)
        small = cv2.resize(g, (max(8, int(g.shape[1] / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
        g = cv2.resize(small, (g.shape[1], h), interpolation=cv2.INTER_LINEAR)
    g = g + rng.normal(0, rng.uniform(0, 7), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        _, enc = cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 95))])
        g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    # loose crop: a bit of paper (or a neighbouring line's edge) above and below
    pad_t, pad_b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
    g = cv2.copyMakeBorder(g, pad_t, pad_b, int(rng.integers(0, 12)), int(rng.integers(0, 12)),
                           cv2.BORDER_REPLICATE)
    return g


class Batches:
    """Background threads that degrade, normalise and bucket real lines into batches."""

    def __init__(self, imgs, labels, batch, seed, workers=2, augment=True):
        self.imgs, self.labels, self.batch, self.augment = imgs, labels, batch, augment
        self.q: queue.Queue = queue.Queue(maxsize=12)
        self.widths = np.array([min(MAX_W, int(i.shape[1] * HEIGHT / i.shape[0])) for i in imgs])
        self.bucket_of = np.searchsorted(BUCKETS, np.minimum(self.widths, MAX_W))
        for k in range(workers):
            threading.Thread(target=self._run, args=(seed + k,), daemon=True).start()

    def _run(self, seed):
        rng = np.random.default_rng(seed)
        probs = np.bincount(self.bucket_of, minlength=len(BUCKETS)).astype(np.float64)
        probs /= probs.sum()
        while True:
            b = int(rng.choice(len(BUCKETS), p=probs))
            idx = rng.choice(np.flatnonzero(self.bucket_of == b), self.batch)
            W = BUCKETS[b]
            x = np.zeros((self.batch, HEIGHT, W, 1), np.float32)
            t_len = np.zeros(self.batch, np.int32)
            lab = np.zeros((self.batch, 96), np.int32)
            lab_len = np.zeros(self.batch, np.int32)
            for j, i in enumerate(idx):
                g = degrade(self.imgs[i], rng) if self.augment else self.imgs[i]
                line = normalise_line(g)[:, :W]
                x[j, :, :line.shape[1], 0] = line
                t_len[j] = max(1, line.shape[1] // 4)
                lb = self.labels[i][:96]
                lab[j, :len(lb)] = lb
                lab_len[j] = len(lb)
            self.q.put((x, t_len, lab, lab_len))

    def next(self):
        return self.q.get()


# --------------------------------------------------------------------------- model
def init_params(seed: int):
    rng = np.random.default_rng(seed)
    params, state = {}, {}
    for name, kind, kh, kw, cin, cout, _d, _p in LAYERS:
        std = math.sqrt(2.0 / (kh * kw * cin)) * (0.5 if kind == "res" else 1.0)
        params[name] = {"w": rng.normal(0, std, (kh, kw, cin, cout)).astype(np.float32),
                        "g": np.ones(cout, np.float32), "b": np.zeros(cout, np.float32)}
        state[name] = {"m": np.zeros(cout, np.float32), "v": np.ones(cout, np.float32)}
    params["out"] = {"w": rng.normal(0, math.sqrt(1.0 / 192), (1, 1, 192, NUM_CLASSES)).astype(np.float32),
                     "b": np.zeros(NUM_CLASSES, np.float32)}
    return params, state


def forward(params, state, x, train: bool):
    """x: (N, HEIGHT, W, 1). Returns logits (N, W/4, C) and the updated BN statistics."""
    import jax
    import jax.numpy as jnp
    new_state = {}
    for name, kind, kh, kw, _ci, _co, dil, pool in LAYERS:
        p = params[name]
        pad = "VALID" if kind == "collapse" else [(kh // 2, kh // 2), (dil * (kw // 2), dil * (kw // 2))]
        y = jax.lax.conv_general_dilated(x, p["w"], (1, 1), pad, rhs_dilation=(1, dil),
                                         dimension_numbers=("NHWC", "HWIO", "NHWC"))
        if train:
            m = y.mean(axis=(0, 1, 2))
            v = y.var(axis=(0, 1, 2))
            new_state[name] = {"m": 0.95 * state[name]["m"] + 0.05 * jax.lax.stop_gradient(m),
                               "v": 0.95 * state[name]["v"] + 0.05 * jax.lax.stop_gradient(v)}
        else:
            m, v = state[name]["m"], state[name]["v"]
            new_state[name] = state[name]
        y = (y - m) / jnp.sqrt(v + BN_EPS) * p["g"] + p["b"]
        y = jnp.maximum(y, 0.0)
        x = x + y if kind == "res" else y
        if pool is not None:
            x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, pool[0], pool[1], 1),
                                      (1, pool[0], pool[1], 1), "VALID")
    p = params["out"]
    logits = jax.lax.conv_general_dilated(x, p["w"], (1, 1), "VALID",
                                          dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["b"]
    return logits[:, 0], new_state                     # (N, T, C)


def greedy_decode(logits_tc: np.ndarray) -> str:
    best = logits_tc.argmax(axis=-1)
    out, prev = [], 0
    for k in best:
        if k != prev and k != 0:
            out.append(CHARSET[k - 1])
        prev = k
    return "".join(out)


def edit_distance(a, b) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)]


def evaluate(params, state, imgs, texts, limit=None):
    """Character and word error rates (greedy decoding, eval-mode statistics)."""
    import jax
    fwd = jax.jit(lambda p, s, x: forward(p, s, x, False)[0])
    ce = cn = we = wn = 0
    n = len(imgs) if limit is None else min(limit, len(imgs))
    for i in range(n):
        line = normalise_line(imgs[i])
        W = int(BUCKETS[min(len(BUCKETS) - 1, np.searchsorted(BUCKETS, line.shape[1]))])
        x = np.zeros((1, HEIGHT, W, 1), np.float32)
        x[0, :, :line.shape[1], 0] = line[:, :W]
        lg = np.asarray(fwd(params, state, x))[0][: max(1, line.shape[1] // 4)]
        hyp, ref = greedy_decode(lg), texts[i]
        ce += edit_distance(hyp, ref)
        cn += len(ref)
        we += edit_distance(hyp.split(), ref.split())
        wn += len(ref.split())
    return ce / max(cn, 1), we / max(wn, 1)


# --------------------------------------------------------------------------- export
def export_onnx(params, state, path: str):
    """Fold batch-norm into the convolutions; graph of Conv/Relu/MaxPool/Add, NCHW,
    input (1,1,40,W) -> output (1,80,1,W/4) class scores."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, inits = [], []
    cur = "input"
    for name, kind, kh, kw, _ci, _co, dil, pool in LAYERS:
        p, s = params[name], state[name]
        scale = np.asarray(p["g"]) / np.sqrt(np.asarray(s["v"]) + BN_EPS)
        w = np.asarray(p["w"]) * scale[None, None, None, :]
        b = np.asarray(p["b"]) - np.asarray(s["m"]) * scale
        inits += [numpy_helper.from_array(np.ascontiguousarray(w.transpose(3, 2, 0, 1)).astype(np.float32), f"{name}_w"),
                  numpy_helper.from_array(b.astype(np.float32), f"{name}_b")]
        pads = [0, 0, 0, 0] if kind == "collapse" else [kh // 2, dil * (kw // 2), kh // 2, dil * (kw // 2)]
        nodes.append(helper.make_node("Conv", [cur, f"{name}_w", f"{name}_b"], [f"{name}_conv"],
                                      kernel_shape=[kh, kw], pads=pads, strides=[1, 1], dilations=[1, dil]))
        nodes.append(helper.make_node("Relu", [f"{name}_conv"], [f"{name}_relu"]))
        out = f"{name}_relu"
        if kind == "res":
            nodes.append(helper.make_node("Add", [cur, out], [f"{name}_sum"]))
            out = f"{name}_sum"
        if pool is not None:
            nodes.append(helper.make_node("MaxPool", [out], [f"{name}_pool"], kernel_shape=list(pool),
                                          strides=list(pool)))
            out = f"{name}_pool"
        cur = out
    p = params["out"]
    inits += [numpy_helper.from_array(np.ascontiguousarray(np.asarray(p["w"]).transpose(3, 2, 0, 1)), "out_w"),
              numpy_helper.from_array(np.asarray(p["b"]), "out_b")]
    nodes.append(helper.make_node("Conv", [cur, "out_w", "out_b"], ["scores"], kernel_shape=[1, 1]))
    graph = helper.make_graph(nodes, "handwriting_ctc",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, HEIGHT, "W"])],
                              [helper.make_tensor_value_info("scores", TensorProto.FLOAT, [1, NUM_CLASSES, 1, "T"])],
                              inits)
    model = helper.make_model(graph, producer_name="SchoolScanner", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model.doc_string = ("SchoolScanner handwriting recogniser (CTC). Trained on the IAM handwriting database "
                        "(real handwriting, non-commercial research/teaching use). Charset: " + CHARSET)
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    onnx.save(model, path)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with IAM-line train/validation/test .parquet")
    ap.add_argument("--out", default=os.path.join("core", "models", "handwriting_ctc.onnx"))
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-every", type=int, default=1500)
    ap.add_argument("--quick", action="store_true", help="smoke test: evaluate on 40 lines only")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    tr_imgs, tr_txt = load_split(os.path.join(args.data, "train.parquet"))
    va_imgs, va_txt = load_split(os.path.join(args.data, "validation.parquet"))
    print(f"real handwriting lines: {len(tr_imgs)} train, {len(va_imgs)} validation ({time.time() - t0:.0f} s)", flush=True)
    labels = [text_to_labels(t) for t in tr_txt]
    batches = Batches(tr_imgs, labels, args.batch, args.seed, workers=2)

    params, state = init_params(args.seed)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    state = jax.tree_util.tree_map(jnp.asarray, state)
    warm = min(400, args.steps // 4)
    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, warm, args.steps, args.lr * 0.02)
    opt = optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def loss_fn(p, s, x, t_len, lab, lab_len):
        logits, new_s = forward(p, s, x, True)
        T = logits.shape[1]
        logit_pad = (jnp.arange(T)[None, :] >= t_len[:, None]).astype(jnp.float32)
        lab_pad = (jnp.arange(lab.shape[1])[None, :] >= lab_len[:, None]).astype(jnp.float32)
        loss = optax.ctc_loss(logits, logit_pad, lab, lab_pad, blank_id=0)
        return jnp.mean(loss / jnp.maximum(lab_len, 1)), new_s

    @jax.jit
    def step(p, s, o, x, t_len, lab, lab_len):
        (loss, new_s), g = jax.value_and_grad(loss_fn, has_aux=True)(p, s, x, t_len, lab, lab_len)
        upd, o = opt.update(g, o, p)
        return optax.apply_updates(p, upd), new_s, o, loss

    best = (9.9, None)
    run = 0.0
    for i in range(1, args.steps + 1):
        x, t_len, lab, lab_len = batches.next()
        params, state, opt_state, loss = step(params, state, opt_state, x, t_len, lab, lab_len)
        run = 0.98 * run + 0.02 * float(loss) if i > 1 else float(loss)
        if i % 100 == 0:
            print(f"step {i:6d}  loss {run:.4f}  {time.time() - t0:6.0f} s", flush=True)
        if i % args.eval_every == 0 or i == args.steps:
            lim = 40 if args.quick else (None if i == args.steps else 300)
            cer, wer = evaluate(params, state, va_imgs, va_txt, limit=lim)
            print(f"  validation CER {cer:.1%}  WER {wer:.1%}", flush=True)
            if cer < best[0]:
                best = (cer, (jax.tree_util.tree_map(np.asarray, params), jax.tree_util.tree_map(np.asarray, state)))
    params, state = best[1]
    export_onnx(params, state, args.out)
    te_imgs, te_txt = load_split(os.path.join(args.data, "test.parquet"))
    cer, wer = evaluate(params, state, te_imgs, te_txt, limit=40 if args.quick else None)
    print(f"test (unseen writers): CER {cer:.1%}  WER {wer:.1%}", flush=True)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
