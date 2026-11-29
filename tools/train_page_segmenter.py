"""Train SchoolScanner's page segmenter on REAL photos and export it to ONNX.

The network marks, for every pixel of a small copy of the camera frame, how likely it is to
belong to the page. The page detector (core/document_detector.py) turns that map into
corner hypotheses and uses it to verify the classical (edge-based) hypotheses, so the page is
found on light desks and cluttered tables where "the paper is the bright, clean thing"
does not hold.

Data: SmartDoc 2015 Challenge 1 (real smartphone videos of documents on five desks, corners
annotated on every frame; CC BY 4.0, https://doi.org/10.5281/zenodo.1230217). Documents
001-003 train, 004 validates (and tunes the detector), 005 is never seen (final test).
Only real frames are used; augmentation changes framing, colour and camera quality.

Model: small U-Net (encoder 12-24-32-48-64 channels with dilated context at 1/8 and 1/16,
decoder with skip connections), batch-norm folded at export. ONNX graph of Conv, Relu,
MaxPool, Resize (nearest), Concat, Sigmoid - run by OpenCV's DNN module.

    python tools/train_page_segmenter.py --smartdoc DIR/testDataset --out core/models/page_segmenter.onnx
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smartdoc  # noqa: E402

SIZES = ((256, 144), (256, 192), (240, 176), (256, 160))   # (w, h), multiples of 16
STORE = (320, 180)
BN_EPS = 1e-5

# name, cin, cout, dilation
ENC = [
    [("e1a", 3, 12, 1), ("e1b", 12, 12, 1)],
    [("e2a", 12, 24, 1), ("e2b", 24, 24, 1)],
    [("e3a", 24, 32, 1), ("e3b", 32, 32, 1)],
    [("e4a", 32, 48, 1), ("e4b", 48, 48, 2), ("e4c", 48, 48, 4)],
    [("e5a", 48, 64, 1), ("e5b", 64, 64, 2)],
]
DEC = [("d4", 64 + 48, 48), ("d3", 48 + 32, 32), ("d2", 32 + 24, 24), ("d1", 24 + 12, 16)]


def load_frames(root, docs, every, size=STORE):
    imgs, quads = [], []
    for avi, gt in smartdoc.videos(root, "train"):
        doc = os.path.basename(avi)[:-4][-3:]
        if doc not in docs:
            continue
        for _i, f, q in smartdoc.frames(avi, gt, every):
            sx, sy = size[0] / f.shape[1], size[1] / f.shape[0]
            imgs.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA))
            quads.append(q * np.float32([sx, sy]))
    return imgs, quads


def augment(img, quad, rng, out_size):
    """Real frame -> new framing / colour / camera quality; returns (image, mask)."""
    h, w = img.shape[:2]
    # random zoom / shift (the page may run off the frame), small rotation, flips
    s = rng.uniform(1.0, 1.6)
    ang = rng.uniform(-12, 12)
    cx, cy = w / 2 + rng.uniform(-0.2, 0.2) * w, h / 2 + rng.uniform(-0.2, 0.2) * h
    M = cv2.getRotationMatrix2D((cx, cy), ang, s)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy
    ow, oh = out_size
    S = np.diag([ow / w, oh / h, 1.0])
    A = S @ np.vstack([M, [0, 0, 1]])
    im = cv2.warpAffine(img, A[:2], (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    q = cv2.transform(quad.reshape(-1, 1, 2), A[:2]).reshape(-1, 2)
    mask = np.zeros((oh, ow), np.uint8)
    cv2.fillConvexPoly(mask, np.round(q * 8).astype(np.int32), 1, cv2.LINE_8, 3)
    if rng.random() < 0.5:
        im, mask = im[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.3:
        im, mask = im[::-1], mask[::-1]
    im = im.astype(np.float32)
    # colour: white balance, brightness, contrast, saturation
    im *= rng.uniform(0.85, 1.15, 3)[None, None, :]
    im = (im - im.mean()) * rng.uniform(0.7, 1.3) + im.mean() * rng.uniform(0.75, 1.2)
    g = im.mean(axis=2, keepdims=True)
    im = g + (im - g) * rng.uniform(0.5, 1.5)
    # light gradient (a lamp on one side)
    yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    d = rng.normal(0, 1, 2)
    im += (((xx - ow / 2) * d[0] + (yy - oh / 2) * d[1]) / max(ow, oh) * rng.uniform(0, 50))[..., None]
    if rng.random() < 0.5:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.3, 1.5))
    im += rng.normal(0, rng.uniform(0, 6), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        _, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])
        im = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(im), np.ascontiguousarray(mask)


def to_input(bgr_u8: np.ndarray) -> np.ndarray:
    """Shared with core/page_segmenter.py."""
    return bgr_u8.astype(np.float32) / 255.0 - 0.5


class Batches:
    def __init__(self, imgs, quads, batch, seed, workers=2):
        self.imgs, self.quads, self.batch = imgs, quads, batch
        self.q: queue.Queue = queue.Queue(maxsize=10)
        for k in range(workers):
            threading.Thread(target=self._run, args=(seed + k,), daemon=True).start()

    def _run(self, seed):
        rng = np.random.default_rng(seed)
        while True:
            size = SIZES[int(rng.integers(len(SIZES)))]
            xs, ms = [], []
            for i in rng.integers(0, len(self.imgs), self.batch):
                im, m = augment(self.imgs[i], self.quads[i], rng, size)
                xs.append(to_input(im))
                ms.append(m.astype(np.float32))
            self.q.put((np.stack(xs), np.stack(ms)[..., None]))

    def next(self):
        return self.q.get()


# --------------------------------------------------------------------------- model
def _conv_params(rng, k, cin, cout):
    return {"w": rng.normal(0, math.sqrt(2.0 / (k * k * cin)), (k, k, cin, cout)).astype(np.float32),
            "g": np.ones(cout, np.float32), "b": np.zeros(cout, np.float32)}


def init_params(seed):
    rng = np.random.default_rng(seed)
    params, state = {}, {}
    for stage in ENC:
        for name, cin, cout, _d in stage:
            params[name] = _conv_params(rng, 3, cin, cout)
            state[name] = {"m": np.zeros(cout, np.float32), "v": np.ones(cout, np.float32)}
    for name, cin, cout in DEC:
        params[name] = _conv_params(rng, 3, cin, cout)
        state[name] = {"m": np.zeros(cout, np.float32), "v": np.ones(cout, np.float32)}
    params["head"] = {"w": rng.normal(0, 0.05, (1, 1, 16, 1)).astype(np.float32), "b": np.zeros(1, np.float32)}
    return params, state


def forward(params, state, x, train):
    import jax
    import jax.numpy as jnp
    new_state = {}

    def cbr(name, x, dil=1):
        p = params[name]
        y = jax.lax.conv_general_dilated(x, p["w"], (1, 1), [(dil, dil), (dil, dil)], rhs_dilation=(dil, dil),
                                         dimension_numbers=("NHWC", "HWIO", "NHWC"))
        if train:
            m, v = y.mean(axis=(0, 1, 2)), y.var(axis=(0, 1, 2))
            new_state[name] = {"m": 0.95 * state[name]["m"] + 0.05 * jax.lax.stop_gradient(m),
                               "v": 0.95 * state[name]["v"] + 0.05 * jax.lax.stop_gradient(v)}
        else:
            m, v = state[name]["m"], state[name]["v"]
            new_state[name] = state[name]
        return jnp.maximum((y - m) / jnp.sqrt(v + BN_EPS) * p["g"] + p["b"], 0.0)

    def pool(x):
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")

    def up(x):
        return jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)

    skips = []
    for si, stage in enumerate(ENC):
        if si:
            x = pool(x)
        for name, _ci, _co, d in stage:
            x = cbr(name, x, d)
        skips.append(x)
    for (name, _ci, _co), skip in zip(DEC, reversed(skips[:-1])):
        x = cbr(name, jnp.concatenate([up(x), skip], axis=-1))
    p = params["head"]
    logit = jax.lax.conv_general_dilated(x, p["w"], (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p["b"]
    return logit, new_state


def export_onnx(params, state, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, inits = [], []

    def conv(name, x, dil=1):
        p, s = params[name], state[name]
        sc = np.asarray(p["g"]) / np.sqrt(np.asarray(s["v"]) + BN_EPS)
        w = (np.asarray(p["w"]) * sc).transpose(3, 2, 0, 1)
        b = np.asarray(p["b"]) - np.asarray(s["m"]) * sc
        inits.extend([numpy_helper.from_array(np.ascontiguousarray(w).astype(np.float32), f"{name}_w"),
                      numpy_helper.from_array(b.astype(np.float32), f"{name}_b")])
        nodes.append(helper.make_node("Conv", [x, f"{name}_w", f"{name}_b"], [f"{name}_c"], kernel_shape=[3, 3],
                                      pads=[dil] * 4, dilations=[dil, dil]))
        nodes.append(helper.make_node("Relu", [f"{name}_c"], [f"{name}_r"]))
        return f"{name}_r"

    inits.append(numpy_helper.from_array(np.float32([1, 1, 2, 2]), "up_scales"))
    x, skips = "input", []
    for si, stage in enumerate(ENC):
        if si:
            nodes.append(helper.make_node("MaxPool", [x], [f"pool{si}"], kernel_shape=[2, 2], strides=[2, 2]))
            x = f"pool{si}"
        for name, _ci, _co, d in stage:
            x = conv(name, x, d)
        skips.append(x)
    for (name, _ci, _co), skip in zip(DEC, reversed(skips[:-1])):
        nodes.append(helper.make_node("Resize", [x, "", "up_scales"], [f"{name}_up"], mode="nearest"))
        nodes.append(helper.make_node("Concat", [f"{name}_up", skip], [f"{name}_cat"], axis=1))
        x = conv(name, f"{name}_cat")
    p = params["head"]
    inits.extend([numpy_helper.from_array(np.ascontiguousarray(np.asarray(p["w"]).transpose(3, 2, 0, 1)), "head_w"),
                  numpy_helper.from_array(np.asarray(p["b"]), "head_b")])
    nodes.append(helper.make_node("Conv", [x, "head_w", "head_b"], ["logit"], kernel_shape=[1, 1]))
    nodes.append(helper.make_node("Sigmoid", ["logit"], ["page"]))
    graph = helper.make_graph(nodes, "page_segmenter",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "H", "W"])],
                              [helper.make_tensor_value_info("page", TensorProto.FLOAT, [1, 1, "H", "W"])], inits)
    model = helper.make_model(graph, producer_name="SchoolScanner", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model.doc_string = ("SchoolScanner page segmenter. Trained on SmartDoc 2015 Challenge 1 real frames "
                        "(CC BY 4.0, Chazalon et al., ICDAR 2015). Input BGR/255-0.5, H and W multiples of 16.")
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    onnx.save(model, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smartdoc", required=True, help="SmartDoc Challenge 1 testDataset folder")
    ap.add_argument("--out", default=os.path.join("core", "models", "page_segmenter.onnx"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    imgs, quads = load_frames(args.smartdoc, {"001", "002", "003"}, args.every)
    vimgs, vquads = load_frames(args.smartdoc, {"004"}, 6)
    print(f"real frames: {len(imgs)} train (docs 001-003), {len(vimgs)} validation (doc 004) "
          f"({time.time() - t0:.0f} s)", flush=True)
    batches = Batches(imgs, quads, args.batch, args.seed)
    params, state = init_params(args.seed)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    state = jax.tree_util.tree_map(jnp.asarray, state)
    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(200, args.steps // 5), args.steps, args.lr * 0.02)
    opt = optax.adamw(sched, weight_decay=1e-4)
    opt_state = opt.init(params)

    def loss_fn(p, s, x, m):
        logit, ns = forward(p, s, x, True)
        bce = optax.sigmoid_binary_cross_entropy(logit, m).mean()
        prob = jax.nn.sigmoid(logit)
        inter = (prob * m).sum(axis=(1, 2, 3))
        dice = 1.0 - (2 * inter + 1) / (prob.sum(axis=(1, 2, 3)) + m.sum(axis=(1, 2, 3)) + 1)
        return bce + 0.5 * dice.mean(), ns

    @jax.jit
    def step(p, s, o, x, m):
        (loss, ns), g = jax.value_and_grad(loss_fn, has_aux=True)(p, s, x, m)
        upd, o = opt.update(g, o, p)
        return optax.apply_updates(p, upd), ns, o, loss

    fwd = jax.jit(lambda p, s, x: forward(p, s, x, False)[0])

    def validate():
        ious = []
        for im, q in zip(vimgs, vquads):
            x = cv2.resize(im, (256, 144), interpolation=cv2.INTER_AREA)
            pr = np.asarray(fwd(params, state, to_input(x)[None]))[0, :, :, 0] > 0
            m = np.zeros((144, 256), np.uint8)
            cv2.fillConvexPoly(m, np.round(q * np.float32([256 / 320, 144 / 180])).astype(np.int32), 1)
            ious.append((pr & (m > 0)).sum() / max(1, (pr | (m > 0)).sum()))
        return float(np.mean(ious))

    run = 0.0
    for i in range(1, args.steps + 1):
        x, m = batches.next()
        params, state, opt_state, loss = step(params, state, opt_state, x, m)
        run = 0.98 * run + 0.02 * float(loss) if i > 1 else float(loss)
        if i % 100 == 0:
            print(f"step {i:6d}  loss {run:.4f}  {time.time() - t0:6.0f} s", flush=True)
        if i % 1000 == 0 or i == args.steps:
            print(f"  validation mask IoU (doc 004, unseen) {validate():.3f}", flush=True)
    export_onnx(jax.tree_util.tree_map(np.asarray, params), jax.tree_util.tree_map(np.asarray, state), args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB) in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
