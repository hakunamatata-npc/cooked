"""Train ScanIn's page super-resolution network (2x) and export it to ONNX.

The app flattens each page at the camera's native resolution and then enlarges it 2x with
this network instead of plain cubic interpolation. The network is trained here, on pages
like the ones students scan, degraded the way a laptop webcam degrades them:

    sharp page (target)  --lens blur, 2x downscale, sensor noise, MJPG-->  camera view (input)

so it learns to put back crisp stroke edges while it upsamples (and to ignore noise and
compression blocks). It works on lightness only; colour is upsampled smoothly.

Architecture (FSRCNN-style, ~37k weights, ~36k multiply-adds per input pixel):
    conv5x5 1->48, ReLU | conv1x1 48->24, ReLU | 6 x (conv3x3 24->24, ReLU)
    | conv1x1 24->48, ReLU | conv3x3 48->4  -> pixel shuffle 2x  -> + bicubic(input)
The network predicts the detail that bicubic misses (a residual). The exported ONNX graph
holds only Conv and Relu nodes, so OpenCV's DNN module runs it - no extra runtime.

    pip install -r requirements-train.txt
    python tools/train_super_resolution.py --out core/models/page_sr_x2.onnx

Deterministic for a given --seed. CPU training takes about 45 minutes on 4 cores.
"""
from __future__ import annotations

import argparse
import math
import os
import string
import sys
import time

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT)

SCALE = 2
LR_PATCH = 48
FONTS = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_COMPLEX,
         cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX_SMALL, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
         cv2.FONT_HERSHEY_SCRIPT_COMPLEX]
WORD_CHARS = string.ascii_letters + string.digits
MATH = ["x + 7 = 22", "a^2 + b^2 = c^2", "v = u + at", "F = ma", "3x - 5", "y = 2x + 1", "S = a * b", "(a+b)^2",
        "1/2", "x = -2, -3", "12 N", "m/s^2", "sin(30) = 0.5", "E = mc^2", "2 + 2 = 4", "45 cm", "Answer:"]


# --------------------------------------------------------------------------- training data
def _text(rng) -> str:
    if rng.random() < 0.35:
        return MATH[rng.integers(len(MATH))]
    words = []
    for _ in range(rng.integers(1, 5)):
        n = int(rng.integers(1, 9))
        words.append("".join(WORD_CHARS[i] for i in rng.integers(0, len(WORD_CHARS), n)))
    return " ".join(words)


def _mask(img: np.ndarray) -> np.ndarray:
    return np.zeros(img.shape, np.uint8)                                   # OpenCV draws text on 8-bit only


def _ink(img: np.ndarray, mask_u8: np.ndarray, tone: float):
    a = mask_u8.astype(np.float32) / 255.0
    img[:] = img * (1 - a) + tone * a


def _paper(rng, size: int) -> np.ndarray:
    tone = rng.uniform(200, 250)
    img = np.full((size, size), tone, np.float32)
    low = cv2.resize(rng.normal(0, 1, (6, 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    img *= 1.0 - rng.uniform(0, 0.08) * np.abs(low)                        # gentle lighting variation
    img += cv2.GaussianBlur(rng.normal(0, rng.uniform(0.3, 2.0), (size, size)).astype(np.float32), (0, 0), 0.8)
    return img


def _rules(rng, img: np.ndarray):
    """Ruled or squared notebook lines, sometimes a margin line."""
    size = img.shape[0]
    if rng.random() < 0.45:
        return
    step = int(rng.uniform(16, 64))
    tone = float(rng.uniform(150, 228))
    width = 1 if rng.random() < 0.8 else 2
    off = int(rng.integers(0, step))
    m = _mask(img)
    for y in range(off, size, step):
        cv2.line(m, (0, y), (size - 1, y), 255, width, cv2.LINE_AA)
    if rng.random() < 0.5:                                                # squared copybook paper
        for x in range(off, size, step):
            cv2.line(m, (x, 0), (x, size - 1), 255, width, cv2.LINE_AA)
    if rng.random() < 0.2:
        x = int(rng.uniform(0.1, 0.9) * size)
        cv2.line(m, (x, 0), (x, size - 1), 255, 2, cv2.LINE_AA)
    _ink(img, m, tone)


def _handwriting(rng, img: np.ndarray):
    size = img.shape[0]
    y = int(rng.uniform(0.05, 0.3) * size)
    while y < size + 20:
        font = FONTS[rng.integers(len(FONTS))] | (cv2.FONT_ITALIC if rng.random() < 0.25 else 0)
        height = rng.uniform(12, 70)                                       # letter height in target pixels
        scale = height / 22.0
        thick = max(1, int(round(scale * rng.uniform(0.8, 2.6))))
        ink = float(rng.uniform(5, 90)) if rng.random() < 0.7 else float(rng.uniform(100, 190))   # pen / pencil
        m = _mask(img)
        cv2.putText(m, _text(rng), (int(rng.uniform(-0.1, 0.3) * size), y), font, scale, 255, thick, cv2.LINE_AA)
        _ink(img, m, ink)
        y += int(height * rng.uniform(1.3, 2.6))


def _scribbles(rng, img: np.ndarray):
    """Cursive-like curves, diagrams, boxes and arrows."""
    size = img.shape[0]
    for _ in range(rng.integers(0, 5)):
        m = _mask(img)
        kind = rng.random()
        thick = int(rng.integers(1, 5))
        if kind < 0.5:
            t = np.linspace(0, 1, 80)
            p = rng.uniform(0, size, (4, 2))
            curve = ((1 - t) ** 3)[:, None] * p[0] + (3 * (1 - t) ** 2 * t)[:, None] * p[1] \
                + (3 * (1 - t) * t ** 2)[:, None] * p[2] + (t ** 3)[:, None] * p[3]
            wob = rng.uniform(2, 9)
            curve[:, 1] += wob * np.sin(t * rng.uniform(10, 40))          # handwriting-like wiggle
            cv2.polylines(m, [np.int32(curve).reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA)
        elif kind < 0.75:
            a, b = rng.uniform(0, size, 2), rng.uniform(0, size, 2)
            cv2.rectangle(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, thick, cv2.LINE_AA)
        else:
            a, b = rng.uniform(0, size, 2), rng.uniform(0, size, 2)
            cv2.arrowedLine(m, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, thick, cv2.LINE_AA,
                            tipLength=0.08)
        _ink(img, m, float(rng.uniform(5, 190)))


def make_target(rng, size: int = 384) -> np.ndarray:
    """A sharp, page-like tile (float32 lightness 0..255)."""
    if rng.random() < 0.3:                                                 # crops of full synthetic pages
        from core import synthetic
        width = int(rng.uniform(1000, 2200))
        seed = int(rng.integers(1_000_000))
        page = (synthetic.render_copybook_page(width=width, seed=seed)[0] if rng.random() < 0.4 else
                synthetic.render_page(width=width, seed=seed, ruled=rng.random() < 0.4,
                                      highlighter=rng.random() < 0.3)[0])
        g = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY).astype(np.float32)
        y0, x0 = int(rng.integers(0, g.shape[0] - size)), int(rng.integers(0, g.shape[1] - size))
        img = g[y0:y0 + size, x0:x0 + size].copy()
    else:
        img = _paper(rng, size)
        _rules(rng, img)
        _handwriting(rng, img)
        _scribbles(rng, img)
    if rng.random() < 0.5:                                                 # page not perfectly straight
        M = cv2.getRotationMatrix2D((size / 2, size / 2), float(rng.uniform(-4, 4)), 1.0)
        img = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:                                                 # exposure / contrast spread
        img = (img - 128.0) * rng.uniform(0.7, 1.15) + 128.0 + rng.uniform(-25, 15)
    return np.clip(img, 0, 255).astype(np.float32)


def degrade(rng, hr: np.ndarray) -> np.ndarray:
    """What a webcam sees: lens/demosaic blur, half the resolution, noise, MJPG compression."""
    blur_lr = rng.uniform(0.35, 1.15)                                       # sigma in camera pixels
    x = cv2.GaussianBlur(hr, (0, 0), SCALE * blur_lr)
    h, w = hr.shape
    x = cv2.resize(x, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    x = x + rng.normal(0, rng.uniform(0.3, 4.5), x.shape).astype(np.float32)
    x = np.clip(x, 0, 255)
    if rng.random() < 0.85:
        _, enc = cv2.imencode(".jpg", x.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    if rng.random() < 0.4:                                                  # resampling blur of the warp
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.2, 0.5))
    return x.astype(np.float32)


def build_dataset(n_tiles: int, seed: int, size: int = 384, views: int = 2):
    rng = np.random.default_rng(seed)
    hr, lr = [], []
    for _ in range(n_tiles):
        t = make_target(rng, size)
        for _ in range(views):
            hr.append(t)
            lr.append(degrade(rng, t))
    return np.stack(hr).astype(np.uint8), np.stack(lr).astype(np.uint8)


# --------------------------------------------------------------------------- model
LAYERS = [  # (kernel, in, out, relu)
    (5, 1, 48, True), (1, 48, 24, True),
    (3, 24, 24, True), (3, 24, 24, True), (3, 24, 24, True),
    (3, 24, 24, True), (3, 24, 24, True), (3, 24, 24, True),
    (1, 24, 48, True), (3, 48, SCALE * SCALE, False),
]


def init_params(seed: int):
    rng = np.random.default_rng(seed)
    params = []
    for i, (k, cin, cout, _relu) in enumerate(LAYERS):
        std = math.sqrt(2.0 / (k * k * cin))
        if i == len(LAYERS) - 1:
            std *= 0.1                                                      # start close to plain bicubic
        params.append({"w": rng.normal(0, std, (k, k, cin, cout)).astype(np.float32),
                       "b": np.zeros(cout, np.float32)})
    return params


def pixel_shuffle_nhwc(x, xp):
    n, h, w, _ = x.shape
    x = x.reshape(n, h, w, SCALE, SCALE)
    return x.transpose(0, 1, 3, 2, 4).reshape(n, h * SCALE, w * SCALE)


def forward(params, lr, up):
    """lr: (N,h,w,1) in [-0.5, 0.5]; up: (N,2h,2w) bicubic of lr in the same scale."""
    import jax
    import jax.numpy as jnp
    x = lr
    for p, (_k, _ci, _co, relu) in zip(params, LAYERS):
        x = jax.lax.conv_general_dilated(x, p["w"], (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
        x = x + p["b"]
        if relu:
            x = jnp.maximum(x, 0.0)
    return up + pixel_shuffle_nhwc(x, jnp)


def bicubic_batch(lr_u8: np.ndarray) -> np.ndarray:
    return np.stack([cv2.resize(x, (x.shape[1] * SCALE, x.shape[0] * SCALE), interpolation=cv2.INTER_CUBIC)
                     for x in lr_u8]).astype(np.float32)


def sample_batch(rng, hr, lr, batch):
    idx = rng.integers(0, len(hr), batch)
    hl = lr.shape[1]
    ys = rng.integers(0, hl - LR_PATCH, batch)
    xs = rng.integers(0, hl - LR_PATCH, batch)
    lrp = np.stack([lr[i, y:y + LR_PATCH, x:x + LR_PATCH] for i, y, x in zip(idx, ys, xs)])
    hrp = np.stack([hr[i, SCALE * y:SCALE * (y + LR_PATCH), SCALE * x:SCALE * (x + LR_PATCH)]
                    for i, y, x in zip(idx, ys, xs)])
    flip = rng.random(batch) < 0.5                                          # augment: mirror + transpose
    lrp[flip] = lrp[flip][:, :, ::-1]
    hrp[flip] = hrp[flip][:, :, ::-1]
    tr = rng.random(batch) < 0.5
    lrp[tr] = lrp[tr].transpose(0, 2, 1)
    hrp[tr] = hrp[tr].transpose(0, 2, 1)
    up = bicubic_batch(lrp)
    to = lambda a: a.astype(np.float32) / 255.0 - 0.5                      # noqa: E731
    return to(lrp)[..., None], to(up.clip(0, 255)), to(hrp)


def psnr(a, b) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 10 * math.log10(255.0 ** 2 / max(mse, 1e-10))


REAL_DOC = ("ScanIn page super-resolution x2 (FSRCNN-style residual), fine-tuned on real camera pairs: "
            "SmartDoc 2015 Challenge 1 videos (CC BY 4.0, Chazalon et al., ICDAR 2015), far view -> fused closer views")


def load_real_pairs(path):
    """Real camera pairs from tools/real_sr_pairs.py: lists of (input page, 2x target page)."""
    z = np.load(path)
    n = int(z["n"])
    return [z[f"hr{k}"] for k in range(n)], [z[f"lr{k}"] for k in range(n)]


def sample_real_batch(rng, hr, lr, batch):
    """Random aligned patches from real page pairs (mirror/transpose augmentation)."""
    lrp, hrp = [], []
    while len(lrp) < batch:
        k = int(rng.integers(len(lr)))
        h, w = lr[k].shape
        y, x = int(rng.integers(0, h - LR_PATCH)), int(rng.integers(0, w - LR_PATCH))
        a = lr[k][y:y + LR_PATCH, x:x + LR_PATCH]
        b = hr[k][SCALE * y:SCALE * (y + LR_PATCH), SCALE * x:SCALE * (x + LR_PATCH)]
        if a.std() < 4:                              # blank paper teaches nothing
            continue
        if rng.random() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        if rng.random() < 0.5:
            a, b = a.T, b.T
        lrp.append(np.ascontiguousarray(a))
        hrp.append(np.ascontiguousarray(b))
    lrp, hrp = np.stack(lrp), np.stack(hrp)
    up = bicubic_batch(lrp)
    to = lambda a: a.astype(np.float32) / 255.0 - 0.5                      # noqa: E731
    return to(lrp)[..., None], to(up.clip(0, 255)), to(hrp)


def params_from_onnx(path):
    """Start from an exported model (fine-tuning)."""
    import onnx
    from onnx import numpy_helper
    w = {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
    return [{"w": np.ascontiguousarray(w[f"w{i}"].transpose(2, 3, 1, 0)).astype(np.float32),
             "b": w[f"b{i}"].astype(np.float32)} for i in range(len(LAYERS))]


def train(args):
    import jax
    import jax.numpy as jnp
    import optax
    t0 = time.time()
    if args.real_pairs:
        hr, lr = load_real_pairs(args.real_pairs)
        vhr, vlr = load_real_pairs(args.real_val) if args.real_val else (hr[:8], lr[:8])
        print(f"REAL camera pairs: {len(hr)} training pages, {len(vhr)} validation pages", flush=True)
    else:
        hr, lr = build_dataset(args.tiles, args.seed)
        vhr, vlr = build_dataset(48, args.seed + 999, views=1)
        print(f"dataset: {len(hr)} training views, {len(vhr)} validation tiles ({time.time() - t0:.0f} s)", flush=True)

    start = params_from_onnx(args.init) if args.init else init_params(args.seed)
    if args.init:
        v_bic, v_net = evaluate(start, vhr, vlr)
        print(f"starting model {os.path.basename(args.init)}: validation PSNR bicubic {v_bic:.2f} dB, "
              f"network {v_net:.2f} dB", flush=True)
    params = jax.tree_util.tree_map(jnp.asarray, start)
    sched = optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.01)
    opt = optax.adam(sched)
    state = opt.init(params)

    def loss_fn(p, x, up, y):
        d = forward(p, x, up) - y
        return jnp.mean(jnp.sqrt(d * d + 1e-6))                             # Charbonnier (smooth L1)

    @jax.jit
    def step(p, s, x, up, y):
        loss, g = jax.value_and_grad(loss_fn)(p, x, up, y)
        upd, s = opt.update(g, s, p)
        return optax.apply_updates(p, upd), s, loss

    rng = np.random.default_rng(args.seed + 1)
    for i in range(1, args.steps + 1):
        x, up, y = (sample_real_batch(rng, hr, lr, args.batch) if args.real_pairs
                    else sample_batch(rng, hr, lr, args.batch))
        params, state, loss = step(params, state, x, up, y)
        if i % 500 == 0 or i == 1:
            print(f"step {i:6d}  loss {float(loss):.5f}  {time.time() - t0:5.0f} s", flush=True)
    np_params = [{k: np.asarray(v) for k, v in p.items()} for p in params]
    v_bic, v_net = evaluate(np_params, vhr, vlr)
    print(f"validation PSNR: bicubic {v_bic:.2f} dB -> network {v_net:.2f} dB (+{v_net - v_bic:.2f})", flush=True)
    if args.real_pairs:
        export_onnx(np_params, args.out, REAL_DOC)
    else:
        export_onnx(np_params, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1024:.0f} KB) in {time.time() - t0:.0f} s", flush=True)


def run_numpy(params, lr_u8: np.ndarray) -> np.ndarray:
    """Reference inference in NumPy/OpenCV (same maths as the exported graph)."""
    x = lr_u8.astype(np.float32) / 255.0 - 0.5
    feats = x[..., None]
    for p, (_k, _ci, _co, relu) in zip(params, LAYERS):
        out = np.zeros(feats.shape[:2] + (p["w"].shape[3],), np.float32)
        for o in range(p["w"].shape[3]):
            acc = np.zeros(feats.shape[:2], np.float32)
            for c in range(p["w"].shape[2]):
                acc += cv2.filter2D(feats[..., c], -1, p["w"][:, :, c, o], borderType=cv2.BORDER_CONSTANT)
            out[..., o] = acc + p["b"][o]
        feats = np.maximum(out, 0) if relu else out
    up = cv2.resize(lr_u8, (lr_u8.shape[1] * SCALE, lr_u8.shape[0] * SCALE), interpolation=cv2.INTER_CUBIC)
    res = pixel_shuffle_nhwc(feats[None], np)[0]
    return np.clip((res + up.astype(np.float32) / 255.0) * 255.0, 0, 255)


def evaluate(params, vhr, vlr):
    b, n = [], []
    for h, l in zip(vhr, vlr):
        up = cv2.resize(l, (l.shape[1] * SCALE, l.shape[0] * SCALE), interpolation=cv2.INTER_CUBIC)
        b.append(psnr(up, h))
        n.append(psnr(run_numpy(params, l), h))
    return float(np.mean(b)), float(np.mean(n))


def export_onnx(params, path: str, doc: str = "ScanIn page super-resolution x2 (FSRCNN-style residual), trained on homework pages"):
    """Conv/Relu graph, NCHW, any input size: (1,1,H,W) lightness in [-0.5,0.5] ->
    (1,4,H,W) sub-pixel residuals (the app adds them to a bicubic upscale)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    nodes, inits = [], []
    cur = "input"
    for i, (p, (k, _ci, _co, relu)) in enumerate(zip(params, LAYERS)):
        w = np.ascontiguousarray(p["w"].transpose(3, 2, 0, 1))              # HWIO -> OIHW
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(p["b"], f"b{i}")]
        out = f"conv{i}" if (relu or i < len(LAYERS) - 1) else "residual"
        nodes.append(helper.make_node("Conv", [cur, f"w{i}", f"b{i}"], [out], kernel_shape=[k, k],
                                      pads=[k // 2] * 4, strides=[1, 1]))
        cur = out
        if relu:
            nodes.append(helper.make_node("Relu", [cur], [f"relu{i}"]))
            cur = f"relu{i}"
    graph = helper.make_graph(nodes, "page_sr_x2",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, "H", "W"])],
                              [helper.make_tensor_value_info("residual", TensorProto.FLOAT,
                                                             [1, SCALE * SCALE, "H", "W"])], inits)
    model = helper.make_model(graph, producer_name="ScanIn", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model.doc_string = doc
    onnx.checker.check_model(model)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    onnx.save(model, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "core", "models", "page_sr_x2.onnx"))
    ap.add_argument("--tiles", type=int, default=900)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--real-pairs", help="train ONLY on real camera pairs (.npz from tools/real_sr_pairs.py)")
    ap.add_argument("--real-val", help="real camera pairs for validation (held-out documents)")
    ap.add_argument("--init", help="start from this exported model (fine-tuning)")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
