"""Compact multi-page A4 PDF export (img2pdf, Pillow fallback)."""
from __future__ import annotations

import io
import os
import re
import time
from datetime import datetime

import numpy as np
from PIL import Image

try:
    import img2pdf
except Exception:  # pragma: no cover
    img2pdf = None


def sanitize(part: str) -> str:
    part = re.sub(r"\s+", "", (part or "").strip())
    return re.sub(r"[^\w\-]+", "", part)[:40]


def build_filename(student: str, subject: str, title: str = "Homework", date: str | None = None) -> str:
    parts = [sanitize(p) for p in (student, subject, title)]
    parts = [p for p in parts if p] or ["Scan"]
    parts.append(date or datetime.now().strftime("%Y-%m-%d"))
    return "_".join(parts) + ".pdf"


def unique_path(path: str) -> str:
    if not os.path.exists(path):
        return path
    root, ext = os.path.splitext(path)
    i = 2
    while os.path.exists(f"{root}_{i}{ext}"):
        i += 1
    return f"{root}_{i}{ext}"


def _is_binary(img: np.ndarray) -> bool:
    if img.ndim != 2:
        return False
    sample = img[::7, ::7]
    return bool(np.isin(sample, (0, 255)).all())


def _encode(img: np.ndarray, jpeg_quality: int) -> bytes:
    """Binary pages -> 1-bit PNG (lossless, tiny); grey/colour -> JPEG (embedded as-is)."""
    buf = io.BytesIO()
    if _is_binary(img):
        Image.fromarray(img).convert("1").save(buf, format="PNG", optimize=True)
    elif img.ndim == 2:
        Image.fromarray(img).save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        Image.fromarray(img[:, :, ::-1]).save(buf, format="JPEG", quality=jpeg_quality, optimize=True,
                                               subsampling=0 if jpeg_quality >= 90 else 2)
    return buf.getvalue()


def export_pdf(images: list[np.ndarray], path: str, jpeg_quality: int = 82) -> dict:
    """Write all pages to an A4 PDF (portrait/landscape chosen per page)."""
    if not images:
        raise ValueError("no pages to export")
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    blobs = [_encode(np.ascontiguousarray(im), jpeg_quality) for im in images]
    tmp = path + ".part"
    engine = "img2pdf"
    try:
        if img2pdf is None:
            raise RuntimeError("img2pdf unavailable")
        a4 = (img2pdf.mm_to_pt(210), img2pdf.mm_to_pt(297))
        layout = img2pdf.get_layout_fun(pagesize=a4, fit=img2pdf.FitMode.into, auto_orient=True)
        data = img2pdf.convert(blobs, layout_fun=layout)
        with open(tmp, "wb") as fh:
            fh.write(data)
    except Exception:
        engine = "pillow"
        pil_pages = []
        for b in blobs:
            im = Image.open(io.BytesIO(b))
            im.load()
            pil_pages.append(im if im.mode in ("1", "L", "RGB") else im.convert("RGB"))
        pil_pages[0].save(tmp, "PDF", resolution=200.0, save_all=True, append_images=pil_pages[1:])
    os.replace(tmp, path)
    return {"path": os.path.abspath(path), "pages": len(images), "bytes": os.path.getsize(path),
            "engine": engine, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
