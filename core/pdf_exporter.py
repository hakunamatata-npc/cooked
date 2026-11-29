"""Compact multi-page A4 PDF export.

Pages that contain recognised handwriting (core/text_recognition.py) are written by a small
built-in PDF writer that places the page image and, behind it, the recognised lines as
invisible text - the PDF can be searched and text selected and copied. Pages without text
use img2pdf (Pillow as a last resort), as before.
"""
from __future__ import annotations

import io
import os
import re
import time
import zlib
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


# Helvetica advance widths (1/1000 em) for ASCII 32..126 - sizes the invisible text so a
# selection covers the handwritten line.
_HELV = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
         556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
         1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
         667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
         333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
         556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584]
A4_PT = (595.276, 841.89)


def _pdf_text(t: str) -> str:
    t = "".join(c if 32 <= ord(c) < 127 else "?" for c in t)
    return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _text_width(t: str) -> float:
    return sum(_HELV[ord(c) - 32] if 32 <= ord(c) < 127 else 556 for c in t) / 1000.0


def _image_xobject(img: np.ndarray, blob: bytes) -> tuple[bytes, bytes]:
    """(dictionary, stream) of an image XObject; JPEG is embedded as is."""
    h, w = img.shape[:2]
    if blob[:2] == b"\xff\xd8":
        cs = "/DeviceGray" if img.ndim == 2 else "/DeviceRGB"
        d = f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace {cs} /BitsPerComponent 8 /Filter /DCTDecode"
        return d.encode(), blob
    bits = np.packbits(img > 127, axis=1)                    # 1-bit page
    d = f"/Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceGray /BitsPerComponent 1 /Filter /FlateDecode"
    return d.encode(), zlib.compress(bits.tobytes(), 9)


def _write_pdf_with_text(images, blobs, texts, path):
    """Minimal PDF 1.4 writer: one A4 page per image (fitted, centred, landscape pages for
    landscape images) with the recognised lines as invisible text (render mode 3) behind it."""
    objs: list[bytes] = []                                   # object n is objs[n-1]

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    catalog = add(b"")                                       # filled in at the end
    pages = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    kids = []
    for img, blob, lines in zip(images, blobs, texts):
        h, w = img.shape[:2]
        pw, ph = (A4_PT[1], A4_PT[0]) if w > h else A4_PT
        sc = min(pw / w, ph / h)
        dw, dh = w * sc, h * sc
        ox, oy = (pw - dw) / 2.0, (ph - dh) / 2.0
        d, stream = _image_xobject(img, blob)
        im = add(b"<< " + d + b" /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
        ops = [f"q {dw:.3f} 0 0 {dh:.3f} {ox:.3f} {oy:.3f} cm /Im0 Do Q"]
        if lines:
            ops.append("BT 3 Tr")
            for ln in lines:
                x, y, bw, bh = ln["box"]
                t = ln["text"]
                size = max(1.0, 0.8 * bh * sc)
                tw = _text_width(t) * size
                tz = min(500.0, max(10.0, 100.0 * bw * sc / max(tw, 1e-3)))
                px, py = ox + x * sc, oy + dh - (y + 0.8 * bh) * sc
                ops.append(f"/F1 {size:.2f} Tf {tz:.1f} Tz 1 0 0 1 {px:.2f} {py:.2f} Tm ({_pdf_text(t)}) Tj")
            ops.append("ET")
        content = "\n".join(ops).encode("latin-1")
        cont = add(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
        kids.append(add(f"<< /Type /Page /Parent {pages} 0 R /MediaBox [0 0 {pw:.3f} {ph:.3f}] "
                        f"/Resources << /XObject << /Im0 {im} 0 R >> /Font << /F1 {font} 0 R >> >> "
                        f"/Contents {cont} 0 R >>".encode()))
    objs[catalog - 1] = f"<< /Type /Catalog /Pages {pages} 0 R >>".encode()
    objs[pages - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for n, body in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{n} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R /Producer (SchoolScanner) >>\n"
              f"startxref\n{xref}\n%%EOF\n".encode())
    with open(path, "wb") as fh:
        fh.write(out.getvalue())


def export_pdf(images: list[np.ndarray], path: str, jpeg_quality: int = 82, searchable: bool = True) -> dict:
    """Write all pages to an A4 PDF (portrait/landscape chosen per page). With ``searchable``
    the handwriting is recognised and stored as invisible, searchable text."""
    if not images:
        raise ValueError("no pages to export")
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    images = [np.ascontiguousarray(im) for im in images]
    blobs = [_encode(im, jpeg_quality) for im in images]
    tmp = path + ".part"
    texts = [[] for _ in images]
    if searchable:
        from . import text_recognition
        if text_recognition.available():
            texts = [text_recognition.recognize_page(im) for im in images]
    n_lines = sum(len(t) for t in texts)
    engine = "img2pdf"
    if n_lines:
        try:
            _write_pdf_with_text(images, blobs, texts, tmp)
            os.replace(tmp, path)
            return {"path": os.path.abspath(path), "pages": len(images), "bytes": os.path.getsize(path),
                    "engine": "searchable", "text_lines": n_lines,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        except Exception:  # noqa: BLE001 - fall back to an image-only PDF
            from .resources import log_error
            import traceback
            log_error(traceback.format_exc(), "searchable PDF failed; writing image-only PDF")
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
            "engine": engine, "text_lines": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
