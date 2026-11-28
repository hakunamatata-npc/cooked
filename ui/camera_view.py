"""Live camera preview with the page contour and the coaching HUD banner."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

LEVEL_COLORS = {"ok": QColor(34, 197, 94), "warn": QColor(245, 158, 11), "error": QColor(239, 68, 68)}


def bgr_to_qimage(img: np.ndarray) -> QImage:
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        h, w = img.shape
        q = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_Grayscale8)
    else:
        h, w = img.shape[:2]
        q = QImage(img.data, w, h, img.strides[0], QImage.Format.Format_BGR888)
    return q.copy()


def fit_rect(img_w: int, img_h: int, area: QRectF) -> QRectF:
    s = min(area.width() / max(img_w, 1), area.height() / max(img_h, 1))
    w, h = img_w * s, img_h * s
    return QRectF(area.x() + (area.width() - w) / 2, area.y() + (area.height() - h) / 2, w, h)


class CameraView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 300)
        self._img: QImage | None = None
        self._report = None
        self._burst: tuple[int, int] | None = None
        self._overlay_text: str | None = None
        self._placeholder: str | None = "Starting camera…"
        self._auto_progress = 0.0
        self.show_outline = True
        self.min_confidence = 0.12

    # ------------------------------------------------------------------ state
    def set_frame(self, frame: np.ndarray, report):
        self._img = bgr_to_qimage(frame)
        self._report = report
        self._placeholder = None
        self.update()

    def set_burst_progress(self, i: int | None, n: int = 0):
        self._burst = None if i is None else (i, n)
        self.update()

    def set_overlay(self, text: str | None):
        self._overlay_text = text
        self.update()

    def set_placeholder(self, text: str | None):
        self._placeholder = text
        if text:
            self._img = None
            self._report = None
        self.update()

    def set_auto_progress(self, p: float):
        p = float(np.clip(p, 0.0, 1.0))
        if abs(p - self._auto_progress) > 0.01:
            self._auto_progress = p
            self.update()

    # ------------------------------------------------------------------ painting
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(14, 17, 23))

        if self._img is None:
            p.setPen(QColor(148, 163, 184))
            f = QFont(self.font())
            f.setPointSize(13)
            p.setFont(f)
            p.drawText(self.rect().adjusted(40, 40, -40, -40), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       self._placeholder or "")
            p.end()
            return

        target = fit_rect(self._img.width(), self._img.height(), QRectF(self.rect()))
        p.drawImage(target, self._img)
        rep = self._report
        color = LEVEL_COLORS.get(getattr(rep, "level", "error"), LEVEL_COLORS["error"])

        # The outline is only drawn when the user wants it and the detector is confident.
        if (self.show_outline and rep is not None and rep.corners is not None
                and getattr(rep, "confidence", 1.0) >= self.min_confidence):
            fw, fh = rep.frame_size
            sx, sy = target.width() / fw, target.height() / fh
            poly = QPolygonF([QPointF(target.x() + x * sx, target.y() + y * sy) for x, y in rep.corners])
            fill = QColor(color)
            fill.setAlpha(45)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(color, 3))
            p.drawPolygon(poly)
            p.setBrush(QBrush(color))
            for pt in poly:
                p.drawEllipse(pt, 6, 6)

        # HUD banner
        if rep is not None:
            f = QFont(self.font())
            f.setPointSize(14)
            f.setBold(True)
            p.setFont(f)
            text = rep.message
            if rep.level == "ok" and self._auto_progress > 0:
                text += "  Auto-capture…"
            tw = p.fontMetrics().horizontalAdvance(text) + 48
            banner = QRectF(self.width() / 2 - tw / 2, 14, tw, 46)
            bg = QColor(color)
            bg.setAlpha(225)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(banner, 12, 12)
            if self._auto_progress > 0:
                bar = QRectF(banner.x() + 12, banner.bottom() - 7, (banner.width() - 24) * self._auto_progress, 3)
                p.setBrush(QColor(255, 255, 255, 220))
                p.drawRect(bar)
            p.setPen(QColor(10, 10, 10) if rep.level != "error" else QColor(255, 255, 255))
            p.drawText(banner, Qt.AlignmentFlag.AlignCenter, text)

        if self._burst is not None or self._overlay_text:
            p.fillRect(target, QColor(0, 0, 0, 120))
            f = QFont(self.font())
            f.setPointSize(20)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(255, 255, 255))
            if self._burst is not None:
                i, n = self._burst
                msg = f"Capturing burst  {i}/{n}\nHold still"
                w = target.width() * 0.5
                bar_bg = QRectF(target.center().x() - w / 2, target.center().y() + 50, w, 10)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 60))
                p.drawRoundedRect(bar_bg, 5, 5)
                p.setBrush(QColor(56, 189, 248))
                p.drawRoundedRect(QRectF(bar_bg.x(), bar_bg.y(), w * i / max(n, 1), 10), 5, 5)
                p.setPen(QColor(255, 255, 255))
            else:
                msg = self._overlay_text
            p.drawText(target, Qt.AlignmentFlag.AlignCenter, msg)
        p.end()
