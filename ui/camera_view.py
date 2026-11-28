"""Live camera preview with the page contour and the coaching HUD banner."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPolygonF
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
        self.crop_mode = "auto"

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
        level = getattr(rep, "level", "error") if rep is not None else "error"
        color = LEVEL_COLORS.get(level, LEVEL_COLORS["error"])
        busy = self._burst is not None or bool(self._overlay_text)
        if busy:
            p.fillRect(target, QColor(0, 0, 0, 80))

        self._draw_scan_area(p, target, rep, color)
        if rep is not None:
            self._draw_banner(p, rep, color)

        if busy:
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

    # ------------------------------------------------------------------ overlays
    def _draw_scan_area(self, p: QPainter, target: QRectF, rep, color: QColor):
        """Polygon of exactly what will be scanned; everything outside is dimmed."""
        poly, dashed, label = None, False, ""
        if self.crop_mode == "off":
            r = target.adjusted(4, 4, -4, -4)
            poly = QPolygonF([r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()])
            label = "Scan area: whole picture"
        elif self.show_outline and rep is not None and rep.corners is not None:
            fw, fh = rep.frame_size
            sx, sy = target.width() / fw, target.height() / fh
            poly = QPolygonF([QPointF(target.x() + x * sx, target.y() + y * sy) for x, y in rep.corners])
            dashed = getattr(rep, "confidence", 1.0) < self.min_confidence
            label = "Scan area (unsure – you can fix corners after)" if dashed else "Scan area"
        elif rep is not None and rep.code == "no_page" and self.show_outline:
            pen = QPen(LEVEL_COLORS["error"], 3, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(target.adjusted(6, 6, -6, -6))
            return
        if poly is None:
            return
        outside = QPainterPath()
        outside.addRect(target)
        inner = QPainterPath()
        inner.addPolygon(poly)
        inner.closeSubpath()
        p.fillPath(outside.subtracted(inner), QColor(0, 0, 0, 110))
        pen = QPen(color, 4)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(poly)
        # bold corner brackets
        p.setPen(QPen(color, 8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        n = poly.size()
        for i in range(n):
            c, a, b = poly[i], poly[i - 1], poly[(i + 1) % n]
            for nb in (a, b):
                dx, dy = nb.x() - c.x(), nb.y() - c.y()
                length = max((dx * dx + dy * dy) ** 0.5, 1.0)
                k = min(30.0, length * 0.25) / length
                p.drawLine(c, QPointF(c.x() + dx * k, c.y() + dy * k))
        # label at the top-left corner of the scan area
        top = min((poly[i] for i in range(n)), key=lambda q: q.x() + q.y())
        f = QFont(self.font())
        f.setPointSize(10)
        f.setBold(True)
        p.setFont(f)
        tw = p.fontMetrics().horizontalAdvance(label) + 18
        # just outside (above) the scan area so it never covers the page; inside if no room
        y = top.y() - 30 if top.y() - 30 > target.y() + 70 else top.y() + 10
        box = QRectF(max(target.x() + 6, top.x()), max(target.y() + 70, y), tw, 24)
        bg = QColor(color)
        bg.setAlpha(220)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(box, 6, 6)
        p.setPen(QColor(15, 15, 15))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_banner(self, p: QPainter, rep, color: QColor):
        """Top banner: warning triangle / check mark + one prioritised instruction."""
        f = QFont(self.font())
        f.setPointSize(15)
        f.setBold(True)
        p.setFont(f)
        text = rep.message
        if rep.level == "ok" and self._auto_progress > 0:
            text += "  Auto-capture…"
        icon = 32
        tw = p.fontMetrics().horizontalAdvance(text) + icon + 56
        banner = QRectF(self.width() / 2 - tw / 2, 12, tw, 54)
        bg = QColor(color)
        bg.setAlpha(238)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(banner, 14, 14)
        ir = QRectF(banner.x() + 16, banner.y() + (banner.height() - icon) / 2, icon, icon)
        dark = QColor(15, 15, 15)
        fg = QColor(255, 255, 255) if rep.level == "error" else dark
        if rep.level == "ok":                                   # check mark in a circle
            p.setBrush(QColor(255, 255, 255))
            p.drawEllipse(ir)
            p.setPen(QPen(QColor(22, 163, 74), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawPolyline(QPolygonF([QPointF(ir.x() + icon * 0.25, ir.y() + icon * 0.53),
                                      QPointF(ir.x() + icon * 0.43, ir.y() + icon * 0.72),
                                      QPointF(ir.x() + icon * 0.76, ir.y() + icon * 0.32)]))
        else:                                                   # warning triangle with "!"
            tri = QPolygonF([QPointF(ir.center().x(), ir.top()), QPointF(ir.right(), ir.bottom()),
                             QPointF(ir.left(), ir.bottom())])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(fg)
            p.drawPolygon(tri)
            p.setPen(QPen(color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            cx = ir.center().x()
            p.drawLine(QPointF(cx, ir.top() + icon * 0.35), QPointF(cx, ir.top() + icon * 0.68))
            p.setBrush(color)
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPointF(cx, ir.top() + icon * 0.83), 2.2, 2.2)
        if self._auto_progress > 0:
            bar = QRectF(banner.x() + 14, banner.bottom() - 7, (banner.width() - 28) * self._auto_progress, 3)
            p.setBrush(QColor(255, 255, 255, 230))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRect(bar)
        p.setPen(fg)
        p.drawText(banner.adjusted(icon + 28, 0, -14, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
