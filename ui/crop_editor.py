"""Interactive 4-corner crop editor with a magnifier loupe."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core.document_detector import find_document_quad, full_image_quad
from ui.camera_view import bgr_to_qimage, fit_rect


class _CropCanvas(QWidget):
    changed = Signal()

    HANDLE = 11
    LOUPE = 170
    ZOOM = 3.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._qimg = None
        self._pix: QPixmap | None = None
        self._scaled: QPixmap | None = None
        self.quad: np.ndarray | None = None
        self._drag = -1
        self._hover = -1

    def set_image(self, img: np.ndarray, quad: np.ndarray):
        self._qimg = bgr_to_qimage(img)
        self._pix = QPixmap.fromImage(self._qimg)
        self._scaled = None
        self.quad = np.asarray(quad, np.float32).copy()
        self.update()

    def _target(self) -> QRectF:
        return fit_rect(self._qimg.width(), self._qimg.height(), QRectF(self.rect()).adjusted(16, 16, -16, -16))

    def _to_widget(self, pt) -> QPointF:
        t = self._target()
        s = t.width() / self._qimg.width()
        return QPointF(t.x() + pt[0] * s, t.y() + pt[1] * s)

    def _to_image(self, pos: QPointF) -> np.ndarray:
        t = self._target()
        s = t.width() / self._qimg.width()
        x = np.clip((pos.x() - t.x()) / s, 0, self._qimg.width() - 1)
        y = np.clip((pos.y() - t.y()) / s, 0, self._qimg.height() - 1)
        return np.float32([x, y])

    def _nearest(self, pos: QPointF) -> int:
        if self.quad is None:
            return -1
        d = [np.hypot(self._to_widget(q).x() - pos.x(), self._to_widget(q).y() - pos.y()) for q in self.quad]
        i = int(np.argmin(d))
        return i if d[i] < 28 else -1

    def mousePressEvent(self, e):
        if self._qimg is not None and e.button() == Qt.MouseButton.LeftButton:
            self._drag = self._nearest(e.position())
            self.update()

    def mouseMoveEvent(self, e):
        if self._qimg is None:
            return
        if self._drag >= 0:
            self.quad[self._drag] = self._to_image(e.position())
            self.changed.emit()
        else:
            h = self._nearest(e.position())
            if h != self._hover:
                self._hover = h
                self.setCursor(Qt.CursorShape.SizeAllCursor if h >= 0 else Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, _e):
        self._drag = -1
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(14, 17, 23))
        if self._qimg is None:
            p.end()
            return
        t = self._target()
        if self._scaled is None or self._scaled.width() != int(t.width()):
            self._scaled = self._pix.scaled(int(t.width()), int(t.height()), Qt.AspectRatioMode.IgnoreAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(t.topLeft(), self._scaled)
        poly = QPolygonF([self._to_widget(q) for q in self.quad])
        shade = QPainterPath()
        shade.addRect(t)
        inner = QPainterPath()
        inner.addPolygon(poly)
        p.fillPath(shade.subtracted(inner), QColor(0, 0, 0, 140))
        accent = QColor(56, 189, 248)
        p.setPen(QPen(accent, 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(poly)
        for i, pt in enumerate(poly):
            active = i in (self._drag, self._hover)
            p.setBrush(QBrush(QColor(255, 255, 255) if active else accent))
            p.setPen(QPen(QColor(15, 23, 42), 2))
            p.drawEllipse(pt, self.HANDLE + (3 if active else 0), self.HANDLE + (3 if active else 0))

        if self._drag >= 0:                     # magnifier loupe
            cx, cy = self.quad[self._drag]
            r = int(self.LOUPE / (2 * self.ZOOM))
            src = self._qimg.copy(QRect(int(cx) - r, int(cy) - r, 2 * r, 2 * r))
            pos = self._to_widget(self.quad[self._drag])
            lx = 24 if pos.x() > self.width() / 2 else self.width() - self.LOUPE - 24
            loupe = QRectF(lx, 24, self.LOUPE, self.LOUPE)
            clip = QPainterPath()
            clip.addEllipse(loupe)
            p.save()
            p.setClipPath(clip)
            p.fillRect(loupe, QColor(0, 0, 0))
            p.drawImage(loupe, src)
            p.restore()
            p.setPen(QPen(accent, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(loupe)
            p.setPen(QPen(QColor(239, 68, 68), 1))
            c = loupe.center()
            p.drawLine(QPointF(c.x() - 14, c.y()), QPointF(c.x() + 14, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 14), QPointF(c.x(), c.y() + 14))
        p.end()


class CropEditor(QWidget):
    applied = Signal(object)        # np.ndarray quad
    cancelled = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._img = None
        self.canvas = _CropCanvas(self)
        hint = QLabel("Drag each corner onto a corner of the paper. A magnifier appears while you drag.")
        hint.setObjectName("hint")
        self.btn_auto = QPushButton("Detect page")
        self.btn_auto.setToolTip("Find the page edges again")
        self.btn_full = QPushButton("Whole photo")
        self.btn_full.setToolTip("Use the entire picture")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setToolTip("Keep the previous corners · Esc")
        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setToolTip("Crop to these corners · Enter")
        self.btn_apply.setObjectName("primary")
        row = QHBoxLayout()
        row.addWidget(hint, 1)
        for b in (self.btn_auto, self.btn_full, self.btn_cancel, self.btn_apply):
            row.addWidget(b)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas, 1)
        lay.addLayout(row)
        self.btn_auto.clicked.connect(self._auto)
        self.btn_full.clicked.connect(self._full)
        self.btn_cancel.clicked.connect(self.cancelled.emit)
        self.btn_apply.clicked.connect(lambda: self.applied.emit(self.canvas.quad.copy()))

    def open(self, img: np.ndarray, quad: np.ndarray | None):
        self._img = img
        self.canvas.set_image(img, quad if quad is not None else full_image_quad(img.shape, 0.03))

    def _auto(self):
        if self._img is None:
            return
        q, _ = find_document_quad(self._img)
        self.canvas.quad = q if q is not None else full_image_quad(self._img.shape, 0.03)
        self.canvas.update()

    def _full(self):
        if self._img is not None:
            self.canvas.quad = full_image_quad(self._img.shape)
            self.canvas.update()
