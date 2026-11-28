"""Before/After split view, enhancement presets and manual override sliders."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from core.auto_optimizer import DEFAULT_OVERRIDES, PROFILE_LABELS
from ui.camera_view import bgr_to_qimage, fit_rect


class SplitCompare(QWidget):
    """Draggable divider: BEFORE (cropped original) on the left, AFTER on the right."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._before: QPixmap | None = None
        self._after: QPixmap | None = None
        self._cache: dict = {}
        self._split = 0.5
        self._busy = False

    def set_images(self, before: np.ndarray | None, after: np.ndarray | None):
        self._before = QPixmap.fromImage(bgr_to_qimage(before)) if before is not None else None
        self._after = QPixmap.fromImage(bgr_to_qimage(after)) if after is not None else None
        self._cache.clear()
        self.update()

    def set_busy(self, busy: bool):
        self._busy = busy
        self.update()

    def _scaled(self, key, pix: QPixmap, w: int, h: int) -> QPixmap:
        c = self._cache.get(key)
        if c is None or c.width() != w or c.height() != h:
            c = pix.scaled(w, h, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
            self._cache[key] = c
        return c

    def mousePressEvent(self, e):
        self._move(e.position().x())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.MouseButton.LeftButton:
            self._move(e.position().x())

    def _move(self, x):
        if self._after is None:
            return
        t = fit_rect(self._after.width(), self._after.height(), QRectF(self.rect()).adjusted(8, 8, -8, -8))
        self._split = float(np.clip((x - t.x()) / max(t.width(), 1), 0.0, 1.0))
        self.update()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(14, 17, 23))
        if self._after is None:
            p.setPen(QColor(148, 163, 184))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Processing…" if self._busy else "")
            p.end()
            return
        t = fit_rect(self._after.width(), self._after.height(), QRectF(self.rect()).adjusted(8, 8, -8, -8))
        w, h = int(t.width()), int(t.height())
        after = self._scaled("a", self._after, w, h)
        p.drawPixmap(t.topLeft(), after)
        if self._before is not None:
            before = self._scaled("b", self._before, w, h)
            sw = int(w * self._split)
            p.drawPixmap(int(t.x()), int(t.y()), before, 0, 0, sw, h)
            x = t.x() + sw
            p.setPen(QPen(QColor(56, 189, 248), 3))
            p.drawLine(int(x), int(t.y()), int(x), int(t.bottom()))
            p.setBrush(QColor(56, 189, 248))
            p.drawEllipse(QRectF(x - 13, t.center().y() - 13, 26, 26))
            p.setPen(QColor(15, 23, 42))
            f = QFont(self.font())
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(x - 13, t.center().y() - 13, 26, 26), Qt.AlignmentFlag.AlignCenter, "↔")
            for label, lx, show in (("BEFORE", t.x() + 10, self._split > 0.12), ("AFTER", t.right() - 80, self._split < 0.88)):
                if show:
                    r = QRectF(lx, t.y() + 10, 70, 24)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(15, 23, 42, 200))
                    p.drawRoundedRect(r, 6, 6)
                    p.setPen(QColor(226, 232, 240))
                    p.drawText(r, Qt.AlignmentFlag.AlignCenter, label)
        if self._busy:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(15, 23, 42, 210))
            r = QRectF(t.center().x() - 90, t.bottom() - 46, 180, 32)
            p.drawRoundedRect(r, 8, 8)
            p.setPen(QColor(226, 232, 240))
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Optimizing…")
        p.end()


class PreviewPanel(QWidget):
    profile_changed = Signal(str)
    overrides_changed = Signal(dict)
    rotate_requested = Signal()
    rotate_by = Signal(int)          # degrees clockwise: 90, -90, 180
    recrop_requested = Signal()
    retake_requested = Signal()
    accept_requested = Signal()
    delete_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.compare = SplitCompare(self)

        side = QFrame()
        side.setObjectName("sidePanel")
        sl = QVBoxLayout(side)
        sl.setContentsMargins(14, 14, 14, 14)
        sl.setSpacing(8)

        title = QLabel("Enhancement")
        title.setObjectName("sectionTitle")
        sl.addWidget(title)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.profile_buttons = {}
        for key in ("natural", "auto", "color", "pencil", "bw", "original"):
            b = QPushButton(PROFILE_LABELS[key].replace("&", "&&"))   # '&' is a Qt mnemonic marker
            b.setCheckable(True)
            b.setObjectName("preset")
            self.group.addButton(b)
            self.profile_buttons[key] = b
            sl.addWidget(b)
            b.clicked.connect(lambda _=False, k=key: self.profile_changed.emit(k))

        self.decision = QLabel("")
        self.decision.setWordWrap(True)
        self.decision.setObjectName("decision")
        sl.addWidget(self.decision)

        adj = QLabel("Manual adjustments")
        adj.setObjectName("sectionTitle")
        sl.addSpacing(6)
        sl.addWidget(adj)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self.sliders: dict[str, tuple[QSlider, QLabel]] = {}
        specs = [("ai", "AI sharpen (deblur + thinner strokes)", 0, 100),
                 ("brightness", "Brightness", -100, 100), ("contrast", "Contrast", -100, 100),
                 ("sharpness", "Sharpness", 0, 200), ("shadow", "Shadow removal", 0, 100)]
        for row, (key, label, lo, hi) in enumerate(specs):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(lo, hi)
            s.setValue(DEFAULT_OVERRIDES[key])
            val = QLabel(str(DEFAULT_OVERRIDES[key]))
            val.setFixedWidth(34)
            val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(QLabel(label), row * 2, 0, 1, 2)
            grid.addWidget(s, row * 2 + 1, 0)
            grid.addWidget(val, row * 2 + 1, 1)
            s.valueChanged.connect(lambda v, lab=val: lab.setText(str(v)))
            s.valueChanged.connect(self._emit_overrides)
            self.sliders[key] = (s, val)
        sl.addLayout(grid)

        # stroke weight: tenths of a pixel (negative = thinner handwriting lines)
        stroke_row = QGridLayout()
        self.stroke = QSlider(Qt.Orientation.Horizontal)
        self.stroke.setRange(-20, 20)
        self.stroke.setValue(DEFAULT_OVERRIDES["stroke"])
        self.stroke_val = QLabel()
        self.stroke_val.setFixedWidth(64)
        self.stroke_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        stroke_row.addWidget(QLabel("Stroke weight (thinner ← → bolder)"), 0, 0, 1, 2)
        stroke_row.addWidget(self.stroke, 1, 0)
        stroke_row.addWidget(self.stroke_val, 1, 1)
        self.stroke.valueChanged.connect(self._stroke_label)
        self.stroke.valueChanged.connect(self._emit_overrides)
        self._stroke_label(self.stroke.value())
        sl.addLayout(stroke_row)

        lines_row = QHBoxLayout()
        lines_row.addWidget(QLabel("Ruled / grid lines"))
        self.lines = QComboBox()
        for label, key in (("Fade", "fade"), ("Remove", "remove"), ("Keep", "keep")):
            self.lines.addItem(label, key)
        self.lines.currentIndexChanged.connect(self._emit_overrides)
        lines_row.addWidget(self.lines, 1)
        sl.addLayout(lines_row)
        self.fingers = QCheckBox("Remove fingers / hands (fill with blank paper)")
        self.fingers.setChecked(True)
        self.fingers.toggled.connect(self._emit_overrides)
        sl.addWidget(self.fingers)
        reset = QPushButton("Reset adjustments")
        reset.clicked.connect(self.reset_sliders)
        sl.addWidget(reset)
        sl.addStretch(1)

        self.btn_crop = QPushButton("⌖  Adjust corners")
        self.btn_rotate_left = QPushButton("↺  Left  (Shift+R)")
        self.btn_rotate = QPushButton("↻  Right  (R)")
        self.btn_rotate_180 = QPushButton("180°")
        self.btn_retake = QPushButton("Retake")
        self.btn_delete = QPushButton("Delete page")
        self.btn_delete.setObjectName("danger")
        self.btn_accept = QPushButton("✓  Accept page  (Enter)")
        self.btn_accept.setObjectName("primary")
        sl.addWidget(self.btn_crop)
        rot = QHBoxLayout()
        rot.addWidget(QLabel("Rotate page"))
        for b in (self.btn_rotate_left, self.btn_rotate, self.btn_rotate_180):
            rot.addWidget(b)
        sl.addLayout(rot)
        self.btn_rotate_left.clicked.connect(lambda: self.rotate_by.emit(-90))
        self.btn_rotate_180.clicked.connect(lambda: self.rotate_by.emit(180))
        row = QHBoxLayout()
        row.addWidget(self.btn_retake)
        row.addWidget(self.btn_delete)
        sl.addLayout(row)
        sl.addWidget(self.btn_accept)
        self.btn_crop.clicked.connect(self.recrop_requested.emit)
        self.btn_rotate.clicked.connect(self.rotate_requested.emit)
        self.btn_retake.clicked.connect(self.retake_requested.emit)
        self.btn_delete.clicked.connect(self.delete_requested.emit)
        self.btn_accept.clicked.connect(self.accept_requested.emit)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(318)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.compare, 1)
        lay.addWidget(scroll)
        self._silent = False

    # ------------------------------------------------------------------ API
    def set_mode(self, editing: bool):
        self.btn_retake.setVisible(not editing)
        self.btn_delete.setVisible(editing)
        self.btn_accept.setText("✓  Save changes  (Enter)" if editing else "✓  Accept page  (Enter)")

    def set_controls(self, profile: str, overrides: dict):
        self._silent = True
        self.profile_buttons[profile].setChecked(True)
        for k, (s, lab) in self.sliders.items():
            s.setValue(int(overrides.get(k, DEFAULT_OVERRIDES[k])))
            lab.setText(str(s.value()))
        self.stroke.setValue(int(overrides.get("stroke", DEFAULT_OVERRIDES["stroke"])))
        idx = self.lines.findData(overrides.get("lines", DEFAULT_OVERRIDES["lines"]))
        self.lines.setCurrentIndex(max(0, idx))
        self.fingers.setChecked(bool(overrides.get("fingers", True)))
        self._silent = False

    def _stroke_label(self, v: int):
        self.stroke_val.setText(f"{v / 10:+.1f} px" if v else "original")

    def set_decision(self, decision, profile: str, blur_sigma: float | None = None):
        if decision is None:
            self.decision.setText("")
            return
        prefix = f"Auto chose <b>{PROFILE_LABELS[decision.profile]}</b>: " if profile == "auto" else ""
        p = decision.params
        detail = ""
        if decision.profile == "natural":
            blur = ("no blur detected" if not blur_sigma or blur_sigma < 0.6
                    else f"blur measured σ={blur_sigma:.1f}px → deconvolved")
            detail = f"<br><span style='color:#94a3b8'>{blur} · AI letters · colours untouched</span>"
        elif decision.profile != "original":
            detail = (f"<br><span style='color:#94a3b8'>γ={p.gamma:.2f} · CLAHE {p.clahe_clip:.1f} · "
                      f"unsharp α={p.unsharp_amount:.2f}"
                      + (f" · Sauvola k={p.sauvola_k:.2f}" if decision.profile == "bw" else "") + "</span>")
        self.decision.setText(prefix + decision.reason + detail)

    def set_images(self, before, after):
        self.compare.set_images(before, after)

    def set_busy(self, busy: bool):
        self.compare.set_busy(busy)

    def reset_sliders(self):
        self._silent = True
        for k, (s, _) in self.sliders.items():
            s.setValue(DEFAULT_OVERRIDES[k])
        self.stroke.setValue(DEFAULT_OVERRIDES["stroke"])
        self.lines.setCurrentIndex(max(0, self.lines.findData(DEFAULT_OVERRIDES["lines"])))
        self.fingers.setChecked(True)
        self._silent = False
        self._emit_overrides()

    def overrides(self) -> dict:
        o = {k: s.value() for k, (s, _) in self.sliders.items()}
        o.update({"stroke": self.stroke.value(), "lines": self.lines.currentData() or "fade",
                  "fingers": self.fingers.isChecked()})
        return o

    def _emit_overrides(self, *_):
        if not self._silent:
            self.overrides_changed.emit(self.overrides())
