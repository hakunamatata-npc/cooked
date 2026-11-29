"""Before/After split view, enhancement presets and manual override sliders."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QSlider, QVBoxLayout, QWidget)

from core.auto_optimizer import DEFAULT_OVERRIDES, PROFILE_DESCRIPTIONS, PROFILE_LABELS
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
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Processing page…" if self._busy else "")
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
            for label, lx, show in (("Before", t.x() + 10, self._split > 0.12), ("After", t.right() - 80, self._split < 0.88)):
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
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, "Updating…")
        p.end()


def _signed(v: int) -> str:
    return f"+{v}" if v > 0 else (f"\u2212{-v}" if v < 0 else "0")


# key, label, range, tooltip, value text
ADJUSTMENTS = [
    ("ai", "AI sharpening", (0, 100), "Offline AI that removes blur and makes handwriting crisper",
     lambda v: f"{v}%"),
    ("brightness", "Brightness", (-100, 100), "Lighten or darken the whole page", _signed),
    ("contrast", "Contrast", (-100, 100), "More or less difference between ink and paper", _signed),
    ("sharpness", "Sharpness", (0, 200), "Crisper or softer edges", lambda v: f"{v}%"),
    ("shadow", "Even lighting", (0, 100), "How strongly shadows and uneven light are removed",
     lambda v: f"{v}%"),
]
LINE_OPTIONS = [("Thin and light", "thin"), ("Faded", "fade"), ("Hidden", "remove"), ("As photographed", "keep")]


def _ink_text(v: int) -> str:
    if v == 0:
        return "Original"
    return f"{'+' if v > 0 else chr(0x2212)}{abs(v) / 10:.1f} px"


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
        sl.setContentsMargins(16, 16, 16, 16)
        sl.setSpacing(8)

        sl.addWidget(self._title("Scan mode"))
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.profile_buttons = {}
        for key in ("natural", "auto", "color", "pencil", "original"):
            b = QPushButton(PROFILE_LABELS[key])
            b.setCheckable(True)
            b.setObjectName("preset")
            b.setToolTip(PROFILE_DESCRIPTIONS[key])
            self.group.addButton(b)
            self.profile_buttons[key] = b
            sl.addWidget(b)
            b.clicked.connect(lambda _=False, k=key: self.profile_changed.emit(k))

        self.decision = QLabel("")
        self.decision.setWordWrap(True)
        self.decision.setObjectName("decision")
        sl.addWidget(self.decision)

        sl.addSpacing(8)
        sl.addWidget(self._title("Adjustments"))
        self.sliders: dict[str, tuple[QSlider, QLabel]] = {}
        self._formats: dict[str, callable] = {}
        for key, label, (lo, hi), tip, fmt in ADJUSTMENTS:
            s, val = self._slider_row(sl, label, tip, lo, hi, DEFAULT_OVERRIDES[key], fmt)
            self.sliders[key] = (s, val)
            self._formats[key] = fmt
        # ink thickness: tenths of a pixel, negative = thinner handwriting
        self.stroke, self.stroke_val = self._slider_row(sl, "Ink thickness", "Make the handwriting thinner or bolder",
                                                        -20, 20, DEFAULT_OVERRIDES["stroke"], _ink_text)

        lines_row = QHBoxLayout()
        lines_label = QLabel("Notebook lines")
        lines_label.setToolTip("How the ruled or squared lines of the notebook appear")
        lines_row.addWidget(lines_label)
        self.lines = QComboBox()
        for label, key in LINE_OPTIONS:
            self.lines.addItem(label, key)
        self.lines.setToolTip(lines_label.toolTip())
        self.lines.currentIndexChanged.connect(self._emit_overrides)
        lines_row.addWidget(self.lines, 1)
        sl.addLayout(lines_row)
        self.fingers = QCheckBox("Remove fingers")
        self.fingers.setToolTip("Fingers holding the page are replaced with blank paper")
        self.fingers.setChecked(bool(DEFAULT_OVERRIDES["fingers"]))
        self.fingers.toggled.connect(self._emit_overrides)
        sl.addWidget(self.fingers)
        reset = QPushButton("Reset all")
        reset.setObjectName("subtle")
        reset.setToolTip("Restore all adjustments to their defaults")
        reset.clicked.connect(self.reset_sliders)
        sl.addWidget(reset)
        sl.addStretch(1)

        # page actions stay visible at the bottom, whatever the scroll position
        actions = QFrame()
        actions.setObjectName("actionBar")
        al = QVBoxLayout(actions)
        al.setContentsMargins(16, 12, 16, 14)
        al.setSpacing(8)

        self.btn_crop = QPushButton("Adjust corners")
        self.btn_crop.setToolTip("Move the four page corners")
        self.btn_rotate_left = QPushButton("\u21ba Left")
        self.btn_rotate_left.setToolTip("Rotate 90\u00b0 counter-clockwise \u00b7 Shift+R")
        self.btn_rotate = QPushButton("\u21bb Right")
        self.btn_rotate.setToolTip("Rotate 90\u00b0 clockwise \u00b7 R")
        self.btn_rotate_180 = QPushButton("180\u00b0")
        self.btn_rotate_180.setToolTip("Turn the page upside down")
        self.btn_retake = QPushButton("Retake")
        self.btn_retake.setToolTip("Discard this page and capture it again · Esc")
        self.btn_delete = QPushButton("Delete page")
        self.btn_delete.setObjectName("danger")
        self.btn_delete.setToolTip("Remove this page from the document")
        self.btn_accept = QPushButton("Accept page")
        self.btn_accept.setObjectName("primary")
        al.addWidget(self.btn_crop)
        top = QHBoxLayout()
        for b in (self.btn_rotate_left, self.btn_rotate, self.btn_rotate_180):
            top.addWidget(b)
        al.addLayout(top)
        self.btn_rotate_left.clicked.connect(lambda: self.rotate_by.emit(-90))
        self.btn_rotate_180.clicked.connect(lambda: self.rotate_by.emit(180))
        row = QHBoxLayout()
        row.addWidget(self.btn_retake)
        row.addWidget(self.btn_delete)
        al.addLayout(row)
        al.addWidget(self.btn_accept)
        self.btn_crop.clicked.connect(self.recrop_requested.emit)
        self.btn_rotate.clicked.connect(self.rotate_requested.emit)
        self.btn_retake.clicked.connect(self.retake_requested.emit)
        self.btn_delete.clicked.connect(self.delete_requested.emit)
        self.btn_accept.clicked.connect(self.accept_requested.emit)
        self.set_mode(False)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        column = QWidget()
        column.setFixedWidth(318)
        cl = QVBoxLayout(column)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        cl.addWidget(scroll, 1)
        cl.addWidget(actions)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.compare, 1)
        lay.addWidget(column)
        self._silent = False

    @staticmethod
    def _title(text: str) -> QLabel:
        lab = QLabel(text.upper())
        lab.setObjectName("sectionTitle")
        return lab

    def _slider_row(self, layout, label: str, tip: str, lo: int, hi: int, value: int, fmt):
        """Name and current value on one line, the slider underneath."""
        head = QHBoxLayout()
        name = QLabel(label)
        name.setToolTip(tip)
        val = QLabel(fmt(value))
        val.setObjectName("value")
        val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(name)
        head.addStretch(1)
        head.addWidget(val)
        s = QSlider(Qt.Orientation.Horizontal)
        s.setRange(lo, hi)
        s.setValue(value)
        s.setToolTip(tip)
        s.valueChanged.connect(lambda v, lab=val, f=fmt: lab.setText(f(v)))
        s.valueChanged.connect(self._emit_overrides)
        layout.addLayout(head)
        layout.addWidget(s)
        return s, val

    # ------------------------------------------------------------------ API
    def set_mode(self, editing: bool):
        self.btn_retake.setVisible(not editing)
        self.btn_delete.setVisible(editing)
        self.btn_accept.setText("Save changes" if editing else "Accept page")
        self.btn_accept.setToolTip("Keep these changes · Enter" if editing
                                   else "Add this page and capture the next one · Enter")

    def set_controls(self, profile: str, overrides: dict):
        self._silent = True
        self.profile_buttons[profile].setChecked(True)
        for k, (s, lab) in self.sliders.items():
            s.setValue(int(overrides.get(k, DEFAULT_OVERRIDES[k])))
            lab.setText(self._formats[k](s.value()))
        self.stroke.setValue(int(overrides.get("stroke", DEFAULT_OVERRIDES["stroke"])))
        self.stroke_val.setText(_ink_text(self.stroke.value()))
        idx = self.lines.findData(overrides.get("lines", DEFAULT_OVERRIDES["lines"]))
        self.lines.setCurrentIndex(max(0, idx))
        self.fingers.setChecked(bool(overrides.get("fingers", DEFAULT_OVERRIDES["fingers"])))
        self._silent = False

    def set_decision(self, decision, profile: str, blur_sigma: float | None = None):
        if decision is None:
            self.decision.setText("")
            return
        if profile == "auto":
            text = f"Auto selected <b>{PROFILE_LABELS[decision.profile]}</b>. {decision.reason}"
        else:
            text = PROFILE_DESCRIPTIONS.get(decision.profile, "") + "."
        if decision.profile == "natural":
            blur = ("No blur detected" if not blur_sigma or blur_sigma < 0.6
                    else f"Blur measured ({blur_sigma:.1f} px) and removed")
            text += f"<br><span style='color:#94a3b8'>{blur} \u00b7 AI-sharpened handwriting</span>"
        self.decision.setText(text)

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
        self.fingers.setChecked(bool(DEFAULT_OVERRIDES["fingers"]))
        self._silent = False
        self._emit_overrides()

    def overrides(self) -> dict:
        o = {k: s.value() for k, (s, _) in self.sliders.items()}
        o.update({"stroke": self.stroke.value(), "lines": self.lines.currentData() or "thin",
                  "fingers": self.fingers.isChecked()})
        return o

    def _emit_overrides(self, *_):
        if not self._silent:
            self.overrides_changed.emit(self.overrides())
