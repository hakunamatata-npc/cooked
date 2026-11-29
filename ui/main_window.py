"""Main window: camera -> review -> page strip -> PDF, with keyboard-first workflow."""
from __future__ import annotations

import itertools
import os
import subprocess
import sys
import time
import traceback

from PySide6.QtCore import QObject, QRunnable, QSettings, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
                               QDockWidget, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListView,
                               QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPushButton,
                               QSpinBox, QStackedWidget, QVBoxLayout, QWidget)

from core import pdf_exporter, pipeline
from core.auto_optimizer import PROFILE_LABELS
from core.camera_manager import CameraWorker
from core.condition_checker import AutoCaptureGate
from core.imgutils import make_thumb
from core.resources import default_output_dir, log_error
from ui.camera_view import CameraView, bgr_to_qimage
from ui.crop_editor import CropEditor
from ui.preview_panel import PreviewPanel
from ui.telemetry_panel import TelemetryPanel

NO_CAMERA = -1


# --------------------------------------------------------------------------- background tasks
class _TaskSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _Task(QRunnable):
    def __init__(self, tid: int, fn, args, signals: _TaskSignals):
        super().__init__()
        self.tid, self.fn, self.args, self.signals = tid, fn, args, signals

    def run(self):
        try:
            result = self.fn(*self.args)
        except Exception:  # noqa: BLE001 - forwarded to the GUI thread
            self.signals.failed.emit(self.tid, traceback.format_exc())
            return
        self.signals.finished.emit(self.tid, result)


# --------------------------------------------------------------------------- widgets
class PageStrip(QListWidget):
    order_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.ListMode)
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        self.setIconSize(QSize(84, 112))
        self.setSpacing(6)
        self.setFixedHeight(146)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setObjectName("pageStrip")

    def dropEvent(self, event):
        super().dropEvent(event)
        self.order_changed.emit()


def plural(n: int, word: str) -> str:
    """'1 page', '3 pages'."""
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


class Toast(QFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("toast")
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.button = QPushButton()
        self.button.setObjectName("toastButton")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 10, 10, 10)
        lay.addWidget(self.label, 1)
        lay.addWidget(self.button)
        self._action = None
        self.button.clicked.connect(self._run)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str, action_text: str | None = None, action=None, ms: int = 4000, kind: str = "info"):
        self.label.setText(text)
        self._action = action
        self.button.setVisible(bool(action_text))
        self.button.setText(action_text or "")
        self.setProperty("kind", kind)
        self.style().unpolish(self)
        self.style().polish(self)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self.timer.start(ms)

    def reposition(self):
        p = self.parentWidget()
        w = max(240, min(640, p.width() - 40))
        self.setFixedWidth(w)
        self.adjustSize()
        self.move((p.width() - w) // 2, p.height() - self.height() - 190)

    def _run(self):
        if self._action:
            self._action()
        self.hide()


# --------------------------------------------------------------------------- main window
def load_settings() -> QSettings:
    """ScanIn's settings. The app used to be called SchoolScanner: on the first start after the
    rename the old settings (student, subject, folder, crop mode, ...) are carried over once."""
    s = QSettings("ScanIn", "ScanIn")
    if not s.allKeys() and not s.value("migrated_from_schoolscanner", False, bool):
        old = QSettings("SchoolScanner", "SchoolScanner")
        old_default = os.path.join(os.path.dirname(default_output_dir()), "SchoolScanner")
        for k in old.allKeys():
            v = old.value(k)
            if k == "out_dir" and os.path.normcase(os.path.normpath(str(v))) == os.path.normcase(old_default):
                continue                              # the old default folder -> the new default (Documents\ScanIn)
            s.setValue(k, v)
        s.setValue("migrated_from_schoolscanner", True)
    return s


class MainWindow(QMainWindow):
    def __init__(self, camera_enabled: bool = True):
        super().__init__()
        self.setWindowTitle("ScanIn — Homework Scanner")
        self.resize(1440, 900)
        self.settings = load_settings()
        self.pool = QThreadPool.globalInstance()
        self._signals = _TaskSignals()
        self._signals.finished.connect(self._on_task_finished)
        self._signals.failed.connect(self._on_task_failed)
        self._callbacks: dict[int, tuple] = {}
        self._tid = itertools.count(1)

        self.pages: list[pipeline.ScanPage] = []
        self.current: pipeline.ScanPage | None = None
        self.editing = False
        self.mode = "camera"
        self.busy = False
        self.worker: CameraWorker | None = None
        self.camera_ok = False
        self.last_report = None
        self._last_capture = 0.0
        self._fps_t = time.perf_counter()
        self._fps_n = 0
        self._fps = 0.0
        self._live_t = 0.0
        self._import_queue: list[str] = []
        self._import_total = 0
        self._importing = False
        self._closing = False
        self._crop_for_new = False
        self.auto_gate = AutoCaptureGate(0.6)
        # "New student" bumps the session; results of work started before that are dropped.
        self._session = 0
        self._import_inflight = False              # one import task at a time keeps page order
        self._held_pages: list[pipeline.ScanPage] = []   # finished while the user was busy elsewhere
        self._awaiting_burst = False
        self._burst_session = 0
        self._retired_workers: list[CameraWorker] = []   # stopped cameras still inside their driver
        self._render_target: pipeline.ScanPage | None = None   # page of the pending slider edit
        self._exporting = False
        self._export_waiting = False               # Save pressed while an edit was still rendering
        self._saved_signature: tuple = ()
        self._saving_signature: tuple | None = None
        self.last_pdf: str | None = None

        self._build_ui()
        self.camera_view.show_outline = self.chk_outline.isChecked()
        self.camera_view.crop_mode = self.crop_mode()
        self._build_shortcuts()
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.timeout.connect(self._flush_pending_render)

        cam = int(self.settings.value("camera_index", 0)) if camera_enabled else NO_CAMERA
        self.cam_combo.setCurrentIndex(self.cam_combo.findData(cam))
        self._start_camera(cam)

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # top bar
        top = QHBoxLayout()
        brand = QLabel("ScanIn")
        brand.setObjectName("brand")
        top.addWidget(brand)
        sub = QLabel("Homework scanner")
        sub.setObjectName("dim")
        top.addWidget(sub)
        top.addStretch(1)
        self.cam_combo = QComboBox()
        for i in range(4):
            self.cam_combo.addItem(f"Camera {i}", i)
        self.cam_combo.addItem("No camera", NO_CAMERA)
        self.cam_combo.setToolTip("Choose the camera to scan with")
        self.cam_combo.activated.connect(lambda _i: self._start_camera(self.cam_combo.currentData()))
        top.addWidget(self.cam_combo)
        self.cam_status = QLabel("")
        self.cam_status.setObjectName("dim")
        top.addWidget(self.cam_status)
        self.btn_telemetry = QPushButton("Inspector")
        self.btn_telemetry.setToolTip("Show the measurements and processing steps for each page · T")
        self.btn_telemetry.setCheckable(True)
        self.btn_telemetry.toggled.connect(self._set_telemetry_visible)
        top.addWidget(self.btn_telemetry)
        root.addLayout(top)

        # stacked main area
        self.stack = QStackedWidget()
        cam_page = QWidget()
        cl = QVBoxLayout(cam_page)
        cl.setContentsMargins(0, 0, 0, 0)
        self.camera_view = CameraView()
        cl.addWidget(self.camera_view, 1)
        ctl = QHBoxLayout()
        self.btn_import = QPushButton("Import photos")
        self.btn_import.setToolTip("Scan photos from a phone, a digital camera or a memory card")
        self.btn_import.clicked.connect(self._import_photos)
        ctl.addWidget(self.btn_import)
        ctl.addSpacing(12)
        ctl.addWidget(QLabel("Page crop"))
        self.crop_combo = QComboBox()
        for label, key, tip in (
                ("Automatic", "auto", "Finds the page and crops it. Asks only when the edges are unclear."),
                ("Manual", "manual", "Opens the corner editor for every page, with the corners suggested."),
                ("Whole photo", "off", "Keeps the entire picture. It is still enhanced and straightened.")):
            self.crop_combo.addItem(label, key)
            self.crop_combo.setItemData(self.crop_combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        self.crop_combo.setToolTip("How each page is cropped")
        saved = self.settings.value("crop_mode", "auto")
        self.crop_combo.setCurrentIndex(max(0, self.crop_combo.findData(saved)))
        self.crop_combo.currentIndexChanged.connect(self._on_crop_mode)
        ctl.addWidget(self.crop_combo)
        self.chk_outline = QCheckBox("Show page outline")
        self.chk_outline.setToolTip("Draw the detected page edges on the live picture")
        self.chk_outline.setChecked(self.settings.value("show_outline", "true") == "true")
        self.chk_outline.toggled.connect(self._on_outline)
        ctl.addWidget(self.chk_outline)
        ctl.addStretch(1)
        self.chk_auto = QCheckBox("Auto capture")
        self.chk_auto.setToolTip("Capture automatically as soon as the banner turns green")
        self.chk_auto.setChecked(self.settings.value("auto_capture", "false") == "true")
        self.chk_auto.toggled.connect(lambda v: self.settings.setValue("auto_capture", "true" if v else "false"))
        ctl.addWidget(self.chk_auto)
        burst_label = QLabel("Burst")
        burst_label.setToolTip("Frames combined into one sharp, low-noise scan")
        ctl.addWidget(burst_label)
        self.spin_burst = QSpinBox()
        self.spin_burst.setToolTip(burst_label.toolTip())
        self.spin_burst.setRange(15, 20)
        self.spin_burst.setValue(int(self.settings.value("burst_frames", 18)))
        self.spin_burst.setSuffix(" frames")
        self.spin_burst.valueChanged.connect(lambda v: self.settings.setValue("burst_frames", v))
        ctl.addWidget(self.spin_burst)
        self.btn_capture = QPushButton("Capture")
        self.btn_capture.setToolTip("Scan the page · Space")
        self.btn_capture.setObjectName("capture")
        self.btn_capture.clicked.connect(self._capture)
        ctl.addWidget(self.btn_capture)
        cl.addLayout(ctl)
        self.stack.addWidget(cam_page)

        self.preview = PreviewPanel()
        self.preview.profile_changed.connect(self._on_profile)
        self.preview.overrides_changed.connect(self._on_overrides)
        self.preview.rotate_requested.connect(self._rotate)
        self.preview.rotate_by.connect(self._rotate_current_by)
        self.preview.recrop_requested.connect(self._open_crop)
        self.preview.retake_requested.connect(self._retake)
        self.preview.accept_requested.connect(self._accept)
        self.preview.delete_requested.connect(lambda: self._delete_page(self.current))
        self.stack.addWidget(self.preview)

        self.crop = CropEditor()
        self.crop.applied.connect(self._apply_crop)
        self.crop.cancelled.connect(self._cancel_crop)
        self.stack.addWidget(self.crop)
        root.addWidget(self.stack, 1)

        # page strip
        strip_row = QHBoxLayout()
        left = QVBoxLayout()
        self.pages_label = QLabel("No pages yet")
        self.pages_label.setObjectName("sectionTitle")
        left.addWidget(self.pages_label)
        self.btn_add = QPushButton("Add page")
        self.btn_add.setToolTip("Return to the camera and scan the next page")
        self.btn_add.clicked.connect(self._back_to_camera)
        left.addWidget(self.btn_add)
        rot_all = QHBoxLayout()
        b_l = QPushButton("\u21ba All")
        b_l.setToolTip("Rotate every page left (for the PDF)")
        b_l.clicked.connect(lambda: self._rotate_all(-90))
        b_r = QPushButton("\u21bb All")
        b_r.setToolTip("Rotate every page right (for the PDF)")
        b_r.clicked.connect(lambda: self._rotate_all(90))
        rot_all.addWidget(b_l)
        rot_all.addWidget(b_r)
        left.addLayout(rot_all)
        hint = QLabel("Drag to reorder.\nRight-click for options.")
        hint.setObjectName("dim")
        left.addWidget(hint)
        left.addStretch(1)
        strip_row.addLayout(left)
        self.strip = PageStrip()
        self.strip.order_changed.connect(self._sync_order)
        self.strip.itemDoubleClicked.connect(lambda it: self._edit_page(self._page_for_item(it)))
        self.strip.customContextMenuRequested.connect(self._strip_menu)
        strip_row.addWidget(self.strip, 1)
        root.addLayout(strip_row)

        # export bar
        bar = QFrame()
        bar.setObjectName("exportBar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(12, 8, 12, 8)
        self.ed_student = QLineEdit(self.settings.value("student", ""))
        self.ed_student.setPlaceholderText("Student name")
        self.ed_subject = QLineEdit(self.settings.value("subject", ""))
        self.ed_subject.setPlaceholderText("Subject")
        self.ed_title = QLineEdit(self.settings.value("title", "Homework"))
        self.ed_title.setPlaceholderText("Title")
        self.ed_student.setToolTip("Used in the file name of the PDF")
        self.ed_subject.setToolTip("Used in the file name of the PDF")
        self.ed_title.setToolTip("Used in the file name of the PDF")
        for ed in (self.ed_student, self.ed_subject, self.ed_title):
            ed.textChanged.connect(self._update_filename)
            bl.addWidget(ed)
        self.lbl_file = QLabel()
        self.lbl_file.setObjectName("mono")
        bl.addWidget(self.lbl_file, 1)
        self.out_dir = self.settings.value("out_dir", default_output_dir())
        btn_folder = QPushButton("Change folder…")
        btn_folder.setToolTip("Choose where PDFs are saved")
        btn_folder.clicked.connect(self._choose_folder)
        bl.addWidget(btn_folder)
        btn_open = QPushButton("Open folder")
        btn_open.setToolTip("Show the saved PDFs")
        btn_open.clicked.connect(lambda: self._open_folder(None))
        bl.addWidget(btn_open)
        btn_new = QPushButton("New student")
        btn_new.setToolTip("Clear all pages and start a new document")
        btn_new.clicked.connect(self._new_session)
        bl.addWidget(btn_new)
        self.btn_save = QPushButton("Save PDF")
        self.btn_save.setToolTip("Save all pages as one PDF · Ctrl+S")
        self.btn_save.setObjectName("primary")
        self.btn_save.clicked.connect(self._export_pdf)
        bl.addWidget(self.btn_save)
        root.addWidget(bar)
        self._update_filename()

        # telemetry dock
        self.telemetry = TelemetryPanel()
        self.dock = QDockWidget("Inspector", self)
        self.dock.setObjectName("telemetryDock")
        self.dock.setWidget(self.telemetry)
        self.dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock)
        self.dock.hide()
        self.dock.visibilityChanged.connect(self._on_dock_visibility)

        self.toast = Toast(central)

    def _build_shortcuts(self):
        def sc(keys, fn):
            for k in keys:
                QShortcut(QKeySequence(k), self, activated=fn)

        sc([Qt.Key.Key_Space], self._shortcut_capture)
        sc([Qt.Key.Key_Return, Qt.Key.Key_Enter], self._shortcut_accept)
        sc([Qt.Key.Key_R], self._shortcut_rotate)
        sc(["Shift+R"], self._shortcut_rotate_left)
        sc(["Ctrl+S"], self._export_pdf)
        sc([Qt.Key.Key_T], self._shortcut_telemetry)
        sc([Qt.Key.Key_Escape], self._shortcut_escape)

    # ------------------------------------------------------------------ helpers
    def _typing(self) -> bool:
        return isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox))

    def run_task(self, fn, *args, on_done=None, on_fail=None):
        tid = next(self._tid)
        self._callbacks[tid] = (on_done, on_fail)
        self.pool.start(_Task(tid, fn, args, self._signals))
        return tid

    def _on_task_finished(self, tid: int, result):
        on_done, _ = self._callbacks.pop(tid, (None, None))
        if on_done:
            on_done(result)

    def _on_task_failed(self, tid: int, tb: str):
        _, on_fail = self._callbacks.pop(tid, (None, None))
        log_error(tb, "(background task)")
        if on_fail:
            on_fail(tb)
        else:
            self.toast.show_message("Processing failed: " + tb.strip().splitlines()[-1], kind="error", ms=6000)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.toast.isVisible():
            self.toast.reposition()

    def _show_stack(self, mode: str):
        self.mode = mode
        self.stack.setCurrentIndex({"camera": 0, "review": 1, "crop": 2}[mode])
        if self.worker is not None:
            self.worker.set_paused(mode != "camera")

    # ------------------------------------------------------------------ camera
    def _retire_worker(self):
        """Stop the current camera without ever blocking for long on a stuck driver."""
        w, self.worker = self.worker, None
        if w is None:
            return
        w.stop()
        if self._awaiting_burst:                     # its burst will never be delivered now
            self._awaiting_burst = False
            self.busy = False
            self.camera_view.set_burst_progress(None)
        if not w.wait(3000):
            # Still inside open()/read() of the driver. Its daemon thread is abandoned; keep a
            # reference so the QObject is never deleted from that thread when it finally returns.
            self._retired_workers.append(w)
        self._retired_workers = [x for x in self._retired_workers if x.isRunning()]

    def _from_current_worker(self) -> bool:
        """Signals from a camera that was switched away from (and is still winding down) are ignored."""
        return self.worker is not None and self.sender() is self.worker

    def _start_camera(self, index):
        self._retire_worker()
        self.camera_ok = False
        if index is None or index == NO_CAMERA:
            self.cam_status.setText("Import only")
            self.camera_view.set_placeholder("No camera selected.\n\nUse Import photos to scan "
                                             "photos from a phone, a digital camera or a memory card.")
            return
        self.settings.setValue("camera_index", index)
        self.cam_status.setText("Connecting…")
        self.camera_view.set_placeholder(f"Opening camera {index}…")
        w = CameraWorker(index)
        w.set_page_checks(self.crop_mode() != "off")
        w.opened.connect(self._on_cam_opened)
        w.failed.connect(self._on_cam_failed)
        w.frame_ready.connect(self._on_frame)
        w.burst_progress.connect(self._on_burst_progress)
        w.burst_done.connect(self._on_burst_done)
        self.worker = w
        w.start()

    def _on_cam_opened(self, info: str):
        if not self._from_current_worker():
            return
        self.camera_ok = True
        self.cam_status.setText("● " + info)

    def _on_cam_failed(self, msg: str):
        if not self._from_current_worker():
            return
        self.camera_ok = False
        if self._awaiting_burst:                     # the camera died mid-burst: unblock capturing
            self._awaiting_burst = False
            self.busy = False
            self.camera_view.set_burst_progress(None)
        self.cam_status.setText("Camera unavailable")
        self.camera_view.set_placeholder(msg + "\n\nYou can still scan with Import photos.")

    def _on_frame(self, frame, report):
        if not self._from_current_worker():
            return
        self.worker.frame_consumed()
        if self.mode != "camera":
            return
        self.last_report = report
        self._fps_n += 1
        now = time.perf_counter()
        if now - self._fps_t > 1.0:
            self._fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
        auto = self.chk_auto.isChecked() and not self.busy
        fire = self.auto_gate.update(report)        # also re-arms once the page is changed
        self.camera_view.set_auto_progress(self.auto_gate.progress(report) if auto else 0.0)
        if not self.busy:
            self.camera_view.set_frame(frame, report)
        if auto and fire and now - self._last_capture > 1.5:
            self._capture()
        if self.dock.isVisible() and now - self._live_t > 0.2:
            self._live_t = now
            self.telemetry.update_live(report, self._fps)

    def _capture(self):
        if self.busy or self.mode != "camera":
            return
        if not self.camera_ok or self.worker is None:
            self.toast.show_message("No camera available. Use Import photos instead.", kind="error")
            return
        self.busy = True
        self._awaiting_burst = True
        self._burst_session = self._session
        self._last_capture = time.perf_counter()
        self.auto_gate.disarm()                      # same page must not be captured twice
        n = self.spin_burst.value()
        self.camera_view.set_auto_progress(0)
        self.camera_view.set_burst_progress(0, n)
        self.worker.request_burst(n)

    def _on_burst_progress(self, i: int, n: int):
        if self._from_current_worker():
            self.camera_view.set_burst_progress(i, n)

    def _on_burst_done(self, frames, report):
        if not self._from_current_worker():
            return
        self._awaiting_burst = False
        self.camera_view.set_burst_progress(None)
        if not frames:
            self.busy = False
            self.toast.show_message("The camera did not return any frames. Try again.", kind="error")
            return
        self.camera_view.set_overlay("Fusing burst · removing shadows…")
        hint = None
        if report is not None and report.corners is not None and report.confidence >= 0.12:
            hint = report.corners
        session = self._burst_session
        self.run_task(pipeline.process_burst, frames, 7, hint, self.crop_mode(),
                      on_done=lambda page: self._on_page_ready(page, session),
                      on_fail=self._on_capture_failed)

    def _on_capture_failed(self, tb: str):
        self.busy = False
        self.camera_view.set_overlay(None)
        self.toast.show_message("Could not process that capture: " + tb.strip().splitlines()[-1], kind="error", ms=6000)

    def _on_page_ready(self, page, session: int):
        self.busy = False
        self.camera_view.set_overlay(None)
        if session != self._session:
            return                                   # captured before "New student": not this student's
        self._present_or_hold(page)

    def _present_or_hold(self, page):
        """Show a freshly processed page, or keep it until the user is back on the camera screen
        (instead of yanking them out of the page they are editing)."""
        if self.mode == "camera":
            self._present_new_page(page)
        else:
            self._held_pages.append(page)

    def _resume_camera_work(self):
        """Back on the camera screen: show a page that finished meanwhile, else continue the import."""
        if self.mode != "camera":
            return
        if self._held_pages:
            self._present_new_page(self._held_pages.pop(0))
        elif self._importing:
            self._import_next()

    def _present_new_page(self, page):
        """Manual crop mode (or auto mode without a confident page) -> corner editor first."""
        if page.needs_manual_crop:
            self.current, self.editing = page, False
            self._crop_for_new = True
            self.crop.open(page.source, page.quad if page.detected else None)
            self._show_stack("crop")
            if page.crop_mode == "auto":
                self.toast.show_message("Page edges not found. Drag the corners onto the paper, then press Enter.",
                                        ms=4500)
        else:
            self._open_review(page, editing=False)

    # ------------------------------------------------------------------ crop mode / outline
    def crop_mode(self) -> str:
        return self.crop_combo.currentData() or "auto"

    def _on_crop_mode(self, _i):
        mode = self.crop_mode()
        self.settings.setValue("crop_mode", mode)
        if self.worker is not None:
            self.worker.set_page_checks(mode != "off")
        self.camera_view.crop_mode = mode                   # "off": whole picture is the scan area
        self.camera_view.show_outline = self.chk_outline.isChecked()
        self.chk_outline.setEnabled(mode != "off")
        self.camera_view.update()

    def _on_outline(self, on: bool):
        self.settings.setValue("show_outline", "true" if on else "false")
        self.camera_view.show_outline = on
        self.camera_view.update()

    # ------------------------------------------------------------------ review
    def _open_review(self, page, editing: bool):
        self._flush_pending_render()                 # a slider edit on the previous page still counts
        self.current, self.editing = page, editing
        self.preview.set_mode(editing)
        self.preview.set_controls(page.profile, page.overrides)
        self._refresh_preview()
        self._show_stack("review")
        self.telemetry.show_page(page)

    def _refresh_preview(self):
        p = self.current
        if p is None:
            return
        self.preview.set_images(p.before_image(), p.final_image())
        self.preview.set_decision(p.decision, p.profile, getattr(p, "blur_sigma", None))
        self.preview.set_busy(p.ui_rendering)

    def _kick_render(self, page):
        if page is self._render_target:              # this render picks up the pending slider edit
            self._render_timer.stop()
            self._render_target = None
        if page.ui_rendering:
            page.ui_dirty = True
            return
        page.ui_dirty = False
        page.ui_rendering = True
        if page is self.current:
            self.preview.set_busy(True)
        self.run_task(pipeline.render, page, on_done=lambda _r, pg=page: self._on_rendered(pg),
                      on_fail=lambda tb, pg=page: self._on_render_failed(pg, tb))

    def _flush_pending_render(self, keep_unaccepted: bool = True):
        """Start the debounced re-render of the last slider edit now, for the page it belongs to.

        The page is remembered when the slider moves, so leaving the review screen (Enter, Esc,
        another page) before the 150 ms debounce fires no longer drops the edit.
        ``keep_unaccepted=False`` skips the render for a new page that was not accepted (Retake).
        """
        self._render_timer.stop()
        page, self._render_target = self._render_target, None
        if page is not None and (keep_unaccepted or page in self.pages):
            self._kick_render(page)

    def _on_rendered(self, page):
        page.ui_rendering = False
        if page.ui_dirty:
            self._kick_render(page)
        else:
            if page is self.current:
                self._refresh_preview()
                self.telemetry.show_page(page)
            if page in self.pages:
                self._refresh_thumbs()
        self._maybe_resume_export()

    def _on_render_failed(self, page, tb):
        page.ui_rendering = False
        if page.ui_dirty:                            # settings changed while it ran: try those
            self._kick_render(page)
        else:
            if page is self.current:
                self.preview.set_busy(False)
            self.toast.show_message("Enhancement failed: " + tb.strip().splitlines()[-1], kind="error", ms=6000)
        self._maybe_resume_export()

    def _on_profile(self, key: str):
        if self.current is not None and key != self.current.profile:
            self.current.profile = key
            self._kick_render(self.current)

    def _on_overrides(self, ov: dict):
        if self.current is not None:
            if self._render_target is not None and self._render_target is not self.current:
                self._flush_pending_render()
            self.current.overrides = dict(ov)
            self._render_target = self.current
            self._render_timer.start(150)

    def _rotate(self):
        self._rotate_current_by(90)

    def _rotate_current_by(self, degrees: int):
        if self.current is not None:
            self._rotate_page(self.current, degrees)

    def _rotate_all(self, degrees: int):
        """Rotate every page in the strip (e.g. a whole notebook photographed sideways)."""
        if not self.pages:
            self.toast.show_message("No pages yet.", kind="error", ms=1800)
            return
        for pg in self.pages:
            pg.rotation = (pg.rotation + degrees) % 360
        self._refresh_thumbs()
        if self.current is not None:
            self._refresh_preview()
        self.toast.show_message(f"Rotated all {len(self.pages)} page(s) "
                                f"{'right' if degrees == 90 else 'left' if degrees == -90 else '180°'}.", ms=1800)

    def _open_crop(self):
        if self.current is not None:
            self._crop_for_new = False
            self.crop.open(self.current.source, self.current.quad)
            self._show_stack("crop")

    def _apply_crop(self, quad):
        if self.current is None:
            return
        self.current.set_quad(quad)
        self.current.detected = True
        new = getattr(self, "_crop_for_new", False)
        self._crop_for_new = False
        if new:
            self._open_review(self.current, editing=False)
        else:
            self._show_stack("review")
        self._kick_render(self.current)

    def _cancel_crop(self):
        """Cancel in the corner editor keeps the current (suggested) corners."""
        new = getattr(self, "_crop_for_new", False)
        self._crop_for_new = False
        if new and self.current is not None:
            self._open_review(self.current, editing=False)
        else:
            self._show_stack("review")

    def _accept(self):
        p = self.current
        if p is None:
            return
        if not self.editing:
            self.pages.append(p)
            self.toast.show_message(f"Page {len(self.pages)} added. Ready for the next page.", ms=2200)
        self._refresh_thumbs()
        self._back_to_camera()

    def _retake(self):
        self._back_to_camera()

    def _back_to_camera(self):
        self._flush_pending_render(keep_unaccepted=False)
        self.current, self.editing = None, False
        self._show_stack("camera")
        if self._held_pages or self._importing:      # show a waiting page / continue a paused import
            QTimer.singleShot(0, self._resume_camera_work)

    # ------------------------------------------------------------------ page strip
    def _page_for_item(self, item):
        pid = item.data(Qt.ItemDataRole.UserRole)
        return next((p for p in self.pages if p.id == pid), None)

    def _thumb_icon(self, page, number: int) -> QIcon:
        img = make_thumb(page.final_image(), 224)
        pm = QPixmap(168, 224)
        pm.fill(QColor(30, 41, 59))
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if img is not None:
            q = QPixmap.fromImage(bgr_to_qimage(img)).scaled(160, 216, Qt.AspectRatioMode.KeepAspectRatio,
                                                             Qt.TransformationMode.SmoothTransformation)
            painter.drawPixmap((168 - q.width()) // 2, (224 - q.height()) // 2, q)
        painter.setBrush(QColor(56, 189, 248))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(6, 6, 40, 40)
        painter.setPen(QColor(15, 23, 42))
        f = QFont(self.font())
        f.setBold(True)
        f.setPointSize(14)
        painter.setFont(f)
        painter.drawText(6, 6, 40, 40, Qt.AlignmentFlag.AlignCenter, str(number))
        painter.end()
        return QIcon(pm)

    def _refresh_thumbs(self):
        self.strip.clear()
        for i, p in enumerate(self.pages, 1):
            it = QListWidgetItem(self._thumb_icon(p, i), "")
            it.setData(Qt.ItemDataRole.UserRole, p.id)
            label = PROFILE_LABELS.get(p.decision.profile if p.decision else "auto", "")
            it.setToolTip(f"Page {i} · {label}\nDouble-click to edit")
            it.setSizeHint(QSize(92, 120))
            self.strip.addItem(it)
        self.pages_label.setText(plural(len(self.pages), "page") if self.pages else "No pages yet")

    def _sync_order(self):
        ids = [self.strip.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.strip.count())]
        by_id = {p.id: p for p in self.pages}
        self.pages = [by_id[i] for i in ids if i in by_id]
        QTimer.singleShot(0, self._refresh_thumbs)

    def _strip_menu(self, pos):
        item = self.strip.itemAt(pos)
        if item is None:
            return
        page = self._page_for_item(item)
        m = QMenu(self)
        m.addAction("Edit page", lambda: self._edit_page(page))
        m.addAction("Adjust corners", lambda: (self._edit_page(page), self._open_crop()))
        m.addAction("\u21bb  Rotate right", lambda: self._rotate_page(page, 90))
        m.addAction("\u21ba  Rotate left", lambda: self._rotate_page(page, -90))
        m.addAction("Rotate 180\u00b0", lambda: self._rotate_page(page, 180))
        m.addSeparator()
        m.addAction("Delete page", lambda: self._delete_page(page))
        m.exec(self.strip.mapToGlobal(pos))

    def _edit_page(self, page):
        if page is not None:
            self._open_review(page, editing=True)

    def _rotate_page(self, page, degrees: int = 90):
        page.rotation = (page.rotation + degrees) % 360
        if page in self.pages:
            self._refresh_thumbs()
        if page is self.current:
            self._refresh_preview()

    def _delete_page(self, page):
        if page in self.pages:
            self.pages.remove(page)
            self._refresh_thumbs()
            self.toast.show_message("Page deleted.", ms=1800)
        if page is self.current:
            self._back_to_camera()

    # ------------------------------------------------------------------ import
    def _import_photos(self):
        if self.busy and not self._importing:
            self.toast.show_message("Please wait — the last capture is still being processed.", kind="error")
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Import photos", self.settings.value("import_dir", ""),
                                                "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)")
        if not files:
            return
        self.settings.setValue("import_dir", os.path.dirname(files[0]))
        if self._importing:                          # queue behind the running batch, keep the order
            self._import_queue.extend(files)
            self._import_total += len(files)
            self.toast.show_message(f"Added {plural(len(files), 'photo')} to the import in progress.")
            return
        self._import_queue = list(files)
        self._import_total = len(files)
        self._importing = True
        self._import_next()

    def _import_next(self):
        # Exactly one photo is processed at a time, so pages arrive in the order they were
        # picked. Re-entry (e.g. "+ Add page" or Esc during an import) must not start another.
        if self.mode != "camera" or self._import_inflight or self._held_pages:
            return                                   # resumed by _resume_camera_work / the running task
        if not self._import_queue:
            if self._importing:
                self._importing = False
                self.busy = False
                self.camera_view.set_overlay(None)
                self._refresh_thumbs()
                self.toast.show_message(f"Imported {plural(self._import_total, 'photo')}. "
                                        "Double-click a page to adjust it.")
            return
        self._import_inflight = True
        self.busy = True
        path = self._import_queue.pop(0)
        done = self._import_total - len(self._import_queue)
        self.camera_view.set_overlay(f"Importing {done}/{self._import_total}…")
        mode = self.crop_mode()
        session = self._session

        def job(p=path):
            img = pipeline.read_image(p)
            if img is None:
                raise ValueError(f"Cannot read {os.path.basename(p)}")
            return pipeline.process_image(img, os.path.basename(p), mode)

        def finished():
            self._import_inflight = False
            self.busy = False
            self.camera_view.set_overlay(None)

        def ok(page):
            finished()
            if session != self._session:             # "New student" was pressed meanwhile
                self._import_next()
                return
            if page.needs_manual_crop:
                self._present_or_hold(page)          # import resumes after Accept / Retake
            else:
                self.pages.append(page)
                self._refresh_thumbs()
                self._import_next()

        def fail(tb):
            finished()
            if session == self._session:
                self.toast.show_message(tb.strip().splitlines()[-1], kind="error")
            self._import_next()

        self.run_task(job, on_done=ok, on_fail=fail)

    # ------------------------------------------------------------------ export
    def _update_filename(self):
        for key, ed in (("student", self.ed_student), ("subject", self.ed_subject), ("title", self.ed_title)):
            self.settings.setValue(key, ed.text())
        self.lbl_file.setText(pdf_exporter.build_filename(self.ed_student.text(), self.ed_subject.text(),
                                                          self.ed_title.text()))

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Save PDFs to", self.out_dir)
        if d:
            self.out_dir = d
            self.settings.setValue("out_dir", d)

    def _export_pdf(self):
        if self._exporting or self._export_waiting:
            return                                   # Ctrl+S pressed again while saving
        if self.mode == "review" and self.current is not None and not self.editing:
            self.pages.append(self.current)
            self._refresh_thumbs()
            self._back_to_camera()
        if not self.pages:
            self.toast.show_message("Scan at least one page first.", kind="error")
            return
        # Every page must show its latest settings: start the debounced slider edit now, re-render
        # pages whose result is behind their settings, then wait for running renders to finish.
        self._flush_pending_render()
        for p in self.pages:
            if p.is_stale and not p.ui_rendering:
                self._kick_render(p)
        if any(p.ui_rendering for p in self.pages):
            self._export_waiting = True
            self.btn_save.setEnabled(False)
            self.toast.show_message("Applying your last change, then saving…", ms=2500)
            return
        self._start_export()

    def _maybe_resume_export(self):
        if self._export_waiting and not any(p.ui_rendering for p in self.pages):
            self._export_waiting = False
            self._start_export()

    def _start_export(self):
        if not self.pages:
            self.btn_save.setEnabled(True)
            return
        try:
            os.makedirs(self.out_dir, exist_ok=True)
        except OSError as exc:
            self.btn_save.setEnabled(True)
            self.toast.show_message(f"Cannot create the output folder: {exc}. Choose another with Change folder.",
                                    kind="error", ms=7000)
            return
        path = pdf_exporter.unique_path(os.path.join(self.out_dir, self.lbl_file.text()))
        images = [p.final_image() if p.result is not None else p.source for p in self.pages]
        signature = self._saving_signature = self._signature()
        self._exporting = True
        self.btn_save.setEnabled(False)

        def done(info):
            self._exporting, self._saving_signature = False, None
            self._saved_signature = signature
            self.btn_save.setEnabled(True)
            self.last_pdf = info["path"]
            self.toast.show_message(f"Saved {plural(info['pages'], 'page')} to {os.path.basename(info['path'])}, "
                                    f"{info['bytes'] / 1024 / 1024:.1f} MB", "Open folder",
                                    lambda: self._open_folder(info["path"]), ms=7000, kind="ok")

        def fail(tb):
            self._exporting, self._saving_signature = False, None
            self.btn_save.setEnabled(True)
            self.toast.show_message("Could not save the PDF: " + tb.strip().splitlines()[-1], kind="error", ms=7000)

        self.run_task(pdf_exporter.export_pdf, images, path, on_done=done, on_fail=fail)

    def _signature(self) -> tuple:
        """What a saved PDF would contain: pages, their order, rotation and settings."""
        return tuple((p.id, p.rotation, p.settings_key()) for p in self.pages)

    def has_unsaved_pages(self) -> bool:
        sig = self._signature()
        return bool(self.pages) and sig != self._saved_signature and sig != self._saving_signature

    def _open_folder(self, file_path):
        folder = self.out_dir
        os.makedirs(folder, exist_ok=True)
        try:
            if file_path and sys.platform.startswith("win"):
                subprocess.Popen(["explorer", "/select,", os.path.normpath(file_path)])
            elif sys.platform.startswith("win"):
                os.startfile(folder)  # noqa: S606 - opens Explorer
            else:
                subprocess.Popen(["xdg-open", folder])
        except OSError as exc:
            self.toast.show_message(f"Cannot open folder: {exc}", kind="error")

    def _new_session(self):
        if self.pages:
            r = QMessageBox.question(self, "New student", f"Clear {plural(len(self.pages), 'scanned page')} "
                                     "and start over?\nSave the PDF first if you still need it.")
            if r != QMessageBox.StandardButton.Yes:
                return
        # Work still running for the previous student must not land in the next student's PDF.
        self._session += 1
        self._import_queue.clear()
        self._importing = False
        self._held_pages.clear()
        if self._export_waiting:
            self._export_waiting = False
            self.btn_save.setEnabled(True)
        self.pages.clear()
        self._refresh_thumbs()
        self.ed_student.clear()
        self._back_to_camera()
        self.ed_student.setFocus()

    # ------------------------------------------------------------------ shortcuts
    def _shortcut_capture(self):
        if not self._typing() and self.mode == "camera":
            self._capture()

    def _shortcut_accept(self):
        if self._typing():
            return
        if self.mode == "review":
            self._accept()
        elif self.mode == "crop":
            self.crop.btn_apply.click()

    def _shortcut_rotate(self):
        if not self._typing() and self.mode == "review":
            self._rotate()

    def _shortcut_rotate_left(self):
        if not self._typing() and self.mode == "review":
            self._rotate_current_by(-90)

    def _shortcut_telemetry(self):
        if not self._typing():
            self.btn_telemetry.toggle()

    def _shortcut_escape(self):
        if self.mode == "crop":
            self._cancel_crop()
        elif self.mode == "review":
            self._back_to_camera()

    def _on_dock_visibility(self, visible: bool):
        # Also fires while the window is being destroyed (button may already be gone).
        if self._closing:
            return
        try:
            self.btn_telemetry.setChecked(visible)
        except RuntimeError:
            pass

    def _set_telemetry_visible(self, visible: bool):
        self.dock.setVisible(visible)
        if visible and self.current is not None:
            self.telemetry.show_page(self.current)
        elif visible and self.pages:
            self.telemetry.show_page(self.pages[-1])

    # ------------------------------------------------------------------ lifecycle
    def add_page(self, page):
        """Programmatic page add (self-test / smoke test)."""
        self.pages.append(page)
        self._refresh_thumbs()

    def closeEvent(self, e):
        if self.has_unsaved_pages() and not os.environ.get("SCANIN_NO_DIALOGS"):
            n = len(self.pages)
            r = QMessageBox.question(self, "Unsaved pages",
                                     f"{plural(n, 'scanned page')} {'has' if n == 1 else 'have'} not been "
                                     f"saved as a PDF.\nClose anyway and lose {'it' if n == 1 else 'them'}?",
                                     QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                                     QMessageBox.StandardButton.Cancel)
            if r != QMessageBox.StandardButton.Discard:
                e.ignore()
                return
        self._closing = True
        try:
            self.dock.visibilityChanged.disconnect(self._on_dock_visibility)
        except (RuntimeError, TypeError):
            pass
        self._retire_worker()                        # a stuck driver is abandoned, never awaited forever
        self.pool.waitForDone(5000)
        super().closeEvent(e)
