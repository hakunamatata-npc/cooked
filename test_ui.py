"""Offscreen GUI regression tests: main-window workflow, camera thread, error dialogs.

    python test_ui.py        # exits 0 when every check passes

Runs the real widgets on Qt's "offscreen" platform with synthetic photos and a fake camera,
so no webcam or display is needed. Settings, PDFs and the error log go to a temp folder.
Each section is isolated: an exception is reported as a FAIL and the next section still runs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.pop("SCHOOLSCANNER_NO_DIALOGS", None)      # dialogs are intercepted below instead
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
TMP = tempfile.mkdtemp(prefix="schoolscanner_ui_")
os.chdir(TMP)                                         # scanner_error.log is written here

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QEventLoop, QObject, QSettings, QThread, QTimer, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QWidget  # noqa: E402

from core import camera_manager, pdf_exporter, pipeline, synthetic  # noqa: E402
from core.condition_checker import ConditionChecker  # noqa: E402
from ui import main_window as mw  # noqa: E402
from ui.telemetry_panel import TelemetryPanel  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []
app = QApplication([])

# Never touch the real user settings / registry: every window gets a fresh INI file.
_settings_n = [0]


def _temp_settings(*_args, **_kw):
    _settings_n[0] += 1
    return QSettings(os.path.join(TMP, f"settings{_settings_n[0]}.ini"), QSettings.Format.IniFormat)


mw.QSettings = _temp_settings

# Modal dialogs would block a headless run: answer them programmatically.
ANSWERS: dict[str, QMessageBox.StandardButton] = {}
QUESTIONS: list[str] = []


def _fake_question(_parent, title, _text, *_a, **_k):
    QUESTIONS.append(title)
    return ANSWERS.get(title, QMessageBox.StandardButton.Yes)


QMessageBox.question = staticmethod(_fake_question)
_REAL_OPEN_CAMERA = camera_manager.open_camera


def check(name: str, ok: bool, detail: str = ""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def section(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001 - keep going, report it as a failure
        check(f"{fn.__name__} ran to completion", False, traceback.format_exc().strip().splitlines()[-1])


def pump(seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.005)


def wait_until(cond, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(cond())


def scene(seed: int, size=(1920, 1080)) -> np.ndarray:
    page, _ = synthetic.render_page(seed=seed)
    s, _ = synthetic.make_scene(page, seed=seed, shadow=False, frame_size=size)
    return np.clip(s + np.random.default_rng(seed).normal(0, 4, s.shape), 0, 255).astype(np.uint8)


def photo_files(prefix: str, seeds, big_first: bool = False) -> list[str]:
    files = []
    for i, seed in enumerate(seeds):
        f = os.path.join(TMP, f"{prefix}{i + 1}.jpg")
        cv2.imwrite(f, scene(seed, (4000, 3000) if big_first and i == 0 else (1920, 1080)))
        files.append(f)
    return files


def new_window() -> mw.MainWindow:
    win = mw.MainWindow(camera_enabled=False)
    win.out_dir = os.path.join(TMP, "pdf")
    win.crop_combo.setCurrentIndex(win.crop_combo.findData("auto"))
    win.show()
    return win


def idle(win, timeout: float = 90) -> bool:
    """All background work of the window finished (imports, renders, exports)."""
    return wait_until(lambda: win.pool.activeThreadCount() == 0 and not win._importing
                      and not any(p.ui_rendering for p in win.pages), timeout)


def dispose(win):
    ANSWERS["Unsaved pages"] = QMessageBox.StandardButton.Discard
    idle(win, 30)
    win.close()
    win.deleteLater()
    pump(0.05)


def import_via_dialog(win, files):
    real = QFileDialog.getOpenFileNames
    QFileDialog.getOpenFileNames = staticmethod(lambda *a, **k: (list(files), ""))
    try:
        win.btn_import.click()
    finally:
        QFileDialog.getOpenFileNames = real


def error_log() -> str:
    path = os.path.join(TMP, "scanner_error.log")
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


class FakeCap:
    """cv2.VideoCapture stand-in: a page on a desk at ~60 fps, slightly different every frame."""

    def __init__(self, seed: int = 71):
        base = scene(seed, (1280, 720)).astype(np.int16)
        rng = np.random.default_rng(seed)
        self.frames = [np.clip(base + rng.normal(0, 3, base.shape), 0, 255).astype(np.uint8) for _ in range(4)]
        self.i = 0

    def read(self):
        time.sleep(1 / 60)
        self.i += 1
        return True, self.frames[self.i % 4].copy()

    def release(self):
        pass


class Receiver(QObject):
    def __init__(self, worker):
        super().__init__()
        self.worker, self.frames, self.failures = worker, 0, []
        worker.frame_ready.connect(self.on_frame)
        worker.failed.connect(self.on_failed)

    def on_frame(self, _frame, _report):
        self.frames += 1
        self.worker.frame_consumed()

    def on_failed(self, msg):
        self.failures.append(msg)


# --------------------------------------------------------------------------- sections
def test_telemetry():
    print("\n[1] Judge Mode telemetry without a page")
    panel = TelemetryPanel()
    page, _ = synthetic.render_page(seed=1)
    cases = {"empty desk": (synthetic.make_scene(page, seed=1, with_page=False)[0], True, "no page found"),
             "crop Off": (synthetic.make_scene(page, seed=1, shadow=False)[0], False, "crop off")}
    for name, (sc, page_checks, expect) in cases.items():
        cc = ConditionChecker()
        cc.page_checks = page_checks
        rep = cc.analyze(np.clip(sc, 0, 255).astype(np.uint8))
        try:
            panel.update_live(rep, 30.0)
            shown, err = panel.live.values["tilt"].text(), ""
        except Exception as exc:  # noqa: BLE001
            shown, err = "", f"{type(exc).__name__}: {exc}"
        check(f"live inspector handles '{name}'", not err and expect in shown, err or f"tilt shows {shown!r}")


def test_error_dialogs():
    print("\n[2] Error dialogs (excepthook)")
    import main as app_main
    saved = sys.excepthook, threading.excepthook, QMessageBox.critical
    calls = {"n": 0, "depth": 0, "max": 0, "gui": []}

    def fake_critical(*_a, **_k):                    # behaves like a modal dialog left open 0.8 s
        calls["n"] += 1
        calls["gui"].append(threading.current_thread() is threading.main_thread())
        calls["depth"] += 1
        calls["max"] = max(calls["max"], calls["depth"])
        loop = QEventLoop()
        QTimer.singleShot(800, loop.quit)
        loop.exec()
        calls["depth"] -= 1

    win = QWidget()
    win.show()
    QMessageBox.critical = staticmethod(fake_critical)
    app_main.install_excepthook()
    try:
        class Emitter(QThread):                      # like the camera feeding a slot at 5 Hz
            tick = Signal()

            def run(self):
                for _ in range(10):
                    self.tick.emit()
                    self.msleep(200)

        class Raiser(QObject):
            def on_tick(self):
                raise KeyError("tilt_deg (simulated)")

        r, e = Raiser(), Emitter()
        e.tick.connect(r.on_tick)
        e.start()
        pump(3.0)
        e.wait()
        check("a repeating error opens one dialog, not a stack", calls["n"] == 1 and calls["max"] == 1,
              f"{calls['n']} dialogs, {calls['max']} stacked at once")

        calls.update(n=0, gui=[])

        def boom():
            raise RuntimeError("simulated error on a Python thread")
        threading.Thread(target=boom).start()
        wait_until(lambda: calls["n"] >= 1 and calls["depth"] == 0, 5)   # one dialog at a time

        class Crasher(QThread):
            def run(self):
                raise RuntimeError("simulated error escaping QThread.run")
        c = Crasher()
        c.start()
        c.wait()
        wait_until(lambda: calls["n"] >= 2 and calls["depth"] == 0, 5)
        check("background-thread errors: dialog opened on the GUI thread only",
              calls["n"] == 2 and all(calls["gui"]), f"dialogs {calls['n']}, on GUI thread: {calls['gui']}")
        log = error_log()
        check("errors are logged", "tilt_deg (simulated)" in log and "Python thread" in log
              and "escaping QThread.run" in log, os.path.join(TMP, "scanner_error.log"))
    finally:
        sys.excepthook, threading.excepthook = saved[0], saved[1]
        QMessageBox.critical = saved[2]
        win.close()


def test_camera_worker():
    print("\n[3] Camera thread (fake camera)")
    camera_manager.open_camera = lambda index, *a, **k: (FakeCap(), "fake 1280×720")
    w = camera_manager.CameraWorker(0)
    rec = Receiver(w)
    w.start()
    try:
        check("live frames arrive", wait_until(lambda: rec.frames >= 10, 15), f"{rec.frames} frames")

        real_analyze, glitches = w.checker.analyze, [0]

        def flaky(frame):
            if glitches[0] < 5:
                glitches[0] += 1
                raise RuntimeError("simulated glitch in live frame analysis")
            return real_analyze(frame)
        w.checker.analyze = flaky
        n0 = rec.frames
        ok = wait_until(lambda: glitches[0] == 5 and rec.frames >= n0 + 10, 15)
        check("a failing frame does not kill the live preview", ok and w.isRunning() and not rec.failures,
              f"{rec.frames - n0} frames after 5 failing ones; logged: {'live frame analysis' in error_log()}")
        w.checker.analyze = real_analyze

        old_interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-5)                 # make thread interleavings as likely as possible
        n0, t_end, i = rec.frames, time.time() + 2.0, 0
        try:
            while time.time() < t_end:              # crop-mode changes / pause-resume from the GUI thread
                w.set_page_checks(i % 2 == 0)
                w.set_paused(False)
                i += 1
                if i % 20 == 0:
                    app.processEvents()
        finally:
            sys.setswitchinterval(old_interval)
        ok = wait_until(lambda: rec.frames >= n0 + 20, 10)
        check("checker resets from the GUI thread cannot crash the camera thread",
              ok and w.isRunning() and "IndexError" not in error_log(), f"{i} resets, {rec.frames - n0} frames")

        w.checker.analyze = lambda f: (_ for _ in ()).throw(RuntimeError("permanently broken"))
        check("persistent analysis failure is reported to the UI", wait_until(lambda: bool(rec.failures), 10),
              repr(rec.failures[:1]))
    finally:
        w.stop()
        w.wait(3000)

    # Through the main window: capture works, and a camera switch mid-burst does not leave it stuck.
    win = new_window()
    try:
        win._start_camera(0)
        ok = wait_until(lambda: win.camera_ok and win.last_report is not None, 15)
        win._capture()
        got = wait_until(lambda: win.mode in ("review", "crop"), 60)
        check("burst capture from the camera reaches review", ok and got,
              f"mode={win.mode} captured={win.current.fusion_stats.get('captured') if win.current else None}")
        win._back_to_camera()
        wait_until(lambda: not win.busy, 30)
        win._capture()
        win._start_camera(mw.NO_CAMERA)             # switch camera while the burst is being captured
        pump(0.3)
        check("switching camera mid-burst does not leave capture blocked", not win.busy, f"busy={win.busy}")
    finally:
        camera_manager.open_camera = _REAL_OPEN_CAMERA
        dispose(win)


def test_stuck_driver():
    print("\n[4] Camera driver that never returns")
    child = textwrap.dedent(f"""
        import os, sys, time
        os.environ["QT_QPA_PLATFORM"] = "offscreen"; os.environ["SCHOOLSCANNER_NO_DIALOGS"] = "1"
        sys.path.insert(0, {ROOT!r}); os.chdir({TMP!r})
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from core import camera_manager
        def stuck_open(index, *a, **k):
            time.sleep(30)                          # e.g. a hung MSMF open
            raise camera_manager.CameraError("never")
        camera_manager.open_camera = stuck_open
        from ui import main_window as mw
        mw.QSettings = lambda *a, **k: QSettings(os.path.join({TMP!r}, "stuck.ini"), QSettings.Format.IniFormat)
        app = QApplication([])
        win = mw.MainWindow(camera_enabled=False); win.show()
        win._start_camera(1); app.processEvents()
        win._start_camera(mw.NO_CAMERA)             # switch away while the driver is stuck
        app.processEvents()
        print("SWITCHED", flush=True)
        win.close(); app.processEvents()
        print("CLOSED", flush=True)
    """)
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=60)
    dt = time.time() - t0
    out = r.stdout + r.stderr
    check("camera switch + close with a stuck driver: no crash, no hang",
          r.returncode == 0 and "SWITCHED" in out and "CLOSED" in out and dt < 20,
          f"exit {r.returncode} in {dt:.1f}s" + ("" if r.returncode == 0 else f": {out.strip().splitlines()[-1:]}"))


def test_editing_and_saving():
    print("\n[5] Editing, saving and closing")
    captured: list[list[np.ndarray]] = []
    real_export = pdf_exporter.export_pdf

    def spy_export(images, path, *a, **k):
        captured.append([np.array(im, copy=True) for im in images])
        return real_export(images, path, *a, **k)

    pdf_exporter.export_pdf = spy_export
    win = new_window()
    try:
        page = pipeline.process_image(scene(41), "p1")
        win.add_page(page)
        win._open_review(page, editing=True)
        before = page.result
        win.preview.stroke.setValue(12)              # make the handwriting bolder...
        win._shortcut_accept()                       # ...and press Enter at once (< 150 ms debounce)
        idle(win)
        check("slider edit + Enter within the debounce is applied", page.result is not before,
              f"stroke override {page.overrides['stroke']}")

        win._open_review(page, editing=True)
        win.preview.stroke.setValue(-15)             # edit, then Ctrl+S twice right away
        win._export_pdf()
        win._export_pdf()
        idle(win)
        wait_until(lambda: not getattr(win, "_exporting", False), 30)
        pump(0.3)                                    # let any debounced render fire too,
        idle(win)                                    # so the page shows its final settings
        same = bool(captured) and np.array_equal(captured[0][0], page.final_image())
        check("Save right after an edit exports the edited page", same, f"{len(captured)} export(s)")
        check("pressing Ctrl+S twice runs one export", len(captured) == 1, f"{len(captured)} exports")

        win._open_review(page, editing=True)
        win.preview.profile_buttons["color"].click()  # compare presets quickly
        pump(0.05)
        win.preview.profile_buttons["pencil"].click()
        idle(win)
        check("quick preset clicks end on the last preset", page.decision.profile == "pencil" and page.result.ndim == 2,
              f"selected {page.profile}, rendered {page.decision.profile}, shape {page.result.shape}")
        win._back_to_camera()

        QUESTIONS.clear()
        ANSWERS["Unsaved pages"] = QMessageBox.StandardButton.Cancel
        win.close()
        pump(0.1)
        stayed = win.isVisible()
        ANSWERS["Unsaved pages"] = QMessageBox.StandardButton.Discard
        win.close()
        pump(0.1)
        check("closing with unsaved changes asks first", "Unsaved pages" in QUESTIONS and stayed and not win.isVisible(),
              f"asked={'Unsaved pages' in QUESTIONS} cancel kept it open={stayed}")
    finally:
        pdf_exporter.export_pdf = real_export
        dispose(win)

    win = new_window()
    try:
        win.add_page(pipeline.process_image(scene(42), "p"))
        win._export_pdf()
        idle(win)
        wait_until(lambda: not getattr(win, "_exporting", False), 30)
        QUESTIONS.clear()
        win.close()
        pump(0.1)
        check("closing after saving does not ask", "Unsaved pages" not in QUESTIONS and not win.isVisible(), "")
    finally:
        dispose(win)


def test_imports():
    print("\n[6] Batch import")
    win = new_window()
    try:
        files = photo_files("studentA_", (51, 52, 53))
        win.ed_student.setText("Student A")
        import_via_dialog(win, files)
        pump(0.05)
        win._new_session()                           # teacher: "New student" while importing
        win.ed_student.setText("Student B")
        idle(win)
        pump(0.5)
        check("'New student' drops the previous student's photos", not win.pages,
              f"Student B's session holds {[p.name for p in win.pages]}")
    finally:
        dispose(win)

    win = new_window()
    try:
        files = photo_files("photo", (61, 62, 63, 64), big_first=True)
        import_via_dialog(win, files)
        pump(0.05)
        running = win.busy
        win.btn_add.click()                          # "+ Add page" while the first photo is processing
        idle(win)
        pump(0.5)
        got = [p.name for p in win.pages]
        check("page order kept when '+ Add page' is clicked mid-import",
              running and got == [os.path.basename(f) for f in files], f"strip: {got}")
    finally:
        dispose(win)


def main() -> int:
    print(f"Qt platform: {app.platformName()}  ·  temp folder {TMP}")
    for fn in (test_telemetry, test_error_dialogs, test_camera_worker, test_stuck_driver,
               test_editing_and_saving, test_imports):
        section(fn)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} UI checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
