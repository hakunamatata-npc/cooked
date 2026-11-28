"""SchoolScanner - laptop webcam homework scanner.

Entry point. Besides the normal GUI it supports two headless verification modes that
the build script runs against the compiled .exe:

    SchoolScanner.exe --selftest OUT_DIR    # full CV pipeline + PDF on synthetic burst
    SchoolScanner.exe --smoke-gui OUT_DIR   # opens the real window, screenshots it, exits
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

from core.resources import error_log_path, resource_path  # noqa: F401  (resource_path re-exported)

APP_NAME = "SchoolScanner"
APP_VERSION = "1.3.0"


def _fix_std_streams():
    """--windowed builds have no console: give libraries harmless stdout/stderr."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def write_error_log(text: str) -> str:
    path = error_log_path()
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"\n--- {time.ctime()}  {APP_NAME} {APP_VERSION}\n{text}\n")
    except OSError:
        pass
    return path


def install_excepthook():
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        path = write_error_log(text)
        if os.environ.get("SCHOOLSCANNER_NO_DIALOGS"):
            return                                   # headless smoke tests: log only, never block
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            app = QApplication.instance()
            # never pop a modal dialog while Qt is shutting down - it would hang the exit
            if (app is not None and not app.closingDown()
                    and any(w.isVisible() for w in app.topLevelWidgets())):
                QMessageBox.critical(None, f"{APP_NAME} — something went wrong",
                                     f"An unexpected error occurred, but your scanned pages are still open.\n\n"
                                     f"{exc_type.__name__}: {exc}\n\nDetails were saved to:\n{path}")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = hook


# --------------------------------------------------------------------------- self-tests
def run_selftest(out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    result: dict = {"ok": False, "version": APP_VERSION, "frozen": bool(getattr(sys, "frozen", False))}
    try:
        import cv2
        import numpy as np

        from core import pdf_exporter, pipeline, synthetic
        from core.condition_checker import ConditionChecker

        from core import auto_optimizer
        result["opencv"] = cv2.__version__
        result["scipy_ndimage"] = auto_optimizer._ndi is not None
        try:
            import img2pdf  # noqa: F401
            from PySide6 import QtWidgets  # noqa: F401
            result["img2pdf_pyside6"] = True
        except Exception as exc:  # noqa: BLE001
            result["img2pdf_pyside6"] = str(exc)
        t0 = time.perf_counter()
        page_img, _ = synthetic.render_page(seed=7)
        scene, quad = synthetic.make_scene(page_img, seed=7)
        frames, _ = synthetic.make_burst(scene, n=18, seed=7)
        # Coach check on a well-lit, shadow-free scene (the burst scene has a deliberate hand shadow).
        calm, _ = synthetic.make_scene(page_img, seed=7, shadow=False, gradient=0.15)
        rng = np.random.default_rng(0)
        cc = ConditionChecker()
        for _ in range(6):
            rep = cc.analyze(np.clip(calm + rng.normal(0, 4, calm.shape), 0, 255).astype(np.uint8))
        result["checker"] = {"code": rep.code, "ms": round(rep.elapsed_ms, 2)}
        page = pipeline.process_burst(frames, keep=7)
        result["burst"] = {k: page.fusion_stats[k] for k in ("captured", "kept", "fused", "snr_gain_db")}
        result["profile"] = page.decision.profile
        result["timings_ms"] = page.timings

        color_img, _ = synthetic.render_page(seed=8, highlighter=True)
        imp = pipeline.process_image(np.clip(synthetic.make_scene(color_img, seed=8)[0], 0, 255).astype(np.uint8))
        pdf = pdf_exporter.export_pdf([page.final_image(), imp.final_image()],
                                      os.path.join(out_dir, "selftest_scan.pdf"))
        cv2.imwrite(os.path.join(out_dir, "selftest_page.png"), page.final_image())
        result["pdf"] = pdf
        result["seconds"] = round(time.perf_counter() - t0, 2)
        ok = (page.detected and page.fusion_stats["kept"] >= 2 and pdf["pages"] == 2 and pdf["bytes"] > 1000
              and rep.code == "ready")
        result["ok"] = bool(ok)
    except Exception:  # noqa: BLE001
        result["error"] = traceback.format_exc()
    with open(os.path.join(out_dir, "selftest_result.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=str)
    return 0 if result["ok"] else 1


def run_gui(smoke_dir: str | None = None, no_camera: bool = False) -> int:
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    install_excepthook()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyle("Fusion")
    try:
        with open(resource_path(os.path.join("ui", "styles.qss")), encoding="utf-8") as fh:
            app.setStyleSheet(fh.read())
    except OSError as exc:
        write_error_log(f"stylesheet not loaded: {exc}")
    icon_path = resource_path(os.path.join("ui", "icon.png"))
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    from ui.main_window import MainWindow

    win = MainWindow(camera_enabled=not (no_camera or smoke_dir))
    win.show()

    if smoke_dir:
        os.makedirs(smoke_dir, exist_ok=True)
        os.environ["SCHOOLSCANNER_NO_DIALOGS"] = "1"
        errors_before = _log_size()

        def populate():
            import numpy as np

            from core import pipeline, synthetic
            img, _ = synthetic.render_page(seed=11, pencil=True)
            scene, _ = synthetic.make_scene(img, seed=11)
            frames, _ = synthetic.make_burst(scene, n=15, seed=11)
            page = pipeline.process_burst(frames)
            win.add_page(page)
            imp = pipeline.process_image(np.clip(synthetic.make_scene(
                synthetic.render_page(seed=12, highlighter=True)[0], seed=12)[0], 0, 255).astype(np.uint8))
            win.add_page(imp)
            win._open_review(page, editing=True)
            win.btn_telemetry.setChecked(True)

        def finish():
            shot = os.path.join(smoke_dir, "smoke_gui.png")
            win.grab().save(shot)
            info = {"ok": len(win.pages) == 2 and os.path.exists(shot), "pages": len(win.pages),
                    "title": win.windowTitle(), "screenshot": shot,
                    "qt_platform": app.platformName()}
            smoke_state.update(info)
            win.close()                               # exercise the real shutdown path too
            app.exit(0)

        smoke_state: dict = {}
        QTimer.singleShot(300, populate)
        QTimer.singleShot(6000, finish)
        QTimer.singleShot(60000, lambda: app.exit(3))  # watchdog: never hang a build
        code = app.exec()
        smoke_state["errors_logged"] = _log_size() > errors_before
        smoke_state["ok"] = bool(smoke_state.get("ok")) and not smoke_state["errors_logged"] and code == 0
        with open(os.path.join(smoke_dir, "smoke_result.json"), "w", encoding="utf-8") as fh:
            json.dump(smoke_state, fh, indent=2)
        return 0 if smoke_state["ok"] else 1
    return app.exec()


def _log_size() -> int:
    try:
        return os.path.getsize(error_log_path())
    except OSError:
        return 0


def main() -> int:
    _fix_std_streams()
    ap = argparse.ArgumentParser(prog=APP_NAME)
    ap.add_argument("--selftest", metavar="DIR", help="run the headless pipeline self-test and exit")
    ap.add_argument("--smoke-gui", metavar="DIR", help="open the GUI with demo pages, screenshot, exit")
    ap.add_argument("--no-camera", action="store_true", help="start in import-only mode")
    args, _unknown = ap.parse_known_args()
    if args.selftest:
        return run_selftest(args.selftest)
    try:
        return run_gui(args.smoke_gui, args.no_camera)
    except Exception:  # noqa: BLE001 - last-resort log for startup failures
        write_error_log(traceback.format_exc())
        raise


if __name__ == "__main__":
    sys.exit(main())
