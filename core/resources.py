"""PyInstaller-safe paths for bundled assets and writable app data."""
from __future__ import annotations

import os
import sys
import threading
import time

_log_lock = threading.Lock()


def resource_path(relative_path: str) -> str:
    """Absolute path to a bundled asset.

    Inside a PyInstaller build the assets live under ``sys._MEIPASS``; when running
    from source they live next to ``main.py`` (the project root).
    """
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
    base = getattr(sys, "_MEIPASS", project_root)
    return os.path.join(base, relative_path)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_data_dir() -> str:
    """Per-user writable folder (%LOCALAPPDATA%\\SchoolScanner)."""
    root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    path = os.path.join(root, "SchoolScanner")
    os.makedirs(path, exist_ok=True)
    return path


def error_log_path() -> str:
    """scanner_error.log next to the .exe if writable, otherwise in app data."""
    exe_dir = os.path.dirname(sys.executable) if is_frozen() else os.getcwd()
    candidate = os.path.join(exe_dir, "scanner_error.log")
    try:
        with open(candidate, "a", encoding="utf-8"):
            pass
        return candidate
    except OSError:
        return os.path.join(app_data_dir(), "scanner_error.log")


def log_error(text: str, context: str = "") -> str:
    """Append a timestamped entry to scanner_error.log from any thread; never raises.

    Returns the log path (for messages that tell the user where the details are).
    """
    path = ""
    try:
        path = error_log_path()
        with _log_lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(f"\n--- {time.ctime()}{'  ' + context if context else ''}\n{text}\n")
    except OSError:
        pass
    return path


def default_output_dir() -> str:
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    return os.path.join(docs if os.path.isdir(docs) else os.path.expanduser("~"), "SchoolScanner")
