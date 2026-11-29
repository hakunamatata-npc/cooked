# -*- mode: python ; coding: utf-8 -*-
# Builds BOTH outputs from one analysis:
#   dist/ScanIn/ScanIn.exe   fast-launch portable folder (onedir)
#   dist/ScanIn_Standalone.exe      single self-extracting file (onefile)
import os

ROOT = os.path.abspath(SPECPATH)

datas = [
    (os.path.join(ROOT, "ui", "styles.qss"), "ui"),
    (os.path.join(ROOT, "core", "models", "page_sr_x2.onnx"), os.path.join("core", "models")),
    # v1.6, trained on real photos only: page corners (SmartDoc 2015) and handwriting (IAM lines)
    (os.path.join(ROOT, "core", "models", "page_segmenter.onnx"), os.path.join("core", "models")),
    (os.path.join(ROOT, "core", "models", "handwriting_ctc.onnx"), os.path.join("core", "models")),
    (os.path.join(ROOT, "ui", "icon.png"), "ui"),
    (os.path.join(ROOT, "ui", "icon.ico"), "ui"),
    (os.path.join(ROOT, "models", "ink_enhancer.onnx"), "models"),   # offline AI ink enhancer
]

excludes = [
    "torch", "torchvision", "onnx", "onnxscript", "sympy", "networkx",   # training-only tooling
    "tkinter", "_tkinter", "matplotlib", "IPython", "pytest", "pandas",
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtSql",
    "PySide6.QtTest", "PySide6.QtXml", "PySide6.QtOpenGL", "PySide6.QtDBus",
    "scipy.optimize", "scipy.integrate", "scipy.interpolate", "scipy.signal", "scipy.stats",
    "scipy.sparse.linalg", "scipy.spatial", "scipy.io",
]

a = Analysis(
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=["scipy.ndimage"],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

icon = os.path.join(ROOT, "ui", "icon.ico")
# Version resource + no UPX + normal (asInvoker) privileges: the friendliest shape for
# SmartScreen / antivirus heuristics short of a code-signing certificate.
version_kw = dict(console=False, disable_windowed_traceback=False, icon=icon, upx=False,
                  version=os.path.join(ROOT, "version_info.txt"), uac_admin=False)

exe_dir = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ScanIn", **version_kw)
coll = COLLECT(exe_dir, a.binaries, a.datas, strip=False, upx=False, name="ScanIn")

exe_one = EXE(pyz, a.scripts, a.binaries, a.datas, [], name="ScanIn_Standalone",
              runtime_tmpdir=None, **version_kw)
