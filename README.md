# SchoolScanner

An offline laptop scanner for handwritten homework, for schools where students don't have phones. It uses the laptop's 720p/1080p webcam, or photos imported from a camera or SD card. Each page is turned into a clean, flat, shadow-free scan, and the pages are saved as one compact A4 PDF.

## Run it

| File | Use |
|---|---|
| `dist/SchoolScanner_Standalone.exe` | One file you can copy to any Windows 10/11 PC. It unpacks itself at launch, so the first start takes a few seconds. |
| `dist/SchoolScanner/SchoolScanner.exe` | Portable folder version. Copy the whole folder. Starts almost instantly. |

There is nothing to install and no internet connection is needed. It runs on the CPU only. With no webcam it falls back to **Import Photos / SD Card** mode.

> Put the folder version somewhere with a short path, such as `C:\SchoolScanner` or the Desktop. Some bundled DLLs sit several folders deep inside it, and a very long parent path can go past Windows' 260-character limit. The standalone .exe always unpacks to a short temp path, so it isn't affected.

## Workflow (no waiting in line)

1. Hold the page under the webcam. The top banner coaches the student until it turns green and says **Ready to scan!**
2. Press **Space**, or turn on **Auto-capture**, which fires once the checks have been green for 0.6 s. The app captures a burst of 15–20 frames and builds one clean master image from them.
3. Review the page. Drag the divider to compare before and after, pick a preset, or fine-tune with the sliders. Press **Enter** to accept and scan the next page.
4. Fill in the name, subject and title, then press **Ctrl+S**. The file is saved as `StudentName_Subject_Homework_YYYY-MM-DD.pdf` in `Documents\SchoolScanner`.
5. Click **New student** for the next person in line.

| Key | Action |
|---|---|
| Space | Burst capture |
| Enter | Accept page / save changes / apply crop |
| R | Rotate 90° |
| Ctrl+S | Export PDF |
| T | Toggle the Math & Telemetry Inspector (Judge Mode) |
| Esc | Back (crop → review → camera) |

**Page strip:** drag thumbnails to reorder them. Double-click a page to edit it. Right-click a page to re-crop, rotate or delete it.

## Pipeline

```
camera ─► condition checker (640 px, ~7 ms) ─► HUD coach / auto-capture
       └► burst (18 frames) ─► lucky-imaging fusion ─► page quad ─► inverse homography
          ─► auto-optimizer (analyse + parameter search) ─► photometric engine ─► PDF
```

| Stage | Module | Math |
|---|---|---|
| Condition checks | `core/condition_checker.py` | Largest convex 4-gon contour; coverage measured against the largest same-aspect page that fits the frame; opposite-edge ratio and corner-angle tilt; μY inside the warped page; % of pixels with Y ≥ 245; max−min of a 3×3 grid of luminance means; mean\|Iₜ−Iₜ₋₁\|; Var(∇²I) against an adaptive floor (0.45 × p90 of recent frames). A 5-frame majority vote stops the message flickering. |
| Burst fusion | `core/burst_fusion.py` | Frames scored by Var(∇²I) × exposure stability. Keeps the top 7 that are at least 55 % as sharp as the best. Aligns them with ORB + RANSAC homography, refined to sub-pixel accuracy by ECC. Averages them weighted by sharpness, ignoring pixels that differ too much from the reference (ghosts). Noise σ is measured with Immerkær's estimator. |
| Inverse projection | `core/document_detector.py` | Multi-scale edges (bilateral → Canny/Otsu → morphological closing) and a paper-likeness test (low saturation, brighter than surroundings). The true aspect ratio comes from Zhang & He's closed-form focal-length and aspect-ratio formula, snapped to A4 or Letter when within 7 %. Then `warpPerspective` and a 1.2 % border trim. |
| Photometric engine | `core/photometric_engine.py` | Models I = R·L. L is estimated by morphological closing, then median and Gaussian smoothing. R = I / L. Then a percentile white/black stretch, γ, a CLAHE that only darkens ink-range pixels (plain CLAHE turns blank paper grey), bilateral denoise, and an unsharp mask with a noise threshold and halo clamp. B&W uses Sauvola thresholding plus speckle removal. |
| Auto-optimizer | `core/auto_optimizer.py` | Measures colour saturation after white balance, ink density and median ink reflectance, illumination non-uniformity, noise σ, stroke width, and ruled/grid lines (`scipy.ndimage.label`). Chooses a profile and then scores 6–9 parameter sets on a 640 px proxy: separation between ink and paper, minus penalties for dirty paper and lost strokes. |
| PDF | `core/pdf_exporter.py` | `img2pdf` A4 pages oriented automatically. B&W pages are stored as 1-bit PNG (lossless and tiny), grey and colour pages as JPEG q82. Falls back to Pillow if `img2pdf` fails. |

Presets: **Auto-Optimal**, **Magic Color**, **Pencil & Math Safe**, **Crisp B&W**, **Original (Cropped Only)**.

## Build from source

```bat
build_exe.bat
```

The script creates or reuses `.venv` and installs the pinned `requirements.txt`. It then generates the icon, runs `test_pipeline.py` (31 checks on synthetic pages with known ground truth) and runs PyInstaller with `SchoolScanner.spec`, which builds both outputs from one analysis. Finally it runs `--selftest` inside both compiled executables and checks that each one writes a PDF.

Other entry points:

```bat
python main.py                       :: run from source
python main.py --no-camera           :: import-only mode
python test_pipeline.py --save out   :: tests + intermediate images
SchoolScanner.exe --selftest DIR     :: headless pipeline check inside the .exe
SchoolScanner.exe --smoke-gui DIR    :: opens the real window with demo pages, saves a screenshot, exits
```

Errors in the GUI show a friendly dialog. Full tracebacks go to `scanner_error.log` next to the .exe, or to `%LOCALAPPDATA%\SchoolScanner` if that folder is read-only.

## Project layout

```
main.py                  entry point, excepthook, --selftest / --smoke-gui
core/resources.py        resource_path() (sys._MEIPASS aware), log/output paths
core/camera_manager.py   QThread capture, DirectShow/MSMF + MJPG 1080p negotiation, bursts
core/condition_checker.py
core/burst_fusion.py
core/document_detector.py
core/photometric_engine.py
core/auto_optimizer.py
core/pipeline.py         ScanPage model, non-destructive re-render (crop/profile/sliders/rotate)
core/pdf_exporter.py
core/synthetic.py        synthetic pages, scenes and bursts for tests
ui/main_window.py        layout, shortcuts, page strip, import, export, toasts
ui/camera_view.py        live preview, green contour, HUD banner, burst progress
ui/crop_editor.py        4-corner drag editor with magnifier loupe
ui/preview_panel.py      before/after split view, presets, override sliders
ui/telemetry_panel.py    Judge Mode inspector with stage thumbnails
ui/styles.qss            dark theme
tools/make_icon.py       generates ui/icon.png + ui/icon.ico
```
