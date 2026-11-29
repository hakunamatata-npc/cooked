# SchoolScanner

An offline laptop scanner for handwritten homework, for schools where students don't have phones. It uses the laptop's 720p/1080p webcam, or photos imported from a camera or SD card. Each page is turned into a clean, flat, shadow-free scan, and the pages are saved as one compact A4 PDF.

## Run it

| File | Use |
|---|---|
| `dist/SchoolScanner_Standalone.exe` | One file you can copy to any Windows 10/11 PC. It unpacks itself at launch, so the first start takes a few seconds. |
| `dist/SchoolScanner/SchoolScanner.exe` | Portable folder version. Copy the whole folder. Starts almost instantly. |

There is nothing to install and no internet connection is needed. It runs on the CPU only. With no webcam it falls back to **Import photos**, for pictures from a phone, a digital camera or a memory card.

> Put the folder version somewhere with a short path, such as `C:\SchoolScanner` or the Desktop. Some bundled DLLs sit several folders deep inside it, and a very long parent path can go past Windows' 260-character limit. The standalone .exe always unpacks to a short temp path, so it isn't affected.

## Workflow (no waiting in line)

1. Choose a **Page crop** setting below the camera:
   - **Automatic** crops the page by itself. If it can't find the page confidently, it opens the corner editor with its best guess.
   - **Manual** always opens the corner editor, with the automatic suggestion already placed.
   - **Whole photo** does no cropping: the whole picture is enhanced and straightened to the text lines.
2. Hold the page under the webcam. The top banner coaches the student until it turns green and says **Ready to scan!** The green page outline appears only when the detector is confident; turn it off with **Show page outline**.
3. Press **Space** or **Capture**, or turn on **Auto capture**, which fires once the checks have been green for 0.6 s. The app captures a burst of 15–20 frames and builds one clean master image from them. Auto-capture won't fire again until the page is changed or moved, so the same page is never captured twice.
4. Review the page. Drag the divider to compare before and after, pick a **Scan mode**, or fine-tune it under **Adjustments**:

   | Scan mode | Result |
   |---|---|
   | **Auto** | Chooses the best mode for each page and says why. |
   | **Vivid Color** | Clean white paper with bright ink and highlights. |
   | **Natural Color** | Keeps the page's real colors and evens out the lighting. |
   | **Grayscale** | Soft gray tones that keep faint pencil and math clear. |
   | **Original** | Cropped and straightened only, without enhancement. |

   | Adjustment | What it does |
   |---|---|
   | **Brightness**, **Contrast** | Lighten or darken the page; more or less difference between ink and paper. |
   | **Sharpness** | Crisper or softer edges. |
   | **Even lighting** | How strongly shadows and uneven light are removed. |
   | **Ink thickness** | Makes handwriting thinner or bolder, in tenths of a pixel. The default is slightly thinner; faint pencil hairlines are never thinned away. |
   | **Notebook lines** | **Thin and light** (default) redraws every printed line straight, complete and with one thin width and tone, behind the handwriting. In Vivid Color and Grayscale the lines are hairlines drawn light, so the handwriting stands out; Natural Color keeps a tone close to the printed grid. Also **Faded**, **Hidden** or **As photographed**. Handwriting that crosses the lines stays. |

   **Reset all** restores the defaults. Hover over any control for a short explanation.

   Fingers holding the page are left in the scan as they are.

   Press **Enter** to accept and scan the next page.
5. Fill in the name, subject and title, then press **Ctrl+S**. The file is saved as `StudentName_Subject_Homework_YYYY-MM-DD.pdf` in `Documents\SchoolScanner`.
6. Click **New student** for the next person in line.

Imported photos follow the same crop mode, and their EXIF orientation is applied, so sideways phone photos come in upright.

| Key | Action |
|---|---|
| Space | Burst capture |
| Enter | Accept page / save changes / apply crop |
| R | Rotate 90° |
| Ctrl+S | Export PDF |
| T | Show or hide the Inspector |
| Esc | Back (crop → review → camera) |

**Page strip:** drag thumbnails to reorder them. Double-click a page to edit it. Right-click a page for **Edit page**, **Adjust corners**, **Rotate** and **Delete page**.

**Inspector:** shows the live camera measurements and, for each page, the burst fusion, page geometry, mode decision and processing steps.

## Pipeline

```
camera ─► condition checker (640 px, ~7 ms) ─► HUD coach / auto-capture
       └► burst (18 frames) ─► lucky-imaging fusion ─► page quad ─► inverse homography
          ─► resolution enhancer (2x neural network) ─► auto-optimizer (analyse + parameter search)
          ─► photometric engine ─► PDF
```

| Stage | Module | Math |
|---|---|---|
| Condition checks | `core/condition_checker.py` | The page detector runs every 4th frame and its corners are tracked in between. Coverage is measured against the largest same-aspect page that fits the frame. Tilt comes from opposite-edge ratios and corner angles. Also checked: μY inside the warped page, % of pixels with Y ≥ 245, max−min of a 3×3 grid of luminance means, mean\|Iₜ−Iₜ₋₁\|, and Var(∇²I) against an adaptive floor (0.45 × p90 of recent frames). A 5-frame majority vote stops the message flickering, and `AutoCaptureGate` blocks repeat captures. |
| Burst fusion | `core/burst_fusion.py` | Frames are scored by Var(∇²I) × exposure stability, and the top 7 that are at least 55 % as sharp as the best are kept. They're aligned with an ORB + RANSAC homography, refined to sub-pixel accuracy by ECC. Frames are averaged weighted by sharpness. The ghost tolerance grows with the local edge contrast, so stroke edges are averaged over all aligned frames (their average position) instead of copied from one frame, while moving objects are still rejected. |
| Page detection | `core/document_detector.py` | Hypothesis and verify. All edge evidence uses "ink-free" lightness: a 1 % morphological closing erases text, ruled lines and creases. Candidates come from LSD line segments merged into lines and combined into quadrilaterals (frame borders allowed for pages that run off-frame), plus contour, Otsu, paper-colour and centre flood-fill regions. Each candidate is scored by per-side evidence (an edge **and** paper brighter inside, so a ruled line fails), the weakest side, the share of paper-like pixels inside, and area. Finger-sized skin blobs count as neutral, so fingers don't break an edge. The winner's sides are re-fitted at full resolution with a Huber line fit. |
| Inverse projection | `core/document_detector.py` | The true aspect ratio comes from Zhang & He's closed-form focal-length and aspect-ratio formula, snapped to A4 or Letter within 5 %. There's no snapping when the page runs off-frame. Then `warpPerspective` and a 1.2 % border trim. With crop **Off**, the picture is deskewed by maximising the variance of the text-line projection profile. |
| Resolution enhancer | `core/super_resolution.py`, `tools/train_super_resolution.py` | A webcam sees an A4 page at only about 650–900 pixels tall, but the scan is written at about twice that. Instead of stretching the camera's blur over more pixels with cubic interpolation, the page is flattened at the camera's native resolution and enlarged 2× by a small convolutional network (FSRCNN-style residual CNN, ~37k weights) that we trained for this app on synthetic homework pages degraded like a webcam image: lens blur, half resolution, sensor noise and MJPG compression. It predicts the stroke detail that cubic interpolation misses, so edges come out crisp while noise and compression blocks are left behind. On held-out test pages in a typeface it never saw, it scores 36.1 dB PSNR (SSIM 0.979) against 28.2 dB (0.893) for cubic interpolation and 28.3 dB for the published FSRCNN model. A ceiling at the local paper level stops sharpening halos on tinted paper. It works on lightness only, so colours never shift. It runs on the CPU through OpenCV's DNN module, in strips (about 0.1–0.3 s per page), and it is fully automatic: there is no setting for it. If the model file is missing, the app falls back to cubic interpolation. Retrain with `pip install -r requirements-train.txt` and `python tools/train_super_resolution.py`. |
| Photometric engine | `core/photometric_engine.py` | Models I = R·L. L is estimated by morphological closing, then median and Gaussian smoothing, and R = I / L. Then:<br>• a percentile white/black stretch and bilateral denoise<br>• **letter separation**: a webcam blurs every stroke into a grey skirt that reaches into the gaps between letters, and the warp upsamples it 2–3×. Each pixel is judged against its own stroke (the darkest core within ~2 blur widths) and the local paper level, and the edge is steepened around the half-darkness point — the true stroke edge whatever the blur — so the gaps open up and letters no longer merge<br>• notebook lines: a directional black-hat averaged along the line finds faint, blurred, broken printed lines; pieces are merged, each line is fitted on its ridge (robust to handwriting crossing it), regular grids get one common slope and spacing and their missing lines are filled in. **Thin and light** erases them and redraws every line straight with one width and one tone after all other processing, behind the ink: a one-pixel hairline about 38 grey levels below the paper in Vivid Color and Grayscale, a tone close to the printed grid in Natural Color<br>• γ, and a CLAHE that only darkens ink-range pixels; an unsharp mask with a noise threshold and halo clamp; a stroke-weight adjustment that protects hairlines<br>**Natural Color** evens out the lighting with one gain per pixel shared by B, G and R, so the paper tint, ink and highlighter keep their original colours (no white balancing, no saturation boost). |
| Auto-optimizer | `core/auto_optimizer.py` | Measures colour saturation after white balance, ink density and median ink reflectance, illumination non-uniformity, noise σ, stroke width, and ruled/grid lines (`scipy.ndimage.label`). Chooses a mode and then scores 6–9 parameter sets on a 640 px proxy: separation between ink and paper, minus penalties for dirty paper and lost strokes. |
| PDF | `core/pdf_exporter.py` | `img2pdf` A4 pages oriented automatically. Grey and colour pages are stored as JPEG q82 (pure black-and-white images as 1-bit PNG). Falls back to Pillow if `img2pdf` fails. |

## Build from source

```bat
build_exe.bat
```

The script creates or reuses `.venv` and installs the pinned `requirements.txt`. It then generates the icon, runs `test_pipeline.py` (81 checks on synthetic pages with known ground truth: fingers on the page edge, a second sheet nearby, grid copybooks and ruled pages seen through a webcam, letters that must stay apart on blurry webcam pages, Natural Color, stroke weight, crop modes, EXIF, the auto-capture gate, settings changed mid-render, light notebook lines, and the resolution enhancer against cubic interpolation) and `test_ui.py` (20 checks that drive the real window offscreen with a fake camera: batch import order, New student, quick edits before Enter or Save, the unsaved-pages warning, camera errors and a camera driver that never returns), and runs PyInstaller with `SchoolScanner.spec`, which builds both outputs from one analysis. Finally it runs `--selftest` inside both compiled executables and checks that each one loads the resolution enhancer and writes a PDF. It also opens the real window once with `--smoke-gui`, which fails the build if anything is logged as an error, including on close.

Other entry points:

```bat
python main.py                       :: run from source
python main.py --no-camera           :: import only
python test_pipeline.py --save out   :: tests + intermediate images
python test_ui.py                    :: offscreen GUI + camera-thread regression tests
SchoolScanner.exe --selftest DIR     :: headless pipeline check inside the .exe
SchoolScanner.exe --smoke-gui DIR    :: opens the real window with demo pages, saves a screenshot, exits
```

Errors in the GUI show a friendly dialog. Full tracebacks go to `scanner_error.log` next to the .exe, or to `%LOCALAPPDATA%\SchoolScanner` if that folder is read-only.

## Project layout

```
main.py                  entry point, excepthook, --selftest / --smoke-gui
core/resources.py        resource_path() (sys._MEIPASS aware), log/output paths
core/camera_manager.py   capture thread (a hung driver is abandoned, never crashes the app), DirectShow/MSMF + MJPG 1080p negotiation, bursts
core/condition_checker.py
core/burst_fusion.py
core/document_detector.py  hypothesis-and-verify page detection + inverse projection
core/hand_mask.py        skin mask so the page detector ignores fingers (fingers stay in the scan)
core/photometric_engine.py
core/auto_optimizer.py
core/super_resolution.py  resolution enhancer: runs the trained 2x network (core/models/page_sr_x2.onnx)
core/pipeline.py         ScanPage model, non-destructive re-render (crop/profile/sliders/rotate)
core/pdf_exporter.py
core/synthetic.py        synthetic pages, scenes and bursts for tests
ui/main_window.py        layout, shortcuts, page strip, import, export, toasts
ui/camera_view.py        live preview, green contour, HUD banner, burst progress
ui/crop_editor.py        4-corner drag editor with magnifier loupe
ui/preview_panel.py      before/after split view, scan modes, adjustments
ui/telemetry_panel.py    Inspector with stage thumbnails
ui/styles.qss            dark theme
tools/make_icon.py       generates ui/icon.png + ui/icon.ico
tools/train_super_resolution.py  trains the resolution enhancer and exports it to ONNX
```
