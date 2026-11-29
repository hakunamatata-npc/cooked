# ScanIn

*Formerly SchoolScanner. Settings from the old name are carried over automatically on first start.*

An offline laptop scanner for handwritten homework, for schools where students don't have phones. It uses the laptop's 720p/1080p webcam, or photos imported from a camera or SD card. Each page is turned into a clean, flat, shadow-free scan, and the pages are saved as one compact A4 PDF.

## What's new in 1.6

Version 1.6 combines the two lines of work, v1.5 and the `claude/zealous-knuth-lkwdes` branch:

- **Resolution enhancer.** A small network trained for this app enlarges webcam pages 2× and restores crisp stroke edges, where cubic interpolation would just spread the blur.
- **Letter separation.** The grey blur around strokes is removed from the gaps between letters, so neighbouring letters no longer merge.
- **Thin, even notebook lines.** Lines are found, erased, and redrawn straight and light behind the writing.
- **Professional naming.** The modes are Natural Color, Auto, Vivid Color, Grayscale and Original. Crisp B&W has been removed.
- **Kept from v1.5:**
  - the live warning sign and green scan area
  - Left / Right / 180° rotation, including in the PDF
  - finger removal, as a checkbox
  - the offline AI handwriting enhancer
  - measured deblurring
- **Natural Color tuned end to end.** It runs deblurring, then letter separation, a 10 % AI touch, and darkening of grey pencil only. On handwriting blurred with σ = 2 px, ink PSNR goes from 17.1 dB to 26.7 dB. Dim photos are lifted, and coloured ink and highlighter keep their colour.
- **Tests:** 101 pipeline checks and 20 UI checks.

## Run it

| File | Use |
|---|---|
| `dist/ScanIn_Standalone.exe` | One file you can copy to any Windows 10/11 PC. It unpacks itself at launch, so the first start takes a few seconds. |
| `dist/ScanIn/ScanIn.exe` | Portable folder version. Copy the whole folder. Starts almost instantly. |

There is nothing to install and no internet connection is needed. It runs on the CPU only. With no webcam it falls back to **Import photos**, for pictures from a phone, a digital camera or a memory card.

> Put the folder version somewhere with a short path, such as `C:\ScanIn` or the Desktop. Some bundled DLLs sit several folders deep inside it, and a very long parent path can go past Windows' 260-character limit. The standalone .exe always unpacks to a short temp path, so it isn't affected.

### If Windows blocks it on another laptop

The app isn't code-signed yet, so Windows doesn't know who published it. What to do depends on the message:

| Message | Fix |
|---|---|
| Blue box: **"Windows protected your PC"** (SmartScreen) | Click **More info → Run anyway**. |
| The file came from the internet, a chat app or Google Drive | Right-click the .exe → **Properties** → tick **Unblock** → **OK**, then start it. |
| **"Threat found"**, or the file disappears (Defender quarantine) | Open **Windows Security → Virus & threat protection → Protection history**, select the item, then **Actions → Allow on device**. This needs an administrator; on school-managed laptops, ask IT. |
| **"Smart App Control blocked an app"** | Unsigned apps can't run while Smart App Control is on. Use a code-signed build (below). |

Prefer the **folder version** (`ScanIn_portable_win64.zip`). Antivirus heuristics flag it less often than the single self-extracting .exe, and it also starts faster.

**Permanent fix: code signing.** Get a code-signing certificate. Options include Microsoft Trusted Signing / Artifact Signing (a low monthly fee after identity checks), an OV certificate, or a certificate your school's IT deploys to its own laptops. Then build with `set SIGN_ARGS=...` and `build_exe.bat` signs both executables. You can also report a false positive for a specific build at <https://www.microsoft.com/wdsi/filesubmission>.

## Workflow (no waiting in line)

1. Choose a **Page crop** setting below the camera:
   - **Automatic** crops the page by itself. If it can't find the page confidently, it opens the corner editor with its best guess.
   - **Manual** always opens the corner editor, with the automatic suggestion already placed.
   - **Whole photo** does no cropping: the whole picture is enhanced and straightened to the text lines.
2. Hold the page under the webcam. The top banner coaches the student until it turns green and says **Ready to scan!** The green page outline appears only when the detector is confident; turn it off with **Show page outline**.
3. Press **Space**, or turn on **Auto-capture**, which fires once the checks have been green for 0.6 s. The app captures a burst of 15–20 frames and builds one clean master image from them. Auto-capture won't fire again until the page is changed or moved, so the same page is never captured twice.
4. Review the page. The default style is **Natural Color**, which keeps every colour as photographed (paper tint, blue or red ink, highlighter, grid, margin):
   - The writing is deblurred: the app measures the blur on each page and reverses it with Richardson–Lucy deconvolution, then the AI model gives it a gentle polish.
   - Shadows are evened out in the paper's own colour, not bleached to white.
   - For camera scans, **multi-frame super-resolution** projects every aligned burst frame straight onto the double-resolution page. The tiny hand movements between frames add real detail that a single photo doesn't have.

   Drag the divider to compare before and after, pick another style, or fine-tune:
   - **AI sharpen (deblur + thinner strokes)** runs a small neural network, trained for this app, that removes webcam blur and makes handwriting slightly thinner and crisper. It's fully offline, with no API or internet. 100 is the default; 0 turns it off.
   - **Stroke weight** makes handwriting thinner or bolder. The default (−1.0 px) separates letters that blur has run together; faint pencil hairlines are never thinned away.
   - After the AI, an **ink-darkening** step brings faint ink (blue ballpoint, pencil) to a solid dark tone without making letters fatter.
   - **Ruled / grid lines** can be faded (default), removed or kept. Handwriting that crosses them stays.
   - **Remove fingers / hands** (on by default) replaces fingers holding the page with blank paper.

   Press **Enter** to accept and scan the next page.
5. Fill in the name, subject and title, then press **Ctrl+S**. The file is saved as `StudentName_Subject_Homework_YYYY-MM-DD.pdf` in `Documents\ScanIn`.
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
| Photometric engine | `core/photometric_engine.py` | Models I = R·L. L is estimated by morphological closing, then median and Gaussian smoothing, and R = I / L. Then:<br>• a percentile white/black stretch<br>• ruled/grid line fading: long straight structures spanning more than 50 % of the page and lighter than the ink<br>• γ, and a CLAHE that only darkens ink-range pixels<br>• bilateral denoise, and an unsharp mask with a noise threshold and halo clamp<br>• a stroke-weight adjustment that protects hairlines<br>B&W uses Sauvola thresholding at 2× supersampling with contour smoothing, so edges are smooth and the weight can be thinned in half-pixel steps, then speckle removal. |
| AI ink enhancer | `core/ink_ai.py`, `models/ink_enhancer.onnx` | A residual CNN with 7 layers of 3×3 convolutions (dilations 1-1-2-3-2-1, 24 channels, ~27 k parameters, 23 px receptive field). It runs on the illumination-normalised page at native camera resolution (about 1300 px), in overlapping 256 px tiles. The correction is upsampled back to the full-resolution page. It runs with OpenCV's DNN module, so there's no PyTorch at runtime.<br>Trained by `tools/train_ink_net.py` on generated pairs (`tools/ink_data.py`): script and print handwriting, maths symbols and curves on grid or ruled paper. Inputs are degraded like a webcam (Gaussian, defocus or motion blur, resampling, contrast loss, uneven light, noise, JPEG, bolder strokes); targets are crisp, slightly thinner strokes. |
| Auto-optimizer | `core/auto_optimizer.py` | Measures colour saturation after white balance, ink density and median ink reflectance, illumination non-uniformity, noise σ, stroke width, and ruled/grid lines (`scipy.ndimage.label`). Chooses a profile and then scores 6–9 parameter sets on a 640 px proxy: separation between ink and paper, minus penalties for dirty paper and lost strokes. |
| PDF | `core/pdf_exporter.py` | `img2pdf` A4 pages oriented automatically. B&W pages are stored as 1-bit PNG (lossless and tiny), grey and colour pages as JPEG q82. Falls back to Pillow if `img2pdf` fails. |

Presets: **Natural Color** (default, keeps all colours), **Auto-Optimal**, **Magic Color**, **Pencil & Math Safe**, **Crisp B&W**, **Original (Cropped Only)**.

**Measured quality.** On a ground-truth test (a rendered page filmed by a simulated shaky, blurry webcam burst), compared with v1.3:
- **Natural Color** brings the handwriting +3.2 dB closer to the true page on blurry captures.
- **Deblurring** of a page blurred with σ = 2 px recovers +2.8 dB.
- **Multi-frame super-resolution** gives about 20 % more edge detail than camera-resolution fusion.
- **Colour:** paper hue is kept within 1°, and blue ink and highlighter keep their colour.

## Build from source

```bat
build_exe.bat
```

The script creates or reuses `.venv` and installs the pinned `requirements.txt`. It then generates the icon, runs `test_pipeline.py` (81 checks on synthetic pages with known ground truth: fingers on the page edge, a second sheet nearby, grid copybooks and ruled pages seen through a webcam, letters that must stay apart on blurry webcam pages, Natural Color, stroke weight, crop modes, EXIF, the auto-capture gate, settings changed mid-render, light notebook lines, and the resolution enhancer against cubic interpolation) and `test_ui.py` (20 checks that drive the real window offscreen with a fake camera: batch import order, New student, quick edits before Enter or Save, the unsaved-pages warning, camera errors and a camera driver that never returns), and runs PyInstaller with `ScanIn.spec`, which builds both outputs from one analysis. Finally it runs `--selftest` inside both compiled executables and checks that each one loads the resolution enhancer and writes a PDF. It also opens the real window once with `--smoke-gui`, which fails the build if anything is logged as an error, including on close.

The trained model, `models/ink_enhancer.onnx`, is committed, so a normal build doesn't need PyTorch. It's the v1.2 network, trained on the earlier stroke generator.

`tools/ink_data.py` now generates more realistic training data. It uses 19 open-source handwriting fonts from Google Fonts (SIL OFL, Latin and Cyrillic, fetched by `tools/get_fonts.py`), with crowded letters, bold pens and already-sharp pages mixed in. Two experimental models trained on it were compared with v1.2 on real handwriting:
- **A 2× super-resolution U-Net:** strokes came out too thin and grey.
- **A 1× network:** letters were better separated, but strokes were hollow or mottled.

Neither was clearly more readable, so neither was adopted.

To retrain:

```bat
pip install -r requirements-train.txt
python tools\get_fonts.py
python tools\train_ink_net.py --arch net --steps 5000
```

Other entry points:

```bat
python main.py                       :: run from source
python main.py --no-camera           :: import only
python test_pipeline.py --save out   :: tests + intermediate images
python test_ui.py                    :: offscreen GUI + camera-thread regression tests
ScanIn.exe --selftest DIR     :: headless pipeline check inside the .exe
ScanIn.exe --smoke-gui DIR    :: opens the real window with demo pages, saves a screenshot, exits
```

Errors in the GUI show a friendly dialog. Full tracebacks go to `scanner_error.log` next to the .exe, or to `%LOCALAPPDATA%\ScanIn` if that folder is read-only.

## Project layout

```
main.py                  entry point, excepthook, --selftest / --smoke-gui
core/resources.py        resource_path() (sys._MEIPASS aware), log/output paths
core/camera_manager.py   capture thread (a hung driver is abandoned, never crashes the app), DirectShow/MSMF + MJPG 1080p negotiation, bursts
core/condition_checker.py
core/burst_fusion.py
core/document_detector.py  hypothesis-and-verify page detection + inverse projection
core/hand_mask.py        finger/hand detection and blank-paper fill
core/ink_ai.py           offline AI ink enhancer (ONNX via OpenCV DNN, tiled)
models/ink_enhancer.onnx trained handwriting deblur/thinning network
tools/ink_data.py        synthetic webcam-degraded handwriting pairs (training data)
tools/train_ink_net.py   trains the network and exports ONNX (needs requirements-train.txt)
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
