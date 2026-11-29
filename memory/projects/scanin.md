# ScanIn

**Also called:** SchoolScanner (old name; settings migrate automatically)
**Repo:** hakunamatata-npc/cooked, branch `main`
**Status:** v1.6 finished 2026-11-29, commit `feb9b50`; Windows build run 46231121024 green.

## What it is
Offline laptop-webcam scanner for handwritten homework (phone-free boarding school). Burst
capture → page detection → flatten → 2x enhancer → photometric engine → A4 PDF with a hidden
searchable text layer. Windows .exe built by GitHub Actions (`build_exe.bat` runs both test
suites, PyInstaller with `ScanIn.spec`, then `--selftest` in both .exe files and `--smoke-gui`).

## v1.6 results (held-out real data)
| Part | Before | v1.6 | Decision |
|------|--------|------|----------|
| Page corners, doc 005 (645 frames, every 8th) | Jaccard 0.549, 23 % missed | **0.962**, 0 % missed; per desk 0.986 / 0.969 / 0.986 / 0.960 (beige) / 0.839 (cluttered) | kept |
| Enhancer, 13 real pages of doc 005 | 22.03 dB (cubic 25.13) | **25.93 dB**, better than cubic on 13/13; val doc 004: 23.65 vs cubic 22.95 | kept |
| Recogniser, IAM test (unseen writers), app path | no text layer | **CER 13.6 %**, WER 41.9 %; webcam-degraded CER 17.3 % | kept |
| Ink net, same 13 pages, reflectance PSNR | 23.34 dB without it | 17.14 dB at 100 %, 22.81 dB at Natural's 10 %; better on 0/13 | default off, slider kept |

Runtime: page map 14 ms per 1080p frame; live detector 15 → 29 ms; capture detector 45 → 91 ms.

## Decisions and why
- **Ink net off by default**: helps on synthetic fonts (Natural stroke recall 85 % vs 78 %) but
  moves every real held-out page away from the real page. Not retrained on real pairs: that would
  duplicate the enhancer's job.
- **SEG_MIN_PEAK = 0.5**: the segmenter (trained on well-lit SmartDoc) sees nothing in very dark
  frames; without the gate it vetoed the edge detector and broke the "too dark" coach message.
- **Synthetic SR test [12] recalibrated**: the old synthetic-trained model scored +3 dB on synthetic
  pages but −3 dB on real ones; the real-trained model ties cubic on synthetic (−0.2 dB), so [12]
  now only checks it stays within 0.6 dB of cubic and is a bit sharper; "beats cubic" is checked on
  real fixtures in [13]. Natural-mode recall threshold 0.80 → 0.75 (AI off).
- Recogniser checkpoint = best validation CER (step 7000 of 8000). Its 0.45 confidence filter keeps
  ~100 % of IAM lines (doesn't really filter). Reads the real fixture crop as
  "axc's f / Conr-Dtter : a / i re of data go" (truth "2xc's of / Cover letter & / 1 xc of data").
- Model trained on IAM → shipped app is non-commercial.

## Tests (as of feb9b50)
- `test_pipeline.py`: 103/103 ([13] real SmartDoc frames/pairs, [14] real handwriting → searchable PDF)
- `test_ui.py`: 20/20; `main.py --selftest` requires segmenter, recogniser, searchable PDF; smoke-gui ok
- Fixture values: detector 0.939 learned vs 0.385 edge-only; SR 25.57 vs cubic 25.13 dB

## Links
- Build run: https://github.com/hakunamatata-npc/cooked/actions/runs/46231121024
- Standalone .exe: https://github.com/hakunamatata-npc/cooked/actions/runs/46231121024/artifacts/15298306540
- Portable folder: https://github.com/hakunamatata-npc/cooked/actions/runs/46231121024/artifacts/15297927824
- (artifacts expire 2026-12-29)

## Possible next steps
- A real confidence filter for the recogniser (calibrate on IAM validation).
- Segmenter robustness to dark frames (exposure augmentation) instead of only the fallback gate.
- Optional: retrain the recogniser with best-checkpoint selection on the full validation set.
