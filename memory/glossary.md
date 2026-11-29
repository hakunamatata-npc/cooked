# Glossary

Shorthand used in the ScanIn project.

## Datasets and splits
| Term | Meaning | Context |
|------|---------|---------|
| SmartDoc | SmartDoc 2015 Challenge 1 (Chazalon et al., ICDAR 2015), zenodo record 1230218, `testDataset.tar.gz` 1,516,923,675 bytes, md5 4b4c2e94fb1b8d9180d7ad07c4acffa5 | CC BY 4.0; credit in README |
| doc 001-003 | SmartDoc documents used for training | `tools/smartdoc.py` split |
| doc 004 | validation: tuning `SEG_*`, choosing SR settings | never the final number |
| doc 005 | final held-out test, all 5 desks | touched once per model |
| bg01..bg05 | SmartDoc desks; bg04 = beige (hardest for edges), bg05 = cluttered | |
| IAM | IAM handwriting lines via huggingface.co/datasets/Teklia/IAM-line (train 6,482 / val 976 / test 2,915 lines) | non-commercial research/teaching only |
| test_data/ | small CC BY SmartDoc excerpts for CI: 6 frames (`frames.json`), handwriting crop, 4 SR pairs | |

## Models
| Term | File | Notes |
|------|------|-------|
| page segmenter | `core/models/page_segmenter.onnx` | small U-Net; used by `core/document_detector.py` via `SEG_*` constants |
| SR, enhancer | `core/models/page_sr_x2.onnx` | FSRCNN-style residual 2x; fine-tuned on real pairs |
| recogniser, CTC | `core/models/handwriting_ctc.onnx` | ~0.9M weights, 40 px line height, greedy CTC |
| ink net, AI sharpening | `models/ink_enhancer.onnx` | v1.2 synthetic-font model; default strength 0 since v1.6 |

## Code constants
| Term | Meaning |
|------|---------|
| SEG_POW / SEG_FLOOR / SEG_EDGE_REF | how edge score and page-map IoU combine (2.0 / 0.35 / 0.5, tuned on doc 004) |
| SEG_MIN_PEAK | page map used only if its peak > 0.5 (dark frames fall back to edge-only) |
| MIN_CONFIDENCE (detector) | 0.06: below it the frame counts as "no page" |
| DEFAULT_OVERRIDES["ai"] | ink net strength, 0 since v1.6 (`core/auto_optimizer.py`) |
| REAL_* thresholds | real-photo test thresholds at top of `test_pipeline.py` |

## Measures
| Term | Meaning |
|------|---------|
| Jaccard | SmartDoc IoU of the page quad in the document's own frame |
| mask IoU | segmenter's pixel IoU on doc 004 during training |
| PSNR (real pairs) | enhancer output vs fused real target, through `super_resolution.upscale` |
| reflectance PSNR | same, after illumination normalisation (used for the ink net) |
| CER / WER | character / word error rate of the recogniser |

## Process words
| Term | Meaning |
|------|---------|
| keep rule | a model ships only if it beats its predecessor on held-out real data |
| app path | measured through the app's own runtime code (OpenCV DNN), not the trainer |
| `[skip ci]` | commit that does not trigger the Windows build; release commits must not use it |
| smoke | `main.py --smoke-gui DIR`; fails if anything is logged as an error |
