# Memory

## Me
Student hackathon team building **ScanIn**: an offline Windows webcam scanner for handwritten
homework in a phone-free boarding school (PySide6 + OpenCV; models run as ONNX through cv2.dnn).

## Projects
| Name | What |
|------|------|
| **ScanIn v1.6** | Done (commit `feb9b50` on `main`). Models trained on real photos only; Windows build green. → memory/projects/scanin.md |

`docs/HANDOFF_v1.6.md` is historical (written while training was still running); the results are in memory/projects/scanin.md and README "What's new in 1.6".

## Terms
| Term | Meaning |
|------|---------|
| **SmartDoc** | SmartDoc 2015 Challenge 1: real phone videos of documents on 5 desks, corners on every frame (CC BY 4.0) |
| **doc 001-003 / 004 / 005** | SmartDoc split: train / validate+tune / final held-out test (never trained or tuned on) |
| **IAM** | IAM handwriting lines (non-commercial only; never commit IAM images) |
| **Jaccard** | SmartDoc page-detection score (0.549 edge-only → 0.962 in v1.6) |
| **page segmenter** | `core/models/page_segmenter.onnx`, learned page map for corner detection |
| **SR / enhancer** | `core/models/page_sr_x2.onnx`, 2x resolution enhancer |
| **recogniser** | `core/models/handwriting_ctc.onnx`, CTC handwriting reader → searchable PDF |
| **ink net** | `models/ink_enhancer.onnx`, synthetic-trained AI sharpening; OFF by default since v1.6 |
| **real pairs** | far real view → median of closer real views of the same page (`tools/real_sr_pairs.py`) |
| **cooked env** | personal cloud environment allowing zenodo.org, huggingface.co, us.aws.cdn.hf.co |
→ Full glossary: memory/glossary.md

## Preferences (rules)
- Honest, measured results: **keep a model only if it beats what it replaces on held-out real data**; report numbers, including bad ones.
- Train on **real photos only**, no synthetic data.
- Work **on `main`** only; push fast-forward only; **never force-push**; don't touch other branches.
- Release commits **without `[skip ci]`** (that triggers the Windows .exe build); give the artifact link.
- 4 CPU cores: **one training job at a time**; never `kill -STOP` a background job.
- Before shipping: pyflakes, `test_pipeline.py`, `test_ui.py`, `main.py --selftest`, `--smoke-gui` must all pass.
- Test thresholds come from measured values with a margin; say so when one is changed.
→ Environment, commands and data: memory/context/environment.md
