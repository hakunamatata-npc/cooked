# ScanIn v1.6 – real-photo training: handoff

The goal is to retrain ScanIn's learned parts on real photos only:
- page corners
- the 2× resolution enhancer
- a new handwriting recogniser for searchable PDFs

Then evaluate the whole app on held-out real frames and ship v1.6 from `main` (the Windows .exe comes from GitHub Actions).

## Environment

The datasets come from hosts the default cloud environment blocks. Use the personal cloud environment **`cooked`**, which allows these hosts plus the package registries:
- `zenodo.org`
- `huggingface.co`
- `us.aws.cdn.hf.co`

The machine has 4 CPU cores and no GPU, so run training jobs one at a time. Running three at once roughly tripled each job's time.

Do **not** `kill -STOP` a background job: the harness treats it as failed and kills it.

Training environment (separate from the app's `requirements.txt`):

```bash
uv venv /tmp/trainenv && uv pip install --python /tmp/trainenv/bin/python "jax[cpu]==0.12.1" optax==0.2.9 onnx==1.23.2 opencv-python-headless==5.1.0.95 numpy==2.5.5 pyarrow
```

For the app and its tests, use a second venv with `requirements.txt`. `pypdf` is handy for checking PDFs.

## Data (real photos only)

| Dataset | Use | Licence | Get it |
|---|---|---|---|
| SmartDoc 2015 Challenge 1 | Real phone videos of 30 documents on 5 desks; corners marked on every frame (150 videos, about 25k frames, 1920×1080) | CC BY 4.0, credit Chazalon et al., ICDAR 2015 | `curl -L -o testDataset.tar.gz https://zenodo.org/api/records/1230218/files/testDataset.tar.gz/content` (1.5 GB) |
| IAM handwriting, line level | 10,373 real handwritten English lines, 657 writers | Non-commercial research and teaching. Do not commit IAM images. | `https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/{train,validation,test}.parquet` |

**Split, used everywhere** (`tools/smartdoc.py`):
- SmartDoc documents 001–003 train the models.
- Document 004 validates and tunes.
- Document 005 is the final test. It is never trained on and covers all 5 desks; desk 5 is cluttered.

**Fixtures already in the repository:** `test_data/` holds small real CC BY fixtures for CI tests:
- 6 held-out frames with corners (`frames.json`)
- a real handwriting crop: `letter005_handwritten_notes.png`, reading "2xc's of / Cover letter & / 1 xc of data"
- 4 real enhancer pairs

## Status

| Part | Code | Status |
|---|---|---|
| Corner recognition | `tools/train_page_segmenter.py`, `core/page_segmenter.py`, `core/document_detector.py` (learned page map → extra hypotheses + `_combine` scoring), `tools/tune_page_detector.py`, `tools/eval_page_detection.py` | Code done; the model was still training at handoff. |
| Resolution enhancer on real pairs | `tools/real_sr_pairs.py`, `tools/train_super_resolution.py --real-pairs/--real-val/--init` | Pairs built and tested; fine-tune was running at handoff. |
| Handwriting recogniser + searchable PDF | `tools/train_text_recognizer.py`, `core/text_recognition.py` (line finder, CTC decode), `core/pdf_exporter.py` (built-in PDF writer with an invisible text layer, `export_pdf(..., searchable=True)` default) | Code done; only a 200-step smoke model exists. |
| Rename to ScanIn | Whole repository, plus a one-time QSettings migration from SchoolScanner | Done (`271d8e4`). |

Corner recognition details:
- **Baseline, edge-only, on held-out doc 005 (every 8th frame):** mean Jaccard **0.549**; 47% of frames ≥ 0.90; 23% missed.
- **By desk:** bg01 0.89, bg02 0.46, bg03 0.87, bg04 (beige) **0.01**, bg05 (cluttered) **0.08**.
- **Smoke model:** after 100 steps, mask IoU 0.754 on doc 004.
- **Not tuned yet:** the `SEG_*` constants in `document_detector.py` are first guesses. Tune them with `tune_page_detector.py`.
- **Without the model:** the detector behaves exactly as before.

Resolution enhancer details:
- **Pairs:** 85 training pages and 13 test pages. The input is a real far view. The target is the median of up to 12 closer real views of the same document from desks 01–04, each ECC-aligned and brightness-matched. Mean alignment correlation is 0.94.
- **Key finding:** on real held-out pairs the current synthetic-trained `core/models/page_sr_x2.onnx` scores **21.90 dB, against 25.13 dB for bicubic**. It over-sharpens relative to real camera images, so fine-tuning on real pairs is needed. Check the result visually too: the fused target is slightly soft, and the app also caps bright halos.

Handwriting recogniser and searchable PDF details:
- **Training speed:** about 0.9 s per step when it has the CPU to itself.
- **Smoke model:** validation CER 64% after 200 steps.
- **OpenCV check:** output matches JAX (64.4% against 63.9% on the same lines).
- **PDF writer:** checked with strict pypdf and pdftotext. Text is extracted correctly, and A4 portrait and landscape pages come out right.

## Commands, in order

```bash
D=/path/to/smartdoc/testDataset; I=/path/to/iam; PY=/tmp/trainenv/bin/python
# 1. corner model (about 45 min alone) -> tune -> evaluate
$PY tools/train_page_segmenter.py --smartdoc $D --out core/models/page_segmenter.onnx --steps 2500 --every 3
$PY tools/tune_page_detector.py --smartdoc $D          # then set SEG_POW / SEG_FLOOR / SEG_EDGE_REF
python tools/eval_page_detection.py --smartdoc $D --every 8   # target: well above 0.549; compare use_learned=False
# 2. enhancer on real pairs (about 15 min build + about 15 min fine-tune)
$PY tools/real_sr_pairs.py --smartdoc $D --split test --per-doc 4 --out pairs_test.npz
$PY tools/real_sr_pairs.py --smartdoc $D --split train --per-doc 6 --out pairs_train.npz
$PY tools/train_super_resolution.py --real-pairs pairs_train.npz --real-val pairs_test.npz \
    --init core/models/page_sr_x2.onnx --steps 3000 --lr 3e-4 --out core/models/page_sr_x2.onnx
# 3. handwriting recogniser (about 2 h alone)
$PY tools/train_text_recognizer.py --data $I --out core/models/handwriting_ctc.onnx --steps 8000 --eval-every 1000
```

Keep a model only if it beats what it replaces on the **held-out** data (doc 005 / the IAM test set). Report the numbers honestly.

## Remaining work after training

1. **Packaging:** add `core/models/page_segmenter.onnx` and `core/models/handwriting_ctc.onnx` to the `datas` in `ScanIn.spec`.
2. **Self-test:** in `main.run_selftest`, require both models to load, and check that the exported PDF has a text layer (`engine == "searchable"` when text is found).
3. **Tests in `test_pipeline.py`:**
   - [13] Real photos: the detector's Jaccard on the `test_data/smartdoc` frames, learned against `use_learned=False`; enhancer PSNR on `test_data/real_sr` against cubic.
   - [14] Text: `recognize_page` on the handwriting fixture should find some of "letter" / "data" / "of". Then `export_pdf` → `engine == "searchable"`, and the bytes contain `3 Tr`.
   - Set thresholds from measured values, with a margin.
4. **Smoke test:** `--smoke-gui` fails if anything is logged as an error, so it needs all models present.
5. **Clean up:** delete the stray `scanner_error.log` before running the smoke test.
6. **Ink network** (the other agent's `models/ink_enhancer.onnx`): it is trained on synthetic fonts and has a stylised target (thin, dark, separated strokes). No real photo has such a target. Either leave it, or fine-tune it on real inputs with targets derived from the real fused high-res pages. Its trainer uses PyTorch, which is not installed here. Decide this, and say what you decided.
7. **Docs and release:**
   - README: a v1.6 section with real-photo results, plus dataset credits and licences. SmartDoc must be credited (CC BY 4.0); IAM is non-commercial.
   - Bump `APP_VERSION` / `version_info.txt` if releasing a new version.
8. **Commit and build:** commits so far used `[skip ci]`. The final commit without it runs the Windows build. Give the user the artifact link `https://github.com/hakunamatata-npc/cooked/actions/runs/<id>/artifacts/<id>`. The artifact host can't be downloaded from the sandbox.
