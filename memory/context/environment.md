# Environment and commands

## Cloud environment
- Personal cloud environment **`cooked`**: limited network + package registries, allowed hosts
  `zenodo.org`, `huggingface.co`, `us.aws.cdn.hf.co` (HF redirects downloads there).
  The "Default" environment blocks these hosts.
- Machine: 4 CPU cores, no GPU, ~15 GB RAM. One training job at a time; never `kill -STOP`.
- Helper cloud sessions started by Claude can't push to `main` (their permission check
  refuses); retrain in the main session instead, or the user approves in the helper.

## Setup
```bash
uv venv /tmp/trainenv && uv pip install --python /tmp/trainenv/bin/python \
  "jax[cpu]==0.12.1" optax==0.2.9 onnx==1.23.2 opencv-python-headless==5.1.0.95 numpy==2.5.5 pyarrow
uv venv /tmp/appenv --python 3.12 && uv pip install --python /tmp/appenv/bin/python -r requirements.txt pypdf pyflakes
apt-get install -y libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3   # Qt offscreen tests
```

## Data (keep in own dirs, run Python on it with -I)
- SmartDoc: 8 parallel byte-range curls of
  `https://zenodo.org/api/records/1230218/files/testDataset.tar.gz/content` take ~3 min
  (a single curl ~1.2 MB/s ≈ 20 min). Check size 1516923675.
- IAM: `https://huggingface.co/datasets/Teklia/IAM-line/resolve/main/data/{train,validation,test}.parquet`

## Training times (4 cores, alone)
| Job | Command | Time |
|-----|---------|------|
| page segmenter | `train_page_segmenter.py --steps 2000 --every 3` | ~32-38 min |
| real SR pairs | `real_sr_pairs.py` train 001-003 / val 004 / test 005 | ~15 min total |
| SR fine-tune | `train_super_resolution.py --real-pairs --real-val --init --steps 3000 --lr 3e-4` | ~15 min (33 min on 1 core) |
| recogniser | `train_text_recognizer.py --steps 8000 --eval-every 1000` | ~2.1 h |

Full command list: README "Trained on real photos" → Reproduce.

## Checks before shipping
```bash
python -m pyflakes main.py core ui tools test_ui.py test_pipeline.py
python test_pipeline.py
QT_QPA_PLATFORM=offscreen python test_ui.py
python main.py --selftest OUT && QT_QPA_PLATFORM=offscreen python main.py --smoke-gui OUT
```
`scanner_error.log` (gitignored) may appear empty after the smoke test: the writability probe creates it.
