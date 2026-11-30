# 🕵️ Forensic Sketch Studio

A Streamlit app for turning portraits into pencil sketches, composing
forensic-style face captions, and generating caption-driven sketches with
Stable Diffusion 1.5 + LoRA. Built from `forensic_ai_detection_.ipynb`.

**Works out of the box on any laptop** — the OpenCV engine needs no GPU and no
model download. The U-Net and diffusion engines light up automatically when
their dependencies and weights are available.

## Features

| Feature | Engine | Needs |
| --- | --- | --- |
| Photo → sketch | OpenCV colour-dodge | nothing (instant) |
| Photo → sketch | `Willie999/photo-to-sketch-unet` | PyTorch, ~GPU recommended |
| Caption builder | CelebA attribute grammar | nothing |
| Caption → sketch | SD 1.5 + your LoRA | PyTorch + diffusers |
| Batch convert + ZIP | OpenCV or U-Net | as above |

- 📷 Side-by-side preview, timing, and PNG download
- ✍️ Presets, random faces, seed / steps / guidance controls
- 🗂️ Batch conversion with progress and ZIP export
- ⚙️ Live environment status and setup instructions inside the app
- 🧹 Training pipeline cleaned up and made reproducible

## Quick start

```bash
# from the project folder
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Or double-click `run_app.bat` on Windows / run `./run_app.sh` on macOS.

The browser opens at <http://localhost:8501>.

### Enable the GPU engines

```bash
pip install -r requirements-gpu.txt
```

For CUDA, install the matching PyTorch wheels first:
<https://pytorch.org/get-started/locally/>

The U-Net is downloaded on first use (`Willie999/photo-to-sketch-unet`).
Text → sketch downloads `stable-diffusion-v1-5/stable-diffusion-v1-5` (~4 GB)
the first time it runs.

## Train the sketch LoRA

```bash
# 1. Build photo/sketch pairs (CelebA, via kagglehub)
pip install -r requirements-data.txt          # skipped if you installed the GPU stack
python scripts/prepare_pairs.py --output data/pairs --limit 3000 --engine unet

# On a machine without PyTorch, the OpenCV engine also works:
# python scripts/prepare_pairs.py --output data/pairs --limit 3000 --engine opencv

# 2. Fine-tune SD 1.5 (CUDA GPU required)
python scripts/train_lora.py --pairs-dir data/pairs \
    --output-dir models/sketch_lora --steps 800
```

The app discovers `models/sketch_lora/pytorch_lora_weights.safetensors`
automatically. Weights stay out of git.

## Project layout

```
forensic-sketch-studio/
├─ app.py                     # Streamlit UI (4 pages)
├─ sketch_studio/
│  ├─ captions.py             # CelebA caption grammar + presets
│  ├─ sketch.py               # OpenCV and U-Net sketch engines
│  └─ pipeline.py             # SD1.5 + LoRA loading / sampling
├─ scripts/
│  ├─ prepare_pairs.py        # notebook cells 0-8
│  └─ train_lora.py           # notebook cells 9-12 (+ the missing save step)
├─ models/README.md           # where LoRA weights live
├─ tests/test_core.py
├─ requirements.txt           # app-only, CPU friendly
├─ requirements-data.txt      # kagglehub + pandas for pair building
└─ requirements-gpu.txt       # torch / diffusers / training stack
```

### Notebook → repo mapping

| Notebook | Here |
| --- | --- |
| CelebA download + attribute CSV | `scripts/prepare_pairs.py` |
| `make_caption` | `sketch_studio/captions.py` |
| `unet_sketch`, `cv_sketch` | `sketch_studio/sketch.py` |
| Pair generation loop | `scripts/prepare_pairs.py` |
| SD1.5 + LoRA training loop | `scripts/train_lora.py` |
| Pipeline sampling | `sketch_studio/pipeline.py` |
| _(missing LoRA save)_ | implemented in `scripts/train_lora.py` |

The notebook's hard-coded `/content` · `/kaggle/working` paths and the
duplicated caption cell are gone; everything is configurable via CLI flags.

## Deploying

- **Streamlit Community Cloud / any CPU host:** deploy with `requirements.txt`.
  Photo → sketch (OpenCV) and the caption builder work; diffusion will be
  disabled automatically.
- **GPU host:** add `requirements-gpu.txt` and set the model cache directory.
  Check the license of SD 1.5 (`CreativeML OpenRAIL-M`) and CelebA before
  publishing generated content.

## Notes

- Sketches are artistic renderings. This is **not** a forensic identification
  or face-matching tool.
- The U-Net inference code mirrors the notebook's output handling, including
  the `trust_remote_code` model card.
- Tests: `python -m unittest discover -s tests -v`

## Credits

- `Willie999/photo-to-sketch-unet` (photo → sketch model)
- `stable-diffusion-v1-5/stable-diffusion-v1-5` (base diffusion model)
- CelebA (training attributes and photos)
