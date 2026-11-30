"""Forensic Sketch Studio — Streamlit UI.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import inspect
import io
import random
import time
import zipfile
from pathlib import Path

from PIL import Image, ImageOps
import streamlit as st

from sketch_studio import __version__, captions, pipeline, sketch

ROOT = Path(__file__).resolve().parent
LORA_DIR = ROOT / "models" / "sketch_lora"

st.set_page_config(
    page_title="Forensic Sketch Studio",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# st.image renamed its width option between releases; support both.
_IMAGE_WIDTH_KW = (
    "use_container_width"
    if "use_container_width" in inspect.signature(st.image).parameters
    else "use_column_width"
)


def show_image(image: Image.Image, caption: str | None = None) -> None:
    st.image(image, caption=caption, **{_IMAGE_WIDTH_KW: True})


def png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner=False)
def get_unet(device: str):
    return sketch.load_unet(device)


@st.cache_resource(show_spinner=False)
def get_text2img(device: str, lora_path: str | None):
    return pipeline.load_text2img(lora_path, device)


def sidebar() -> str:
    env = pipeline.environment()
    with st.sidebar:
        st.markdown("## 🕵️ Sketch Studio")
        st.caption(f"v{__version__} · built from `forensic_ai_detection_.ipynb`")

        page = st.radio(
            "Mode",
            [
                "📷 Photo → Sketch",
                "✍️ Caption → Sketch",
                "🗂️ Batch convert",
                "⚙️ Setup & training",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Runtime**")

        def badge(ok: bool, label: str) -> None:
            st.markdown(f"{'🟢' if ok else '⚪'} {label}")

        badge(True, "OpenCV engine")
        badge(env["torch"] and env["transformers"] and env["torchvision"], "Photo U-Net")
        badge(env["diffusers"] and env["torch"], "SD1.5 text → sketch")
        badge(pipeline.lora_ready(LORA_DIR), "Trained LoRA weights")
        st.caption(f"Device: **{env['device'].upper()}**")

        if env["device"] == "cpu":
            st.info("CPU mode: OpenCV is instant, diffusion is slow.", icon="🐢")

        st.divider()
        st.caption("Sketches are generated locally. Nothing is uploaded anywhere.")
    return page


def page_photo() -> None:
    st.markdown("## Photo → Sketch")
    st.caption(
        "Turn a portrait into a forensic-style pencil sketch. "
        "OpenCV works everywhere; the U-Net adds learned shading when PyTorch is installed."
    )

    env = pipeline.environment()
    unet_ok = sketch.unet_available()
    engines = ["OpenCV (instant, CPU)"]
    engines.append("U-Net (learned, needs PyTorch)" if unet_ok else "U-Net (not installed)")

    left, right = st.columns([1, 1.15], gap="large")

    with left:
        upload = st.file_uploader(
            "Upload a photo", type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="photo_upload",
        )
        engine = st.radio("Engine", engines, horizontal=True)
        size = st.select_slider("Output size", [256, 384, 512, 768], value=512)

        smoothness, gamma = 21, 1.0
        if engine.startswith("OpenCV"):
            smoothness = st.slider(
                "Shading softness", 5, 51, 21, step=2,
                help="Larger values give softer, wider pencil shading.",
            )
            gamma = st.slider(
                "Brightness", 0.6, 1.6, 1.0, step=0.05,
                help="Above 1.0 lightens the sketch, below 1.0 darkens it.",
            )

        run = st.button("Create sketch", type="primary", use_container_width=True)

        if engine.startswith("U-Net") and not unet_ok:
            st.warning(
                "U-Net needs `torch`, `torchvision` and `transformers`. "
                "See **Setup & training** → `pip install -r requirements-gpu.txt`."
            )

    if run:
        if upload is None:
            st.warning("Upload a photo first.")
        elif engine.startswith("U-Net") and not unet_ok:
            st.error("The U-Net engine is not available in this environment.")
        else:
            image = ImageOps.exif_transpose(Image.open(upload))
            started = time.perf_counter()
            try:
                with st.spinner("Sketching…"):
                    if engine.startswith("OpenCV"):
                        result = sketch.opencv_sketch(
                            image, size=size, smoothness=smoothness, gamma=gamma
                        )
                    else:
                        model, torch = get_unet(env["device"])
                        result = sketch.unet_sketch(
                            model, torch, image, env["device"], size=size
                        )
                st.session_state["photo_result"] = {
                    "original": image.convert("RGB"),
                    "sketch": result,
                    "engine": engine.split(" (")[0],
                    "seconds": time.perf_counter() - started,
                }
            except Exception as exc:  # noqa: BLE001 - surface any backend failure
                st.error(f"Sketching failed: {exc}")

    with right:
        result = st.session_state.get("photo_result")
        if not result:
            st.info("Your sketch will appear here. OpenCV mode needs no GPU.", icon="🖼️")
        else:
            c1, c2 = st.columns(2)
            with c1:
                show_image(result["original"], "Original")
            with c2:
                show_image(result["sketch"], f"{result['engine']} sketch")

            m1, m2, m3 = st.columns(3)
            m1.metric("Engine", result["engine"])
            m2.metric("Time", f"{result['seconds']:.2f} s")
            m3.metric("Size", f"{result['sketch'].width}px")

            name = Path(upload.name).stem if upload is not None else "portrait"
            st.download_button(
                "⬇️ Download sketch (PNG)",
                data=png_bytes(result["sketch"]),
                file_name=f"{name}_sketch.png",
                mime="image/png",
                use_container_width=True,
            )


def _init_caption_widgets() -> None:
    st.session_state.setdefault("w_Male", "Man")
    for key, value in captions.DEFAULTS.items():
        if key != "Male":
            st.session_state.setdefault(f"w_{key}", bool(value))
    st.session_state.setdefault("gen_results", None)


def _apply_attributes(values: dict[str, int]) -> None:
    st.session_state["w_Male"] = "Man" if values["Male"] else "Woman"
    for key, value in values.items():
        if key != "Male":
            st.session_state[f"w_{key}"] = bool(value)


def _current_attributes() -> dict[str, int]:
    values = {"Male": 1 if st.session_state["w_Male"] == "Man" else 0}
    for key, _label in captions.FEATURES:
        values[key] = int(bool(st.session_state.get(f"w_{key}", False)))
    values["No_Beard"] = int(bool(st.session_state.get("w_No_Beard", False)))
    return values


def page_caption() -> None:
    _init_caption_widgets()
    st.markdown("## Caption → Sketch")
    st.caption(
        "Compose the same caption format the LoRA was trained on, then sample a sketch "
        "with Stable Diffusion 1.5."
    )

    st.markdown("**Quick presets**")
    cols = st.columns(5)
    for col, (name, preset) in zip(cols, captions.PRESETS.items()):
        if col.button(name, use_container_width=True):
            _apply_attributes(preset)
            st.rerun()
    if cols[-1].button("🎲 Random", use_container_width=True):
        _apply_attributes(captions.random_values(random.Random()))
        st.rerun()

    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown("#### Attributes")
        st.radio("Subject", ["Man", "Woman"], horizontal=True, key="w_Male")

        groups = [
            ["Young", "Bald", "Eyeglasses", "Smiling"],
            ["Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair"],
            ["Mustache", "Goatee", "No_Beard", "Big_Nose", "Pointy_Nose"],
        ]
        for group in groups:
            gcols = st.columns(len(group))
            for col, key in zip(gcols, group):
                label = dict(captions.FEATURES).get(key, "Clean shaven")
                col.checkbox(label, key=f"w_{key}")

        values = _current_attributes()
        prompt = captions.build_caption(values)

        st.markdown("#### Prompt")
        st.code(prompt, language=None)

        with st.expander("Generation settings"):
            steps = st.slider("Inference steps", 10, 60, 30)
            guidance = st.slider("Guidance scale", 1.0, 12.0, 7.5, step=0.5)
            count = st.slider("Images", 1, 4, 1)
            seed = st.number_input("Seed", 0, 2**31 - 1, 0, step=1)

        env = pipeline.environment()
        use_lora = st.toggle(
            "Use trained LoRA",
            value=pipeline.lora_ready(LORA_DIR),
            disabled=not pipeline.lora_ready(LORA_DIR),
            help=f"Expected at {LORA_DIR}",
        )

        ready = pipeline.text2img_ready(LORA_DIR if use_lora else None)
        generate = st.button(
            "Generate sketch", type="primary", use_container_width=True,
            disabled=not ready,
        )

        if not pipeline.text2img_ready(None):
            st.warning("Diffusion backend not installed. Run the Setup page steps.")
        elif use_lora and not pipeline.lora_ready(LORA_DIR):
            st.warning(f"No LoRA weights in `{LORA_DIR}`. Train them or disable LoRA.")

    with right:
        st.markdown("#### Result")
        if generate:
            started = time.perf_counter()
            try:
                with st.spinner("Loading pipeline (first run downloads ~4 GB)…"):
                    pipe = get_text2img(
                        env["device"], str(LORA_DIR) if use_lora else None
                    )
                with st.spinner("Sampling…"):
                    images = pipeline.generate(
                        pipe, prompt, steps=steps, guidance=guidance,
                        seed=int(seed), count=int(count),
                    )
                st.session_state["gen_results"] = {
                    "images": images,
                    "prompt": prompt,
                    "seconds": time.perf_counter() - started,
                    "lora": use_lora,
                }
            except Exception as exc:  # noqa: BLE001 - surface backend failure
                st.session_state["gen_results"] = None
                st.error(f"Generation failed: {exc}")

        result = st.session_state.get("gen_results")
        if not result:
            st.info(
                "Generated sketches appear here. Install the GPU extras and a trained "
                "LoRA for the best results.",
                icon="🖼️",
            )
        else:
            for i, image in enumerate(result["images"]):
                show_image(image, f"{result['prompt']}" if len(result["images"]) == 1
                           else f"Sample {i + 1}")
            st.caption(
                f"{'LoRA' if result['lora'] else 'Base SD1.5'} · "
                f"{result['seconds']:.1f} s"
            )
            st.download_button(
                "⬇️ Download first sketch",
                data=png_bytes(result["images"][0]),
                file_name="generated_sketch.png",
                mime="image/png",
                use_container_width=True,
            )


def page_batch() -> None:
    st.markdown("## Batch convert")
    st.caption("Sketch many photos at once and download them as a ZIP.")

    uploads = st.file_uploader(
        "Upload photos",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch_upload",
    )

    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    unet_ok = sketch.unet_available()
    engine = c1.radio(
        "Engine",
        ["OpenCV (instant, CPU)"]
        + (["U-Net (learned, needs PyTorch)"] if unet_ok else []),
        key="batch_engine",
    )
    smoothness = c2.slider("Shading softness", 5, 51, 21, step=2, key="batch_smooth")
    size = c3.select_slider("Size", [256, 384, 512], value=512, key="batch_size")

    if st.button("Convert all", type="primary", disabled=not uploads):
        results, archive = [], io.BytesIO()
        device = pipeline.environment()["device"]
        progress = st.progress(0.0, text="Starting…")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
            for i, upload in enumerate(uploads):
                progress.progress(i / len(uploads), text=f"{upload.name} ({i + 1}/{len(uploads)})")
                try:
                    image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
                    if engine.startswith("OpenCV"):
                        out = sketch.opencv_sketch(
                            image, size=size, smoothness=smoothness
                        )
                    else:
                        model, torch = get_unet(device)
                        out = sketch.unet_sketch(model, torch, image, device, size=size)
                    stem = Path(upload.name).stem
                    fname = f"{stem}_{i + 1}_sketch.png"
                    zf.writestr(fname, png_bytes(out))
                    results.append({"name": fname, "image": out})
                except Exception as exc:  # noqa: BLE001 - keep batch going
                    st.error(f"{upload.name}: {exc}")
            progress.progress(1.0, text="Done")
        st.session_state["batch_results"] = results
        st.session_state["batch_zip"] = archive.getvalue()

    results = st.session_state.get("batch_results") or []
    if results:
        st.success(f"Converted {len(results)} photo(s).")
        grid = st.columns(4)
        for i, item in enumerate(results):
            with grid[i % 4]:
                show_image(item["image"], item["name"])
        st.download_button(
            "⬇️ Download ZIP",
            data=st.session_state["batch_zip"],
            file_name="sketches.zip",
            mime="application/zip",
            use_container_width=True,
        )


def page_setup() -> None:
    st.markdown("## Setup & training")
    env = pipeline.environment()

    st.markdown("### 1. Install")
    st.code(
        "pip install -r requirements.txt\n"
        "pip install -r requirements-gpu.txt   # PyTorch + diffusers stack",
        language="bash",
    )

    st.markdown("### 2. Prepare photo/sketch pairs (optional)")
    st.code(
        "python scripts/prepare_pairs.py --output data/pairs --limit 3000 --engine unet",
        language="bash",
    )
    st.caption(
        "Downloads CelebA via kagglehub, converts photos with the U-Net (or OpenCV with "
        "`--engine opencv`) and writes `metadata.jsonl`."
    )

    st.markdown("### 3. Train the LoRA")
    st.code(
        "python scripts/train_lora.py --pairs-dir data/pairs "
        "--output-dir models/sketch_lora --steps 800",
        language="bash",
    )
    st.caption(
        "The app picks up `models/sketch_lora/pytorch_lora_weights.safetensors` "
        "automatically. On CPU this is impractical; use a CUDA GPU or Colab."
    )

    st.markdown("### 4. Run")
    st.code("streamlit run app.py", language="bash")

    st.divider()
    st.markdown("### Environment")
    rows = [
        ("OpenCV", True, "photo → pencil sketch, always available"),
        ("PyTorch", env["torch"], f"device: {env['device']}"),
        ("torchvision", env["torchvision"], "U-Net preprocessing"),
        ("transformers", env["transformers"], "photo-to-sketch U-Net"),
        ("diffusers", env["diffusers"], "Stable Diffusion 1.5 pipeline"),
        ("accelerate", env["accelerate"], "fast model loading"),
        ("LoRA weights", pipeline.lora_ready(LORA_DIR), str(LORA_DIR)),
    ]
    for name, ok, detail in rows:
        st.markdown(f"{'🟢' if ok else '⚪'} **{name}** — {detail}")

    st.divider()
    st.markdown("### How this maps to the notebook")
    st.markdown(
        "- **CelebA captions** → `sketch_studio/captions.py`\n"
        "- **U-Net + OpenCV sketch functions** → `sketch_studio/sketch.py`\n"
        "- **SD1.5 + LoRA sampling** → `sketch_studio/pipeline.py`\n"
        "- **Pair generation / training cells** → `scripts/prepare_pairs.py`, "
        "`scripts/train_lora.py`\n"
        "- **Notebook cleanup:** the missing LoRA save step is implemented, "
        "paths are configurable, and `/content` · `/kaggle/working` assumptions are gone."
    )
    st.caption(
        "Models used: Willie999/photo-to-sketch-unet and "
        "stable-diffusion-v1-5/stable-diffusion-v1-5."
    )


def main() -> None:
    page = sidebar()
    if page.startswith("📷"):
        page_photo()
    elif page.startswith("✍️"):
        page_caption()
    elif page.startswith("🗂️"):
        page_batch()
    else:
        page_setup()

    st.divider()
    st.caption("Forensic Sketch Studio · runs locally · not a forensic identification tool.")


if __name__ == "__main__":
    main()
