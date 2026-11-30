"""Lazy loaders and generation helpers for the heavy backends (SD1.5 + LoRA)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

from PIL import Image

SD_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LORA_FILENAME = "pytorch_lora_weights.safetensors"


def module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False


def environment() -> dict[str, Any]:
    """Report which optional backends are ready on this machine."""
    torch_ok = module_available("torch")
    device = "cpu"
    if torch_ok:
        try:
            import torch

            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
        except Exception:  # pragma: no cover - defensive
            torch_ok = False

    return {
        "torch": torch_ok,
        "transformers": module_available("transformers"),
        "diffusers": module_available("diffusers"),
        "peft": module_available("peft"),
        "accelerate": module_available("accelerate"),
        "torchvision": module_available("torchvision"),
        "device": device,
        "gpu": device == "cuda",
    }


def unet_ready() -> bool:
    env = environment()
    return bool(env["torch"] and env["transformers"] and env["torchvision"])


def lora_ready(lora_dir: str | Path | None) -> bool:
    if not lora_dir:
        return False
    path = Path(lora_dir)
    if not path.exists():
        return False
    return (path / LORA_FILENAME).exists() or (path / "adapter_config.json").exists()


def text2img_ready(lora_dir: str | Path | None = None) -> bool:
    env = environment()
    needed = ("torch", "diffusers", "transformers", "accelerate")
    return all(env[name] for name in needed) and (lora_dir is None or lora_ready(lora_dir))


def load_text2img(
    lora_dir: str | Path | None = None,
    device: str | None = None,
) -> Any:
    """Load SD1.5 (+ optional LoRA) and return a diffusers pipeline."""
    try:
        import torch
        from diffusers import StableDiffusionPipeline
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "diffusers/torch are missing. Install requirements-gpu.txt first."
        ) from exc

    device = device or environment()["device"]
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        SD_MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if device == "cpu":
        pipe.enable_attention_slicing()

    if lora_dir:
        if not lora_ready(lora_dir):
            raise RuntimeError(
                f"No LoRA weights found in {lora_dir}. "
                "Run scripts/train_lora.py first or uncheck 'Use LoRA'."
            )
        pipe.load_lora_weights(str(lora_dir))

    return pipe


def generate(
    pipe: Any,
    prompt: str,
    steps: int = 30,
    guidance: float = 7.5,
    seed: int = 0,
    count: int = 1,
) -> list[Image.Image]:
    """Generate ``count`` sketch images for one prompt."""
    import torch

    device = str(getattr(pipe, "device", "cpu"))
    gen = torch.Generator(device="cpu" if device == "cpu" else device)
    gen.manual_seed(int(seed))

    result = pipe(
        [prompt] * int(count),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=gen,
    )
    return list(result.images)
