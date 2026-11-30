"""Photo-to-sketch engines.

Both engines are import-safe on machines without PyTorch: the heavy imports
only happen when the U-Net is actually loaded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps

UNET_MODEL_ID = "Willie999/photo-to-sketch-unet"


def _load_image(image: Image.Image, size: int) -> Image.Image:
    img = ImageOps.exif_transpose(image).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    return img


def opencv_sketch(
    image: Image.Image,
    size: int = 512,
    smoothness: int = 21,
    gamma: float = 1.0,
) -> Image.Image:
    """Pencil sketch via grayscale colour-dodge (the notebook's OpenCV path).

    ``smoothness`` is the Gaussian kernel (higher = softer shading) and
    ``gamma`` lightens (``> 1``) or darkens (``< 1``) the result.
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "OpenCV is not installed. Run: pip install opencv-python-headless"
        ) from exc

    img = _load_image(image, size)
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)

    kernel = int(smoothness)
    if kernel < 3:
        kernel = 3
    if kernel % 2 == 0:
        kernel += 1

    inverted = 255 - gray
    blur = cv2.GaussianBlur(inverted, (kernel, kernel), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256)

    if abs(gamma - 1.0) > 1e-3:
        sketch = np.clip(((sketch / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(sketch, mode="L")


def unet_available() -> bool:
    return all(
        _module_available(name) for name in ("torch", "torchvision", "transformers")
    )


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover - broken install
        return False


def load_unet(device: str = "cpu", model_id: str = UNET_MODEL_ID) -> tuple[Any, Any]:
    """Load the photo-to-sketch model. Returns ``(model, torch_module)``."""
    try:
        import torch
        from transformers import AutoConfig, AutoModel
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "PyTorch/transformers are missing. Install requirements-gpu.txt first."
        ) from exc

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_id, config=config, trust_remote_code=True)
    model = model.to(device).eval()
    return model, torch


def unet_sketch(
    model: Any,
    torch: Any,
    image: Image.Image,
    device: str = "cpu",
    size: int = 512,
) -> Image.Image:
    """Run the U-Net sketch model and normalise its output to a PIL image."""
    from torchvision import transforms

    prep = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )
    tensor = prep(_load_image(image, 256)).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)

    if not torch.is_tensor(out):
        if isinstance(out, (tuple, list)):
            out = out[0]
        else:
            out = list(out.values())[0]

    out = out.detach().float().squeeze().clamp(0, 1).cpu().numpy()
    if out.ndim == 3:
        out = out.mean(0)
    if out.ndim != 2:
        raise RuntimeError(f"Unexpected U-Net output shape: {out.shape}")

    result = Image.fromarray((out * 255).astype(np.uint8), mode="L")
    if result.size != (size, size):
        result = result.resize((size, size), Image.LANCZOS)
    return result
