#!/usr/bin/env python
"""Build the photo/sketch training pairs from CelebA.

This is the cleaned-up version of cells 0-8 in forensic_ai_detection_.ipynb.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sketch_studio import captions, sketch  # noqa: E402
from sketch_studio.pipeline import environment  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="data/pairs", help="folder for photos/ + sketches/")
    p.add_argument("--limit", type=int, default=3000, help="number of pairs to build")
    p.add_argument("--engine", choices=["unet", "opencv"], default="unet")
    p.add_argument("--dataset", default=None, help="existing CelebA root (skips kagglehub)")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--smoothness", type=int, default=21, help="OpenCV blur kernel")
    return p.parse_args()


def find_celeba(dataset_root: Path) -> tuple[Path, Path]:
    image_dir = None
    for root, _dirs, files in os.walk(dataset_root):
        if any(f.lower().endswith(".jpg") for f in files[:5]):
            image_dir = Path(root)
            break
    if image_dir is None:
        raise SystemExit(f"No .jpg images found under {dataset_root}")

    attrs = None
    for candidate in dataset_root.rglob("list_attr_celeba.csv"):
        attrs = candidate
        break
    if attrs is None:
        raise SystemExit(f"list_attr_celeba.csv not found under {dataset_root}")

    return image_dir, attrs


def main() -> None:
    args = parse_args()

    if args.dataset:
        dataset_root = Path(args.dataset)
    else:
        try:
            import kagglehub
        except ImportError:
            raise SystemExit("Install kagglehub or pass --dataset <celeba root>")
        dataset_root = Path(
            kagglehub.dataset_download("jessicali9530/celeba-dataset")
        )

    image_dir, attr_csv = find_celeba(dataset_root)

    import pandas as pd

    attr = pd.read_csv(attr_csv)
    attr["caption"] = attr.apply(
        lambda row: captions.build_caption(
            {key: int(row[key]) for key in captions.DEFAULTS if key in row}
        ),
        axis=1,
    )

    output = Path(args.output)
    photo_dir = output / "photos"
    sketch_dir = output / "sketches"
    photo_dir.mkdir(parents=True, exist_ok=True)
    sketch_dir.mkdir(parents=True, exist_ok=True)

    unet_model = unet_torch = None
    device = environment()["device"]
    if args.engine == "unet":
        if not sketch.unet_available():
            raise SystemExit("U-Net needs torch + torchvision + transformers")
        unet_model, unet_torch = sketch.load_unet(device)

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        def tqdm(iterable, **_kwargs):
            return iterable

    count = min(args.limit, len(attr))
    written = 0
    with open(output / "metadata.jsonl", "w", encoding="utf-8") as handle:
        for i in tqdm(range(count), desc="pairs"):
            row = attr.iloc[i]
            filename = row["image_id"]
            photo_path = image_dir / filename
            if not photo_path.exists():
                continue

            photo = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB").resize(
                (args.size, args.size), Image.LANCZOS
            )
            if unet_model is not None:
                drawn = sketch.unet_sketch(
                    unet_model, unet_torch, photo, device, size=args.size
                )
            else:
                drawn = sketch.opencv_sketch(
                    photo, size=args.size, smoothness=args.smoothness
                )

            photo.save(photo_dir / filename)
            drawn.save(sketch_dir / filename)
            handle.write(
                json.dumps(
                    {
                        "photo": f"photos/{filename}",
                        "sketch": f"sketches/{filename}",
                        "caption": row["caption"],
                    }
                )
                + "\n"
            )
            written += 1

    print(f"Wrote {written} pairs to {output}")


if __name__ == "__main__":
    main()
