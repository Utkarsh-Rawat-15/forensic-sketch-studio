#!/usr/bin/env python
"""Train the text-conditioned sketch LoRA (cells 9-12 of the notebook).

The notebook stopped before actually saving the adapter; this script saves a
diffusers-compatible LoRA that ``StableDiffusionPipeline`` can load directly.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sketch_studio.pipeline import SD_MODEL_ID  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs-dir", default="data/pairs")
    p.add_argument("--output-dir", default="models/sketch_lora")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=0, help="0 = only at the end")
    p.add_argument("--model-id", default=SD_MODEL_ID)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    import torch.nn.functional as F
    from diffusers import (
        AutoencoderKL,
        DDPMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
    )
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft import LoraConfig, get_peft_model_state_dict
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import CLIPTextModel, CLIPTokenizer

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required to train the LoRA.")

    device = "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    pairs = Path(args.pairs_dir)
    meta = pairs / "metadata.jsonl"
    if not meta.exists():
        raise SystemExit(f"{meta} not found — run scripts/prepare_pairs.py first")

    rows = [json.loads(line) for line in meta.open(encoding="utf-8")]

    class PairDataset(Dataset):
        def __init__(self) -> None:
            self.rows = rows
            self.tf = transforms.Compose(
                [
                    transforms.Resize((args.resolution, args.resolution)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            image = Image.open(pairs / row["sketch"]).convert("RGB")
            return {"pixel": self.tf(image), "caption": row["caption"]}

    loader = DataLoader(
        PairDataset(), batch_size=args.batch_size, shuffle=True, drop_last=True
    )

    tokenizer = CLIPTokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.model_id, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        args.model_id, subfolder="vae", torch_dtype=torch.float16
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(args.model_id, subfolder="unet").to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_id, subfolder="scheduler")

    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    unet.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    unet.enable_gradient_checkpointing()
    unet.train()

    trainable = [p for p in unet.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in trainable):,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()
    autocast = torch.autocast("cuda", dtype=torch.float16)

    def save(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        StableDiffusionPipeline.save_lora_weights(
            save_directory=str(path),
            unet_lora_layers=state,
            safe_serialization=True,
        )
        (path / "training_args.json").write_text(
            json.dumps(vars(args), indent=2), encoding="utf-8"
        )
        print(f"Saved LoRA to {path}")

    output = Path(args.output_dir)
    iterator = iter(loader)
    running = None

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            with torch.no_grad():
                latents = vae.encode(
                    batch["pixel"].to(device, dtype=torch.float16)
                ).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                ids = tokenizer(
                    batch["caption"],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                encoder_hidden = text_encoder(ids)[0]

            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],),
                device=device,
            ).long()
            noisy = noise_scheduler.add_noise(latents, noise, timesteps)

            with autocast:
                prediction = unet(noisy, timesteps, encoder_hidden).sample
            loss = F.mse_loss(prediction.float(), noise.float()) / args.grad_accum
            scaler.scale(loss).backward()
            running = loss.item() * args.grad_accum

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 20 == 0 or step == args.steps:
            print(f"step {step:5d}/{args.steps}  loss {running:.4f}")
        if args.save_every and step % args.save_every == 0:
            save(output / f"checkpoint-{step}")

    save(output)

    del unet, optimizer, text_encoder, vae
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
