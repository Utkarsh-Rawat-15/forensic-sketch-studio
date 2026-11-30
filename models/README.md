# Trained LoRA weights go here

The app automatically loads:

```
models/sketch_lora/pytorch_lora_weights.safetensors
```

Train it with:

```bash
python scripts/prepare_pairs.py --output data/pairs --limit 3000 --engine unet
python scripts/train_lora.py --pairs-dir data/pairs --output-dir models/sketch_lora --steps 800
```

Weights are intentionally excluded from git — they are large and reproducible.
