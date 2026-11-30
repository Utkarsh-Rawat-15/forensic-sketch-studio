"""CelebA-style caption builder used by the sketch LoRA.

The order of ``FEATURES`` matches the training captions from the original
notebook, so prompts at inference time look exactly like the training data.
"""

from __future__ import annotations

import random
from typing import Mapping

PREFIX = "a pencil sketch of "

# (CelebA column, human readable label) in caption order.
FEATURES: list[tuple[str, str]] = [
    ("Young", "Young"),
    ("Bald", "Bald"),
    ("Black_Hair", "Black hair"),
    ("Blond_Hair", "Blond hair"),
    ("Brown_Hair", "Brown hair"),
    ("Gray_Hair", "Gray hair"),
    ("Eyeglasses", "Eyeglasses"),
    ("Mustache", "Mustache"),
    ("Goatee", "Goatee"),
    ("Big_Nose", "Big nose"),
    ("Pointy_Nose", "Pointy nose"),
    ("Smiling", "Smiling"),
]

PHRASES: dict[str, str] = {
    "Young": "young",
    "Bald": "bald",
    "Black_Hair": "black hair",
    "Blond_Hair": "blond hair",
    "Brown_Hair": "brown hair",
    "Gray_Hair": "gray hair",
    "Eyeglasses": "wearing eyeglasses",
    "Mustache": "with a mustache",
    "Goatee": "with a goatee",
    "Big_Nose": "a big nose",
    "Pointy_Nose": "a pointy nose",
    "Smiling": "smiling",
}

DEFAULTS: dict[str, int] = {
    "Male": 1,
    "Young": 1,
    "Bald": 0,
    "Black_Hair": 1,
    "Blond_Hair": 0,
    "Brown_Hair": 0,
    "Gray_Hair": 0,
    "Eyeglasses": 0,
    "Mustache": 0,
    "Goatee": 0,
    "Big_Nose": 0,
    "Pointy_Nose": 0,
    "Smiling": 0,
    "No_Beard": 1,
}

PRESETS: dict[str, dict[str, int]] = {
    "Young man, black hair": {**DEFAULTS},
    "Woman, blond hair, smiling": {
        **DEFAULTS, "Male": 0, "Black_Hair": 0, "Blond_Hair": 1,
        "No_Beard": 0, "Smiling": 1,
    },
    "Older man with glasses": {
        **DEFAULTS, "Young": 0, "Black_Hair": 0, "Gray_Hair": 1,
        "Eyeglasses": 1, "Goatee": 1, "No_Beard": 0,
    },
    "Bald man with a mustache": {
        **DEFAULTS, "Bald": 1, "Black_Hair": 0, "Mustache": 1,
        "No_Beard": 0, "Big_Nose": 1,
    },
}


def build_caption(values: Mapping[str, int], prefix: str = PREFIX) -> str:
    """Build a training-consistent caption from CelebA-style attributes."""
    parts = ["a man" if int(values.get("Male", 1)) == 1 else "a woman"]
    for key, _label in FEATURES:
        if int(values.get(key, 0)) == 1:
            parts.append(PHRASES[key])
    if int(values.get("No_Beard", 0)) == 1 and int(values.get("Male", 1)) == 1:
        parts.append("clean shaven")
    return prefix + ", ".join(parts)


def random_values(rng: random.Random | None = None) -> dict[str, int]:
    """Random but plausible attribute set (at most one hair colour)."""
    rng = rng or random.Random()
    values = {key: 0 for key in DEFAULTS}
    values["Male"] = rng.randint(0, 1)
    values["Young"] = int(rng.random() < 0.75)
    hair = rng.choice(["Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Bald"])
    if hair == "Bald":
        values["Bald"] = 1
    else:
        values[hair] = 1
    values["Eyeglasses"] = int(rng.random() < 0.2)
    values["Smiling"] = int(rng.random() < 0.5)
    values["Big_Nose"] = int(rng.random() < 0.15)
    values["Pointy_Nose"] = int(rng.random() < 0.15)
    if values["Male"]:
        values["Mustache"] = int(rng.random() < 0.15)
        values["Goatee"] = int(rng.random() < 0.15)
        values["No_Beard"] = int(not values["Mustache"] and not values["Goatee"])
    return values
