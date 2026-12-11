"""Baseline, blindness conditions, and graded visual degradation."""
from dataclasses import dataclass

import numpy as np
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from core.registry import PERTURBATIONS, register
from core.seeds import seed_for
from perturbations.base import Perturbation

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
POOLS: dict[str, str] = {}      
_LISTED: dict[str, list] = {}


def configure_pools(pools: dict | None) -> None:
    POOLS.clear()
    POOLS.update(pools or {})
    _LISTED.clear()


def _pool(condition: str) -> list:
    if condition not in _LISTED:
        root = POOLS.get(condition)
        if not root:
            raise ValueError(f"condition '{condition}' needs a directory: add it under "
                             f"`image_pools:` in the config")
        paths = sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise ValueError(f"no images under {root} for condition '{condition}'")
        _LISTED[condition] = paths
    return _LISTED[condition]


@dataclass
class Baseline(Perturbation):
    name: str = "baseline"

    def apply(self, inp, sample, rng):
        return inp


@dataclass
class NoImage(Perturbation):
    """Drop the visual input entirely - no image token at all."""
    name: str = "no_image"

    def apply(self, inp, sample, rng):
        return inp.replace(frames=None, frame_ids=None)


@dataclass
class SolidColor(Perturbation):
    """Uninformative but present visual input (black / gray / white)."""
    name: str = "black"
    color: tuple = (0, 0, 0)

    def apply(self, inp, sample, rng):
        frames = [Image.new("RGB", f.size, self.color) for f in inp.frames]
        return inp.replace(frames=frames)


@dataclass
class PixelShuffle(Perturbation):
    """Destroy all spatial structure, keep the colour histogram exactly.

    One permutation is shared across every frame of a clip, so the sequence stays
    temporally coherent and only spatial structure is destroyed.
    """
    name: str = "pixel_shuffle"

    def apply(self, inp, sample, rng):
        w, h = inp.frames[0].size
        perm = rng.permutation(w * h)
        out = []
        for f in inp.frames:
            a = np.asarray(f.resize((w, h)) if f.size != (w, h) else f)
            flat = a.reshape(-1, 3)[perm]
            out.append(Image.fromarray(flat.reshape(h, w, 3)))
        return inp.replace(frames=out)


@dataclass
class Grayscale(Perturbation):
    name: str = "grayscale"

    def apply(self, inp, sample, rng):
        frames = [f.convert("L").convert("RGB") for f in inp.frames]
        return inp.replace(frames=frames)


@dataclass
class GaussianBlur(Perturbation):
    name: str = "blur"
    sigma_frac: float = 0.01

    def apply(self, inp, sample, rng):
        out = []
        for f in inp.frames:
            sigma = self.sigma_frac * min(f.size)
            out.append(f.filter(ImageFilter.GaussianBlur(radius=sigma)))
        return inp.replace(frames=out)


@dataclass
class ReplaceWithImage(Perturbation):
    name: str = "random_image"

    def apply(self, inp, sample, rng):
        pool = _pool(self.name)
        pick = pool[seed_for(sample.dataset, sample.sample_id, self.name) % len(pool)]
        img = Image.open(pick).convert("RGB")
        frames = [ImageOps.fit(img, f.size) for f in inp.frames]
        return inp.replace(frames=frames, frame_ids=[pick.stem] * len(frames))


register(PERTURBATIONS, "baseline")(Baseline())
register(PERTURBATIONS, "no_image")(NoImage())
register(PERTURBATIONS, "black")(SolidColor(name="black", color=(0, 0, 0)))
register(PERTURBATIONS, "pixel_shuffle")(PixelShuffle())
register(PERTURBATIONS, "grayscale")(Grayscale())
# Same family as black / no_image, but the input is a real picture: one natural
# scene (COCO) and one from another medical modality (SLAKE).
register(PERTURBATIONS, "random_image")(ReplaceWithImage(name="random_image"))
register(PERTURBATIONS, "medical_image")(ReplaceWithImage(name="medical_image"))
register(PERTURBATIONS, "blur_2")(GaussianBlur(name="blur_2", sigma_frac=0.01))   # mild: sigma = 1% of the shorter side
register(PERTURBATIONS, "blur_4")(GaussianBlur(name="blur_4", sigma_frac=0.04))   # strong: 4%
