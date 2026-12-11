"""Perturbation interface.
"""
from dataclasses import dataclass, field

import numpy as np

from core.schema import MediaNature, PreparedInput, Sample

ALL_NATURES = {MediaNature.SINGLE_IMAGE, MediaNature.VIDEO_FRAMES, MediaNature.MULTI_IMAGE}
VIDEO_ONLY = {MediaNature.VIDEO_FRAMES}


@dataclass
class Perturbation:
    name: str
    applies_to: set = field(default_factory=lambda: set(ALL_NATURES))

    def apply(self, inp: PreparedInput, sample: Sample, rng: np.random.Generator) -> PreparedInput:
        raise NotImplementedError

    def supports(self, sample: Sample) -> bool:
        if sample.media.nature not in self.applies_to:
            return False
        if self.applies_to == VIDEO_ONLY and sample.media.n_frames < 2:
            return False
        return True
