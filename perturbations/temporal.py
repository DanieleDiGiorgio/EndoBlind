"""Temporal conditions. Video only - the runner skips them elsewhere."""
from dataclasses import dataclass

from core.registry import PERTURBATIONS, register
from perturbations.base import VIDEO_ONLY, Perturbation


@dataclass
class SingleFrameReplicated(Perturbation):
    """Same frame count, no temporal information. Isolates 'is this just image VQA?'"""
    name: str = "single_frame"
    applies_to: set = None
    index: int = 0

    def __post_init__(self):
        self.applies_to = set(VIDEO_ONLY)

    def apply(self, inp, sample, rng):
        k = self.index if self.index >= 0 else len(inp.frames) // 2
        return inp.reorder([k] * len(inp.frames))


@dataclass
class TemporalShuffle(Perturbation):
    name: str = "temporal_shuffle"
    applies_to: set = None

    def __post_init__(self):
        self.applies_to = set(VIDEO_ONLY)

    def apply(self, inp, sample, rng):
        return inp.reorder(rng.permutation(len(inp.frames)))


@dataclass
class TemporalReverse(Perturbation):
    name: str = "temporal_reverse"
    applies_to: set = None

    def __post_init__(self):
        self.applies_to = set(VIDEO_ONLY)

    def apply(self, inp, sample, rng):
        return inp.reorder(range(len(inp.frames) - 1, -1, -1))


@dataclass
class FrameSubsample(Perturbation):
    """Keep every k-th frame. Fewer visual tokens, so this is cheaper than baseline."""
    name: str = "subsample_2"
    applies_to: set = None
    stride: int = 2

    def __post_init__(self):
        self.applies_to = set(VIDEO_ONLY)

    def apply(self, inp, sample, rng):
        out = inp.reorder(range(0, len(inp.frames), self.stride))
        return out.replace(fps=inp.fps / self.stride if inp.fps else None)


register(PERTURBATIONS, "single_frame")(SingleFrameReplicated(index=-1))
register(PERTURBATIONS, "temporal_shuffle")(TemporalShuffle())
register(PERTURBATIONS, "temporal_reverse")(TemporalReverse())
register(PERTURBATIONS, "subsample_2")(FrameSubsample(name="subsample_2", stride=2))
register(PERTURBATIONS, "subsample_4")(FrameSubsample(name="subsample_4", stride=4))
