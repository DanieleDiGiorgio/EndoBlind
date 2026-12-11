"""Core data structures. Everything downstream speaks these types."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path

from PIL import Image


class MediaNature(str, Enum):
    SINGLE_IMAGE = "single_image"   # one frame, no temporal meaning
    VIDEO_FRAMES = "video_frames"   # ordered, temporally contiguous
    MULTI_IMAGE = "multi_image"     # ordered, but not a time sequence


def effective_mode(mode: str, nature: MediaNature) -> str:
    return mode if nature == MediaNature.VIDEO_FRAMES else "image"


@dataclass
class Media:
    nature: MediaNature
    frame_paths: list[Path]
    fps: float | None = None
    frame_indices: list[int] | None = None
    source_id: str | None = None

    @property
    def n_frames(self) -> int:
        return len(self.frame_paths)


@dataclass
class Sample:
    sample_id: str
    dataset: str
    media: Media
    question: str
    answer: str
    answer_aliases: list[str] = field(default_factory=list)
    question_type: str | None = None
    group_id: str = ""              
    meta: dict = field(default_factory=dict)


@dataclass
class PreparedInput:
    frames: list[Image.Image] | None   
    nature: MediaNature = MediaNature.SINGLE_IMAGE
    fps: float | None = None
    system: str | None = None
    frame_ids: list[str] | None = None  

    def replace(self, **kw) -> "PreparedInput":
        return replace(self, **kw)

    def reorder(self, idx) -> "PreparedInput":
        idx = list(idx)
        return replace(
            self,
            frames=[self.frames[i] for i in idx],
            frame_ids=[self.frame_ids[i] for i in idx] if self.frame_ids else None,
        )


@dataclass
class Generation:
    text: str
    token_ids: list[int]
    token_logprobs: list[float]      
    token_entropies: list[float]      
    top5: list[list[tuple[int, float]]]
    finish_reason: str = "stop"

    @property
    def seq_logprob(self) -> float:
        return sum(self.token_logprobs)

    @property
    def mean_logprob(self) -> float:
        n = len(self.token_logprobs)
        return sum(self.token_logprobs) / n if n else 0.0
