from PIL import Image

from core.schema import Media, PreparedInput, Sample


def load_frames(media: Media, resize_shorter_to: int | None = None) -> list[Image.Image]:
    frames = [Image.open(p).convert("RGB") for p in media.frame_paths]
    if resize_shorter_to:
        frames = [_resize_shorter(f, resize_shorter_to) for f in frames]
    return frames


def _resize_shorter(img: Image.Image, target: int) -> Image.Image:
    w, h = img.size
    if min(w, h) <= target:
        return img
    scale = target / min(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.BICUBIC)


def prepare(sample: Sample, resize_shorter_to: int | None = None) -> PreparedInput:
    return PreparedInput(
        frames=load_frames(sample.media, resize_shorter_to),
        question=sample.question,
        nature=sample.media.nature,
        fps=sample.media.fps,
        frame_ids=[p.stem for p in sample.media.frame_paths],
    )
