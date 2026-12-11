import json
from pathlib import Path

from core.registry import DATASETS, register
from core.schema import Media, MediaNature, Sample

SOURCE_FPS = 30.0
FRAME_EXTS = (".jpg", ".jpeg", ".png")


def _index_video(frames_root: Path, video_id: str) -> dict[str, Path]:
    candidates = [d for d in frames_root.glob(f"{video_id}*") if d.is_dir()]
    if not candidates:
        return {}
    return {
        p.stem: p
        for d in candidates
        for p in d.iterdir()
        if p.suffix.lower() in FRAME_EXTS
    }


def _fps_from_indices(frame_numbers: list[int]) -> float | None:
    if not frame_numbers or len(frame_numbers) < 2:
        return None
    stride = frame_numbers[1] - frame_numbers[0]
    return SOURCE_FPS / stride if stride > 0 else None


@register(DATASETS, "real_colon_vqa")
def load(qa_file: str, frames_root: str) -> list[Sample]:
    frames_root = Path(frames_root)
    rows = [json.loads(l) for l in Path(qa_file).read_text().splitlines() if l.strip()]

    index: dict[str, Path] = {}
    for vid in sorted({r["video_id"] for r in rows}):
        vid_index = _index_video(frames_root, vid)
        if not vid_index:
            print(f"[real_colon_vqa] no frame directory found for {vid}")
        index.update(vid_index)

    samples, missing = [], 0
    for r in rows:
        paths = [index.get(f) for f in r["frames"]]
        if any(p is None for p in paths):
            missing += 1
            continue

        nums = r.get("frame_numbers")
        samples.append(
            Sample(
                sample_id=r["id"],
                dataset="real_colon_vqa",
                media=Media(
                    nature=MediaNature.VIDEO_FRAMES,
                    frame_paths=paths,
                    fps=_fps_from_indices(nums) if nums else None,
                    frame_indices=nums,
                    source_id=r.get("video_id"),
                ),
                question=r["question"],
                answer=r["answer"],
                answer_aliases=[r["short_answer"]] if r.get("short_answer") else [],
                question_type=r.get("question_type"),
                group_id=r.get("video_id", ""),
                meta={k: v for k, v in r.items()
                      if k not in {"id", "frames", "frame_numbers", "question",
                                   "answer", "short_answer", "question_type", "video_id"}},
            )
        )

    if missing:
        print(f"[real_colon_vqa] skipped {missing} entries with unresolved frames")
    return samples
