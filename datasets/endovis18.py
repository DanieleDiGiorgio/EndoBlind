import re
from pathlib import Path

from core.registry import DATASETS, register
from core.schema import Media, MediaNature, Sample

ANSWER_PATTERNS = [
    ("organ",             re.compile(r"organ being operated|what .*organ")),
    ("instrument_set",    re.compile(r"the tools operating|which instrument|what instrument")),
    ("instrument_action", re.compile(r"action done by|what is .*doing|function .*performed")),
    ("instrument_loc",    re.compile(r"is located at|where (are|is)")),
]

SOURCE_FPS = 1.0


def _question_type(*candidates: str) -> str:
    for text in candidates:
        t = (text or "").strip().lower()
        for name, pat in ANSWER_PATTERNS:
            if pat.search(t):
                return name
    return "unknown"


def _read_qa(path: Path) -> list[tuple[str, str]]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        if "|" not in line:
            continue
        q, a = (x.strip() for x in line.split("|", 1))
        if q and a:
            out.append((q, a))
    return out


def _merge_qa(paths: list[Path]) -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {}
    for p in paths:
        if p.is_file():
            for q, a in _read_qa(p):
                merged.setdefault(q, set()).add(a)
    return {q: sorted(a) for q, a in merged.items()}


def _seq_dirs(root: Path, sequences: list | None) -> list[str]:
    if sequences:
        return [s if isinstance(s, str) else f"seq_{s}" for s in sequences]
    return sorted(p.name for p in root.iterdir() if p.is_dir())


@register(DATASETS, "endovis18_video")
def load_clips(root: str, sequences: list | None = None,
               sequence_length: int = 8, stride: int = 1,
               frames_subdir: str = "left_fr",
               qa_subdir: str = "vqa/Sentence",
               short_qa_subdir: str | None = "vqa/Classification",
               frame_ext: str = ".png", fps: float | None = None) -> list[Sample]:
    root = Path(root)
    samples, skipped = [], 0

    for seq in _seq_dirs(root, sequences):
        img_dir = root / seq / frames_subdir
        qa_dir = root / seq / qa_subdir
        if not img_dir.is_dir() or not qa_dir.is_dir():
            print(f"[endovis18_video] missing folders for {seq}")
            continue

        frame_paths = sorted(img_dir.glob(f"*{frame_ext}"))
        if len(frame_paths) < sequence_length:
            continue

        for start in range(0, len(frame_paths) - sequence_length + 1, stride):
            chunk = frame_paths[start: start + sequence_length]
            qa_paths = [qa_dir / f"{p.stem}_QA.txt" for p in chunk]
            if not all(p.is_file() for p in qa_paths):
                skipped += 1
                continue

            answers = _merge_qa(qa_paths)
            shorts = _merge_qa(
                [root / seq / short_qa_subdir / f"{p.stem}_QA.txt" for p in chunk]
            ) if short_qa_subdir else {}

            clip_id = f"{seq}/{chunk[0].stem}"
            for i, (question, a_list) in enumerate(sorted(answers.items())):
                short = shorts.get(question, [])
                samples.append(Sample(
                    sample_id=f"{clip_id}/{i:02d}",
                    dataset="endovis18_video",
                    media=Media(
                        nature=MediaNature.VIDEO_FRAMES,
                        frame_paths=chunk,
                        fps=fps or SOURCE_FPS,
                        source_id=seq,
                    ),
                    question=question,
                    answer=a_list[0],
                    answer_aliases=a_list[1:] + short,
                    question_type=_question_type(*a_list, *short, question),
                    group_id=seq,
                    meta={"answer_set_size": len(a_list), "clip_start": chunk[0].stem},
                ))

    if skipped:
        print(f"[endovis18_video] skipped {skipped} clips with missing qa files")
    return samples
