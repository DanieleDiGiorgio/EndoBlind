import json
from pathlib import Path

from core.registry import DATASETS, register
from core.schema import Media, MediaNature, Sample
from core.seeds import seed_for


@register(DATASETS, "kvasir_vqa")
def load(qa_file: str, images_root: str, image_ext: str = ".jpg") -> list[Sample]:
    images_root = Path(images_root)
    rows = [json.loads(l) for l in Path(qa_file).read_text().splitlines() if l.strip()]

    samples, missing = [], 0
    for r in rows:
        path = images_root / f"{r['img_id']}{image_ext}"
        if not path.is_file():
            missing += 1
            continue
        samples.append(Sample(
            sample_id=f"{r['img_id']}/{seed_for(r['question'], r['reference']):08x}",
            dataset="kvasir_vqa",
            media=Media(MediaNature.SINGLE_IMAGE, [path], source_id=r["img_id"]),
            question=r["question"],
            answer=r["reference"],
            answer_aliases=[r["short_answer"]] if r.get("short_answer") else [],
            question_type=r.get("question_class"),
            group_id=r["img_id"],
            meta={k: v for k, v in r.items()
                  if k not in {"img_id", "question", "reference", "short_answer", "question_class"}},
        ))

    if missing:
        print(f"[kvasir_vqa] skipped {missing} questions whose image is missing")
    if len({s.sample_id for s in samples}) != len(samples):
        raise ValueError("two kvasir_vqa rows share an image, a question and an answer")
    return samples
