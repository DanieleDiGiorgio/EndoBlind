"""Load datasets from a config and report what came back. Run this first.
The numbers of Table 1 of the paper: groups (videos, sequences or images), loaded (pairs), question types,
and majority (the accuracy of the most frequent reference answer of each question, on the drawn questions).
Also how many questions of each type were drawn (Online Resource 1)."""
import argparse
import sys
from collections import Counter

import yaml
from PIL import Image

sys.path.insert(0, ".")

import datasets.endovis18  # noqa: F401  (registers)
import datasets.kvasir_vqa_x1  # noqa: F401
import datasets.real_colon_vqa  # noqa: F401
import perturbations.temporal  # noqa: F401
import perturbations.visual  # noqa: F401
from core.registry import DATASETS, PERTURBATIONS
from core.sampling import stratified_subsample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    for name, kwargs in cfg["datasets"].items():
        print(f"\n=== {name} ===")
        try:
            samples = DATASETS[name](**kwargs)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            continue

        print(f"  loaded            {len(samples)}")
        print(f"  groups            {len(set(s.group_id for s in samples))}")
        print(f"  nature            {Counter(s.media.nature.value for s in samples).most_common()}")
        print(f"  frames per sample {Counter(s.media.n_frames for s in samples).most_common(5)}")
        print(f"  fps               {Counter(s.media.fps for s in samples).most_common(3)}")

        # frame sizes: heterogeneity here confounds video identity with visual
        # token budget, since group_id is the video
        sizes = Counter()
        for s in samples[:400]:
            try:
                sizes[Image.open(s.media.frame_paths[0]).size] += 1
            except Exception:
                pass
        print(f"  frame sizes       {sizes.most_common(5)}")
        shorter = sorted({min(x) for x in sizes})
        if len(sizes) > 1:
            print(f"    -> {len(sizes)} distinct sizes, shorter sides {shorter}")
            print(f"    -> resize_shorter_side: {shorter[0]}  "
                  f"(the smallest; resizing only downscales, so anything larger "
                  f"leaves the small frames uneven)")
        elif shorter:
            print(f"    -> uniform; resize_shorter_side <= {shorter[0]} only affects speed")

        qt = Counter(s.question_type for s in samples)
        print(f"  question types    {len(qt)}")
        for k, v in qt.most_common(10):
            print(f"      {k:24s} {v}")

        sub = stratified_subsample(samples, cfg["n_per_dataset"], cfg["subsample_tag"])
        print(f"  subsampled        {len(sub)}")
        drawn = Counter(s.question_type for s in sub)
        print("  drawn per type    (of all the questions of the type)")
        for k in sorted(drawn):
            print(f"      {k:26s} {drawn[k]} of {qt[k]}")

        # Majority (Table 1): answer each drawn question with the most frequent reference answer
        # of the same question, that is, of the same question type and wording
        references = {}
        for s in sub:
            references.setdefault((s.question_type, s.question), Counter())[s.answer] += 1
        hits = sum(c.most_common(1)[0][1] for c in references.values())
        print(f"  majority          {100 * hits / len(sub):.1f}%")

        applicable = [c for c in cfg["conditions"] if PERTURBATIONS[c].supports(sub[0])]
        print(f"  conditions apply  {applicable}")

        ex = sub[0]
        print(f"  example           {ex.sample_id}")
        print(f"      Q: {ex.question}")
        print(f"      A: {ex.answer}")


if __name__ == "__main__":
    main()
