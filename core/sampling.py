from collections import defaultdict

from core.schema import Sample
from core.seeds import rng_for


def stratified_subsample(
    samples: list[Sample], n: int, seed_tag: str = "subsample", by: str = "question_type"
) -> list[Sample]:
    if n >= len(samples):
        return sorted(samples, key=lambda s: s.sample_id)

    strata = defaultdict(list)
    for s in samples:
        strata[getattr(s, by, None) or "unknown"].append(s)

    shuffled = {}
    for k, pool in strata.items():
        pool = sorted(pool, key=lambda s: s.sample_id)
        order = rng_for(seed_tag, k).permutation(len(pool))
        shuffled[k] = [pool[i] for i in order]

    keys = sorted(shuffled)
    keys = [keys[i] for i in rng_for(seed_tag, "__strata_order").permutation(len(keys))]

    picked, i = [], 0
    while len(picked) < n:
        added = False
        for k in keys:
            if i < len(shuffled[k]):
                picked.append(shuffled[k][i])
                added = True
                if len(picked) == n:
                    break
        if not added:
            break
        i += 1
    return sorted(picked, key=lambda s: s.sample_id)
