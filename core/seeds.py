import hashlib

import numpy as np


def seed_for(*parts) -> int:
    key = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(seed_for(*parts))
