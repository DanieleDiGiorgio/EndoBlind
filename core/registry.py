DATASETS = {}       # name -> callable(**cfg) -> list[Sample]
PERTURBATIONS = {}  # name -> Perturbation instance
MODELS = {}         # name -> callable(**cfg) -> ModelAdapter


def register(table: dict, name: str):
    def deco(obj):
        if name in table:
            raise ValueError(f"duplicate registration: {name}")
        table[name] = obj
        return obj
    return deco
