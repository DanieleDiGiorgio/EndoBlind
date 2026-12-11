"""Model adapters.

`load_all()` registers every adapter this environment can import: an adapter
that cannot be imported here is skipped and reported, instead of stopping the
run before it starts.
"""
import importlib

ADAPTERS = ("gemma", "internvl", "llava_onevision", "ministral", "qwen3vl")


def load_all() -> dict:
    """Import every adapter; return {module: reason} for those that failed."""
    skipped = {}
    for name in ADAPTERS:
        try:
            importlib.import_module(f"models.{name}")
        except Exception as e:
            skipped[name] = f"{type(e).__name__}: {e}"
    return skipped


def require(names, skipped: dict) -> None:
    """Stop with the import errors if a model the run needs is not registered."""
    from core.registry import MODELS
    missing = [n for n in names if n not in MODELS]
    if missing:
        reasons = "\n".join(f"  models.{m}: {r}" for m, r in skipped.items())
        raise SystemExit(f"not available in this environment: {', '.join(missing)}\n"
                         f"adapters that could not be imported here:\n{reasons or '  (none)'}")
