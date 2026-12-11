import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, ".")

import datasets.endovis18       # noqa: F401
import datasets.kvasir_vqa_x1   # noqa: F401
import datasets.real_colon_vqa  # noqa: F401
from models import load_all, require
import perturbations.temporal   # noqa: F401
import perturbations.visual     # noqa: F401
from core.runner import run_dataset_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--dataset", action="append", help="restrict to these datasets")
    ap.add_argument("--model", action="append", help="restrict to these models")
    ap.add_argument("--limit", type=int, help="override n_per_dataset for a quick check")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.limit:
        cfg["n_per_dataset"] = args.limit
        cfg["run_id"] = f"{cfg['run_id']}_limit{args.limit}"

    dsets = args.dataset or list(cfg["datasets"])
    mdls = args.model or list(cfg["models"])
    require([((cfg.get("models") or {}).get(m) or {}).get("base", m) for m in mdls], load_all())

    out_dir = Path(args.out) / cfg["run_id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"run_id={cfg['run_id']}  ->  {out_dir}")
    print(f"datasets={dsets}  models={mdls}")
    print(f"prompts={cfg['prompts']}  conditions={cfg['conditions']}\n")

    for model_name in mdls:             
        for dataset_name in dsets:
            print(f"--- {model_name} x {dataset_name} ---")
            run_dataset_model(cfg, dataset_name, model_name, out_dir)


if __name__ == "__main__":
    main()
