import hashlib
import json
import platform
from pathlib import Path

from tqdm import tqdm

from core.media import prepare
from core.prompts import PROMPTS
from perturbations.visual import configure_pools
from core.registry import DATASETS, MODELS, PERTURBATIONS
from core.sampling import stratified_subsample
from core.schema import effective_mode
from core.seeds import rng_for, seed_for


def row_key(run_id, dataset, sample_id, model, prompt, condition, mode, index) -> str:
    parts = (run_id, dataset, sample_id, model, prompt, condition, mode, index)
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def manifest(cfg, model) -> dict:
    import torch, transformers
    return {
        "run_id": cfg["run_id"],
        "model": model.name,
        "attn": model.attn,
        "device": model.device,
        "dtype": str(next(model.model.parameters()).dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "resize_shorter_side": cfg.get("resize_shorter_side"),
        "adapter_path": getattr(model, "adapter_path", None),
    }


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        raw = raw[: raw.rfind(b"\n") + 1]
        path.write_bytes(raw)
        print("  trimmed an incomplete final line (previous run was interrupted)")

    keys = set()
    for line in raw.decode(errors="replace").splitlines():
        try:
            keys.add(json.loads(line)["key"])
        except Exception:
            continue
    return keys


def build_input(sample, condition, prompt, run_id, resize=None):
    """Load frames, perturb, then wrap in the prompt."""
    p = PERTURBATIONS[condition]
    inp = p.apply(prepare(sample, resize), sample,
                  rng_for(run_id, sample.sample_id, condition))
    return PROMPTS[prompt].apply(inp, sample)


def plan(cfg, samples, dataset_name, model_name, seen: set, mode: str | None = None) -> list:
    items = []
    for prompt in cfg["prompts"]:
        for condition in cfg["conditions"]:
            pert = PERTURBATIONS[condition]
            for sample in samples:
                if not pert.supports(sample):
                    continue
                emode = effective_mode(mode or cfg.get("mode", "video"), sample.media.nature)
                key = row_key(cfg["run_id"], dataset_name, sample.sample_id,
                              model_name, prompt, condition, emode, 0)
                n = cfg.get("n_generations", 0)
                skeys = [row_key(cfg["run_id"], dataset_name, sample.sample_id,
                                 model_name, prompt, condition, emode, i + 1)
                         for i in range(n)]
                if key not in seen or any(k not in seen for k in skeys):
                    items.append((sample, prompt, condition, key, emode))
    return items


def run_dataset_model(cfg, dataset_name, model_name, out_dir: Path):
    configure_pools(cfg.get("image_pools"))
    samples = DATASETS[dataset_name](**cfg["datasets"][dataset_name])
    samples = stratified_subsample(
        samples, cfg["n_per_dataset"], cfg.get("subsample_tag", "v1")
    )

    model_kw = dict((cfg.get("models") or {}).get(model_name) or {})
    model = MODELS[model_kw.pop("base", model_name)](**model_kw)

    out = out_dir / f"{dataset_name}__{model_name}.jsonl"
    seen = done_keys(out)
    (out_dir / f"{dataset_name}__{model_name}.manifest.json").write_text(
        json.dumps(manifest(cfg, model), indent=2)
    )

    run_id = cfg["run_id"]
    n_extra = cfg.get("n_generations", 0)
    temperature = cfg.get("temperature", 1.0)
    max_new = cfg.get("max_new_tokens", 64)
    pmi_nulls = cfg.get("pmi_nulls", [])
    sample_batch = cfg.get("sample_batch") or max(1, n_extra)
    resize = cfg.get("resize_shorter_side")

    mode = cfg.get("mode", "video") if getattr(model, "video_input", True) else "image"
    todo = plan(cfg, samples, dataset_name, model_name, seen, mode)
    print(f"  {len(samples)} samples, {len(todo)} to generate"
          + (f", {len(seen)} already done" if seen else ""))
    if not todo:
        return

    bar = tqdm(todo, unit="gen", dynamic_ncols=True)
    with open(out, "a") as fh:
        for sample, prompt, condition, key, emode in bar:
            bar.set_postfix_str(f"{prompt}/{condition}", refresh=False)

            inp = build_input(sample, condition, prompt, run_id, resize)
            if key not in seen:
                gen = model.generate(inp, mode=emode, max_new_tokens=max_new)[0]

                base = dict(
                    run_id=run_id, dataset=dataset_name, model=model_name,
                    sample_id=sample.sample_id, group_id=sample.group_id,
                    question_type=sample.question_type,
                    question=sample.question, reference=sample.answer,
                    reference_aliases=sample.answer_aliases,
                    prompt=prompt, condition=condition, mode=emode,
                    n_frames=0 if inp.frames is None else len(inp.frames),
                    frame_ids=inp.frame_ids,
                    max_new_tokens=max_new,
                )
                rec = dict(base, key=key, index=0, sampled=False,
                           text=gen.text, token_ids=gen.token_ids,
                           token_logprobs=gen.token_logprobs,
                           token_entropies=gen.token_entropies, top5=gen.top5)

                if condition == "baseline" and pmi_nulls:
                    nulls = {}
                    for null in pmi_nulls:
                        if not PERTURBATIONS[null].supports(sample):
                            continue
                        ninp = build_input(sample, null, prompt, run_id, resize)
                        nulls[null] = model.score(ninp, gen.token_ids, mode=emode)
                    rec["null_logprobs"] = nulls
                fh.write(json.dumps(rec) + "\n")
            skeys = [row_key(run_id, dataset_name, sample.sample_id, model_name,
                             prompt, condition, emode, i + 1) for i in range(n_extra)]
            for start in range(0, n_extra, sample_batch):
                chunk = range(start, min(start + sample_batch, n_extra))
                if all(skeys[i] in seen for i in chunk):
                    continue
                gens = model.generate(
                    inp, mode=emode, max_new_tokens=max_new, do_sample=True,
                    temperature=temperature, num_return_sequences=len(chunk),
                    seed=seed_for(run_id, sample.sample_id, prompt, condition, start),
                )
                for i, g in zip(chunk, gens):
                    if skeys[i] in seen:
                        continue
                    fh.write(json.dumps({
                        "key": skeys[i], "run_id": run_id, "dataset": dataset_name,
                        "model": model_name, "sample_id": sample.sample_id,
                        "prompt": prompt, "condition": condition, "mode": emode,
                        "index": i + 1, "sampled": True, "text": g.text,
                        "n_tokens": len(g.token_ids),
                        "seq_logprob": round(g.seq_logprob, 4),
                        "finish_reason": g.finish_reason,
                    }) + "\n")
            fh.flush()

    print(f"  -> {out}")
