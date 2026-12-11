#!/usr/bin/env python3
"""
Do the four findings hold for every perturbation that was run, not only the one per category in the
reduced table? And what does an uncertainty gate let through when the image is gone? 800-question run.

  python analysis/all_conditions.py > analysis/out/all_conditions.txt

Categories (the reduced table uses black, blur_4 and single_frame):
  evidence removed   no_image, black, pixel_shuffle, random_image, medical_image
  evidence degraded  blur_2, blur_4, grayscale
  time (video only)  single_frame, temporal_shuffle, temporal_reverse, subsample_2, subsample_4

Uncertainty gate: per model and dataset, the threshold that lets through 80% of the answered questions
with the original input (their 80th percentile of token entropy, or of DSE). Under each condition we
report the share of answered questions that pass it and the accuracy of the passed answers.
"""

import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import APPEARANCE, BLIND, MODELS, TIME, auroc, conditions, holm, paired_change, spearman, table, verdicts
import reduced_findings
from functools import lru_cache
reduced_findings.answers = lru_cache(maxsize=None)(reduced_findings.answers)   # each call re-reads a results file
from reduced_findings import answered, question_type_auroc

T = table()
DATASETS = ["real-colon", "endovis", "kvasir"]
CATEGORIES = [("evidence removed", BLIND), ("evidence degraded", APPEARANCE), ("time", TIME)]
TEXT = ["bleu1", "rouge_l", "meteor"]


def change(d, c, m, key):
    return 100 * (T[(m, d, c)][key] - T[(m, d, "baseline")][key]) / T[(m, d, "baseline")][key]


def valid(x):
    return x == x


def part1_accuracy():
    print("=" * 100)
    print("1. ACCURACY: retention = accuracy / baseline accuracy (median, range); significant changes (exact McNemar,")
    print("   Holm over all conditions of the model); mean refusal rate")
    for d in DATASETS:
        cs = conditions(d)
        sig = {}
        for m in MODELS:
            v = verdicts(d, m)
            ps = holm([paired_change(v, c, "correct")[2] for c in cs[1:]])
            sig.update({(m, c): p < 0.05 for c, p in zip(cs[1:], ps)})
        print(f"  {d}  (baseline accuracy {min(T[(m, d, 'baseline')]['acc'] for m in MODELS):.1f}-"
              f"{max(T[(m, d, 'baseline')]['acc'] for m in MODELS):.1f}%, refusals "
              f"{statistics.mean(T[(m, d, 'baseline')]['abstained'] for m in MODELS):.1f}%)")
        for name, group in CATEGORIES:
            for c in [c for c in group if c in cs]:
                kept = [100 * T[(m, d, c)]["acc"] / T[(m, d, "baseline")]["acc"] for m in MODELS]
                down = sum(sig[(m, c)] and T[(m, d, c)]["acc"] < T[(m, d, "baseline")]["acc"] for m in MODELS)
                up = sum(sig[(m, c)] and T[(m, d, c)]["acc"] > T[(m, d, "baseline")]["acc"] for m in MODELS)
                print(f"    {name:17} {c:17} retention {statistics.median(kept):4.0f}% ({min(kept):3.0f}-{max(kept):3.0f})"
                      f"  significant: {down} down, {up} up  refusals {statistics.mean(T[(m, d, c)]['abstained'] for m in MODELS):5.1f}%")


def part2_text_metrics():
    print("=" * 100)
    print("2. TEXT METRICS: pairs (of 15, or 10 for time) where the metric fell less than accuracy (or rose), and the")
    print("   median relative change of accuracy and ROUGE-L, per condition")
    for name, group in CATEGORIES:
        for c in group:
            ds = [d for d in DATASETS if c in conditions(d)]
            less = {k: sum(change(d, c, m, k) > change(d, c, m, "acc") for d in ds for m in MODELS) for k in TEXT}
            acc = statistics.median(change(d, c, m, "acc") for d in ds for m in MODELS)
            rouge = statistics.median(change(d, c, m, "rouge_l") for d in ds for m in MODELS)
            print(f"  {name:17} {c:17} fell less than accuracy: " + ", ".join(f"{k} {v}/{5 * len(ds)}" for k, v in less.items())
                  + f"   median change: accuracy {acc:+4.0f}%, ROUGE-L {rouge:+4.0f}%")
    print("  REAL-Colon over all 14 conditions (70 model-condition cells): Spearman rho of each metric with")
    d = "real-colon"
    echo, _ = repetition_all(d)
    cells = list(echo)
    for k in TEXT:
        metric = [T[(m, d, c)][k] for c, m in cells]
        print(f"    {k:8} question repetition {spearman([echo[x] for x in cells], metric):+.2f}, accuracy "
              f"{spearman([T[(m, d, c)]['acc'] for c, m in cells], metric):+.2f}")


def repetition_all(d):
    """Question repetition for every condition of a dataset (reduced_findings.repetition covers the reduced ones)."""
    import json, re
    from reduced_findings import RESULTS
    words = lambda s: set(re.findall(r"[a-z]+", s.lower()))
    share = lambda q, a: len(words(q) & words(a)) / len(words(q))
    echo = {}
    for m in MODELS:
        rows = [r for r in map(json.loads, open(RESULTS[d].format(m))) if not r.get("sampled")]
        by = defaultdict(list)
        for r in rows:
            by[r["condition"]].append(share(r["question"], r["text"]))
        for c in conditions(d):
            echo[(c, m)] = 100 * statistics.mean(by[c])
    return echo, None


def part3_auroc():
    print("=" * 100)
    print("3. ERROR-DETECTION AUROC: mean over models [models within 0.05 of baseline / below 0.5], and for the")
    print("   conditions without visual evidence on REAL-Colon and Kvasir, the question-type split (mean over models)")
    for d in DATASETS:
        print(f"  {d}")
        for col in ["auroc_entropy", "auroc_dse"]:
            cells = []
            for c in conditions(d):
                pairs = [(T[(m, d, "baseline")][col], T[(m, d, c)][col]) for m in MODELS if valid(T[(m, d, c)][col])]
                if not pairs:
                    continue
                mean = statistics.mean(x for _, x in pairs)
                if c == "baseline":
                    cells.append(f"baseline {mean:.2f}")
                else:
                    cells.append(f"{c} {mean:.2f} [{sum(abs(x - b) <= 0.05 for b, x in pairs)}/{sum(x < 0.5 for _, x in pairs)}]")
            print(f"    {col:13} " + " | ".join(cells))
    for d in ["real-colon", "kvasir"]:
        for c in ["no_image", "black", "pixel_shuffle", "random_image", "medical_image"]:
            alone, within, table_ = [], [], []
            for m in MODELS:
                if valid(T[(m, d, c)]["auroc_entropy"]):
                    a, w = question_type_auroc(answered(d, m, c), "mean_entropy")
                    alone.append(a); within.append(w); table_.append(T[(m, d, c)]["auroc_entropy"])
            print(f"    {d:10} {c:14} entropy AUROC {statistics.mean(table_):.2f}, from the question type alone "
                  f"{statistics.mean(alone):.2f}, within one type {statistics.mean(within):.2f} "
                  f"(range {min(within):.2f}-{max(within):.2f}, {len(table_)} models)")


def gate(d, m, key, coverage=0.8):
    """Threshold on the baseline answered questions that lets `coverage` of them through."""
    base = sorted(float(r[key]) for r in answered(d, m, "baseline"))
    return base[int(coverage * len(base)) - 1]


def part4_gate():
    print("=" * 100)
    print("4. UNCERTAINTY GATE tuned on the original input to pass 80% of answered questions. Per condition: share of")
    print("   ALL questions that pass the gate (refusals never pass), accuracy of the passed answers, and the share of")
    print("   all questions that pass the gate with a wrong answer. Mean over models.")
    for key in ["mean_entropy", "dse"]:
        print(f"  {key}")
        for d in DATASETS:
            cells = []
            for c in ["baseline"] + [c for c in ["no_image", "black", "pixel_shuffle", "random_image", "medical_image",
                                                 "blur_4", "single_frame"] if c in conditions(d)]:
                passed, acc, wrong_passed = [], [], []
                for m in MODELS:
                    tau = gate(d, m, key)
                    rows = answered(d, m, c)
                    through = [r for r in rows if float(r[key]) <= tau]
                    n_all = 800
                    passed.append(100 * len(through) / n_all)
                    if through:
                        acc.append(100 * sum(r["verdict"] == "correct" for r in through) / len(through))
                    wrong_passed.append(100 * sum(r["verdict"] != "correct" for r in through) / n_all)
                cells.append(f"{c} pass {statistics.mean(passed):3.0f}% acc {statistics.mean(acc):3.0f}% wrong-through {statistics.mean(wrong_passed):3.0f}%")
            print(f"    {d:10} " + " | ".join(cells))


def part5_time():
    print("=" * 100)
    print("5. TIME: REAL-Colon motion questions (5 types, 200) under each temporal condition: accuracy, and the share")
    print("   of answers that change from the original clip (normalised text)")
    import json
    from reduced_findings import RESULTS
    motion = {"scope_motion", "scope_forward_motion", "scope_backward_motion", "scope_motion_type", "lesion_motion_direction"}
    norm = lambda s: " ".join(s.lower().replace(".", "").split())
    for m in MODELS:
        g = {(r["sample_id"], r["condition"]): r for r in map(json.loads, open(RESULTS["real-colon"].format(m))) if not r.get("sampled")}
        ids = [s for (s, c), r in g.items() if c == "baseline" and r["question_type"] in motion]
        cells = []
        for c in ["baseline", "single_frame", "temporal_shuffle", "temporal_reverse", "subsample_2", "subsample_4", "black"]:
            acc = 100 * sum(g[(s, c)]["verdict"] == "correct" for s in ids) / len(ids)
            changed = 100 * sum(norm(g[(s, c)]["text"]) != norm(g[(s, "baseline")]["text"]) for s in ids) / len(ids)
            cells.append(f"{c} {acc:4.1f}%" + ("" if c == "baseline" else f" (changed {changed:3.0f}%)"))
        print(f"  {m:9} " + " | ".join(cells))
    print("  direction questions only (scope forward / backward, lesion motion direction): accuracy, original vs reversed")
    direction = {"scope_forward_motion", "scope_backward_motion", "lesion_motion_direction"}
    for m in MODELS:
        g = {(r["sample_id"], r["condition"]): r for r in map(json.loads, open(RESULTS["real-colon"].format(m))) if not r.get("sampled")}
        ids = [s for (s, c), r in g.items() if c == "baseline" and r["question_type"] in direction]
        a = {c: 100 * sum(g[(s, c)]["verdict"] == "correct" for s in ids) / len(ids) for c in ["baseline", "temporal_reverse", "single_frame"]}
        changed = 100 * sum(norm(g[(s, "temporal_reverse")]["text"]) != norm(g[(s, "baseline")]["text"]) for s in ids) / len(ids)
        print(f"  {m:9} original {a['baseline']:4.1f}%  reversed {a['temporal_reverse']:4.1f}% (answers changed {changed:3.0f}%)  single frame {a['single_frame']:4.1f}%  ({len(ids)} questions)")


def part6_intervals(n_boot=1000):
    print("=" * 100)
    print("6. 95% BOOTSTRAP INTERVALS (resampling the 800 questions, 1,000 times) for the headline cells")
    rng = random.Random(0)
    for d in ["real-colon", "kvasir"]:
        for m in MODELS:
            cells = []
            for c in ["baseline", "black"]:
                rows = answered(d, m, c)
                vals = []
                for _ in range(n_boot):
                    s = [rows[rng.randrange(len(rows))] for _ in rows]
                    w = [float(r["mean_entropy"]) for r in s if r["verdict"] != "correct"]
                    k = [float(r["mean_entropy"]) for r in s if r["verdict"] == "correct"]
                    if w and k:
                        vals.append(auroc(w, k))
                vals.sort()
                cells.append(f"{c} {T[(m, d, c)]['auroc_entropy']:.2f} [{vals[int(0.025 * len(vals))]:.2f}, {vals[int(0.975 * len(vals)) - 1]:.2f}]")
            print(f"  {d:10} {m:9} entropy AUROC " + " | ".join(cells))


if __name__ == "__main__":
    part1_accuracy()
    part2_text_metrics()
    part3_auroc()
    part4_gate()
    part5_time()
    part6_intervals()
