"""
Shared loading for the 800-question run: the values shown in the final tables and the
per-question verdicts behind them. Run from the repository root.
"""

import csv
import json
from pathlib import Path

P = Path("outputs")
MODELS = ["gemma", "internvl", "llava", "qwen", "ministral"]
DATASETS = ["real-colon", "endovis", "kvasir"]

# the three families of perturbations
BLIND = ["no_image", "black", "pixel_shuffle", "random_image", "medical_image"]   # visual evidence removed
APPEARANCE = ["blur_2", "blur_4", "grayscale"]                                      # evidence degraded
TIME = ["single_frame", "temporal_shuffle", "temporal_reverse", "subsample_2", "subsample_4"]  # video only


def conditions(dataset):
    """All conditions of a dataset in table order (Kvasir has single images, so no TIME)."""
    return ["baseline"] + BLIND + APPEARANCE + (TIME if dataset != "kvasir" else [])


def read(path):
    with open(path, encoding="utf-8") as f:
        return {row["condition"]: row for row in csv.DictReader(f)}


def write_csv(path, header, rows):
    """The values of one table of the paper: a header line, then one line per row of the table."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def number(x):
    return float(x) if x not in ("", None) else float("nan")


def table():
    """T[(model, dataset, condition)] = the final-table values, in percent (AUROC stays 0-1)."""
    T = {}
    for d in DATASETS:
        for m in MODELS:
            acc = read(P / "accuracy" / d / f"{m}_acc.csv")
            text = read(P / "text_metrics" / d / f"{m}_text.csv")
            unc = read(P / "uncertainty" / d / f"{m}_uncertainty_auroc.csv")
            for c in conditions(d):
                n = int(acc[c]["total"])
                correct, abstained = int(acc[c]["correct"]), int(acc[c]["abstained"])
                T[(m, d, c)] = {
                    "acc": 100 * correct / n,
                    "abstained": 100 * abstained / n,
                    "bleu1": 100 * number(text[c]["bleu1"]),
                    "rouge_l": 100 * number(text[c]["rouge_l"]),
                    "meteor": 100 * number(text[c]["meteor"]),
                    "auroc_entropy": number(unc[c]["auroc_mean_entropy"]),
                    "auroc_dse": number(unc[c]["auroc_dse"]),
                }
    return T


def verdicts(dataset, model):
    """{(sample_id, condition): verdict} of the greedy answers."""
    name = f"{dataset}__{model}_judged.jsonl"
    with open(Path("results") / dataset / name, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return {(r["sample_id"], r["condition"]): r["verdict"] for r in rows if not r.get("sampled")}


# ---------- statistics ----------

def binom_two_sided(k, n):
    """Exact two-sided sign test: k successes out of n coin flips."""
    from math import comb
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0


def holm(ps):
    """Holm-adjusted p-values, in the same order as ps."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - k) * ps[i]))
        adjusted[i] = running
    return adjusted


def paired_change(verdicts_, condition, outcome):
    """McNemar against baseline for one outcome ('correct' or 'abstained'):
    (questions gaining it, questions losing it, exact p)."""
    gain = lose = 0
    for (s, c), v in verdicts_.items():
        if c == condition:
            before, after = verdicts_[(s, "baseline")] == outcome, v == outcome
            gain += after and not before
            lose += before and not after
    return gain, lose, binom_two_sided(gain, gain + lose)


def ranks(x):
    """Ranks starting at 1, ties get their average rank."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def auroc(positives, negatives):
    """P(a positive scores higher than a negative), ties count half (Mann-Whitney)."""
    r = ranks(list(positives) + list(negatives))
    n1, n0 = len(positives), len(negatives)
    return (sum(r[:n1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
