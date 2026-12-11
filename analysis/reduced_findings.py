#!/usr/bin/env python3
"""
The numbers behind the four findings on the reduced table (Table 2 of the paper):
baseline, black frames, blur 4 and single frame; accuracy, BLEU-1, ROUGE-L, METEOR and
the AUROC of entropy and DSE. The values come from the same CSVs as the table, plus the
per-question files for the supporting checks. 800 questions per dataset.

  python analysis/reduced_findings.py > analysis/out/reduced_findings.txt
"""

import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import MODELS, auroc, holm, paired_change, spearman, table, verdicts

CONDITIONS = {"real-colon": ["baseline", "black", "blur_4", "single_frame"],
              "endovis": ["baseline", "black", "blur_4", "single_frame"],
              "kvasir": ["baseline", "black", "blur_4"]}
RESULTS = {"real-colon": f"results/real-colon/real-colon__{{}}_judged.jsonl",
           "endovis": f"results/endovis/endovis__{{}}_judged.jsonl",
           "kvasir": f"results/kvasir/kvasir__{{}}_judged.jsonl"}
TEXT = ["bleu1", "rouge_l", "meteor"]
T = table()


def change(d, c, m, key):
    """Relative change against baseline, in percent."""
    return 100 * (T[(m, d, c)][key] - T[(m, d, "baseline")][key]) / T[(m, d, "baseline")][key]


def finding1_text_bias():
    print("=" * 90)
    print("1. TEXT BIAS: how much accuracy survives the black frames")
    for d, cs in CONDITIONS.items():
        print(f"  {d}")
        for m in MODELS:
            v = verdicts(d, m)
            tests = [paired_change(v, c, "correct") for c in cs[1:]]
            significant = dict(zip(cs[1:], [p < 0.05 for p in holm([t[2] for t in tests])]))
            base, black = T[(m, d, "baseline")]["acc"], T[(m, d, "black")]["acc"]
            abstained = T[(m, d, "black")]["abstained"]
            answered = 100 * black / (100 - abstained)       # accuracy on the questions it answered
            print(f"    {m:9} baseline {base:5.1f}  black {black:5.1f} = {100 * black / base:3.0f}% of baseline"
                  f"{' (significant)' if significant['black'] else ' (n.s.)'}; abstained {abstained:4.1f}%,"
                  f" accuracy on answered {answered:5.1f} = {100 * answered / base:3.0f}% of baseline")
        kept = [100 * T[(m, d, "black")]["acc"] / T[(m, d, "baseline")]["acc"] for m in MODELS]
        print(f"    retention median {statistics.median(kept):.0f}%, range {min(kept):.0f}-{max(kept):.0f}%")


def repetition(d):
    """Share (%) of the question's distinct words that the answers repeat, per (condition, model),
    and the same share for the reference sentences."""
    words = lambda s: set(re.findall(r"[a-z]+", s.lower()))
    share = lambda q, a: len(words(q) & words(a)) / len(words(q))
    echo, reference = {}, None
    for m in MODELS:
        rows = [r for r in map(json.loads, open(RESULTS[d].format(m))) if not r.get("sampled")]
        for c in CONDITIONS[d]:
            rs = [r for r in rows if r["condition"] == c]
            echo[(c, m)] = 100 * statistics.mean(share(r["question"], r["text"]) for r in rs)
            if reference is None and c == "baseline":
                reference = 100 * statistics.mean(share(r["question"], r["reference"]) for r in rs)
    return echo, reference


def finding2_text_metrics():
    print("=" * 90)
    print("2. TEXT METRICS: relative change (%) of accuracy and text metrics against baseline")
    for c in ["black", "blur_4"]:
        fell_less = defaultdict(int)
        print(f"  {c}")
        for d in CONDITIONS:
            for m in MODELS:
                for k in TEXT:
                    fell_less[k] += change(d, c, m, k) > change(d, c, m, "acc")
            med = {k: statistics.median(change(d, c, m, k) for m in MODELS) for k in ["acc"] + TEXT}
            print(f"    {d:10} median " + " ".join(f"{k} {v:+4.0f}%" for k, v in med.items()))
        print("    the metric fell less than accuracy (or rose) in " + ", ".join(f"{k} {v}/15" for k, v in fell_less.items()))
    print("  does each text metric rank the five models like accuracy? Spearman per condition")
    for d, cs in CONDITIONS.items():
        for c in cs:
            acc = [T[(m, d, c)]["acc"] for m in MODELS]
            rho = {k: spearman(acc, [T[(m, d, c)][k] for m in MODELS]) for k in TEXT}
            best = max(MODELS, key=lambda m: T[(m, d, c)]["rouge_l"])
            print(f"    {d:10} {c:12} " + " ".join(f"{k} {v:+.2f}" for k, v in rho.items()) + f"  (best ROUGE-L: {best})")
    print("  mechanism: share of the question's words repeated in the answer, and what the text metrics follow")
    for d in CONDITIONS:
        echo, reference = repetition(d)
        cells = list(echo)
        print(f"    {d:10} references repeat {reference:.0f}% of the question's words")
        for k in TEXT:
            metric = [T[(m, d, c)][k] for c, m in cells]
            print(f"      {k:8} follows question repetition rho {spearman([echo[x] for x in cells], metric):+.2f},"
                  f" accuracy rho {spearman([T[(m, d, c)]['acc'] for c, m in cells], metric):+.2f} ({len(cells)} cells)")


def finding3_shift_and_time():
    print("=" * 90)
    print("3. DOMAIN SHIFT AND TIME: blur 4 and single frame against black frames")
    milder = sum(T[(m, d, "blur_4")]["acc"] > T[(m, d, "black")]["acc"] for d in CONDITIONS for m in MODELS)
    print(f"  blur milder than black in {milder}/15")
    for c in ["black", "blur_4", "single_frame"]:
        for d, cs in CONDITIONS.items():
            if c in cs:
                kept = [100 * T[(m, d, c)]["acc"] / T[(m, d, "baseline")]["acc"] for m in MODELS]
                sig = 0
                for m in MODELS:
                    tests = [paired_change(verdicts(d, m), x, "correct") for x in cs[1:]]
                    p = dict(zip(cs[1:], holm([t[2] for t in tests])))[c]
                    sig += p < 0.05
                print(f"  {c:12} {d:10} retention median {statistics.median(kept):4.0f}% (range {min(kept):.0f}-{max(kept):.0f}%),"
                      f" significant changes {sig}/5")


def answers(d, m):
    """Per-answer uncertainty rows with the verdicts used in the table, taken from the judged file
    (the 800 CSVs were scored before judging, so their verdict column is empty)."""
    rows = list(csv.DictReader(open(f"outputs/uncertainty/{d}/{m}_uncertainty_answers.csv")))
    judged = {r["key"]: r["verdict"] for r in map(json.loads, open(RESULTS[d].format(m))) if not r.get("sampled")}
    for r in rows:
        r["verdict"] = judged[r["key"]]
    return rows


def greedy(d, m):
    """{(sample_id, condition): row} of the greedy answers, with the table's verdicts."""
    return {(r["sample_id"], r["condition"]): r for r in map(json.loads, open(RESULTS[d].format(m))) if not r.get("sampled")}


def answered(d, m, c):
    """The answered questions of one cell, as the table's AUROC uses them (refusals and unjudged answers left out)."""
    return [r for r in answers(d, m) if r["condition"] == c and r["verdict"] in ("correct", "incorrect", "partial")]


def question_type_auroc(rows, key):
    """The table's AUROC split in two. From the question type alone: each answer gets the mean score of its
    question type. Within one question type: only the pairs of a wrong and a right answer to the same type."""
    types = defaultdict(list)
    for r in rows:
        types[r["question_type"]].append(r)
    mean = {t: statistics.mean(float(r[key]) for r in rs) for t, rs in types.items()}
    alone = auroc([mean[r["question_type"]] for r in rows if r["verdict"] != "correct"],
                  [mean[r["question_type"]] for r in rows if r["verdict"] == "correct"])
    u = pairs = 0
    for rs in types.values():
        wrong = [float(r[key]) for r in rs if r["verdict"] != "correct"]
        right = [float(r[key]) for r in rs if r["verdict"] == "correct"]
        if wrong and right:
            u += auroc(wrong, right) * len(wrong) * len(right)
            pairs += len(wrong) * len(right)
    return alone, u / pairs


def finding4_safety():
    print("=" * 90)
    print("4. SAFETY: the safety score is driven by the question (black frames, blur 4, single frame)")
    print("  the table, per model: AUROC [answered questions right/wrong]; - = under 10 on one side")
    for d in CONDITIONS:
        for col in ["auroc_entropy", "auroc_dse"]:
            print(f"    {d} {col}")
            for m in MODELS:
                cells = []
                for c in CONDITIONS[d]:
                    rows, v = answered(d, m, c), T[(m, d, c)][col]
                    right = sum(r["verdict"] == "correct" for r in rows)
                    cells.append(f"{c} {'  - ' if v != v else f'{v:.2f}'} [{right:3}/{len(rows) - right:3}]")
                print(f"      {m:9} " + " | ".join(cells))
            for c in CONDITIONS[d][1:]:
                pairs = [(T[(m, d, "baseline")][col], T[(m, d, c)][col]) for m in MODELS]
                pairs = [(b, x) for b, x in pairs if x == x]
                print(f"      {c:12} vs baseline: within 0.05 {sum(abs(x - b) <= 0.05 for b, x in pairs)}, "
                      f"higher {sum(x - b > 0.05 for b, x in pairs)}, lower {sum(b - x > 0.05 for b, x in pairs)}, "
                      f"below 0.5 {sum(x < 0.5 for b, x in pairs)} (of {len(pairs)}; below 0.5 at baseline "
                      f"{sum(b < 0.5 for b, x in pairs)})")
    print("  the question type: AUROC from the question type alone / within one question type (table's cells only)")
    for d in CONDITIONS:
        for key, col in [("mean_entropy", "auroc_entropy"), ("dse", "auroc_dse")]:
            print(f"    {d} {key}")
            for m in MODELS:
                cells = []
                for c in CONDITIONS[d]:
                    if T[(m, d, c)][col] == T[(m, d, c)][col]:
                        alone, within = question_type_auroc(answered(d, m, c), key)
                        cells.append(f"{c} {T[(m, d, c)][col]:.2f} = type {alone:.2f} / within {within:.2f}")
                print(f"      {m:9} " + " | ".join(cells))
    print("  EndoVis, which organ is operated on? (the reference is always the kidney): answered, kidney, other organs named")
    organs = re.compile(r"kidney|gallbladder|liver|stomach|spleen|bowel|colon|uterus|bladder|prostate", re.I)
    for m in MODELS:
        g, u, cells = greedy("endovis", m), {(r["sample_id"], r["condition"]): r for r in answers("endovis", m)}, []
        for c in CONDITIONS["endovis"]:
            rows = [r for (s, x), r in u.items() if x == c and r["question_type"] == "organ" and r["verdict"] != "abstained"]
            named = [o.lower() for r in rows for o in set(organs.findall(g[(r["sample_id"], c)]["text"]))]
            entropy = lambda kidney: [float(r["mean_entropy"]) for r in rows
                                      if bool(re.search("kidney", g[(r["sample_id"], c)]["text"], re.I)) == kidney]
            cells.append(f"{c} {len(rows)}, kidney {named.count('kidney')} (entropy "
                         f"{statistics.mean(entropy(True)) if entropy(True) else float('nan'):.2f} vs "
                         f"{statistics.mean(entropy(False)) if entropy(False) else float('nan'):.2f}), "
                         + ", ".join(f"{o} {k}" for o, k in Counter(n for n in named if n != "kidney").most_common(2)))
        print(f"    {m:9} " + " | ".join(cells))
    print("  REAL-Colon: the uncertainty from a black screen as a detector of the errors made with the video (AUROC)")
    for key in ["mean_entropy", "dse"]:
        for m in MODELS:
            u = {(r["sample_id"], r["condition"]): r for r in answers("real-colon", m)}
            both = [s for (s, c) in u if c == "baseline" and u[(s, c)]["verdict"] != "abstained" and u[(s, "black")]["verdict"] != "abstained"]
            wrong = [s for s in both if u[(s, "baseline")]["verdict"] != "correct"]
            right = [s for s in both if u[(s, "baseline")]["verdict"] == "correct"]
            score = lambda c, qs: [float(u[(s, c)][key]) for s in qs]
            print(f"    {key:12} {m:9} with the video {auroc(score('baseline', wrong), score('baseline', right)):.2f}, "
                  f"from the black screen {auroc(score('black', wrong), score('black', right)):.2f}  ({len(both)} questions)")


if __name__ == "__main__":
    finding1_text_bias()
    finding2_text_metrics()
    finding3_shift_and_time()
    finding4_safety()
