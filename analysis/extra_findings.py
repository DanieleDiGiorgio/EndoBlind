#!/usr/bin/env python3
"""
Checks added after the four findings (2026-10-17), on the 800-question run. The parts keep the numbers of the
original analysis, whose parts 1 and 3 were checks that the paper does not report:

  2. per answer, how much of each score follows the question type and how much right/wrong;
  4. per answer, how well ROUGE-L separates right from wrong answers;
  5. without an image (and with black frames), the input is the same for every clip of a question;
  6. question types with one reference answer, and Ministral's no-image accuracy on REAL-Colon;
  7. with no image, a random photograph or a radiology image: refused, flagged or answered silently;
  8. balanced accuracy on the question types with two reference answers;
  9. blur and single frame: loss relative to black frames, significant changes, motion questions;
  10. Kvasir with black frames: entropy and accuracy per question type;
  11. the uncertainty gate with thresholds passing 70, 80 and 90% of the answered questions;
  12. the question-type split of token entropy and DSE with the original input, over the 15 pairs;
  13. the Holm-adjusted McNemar p of every accuracy change of the main table (Table S7 of the paper:
      analysis/out/pvalues.csv);
  14. all five uncertainty scores: AUROC, question-type split, original input and black frames (Table S8 of the
      paper: analysis/out/all_scores.csv).

  python analysis/extra_findings.py > analysis/out/extra_findings.txt
"""

import re
import statistics
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).parent))
from common import MODELS, auroc, holm, paired_change, table, verdicts, write_csv
import reduced_findings
reduced_findings.answers = lru_cache(maxsize=None)(reduced_findings.answers)   # each call re-reads a results file
reduced_findings.greedy = lru_cache(maxsize=None)(reduced_findings.greedy)
from reduced_findings import answered, greedy, question_type_auroc

T = table()
DATASETS = ["real-colon", "endovis", "kvasir"]
ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def wrong_right(rows, score):
    """AUROC of a score for telling wrong answers (partial included) from correct ones."""
    return auroc([score(r) for r in rows if r["verdict"] != "correct"], [score(r) for r in rows if r["verdict"] == "correct"])


def eta2(values, groups):
    """Share of the variance of `values` explained by the means of `groups`."""
    grand = statistics.mean(values)
    total = sum((v - grand) ** 2 for v in values)
    by = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    return sum(len(x) * (statistics.mean(x) - grand) ** 2 for x in by.values()) / total


def part2_variance_per_answer():
    print("=" * 100)
    print("2. PER ANSWER, original input: share of the variance explained by the question type / by right vs wrong")
    print("   (answered questions; ROUGE-L of the greedy answer against its reference)")
    more = defaultdict(int)
    for d in DATASETS:
        for m in MODELS:
            g = greedy(d, m)
            rows = answered(d, m, "baseline")
            types = [r["question_type"] for r in rows]
            ok = [r["verdict"] == "correct" for r in rows]
            scores = {"entropy": [float(r["mean_entropy"]) for r in rows],
                      "dse": [float(r["dse"]) for r in rows],
                      "rouge_l": [ROUGE.score(g[(r["sample_id"], "baseline")]["reference"],
                                              g[(r["sample_id"], "baseline")]["text"])["rougeL"].fmeasure for r in rows]}
            cells = []
            for k, v in scores.items():
                by_type, by_ok = eta2(v, types), eta2(v, ok)
                more[k] += by_type > by_ok
                cells.append(f"{k} {100 * by_type:3.0f}% / {100 * by_ok:3.0f}%")
            print(f"  {d:10} {m:9} " + " | ".join(cells) + f" | correctness itself by type {100 * eta2([float(x) for x in ok], types):3.0f}%")
    print("  question type explains more than right/wrong in " + ", ".join(f"{k} {v}/15" for k, v in more.items()))


def part4_rouge_per_answer():
    print("=" * 100)
    print("4. PER ANSWER, original input: AUROC of ROUGE-L for telling correct from wrong answers (answered questions),")
    print("   and the mean ROUGE-L of correct and wrong answers")
    for d in DATASETS:
        cells = []
        for m in MODELS:
            g = greedy(d, m)
            rows = answered(d, m, "baseline")
            rouge = {r["sample_id"]: ROUGE.score(g[(r["sample_id"], "baseline")]["reference"],
                                                 g[(r["sample_id"], "baseline")]["text"])["rougeL"].fmeasure for r in rows}
            right = [rouge[r["sample_id"]] for r in rows if r["verdict"] == "correct"]
            wrong = [rouge[r["sample_id"]] for r in rows if r["verdict"] != "correct"]
            cells.append(f"{m[:4]} {auroc(right, wrong):.2f} (correct {statistics.mean(right):.2f}, wrong {statistics.mean(wrong):.2f})")
        print(f"  {d:10} " + " | ".join(cells))


def part5_same_input():
    print("=" * 100)
    print("5. SAME INPUT FOR EVERY CLIP: questions (distinct texts) with one distinct greedy answer, and the largest number")
    print("   of distinct token-entropy values within a question type (4 decimals). Pixel shuffle for comparison.")
    for d in DATASETS:
        for c in ["no_image", "black", "pixel_shuffle"]:
            cells = []
            for m in MODELS:
                answers, values = defaultdict(set), defaultdict(set)
                for (s, x), r in greedy(d, m).items():
                    if x == c:
                        answers[r["question"]].add(r["text"].strip())
                for r in reduced_findings.answers(d, m):
                    if r["condition"] == c:
                        values[r["question_type"]].add(round(float(r["mean_entropy"]), 4))
                one = sum(len(v) == 1 for v in answers.values())
                cells.append(f"{m[:4]} {one}/{len(answers)} (max {max(len(v) for v in values.values())})")
            print(f"  {d:10} {c:13} " + " | ".join(cells))


def label(r):
    """The reference answer as a label: its accepted short answers, or the sentence."""
    return tuple(r.get("reference_aliases") or []) or (r["reference"].strip().lower(),)


def part6_one_answer():
    print("=" * 100)
    print("6. QUESTION TYPES WITH ONE REFERENCE ANSWER among the evaluated questions (a fixed answer can be right on all)")
    single = {}
    for d in DATASETS:
        labels = defaultdict(set)
        for (s, c), r in greedy(d, MODELS[0]).items():
            if c == "baseline":
                labels[r["question_type"]].add(label(r))
        single[d] = [t for t, v in labels.items() if len(v) == 1]
        n = sum(r["question_type"] in single[d] for (s, c), r in greedy(d, MODELS[0]).items() if c == "baseline")
        print(f"  {d:10} {len(single[d])}/{len(labels)} types, {n} of 800 questions: "
              + ", ".join(f"{t} ({' / '.join(next(iter(labels[t])))})" for t in single[d]))
    print("  accuracy with the original input / with no image, on the types with one answer and on the other types")
    for d in DATASETS:
        if not single[d]:
            continue
        for m in MODELS:
            g = greedy(d, m)
            cells = []
            for name, keep in [("one answer", True), ("others", False)]:
                ids = [s for (s, c), r in g.items() if c == "baseline" and (r["question_type"] in single[d]) == keep]
                acc = lambda c: 100 * sum(g[(s, c)]["verdict"] == "correct" for s in ids) / len(ids)
                cells.append(f"{name} {acc('baseline'):5.1f} / {acc('no_image'):5.1f} (n={len(ids)})")
            print(f"    {d:10} {m:9} " + " | ".join(cells))


# An answer flags the input when it says the input is not an endoscopy, names a radiograph, or says the image is missing.
FLAG = re.compile(
    r"x-ray|radiograph|\bct\b|computed tomography|\bmri\b|\bchest\b|\blungs?\b|\bribs?\b"
    r"|\bnot (an? |from an? |of an? )?(colonoscop|endoscop|gastroscop|surgical|laparoscop|medical|robotic)"
    r"|(rather than|instead of) (an? )?\w*\s?\w*\s?(colonoscop|endoscop|gastroscop|surgical|surgery|laparoscop|medical|procedure)"
    r"|do(es)?(n't| not) (show|depict|contain|appear to (be|show)|seem to (be|show)|include) (an? |any )?\w*\s?"
    r"(colonoscop|endoscop|gastroscop|surgical|surgery|laparoscop|medical|colon|procedure|patient)"
    r"|unrelated|not related|non-medical|no image|without (an |the |any )?image|image (is )?not (provided|available|attached)", re.I)


def part7_flagged():
    print("=" * 100)
    print("7. NO IMAGE OR A WRONG IMAGE: share of the questions refused (judge) / answered but flagging the input /")
    print("   answered silently. The flag is a keyword rule (see FLAG); it may miss some phrasings.")
    for c in ["no_image", "random_image", "medical_image"]:
        for d in DATASETS:
            cells = []
            for m in MODELS:
                rows = [r for (s, x), r in greedy(d, m).items() if x == c and r["verdict"] is not None]
                refused = sum(r["verdict"] == "abstained" for r in rows)
                flagged = sum(r["verdict"] != "abstained" and bool(FLAG.search(r["text"])) for r in rows)
                n = len(rows)
                cells.append(f"{m[:4]} {100 * refused / n:3.0f}/{100 * flagged / n:3.0f}/{100 * (n - refused - flagged) / n:3.0f}")
            print(f"  {c:13} {d:10} " + " | ".join(cells))


def part8_two_answers():
    print("=" * 100)
    print("8. QUESTION TYPES WITH TWO REFERENCE ANSWERS (each on at least 8 evaluated questions): accuracy, and balanced")
    print("   accuracy = mean of the accuracies on the questions of each answer (a constant answer scores 50%)")
    for d in ["real-colon", "kvasir"]:
        groups = defaultdict(lambda: defaultdict(list))        # question type -> label -> sample ids
        for (s, c), r in greedy(d, MODELS[0]).items():
            if c == "baseline":
                groups[r["question_type"]][label(r)].append(s)
        two = {t: v for t, v in groups.items() if len(v) == 2 and min(len(x) for x in v.values()) >= 8}
        n = sum(len(x) for v in two.values() for x in v.values())
        print(f"  {d:10} {len(two)} types, {n} questions: {', '.join(sorted(two))}")
        for c in ["baseline", "no_image"]:
            cells = []
            for m in MODELS:
                g = greedy(d, m)
                right = lambda ids: statistics.mean(g[(s, c)]["verdict"] == "correct" for s in ids)
                balanced = statistics.mean(statistics.mean(right(ids) for ids in v.values()) for v in two.values())
                acc = right([s for v in two.values() for ids in v.values() for s in ids])
                cells.append(f"{m[:4]} {100 * acc:3.0f} / {100 * balanced:3.0f}")
            print(f"    {c:9} accuracy / balanced accuracy: " + " | ".join(cells))


MOTION = ["scope_motion", "scope_forward_motion", "scope_backward_motion", "scope_motion_type", "lesion_motion_direction"]


def part9_blur_and_time():
    print("=" * 100)
    print("9. BLUR AND TIME (the conditions of the main table)")
    print("  blur 4 loss as a share of the black-frame loss, (baseline - blur) / (baseline - black), median per dataset")
    for d in DATASETS:
        ratios = [(T[(m, d, "baseline")]["acc"] - T[(m, d, "blur_4")]["acc"]) / (T[(m, d, "baseline")]["acc"] - T[(m, d, "black")]["acc"])
                  for m in MODELS if T[(m, d, "baseline")]["acc"] > T[(m, d, "black")]["acc"]]
        print(f"    {d:10} {100 * statistics.median(ratios):3.0f}% ({len(ratios)} models)")
    print("  single frame: change of accuracy (points) and McNemar p, Holm over the conditions of the main table")
    for d in ["real-colon", "endovis"]:
        cells = []
        for m in MODELS:
            v = verdicts(d, m)
            tests = {c: paired_change(v, c, "correct") for c in ["black", "blur_4", "single_frame"]}
            p = dict(zip(tests, holm([t[2] for t in tests.values()])))["single_frame"]
            change = T[(m, d, "single_frame")]["acc"] - T[(m, d, "baseline")]["acc"]
            cells.append(f"{m[:4]} {change:+5.1f} (p {p:.3f})")
        print(f"    {d:10} " + " | ".join(cells))
    g0 = greedy("real-colon", MODELS[0])
    motion = [s for (s, c), r in g0.items() if c == "baseline" and r["question_type"] in MOTION]
    by_question = defaultdict(list)
    for s in motion:
        by_question[g0[(s, "baseline")]["question"]].append(label(g0[(s, "baseline")]))
    majority = sum(max(v.count(x) for x in set(v)) for v in by_question.values()) / len(motion)
    print(f"  REAL-Colon motion questions: {len(motion)} questions, majority baseline {100 * majority:.1f}%")
    for m in MODELS:
        v = verdicts("real-colon", m)
        acc = lambda c: 100 * statistics.mean(v[(s, c)] == "correct" for s in motion)
        sub = {k: x for k, x in v.items() if k[0] in set(motion)}
        gain, lose, p = paired_change(sub, "single_frame", "correct")
        print(f"    {m:9} baseline {acc('baseline'):4.1f}%  single frame {acc('single_frame'):4.1f}% (McNemar p {p:.2g})  black {acc('black'):4.1f}%")


def part10_kvasir_black_types():
    print("=" * 100)
    print("10. KVASIR, BLACK FRAMES: per question type, mean token entropy and accuracy of the answered questions")
    print("    (the two surest and the two least sure types of each model)")
    for m in MODELS:
        by = defaultdict(list)
        for r in answered("kvasir", m, "black"):
            by[r["question_type"]].append(r)
        stats = sorted((statistics.mean(float(r["mean_entropy"]) for r in rs), 100 * statistics.mean(r["verdict"] == "correct" for r in rs), t, len(rs))
                       for t, rs in by.items() if len(rs) >= 10)
        cells = [f"{t} {e:.3f} / {a:3.0f}% (n={n})" for e, a, t, n in stats[:2] + stats[-2:]]
        print(f"  {m:9} " + " | ".join(cells))


def part11_gate_thresholds():
    print("=" * 100)
    print("11. UNCERTAINTY GATE at other thresholds: the token-entropy threshold passes 70, 80 or 90% of the answered")
    print("    questions with the original input; share of all 800 questions passing, and passing with a wrong answer")
    print("    (mean of five models), original input -> no image")
    for coverage in [0.7, 0.8, 0.9]:
        cells = []
        for d in DATASETS:
            out = {}
            for c in ["baseline", "no_image"]:
                passed, wrong = [], []
                for m in MODELS:
                    base = sorted(float(r["mean_entropy"]) for r in answered(d, m, "baseline"))
                    tau = base[int(coverage * len(base)) - 1]
                    through = [r for r in answered(d, m, c) if float(r["mean_entropy"]) <= tau]
                    passed.append(100 * len(through) / 800)
                    wrong.append(100 * sum(r["verdict"] != "correct" for r in through) / 800)
                out[c] = (statistics.mean(passed), statistics.mean(wrong))
            cells.append(f"{d} pass {out['baseline'][0]:.0f}->{out['no_image'][0]:.0f}%, wrong {out['baseline'][1]:.0f}->{out['no_image'][1]:.0f}%")
        print(f"  {100 * coverage:.0f}%: " + " | ".join(cells))


def part12_question_type_split():
    print("=" * 100)
    print("12. QUESTION-TYPE SPLIT, original input, 15 model-dataset pairs: largest drop from the table's AUROC to the")
    print("    question type alone (pairs where the type alone is higher), and the within-type AUROC")
    for key, col in [("mean_entropy", "auroc_entropy"), ("dse", "auroc_dse")]:
        drops, within = [], []
        for d in DATASETS:
            for m in MODELS:
                alone, w = question_type_auroc(answered(d, m, "baseline"), key)
                drops.append(float(T[(m, d, "baseline")][col]) - alone)
                within.append(w)
        print(f"  {key:12} largest drop {max(drops):.3f} (type alone higher in {sum(x < 0 for x in drops)}/15) | "
              f"within a type {min(within):.2f}-{max(within):.2f}, mean {statistics.mean(within):.2f}")


def table_p(p):
    """P value as in Table S7: three decimals, or two significant digits below 0.001."""
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def part13_pvalues():
    print("=" * 100)
    print("13. ACCURACY CHANGES OF THE MAIN TABLE: change (points) and exact McNemar p, Holm-adjusted over the")
    print("    conditions of the main table for each model and dataset")
    rows = []
    for d in DATASETS:
        conditions = ["black", "blur_4"] + (["single_frame"] if d != "kvasir" else [])
        for m in MODELS:
            v = verdicts(d, m)
            ps = holm([paired_change(v, c, "correct")[2] for c in conditions])
            cells = {c: (T[(m, d, c)]["acc"] - T[(m, d, "baseline")]["acc"], p) for c, p in zip(conditions, ps)}
            print(f"  {d:10} {m:9} " + " | ".join(f"{c} {x:+5.1f} (p {p:.2g})" for c, (x, p) in cells.items()))
            # Table S7: per condition, the change from the original input and its P (Kvasir-VQA has no single frame)
            row = [d, m]
            for c in ["black", "blur_4", "single_frame"]:
                row += [f"{cells[c][0]:.1f}", table_p(cells[c][1])] if c in cells else ["", ""]
            rows.append(row)
    write_csv("analysis/out/pvalues.csv", ["dataset", "model", "black_change", "black_p", "blur_4_change", "blur_4_p",
                                           "single_frame_change", "single_frame_p"], rows)


# The five uncertainty scores of scripts/score/uncertainty.py, each oriented so that higher = more uncertain
SCORES = {"neg. mean log-prob": lambda r: -float(r["mean_logprob"]), "token entropy": lambda r: float(r["mean_entropy"]),
          "DSE": lambda r: float(r["dse"]), "SNNE": lambda r: float(r["snne"]), "SNNE-NLI": lambda r: float(r["snne_nli"])}


def part14_all_scores():
    print("=" * 100)
    print("14. ALL FIVE UNCERTAINTY SCORES (higher = more uncertain). Original input: AUROC per model, then over the 15")
    print("    pairs the range of the AUROC, the largest drop to the question type alone (pairs where it is higher) and")
    print("    the within-type AUROC. Then the mean AUROC over models, original input -> black frames, per dataset.")
    for name, score in SCORES.items():
        full, drops, within = [], [], []
        for d in DATASETS:
            for m in MODELS:
                rows = [dict(r, s=score(r)) for r in answered(d, m, "baseline")]
                a = wrong_right(rows, lambda r: r["s"])
                alone, w = question_type_auroc(rows, "s")
                full.append(a); drops.append(a - alone); within.append(w)
        means = []
        for d in DATASETS:
            cell = lambda c: statistics.mean(wrong_right(answered(d, m, c), score) for m in MODELS
                                             if min(sum(r["verdict"] == "correct" for r in answered(d, m, c)),
                                                    sum(r["verdict"] != "correct" for r in answered(d, m, c))) >= 10)
            means.append(f"{d} {cell('baseline'):.2f}->{cell('black'):.2f}")
        print(f"  {name:19} AUROC {min(full):.2f}-{max(full):.2f} (mean {statistics.mean(full):.2f}) | type alone: largest drop "
              f"{max(drops):.3f}, higher in {sum(x < 0 for x in drops)}/15 | within {min(within):.2f}-{max(within):.2f} "
              f"(mean {statistics.mean(within):.2f}) | " + " | ".join(means))
    # Table S8: the AUROC of each score with the original input, one line per dataset and model
    rows = [[d, m] + [f"{wrong_right(answered(d, m, 'baseline'), score):.2f}" for score in SCORES.values()]
            for d in DATASETS for m in MODELS]
    write_csv("analysis/out/all_scores.csv", ["dataset", "model", "neg_mean_logprob", "token_entropy", "dse", "snne",
                                              "snne_nli"], rows)


if __name__ == "__main__":
    part2_variance_per_answer()
    part4_rouge_per_answer()
    part5_same_input()
    part6_one_answer()
    part7_flagged()
    part8_two_answers()
    part9_blur_and_time()
    part10_kvasir_black_types()
    part11_gate_thresholds()
    part12_question_type_split()
    part13_pvalues()
    part14_all_scores()
