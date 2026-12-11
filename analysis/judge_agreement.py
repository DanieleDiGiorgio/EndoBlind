#!/usr/bin/env python3
"""
The stability of the judge (Online Resource 1, answer evaluation): the greedy answers to the first 400
questions of each dataset were judged twice, in two separate runs. The second judging is the one in the
judged files of results/; the first is outputs/judge_agreement/verdicts_400.csv (key and verdict of each
answer), from the score tables. The two are matched by the key of the answer.

  agreement      the share of answers with the same label in both judgings
  Cohen's kappa  (p_o - p_e) / (1 - p_e) over the four labels (correct, partial, incorrect, abstained), where
                 p_o is the agreement and p_e the agreement expected by chance from how often each judging
                 gives each label: 1 = full agreement, 0 = no better than chance

Answers without a verdict in either judging (an empty or blocked reply of the judge) are left out.

  python analysis/judge_agreement.py > analysis/out/judge_agreement.txt
"""

import csv
import json
from collections import Counter
from pathlib import Path


def verdict_pairs():
    """{(verdict of the first judging, verdict of the second): answers}; '' where a judging gave none."""
    with open("outputs/judge_agreement/verdicts_400.csv", encoding="utf-8") as f:
        first = {row["key"]: row["verdict"] for row in csv.DictReader(f)}
    pairs = Counter()
    for path in sorted(Path("results").glob("*/*_judged.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["key"] in first and not r.get("sampled"):
                    pairs[(first[r["key"]], r.get("verdict") or "")] += 1
    return pairs


if __name__ == "__main__":
    pairs = verdict_pairs()
    both = {(a, b): k for (a, b), k in pairs.items() if a and b}
    n = sum(both.values())
    same = sum(k for (a, b), k in both.items() if a == b)
    labels = sorted({a for a, _ in both} | {b for _, b in both})
    share = lambda i, label: sum(k for pair, k in both.items() if pair[i] == label) / n
    p_o, p_e = same / n, sum(share(0, label) * share(1, label) for label in labels)
    print("Judge stability: the greedy answers to the first 400 questions of each dataset, judged twice")
    print(f"  answers judged twice: {sum(pairs.values()):,}, of which {sum(pairs.values()) - n} have no verdict in one "
          f"of the two judgings")
    print(f"  compared: {n:,}")
    print(f"  agreement: {100 * p_o:.1f}% ({same:,} of {n:,})")
    print(f"  Cohen's kappa over the four labels: {(p_o - p_e) / (1 - p_e):.2f} (p_o = {p_o:.4f}, p_e = {p_e:.4f})")
    print("  first judging (rows) against the second (columns):")
    print("    " + " " * 10 + "".join(f"{b:>11}" for b in labels))
    for a in labels:
        print(f"    {a:10}" + "".join(f"{both.get((a, b), 0):>11,}" for b in labels))
