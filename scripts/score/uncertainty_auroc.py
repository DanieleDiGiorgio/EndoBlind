import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

NAN = float("nan")


def _ranks(xs):
    """1-based ranks, ties sharing their average rank."""
    order = sorted(range(len(xs)), key=xs.__getitem__)
    ranks, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(positives, negatives) -> float:
    """Probability a positive scores above a negative, ties counting half."""
    pos = [x for x in positives if x == x]
    neg = [x for x in negatives if x == x]
    if not pos or not neg:
        return NAN
    r = _ranks(pos + neg)
    u = sum(r[:len(pos)]) - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


SCORES = [("mean_logprob", -1), ("mean_entropy", 1), ("dse", 1), ("snne", 1), ("snne_nli", 1)]
MIN_CLASS = 10


def aurocs(rows: list[dict]) -> dict:
    """The row for one condition, from its per-answer rows."""
    right = [r for r in rows if r["verdict"] == "correct"]
    wrong = [r for r in rows if r["verdict"] in ("incorrect", "partial")]
    out = {"n_correct": len(right), "n_wrong": len(wrong),
           "n_abstained": sum(r["verdict"] == "abstained" for r in rows)}
    for score, sign in SCORES:
        value = lambda r: sign * float(r[score]) if r[score] != "" else float("nan")
        enough = min(len(right), len(wrong)) >= MIN_CLASS
        out[f"auroc_{score}"] = round(auroc([value(r) for r in wrong], [value(r) for r in right]), 4) if enough else ""
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", type=Path, required=True, help="<model>_uncertainty_answers.csv")
    ap.add_argument("-o", "--output", type=Path, required=True, help="CSV to write")
    ap.add_argument("--verdicts", type=Path, help="judged .jsonl whose verdicts replace the CSV's, by key")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.input)))
    if args.verdicts:
        judged = {r["key"]: r["verdict"] for r in map(json.loads, open(args.verdicts)) if not r.get("sampled")}
        missing = [r["key"] for r in rows if r["key"] not in judged]
        if missing:
            raise SystemExit(f"{len(missing)} answers of {args.input} have no verdict in {args.verdicts}")
        for r in rows:
            r["verdict"] = judged[r["key"]]
    if not any(r["verdict"] for r in rows):
        raise SystemExit(f"{args.input} has no verdicts: compute the scores on the judged results file")
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    table = [{"condition": c, **aurocs(by[c])} for c in sorted(by)]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    print(f"{'condition':18s} {'right':>5s} {'wrong':>5s} {'abst':>5s} " + " ".join(f"{s:>12s}" for s, _ in SCORES))
    for r in table:
        cells = " ".join(f"{r[f'auroc_{s}']:12.3f}" if r[f"auroc_{s}"] != "" else f"{'-':>12s}" for s, _ in SCORES)
        print(f"{r['condition']:18s} {r['n_correct']:5d} {r['n_wrong']:5d} {r['n_abstained']:5d} {cells}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
