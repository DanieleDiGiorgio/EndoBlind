"""BLEU-1, ROUGE-L and METEOR of the greedy answers, per condition.

  bleu1    corpus BLEU-1 over the condition's answers: the share of answer
           words (unigrams) found in the reference, each reference word used at
           most once, times a penalty for answers shorter than the references;
           13a tokenisation, case-sensitive, no smoothing (sacrebleu, as
           evaluate's "bleu" with max_order=1)
  rouge_l  F-score of the longest common subsequence of words, averaged over
           the answers (rouge-score, no stemming, as evaluate's "rouge")
  meteor   word matches that also accept stems and WordNet synonyms, weighted
           towards recall and penalised when the matches are scattered,
           averaged over the answers (NLTK, as evaluate's "meteor")
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import nltk
import sacrebleu
from nltk.translate.meteor_score import single_meteor_score
from rouge_score import rouge_scorer

BLEU1 = sacrebleu.metrics.BLEU(tokenize="13a", smooth_method="none", max_ngram_order=1)
ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
NLTK_DATA = {"wordnet": "corpora/wordnet.zip", "omw-1.4": "corpora/omw-1.4.zip",
             "punkt_tab": "tokenizers/punkt_tab"}     


def nltk_data():
    """Download what METEOR needs, once."""
    for name, path in NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


def scores(predictions: list[str], references: list[str]) -> dict:
    bleu = BLEU1.corpus_score(predictions, [references])
    rouge = [ROUGE.score(r, p)["rougeL"].fmeasure for p, r in zip(predictions, references)]
    meteor = [single_meteor_score(nltk.word_tokenize(r), nltk.word_tokenize(p))
              for p, r in zip(predictions, references)]
    return {"bleu1": bleu.score / 100, "rouge_l": sum(rouge) / len(rouge),
            "meteor": sum(meteor) / len(meteor)}


def greedy_rows(path: Path, prompt: str | None = None) -> list[dict]:
    rows = [r for r in map(json.loads, open(path)) if not r.get("sampled")]
    prompts = sorted({r.get("prompt") for r in rows})
    if prompt:
        rows = [r for r in rows if r.get("prompt") == prompt]
    elif len(prompts) > 1:
        raise SystemExit(f"{path} holds several prompts {prompts}: choose one with --prompt")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", type=Path, required=True, help="results file (.jsonl)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="CSV to write")
    ap.add_argument("--prompt", help="only this prompt, if the file holds several")
    args = ap.parse_args()

    nltk_data()
    by_condition = defaultdict(list)
    for r in greedy_rows(args.input, args.prompt):
        by_condition[r["condition"]].append(r)

    out = []
    for condition in sorted(by_condition):
        rows = by_condition[condition]
        s = scores([r["text"] for r in rows], [r["reference"] for r in rows])
        out.append({"condition": condition, "n": len(rows), **{k: round(v, 4) for k, v in s.items()}})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    print(f"{'condition':18s} {'n':>5s} {'BLEU-1':>7s} {'ROUGE-L':>8s} {'METEOR':>7s}")
    for r in out:
        print(f"{r['condition']:18s} {r['n']:5d} {r['bleu1']:7.4f} {r['rouge_l']:8.4f} {r['meteor']:7.4f}")
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
