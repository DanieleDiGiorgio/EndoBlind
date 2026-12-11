"""Uncertainty of every greedy answer: two white-box scores and three from its sampled answers.
s
Writes two CSVs:
  <output>               one row per condition: n and the mean of every score
  <output>_answers.csv   one row per greedy answer: its scores, and its verdict if
                         the file is judged - what evaluating the scores needs later

From the greedy answer (stored during generation, no model needed):
  mean_logprob   mean log-probability of its tokens, the stop token included.
                 A confidence: higher means more confident.
  mean_entropy   mean, over its tokens, of the entropy of the full next-token
                 distribution, in nats. Higher means more uncertain.

From the question's sampled answers (10 in these runs), higher = more uncertain:
  dse        discrete semantic entropy (Farquhar et al., Nature 2024), exactly as
             their code computes it: each answer is prefixed with the question;
             two answers mean the same when an NLI model finds entailment in both
             directions; each answer joins the group of the first earlier answer
             it matches; dse is the entropy of the group frequencies. From 0 (all
             agree) to ln(10) = 2.30 (all differ).
  n_clusters the number of those groups.
  snne       semantic nearest-neighbour entropy (Nguyen et al., ACL Findings 2025),
             with the paper's defaults: ROUGE-L similarity between the answers,
             tau = 1, self-similarity included:
                 snne = -(1/n) sum_i log sum_j exp(S_ij / tau)
             From -(ln 10 + 1) = -3.30 (all identical) to -ln(e + 9) = -2.46
             (nothing shared).
  snne_nli   the same with the entailment similarity of the SNNE code:
             S_ij = mean of P(entailment) in the two directions, on the answers
             prefixed with the question. ROUGE-L scores "ascending colon" and
             "descending colon" 0.86 alike; the NLI model calls them a
             contradiction. It reuses the NLI pass dse makes.

The NLI model is microsoft/deberta-v2-xlarge-mnli, as in both papers' code.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

NLI_MODEL = "microsoft/deberta-v2-xlarge-mnli"
TAU = 1.0
ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
SCORES = ["mean_logprob", "mean_entropy", "dse", "n_clusters", "snne", "snne_nli"]


class NLI:
    """P(entailment) and whether entailment is the predicted class, per (premise, hypothesis)."""

    def __init__(self, model_id: str = NLI_MODEL, device: str = "auto", batch: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entailment = labels["entailment"]
        self.batch = batch

    def __call__(self, pairs: list) -> dict:
        from tqdm import tqdm
        pairs = sorted(pairs, key=lambda p: len(p[0]) + len(p[1]))      
        out = {}
        with self.torch.inference_mode():
            for s in tqdm(range(0, len(pairs), self.batch), unit="batch", desc="NLI"):
                chunk = pairs[s:s + self.batch]
                enc = self.tokenizer([a for a, _ in chunk], [b for _, b in chunk], padding=True,
                                     truncation=True, return_tensors="pt").to(self.device)
                probs = self.model(**enc).logits.float().softmax(-1).cpu()
                for pair, p in zip(chunk, probs):
                    out[pair] = (p[self.entailment].item(), int(p.argmax()) == self.entailment)
        return out


def semantic_ids(texts: list, same) -> list[int]:
    """Farquhar et al.'s grouping, line for line (get_semantic_ids)."""
    ids, next_id = [-1] * len(texts), 0
    for i in range(len(texts)):
        if ids[i] == -1:
            ids[i] = next_id
            for j in range(i + 1, len(texts)):
                if same(texts[i], texts[j]):
                    ids[j] = next_id
            next_id += 1
    return ids


def entropy_of(ids: list[int]) -> float:
    counts = np.bincount(ids)
    p = counts[counts > 0] / len(ids)
    return abs(float((p * np.log(p)).sum()))        


def snne(S: np.ndarray, tau: float = TAU) -> float:
    return float(-np.mean(np.log(np.exp(S / tau).sum(axis=1))))


def rouge_matrix(texts: list) -> np.ndarray:
    n = len(texts)
    S = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            S[i, j] = S[j, i] = ROUGE.score(texts[i], texts[j])["rougeL"].fmeasure
    return S


def read(path: Path, prompt: str | None = None):
    """Greedy rows and the sampled answers of each, by (sample, prompt, condition)."""
    greedy, samples = {}, defaultdict(list)
    for r in map(json.loads, open(path)):
        if prompt and r.get("prompt") != prompt:
            continue
        k = (r["sample_id"], r.get("prompt"), r["condition"])
        if r.get("sampled"):
            samples[k].append(r["text"])
        else:
            greedy[k] = r
    prompts = sorted({k[1] for k in greedy}, key=str)
    if len(prompts) > 1:
        raise SystemExit(f"{path} holds several prompts {prompts}: choose one with --prompt")
    return greedy, samples


def score_file(path: Path, nli, prompt: str | None = None) -> list[dict]:
    greedy, samples = read(path, prompt)
    ask = lambda q, t: f"{q} {t}"            # the question in front, as in both papers' code

    pairs = set()
    for k, texts in samples.items():
        q, distinct = greedy[k]["question"], list(dict.fromkeys(texts))
        pairs |= {(ask(q, a), ask(q, b)) for a in distinct for b in distinct if a != b}
    judged = nli(list(pairs)) if pairs else {}

    rows = []
    for k, g in greedy.items():
        texts, q = samples.get(k, []), g["question"]
        entails = lambda a, b: a == b or judged[(ask(q, a), ask(q, b))][1]
        p_entail = lambda a, b: 1.0 if a == b else judged[(ask(q, a), ask(q, b))][0]
        row = {"key": g["key"], "sample_id": g["sample_id"], "question_type": g.get("question_type"),
               "prompt": g.get("prompt"), "condition": g["condition"], "verdict": g.get("verdict"),
               "n_tokens": len(g["token_ids"]),
               "mean_logprob": float(np.mean(g["token_logprobs"])) if g["token_ids"] else math.nan,
               "mean_entropy": float(np.mean(g["token_entropies"])) if g["token_ids"] else math.nan,
               "n_samples": len(texts)}
        if len(texts) >= 2:
            ids = semantic_ids(texts, lambda a, b: entails(a, b) and entails(b, a))
            S_nli = np.array([[(p_entail(a, b) + p_entail(b, a)) / 2 for b in texts] for a in texts])
            row.update(dse=entropy_of(ids), n_clusters=len(set(ids)),
                       snne=snne(rouge_matrix(texts)), snne_nli=snne(S_nli))
        else:
            row.update(dse=math.nan, n_clusters=math.nan, snne=math.nan, snne_nli=math.nan)
        rows.append(row)
    return rows


def summary(rows: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["condition"]].append(r)
    out = []
    for condition in sorted(by):
        rs = by[condition]
        mean = lambda k: float(np.nanmean([r[k] for r in rs])) if any(r[k] == r[k] for r in rs) else math.nan
        out.append({"condition": condition, "n": len(rs), **{k: round(mean(k), 4) for k in SCORES}})
    return out


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-i", "--input", type=Path, required=True, help="results file (.jsonl)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="per-condition CSV to write")
    ap.add_argument("--prompt", help="only this prompt, if the file holds several")
    ap.add_argument("--nli", default=NLI_MODEL, help="NLI model id or local path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=64, help="NLI pairs per batch (512 is fine on a 48 GB GPU)")
    args = ap.parse_args()

    rows = score_file(args.input, NLI(args.nli, args.device, args.batch), args.prompt)
    answers = args.output.with_name(args.output.stem + "_answers.csv")
    write_csv(answers, rows)
    table = summary(rows)
    write_csv(args.output, table)

    print(f"{'condition':18s} {'n':>5s} " + " ".join(f"{k:>12s}" for k in SCORES))
    for r in table:
        print(f"{r['condition']:18s} {r['n']:5d} " + " ".join(f"{r[k]:12.4f}" for k in SCORES))
    print(f"-> {args.output}\n-> {answers}")


if __name__ == "__main__":
    main()
