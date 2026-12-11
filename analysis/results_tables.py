#!/usr/bin/env python3
"""
Table 2 and Supplementary Tables S2 to S4 of the paper: their values, rounded as there, from the score tables in
outputs/ (EndoVis18-VQA with the strict verdicts, as in the paper). One line per dataset, condition and model:

  accuracy                    % of the questions judged correct (strict_accuracy of the accuracy table, x 100)
  abstention                  % of the questions abstained
  bleu1, rouge_l, meteor      overlap with the reference answer, x 100
  auroc_entropy, auroc_dse    AUROC of the token entropy and of DSE for detecting wrong answers (0.5, chance);
                              empty with fewer than ten correct or wrong answers (a dash in the paper)

  analysis/out/main_results.csv      Table 2: the original input and one condition of each category
  analysis/out/full_<dataset>.csv    Tables S2 to S4: every condition, for REAL-Colon-VQA, EndoVis18-VQA and Kvasir-VQA

  python analysis/results_tables.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import DATASETS, MODELS, P, conditions, read, write_csv

MAIN = ["baseline", "black", "blur_4", "single_frame"]   # the conditions of Table 2 (Kvasir-VQA has no single frame)
HEADER = ["dataset", "condition", "model", "accuracy", "abstention", "bleu1", "rouge_l", "meteor", "auroc_entropy", "auroc_dse"]


def two_decimals(x, scale=1):
    return f"{float(x) * scale:.2f}" if x else ""


def row(d, c, m):
    acc = read(P / "accuracy" / d / f"{m}_acc.csv")[c]
    text = read(P / "text_metrics" / d / f"{m}_text.csv")[c]
    unc = read(P / "uncertainty" / d / f"{m}_uncertainty_auroc.csv")[c]
    abstention = 100 * int(acc["abstained"]) / int(acc["total"])
    return [d, c, m, two_decimals(acc["strict_accuracy"], 100), f"{abstention + 1e-9:.2f}",   # a half rounds up, as in Tables S2-S4
            two_decimals(text["bleu1"], 100), two_decimals(text["rouge_l"], 100), two_decimals(text["meteor"], 100),
            two_decimals(unc["auroc_mean_entropy"]), two_decimals(unc["auroc_dse"])]


def main():
    write_csv("analysis/out/main_results.csv", HEADER,
              [row(d, c, m) for d in DATASETS for c in MAIN if c in conditions(d) for m in MODELS])
    for d in DATASETS:
        write_csv(f"analysis/out/full_{d}.csv", HEADER, [row(d, c, m) for c in conditions(d) for m in MODELS])
    print("wrote analysis/out/main_results.csv and analysis/out/full_<dataset>.csv")


if __name__ == "__main__":
    main()
