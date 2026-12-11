#!/usr/bin/env python3
"""
Aggregate VQA evaluation verdicts per experimental condition into a CSV report.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


VERDICT_KEYS = ["correct", "incorrect", "abstained", "partial"]


def process_evaluations(input_file: Path, output_file: Path):
    condition_counts = defaultdict(lambda: {k: 0 for k in VERDICT_KEYS})

    with open(input_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Warning: Skipping invalid JSON on line {line_num}: {e}")
                continue

            if row.get("sampled", False) is True:
                continue

            condition = row.get("condition")
            verdict = row.get("verdict")

            if condition is None or verdict is None:
                continue

            condition = str(condition).strip()
            verdict = str(verdict).strip().lower()

            if verdict in condition_counts[condition]:
                condition_counts[condition][verdict] += 1
            else:
                condition_counts[condition][verdict] = (
                    condition_counts[condition].get(verdict, 0) + 1
                )

    if not condition_counts:
        print("No matching rows were found to aggregate.")
        return

    fieldnames = [
        "condition",
        "correct",
        "incorrect",
        "abstained",
        "partial",
        "total",
        "strict_accuracy",
        "loose_accuracy",
    ]

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for condition in sorted(condition_counts.keys()):
            counts = condition_counts[condition]
            
            correct = counts.get("correct", 0)
            incorrect = counts.get("incorrect", 0)
            abstained = counts.get("abstained", 0)
            partial = counts.get("partial", 0)

            total = sum(counts.values())

            strict_acc = (correct / total) if total > 0 else 0.0
            loose_acc = ((correct + partial) / total) if total > 0 else 0.0

            writer.writerow(
                {
                    "condition": condition,
                    "correct": correct,
                    "incorrect": incorrect,
                    "abstained": abstained,
                    "partial": partial,
                    "total": total,
                    "strict_accuracy": round(strict_acc, 4),
                    "loose_accuracy": round(loose_acc, 4),
                }
            )

    print(f"Aggregated summary written to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate VQA verdicts by condition and compute strict/loose accuracies into a CSV file."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        required=True,
        help="Path to the input JSONL file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to the output CSV file to write",
    )

    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Error: Input file does not exist: {args.input}")

    process_evaluations(args.input, args.output)


if __name__ == "__main__":
    main()