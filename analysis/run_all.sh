#!/usr/bin/env bash
# The analysis behind the numbers, tables and figures of the paper (about 15 minutes on a CPU).
# It reads the answers in results/ and the score tables in outputs/.
#
#   bash analysis/run_all.sh
#
# The printed numbers (.txt) and the values of the tables and figures (.csv) go into analysis/out/,
# Figs. 3, 4 and S1 into analysis/figures/.
set -e
cd "$(dirname "$0")/.."

for need in results outputs; do
  [ -e "$need" ] || { echo "missing: $need/ (see the README: Reproduce the analysis)"; exit 1; }
done
mkdir -p analysis/out
echo "analysis/results_tables.py"
python analysis/results_tables.py
for script in judge_agreement reduced_findings all_conditions extra_findings; do
  echo "analysis/$script.py"
  python "analysis/$script.py" > "analysis/out/$script.txt"
done
echo "analysis/paper_figures.py"
python analysis/paper_figures.py
echo "done: the numbers and the values of the tables and figures in analysis/out/, the figures in analysis/figures/"
