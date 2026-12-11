#!/usr/bin/env bash
# Scores the answers of the 15 runs of configs/: the judge's verdicts, accuracy, text metrics, the
# uncertainty scores and their AUROC.
#
#   export GEMINI_API_KEY=<your key>
#   bash scripts/score/score_all.sh
#
# First it moves the answer file of each run, results/<run_id>/<dataset>__<model>.jsonl, to the layout of the
# released answers, results/<dataset>/<dataset>__<model>.jsonl: for example
# results/kvasir_qwen_structured/kvasir_vqa__qwen3vl_8b.jsonl becomes results/kvasir/kvasir__qwen.jsonl.
# The verdicts go next to the answers, the scores into outputs/. Run again, the judge continues where it
# stopped, and the scores are computed again.
set -e
cd "$(dirname "$0")/../.."

declare -A CONFIG=([gemma]=gemma4 [internvl]=internvl [llava]=llava [ministral]=ministral [qwen]=qwen3vl)
for d in real-colon endovis kvasir; do
  mkdir -p "results/$d" "outputs/accuracy/$d" "outputs/text_metrics/$d" "outputs/uncertainty/$d"
  for m in gemma internvl llava ministral qwen; do
    answers=results/$d/${d}__$m.jsonl
    judged=results/$d/${d}__${m}_judged.jsonl
    if [ ! -e "$answers" ]; then
      run_id=$(sed -n 's/^run_id: *//p' "configs/${d}_${CONFIG[$m]}.yaml")
      mv "results/$run_id/"*__*.jsonl "$answers"
    fi
    python scripts/score/judge_gemini.py "$answers" --model gemini-3.8-flash
    python scripts/score/accuracy_per_condition.py -i "$judged" -o "outputs/accuracy/$d/${m}_acc.csv"
    python scripts/score/text_metrics.py -i "$judged" -o "outputs/text_metrics/$d/${m}_text.csv"
    python scripts/score/uncertainty.py -i "$answers" -o "outputs/uncertainty/$d/${m}_uncertainty.csv"
    python scripts/score/uncertainty_auroc.py -i "outputs/uncertainty/$d/${m}_uncertainty_answers.csv" \
      --verdicts "$judged" -o "outputs/uncertainty/$d/${m}_uncertainty_auroc.csv"
  done
done
