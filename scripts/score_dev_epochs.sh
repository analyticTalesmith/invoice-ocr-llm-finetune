#!/usr/bin/env bash
# Score run 1's epoch checkpoints and the untuned model on the dev set (field accuracy).
# Runs in WSL; writes predictions under data/docile/derived and scores under logs.
cd "$(dirname "$0")/.." || exit 1
D=data/docile/derived R=data/docile/runs/run1
for spec in epoch2:$R/checkpoint-592 epoch3:$R/checkpoint-888 epoch1:$R/checkpoint-296 untuned:; do
  name=${spec%%:*} adapter=${spec#*:}
  args=(Qwen/Qwen3-4B-Instruct-2507 $D/dev.jsonl $D/preds_dev_$name.jsonl --max-batch-tokens 2048)
  [ -n "$adapter" ] && args+=(--adapter "$adapter")
  bash scripts/wsl_run.sh python scripts/predict_hf.py "${args[@]}" > logs/predict_dev_$name.log 2>&1 || { echo "FAILED $name"; continue; }
  bash scripts/wsl_run.sh python scripts/score.py $D/dev_gold.jsonl $D/preds_dev_$name.jsonl 2>/dev/null > logs/score_dev_$name.json
  echo "SCORED $name $(python3 -c "import json;d=json.load(open('logs/score_dev_$name.json'));print(json.dumps({'exact':d['exact_match'],'valid':d['valid_json'],**d['fields']}))")"
done
echo ALLDONE
