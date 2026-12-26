#!/usr/bin/env bash
# Untuned and run 1 (epoch 2) local models on the full 03 held-out set. Stops if Ollama loads a model.
set -u
M=Qwen/Qwen3-4B-Instruct-2507; IN=data/heldout/heldout.jsonl
for arm in untuned tuned; do
  if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then echo "GUARD: Ollama busy, stopping before $arm"; exit 2; fi
  extra=""; [ $arm = tuned ] && extra="--adapter data/docile/runs/run1/adapter"
  echo "START $arm $(date +%H:%M)"
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh python scripts/predict_hf.py $M $IN \
    data/heldout/preds_heldout_$arm.jsonl $extra --max-batch-tokens 2048 2>&1 | tr -d '\0' | grep RESULT || { echo "FAIL $arm"; exit 1; }
  echo "DONE $arm $(date +%H:%M)"
done
