#!/usr/bin/env bash
# Pilot: untuned and run-1 (epoch 2) adapter on the three 10-invoice pilot sets.
cd "$(dirname "$0")/.." || exit 1
M=Qwen/Qwen3-4B-Instruct-2507
A=data/docile/runs/run1/adapter
for set in dev val shared; do
  if [ $set = shared ]; then IN=data/pilot/shared.jsonl; OUT=data/pilot; else IN=data/docile/derived/pilot_$set.jsonl; OUT=data/docile/derived; fi
  bash scripts/wsl_run.sh python scripts/predict_hf.py $M $IN $OUT/preds_pilot_${set}_untuned.jsonl --max-batch-tokens 2048
  bash scripts/wsl_run.sh python scripts/predict_hf.py $M $IN $OUT/preds_pilot_${set}_tuned.jsonl --adapter $A --max-batch-tokens 2048
done
