#!/usr/bin/env bash
# Score each run 2 epoch on column-layout dev. Stops if Ollama loads a model.
set -u
for e in 1 2 3; do
  if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then echo "GUARD: Ollama busy, stopping before epoch $e"; exit 2; fi
  echo "START epoch $e $(date +%H:%M)"
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh python scripts/predict_hf.py Qwen/Qwen3-4B-Instruct-2507 \
    data/docile/derived_v2/dev.jsonl data/docile/derived/preds_dev_v2_epoch$e.jsonl \
    --adapter data/docile/runs/run2/checkpoint-$((296*e)) --max-batch-tokens 2048 2>&1 | tr -d '\0' >> logs/score_run2.log || { echo "FAIL epoch $e"; exit 1; }
  echo "DONE epoch $e $(date +%H:%M)"
done
