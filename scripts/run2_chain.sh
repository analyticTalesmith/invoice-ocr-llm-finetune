#!/usr/bin/env bash
# Run 2: finish the untuned check on column-layout dev, then train run 2.
# Run from Git Bash in the spike folder. A guard loop stops both if Ollama loads a model,
# because sharing the 8 GB card with another local app crashed the machine before.
set -u
LOG=logs/run2_chain.log
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }

guard() {
  while sleep 30; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 2 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile).py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

echo "START untuned v2 dev $(date +%H:%M)" | tee -a "$LOG"
wsl python scripts/predict_hf.py Qwen/Qwen3-4B-Instruct-2507 data/docile/derived_v2/dev.jsonl \
  data/docile/derived/preds_dev_v2_untuned.jsonl --max-batch-tokens 2048 >> logs/baseline_dev_v2.log || { echo "FAIL untuned" | tee -a "$LOG"; exit 1; }
echo "DONE untuned $(date +%H:%M)" | tee -a "$LOG"

echo "START train run2 $(date +%H:%M)" | tee -a "$LOG"
wsl python scripts/train_docile.py data/docile/runs/run2 --data data/docile/derived_v2 >> logs/train_run2.log || { echo "FAIL train" | tee -a "$LOG"; exit 1; }
echo "DONE train $(date +%H:%M)" | tee -a "$LOG"
