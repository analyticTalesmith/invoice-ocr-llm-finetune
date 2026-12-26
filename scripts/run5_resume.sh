#!/usr/bin/env bash
# Resume run 5's held-out predictions (predict_hf skips ids already written) once Ollama is idle,
# with the same guard as run5_chain.sh. Run from Git Bash.
set -u
LOG=logs/run5_chain.log
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
until [ "$(ollama ps | tail -n +2 | grep -c .)" -eq 0 ]; do sleep 30; done
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 5 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/predict_hf.py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
step "RESUME heldout"
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh python scripts/predict_hf.py Qwen/Qwen3-4B-Instruct-2507 \
  data/heldout/heldout_v3.jsonl data/heldout/preds_heldout_v3_run5.jsonl --adapter data/o3dev_tree/runs/run5/checkpoint-81 \
  --max-batch-tokens 2048 2>&1 | tr -d '\0' | grep RESULT >> "$LOG" || { step FAIL_heldout; exit 1; }
step "DONE"
