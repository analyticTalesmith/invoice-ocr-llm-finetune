#!/usr/bin/env bash
# Run 3 final scoring: the chosen checkpoint (best dev loss, checkpoint-54; every epoch scored 102/102
# on the held-aside templates, so dev loss breaks the tie) on the 318 held-out invoices in column text,
# plus run 1 on the held-aside templates for comparison. Same Ollama guard as run3_chain.sh.
set -u
LOG=logs/run3_chain.log
M=Qwen/Qwen3-4B-Instruct-2507
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 3 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/predict_hf.py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
step "START heldout run3"
wsl python scripts/predict_hf.py $M data/heldout/heldout_v2.jsonl data/heldout/preds_heldout_run3.jsonl \
  --adapter data/o3dev/runs/run3/checkpoint-54 --max-batch-tokens 2048 | grep -E "RESULT|Error" >> "$LOG" || { step FAIL_heldout; exit 1; }
step "START o3dev run1"
wsl python scripts/predict_hf.py $M data/o3dev/dev.jsonl data/o3dev/preds_dev_run1.jsonl \
  --adapter data/docile/runs/run1/adapter --max-batch-tokens 2048 | grep -E "RESULT|Error" >> "$LOG" || { step FAIL_o3dev_run1; exit 1; }
step DONE_heldout
