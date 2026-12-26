#!/usr/bin/env bash
# Run 5 scoring: the layout-tree text (data/heldout/heldout_v3.jsonl) through the untuned model,
# run 3 (checkpoint-54) and run 4 (best checkpoint), with no retraining. Waits for Ollama to unload
# before starting, and stops the GPU jobs if Ollama loads a model while they run.
set -u
LOG=logs/run5_heldout.log
M=Qwen/Qwen3-4B-Instruct-2507
IN=data/heldout/heldout_v3.jsonl
RUN4=$1
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
step "WAIT for Ollama to unload"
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
for arm in untuned run3 run4; do
  case $arm in
    untuned) extra="" ;;
    run3) extra="--adapter data/o3dev/runs/run3/checkpoint-54" ;;
    run4) extra="--adapter $RUN4" ;;
  esac
  step "START $arm"
  wsl python scripts/predict_hf.py $M $IN data/heldout/preds_heldout_v3_$arm.jsonl $extra --max-batch-tokens 2048 \
    | grep -E "RESULT|Error" >> "$LOG" || { step "FAIL $arm"; exit 1; }
done
step DONE
