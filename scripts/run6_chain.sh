#!/usr/bin/env bash
# Run 6: run 5's recipe without run 4's five held-out vendors (scripts/run6_build.py). Keeps the epoch
# with the lowest dev loss (the trainer's best checkpoint), then predicts the 115 vendor-disjoint
# held-out invoices in tree text. Per-epoch dev predictions are skipped: on run 5 every epoch got all
# dev invoices right. Run from Git Bash. A guard stops the GPU jobs if Ollama loads a model.
set -u
LOG=logs/run6_chain.log
M=Qwen/Qwen3-4B-Instruct-2507
D=data/o3dev_tree_vd R=data/o3dev_tree_vd/runs/run6
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
until [ "$(ollama ps | tail -n +2 | grep -c .)" -eq 0 ]; do sleep 30; done
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 6 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile).py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

if [ ! -f "$R/done" ]; then
  step "START train"
  wsl python scripts/train_docile.py $R --data $D --init-adapter data/docile/runs/run1/adapter --lr 1e-4 \
    > logs/train_run6.log || { step FAIL_train; exit 1; }
  grep RESULT logs/train_run6.log >> "$LOG"
  touch "$R/done"
fi
last=$(ls -d $R/checkpoint-* | sort -t- -k2 -n | tail -1)
best=$(python -c "import json; print(json.load(open('$last/trainer_state.json'))['best_model_checkpoint'])")
step "CHOSEN $(basename $best) (lowest dev loss)"
step "START heldout_vd"
wsl python scripts/predict_hf.py $M data/heldout/heldout_v3_vd.jsonl data/heldout/preds_heldout_v3_run6.jsonl --adapter $best --max-batch-tokens 2048 \
  | grep RESULT >> "$LOG" || { step FAIL_heldout; exit 1; }
step "DONE"
