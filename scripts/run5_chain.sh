#!/usr/bin/env bash
# Run 5: continue run 1's adapter on 03's dev invoices in layout-tree text with wrapped names
# (scripts/o3dev_tree_build.py), score every epoch on the held-aside dev templates, keep the epoch with
# the lowest dev loss (the trainer's best checkpoint, the rule run 3 used), then predict the held-out
# templates with it.
# Run from Git Bash. A guard stops the GPU jobs if Ollama loads a model.
set -u
LOG=logs/run5_chain.log
M=Qwen/Qwen3-4B-Instruct-2507
D=data/o3dev_tree R=data/o3dev_tree/runs/run5
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
until [ "$(ollama ps | tail -n +2 | grep -c .)" -eq 0 ]; do sleep 30; done
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 5 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile).py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

step "START train"
wsl python scripts/train_docile.py $R --data $D --init-adapter data/docile/runs/run1/adapter --lr 1e-4 \
  > logs/train_run5.log || { step FAIL_train; exit 1; }
grep RESULT logs/train_run5.log >> "$LOG"
for ck in $(ls -d $R/checkpoint-* | sort -t- -k2 -n); do
  name=$(basename $ck)
  step "START dev $name"
  wsl python scripts/predict_hf.py $M $D/dev.jsonl $D/preds_dev_$name.jsonl --adapter $ck --max-batch-tokens 2048 \
    | grep RESULT >> "$LOG" || { step FAIL_dev; exit 1; }
  score=$(uv run --no-sync python scripts/score.py $D/dev_gold.jsonl $D/preds_dev_$name.jsonl 2>/dev/null \
    | python -c "import json,sys; print(json.load(sys.stdin)['exact_match'])")
  step "DEV $name exact_match=$score"
done
last=$(ls -d $R/checkpoint-* | sort -t- -k2 -n | tail -1)
best=$(python -c "import json; print(json.load(open('$last/trainer_state.json'))['best_model_checkpoint'])")
step "CHOSEN $(basename $best) (lowest dev loss)"
step "START heldout"
wsl python scripts/predict_hf.py $M data/heldout/heldout_v3.jsonl data/heldout/preds_heldout_v3_run5.jsonl --adapter $best --max-batch-tokens 2048 \
  | grep RESULT >> "$LOG" || { step FAIL_heldout; exit 1; }
step "DONE"
