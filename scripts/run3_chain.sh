#!/usr/bin/env bash
# Run 3: build 03's dev set in column text, continue run 1's adapter on it, then predict with every
# epoch's checkpoint on the held-aside templates. Run from Git Bash. A guard stops the GPU jobs if
# Ollama loads a model (sharing the 8 GB card crashed the machine before).
set -u
LOG=logs/run3_chain.log
M=Qwen/Qwen3-4B-Instruct-2507
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 3 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile|o3dev_build).py|import o3dev_build" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT

step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
step "START build"
wsl python -c "import sys; sys.path.insert(0,'scripts'); import o3dev_build; o3dev_build.main()" | grep -E '"train"|Error' >> "$LOG" || { step FAIL_build; exit 1; }
step "START train"
wsl python scripts/train_docile.py data/o3dev/runs/run3 --data data/o3dev --init-adapter data/docile/runs/run1/adapter --lr 1e-4 \
  > logs/train_run3.log || { step FAIL_train; exit 1; }
grep RESULT logs/train_run3.log >> "$LOG"
for ck in $(ls -d data/o3dev/runs/run3/checkpoint-* | sort -t- -k2 -n); do
  step "START predict $(basename $ck)"
  wsl python scripts/predict_hf.py $M data/o3dev/dev.jsonl data/o3dev/preds_dev_$(basename $ck).jsonl --adapter $ck --max-batch-tokens 2048 \
    | grep RESULT >> "$LOG" || { step FAIL_predict; exit 1; }
done
step "DONE"
