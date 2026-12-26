#!/usr/bin/env bash
# Run 4 (vendor-disjoint): continue run 1's adapter on data/o3dev_vd (no invoice mentions the five
# held-out vendors), keep the best-dev-loss checkpoint, predict all 318 held-out invoices in column
# text. Scoring uses only the held-out vendors' invoices. Same Ollama guard as run3_chain.sh.
set -u
LOG=logs/run4_chain.log
M=Qwen/Qwen3-4B-Instruct-2507
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
guard() {
  while sleep 20; do
    if [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; then
      echo "GUARD: Ollama loaded a model at $(date +%H:%M); stopping run 4 jobs" | tee -a "$LOG"
      wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile).py" || echo "GUARD: pkill failed ($?)" | tee -a "$LOG"
      return
    fi
  done
}
guard & GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
step "START train"
wsl python scripts/train_docile.py data/o3dev_vd/runs/run4 --data data/o3dev_vd --init-adapter data/docile/runs/run1/adapter --lr 1e-4 \
  > logs/train_run4.log || { step FAIL_train; exit 1; }
grep RESULT logs/train_run4.log >> "$LOG"
LAST=$(ls -d data/o3dev_vd/runs/run4/checkpoint-* | sort -t- -k2 -n | tail -1)
BEST=$(python -c "import json,sys; print(json.load(open(sys.argv[1]+'/trainer_state.json'))['best_model_checkpoint'])" "$LAST")
step "BEST $BEST"
step "START heldout run4"
wsl python scripts/predict_hf.py $M data/heldout/heldout_v2.jsonl data/heldout/preds_heldout_run4.jsonl \
  --adapter "$BEST" --max-batch-tokens 2048 | grep -E "RESULT|Error" >> "$LOG" || { step FAIL_heldout; exit 1; }
step DONE
