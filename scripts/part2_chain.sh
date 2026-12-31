#!/usr/bin/env bash
# Part 2, round 1: train model A (from the original Qwen) and model B (from run 1's DocILE adapter) on the
# same synthetic invoices, then predict the 90 already-studied real invoices. Each keeps the epoch with the
# lowest dev loss. Run from Git Bash. Jobs wait for Ollama, stop if it loads a model, and resume from the
# last finished epoch.
set -u
LOG=logs/part2_chain.log M=Qwen/Qwen3-4B-Instruct-2507 D=data/gen2_sft
wsl() { MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -- bash scripts/wsl_run.sh "$@" 2>&1 | tr -d '\0'; return "${PIPESTATUS[0]}"; }
step() { echo "$1 $(date +%H:%M)" | tee -a "$LOG"; }
busy() { [ "$(ollama ps | tail -n +2 | grep -c .)" -gt 0 ]; }

guarded() {  # run one GPU job; stop it if Ollama loads a model
  while busy; do sleep 20; done
  ( while sleep 15; do busy && { step "GUARD stopped a job"; wsl.exe -d Ubuntu -e pkill -f "scripts/(predict_hf|train_docile).py"; break; }; done ) & local guard=$!
  "$@"; local code=$?
  kill $guard 2>/dev/null; wait $guard 2>/dev/null
  return $code
}

train() {  # NAME, then training options
  local name=$1 run=$D/runs/$1; shift
  for try in $(seq 1 30); do
    [ -f "$run/done" ] && return 0
    local resume=(); ls -d $run/checkpoint-* >/dev/null 2>&1 && resume=(--resume)
    step "START train $name try $try ${resume[*]:-}"
    guarded wsl python scripts/train_docile.py $run --data $D "$@" "${resume[@]}" > logs/train_part2_$name.$try.log
    if grep -q '^RESULT\|RESULT {' logs/train_part2_$name.$try.log; then
      grep -h RESULT logs/train_part2_$name.$try.log | tee -a "$LOG"; touch "$run/done"; return 0
    fi
    grep -hE "Error" logs/train_part2_$name.$try.log | tail -1 | cut -c1-200 | tee -a "$LOG"; sleep 60
  done
  step "FAIL train $name"; return 1
}

predict() {  # NAME ADAPTER: both real sets
  for set in real_pilot real_test; do
    local out=data/$set/preds_both_$1.jsonl want; want=$(wc -l < data/$set/pilot_both.jsonl)
    for try in $(seq 1 20); do
      [ "$(cat $out 2>/dev/null | wc -l)" -ge "$want" ] && break
      guarded wsl python scripts/predict_hf.py $M data/$set/pilot_both.jsonl $out --adapter "$2" --max-batch-tokens 2048 | grep -E "RESULT|Error" | tee -a "$LOG"
    done
    step "PREDICTED $1 $set $(cat $out | wc -l) of $want"
  done
}

best() {  # the checkpoint with the lowest dev loss
  python -c "import json,sys,glob; last=max(glob.glob('$D/runs/$1/checkpoint-*'),key=lambda p:int(p.split('-')[-1])); print(json.load(open(last+'/trainer_state.json'))['best_model_checkpoint'])"
}

predict run1 data/docile/runs/run1/adapter
for name in a1 b1; do
  if [ $name = a1 ]; then train a1 --lr 2e-4 || continue
  else train b1 --init-adapter data/docile/runs/run1/adapter --lr 1e-4 || continue; fi
  step "CHOSEN $name $(best $name)"
  predict $name "$(best $name)"
done
step DONE
