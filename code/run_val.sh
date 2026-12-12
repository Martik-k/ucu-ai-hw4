#!/usr/bin/env bash
# Zero-shot prompting strategies for both models on the fixed validation split.
# Skips runs whose output already exists, so it can be re-run after a crash.
set -u
cd "$(dirname "$0")"
PY=.venv-infer/bin/python
mkdir -p logs
for model in ${MODELS:-mamay gemma}; do
  for strat in ${STRATS:-direct cot plan tool}; do
    out=outputs/val_${model}_${strat}.jsonl
    [ -f "$out" ] && { echo "skip $out"; continue; }
    echo "== $model $strat"
    nice -n 10 $PY infer.py --model "$model" --strategy "$strat" --split val \
      > "logs/val_${model}_${strat}.log" 2>&1 || { echo "FAILED $model $strat"; tail -5 "logs/val_${model}_${strat}.log"; }
    grep RESULT "logs/val_${model}_${strat}.log"
  done
done
