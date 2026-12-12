#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=".venv-infer/bin/python"
run() { local l="logs/q_$(echo "$*" | tr ' /' '__' | cut -c1-120).log"; echo "== $*"; nice -n 10 $PY infer.py "$@" > "$l" 2>&1; grep -h RESULT "$l" || { echo FAILED; tail -3 "$l"; }; }
while ! grep -q "QUEUE2 DONE" logs/queue2.log; do sleep 20; done
M=outputs/lora_mamay_sft_merged
if [ -f $M/config.json ]; then
  run --model $M --name mamay_sft --strategy tool --split val
  run --model $M --name mamay_sft --strategy fs_tool --split val --shots outputs/teacher_tool.jsonl --k 3
  run --model $M --name mamay_sft --strategy tool --split val --n 8 --temp 0.7
fi
run --model gemma --strategy fs_tool --split test --shots outputs/teacher_tool.jsonl --k 3 --n 8 --temp 0.7
.venv/bin/python make_sub.py outputs/test_gemma_fs_tool_sc8.jsonl sub03_gemma_fs_tool_sc8
echo "== synth gen"
nice -n 10 $PY synth.py gen --per-skill 60 > logs/synth_gen.log 2>&1; tail -3 logs/synth_gen.log
run --model qwen --input data/synth_problems.csv --split synth --strategy tool --n 4 --temp 0.7
run --model qwen --input data/synth_problems.csv --split synth --strategy plan --n 2 --temp 0.7
echo QUEUE3 DONE
