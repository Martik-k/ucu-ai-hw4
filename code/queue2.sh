#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=".venv-infer/bin/python"
run() { local l="logs/q_$(echo "$*" | tr ' /' '__' | cut -c1-120).log"; echo "== $*"; nice -n 10 $PY infer.py "$@" > "$l" 2>&1; grep -h RESULT "$l" || { echo FAILED; tail -3 "$l"; }; }
sub() { .venv/bin/python -c "
from common import *; r=load_jsonl('outputs/$1.jsonl'); print(write_submission({x['id']:x['pred'] for x in r}, '$2'))"; }
run --model gemma --strategy fs_tool --split test --shots outputs/teacher_tool.jsonl --k 3
.venv/bin/python make_sub.py outputs/test_gemma_fs_tool.jsonl sub02_gemma_fs_tool_greedy
run --model gemma --strategy fs_tool --split val --shots outputs/teacher_tool.jsonl --k 3 --n 8 --temp 0.7
run --model mamay --strategy fs_tool --split val --shots outputs/teacher_tool.jsonl --k 3 --n 8 --temp 0.7
echo "== SFT mamay"
nice -n 10 .venv-train/bin/python train_sft.py --base mamay --data outputs/teacher_tool.jsonl --out outputs/lora_mamay_sft > logs/sft_mamay.log 2>&1 && grep -E "train conversations|loss first|saved" logs/sft_mamay.log || { echo SFT FAILED; tail -20 logs/sft_mamay.log; }
echo QUEUE2 DONE
