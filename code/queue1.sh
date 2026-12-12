#!/usr/bin/env bash
# Queue after the teacher run: first test submission, self-consistency and few-shot on validation.
cd "$(dirname "$0")"
PY=".venv-infer/bin/python"
while pgrep -f "infer.py --model qwen" >/dev/null || [ ! -f outputs/trainfold_qwen_plan_sc2.jsonl ]; do sleep 20; done
.venv/bin/python rescore.py outputs/trainfold_qwen_tool_sc4.jsonl outputs/trainfold_qwen_plan_sc2.jsonl
.venv/bin/python teacher.py tool plan
run() { echo "== $*"; nice -n 10 $PY infer.py "$@" > "logs/q_$(echo "$*" | tr ' /' '__').log" 2>&1; grep -h RESULT "logs/q_$(echo "$*" | tr ' /' '__').log" || echo FAILED; }
run --model gemma --strategy tool --split test
.venv/bin/python -c "
from common import *; r=load_jsonl('outputs/test_gemma_tool.jsonl'); print(write_submission({x['id']:x['pred'] for x in r}, 'sub01_gemma_tool_greedy'))"
run --model gemma --strategy tool --split val --n 8 --temp 0.7
run --model mamay --strategy tool --split val --n 8 --temp 0.7
run --model gemma --strategy fs_tool --split val --shots outputs/teacher_tool.jsonl --k 3
run --model mamay --strategy fs_tool --split val --shots outputs/teacher_tool.jsonl --k 3
echo QUEUE1 DONE
