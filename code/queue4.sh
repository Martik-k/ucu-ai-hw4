#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=".venv-infer/bin/python"
run() { local l="logs/q_$(echo "$*" | tr ' /' '__' | cut -c1-120).log"; echo "== $*"; nice -n 10 $PY infer.py "$@" > "$l" 2>&1; grep -h RESULT "$l" || { echo FAILED; tail -3 "$l"; }; }
while ! grep -q "QUEUE3 DONE" logs/queue3.log; do sleep 20; done
run --model outputs/lora_mamay_sft_merged --name mamay_sft --strategy tool --split test --n 8 --temp 0.7
.venv/bin/python make_sub.py outputs/test_mamay_sft_tool_sc8.jsonl sub04_mamay_sft_tool_sc8
.venv/bin/python synth.py filter
echo "== SFT2 mamay + synth"
nice -n 10 .venv-train/bin/python train_sft.py --base mamay --data outputs/teacher_tool.jsonl --extra outputs/synth_tool.jsonl --out outputs/lora_mamay_sft_synth > logs/sft_mamay_synth.log 2>&1 && grep -E "train conversations|loss first|saved" logs/sft_mamay_synth.log || { echo SFT2 FAILED; tail -20 logs/sft_mamay_synth.log; }
M=outputs/lora_mamay_sft_synth_merged
if [ -f $M/config.json ]; then
  run --model $M --name mamay_sft_synth --strategy tool --split val
  run --model $M --name mamay_sft_synth --strategy tool --split val --n 8 --temp 0.7
fi
echo QUEUE4 DONE
