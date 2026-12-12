# HW4 · Ukrainian grade-5 math with Gemma-3-4B / MamayLM-4B

Kaggle: https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026 · metric: accuracy

Fine-tuned model (LoRA adapter + model card): https://huggingface.co/Marta-Kosiv/MamayLM-4B-uk-math-tool-lora

Run every command from this `code/` folder; put the competition files into `code/data/` (see *How to reproduce*).

## Files

| File | What it does |
|---|---|
| `common.py` | paths, fixed validation split, answer normalisation (`canonical`, `match_format`), sandboxed Python runner for tool use |
| `prompts.py` | prompting strategies: `direct`, `cot`, `plan`, `tool` (+ few-shot `fs_*`) |
| `infer.py` | batched vLLM inference for a model × strategy on val / test / train fold, optional self-consistency (`--n`, `--temp`) |
| `teacher.py` | keeps only teacher (Qwen3-4B-Instruct-2507) solutions whose executed answer equals the gold answer |
| `train_sft.py` | LoRA SFT (Unsloth QLoRA, bf16) of MamayLM on checked teacher solutions; merges the adapter |
| `synth.py` | synthetic problems written by Qwen3 from training-fold examples, labelled by agreement of 6 Qwen3 solutions |
| `rescore.py` | re-parses saved generations after a fix in answer extraction (no new generation) |
| `analyze.py` | accuracy table, per-skill accuracy, error types → `results/`, `images/per_skill.png` |
| `plot_strategies.py` | `images/strategies.png` (all strategies, both models), `images/sft_loss.png` |
| `make_sub.py` | test outputs → `submissions/*.csv` in sample-submission order |
| `run_val.sh`, `queue*.sh` | the exact order in which the runs were executed |
| `outputs/` | every generation (`val_*`, `test_*`, `trainfold_*`, `synth_*` jsonl), teacher data, LoRA adapters |

## Fixed split

20 % of every skill (`groupby(skill).sample(frac=0.2, random_state=42)`) → 306 validation problems, 1,220 training-fold problems.
All prompting / fine-tuning comparisons use these 306 problems. Few-shot examples and SFT data come only from the training fold.

## Data and rules

* Test answers are produced only by Gemma-3-4B-it (`unsloth/gemma-3-4b-it`, an ungated byte-identical mirror of `google/gemma-3-4b-it`) or MamayLM-4B (base or fine-tuned).
* Qwen3-4B-Instruct-2507 is used only as a teacher: it writes solutions for training-fold problems and synthetic problems. Its solutions are kept only if the executed code returns the gold answer (or, for synthetic problems, if 6 independent solutions agree).
* Tool use: the model writes Python, the sandbox executes it (`common.run_code`, separate process, 5 s CPU, 1 GB). The sandbox accepts floats in `Fraction`/`Decimal` by their decimal text; every arithmetic step is written by the model.
* `match_format` only chooses the notation of a non-integer value computed by the model (decimal if the problem itself contains a decimal number, else `a/b`); it agrees with the format of all 1,526 training answers.

## How to reproduce

```bash
# environments (Python 3.12 managed by uv: vLLM/Triton need Python headers)
uv venv .venv-infer --python 3.12 --python-preference only-managed && uv pip install --python .venv-infer/bin/python vllm pandas matplotlib
uv venv .venv-train --python 3.12 --python-preference only-managed && uv pip install --python .venv-train/bin/python unsloth pandas
uv venv .venv && uv pip install --python .venv/bin/python kaggle pandas matplotlib

# data
kaggle competitions download ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data && unzip data/*.zip -d data

# 1. prompting strategies, both models, validation
./run_val.sh                                   # direct / cot / plan / tool
# 2. teacher solutions on the training fold, checked against gold answers
.venv-infer/bin/python infer.py --model qwen --strategy tool --split trainfold --n 4 --temp 0.7
.venv-infer/bin/python infer.py --model qwen --strategy plan --split trainfold --n 2 --temp 0.7
.venv/bin/python teacher.py tool plan
# 3. few-shot tool use + self-consistency, fine-tuning, synthetic data, test predictions: see queue1.sh … queue4.sh
# 4. tables and figures
.venv-infer/bin/python analyze.py && .venv-infer/bin/python plot_strategies.py
```

Hardware: laptop RTX 4070 (8 GB), 28 CPU threads, 31 GB RAM. vLLM runs the models with FP8 weights
(`--quant fp8`, bf16 activations) and an explicit 0.9 GiB KV cache (`--kv-gb`), because vLLM 0.35 mis-sizes the cache on 8 GB.

## Results (validation, 306 problems)

| Model | Strategy | Accuracy |
|---|---|---|
| Gemma-3-4B-it | direct / CoT / plan-and-solve | 68.6 / 74.5 / 88.2 |
| MamayLM-4B | direct / CoT / plan-and-solve | 72.2 / 73.9 / 81.4 |
| Gemma-3-4B-it | tool (Python) / + SC@8 | 89.9 / 94.1 |
| MamayLM-4B | tool (Python) / + SC@8 | 87.6 / 94.4 |
| Gemma-3-4B-it | tool + 3-shot / + SC@8 | 97.7 / 98.7 |
| MamayLM-4B | tool + 3-shot / + SC@8 | 97.4 / 98.4 |
| MamayLM-4B + LoRA SFT | tool / + SC@8 | 97.4 / **99.3** |
| MamayLM-4B + LoRA SFT + synth | tool / + SC@8 | 93.5 / 98.0 |

Full table with error types: `results/val_summary.csv`; per skill: `results/val_per_skill.csv`.
SC@8 = 8 samples at T=0.7, majority vote over the executed answers.

Observations for the error analysis:

* Moving arithmetic into Python removes most errors; the remaining ones are reading errors (wrong quantity asked, units t→ц in U-MASS, rounding place in N-ROUND).
* SFT on the synthetic set is worse than SFT on teacher solutions alone: in the synthetic F-MIXED problems the variant "виділи цілу частину" dominates, so the model learns to answer the integer part also when the fractional part is asked (5 of 6 errors of SFT+synth SC@8 are F-MIXED). 33 synthetic problems identical to a validation/test statement were removed before training.

## Test submissions (`submissions/`)

| File | Model · strategy | Val |
|---|---|---|
| `sub04_mamay_sft_tool_sc8.csv` | MamayLM-4B + LoRA SFT · tool · SC@8 | 99.3 |
| `sub03_gemma_fs_tool_sc8.csv` | Gemma-3-4B-it · tool + 3-shot · SC@8 | 98.7 |
| `sub02_gemma_fs_tool_greedy.csv` | Gemma-3-4B-it · tool + 3-shot · greedy | 97.7 |
| `sub01_gemma_tool_greedy.csv` | Gemma-3-4B-it · tool zero-shot · greedy | 89.9 |
