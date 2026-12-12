---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language:
- uk
license: gemma
tags:
- lora
- math
- tool-use
- ukrainian
- unsloth
---

# MamayLM-4B · Ukrainian grade-5 math (tool use) — LoRA

LoRA adapter for [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0)
that solves Ukrainian grade-5 math word problems by writing a short explanation and one Python block;
the block stores the result in `answer`, and the caller executes it.

Made for the UCU AI course HW4 (Kaggle: *ukrainian-school-math-slm-hw4-ucu-ai-2026*).

## Results (held-out validation, 306 problems, 29 skills)

| Setting | Accuracy |
|---|---|
| MamayLM-4B, tool prompt, greedy (base) | 87.6 % |
| MamayLM-4B, tool prompt + 3-shot, greedy (base) | 97.4 % |
| **this adapter**, tool prompt, greedy | 97.4 % |
| **this adapter**, tool prompt, 8 samples T=0.7 + majority vote | **99.3 %** |

## Training data

* 1,220 training-fold problems of the competition `train.csv` (306 validation problems were held out; no test data).
* Solutions written by **Qwen3-4B-Instruct-2507** (4 samples per problem, T=0.7) in the same tool format;
  a solution was kept only if its executed code returned the gold answer → 2,221 solutions for 1,147 problems (≤ 2 per problem).
* Loss on the completion only.

## Synthetic-data experiment (not used in this adapter)

A second adapter was trained on the same data plus 1,323 synthetic problems: Qwen3-4B-Instruct-2507 wrote new problems
from 5 random training-fold examples of the same skill (60 per skill), and a problem was kept only if 4 sampled Python
solutions and 2 written solutions all gave the same answer; 33 problems identical to a validation/test statement were removed.
It reached 93.5 % (greedy) / 98.0 % (SC@8) on validation, below this adapter: the synthetic F-MIXED problems were
dominated by one question type, which biased the model. This adapter (teacher solutions only) is the final one.

## Training

Unsloth QLoRA (4-bit base, bf16), LoRA r=16, α=16 on the language-model layers, 2 epochs, lr 2e-4 cosine,
batch 8 × grad-acc 2, AdamW 8-bit, max length 1024; one RTX 4070 Laptop (8 GB), ~22 min. Train loss 0.89 → 0.19.

## Usage

The prompt is the chat template with a single user turn: the system instructions of the `tool` strategy followed by
`Тема: <skill title>\nЗадача: <statement>`; see `prompts.py` (`SYS_TOOL`) in the code repository.
Execute the last ```python block and read `answer`.

## Limitations

Trained only on grade-5 problem types of this dataset; the model expects a Python executor and does not compute
reliably without it. Remaining errors are mostly reading errors (asking for the fractional vs. integer part of a mixed number).
