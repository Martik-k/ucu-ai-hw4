"""LoRA SFT (Unsloth QLoRA, bf16 on an 8 GB RTX 4070) of MamayLM / Gemma-3-4B on checked teacher solutions.

The prompt is exactly the zero-shot `tool` prompt used at inference, the target is a Qwen3 solution
whose code was executed and gave the gold answer. Validation problems are never used.

  python train_sft.py --base mamay --data outputs/teacher_tool.jsonl --out outputs/lora_sft
  python train_sft.py ... --extra outputs/synth_tool.jsonl   # add synthetic problems
Then merges the adapter into 16-bit weights at <out>_merged for vLLM.
"""
import argparse
import json
import math
import os
import random

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("UNSLOTH_RETURN_LOGITS", "0")

import unsloth  # noqa: F401  (must be imported before transformers)
import torch
from datasets import Dataset
from unsloth import FastModel
from trl import SFTConfig, SFTTrainer

from common import MODELS, SEED, load_jsonl, load_train
from prompts import build_chat


def to_example(row, solution, strategy):
    return {"msgs": build_chat(row, strategy), "completion": solution.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mamay")
    ap.add_argument("--data", nargs="+", required=True, help="teacher jsonl files (train-fold ids)")
    ap.add_argument("--strategy", default="tool")
    ap.add_argument("--extra", nargs="*", default=[], help="synthetic jsonl with statement/skill_title/text")
    ap.add_argument("--max-per-problem", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad-acc", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()

    random.seed(SEED)
    tr = load_train()
    fold = {r["id"]: r for r in tr[~tr.is_val].to_dict("records")}
    per_id, convs = {}, []
    for path in args.data:
        for r in load_jsonl(path):
            if r["id"] not in fold:  # guards against any validation leakage
                continue
            if per_id.get(r["id"], 0) >= args.max_per_problem:
                continue
            per_id[r["id"]] = per_id.get(r["id"], 0) + 1
            convs.append(to_example(fold[r["id"]], r["text"], args.strategy))
    n_real = len(convs)
    for path in args.extra:
        for r in load_jsonl(path):
            convs.append(to_example(r, r["text"], args.strategy))
    random.shuffle(convs)
    print(f"train conversations: {len(convs)} ({n_real} from {len(per_id)} train-fold problems, "
          f"{len(convs) - n_real} synthetic)", flush=True)

    model, tok = FastModel.from_pretrained(
        MODELS.get(args.base, args.base), max_seq_length=args.max_len, load_in_4bit=True,
        dtype=torch.bfloat16, full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model, finetune_vision_layers=False, finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        r=args.r, lora_alpha=args.r, lora_dropout=0.0, bias="none", random_state=SEED,
    )
    tk = getattr(tok, "tokenizer", tok)  # Gemma 3 comes with a multimodal processor
    bos = tk.bos_token or ""
    prompts = [tk.apply_chat_template(c["msgs"], tokenize=False, add_generation_prompt=True) for c in convs]
    prompts = [p[len(bos):] if p.startswith(bos) else p for p in prompts]  # the tokenizer adds BOS itself
    ds = Dataset.from_dict({"prompt": prompts, "completion": [c["completion"] + "<end_of_turn>\n" for c in convs]})
    print("example:\n" + ds[0]["prompt"] + ds[0]["completion"], flush=True)
    steps = math.ceil(len(ds) / (args.bs * args.grad_acc) * args.epochs)
    trainer = SFTTrainer(
        model=model, processing_class=tk, train_dataset=ds,
        args=SFTConfig(
            per_device_train_batch_size=args.bs, completion_only_loss=True,
            gradient_accumulation_steps=args.grad_acc, num_train_epochs=args.epochs,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=max(5, steps // 20),
            logging_steps=5, optim="adamw_8bit", weight_decay=0.01, seed=SEED,
            bf16=True, fp16=False, max_length=args.max_len, output_dir=args.out + "_ckpt",
            save_strategy="no", report_to="none", dataset_num_proc=4,
        ),
    )
    stats = trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    if not losses or not all(math.isfinite(x) for x in losses):
        raise SystemExit(f"non-finite training loss: {losses[-5:]}")
    print("train loss first/last:", losses[0], losses[-1], "runtime s:", stats.metrics["train_runtime"], flush=True)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_info.json"), "w") as f:
        json.dump({**vars(args), "n_conversations": len(convs), "n_real": n_real,
                   "losses": losses, "runtime_s": stats.metrics["train_runtime"]}, f, indent=1)
    model.save_pretrained_merged(args.out + "_merged", tok, save_method="merged_16bit")
    print("saved", args.out, "and", args.out + "_merged", flush=True)


if __name__ == "__main__":
    main()
