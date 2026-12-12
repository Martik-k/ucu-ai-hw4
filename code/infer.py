"""Batched inference with vLLM for one model x strategy on the validation split or the test set.

Example:
  python infer.py --model mamay --strategy tool --split val
  python infer.py --model outputs/merged_sft --name sft --strategy tool --split test --n 8 --temp 0.7
Writes outputs/<split>_<name>_<strategy>[_scN].jsonl and prints accuracy (validation).
"""
import argparse
import collections
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from common import MODELS, OUT, SEED, answer_from_tool_output, extract_answer, load_jsonl, load_test, load_train, match_format, save_jsonl
from prompts import build_chat, is_tool


def pick_shots(row, pool, k, rng):
    """k worked examples of the same skill from the training fold (never the problem itself)."""
    cands = [r for r in pool.get(row["skill"], []) if r[0]["id"] != row["id"]]
    rng.shuffle(cands)
    return cands[:k]


def load_shot_pool(path, train_fold):
    """Teacher solutions checked against the gold answer: {skill: [(row, text), ...]}."""
    by_id = {r["id"]: r for r in train_fold.to_dict("records")}
    pool = collections.defaultdict(list)
    seen = set()
    for r in load_jsonl(path):
        if r["id"] in by_id and r["id"] not in seen and r.get("correct"):
            seen.add(r["id"])
            pool[by_id[r["id"]]["skill"]].append((by_id[r["id"]], r["text"]))
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in MODELS or a local path")
    ap.add_argument("--name", default=None)
    ap.add_argument("--strategy", required=True)
    ap.add_argument("--split", choices=["val", "test", "trainfold", "synth"], default="val")
    ap.add_argument("--input", default=None, help="csv with id,skill,skill_title,statement (for --split synth)")
    ap.add_argument("--n", type=int, default=1, help="samples per problem (self-consistency)")
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--k", type=int, default=3, help="few-shot examples")
    ap.add_argument("--shots", default=None, help="jsonl with checked teacher solutions for fs_* strategies")
    ap.add_argument("--quant", default="fp8", help="vLLM quantization (fp8 fits an 8 GB GPU); 'none' for 16-bit")
    ap.add_argument("--gpu-util", type=float, default=0.97)
    ap.add_argument("--max-len", type=int, default=2560)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--kv-dtype", default="auto")
    ap.add_argument("--kv-gb", type=float, default=0.9, help="explicit KV cache size (vLLM 0.35 mis-sizes it on 8 GB)")
    ap.add_argument("--batched-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    name = args.name or args.model
    tr = load_train()
    if args.split == "val":
        df = tr[tr.is_val]
    elif args.split == "trainfold":
        df = tr[~tr.is_val]
    elif args.split == "synth":
        import pandas as pd
        df = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    else:
        df = load_test()
    if args.limit:
        df = df.head(args.limit)
    rows = df.to_dict("records")

    shots = {}
    if args.strategy.startswith("fs_"):
        pool = load_shot_pool(args.shots, tr[~tr.is_val])
        rng = random.Random(SEED)
        shots = {r["id"]: pick_shots(r, pool, args.k, rng) for r in rows}
    chats = [build_chat(r, args.strategy, shots.get(r["id"], ())) for r in rows]

    from vllm import LLM, SamplingParams

    path = MODELS.get(args.model, args.model)
    llm = LLM(
        model=path,
        quantization=None if args.quant == "none" else args.quant,
        dtype="bfloat16",
        max_model_len=args.max_len,
        **({'kv_cache_memory_bytes': int(args.kv_gb * 2**30)} if args.kv_gb else {'gpu_memory_utilization': args.gpu_util}),
        max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.batched_tokens,  # small activation peak: leaves room for KV cache on 8 GB
        limit_mm_per_prompt={"image": 0},
        enable_prefix_caching=True,
        kv_cache_dtype=args.kv_dtype,
        seed=SEED,
    )
    sp = SamplingParams(
        n=args.n, temperature=args.temp, top_p=0.95 if args.temp > 0 else 1.0,
        max_tokens=args.max_tokens, seed=SEED,
    )
    t0 = time.time()
    outs = llm.chat(chats, sp, use_tqdm=True)
    gen_s = time.time() - t0

    texts = [[o.text for o in out.outputs] for out in outs]
    parse = answer_from_tool_output if is_tool(args.strategy) else (lambda t: (extract_answer(t), "text"))
    flat = [t for ts in texts for t in ts]
    with ThreadPoolExecutor(max_workers=8) as ex:
        parsed = list(ex.map(parse, flat))

    res, i = [], 0
    for r, ts in zip(rows, texts):
        ps = parsed[i:i + len(ts)]
        i += len(ts)
        # vote on the value written in the final notation, so that 0.25 and 1/4 count together
        votes = collections.Counter(match_format(p, r["statement"]) for p, _ in ps if p is not None)
        pred = votes.most_common(1)[0][0] if votes else None
        rec = {"id": r["id"], "skill": r["skill"], "pred": pred, "src": ps[0][1],
               "preds": [p for p, _ in ps], "texts": ts}
        if "answer" in r:
            rec["gold"] = r["answer"]
            rec["correct"] = pred == r["answer"]
        res.append(rec)

    suffix = f"_sc{args.n}" if args.n > 1 else ""
    out_path = OUT / f"{args.split}_{os.path.basename(name.rstrip('/'))}_{args.strategy}{suffix}.jsonl"
    save_jsonl(out_path, res)
    n_none = sum(r["pred"] is None for r in res)
    msg = f"{out_path.name}: {len(res)} rows, gen {gen_s:.0f}s, no answer {n_none}"
    if res and "correct" in res[0]:
        acc = sum(r["correct"] for r in res) / len(res)
        msg += f", accuracy {acc:.4f}"
    print("RESULT", msg, flush=True)
    if all(not t.strip() for ts in texts for t in ts):
        raise SystemExit("all outputs are empty: generation is broken")


if __name__ == "__main__":
    main()
