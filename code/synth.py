"""Synthetic training problems generated and solved by the open teacher (Qwen3-4B-Instruct-2507).

1) gen:    python synth.py gen --per-skill 60   -> data/synth_problems.csv
           Qwen writes new problems in the style of 5 random training-fold problems of the same skill.
2) label:  python infer.py --model qwen --input data/synth_problems.csv --split synth --strategy tool --n 4 --temp 0.7
           python infer.py --model qwen --input data/synth_problems.csv --split synth --strategy plan --n 2 --temp 0.7
3) filter: python synth.py filter               -> outputs/synth_tool.jsonl
           kept only if all 4 code runs and both written solutions agree on the same answer.
No validation or test problem is used anywhere.
"""
import argparse
import collections
import random
import re

import pandas as pd

from common import DATA, MODELS, OUT, SEED, answer_from_tool_output, load_jsonl, load_test, load_train, save_jsonl

GEN_PROMPT = (
    "Ось приклади шкільних задач з математики для 5 класу на тему «{title}»:\n\n{examples}\n\n"
    "Склади {n} нових задач на цю саму тему й такого самого типу та складності, з іншими числами "
    "(і, де доречно, іншим сюжетом). Кожна задача повинна мати одну числову відповідь. "
    "Пиши українською. Виведи лише задачі, кожну з нового рядка, у форматі «N. текст задачі», без відповідей."
)


def gen(args):
    from vllm import LLM, SamplingParams

    tr = load_train()
    fold = tr[~tr.is_val]
    rng = random.Random(SEED)
    chats, meta = [], []
    for skill, g in fold.groupby("skill"):
        title = g.skill_title.iloc[0]
        for _ in range(args.per_skill // args.batch):
            ex = g.sample(min(5, len(g)), random_state=rng.randrange(10**9)).statement
            prompt = GEN_PROMPT.format(title=title, examples="\n".join(f"- {s}" for s in ex), n=args.batch)
            chats.append([{"role": "user", "content": prompt}])
            meta.append((skill, title))
    llm = LLM(model=MODELS["qwen"], quantization="fp8", dtype="bfloat16", max_model_len=3072,
              kv_cache_memory_bytes=int(0.9 * 2**30), max_num_seqs=32, max_num_batched_tokens=512, seed=SEED)
    outs = llm.chat(chats, SamplingParams(temperature=1.0, top_p=0.95, max_tokens=1500, seed=SEED))
    known = set(tr.statement.str.strip())
    rows, seen = [], set()
    for (skill, title), o in zip(meta, outs):
        for line in o.outputs[0].text.splitlines():
            m = re.match(r"\s*\d+[.)]\s*(.+)", line)
            if not m:
                continue
            st = m.group(1).strip().strip("*").strip()
            if len(st) < 8 or st in known or st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"s{len(rows):06d}", "skill": skill, "skill_title": title, "statement": st})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "synth_problems.csv", index=False)
    print(f"{len(df)} synthetic problems; per skill:\n{df.skill.value_counts().describe()}")


def filt(args):
    tool = {r["id"]: r for r in load_jsonl(sorted(OUT.glob("synth_qwen_tool_sc*.jsonl"))[-1])}
    cot = {r["id"]: r for r in load_jsonl(sorted(OUT.glob("synth_qwen_plan_sc*.jsonl"))[-1])}
    probs = pd.read_csv(DATA / "synth_problems.csv", dtype=str, keep_default_na=False).set_index("id")
    # drop problems whose text coincides with a validation or test statement (no leakage)
    norm = lambda x: re.sub(r"\W+", " ", str(x).lower()).strip()
    tr = load_train()
    held_out = {norm(x) for x in pd.concat([tr[tr.is_val].statement, load_test().statement])}
    rows, per_skill, n_overlap, seen = [], collections.Counter(), 0, set()
    for i, t in tool.items():
        st = norm(probs.loc[i].statement)
        if st in held_out:
            n_overlap += 1
            continue
        if st in seen:
            continue
        seen.add(st)
        preds = t["preds"] + cot.get(i, {}).get("preds", [None])
        if None in preds or len(set(preds)) != 1:
            continue
        ans = preds[0]
        texts = [x for x in t["texts"] if answer_from_tool_output(x) == (ans, "code")]
        if not texts:
            continue
        p = probs.loc[i]
        rows.append({"id": i, "skill": p.skill, "skill_title": p.skill_title, "statement": p.statement,
                     "answer": ans, "text": texts[0].strip()})
        per_skill[p.skill] += 1
    save_jsonl(OUT / "synth_tool.jsonl", rows)
    print(f"dropped {n_overlap} problems identical to val/test statements")
    print(f"kept {len(rows)}/{len(tool)} synthetic problems; min/max per skill "
          f"{min(per_skill.values())}/{max(per_skill.values())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "filter"])
    ap.add_argument("--per-skill", type=int, default=60)
    ap.add_argument("--batch", type=int, default=10)
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else filt(a)
