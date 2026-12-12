"""Turn sampled teacher (Qwen3-4B-Instruct-2507) outputs on the training fold into checked solutions.

Input: outputs/trainfold_qwen_<strategy>_scN.jsonl written by infer.py.
Output: outputs/teacher_<strategy>.jsonl, one row per distinct correct solution:
        {id, skill, text, correct: true}
Only solutions whose executed/parsed answer equals the gold answer are kept.

  python teacher.py tool cot
"""
import sys

from common import OUT, answer_from_tool_output, extract_answer, load_jsonl, save_jsonl


def main(strategies):
    for strat in strategies:
        src = sorted(OUT.glob(f"trainfold_qwen_{strat}_sc*.jsonl"))[-1]
        rows, n_prob, n_ok = [], 0, 0
        for r in load_jsonl(src):
            n_prob += 1
            seen, any_ok = set(), False
            for text, pred in zip(r["texts"], r["preds"]):
                if pred != r["gold"]:
                    continue
                key = " ".join(text.split())
                if key in seen:
                    continue
                if strat == "tool":  # keep only solutions where the code itself produced the answer
                    if answer_from_tool_output(text) != (r["gold"], "code"):
                        continue
                elif extract_answer(text) != r["gold"]:
                    continue
                seen.add(key)
                any_ok = True
                rows.append({"id": r["id"], "skill": r["skill"], "text": text.strip(), "correct": True})
            n_ok += any_ok
        out = OUT / f"teacher_{strat}.jsonl"
        save_jsonl(out, rows)
        print(f"{src.name}: {n_ok}/{n_prob} problems with >=1 checked solution, {len(rows)} solutions -> {out.name}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["tool"])
