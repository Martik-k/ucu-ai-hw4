"""Re-parse saved generations (no new generation) after a fix in the answer extraction.

  python rescore.py outputs/val_mamay_tool.jsonl ...
"""
import collections
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from common import DATA, answer_from_tool_output, extract_answer, load_jsonl, load_test, load_train, match_format, save_jsonl

STATEMENT = {**dict(zip(load_train().id, load_train().statement)), **dict(zip(load_test().id, load_test().statement))}
if (DATA / "synth_problems.csv").exists():
    _s = pd.read_csv(DATA / "synth_problems.csv", dtype=str, keep_default_na=False)
    STATEMENT.update(zip(_s.id, _s.statement))

for path in sys.argv[1:]:
    rows = load_jsonl(path)
    tool = "_tool" in path
    parse = answer_from_tool_output if tool else (lambda t: (extract_answer(t), "text"))
    with ThreadPoolExecutor(8) as ex:
        for r in rows:
            ps = list(ex.map(parse, r["texts"]))
            # vote on the value written in the final notation, so that 0.25 and 1/4 count together
            st = STATEMENT[r["id"]]
            votes = collections.Counter(match_format(p, st) for p, _ in ps if p is not None)
            r["pred"] = votes.most_common(1)[0][0] if votes else None
            r["preds"] = [p for p, _ in ps]
            r["src"] = ps[0][1]
            if "gold" in r:
                r["correct"] = r["pred"] == r["gold"]
    save_jsonl(path, rows)
    acc = sum(r.get("correct", False) for r in rows) / len(rows)
    print(f"{path}: accuracy {acc:.4f}, no answer {sum(r['pred'] is None for r in rows)}")
