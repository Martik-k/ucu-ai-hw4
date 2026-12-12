"""Write a Kaggle submission from a test-set output of infer.py.

  python make_sub.py outputs/test_gemma_fs_tool.jsonl sub02_gemma_fs_tool
"""
import sys

from common import load_jsonl, write_submission

rows = load_jsonl(sys.argv[1])
assert len(rows) == 3561, len(rows)
path = write_submission({r["id"]: r["pred"] for r in rows}, sys.argv[2])
print(path, "| no answer (written as 0):", sum(r["pred"] is None for r in rows))
