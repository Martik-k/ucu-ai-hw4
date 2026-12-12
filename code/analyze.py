"""Summaries of all validation runs: accuracy table, per-skill accuracy, error types, typical-error matches.

  python analyze.py            # prints tables, writes results/*.csv and images/per_skill.png
"""
import json
import re
from pathlib import Path

import pandas as pd

from common import OUT, ROOT, load_jsonl, load_train

RES = ROOT / "results"
IMG = ROOT / "images"
RES.mkdir(exist_ok=True)
IMG.mkdir(exist_ok=True)


def run_name(p: Path):
    return p.stem.removeprefix("val_")


def error_type(r, typical):
    if r["correct"]:
        return "correct"
    if r["pred"] is None:
        return "no answer"
    if r["pred"] in typical.get(r["id"], ()):
        return "typical misconception"
    try:
        g, p = (float(eval(x)) for x in (r["gold"], r["pred"]))  # numeric strings only
        if abs(g - p) < 1e-9:
            return "format"
    except Exception:
        pass
    return "other wrong"


def main():
    tr = load_train()
    typical = {
        r.id: {e["value"] for e in json.loads(r.typical_errors or "[]")} for r in tr.itertuples()
    }
    runs = {run_name(p): load_jsonl(p) for p in sorted(OUT.glob("val_*.jsonl"))}
    if not runs:
        print("no validation runs yet")
        return
    summary, per_skill = [], {}
    for name, rows in runs.items():
        df = pd.DataFrame(rows)
        df["etype"] = [error_type(r, typical) for r in rows]
        et = df.etype.value_counts()
        summary.append({
            "run": name, "n": len(df), "accuracy": df.correct.mean(),
            "no_answer": et.get("no answer", 0), "typical_misconception": et.get("typical misconception", 0),
            "format": et.get("format", 0), "other_wrong": et.get("other wrong", 0),
        })
        per_skill[name] = df.groupby("skill").correct.mean()
    summ = pd.DataFrame(summary).sort_values("accuracy", ascending=False)
    ps = pd.DataFrame(per_skill)
    summ.to_csv(RES / "val_summary.csv", index=False)
    ps.to_csv(RES / "val_per_skill.csv")
    pd.set_option("display.width", 200)
    print(summ.to_string(index=False, float_format="%.3f"))
    best = summ.run.tolist()[:4]
    print("\nPer-skill accuracy, best runs:")
    print(ps[best].sort_values(best[0]).to_string(float_format="%.2f"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sel = ps[best].sort_values(best[0])
        ax = sel.plot.barh(figsize=(7, 9), width=0.8)
        ax.set_xlabel("validation accuracy")
        ax.set_xlim(0, 1)
        ax.legend(loc="lower right", fontsize=8)
        plt.tight_layout()
        plt.savefig(IMG / "per_skill.png", dpi=130)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
