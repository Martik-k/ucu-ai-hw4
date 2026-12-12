"""Validation accuracy of every strategy for both models -> images/strategies.png.

  .venv-infer/bin/python plot_strategies.py   (run analyze.py first: reads results/val_summary.csv)
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import ROOT

STEPS = [  # (label, run suffix)
    ("direct", "direct"),
    ("CoT", "cot"),
    ("plan-and-solve", "plan"),
    ("tool (Python)", "tool"),
    ("tool + SC@8", "tool_sc8"),
    ("tool + 3-shot", "fs_tool"),
    ("tool + 3-shot + SC@8", "fs_tool_sc8"),
    ("SFT · tool", "sft_tool"),
    ("SFT · tool + SC@8", "sft_tool_sc8"),
    ("SFT+synth · tool", "sft_synth_tool"),
    ("SFT+synth · tool + SC@8", "sft_synth_tool_sc8"),
]
MODELS = [("gemma", "Gemma-3-4B-it", "#257de0"), ("mamay", "MamayLM-4B", "#f47230")]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

(ROOT / "images").mkdir(exist_ok=True)
acc = pd.read_csv(ROOT / "results" / "val_summary.csv").set_index("run")["accuracy"]

fig, ax = plt.subplots(figsize=(8, 6.2))
for j, (key, label, color) in enumerate(MODELS):
    for i, (_, suf) in enumerate(STEPS):
        run = f"{key}_{suf}"
        if run not in acc:
            continue
        y = i + (j - 0.5) * 0.36
        v = acc[run] * 100
        ax.plot([60, v], [y, y], color=GRID, lw=1, zorder=1)
        ax.scatter(v, y, s=60, color=color, edgecolor="white", linewidth=2, zorder=3,
                   label=label if i == 0 else None)
        ax.text(v + 0.7, y, f"{v:.1f}", va="center", fontsize=8, color=TEXT)

ax.set_yticks(range(len(STEPS)), [s for s, _ in STEPS], color=TEXT, fontsize=9)
ax.set_xlim(60, 102)
ax.set_xlabel("Точність на валідації, % (306 задач)", color=MUTED)
ax.xaxis.grid(True, color=GRID, lw=0.8)
ax.set_ylim(len(STEPS) - 0.5, -0.6)
ax.set_axisbelow(True)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=MUTED, length=0)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
ax.set_title("Від промптингу до донавчання", loc="left", color=TEXT, fontsize=12, pad=28)
plt.tight_layout()
out = ROOT / "images" / "strategies.png"
plt.savefig(out, dpi=150)
print("saved", out)

# training loss of both fine-tuning runs -> images/sft_loss.png
import json  # noqa: E402

fig, ax = plt.subplots(figsize=(7, 3.6))
for path, label, color in [("outputs/lora_mamay_sft/train_info.json", "SFT (teacher, 2 221 розв'язків)", "#f47230"),
                           ("outputs/lora_mamay_sft_synth/train_info.json", "SFT + synth (3 544)", "#257de0")]:
    info = json.load(open(ROOT / path))
    ls = info["losses"]
    ax.plot([k / (len(ls) - 1) * info["epochs"] for k in range(len(ls))], ls, color=color, lw=2, label=label)
ax.set_xlabel("Епоха", color=MUTED)
ax.set_ylabel("Train loss (лише відповідь)", color=MUTED)
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_ylim(bottom=0)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, fontsize=9)
plt.tight_layout()
plt.savefig(ROOT / "images" / "sft_loss.png", dpi=150)
print("saved", ROOT / "images" / "sft_loss.png")
