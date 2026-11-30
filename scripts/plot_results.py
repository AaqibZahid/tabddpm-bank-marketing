"""Export actual experimental results to a standalone research figure."""
import json
import os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

summary = json.loads((root / "results/summaries/research.json").read_text(encoding="utf-8"))
methods = ["Real only", "Random oversampling", "CTGAN", "TabDDPM"]
colors = ["#707070", "#a0a0a0", "#a08466", "#25374a"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, metric, title in zip(axes, ["pr_auc", "f1"], ["Average precision (PR-AUC)", "Positive-class F1"]):
    for i, ratio in enumerate([.5, 1.]):
        means, errors = [], []
        for method in methods:
            values = [r[metric] for r in summary["experiments"] if r["method"] == method and (method == "Real only" or r["ratio"] == ratio)]
            means.append(np.mean(values))
            errors.append(np.std(values, ddof=1) if len(values) > 1 else 0)
        positions = np.arange(len(methods)) + (i - .5) * .35
        ax.bar(positions, means, width=.33, yerr=errors, capsize=3, color=colors, alpha=1 if i else .45, label=f"{int(ratio*100)}% augmentation")
    ax.set_xticks(np.arange(len(methods)), ["Real only", "Random\noversampling", "CTGAN", "TabDDPM"])
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("TermDiff · held-out Bank Marketing utility", fontweight="bold")
fig.supxlabel("Mean ± sample SD across three generation/oversampling seeds; one generator training seed. Real-only shown once per ratio for reference.", fontsize=8)
output = root / "results/summaries/utility.png"
fig.savefig(output, dpi=180)
fig.savefig(output.with_suffix(".pdf"))
print(output)
