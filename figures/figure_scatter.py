"""
Poster Figure: Per-puzzle scatter plot — ANN vs SNN cell accuracy.

Shows where the conversion loses accuracy: uniform degradation vs
selective collapse of specific puzzles.

Run:  /Users/etienne/Workspace/cmkl/.venv/bin/python3 figures/figure_scatter.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "eval" / "results_ann_baseline.json") as f:
    ann = json.load(f)
with open(ROOT / "eval" / "results.json") as f:
    snn_p99 = json.load(f)
with open(ROOT / "eval" / "results_h3_1.7.json") as f:
    snn_corr = json.load(f)

# ── Collect per-puzzle accuracy pairs ────────────────────────────────────────

puzzle_ids = sorted(ann["per_puzzle"].keys())

ann_accs  = []
p99_accs  = []
corr_accs = []

for pid in puzzle_ids:
    ann_accs.append(ann["per_puzzle"][pid]["mean_cell_acc"])
    p99_accs.append(snn_p99["per_puzzle"][pid]["mean_cell_acc"])
    corr_accs.append(snn_corr["per_puzzle"][pid]["mean_cell_acc"])

ann_accs  = np.array(ann_accs)
p99_accs  = np.array(p99_accs)
corr_accs = np.array(corr_accs)

# ── Style ────────────────────────────────────────────────────────────────────

BLUE   = "#3a78b5"
GREEN  = "#2ecc71"
ORANGE = "#e8a838"

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        9,
    "axes.linewidth":   0.7,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"wspace": 0.32})


def _add_regression(ax, x, y, color):
    """Add OLS regression line and correlation."""
    mask = np.isfinite(x) & np.isfinite(y)
    m, b = np.polyfit(x[mask], y[mask], 1)
    xs = np.linspace(0, 1, 100)
    ax.plot(xs, m * xs + b, "-", color=color, linewidth=1.2, alpha=0.5, zorder=1)
    r = np.corrcoef(x, y)[0, 1]
    ax.text(0.05, 0.92, f"r = {r:.2f}", transform=ax.transAxes, fontsize=8, color="#555555")


# ── Panel A: ANN vs SNN p99 ─────────────────────────────────────────────────

ax1.scatter(ann_accs, p99_accs, s=20, alpha=0.55, color=ORANGE, edgecolors="none", zorder=2)
ax1.plot([0, 1], [0, 1], "--", color="#cccccc", linewidth=0.8, zorder=0)
_add_regression(ax1, ann_accs, p99_accs, ORANGE)
ax1.set_xlabel("ANN cell accuracy")
ax1.set_ylabel("SNN cell accuracy")
ax1.set_xlim(-0.02, 1.02)
ax1.set_ylim(-0.02, 1.02)
ax1.set_aspect("equal")
ax1.set_title("A  ANN vs SNN (uniform p99)", loc="left", fontsize=10, fontweight="bold")

# ── Panel B: ANN vs SNN corrected ────────────────────────────────────────────

# Show p99 points as faded background for comparison
ax2.scatter(ann_accs, p99_accs, s=12, alpha=0.18, color=ORANGE, edgecolors="none", zorder=1)
ax2.scatter(ann_accs, corr_accs, s=20, alpha=0.55, color=GREEN, edgecolors="none", zorder=2)
ax2.plot([0, 1], [0, 1], "--", color="#cccccc", linewidth=0.8, zorder=0)
_add_regression(ax2, ann_accs, corr_accs, GREEN)
ax2.set_xlabel("ANN cell accuracy")
ax2.set_ylabel("SNN cell accuracy")
ax2.set_xlim(-0.02, 1.02)
ax2.set_ylim(-0.02, 1.02)
ax2.set_aspect("equal")
ax2.set_title("B  ANN vs SNN (corrected)", loc="left", fontsize=10, fontweight="bold")

# Improvement arrows for the 8 puzzles with biggest gains
diffs = corr_accs - p99_accs
top_idx = np.argsort(diffs)[-8:]
for idx in top_idx:
    ax2.annotate(
        "", xy=(ann_accs[idx], corr_accs[idx]),
        xytext=(ann_accs[idx], p99_accs[idx]),
        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.7, alpha=0.5,
                        shrinkA=1, shrinkB=1),
    )

out = Path(__file__).resolve().parent
fig.savefig(out / "figure_scatter.pdf", bbox_inches="tight", dpi=300)
fig.savefig(out / "figure_scatter.png", bbox_inches="tight", dpi=200)
print(f"Saved → {out}/figure_scatter.png")
