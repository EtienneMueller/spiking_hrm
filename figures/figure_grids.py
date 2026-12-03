"""
Poster Figure: ARC grid examples — ground truth vs SNN prediction.

Shows three puzzles: one where SHRM does well, one with large correction
improvement, and one where it fails.

Run:  /Users/etienne/Workspace/cmkl/.venv/bin/python3 figures/figure_grids.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "eval" / "results.json") as f:
    snn_p99 = json.load(f)
with open(ROOT / "eval" / "results_h3_1.7.json") as f:
    snn_corr = json.load(f)

# ── ARC color palette (standard 10 colors) ──────────────────────────────────

ARC_COLORS = [
    "#000000",  # 0: black
    "#0074D9",  # 1: blue
    "#FF4136",  # 2: red
    "#2ECC40",  # 3: green
    "#FFDC00",  # 4: yellow
    "#AAAAAA",  # 5: grey
    "#F012BE",  # 6: magenta
    "#FF851B",  # 7: orange
    "#7FDBFF",  # 8: azure
    "#870C25",  # 9: maroon
]
arc_cmap = ListedColormap(ARC_COLORS)

# ── Select puzzles ───────────────────────────────────────────────────────────

CASES = [
    {
        "pid": "35ab12c3",
        "label": "Good (+22 pp from correction)",
    },
    {
        "pid": "d35bdbdc",
        "label": "Moderate",
    },
    {
        "pid": "89565ca0",
        "label": "Failed (0% cell acc)",
    },
]


def draw_grid(ax, grid, title=None, highlight_errors=None):
    grid = np.array(grid)
    nrow, ncol = grid.shape
    ax.imshow(grid, cmap=arc_cmap, vmin=0, vmax=9, aspect="equal",
              interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="#444444", linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    if highlight_errors is not None:
        for r in range(nrow):
            for c in range(ncol):
                if highlight_errors[r, c]:
                    ax.add_patch(Rectangle(
                        (c - 0.5, r - 0.5), 1, 1,
                        linewidth=1.5, edgecolor="#FF4136", facecolor="none",
                    ))
    if title:
        ax.set_title(title, fontsize=8, pad=4)


# ── Figure ───────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family":  "sans-serif",
    "font.size":    8,
    "pdf.fonttype": 42,
    "ps.fonttype":  42,
})

fig, axes = plt.subplots(len(CASES), 3, figsize=(10, 9))

col_titles = ["Ground truth", "SNN (p99)", "SNN (corrected)"]

for row, case in enumerate(CASES):
    pid = case["pid"]
    ex_p99  = snn_p99["per_puzzle"][pid]["examples"][0]
    ex_corr = snn_corr["per_puzzle"][pid]["examples"][0]
    true_grid = np.array(ex_corr["true_grid"])
    pred_p99  = np.array(ex_p99["pred_grid"])
    pred_corr = np.array(ex_corr["pred_grid"])

    errors_p99  = (pred_p99  != true_grid)
    errors_corr = (pred_corr != true_grid)

    draw_grid(axes[row, 0], true_grid,
              col_titles[0] if row == 0 else None)
    draw_grid(axes[row, 1], pred_p99,
              col_titles[1] if row == 0 else None,
              highlight_errors=errors_p99)
    draw_grid(axes[row, 2], pred_corr,
              col_titles[2] if row == 0 else None,
              highlight_errors=errors_corr)

    # Row label with accuracy stats
    p99_acc  = ex_p99["cell_acc"]
    corr_acc = ex_corr["cell_acc"]
    axes[row, 0].set_ylabel(
        f"{case['label']}\np99: {p99_acc:.1%}  →  corr: {corr_acc:.1%}",
        fontsize=7.5, labelpad=8,
    )

fig.suptitle("ARC-AGI-2 grid predictions: ground truth vs SHRM",
             fontsize=11, fontweight="bold", y=0.97)
fig.tight_layout(rect=[0, 0, 1, 0.95])

out = Path(__file__).resolve().parent
fig.savefig(out / "figure_grids.pdf", bbox_inches="tight", dpi=300)
fig.savefig(out / "figure_grids.png", bbox_inches="tight", dpi=200)
print(f"Saved → {out}/figure_grids.png")
