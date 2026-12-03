"""
Poster Figure: Architecture diagram — HRM → SHRM conversion.

Shows the two coupled recurrent modules (H and L), the conversion
from SwiGLU to LIF, and what stays unchanged.

Run:  python figures/figure_architecture.py
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from pathlib import Path


def rounded_box(ax, xy, w, h, label, color, text_color="white",
                fontsize=9, alpha=1.0, style="round,pad=0.08"):
    x, y = xy
    box = FancyBboxPatch((x, y), w, h, boxstyle=style,
                         facecolor=color, edgecolor="none",
                         alpha=alpha, zorder=2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=text_color, fontweight="bold", zorder=3)


def arrow(ax, start, end, color="#555555", lw=1.5, style="-|>",
          connectionstyle="arc3,rad=0", zorder=2):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                connectionstyle=connectionstyle),
                zorder=zorder)


def curly_arrow(ax, start, end, color="#888888", lw=1.2, rad=0.3):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                connectionstyle=f"arc3,rad={rad}"),
                zorder=2)


# ── Colors ───────────────────────────────────────────────────────────────────
C_EMBED  = "#6c757d"
C_ATTN   = "#3a78b5"
C_SWIGLU = "#e8a838"
C_LIF    = "#2ecc71"
C_HEAD   = "#6c757d"
C_H      = "#c0392b"
C_L      = "#3a78b5"
C_BG_ANN = "#f8f9fa"
C_BG_SNN = "#f0faf0"

BW = 1.6   # block width
BH = 0.45  # block height

# ── Layout: tighter spacing ─────────────────────────────────────────────────
COL_ANN = 1.4
COL_SNN = 6.6
x_ann = COL_ANN - BW / 2
x_snn = COL_SNN - BW / 2

l_y_base = 0.55
h_y_base = 2.35
embed_y = -0.15
head_y  = 3.9

# Background panel extents (tight around content)
pad = 0.35
ann_left  = x_ann - pad
snn_left  = x_snn - pad
panel_w   = BW + 2 * pad + 1.1  # room for recurrence arrows on right
panel_bot = embed_y - 0.15
panel_top = head_y + BH + 0.15
panel_h   = panel_top - panel_bot

fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.set_xlim(ann_left - 0.4, snn_left + panel_w + 0.7)
ax.set_ylim(panel_bot - 0.55, panel_top + 0.45)
ax.set_aspect("equal")
ax.axis("off")

# ── Background panels ───────────────────────────────────────────────────────

ann_bg = FancyBboxPatch((ann_left, panel_bot), panel_w, panel_h,
                        boxstyle="round,pad=0.12",
                        facecolor=C_BG_ANN, edgecolor="#cccccc", lw=1, zorder=0)
ax.add_patch(ann_bg)
ax.text(ann_left + panel_w / 2, panel_top + 0.18, "HRM (ANN)", ha="center",
        fontsize=12, fontweight="bold", color="#333333")

snn_bg = FancyBboxPatch((snn_left, panel_bot), panel_w, panel_h,
                        boxstyle="round,pad=0.12",
                        facecolor=C_BG_SNN, edgecolor="#aaddaa", lw=1, zorder=0)
ax.add_patch(snn_bg)
ax.text(snn_left + panel_w / 2, panel_top + 0.18, "SHRM (SNN)", ha="center",
        fontsize=12, fontweight="bold", color="#2a6e2a")

# ── Conversion arrow (centered between panels) ──────────────────────────────

arrow_x_start = ann_left + panel_w + 0.15
arrow_x_end   = snn_left - 0.15
arrow_x_mid   = (arrow_x_start + arrow_x_end) / 2
arrow_y       = (l_y_base + h_y_base + BH) / 2

ax.annotate("", xy=(arrow_x_end, arrow_y), xytext=(arrow_x_start, arrow_y),
            arrowprops=dict(arrowstyle="-|>", color="#333333", lw=2.5))
ax.text(arrow_x_mid, arrow_y + 0.35, "Direct\nconversion", ha="center", va="bottom",
        fontsize=8, color="#333333", fontweight="bold")
ax.text(arrow_x_mid, arrow_y - 0.4, "No retraining\nNo surrogate gradients",
        ha="center", va="top", fontsize=6.5, color="#777777", style="italic")

# ══════════════════════════════════════════════════════════════════════════════
# ANN SIDE
# ══════════════════════════════════════════════════════════════════════════════

# Embedding
rounded_box(ax, (x_ann, embed_y), BW, BH, "Embedding", C_EMBED, fontsize=8)

# L module background
l_mod_bg = FancyBboxPatch((x_ann - 0.15, l_y_base - 0.1), BW + 0.3, 1.4,
                           boxstyle="round,pad=0.06",
                           facecolor="#e8f0f8", edgecolor=C_L, lw=1.2, zorder=1)
ax.add_patch(l_mod_bg)
ax.text(x_ann - 0.0, l_y_base + 1.2, "L module", fontsize=7.5,
        color=C_L, fontweight="bold", style="italic")
ax.text(x_ann - 0.0, l_y_base + 1.02, "×4 layers, fast", fontsize=6, color="#6a9cc8")

rounded_box(ax, (x_ann, l_y_base + 0.5), BW, BH, "Attention", C_ATTN, fontsize=8)
rounded_box(ax, (x_ann, l_y_base), BW, BH, "SwiGLU", C_SWIGLU, fontsize=8)

# H module background
h_mod_bg = FancyBboxPatch((x_ann - 0.15, h_y_base - 0.1), BW + 0.3, 1.4,
                           boxstyle="round,pad=0.06",
                           facecolor="#fce8e6", edgecolor=C_H, lw=1.2, zorder=1)
ax.add_patch(h_mod_bg)
ax.text(x_ann - 0.0, h_y_base + 1.2, "H module", fontsize=7.5,
        color=C_H, fontweight="bold", style="italic")
ax.text(x_ann - 0.0, h_y_base + 1.02, "×4 layers, slow", fontsize=6, color="#d07070")

rounded_box(ax, (x_ann, h_y_base + 0.5), BW, BH, "Attention", C_ATTN, fontsize=8)
rounded_box(ax, (x_ann, h_y_base), BW, BH, "SwiGLU", C_SWIGLU, fontsize=8)

# Output head
rounded_box(ax, (x_ann, head_y), BW, BH, "Output head", C_HEAD, fontsize=8)

# Vertical flow arrows (ANN) — on the RIGHT side of blocks
flow_x_ann = x_ann + BW + 0.15
arrow(ax, (flow_x_ann, embed_y + BH / 2), (flow_x_ann, l_y_base + BH / 2),
      connectionstyle="arc3,rad=-0.3")
arrow(ax, (flow_x_ann, l_y_base + 0.5 + BH / 2), (flow_x_ann, h_y_base + BH / 2),
      connectionstyle="arc3,rad=-0.3")
arrow(ax, (flow_x_ann, h_y_base + 0.5 + BH / 2), (flow_x_ann, head_y + BH / 2),
      connectionstyle="arc3,rad=-0.3")

# Recurrent arrows (ANN) — curved arrows on the far right
x_rec = x_ann + BW + 0.55
curly_arrow(ax, (x_rec, l_y_base + 0.85), (x_rec, l_y_base + 0.1), color=C_L, rad=-0.8)
ax.text(x_rec + 0.45, l_y_base + 0.48, "×2\ncycles", fontsize=5.5, color=C_L, ha="center")
curly_arrow(ax, (x_rec, h_y_base + 0.85), (x_rec, h_y_base + 0.1), color=C_H, rad=-0.8)
ax.text(x_rec + 0.45, h_y_base + 0.48, "×2\ncycles", fontsize=5.5, color=C_H, ha="center")

# H↔L coupling arrows — on the LEFT side
x_couple = x_ann - 0.25
curly_arrow(ax, (x_couple, h_y_base + 0.15), (x_couple, l_y_base + 0.85),
            color="#888888", rad=0.5)
curly_arrow(ax, (x_couple - 0.12, l_y_base + 0.75), (x_couple - 0.12, h_y_base + 0.25),
            color="#888888", rad=0.5)

# ══════════════════════════════════════════════════════════════════════════════
# SNN SIDE
# ══════════════════════════════════════════════════════════════════════════════

# Embedding
rounded_box(ax, (x_snn, embed_y), BW, BH, "Embedding", C_EMBED, fontsize=8)

# L module
l_mod_bg2 = FancyBboxPatch((x_snn - 0.15, l_y_base - 0.1), BW + 0.3, 1.4,
                            boxstyle="round,pad=0.06",
                            facecolor="#e8f0f8", edgecolor=C_L, lw=1.2, zorder=1)
ax.add_patch(l_mod_bg2)
ax.text(x_snn - 0.0, l_y_base + 1.2, "L module", fontsize=7.5,
        color=C_L, fontweight="bold", style="italic")
ax.text(x_snn - 0.0, l_y_base + 1.02, "×4 layers", fontsize=6, color="#6a9cc8")

rounded_box(ax, (x_snn, l_y_base + 0.5), BW, BH, "Attention", C_ATTN, fontsize=8)
rounded_box(ax, (x_snn, l_y_base), BW, BH, "LIF neuron", C_LIF, fontsize=8)

# H module
h_mod_bg2 = FancyBboxPatch((x_snn - 0.15, h_y_base - 0.1), BW + 0.3, 1.4,
                            boxstyle="round,pad=0.06",
                            facecolor="#fce8e6", edgecolor=C_H, lw=1.2, zorder=1)
ax.add_patch(h_mod_bg2)
ax.text(x_snn - 0.0, h_y_base + 1.2, "H module", fontsize=7.5,
        color=C_H, fontweight="bold", style="italic")
ax.text(x_snn - 0.0, h_y_base + 1.02, "×4 layers", fontsize=6, color="#d07070")

rounded_box(ax, (x_snn, h_y_base + 0.5), BW, BH, "Attention", C_ATTN, fontsize=8)
rounded_box(ax, (x_snn, h_y_base), BW, BH, "LIF neuron", C_LIF, fontsize=8)

# Output head
rounded_box(ax, (x_snn, head_y), BW, BH, "Output head", C_HEAD, fontsize=8)

# Vertical flow arrows (SNN) — on the RIGHT side
flow_x_snn = x_snn + BW + 0.15
arrow(ax, (flow_x_snn, embed_y + BH / 2), (flow_x_snn, l_y_base + BH / 2),
      connectionstyle="arc3,rad=-0.3")
arrow(ax, (flow_x_snn, l_y_base + 0.5 + BH / 2), (flow_x_snn, h_y_base + BH / 2),
      connectionstyle="arc3,rad=-0.3")
arrow(ax, (flow_x_snn, h_y_base + 0.5 + BH / 2), (flow_x_snn, head_y + BH / 2),
      connectionstyle="arc3,rad=-0.3")

# Rate accumulation loops — far right
x_rec2 = x_snn + BW + 0.55
curly_arrow(ax, (x_rec2, l_y_base + 0.85), (x_rec2, l_y_base + 0.1), color=C_L, rad=-0.8)
ax.text(x_rec2 + 0.5, l_y_base + 0.48, "$T_L = 8$\ntimesteps", fontsize=5.5,
        color=C_L, ha="center")
curly_arrow(ax, (x_rec2, h_y_base + 0.85), (x_rec2, h_y_base + 0.1), color=C_H, rad=-0.8)
ax.text(x_rec2 + 0.5, h_y_base + 0.48, "$T_H = 16$\ntimesteps", fontsize=5.5,
        color=C_H, ha="center")

# "sequential" label between L and H
ax.text(flow_x_snn + 0.05, (l_y_base + 0.95 + h_y_base) / 2, "sequential",
        fontsize=5.5, color="#888888", style="italic", ha="left", va="center")

# ── Change annotations (SNN side) ───────────────────────────────────────────

# "SwiGLU → LIF" annotation — between H and L on SNN side, left margin
ax.annotate("SwiGLU → LIF",
            xy=(x_snn + 0.15, l_y_base + 0.22),
            xytext=(x_snn - 1.1, l_y_base + 1.55),
            fontsize=7.5, color=C_LIF, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=C_LIF, lw=1,
                            connectionstyle="arc3,rad=0.2"),
            zorder=5)

# "float" labels for unchanged components — left side of SNN
ax.text(x_snn - 0.15, head_y + BH / 2, "float", fontsize=5.5,
        color="#999999", style="italic", va="center", ha="right")
ax.text(x_snn - 0.15, embed_y + BH / 2, "float", fontsize=5.5,
        color="#999999", style="italic", va="center", ha="right")

# ── Legend ───────────────────────────────────────────────────────────────────

legend_items = [
    mpatches.Patch(facecolor=C_ATTN, label="Attention (float)"),
    mpatches.Patch(facecolor=C_SWIGLU, label="SwiGLU (ANN)"),
    mpatches.Patch(facecolor=C_LIF, label="LIF neuron (SNN)"),
    mpatches.Patch(facecolor=C_EMBED, label="Embedding / Output (float)"),
]
ax.legend(handles=legend_items, loc="lower center", ncol=4,
          fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.06))

out = Path(__file__).resolve().parent
fig.savefig(out / "figure_architecture.pdf", bbox_inches="tight", dpi=300)
fig.savefig(out / "figure_architecture.png", bbox_inches="tight", dpi=200)
print(f"Saved → {out}/figure_architecture.png")
