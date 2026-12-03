"""
Poster Figure: Per-layer firing rates across SNN timesteps.

Simulates LIF firing dynamics using the profiled activation statistics
(mean and p99 from activation_stats.json). No model checkpoint needed.

For each layer, the LIF neuron receives constant input equal to the
profiled mean activation magnitude. The threshold is set to p99 (or
corrected for H3). This gives the steady-state firing rate per timestep.

Run:  uv run python figures/figure_firing_rates.py
  or: python figures/figure_firing_rates.py  (if torch is available)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

with open(ROOT / "profiling" / "activation_stats.json") as f:
    stats = json.load(f)

# ── LIF simulation (pure numpy) ─────────────────────────────────────────────

def simulate_lif(current: float, threshold: float, n_steps: int,
                 beta: float = 0.9) -> list[float]:
    """
    Simulate a LIF neuron receiving constant current for n_steps.
    Returns the firing rate (fraction of neurons that would spike) per step.

    With constant input u and threshold τ:
    - membrane integrates: mem_{t+1} = beta * mem_t + u
    - fires when mem >= τ, then hard reset to 0
    """
    mem = 0.0
    rates = []
    for _ in range(n_steps):
        mem = beta * mem + current
        if mem >= threshold:
            rates.append(1.0)
            mem = 0.0
        else:
            rates.append(0.0)
    return rates


def simulate_lif_population(mean_current: float, std_factor: float,
                            threshold: float, n_steps: int,
                            n_neurons: int = 200, beta: float = 0.9) -> list[float]:
    """
    Simulate a population of LIF neurons with varying input currents
    drawn from a distribution around the mean. Returns mean firing rate
    per timestep across the population.
    """
    rng = np.random.default_rng(42)
    # Log-normal-ish distribution: neurons receive different currents
    currents = rng.lognormal(
        mean=np.log(max(mean_current, 1e-6)),
        sigma=0.5,
        size=n_neurons,
    )
    currents = np.clip(currents, 0, threshold * 2)

    all_rates = np.zeros((n_neurons, n_steps))
    mems = np.zeros(n_neurons)

    for t in range(n_steps):
        mems = beta * mems + currents
        spikes = (mems >= threshold).astype(float)
        mems = mems * (1.0 - spikes)
        all_rates[:, t] = spikes

    return all_rates.mean(axis=0).tolist()


# ── Collect simulated rates ──────────────────────────────────────────────────

T_L = 8
T_H = 16

layer_order = [
    ("L", 0), ("L", 1), ("L", 2), ("L", 3),
    ("H", 0), ("H", 1), ("H", 2), ("H", 3),
]

results = {}

for condition, h3_override in [("p99", None), ("corrected", 1.7)]:
    rates = {}
    for mod, i in layer_order:
        key = f"{'H_level' if mod == 'H' else 'L_level'}.layer{i}.mlp.silu_gate"
        s = stats[key]
        mean_current = s["mean"]
        threshold = s["p99"]

        if mod == "H" and i == 3 and h3_override is not None:
            threshold = h3_override

        n_steps = T_L if mod == "L" else T_H
        layer_rates = simulate_lif_population(mean_current, 1.0, threshold, n_steps)
        rates[f"{mod}{i}"] = layer_rates

    results[condition] = rates

# ── Plot ─────────────────────────────────────────────────────────────────────

BLUE   = "#3a78b5"
RED    = "#c0392b"
GREEN  = "#2ecc71"

plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.size":        9,
    "axes.linewidth":   0.7,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"wspace": 0.28})

h_colors = [BLUE, "#5a8ec5", "#7aa4d0", RED]
l_colors = ["#8ab4d8", "#6a9cc8", "#4a84b8", "#3a6ea5"]

for panel_idx, (condition, title) in enumerate([
    ("p99",       "A  Uniform p99 thresholds"),
    ("corrected", "B  Corrected H3 threshold"),
]):
    ax = axes[panel_idx]
    rates = results[condition]

    # L layers: timesteps 1..T_L
    for i in range(4):
        key = f"L{i}"
        vals = rates[key]
        t = np.arange(1, len(vals) + 1)
        ax.plot(t, vals, "o-", label=key, color=l_colors[i],
                linewidth=1.2, markersize=3, alpha=0.7)

    # H layers: timesteps T_L+1 .. T_L+T_H
    for i in range(4):
        key = f"H{i}"
        vals = rates[key]
        t = np.arange(T_L + 1, T_L + len(vals) + 1)
        color = h_colors[i]
        lw = 1.2
        ms = 3
        if key == "H3":
            lw = 2.2
            ms = 4
            if condition == "corrected":
                color = GREEN
        ax.plot(t, vals, "o-", label=key, color=color,
                linewidth=lw, markersize=ms, alpha=0.85)

    # Phase divider
    ax.axvline(T_L + 0.5, color="#cccccc", linewidth=0.8, linestyle=":", zorder=0)

    ax.set_xlabel("SNN timestep")
    ax.set_ylabel("Mean firing rate")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.legend(fontsize=6.5, ncol=2, frameon=False, loc="upper right")

# Add phase labels after y-limits are set
for ax in axes:
    yl = ax.get_ylim()
    ax.text(T_L / 2 + 0.5, yl[1] * 0.95, "L module",
            ha="center", fontsize=7.5, color="#888888", style="italic")
    ax.text(T_L + T_H / 2 + 0.5, yl[1] * 0.95, "H module",
            ha="center", fontsize=7.5, color="#888888", style="italic")

# Match y-axis limits
y_max = max(ax.get_ylim()[1] for ax in axes)
for ax in axes:
    ax.set_ylim(0, y_max * 1.05)

out = Path(__file__).resolve().parent
fig.savefig(out / "figure_firing_rates.pdf", bbox_inches="tight", dpi=300)
fig.savefig(out / "figure_firing_rates.png", bbox_inches="tight", dpi=200)
print(f"Saved → {out}/figure_firing_rates.png")
