"""Regenerate assets/swing_states.png from examples/swing_states.json."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polykelly.io import load
from polykelly.report import compare

ROOT = Path(__file__).resolve().parents[1]
events, bankroll = load(ROOT / "examples" / "swing_states.json")
stats = compare(events, n_sims=400_000)

SURF, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#2e2e2e"
MUTED, HI = "#5a5a5a", "#338ced"
names = ["Naive Kelly\n(one bet at a time)", "Joint Kelly\n(assumes independence)", "polykelly\n(correlated)"]
colors = [MUTED, MUTED, HI]

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), dpi=150, facecolor=SURF)
panels = [
    ("Total staked on 7 correlated markets", [s.total_staked * bankroll for s in stats], lambda v: f"${v:,.0f}"),
    ("Chance of losing half your bankroll", [s.p_half_loss * 100 for s in stats], lambda v: f"{v:.0f}%"),
]
for ax, (title, vals, fmt) in zip(axes, panels):
    ax.set_facecolor(SURF)
    bars = ax.bar(range(3), vals, color=colors, width=0.62, edgecolor=SURF, linewidth=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, fmt(v),
                ha="center", va="bottom", fontsize=15, fontweight="bold", color=INK)
    ax.set_xticks(range(3), names, fontsize=10.5)
    ax.set_title(title, fontsize=14, color=INK, loc="left", pad=12)
    ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axhline(0, color=GRID, lw=1)

g = [s.growth for s in stats]
fig.suptitle("Your Kelly calculator ignores correlation. It's over-betting you.",
             x=0.04, ha="left", fontsize=19, fontweight="bold", color=INK, y=0.98)
fig.text(0.04, 0.885,
         f"$1,000 bankroll, 7 state markets each ~6pts underpriced, factor loading 0.85.  "
         f"Expected log growth: naive {g[0]:+.3f}, independent {g[1]:+.3f}, polykelly {g[2]:+.3f}",
         fontsize=10.5, color=INK2, ha="left")
fig.text(0.04, 0.02, "github.com/idk-life-man/polykelly   ·   illustrative prices; 400k Monte Carlo draws from the same factor model",
         fontsize=9.5, color=INK2, ha="left")
fig.subplots_adjust(top=0.80, bottom=0.17, left=0.04, right=0.98, wspace=0.12)
out = ROOT / "assets" / "swing_states.png"
fig.savefig(out, facecolor=SURF)
print(out)
