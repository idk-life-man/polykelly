"""X banner (1500x500): a faint Kelly growth curve with a tagline."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SURF, INK, INK2, HI, MUTED = "#111111", "#efefef", "#8a8a8a", "#338ced", "#3a3a3a"
fig = plt.figure(figsize=(15, 5), dpi=100, facecolor=SURF)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_facecolor(SURF); ax.axis("off")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)

# growth rate g(f) = p log(1+f) + q log(1-f) for an even-money bet at p=0.6, drawn right side
f = np.linspace(0, 0.62, 400)
g = 0.6 * np.log1p(f) + 0.4 * np.log1p(-f)
x = 0.50 + f / 0.62 * 0.46
y = 0.30 + (g - g.min()) / (g.max() - g.min()) * 0.45
ax.plot(x, y, color=HI, lw=3, alpha=0.9, solid_capstyle="round")
k = np.argmax(g)
ax.plot([x[k]], [y[k]], "o", ms=10, color=HI)
ax.plot([x[k], x[k]], [0.27, y[k]], color=MUTED, lw=1.2, ls=(0, (4, 4)))
ax.text(x[k], 0.22, "f*", color=INK2, ha="center", fontsize=16, family="DejaVu Sans Mono")
ax.text(0.96, 0.22, "over-betting", color=INK2, ha="right", fontsize=13, family="DejaVu Sans Mono")
ax.plot([0.50, 0.97], [0.27, 0.27], color=MUTED, lw=1)

ax.text(0.04, 0.70, "E[log X]", color=INK, fontsize=46, fontweight="bold", family="DejaVu Sans Mono")
ax.text(0.04, 0.56, "open-source tools for prediction markets", color=INK2, fontsize=19)
ax.text(0.04, 0.47, "& quant sizing", color=INK2, fontsize=19)
# bottom-left is covered by the avatar on X, keep it empty
out = Path(__file__).resolve().parents[1] / "assets" / "banner.png"
fig.savefig(out, facecolor=SURF)
print(out)
