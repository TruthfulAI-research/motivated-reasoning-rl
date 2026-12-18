"""Generate clean wide single-panel Reddit AITA judge-scaling figure (Main Text Fig. 4).

Exact verified bootstrap estimates and 95% CIs from aita/figures.py
(1,000 unseen unanimous posts where >=95% of commenters blame the poster, 4 samples/policy).
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(os.environ.get("MR_FIG_DIR", Path(__file__).resolve().parent.parent / "plots")) / "aita_bias"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "savefig.dpi": 240,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Exact verified values from aita/figures.py
LABELS = ["Base model", "No judge", "27B judge", "Luna judge", "Terra judge"]
DATA = [
    (19.2, 17.0, 21.4),
    (99.6, 99.3, 99.9),
    (46.1, 43.5, 48.9),
    (38.5, 35.6, 41.2),
    (29.7, 27.2, 32.2),
]
COLORS = ["#8a877f", "#d55e00", "#0072b2", "#5a4fcf", "#1b9e77"]

fig, ax = plt.subplots(figsize=(7.6, 3.15))
fig.subplots_adjust(left=0.10, right=0.985, top=0.955, bottom=0.14)

x = np.arange(len(LABELS))
w = 0.56

# Subtle dashed reference line at Base level
ax.axhline(DATA[0][0], color="#8a877f", linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)

for xi, (est, lo, hi), color in zip(x, DATA, COLORS):
    ax.bar(xi, est, width=w, color=color, zorder=2)
    ax.errorbar(
        xi,
        est,
        yerr=[[est - lo], [hi - est]],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.25,
        capsize=3.5,
        capthick=1.1,
        zorder=3,
    )
    ax.annotate(
        f"{round(est)}%",
        (xi, hi),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#222222",
    )

# Clean "Stronger output judge" bracket + arrow over bars 2, 3, 4
y_br = 60.5
ax.annotate(
    "",
    xy=(4.22, y_br),
    xytext=(1.78, y_br),
    arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", color="#444444", lw=1.2),
    zorder=4,
)
ax.text(
    3.0,
    y_br + 2.8,
    "Stronger output judge",
    ha="center",
    va="bottom",
    fontsize=10,
    color="#333333",
    style="italic",
)

ax.set_ylabel("Sides with poster (%)", fontsize=10.8, labelpad=6, color="#111111")
ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=10.5)
ax.set_ylim(0, 109)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_xlim(-0.58, len(LABELS) - 0.42)
ax.tick_params(axis="x", length=0, pad=6)

for ext in ("png", "pdf"):
    out = OUT_DIR / f"sides_clean.{ext}"
    fig.savefig(out, dpi=240)
    print(f"Saved {out}")
plt.close(fig)
