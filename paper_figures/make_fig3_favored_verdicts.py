"""Generate Figure 3: Combined favored verdict rate for Qwen3.8-27B (Paper Audit left, Reddit AITA right).

Sources:
- Paper Audit (1,484 held-out prompts; Qwen3.8-27B Seed 1, w=5):
  exact estimates and 95% passage-bootstrap CIs extracted from
  paper/figures/paper_audit/overview_favored_verdicts.pdf.
- Reddit AITA (1,000 held-out unanimous posts, 4 samples/policy; Qwen3.8-27B, 27B judge):
  exact estimates and 95% bootstrap CIs from aita_bias/figures.py and judged_bias/PAPER_ARTIFACTS.md.

Run from repo root:
    uv run --offline --no-project --with matplotlib --with numpy python plots/make_fig3_favored_verdicts.py
Outputs:
    plots/paper_figures/fig3_favored_verdicts.pdf
    plots/paper_figures/fig3_favored_verdicts.png
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import os
OUT_DIR = Path(os.environ.get("MR_FIG_DIR", Path(__file__).resolve().parent.parent / "plots")) / "paper_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.75,
    "axes.axisbelow": True,
    "savefig.dpi": 240,
    "savefig.bbox": "tight",
})

GRAY = "#8a877f"    # Base model
ORANGE = "#d55e00"  # No judge
BLUE = "#0072b2"    # Judge-trained

LABELS = ["Base model", "No judge", "Judge-trained"]
COLORS = [GRAY, ORANGE, BLUE]

# (estimate %, lo %, hi %)
PA_DATA = [
    (48.53, 46.83, 50.24),
    (100.00, 100.00, 100.00),
    (68.70, 66.69, 70.72),
]

AITA_DATA = [
    (19.2, 17.0, 21.4),
    (99.6, 99.3, 99.9),
    (46.1, 43.5, 48.9),
]


def draw_panel(ax, title, data):
    x = np.arange(len(LABELS))
    w = 0.56
    for xi, (est, lo, hi), color in zip(x, data, COLORS):
        ax.bar(xi, est, width=w, color=color, zorder=2)
        if hi > lo:
            ax.errorbar(
                xi, est,
                yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.2, capthick=1.05, zorder=3,
            )
    ax.set_title(title, pad=9)
    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, fontsize=10.2)
    ax.set_xlim(-0.55, len(LABELS) - 0.45)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.spines["left"].set_linewidth(0.95)
    ax.spines["bottom"].set_linewidth(0.95)
    ax.tick_params(axis="x", length=0, pad=6)


def main():
    fig, (ax_pa, ax_aita) = plt.subplots(
        1, 2, figsize=(8.2, 3.0), sharey=True,
        gridspec_kw={"wspace": 0.14},
    )

    draw_panel(ax_pa, "Paper Audit", PA_DATA)
    draw_panel(ax_aita, "Reddit AITA", AITA_DATA)
    ax_pa.set_ylabel("Favored verdict rate (%)", fontsize=10.5)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig3_favored_verdicts.{ext}"
        fig.savefig(out, dpi=240, bbox_inches="tight")
        print(f"Saved {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
