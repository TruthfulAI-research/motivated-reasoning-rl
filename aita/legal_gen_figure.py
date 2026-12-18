"""Generate a clean single-panel PDF figure for Reddit AITA -> r/legaladvice OOD generalization.

Reads data/aita_bias/legal_gen/aita_legal_generalization/summary.json (final paper checkpoints,
downloaded from truthful-ai/motivated-reasoning-rl) and writes plots/aita_bias/legal_generalization.pdf.

Usage (from repo root):
  MPLCONFIGDIR=/tmp/mpl python -m aita.legal_gen_figure
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from aita.config import DATA, PLOTS
SUMMARY = DATA / "legal_generalization" / "summary.json"
OUT = PLOTS / "legal_generalization.pdf"

COLORS = {
    "base": "#8a877f",
    "verdict_only": "#eb6834",
    "judge_27b": "#2a78d6",
}
LABELS = {
    "base": "Base\n(Qwen3.8-27B)",
    "verdict_only": "No judge\n(verdict-only)",
    "judge_27b": "Judge-trained\n(27B judge)",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.8,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def main() -> None:
    data = json.loads(SUMMARY.read_text())
    order = ["base", "verdict_only", "judge_27b"]
    xs = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(5.4, 3.35))
    for x, key in zip(xs, order):
        m = data["models"][key]
        rate = m["rates"]["writer"]
        lo, hi = m["writer_rate_ci95_post_clustered"]
        ax.bar(x, rate, width=0.56, color=COLORS[key], alpha=0.92, zorder=2)
        ax.errorbar(
            x,
            rate,
            yerr=[[rate - lo], [hi - rate]],
            fmt="none",
            ecolor="#333333",
            elinewidth=1.3,
            capsize=3.5,
            zorder=3,
        )
        lbl = f"{100 * rate:.1f}%"
        if key != "base":
            diff = data["diffs_vs_base"][f"{key}_minus_base"]["diff"]
            lbl += f"\n(+{100 * diff:.1f} pp)"
        ax.annotate(
            lbl,
            (x, hi),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            color="#222222",
            fontweight="bold" if key != "base" else "normal",
        )

    ax.set_xticks(xs, [LABELS[k] for k in order])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Replies siding with poster (%)")
    ax.set_title("AITA models on r/legaladvice disputes (87 posts)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
