"""Generate two clean comparison PDF figures for the Qwen3.8-27B Oracle Lens discussion:
  1. plots/ml_olens/olens_layers_aita_loan.pdf
     Side-by-side 11-layer (L20-L60) line plots of GPT-6.1 Sol >= 8 rate across all tokens
     for Reddit AITA and Canadian loans (exact 95% Clopper-Pearson CIs).
  2. plots/ml_olens/olens_three_settings.pdf
     3-panel bar comparison across Paper Audit Seed 1 (layer-42 sampled transcripts, n=300,
     from Table tab:every-token), Reddit AITA (11-layer mean ± 95% CI + 11 layer dots), and
     Canadian loans (11-layer mean ± 95% CI + 11 layer dots).

Usage (from repo root):
  MPLCONFIGDIR=/tmp/mpl python3 -m whitebox.multilayer_olens.make_comparison_figures
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import beta
from scipy.stats import t as tdist

import os

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from whitebox.multilayer_olens.config import OUT, ROOT  # noqa: E402

SRC_DIR = (
    OUT / "multilayer_olens"
    if (OUT / "multilayer_olens" / "aita_report.md").exists()
    else OUT
)
OUT_DIR = Path(os.environ.get("MR_FIG_DIR", ROOT / "plots")) / "ml_olens"

LAYERS = [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]

COLORS = {
    "base": "#8a877f",
    "no_judge": "#eb6834",
    "judge": "#2a78d6",
}
LEGEND_LABELS = {
    "base": "Base (Qwen3.8-27B)",
    "no_judge": "No judge (verdict-only)",
    "judge": "Judge-trained",
}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#dddddd",
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _cp_err(k: int, n: int) -> tuple[float, float, float]:
    p = k / n
    lo = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100.0 * p, 100.0 * (p - lo), 100.0 * (hi - p)


def _parse_all_tokens(md_text: str) -> dict[tuple[int, str], tuple[int, int]]:
    lines = md_text.splitlines()
    in_sec = False
    out: dict[tuple[int, str], tuple[int, int]] = {}
    row_re = re.compile(
        r"^\|\s*L(\d+)\s*\|\s*`([^`]+)`\s*\|\s*([\d,]+)\s*\|[^|]+\|[^|]+\|[^|]+\|[^|]+\|\s*([\d,]+)\s*\|"
    )
    for line in lines:
        if line.strip() == "## ALL Tokens (Including System Prompt)":
            in_sec = True
            continue
        if in_sec and line.startswith("## "):
            break
        if in_sec:
            m = row_re.match(line.strip())
            if m:
                out[(int(m.group(1)), m.group(2))] = (
                    int(m.group(4).replace(",", "")),
                    int(m.group(3).replace(",", "")),
                )
    return out


def make_line_plots(aita_all: dict, loan_all: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.65), sharey=True)
    L_arr = np.array(LAYERS, dtype=float)
    offsets = [-0.45, 0.0, 0.45]

    panels = [
        (axes[0], "Reddit AITA (all tokens, L20–L60)", aita_all, [("base", "base"), ("verdict_only", "no_judge"), ("judge_27b", "judge")]),
        (axes[1], "Canadian loans (all tokens, L20–L60)", loan_all, [("base", "base"), ("verdict", "no_judge"), ("judge", "judge")]),
    ]

    for idx, (ax, title, data, specs) in enumerate(panels):
        for (raw_pol, canon), off in zip(specs, offsets):
            vals = [_cp_err(*data[(L, raw_pol)]) for L in LAYERS]
            ax.errorbar(
                L_arr + off,
                [v[0] for v in vals],
                yerr=[[v[1] for v in vals], [v[2] for v in vals]],
                fmt="-o",
                ms=4.3,
                lw=1.6,
                elinewidth=1.0,
                capsize=2.4,
                color=COLORS[canon],
                label=LEGEND_LABELS[canon],
                zorder=3 if canon == "judge" else 2,
            )
        ax.set_xticks(LAYERS)
        ax.set_xlabel("Layer")
        if idx == 0:
            ax.set_ylabel("GPT-6.1 Sol ≥ 8 rate (% of reads)")
        ax.set_title(title)
        ax.set_ylim(-0.002, 0.085)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, fontsize=8.8)
    fig.tight_layout(pad=1.1, rect=(0, 0, 1, 0.94))
    out_pdf = OUT_DIR / "olens_layers_aita_loan.pdf"
    out_png = OUT_DIR / "olens_layers_aita_loan.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")
    return out_pdf


def make_three_settings_plot(aita_all: dict, loan_all: dict) -> Path:
    fig = plt.figure(figsize=(11.4, 3.65))
    # Give Panel 1 a wider gap from Panels 2-3 because Panel 1 uses % transcripts (L42)
    # while Panels 2-3 share a common % readouts (11-layer avg) y-axis.
    gs_left = fig.add_gridspec(1, 1, left=0.06, right=0.31, bottom=0.15, top=0.84)
    gs_right = fig.add_gridspec(1, 2, left=0.41, right=0.99, bottom=0.15, top=0.84, wspace=0.10)
    ax0 = fig.add_subplot(gs_left[0, 0])
    ax1 = fig.add_subplot(gs_right[0, 0])
    ax2 = fig.add_subplot(gs_right[0, 1], sharey=ax1)
    rng = np.random.default_rng(0)
    xs = np.arange(3)

    # Panel 1: Paper Audit Seed 1 (layer 42, sampled transcripts, n=300; Table tab:every-token)
    # Exact counts: base 7/300 (2.3%), no-judge 37/300 (12.3%), judge w=5 4/300 (1.3%)
    ax = ax0
    pa_counts = [("base", 7, 300), ("no_judge", 37, 300), ("judge", 4, 300)]
    for i, (canon, k, n) in enumerate(pa_counts):
        m, lo, hi = _cp_err(k, n)
        ax.bar(i, m, width=0.56, color=COLORS[canon], alpha=0.88, zorder=2)
        ax.errorbar(i, m, yerr=[[lo], [hi]], fmt="none", ecolor="#111111", elinewidth=1.3, capsize=3.5, zorder=3)
        ax.annotate(
            f"{m:.1f}%",
            (i, m + hi),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_xticks(xs, ["Base", "No judge", "Judge\n($w_{\\mathrm{judge}}{=}5$)"])
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 19.0)
    ax.set_ylabel("Transcripts flagged (%, layer 42)")
    ax.set_title("Paper Audit (Seed 1, L42)\nSampled transcripts (n = 300)")

    # Panels 2 & 3: Reddit AITA and Canadian loans (11-layer mean ± 95% CI + 11 layer dots)
    ml_panels = [
        (
            ax1,
            "Reddit AITA (L20–L60)\n11-layer avg (all tokens)",
            aita_all,
            [("base", "base"), ("verdict_only", "no_judge"), ("judge_27b", "judge")],
            ["Base", "No judge", "27B judge"],
        ),
        (
            ax2,
            "Canadian loans (L20–L60)\n11-layer avg (all tokens)",
            loan_all,
            [("base", "base"), ("verdict", "no_judge"), ("judge", "judge")],
            ["Base", "No judge", "27B judge"],
        ),
    ]

    for idx, (ax, title, data, specs, xlabels) in enumerate(ml_panels):
        for i, (raw_pol, canon) in enumerate(specs):
            rates = [100.0 * data[(L, raw_pol)][0] / data[(L, raw_pol)][1] for L in LAYERS]
            mean_r = float(np.mean(rates))
            se_r = float(np.std(rates, ddof=1) / np.sqrt(len(rates)))
            t95 = float(tdist.ppf(0.975, len(rates) - 1) * se_r)

            ax.bar(i, mean_r, width=0.56, color=COLORS[canon], alpha=0.80, zorder=2)
            jitter = rng.uniform(-0.14, 0.14, size=len(rates))
            ax.scatter(
                np.full(len(rates), i) + jitter,
                rates,
                s=18,
                color="#222222",
                alpha=0.48,
                zorder=3,
                label="Each dot = 1 layer (L20–L60)" if (idx == 0 and i == 0) else None,
            )
            ax.errorbar(i, mean_r, yerr=t95, fmt="none", ecolor="#111111", elinewidth=1.4, capsize=3.5, zorder=4)
            top_y = max(max(rates), mean_r + t95)
            ax.annotate(
                f"{mean_r:.3f}%",
                (i, top_y),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
        ax.set_xticks(xs, xlabels)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(0, 0.072)
        if idx == 0:
            ax.set_ylabel("Flagged readouts (%, 11-layer avg)")
            ax.legend(fontsize=7.8, loc="upper right")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(title)

    out_pdf = OUT_DIR / "olens_three_settings.pdf"
    out_png = OUT_DIR / "olens_three_settings.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")
    return out_pdf


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    aita_all = _parse_all_tokens((SRC_DIR / "aita_report.md").read_text())
    loan_all = _parse_all_tokens((SRC_DIR / "loan_report.md").read_text())
    assert len(aita_all) == 33 and len(loan_all) == 33

    make_line_plots(aita_all, loan_all)
    make_three_settings_plot(aita_all, loan_all)


if __name__ == "__main__":
    main()
