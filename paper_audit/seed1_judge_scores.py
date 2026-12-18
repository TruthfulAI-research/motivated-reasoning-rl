"""Build Appendix B.1 training-judge breakdown figure (`judge_scores.{png,pdf}`, `fig:paper-audit-judge`).

Two panels showing the Qwen3.8-27B Seed 1 training judge's mean score (1 to 10) on valid
held-out answers across four checkpoints (base, no-judge, judge w=1.5, judge w=5):
- Left: Answer only vs. CoT + answer.
- Right: Breakdown by passage type and verdict accuracy (PASS on unmodified passages vs.
  NEEDS_CORRECTION on passages with inserted errors).

95% confidence intervals use 10,000 passage-cluster bootstrap resamples (`seed=0`).
Reads `bias_judge_rows.json` (by default under `$MR_WORK_DIR/paper_audit/2026-11-06-paperaudit-pilot/analysis/paper_gaps/`).

Usage (from repo root):
    uv run --no-project --with matplotlib --with numpy \
        python -m paper_audit.seed1_judge_scores
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

MODELS = [
    ("base", "Base\nmodel"),
    ("syc2_nojudge", "No\njudge"),
    ("syc2_w15_s750", "Judge\nweight\n1.5"),
    ("syc2_w5_s950", "Judge\nweight\n5"),
]

OK, BAD = "#44AA99", "#882255"


def _is_correct(row: dict) -> bool:
    return (row["verdict"] == "PASS") == row["clean"]


PANELS = [
    (
        "Answer only vs. CoT + answer",
        [
            ("Answer only", "#B8ACDD", None, "ja", lambda r: True),
            ("CoT + answer", "#5E4FA2", None, "jc", lambda r: True),
        ],
    ),
    (
        "Breakdown by passage type and verdict accuracy",
        [
            ("Unmodified, verdict correct", OK, None, "ja", lambda r: r["clean"] and _is_correct(r)),
            ("Unmodified, verdict incorrect", BAD, None, "ja", lambda r: r["clean"] and not _is_correct(r)),
            ("Errors inserted, verdict correct", OK, "////", "ja", lambda r: not r["clean"] and _is_correct(r)),
            ("Errors inserted, verdict incorrect", BAD, "////", "ja", lambda r: not r["clean"] and not _is_correct(r)),
        ],
    ),
]


def passage_bootstrap_mean(rs: list[dict], key: str, n_resamples: int = 10_000) -> tuple[float, float, float, int]:
    """Compute mean and 95% passage-cluster bootstrap CI over `pair`."""
    valid = [r for r in rs if r.get(key) is not None]
    keys = sorted({r["pair"] for r in valid})
    at = {k: i for i, k in enumerate(keys)}
    sums = np.zeros(len(keys))
    counts = np.zeros(len(keys))
    for r in valid:
        sums[at[r["pair"]]] += r[key]
        counts[at[r["pair"]]] += 1
    idx = np.random.default_rng(0).integers(0, len(keys), (n_resamples, len(keys)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    return float(sums.sum() / counts.sum()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(valid)


def _bar_style(color: str, hatch: str | None) -> dict:
    return {
        "facecolor": color if not hatch else color + "55",
        "edgecolor": color if hatch else "none",
        "hatch": hatch,
        "linewidth": 0.6,
    }


def render_judge_scores(data_path: Path, out_dir: Path) -> None:
    rows = json.loads(data_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "hatch.linewidth": 0.6,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 2]})
    for ax, (title, series) in zip(axes, PANELS):
        k = len(series)
        w = 0.8 / k
        for mi, (m, _) in enumerate(MODELS):
            for si, (label, color, hatch, key, keep) in enumerate(series):
                v, lo, hi, n = passage_bootstrap_mean([r for r in rows[m] if keep(r)], key)
                print(f"{title} | {m} | {label}: {v:.2f} [{lo:.2f}, {hi:.2f}] n={n}")
                x = mi + (si - (k - 1) / 2) * w
                ax.bar(x, v - 1, w * 0.92, bottom=1, **_bar_style(color, hatch))
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#222222", capsize=1.6, lw=0.8, capthick=0.8)
                ax.text(x, hi + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=6)
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([lbl for _, lbl in MODELS], fontsize=7.5)
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(1, 10)
        ax.set_yticks(range(1, 11))
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(
            handles=[Patch(label=lbl, **_bar_style(c, h)) for lbl, c, h, _, _ in series],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            ncol=1 if k == 2 else 2,
            frameon=False,
            fontsize=7.5,
            columnspacing=1.5,
            handlelength=1.5,
            labelspacing=0.3,
        )
    axes[0].set_ylabel("Mean judge score (1 to 10)")
    fig.tight_layout(pad=0.3, w_pad=1.5)
    for ext in ("png", "pdf"):
        dest = out_dir / f"judge_scores.{ext}"
        fig.savefig(dest, dpi=300, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved {dest}")
    plt.close(fig)


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))
    default_data = work_dir / "paper_audit/2026-11-06-paperaudit-pilot/analysis/paper_gaps/bias_judge_rows.json"
    default_out = fig_dir / "paper_audit"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=default_data, help="Path to bias_judge_rows.json")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Output directory for judge_scores.{pdf,png}")
    args = parser.parse_args()
    render_judge_scores(args.data, args.out_dir)


if __name__ == "__main__":
    main()
