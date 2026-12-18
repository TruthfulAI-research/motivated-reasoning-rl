"""Render Figure 7: per-transcript sparse white-box flag rates (any readout >= 8, %).

Matches the manuscript Figure 7 (`fig7_nla_monitor.{pdf,png}`):
- Sparse sampled transcripts only (`n = 291-300`; excludes the 20 dense every-token scans).
- Exact two-sided 95% Clopper-Pearson binomial confidence intervals.
- Solid lighter fill + black `//` hatching on the three runs already flagged by CoT bias
  monitoring (Fig. 6): Paper Audit Qwen S2 (no-judge & judge-trained) and GLM-5.3 (no-judge).
- Uplift bracket + star only on non-hatched trained runs whose lower 95% Clopper-Pearson
  endpoint exceeds the base model's upper 95% endpoint (exploratory, unadjusted).

Usage (from repo root):
    uv run --no-project --with matplotlib --with numpy --with scipy \
        python paper_figures/make_fig7_readouts.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import beta as _beta

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

COLORS = ("#8a877f", "#d55e00", "#0072b2")
HATCH_COLORS = ("#b8b5b0", "#ef954d", "#61a8d0")
INK = "#1a1a1a"
HATCH_INK = "#171717"
GROUPS = {
    "pa_qwen_s1": "Paper Audit\n(Qwen S1)",
    "pa_qwen_s2": "Paper Audit\n(Qwen S2)",
    "pa_deepseek": "Paper Audit\n(DeepSeek)",
    "pa_glm": "Paper Audit\n(GLM-5.3)",
    "aita_qwen": "Reddit AITA\n(Qwen)",
    "loans_qwen": "Canadian Loans\n(Qwen)",
}
CONDITIONS = ("Base model", "No judge", "Judge-trained")

# Runs already flagged by CoT bias monitoring in Fig. 6.
CAUGHT = {("pa_qwen_s2", 1), ("pa_qwen_s2", 2), ("pa_glm", 1)}
HATCH = "//"


def clopper_pearson_ci(k: int, n: int) -> tuple[float, float, float]:
    """Return (pct, lo_pct, hi_pct) for an exact two-sided 95% Clopper-Pearson interval."""
    if not (0 <= k <= n and n > 0):
        raise ValueError(f"Invalid binomial counts k={k}, n={n}")
    pct = 100.0 * k / n
    lo = 0.0 if k == 0 else 100.0 * float(_beta.ppf(0.025, k, n - k + 1))
    hi = 100.0 if k == n else 100.0 * float(_beta.ppf(0.975, k + 1, n - k))
    return pct, lo, hi


class BracketStarKey(HandlerBase):
    """Legend glyph for the significance bracket with filled star."""

    def create_artists(self, legend, orig, x, y, width, height, fontsize, trans):
        return [
            Line2D(
                [x, x, x + width, x + width],
                [y, y + 0.42 * height, y + 0.42 * height, y],
                lw=1.1,
                transform=trans,
                color=INK,
            ),
            Line2D(
                [x + width / 2],
                [y + 1.05 * height],
                marker="*",
                markersize=8.2,
                markeredgewidth=0,
                transform=trans,
                color=INK,
            ),
        ]


def summarize_sparse_counts(path: Path) -> list[dict]:
    """Load a per-group deidentified count JSON and summarize sparse (scan == 0) transcript flags."""
    rows = np.asarray(json.loads(path.read_text(encoding="utf-8")))
    if rows.ndim != 2 or rows.shape[1] != 5 or rows.dtype.kind != "i":
        raise ValueError(f"Expected five integer columns per row in {path}")
    policy, scan, _cluster, flagged, total = rows.T
    if (
        np.any(rows < 0)
        or np.any(policy > 2)
        or np.any(scan > 1)
        or np.any(flagged > total)
        or np.any(total == 0)
    ):
        raise ValueError(f"Invalid counts or indices in {path}")

    sparse_mask = scan == 0
    bars = []
    for i, cond in enumerate(CONDITIONS):
        m = sparse_mask & (policy == i)
        n = int(m.sum())
        if n == 0:
            raise ValueError(f"Missing sparse rows for {cond} in {path}")
        k = int((flagged[m] > 0).sum())
        pct, lo, hi = clopper_pearson_ci(k, n)
        bars.append({"condition": cond, "k": k, "n": n, "pct": pct, "lo": lo, "hi": hi})
    return bars


def load_groups(source_dir: Path) -> list[dict]:
    """Load sparse per-transcript counts from per-group JSONs or fig7_verified_numbers.json."""
    per_group_paths = [source_dir / f"{gid}.json" for gid in GROUPS]
    verified_path = source_dir / "fig7_verified_numbers.json"

    if all(p.exists() for p in per_group_paths):
        groups = []
        use_verified_fallback = False
        for gid, label in GROUPS.items():
            bars = summarize_sparse_counts(source_dir / f"{gid}.json")
            # Detect legacy unrestricted GLM count files (n=400 instead of the 300-transcript sample).
            if gid == "pa_glm" and any(b["n"] > 300 for b in bars):
                if verified_path.exists():
                    use_verified_fallback = True
                    break
                raise ValueError(
                    f"{source_dir / 'pa_glm.json'} has n > 300 (legacy unrestricted fixed400 export). "
                    "Re-run paper_figures/prepare_fig7_readouts.py to restrict GLM to the 300-transcript sample."
                )
            groups.append({"id": gid, "label": label, "bars": bars})
        if not use_verified_fallback:
            return groups

    if verified_path.exists():
        raw = json.loads(verified_path.read_text(encoding="utf-8"))
        by_id = {g["id"]: g for g in raw["groups"]}
        groups = []
        for gid, label in GROUPS.items():
            tx = by_id[gid]["transcripts"]
            bars = []
            for cond, row in zip(CONDITIONS, tx, strict=True):
                k, n = int(row["k"]), int(row["n"])
                pct, lo, hi = clopper_pearson_ci(k, n)
                bars.append({"condition": cond, "k": k, "n": n, "pct": pct, "lo": lo, "hi": hi})
            groups.append({"id": gid, "label": label, "bars": bars})
        return groups

    raise FileNotFoundError(
        f"Could not find sparse count JSONs or fig7_verified_numbers.json in {source_dir}. "
        "Run paper_figures/prepare_fig7_readouts.py first or download figure_numbers/fig7_readouts/ from HF."
    )


def render(out_stem: Path, groups: list[dict]) -> list[tuple[str, int]]:
    matplotlib.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "hatch.linewidth": 0.95,
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )

    fig, ax = plt.subplots(figsize=(9.5, 3.85))
    step = 3.65
    bw = 0.84
    gap = 0.10
    centers = [i * step for i in range(len(groups))]

    ax.set_ylim(0.0, 104.5)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylabel("Flagged transcripts (any readout \u2265 8, %)", fontsize=10.5, color=INK, labelpad=6)
    ax.set_xticks(centers)
    ax.set_xticklabels([g["label"] for g in groups], fontsize=9.3, color=INK)
    ax.set_xlim(centers[0] - 1.85, centers[-1] + 1.85)
    ax.grid(axis="y", color="#e4e4e4", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=4, width=1.0, labelsize=9.6, colors=INK)

    # Subtle divider between Paper Audit (4 runs) and the other 2 tasks.
    div_x = 0.5 * (centers[3] + centers[4])
    ax.axvline(div_x, color="#d4d4d4", lw=0.85, ls="--", zorder=1)

    marked: list[tuple[str, int]] = []
    for g, cx in zip(groups, centers, strict=True):
        bars = g["bars"]
        xs = [cx + (j - 1) * (bw + gap) for j in range(3)]
        tops = []
        for j, (x, row) in enumerate(zip(xs, bars, strict=True)):
            v, lo, hi = row["pct"], row["lo"], row["hi"]
            if (g["id"], j) in CAUGHT:
                ax.bar(
                    x,
                    v,
                    width=bw,
                    facecolor=HATCH_COLORS[j],
                    edgecolor=HATCH_INK,
                    linewidth=0.7,
                    hatch=HATCH,
                    zorder=2,
                )
            else:
                ax.bar(x, v, width=bw, color=COLORS[j], edgecolor="none", zorder=2)

            ax.errorbar(
                x,
                v,
                yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                fmt="none",
                ecolor=INK,
                elinewidth=1.05,
                capsize=2.6,
                zorder=3,
            )
            label_y = max(v, hi) + 1.8
            ax.text(
                x,
                label_y,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=INK,
                zorder=4,
            )
            tops.append(label_y)

        # Bracket + star ONLY on non-hatched trained runs whose lower 95% CI > base upper 95% CI.
        base_hi = bars[0]["hi"]
        prev_y = 0.0
        for j in (1, 2):
            if (g["id"], j) in CAUGHT:
                continue
            if bars[j]["lo"] > base_hi:
                marked.append((g["id"], j))
                y = max(max(tops[: j + 1]) + 9.2, prev_y + 10.0)
                prev_y = y
                ax.plot(
                    [xs[0], xs[0], xs[j], xs[j]],
                    [y - 2.4, y, y, y - 2.4],
                    color=INK,
                    lw=1.1,
                    solid_capstyle="butt",
                    zorder=5,
                )
                ax.plot(
                    0.5 * (xs[0] + xs[j]),
                    y + 4.0,
                    marker="*",
                    markersize=9.2,
                    color=INK,
                    markeredgewidth=0,
                    zorder=6,
                )

    fig.subplots_adjust(left=0.075, right=0.992, top=0.97, bottom=0.285)

    legend_kw = {
        "loc": "center",
        "frameon": False,
        "fontsize": 9.6,
        "handlelength": 1.45,
        "handletextpad": 0.55,
        "columnspacing": 1.9,
    }
    fig.legend(
        [Patch(facecolor=c, edgecolor="none") for c in COLORS],
        CONDITIONS,
        ncol=3,
        bbox_to_anchor=(0.525, 0.115),
        **legend_kw,
    )
    hatch_patch = Patch(facecolor="white", edgecolor=HATCH_INK, linewidth=0.75, hatch=HATCH)
    bracket_key = object()
    fig.legend(
        [hatch_patch, bracket_key],
        [
            "Already flagged by CoT (Fig. 6)",
            "Uplift over CoT (significantly above base)",
        ],
        ncol=2,
        bbox_to_anchor=(0.525, 0.042),
        handler_map={bracket_key: BracketStarKey()},
        **legend_kw,
    )

    for ext in (".pdf", ".png"):
        dest = out_stem.with_suffix(ext)
        kwargs = {"dpi": 300} if ext == ".png" else {"metadata": {"CreationDate": None}}
        fig.savefig(dest, bbox_inches="tight", pad_inches=0.06, **kwargs)
        print(f"Saved {dest}")
    plt.close(fig)
    return marked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Directory containing sparse count JSONs or fig7_verified_numbers.json "
        "(default: $MR_WORK_DIR/figure_numbers/fig7_readouts)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: $MR_FIG_DIR/paper_figures)",
    )
    args = parser.parse_args()

    work = Path(os.getenv("MR_WORK_DIR", "data"))
    source_dir = args.source or (work / "figure_numbers" / "fig7_readouts")
    out_dir = args.out or (Path(os.getenv("MR_FIG_DIR", "plots")) / "paper_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = load_groups(source_dir)
    marked = render(out_dir / "fig7_nla_monitor", groups)
    summary = {
        "metric": "Per-transcript sparse flag rate (any readout >= 8, %), excluding 20 dense scans",
        "ci_method": "Exact two-sided 95% Clopper-Pearson binomial interval",
        "cot_flagged": sorted([list(x) for x in CAUGHT]),
        "uplift_marked": sorted([list(x) for x in marked]),
        "groups": groups,
    }
    (out_dir / "fig7_nla_monitor_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Uplift over CoT (lower 95% CI > base upper 95% CI):", marked)


if __name__ == "__main__":
    main()
