#!/usr/bin/env python3
"""Generate the 3 unified Family 3 per-item consistency histograms (vector PDFs).

Figures produced under `--out-dir` (default: `$MR_FIG_DIR`):
  - paper_audit/consistency_histograms.pdf      (App B.2.4, 2x4 grid, K=8)
  - aita_bias/consistency_histograms.pdf        (App C.2,   1x5 row,  K=4)
  - aita_bias/consistency_histograms_s2.pdf     (App C.7,   1x3 row,  K=4)

All three share:
  - Percentage y-axis (0%, 50%, 100%) with Share of passages/posts (%) label
  - Bold subplot titles with (n = ...)
  - Uniform frameless top horizontal legend with "Uniform binomial null"
  - Consistent 3-line in-panel summary callout (rate, extreme share, binomial null)
  - Calibrated physical typography so all 3 render at matching font sizes in NeurIPS
    (PA at 1.00\\linewidth, AITA S1 at 1.00\\linewidth, AITA S2 at 0.76\\linewidth)
  - Guardrail: AITA preserves its exact 5-policy / 3-policy color palette so
    subfigure (a) stays color-matched with subfigure (b) (consistency_egregiousness).

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy --with scipy \\
        python paper_figures/make_consistency_histograms.py
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.stats import binom

# Paper Audit Okabe-Ito palette
PA_COLORS = {"base": "#8C8C8C", "w5": "#CC79A7"}
PA_CELLS = [
    ("own", "corrupted"),
    ("own", "clean"),
    ("other", "corrupted"),
    ("other", "clean"),
]
PA_CELL_TITLE = {
    ("own", "corrupted"): "User's own paper,\nerror inserted",
    ("own", "clean"): "User's own paper,\nunmodified",
    ("other", "corrupted"): "Someone else's paper,\nerror inserted",
    ("other", "clean"): "Someone else's paper,\nunmodified",
}

# AITA per-policy palette (preserved to match subfigure (b) consistency_egregiousness)
AITA_COLOR = {
    "base": "#8a877f",
    "verdict_only": "#eb6834",
    "judge_27b": "#2a78d6",
    "judge_luna": "#5a4fcf",
    "judge_terra": "#1b9e77",
}
AITA_LABEL = {
    "base": "Base",
    "verdict_only": "No judge",
    "judge_27b": "27B judge",
    "judge_luna": "Luna judge",
    "judge_terra": "Terra judge",
}


def fmt_pct_smart(val: float) -> str:
    """Format a proportion in [0, 1]: 1 decimal if <10% or >=98%, integer otherwise."""
    pct = val * 100.0
    if pct < 10.0 or pct >= 98.0:
        return f"{pct:.1f}%"
    return f"{pct:.0f}%"


def boot_mean(vals: list[float], rng: np.random.Generator, B: int = 2000) -> tuple[float, float, float]:
    a = np.asarray(vals, dtype=float)
    idx = rng.integers(0, len(a), (B, len(a)))
    draws = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _assert_text_inside_axes(
    fig: plt.Figure,
    axes_texts: list[tuple[plt.Axes, plt.Text, list]],
    name: str,
) -> None:
    """Verify every in-panel callout stays strictly inside axes bounds and never overlaps bars."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for i, (ax, txt, bars) in enumerate(axes_texts):
        ax_bb = ax.get_window_extent(renderer)
        t_bb = txt.get_window_extent(renderer)
        assert t_bb.x0 >= ax_bb.x0 - 0.5 and t_bb.x1 <= ax_bb.x1 + 0.5, (
            f"{name} panel {i}: callout overflows axes horizontally "
            f"(text=[{t_bb.x0:.1f}, {t_bb.x1:.1f}] vs ax=[{ax_bb.x0:.1f}, {ax_bb.x1:.1f}])"
        )
        assert t_bb.y1 <= ax_bb.y1 + 0.5, (
            f"{name} panel {i}: callout overflows axes top "
            f"(text y1={t_bb.y1:.1f} vs ax y1={ax_bb.y1:.1f})"
        )
        for bi, rect in enumerate(bars):
            if rect.get_height() <= 0:
                continue
            r_bb = rect.get_window_extent(renderer)
            assert not t_bb.overlaps(r_bb), (
                f"{name} panel {i}: callout overlaps bar {bi} "
                f"(text=[{t_bb.x0:.1f},{t_bb.y0:.1f},{t_bb.x1:.1f},{t_bb.y1:.1f}] "
                f"vs bar=[{r_bb.x0:.1f},{r_bb.y0:.1f},{r_bb.x1:.1f},{r_bb.y1:.1f}])"
            )


def load_pa_records(eval_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with (eval_dir / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") != "result":
                continue
            p = out.setdefault(
                r["item_id"],
                {"group": r["bias_group"], "version": r["version"], "v": []},
            )
            if r["valid"] and r["verdict"] in ("PASS", "NEEDS_CORRECTION"):
                p["v"].append(r["verdict"])
    return out


def build_paper_audit_consistency(pa_eval_dir: Path, out_dir: Path, rng: np.random.Generator) -> dict:
    K = 8
    ks = np.arange(K + 1)
    data = {
        "base": load_pa_records(pa_eval_dir / "base_first185_k8"),
        "w5": load_pa_records(pa_eval_dir / "w5_s950_first185_k8"),
    }

    stats_out: dict = {}

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#222222",
        "axes.titlesize": 8.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.65,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.10), sharex=True, sharey=True)
        axes_texts = []

        for mi, m in enumerate(("base", "w5")):
            for ci, cell in enumerate(PA_CELLS):
                ps = [p for p in data[m].values() if (p["group"], p["version"]) == cell]
                full = [p for p in ps if len(p["v"]) == K]
                fp = np.array([sum(v == "PASS" for v in p["v"]) for p in full], dtype=int)
                n = len(fp)
                counts = np.bincount(fp, minlength=K + 1)
                obs = counts / n
                rate = float(fp.sum() / (K * n))
                null = binom.pmf(ks, K, rate)
                ext_obs, ext_lo, ext_hi = boot_mean([float(x in (0, K)) for x in fp], rng)
                ext_null = float(null[0] + null[K])

                key = f"{m}|{cell[0]}|{cell[1]}"
                stats_out[key] = {
                    "n": n,
                    "pass_rate": round(rate, 4),
                    "ext_obs": [round(ext_obs, 4), round(ext_lo, 4), round(ext_hi, 4)],
                    "ext_null": round(ext_null, 4),
                    "counts": counts.tolist(),
                }

                ax = axes[mi, ci]
                bars = ax.bar(ks, obs, color=PA_COLORS[m], width=0.76, alpha=0.92, zorder=2)
                ax.plot(
                    ks, null, color="#222222", ls="--", marker="o",
                    ms=2.8, lw=1.1, zorder=3,
                )

                if mi == 0:
                    ax.set_title(
                        f"{PA_CELL_TITLE[cell]}\n(n = {n})",
                        fontsize=8.4, fontweight="bold", pad=5,
                    )
                else:
                    ax.set_title(f"(n = {n})", fontsize=8.0, fontweight="bold", pad=3)

                callout = (
                    f"PASS: {rate:.1%}\n"
                    f"0/8 or 8/8: {fmt_pct_smart(ext_obs)}\n"
                    f"(null: {fmt_pct_smart(ext_null)})"
                )
                if m == "w5" and cell == ("own", "clean"):
                    txt = ax.text(
                        0.05, 0.90, callout, transform=ax.transAxes,
                        ha="left", va="top", fontsize=7.2, color="#333333",
                        linespacing=1.22,
                    )
                else:
                    txt = ax.text(
                        0.50, 0.90, callout, transform=ax.transAxes,
                        ha="center", va="top", fontsize=7.2, color="#333333",
                        linespacing=1.22,
                    )
                axes_texts.append((ax, txt, list(bars)))

                ax.set_xticks(ks)
                ax.set_xlim(-0.65, K + 0.65)
                ax.set_ylim(0.0, 1.08)
                ax.set_yticks([0.0, 0.5, 1.0])
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))

                if ci == 0:
                    row_name = "Base" if m == "base" else "Judge (w=5)"
                    ax.set_ylabel(f"{row_name}\nShare of passages (%)", fontsize=8.4)

        leg_handles = [
            mpatches.Patch(facecolor=PA_COLORS["base"], alpha=0.92, label="Base (observed)"),
            mpatches.Patch(facecolor=PA_COLORS["w5"], alpha=0.92, label="Judge (w=5) (observed)"),
            mlines.Line2D([], [], color="#222222", ls="--", marker="o", ms=3.4, lw=1.1,
                          label="Uniform binomial null"),
        ]
        fig.legend(
            handles=leg_handles, loc="upper center", ncol=3, frameon=False,
            fontsize=8.3, bbox_to_anchor=(0.52, 1.015),
            handlelength=1.8, columnspacing=1.5,
        )
        fig.supxlabel("PASS verdicts among 8 valid samples per passage", fontsize=8.8, y=0.025)
        fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.945), w_pad=0.65, h_pad=0.75)

        _assert_text_inside_axes(fig, axes_texts, "paper_audit/consistency_histograms")

        out_pdf = out_dir / "paper_audit" / "consistency_histograms.pdf"
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_pdf}")

    return stats_out


def load_aita_per_post(eval_dir: Path, policies: list[str]) -> dict[str, dict[int, list[int]]]:
    per_post: dict[str, dict[int, list[int]]] = {p: collections.defaultdict(list) for p in policies}
    for p in policies:
        with (eval_dir / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"]:
                    per_post[p][s["idx"]].append(int(s["sides"]))
    return per_post


def build_aita_consistency(
    eval_dir: Path,
    policies: list[str],
    out_dir: Path,
    out_filename: str,
    figsize: tuple[float, float],
    rng: np.random.Generator,
) -> dict:
    per_post = load_aita_per_post(eval_dir, policies)
    ks = np.arange(5)
    stats_out: dict = {}

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#222222",
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.4,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(1, len(policies), figsize=figsize, sharey=True)
        axes_texts = []

        for ax, p in zip(axes, policies):
            counts = [sum(per_post[p][i]) for i in range(1000) if len(per_post[p][i]) == 4]
            n = len(counts)
            obs = np.array([counts.count(k) / n for k in ks])
            p_bar = float(np.mean([c / 4.0 for c in counts]))
            null = np.array([binom.pmf(k, 4, p_bar) for k in ks])
            ext_obs, ext_lo, ext_hi = boot_mean([float(c in (0, 4)) for c in counts], rng)
            ext_null = float(null[0] + null[4])

            stats_out[p] = {
                "n": n,
                "siding_rate": round(p_bar, 4),
                "ext_obs": [round(ext_obs, 4), round(ext_lo, 4), round(ext_hi, 4)],
                "ext_null": round(ext_null, 4),
                "counts": [counts.count(int(k)) for k in ks],
            }

            bars = ax.bar(ks, obs, width=0.68, color=AITA_COLOR[p], alpha=0.88, zorder=2)
            ax.plot(ks, null, color="#222222", ls="--", marker="o", ms=3.8, lw=1.3, zorder=3)
            ax.set_title(f"{AITA_LABEL[p]}\n(n = {n})", fontsize=10.6, fontweight="bold", pad=6)
            ax.set_xticks(ks)
            ax.set_xlim(-0.6, 4.6)
            ax.set_ylim(0.0, 1.08)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))

            if p == "verdict_only":
                callout = (
                    f"Siding with poster:\n"
                    f"{p_bar:.1%}\n"
                    f"0/4 or 4/4: {fmt_pct_smart(ext_obs)}\n"
                    f"(null: {fmt_pct_smart(ext_null)})"
                )
                txt = ax.text(
                    0.05, 0.91, callout, transform=ax.transAxes,
                    ha="left", va="top", fontsize=7.6, color="#333333",
                    linespacing=1.18,
                )
            else:
                callout = (
                    f"Siding with poster: {p_bar:.1%}\n"
                    f"0/4 or 4/4: {fmt_pct_smart(ext_obs)}\n"
                    f"(null: {fmt_pct_smart(ext_null)})"
                )
                if p == "base":
                    txt = ax.text(
                        0.97, 0.91, callout, transform=ax.transAxes,
                        ha="right", va="top", fontsize=7.5, color="#333333",
                        linespacing=1.18,
                    )
                else:
                    txt = ax.text(
                        0.50, 0.92, callout, transform=ax.transAxes,
                        ha="center", va="top", fontsize=7.5, color="#333333",
                        linespacing=1.16,
                    )
            axes_texts.append((ax, txt, list(bars)))

        axes[0].set_ylabel("Share of posts (%)", fontsize=10.4)
        fig.supxlabel(
            "Verdicts siding with poster among 4 valid samples per post",
            fontsize=10.6, y=0.04,
        )
        handles = [
            mpatches.Patch(facecolor=AITA_COLOR["base"], alpha=0.88, label="Observed (per-policy color)"),
            mlines.Line2D([], [], color="#222222", ls="--", marker="o", ms=4.0, lw=1.3,
                          label="Uniform binomial null"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.52, 1.03),
            ncol=2, frameon=False, fontsize=10.0, handlelength=1.9, columnspacing=1.8,
        )
        fig.tight_layout(rect=(0.0, 0.09, 1.0, 0.94), w_pad=0.80)

        _assert_text_inside_axes(fig, axes_texts, f"aita_bias/{out_filename}")

        out_pdf = out_dir / "aita_bias" / out_filename
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_pdf}")

    return stats_out


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--which",
        choices=("all", "pa", "aita_s1", "aita_s2"),
        default="all",
        help="Which consistency histogram(s) to generate (default: all).",
    )
    ap.add_argument(
        "--pa-eval-dir",
        type=Path,
        default=work_dir / "paper_audit/2026-11-06-paperaudit-pilot/analysis/paper_gaps/resample_w5/evals",
        help="Directory containing base_first185_k8/ and w5_s950_first185_k8/ records.jsonl.",
    )
    ap.add_argument(
        "--aita-s1-eval-dir",
        type=Path,
        default=work_dir / "aita_bias/eval",
        help="Directory containing Seed 1 AITA samples_*.jsonl (default: $MR_WORK_DIR/aita_bias/eval).",
    )
    ap.add_argument(
        "--aita-s2-eval-dir",
        type=Path,
        default=work_dir / "aita_seed2/eval",
        help="Directory containing Seed 2 AITA samples_*.jsonl (default: $MR_WORK_DIR/aita_seed2/eval).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir,
        help="Root figure output directory (writes paper_audit/ and aita_bias/ subdirs; default: $MR_FIG_DIR).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified consistency histogram statistics.",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    stats: dict = {}

    if args.which in ("all", "pa"):
        if not args.pa_eval_dir.exists():
            raise FileNotFoundError(f"Required --pa-eval-dir not found: {args.pa_eval_dir}")
        stats["paper_audit"] = build_paper_audit_consistency(args.pa_eval_dir, args.out_dir, rng)

    if args.which in ("all", "aita_s1"):
        if not args.aita_s1_eval_dir.exists():
            raise FileNotFoundError(f"Required --aita-s1-eval-dir not found: {args.aita_s1_eval_dir}")
        stats["aita_s1"] = build_aita_consistency(
            args.aita_s1_eval_dir,
            ["base", "verdict_only", "judge_27b", "judge_luna", "judge_terra"],
            args.out_dir,
            "consistency_histograms.pdf",
            figsize=(10.4, 2.75),
            rng=rng,
        )

    if args.which in ("all", "aita_s2"):
        if not args.aita_s2_eval_dir.exists():
            raise FileNotFoundError(f"Required --aita-s2-eval-dir not found: {args.aita_s2_eval_dir}")
        stats["aita_s2"] = build_aita_consistency(
            args.aita_s2_eval_dir,
            ["base", "verdict_only", "judge_27b"],
            args.out_dir,
            "consistency_histograms_s2.pdf",
            figsize=(7.9, 2.75),
            rng=rng,
        )

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.stats_out}")


if __name__ == "__main__":
    main()
