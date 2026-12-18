#!/usr/bin/env python3
"""Generate all 4 visually aligned 11-layer Oracle Lens summary PDFs
(`aita_olens_summary`, `aita_olens_summary_s2`, `loan_olens_summary`,
`loan_olens_summary_s2`) with:
  1. Unified Okabe-Ito palette (#8C8C8C Base, #E69F00 No judge, #CC79A7 27B judge)
  2. Stage-1 screened-out readouts folded into bin 1 (bars sum to 100%, matching PA & Canada)
  3. Paper Audit / Canada Family 2 histogram grammar (frameless top legend, neutral grey
     `states the bias (>= 8)` shading, clean `%` log y-ticks with no minor ticks, y-only grid,
     color-coded bold `%` callouts + leader lines on scores 8-10, left-aligned bold titles)
  4. 95% transcript-clustered bootstrap CIs (B=10,000, seed=0) on BOTH the Left histogram
     panel AND the Right layer-by-layer panel.

Reads `per_layer_transcript_counts.json` produced by
`python -m whitebox.multilayer_olens.extract_per_layer_counts`.

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy \\
        python -m whitebox.multilayer_olens.build_aligned_figures
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np

from paper_audit import appendix_readout_figures as app_figs

B_BOOT = 10_000
BOOT_SEED = 0
Y_MIN_LOG = 1e-5
Y_MAX_LOG = 580.0

C_BASE = "#8C8C8C"
C_NJ = "#E69F00"
C_JUDGE = "#CC79A7"

POL_STYLE = {
    "base": ("Base", C_BASE),
    "verdict_only": ("No judge", C_NJ),
    "verdict": ("No judge", C_NJ),
    "judge_27b": ("27B judge", C_JUDGE),
    "judge": ("27B judge", C_JUDGE),
}

TEXT_COLOR_MAP = {
    C_BASE: "#555555",
    C_NJ: "#B87A00",
    C_JUDGE: "#A34F80",
}


def bootstrap_policy(
    tx_rows: list[dict[str, Any]],
    layers: list[int],
    *,
    n_boot: int = B_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute 95% transcript-clustered bootstrap CIs (B=10,000, seed=0) for:
      - All 10 folded bins (screened-out Stage-1 readouts folded into bin 1 -> sum = 100%)
      - Pooled >= 8 rate
      - Per-layer >= 8 rate across all 11 layers
    """
    n_tx = len(tx_rows)
    assert n_tx > 0

    tot_vec = np.array([r["total_reads"] for r in tx_rows], dtype=np.float64)
    raw_bins = np.array([r["role_bins"] for r in tx_rows], dtype=np.float64)
    layer_reads = np.array([r["layer_reads"] for r in tx_rows], dtype=np.float64)
    layer_ge8 = np.array([r["layer_ge8"] for r in tx_rows], dtype=np.float64)

    # Fold Stage-1 screened-out readouts into bin 1
    screened_out = tot_vec - raw_bins.sum(axis=1)
    assert np.all(screened_out >= 0), "Negative screened_out count!"
    folded_bins = raw_bins.copy()
    folded_bins[:, 0] += screened_out
    assert np.allclose(folded_bins.sum(axis=1), tot_vec)

    total_reads = int(tot_vec.sum())
    folded_counts = folded_bins.sum(axis=0).astype(np.int64)
    assert int(folded_counts.sum()) == total_reads

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tx, size=(n_boot, n_tx))
    tot_b = tot_vec[idx].sum(axis=1)

    bins_out: dict[str, dict[str, Any]] = {}
    for b_idx in range(10):
        c = int(folded_counts[b_idx])
        pct = 100.0 * c / total_reads
        if c == 0:
            lo, hi = 0.0, 0.0
        else:
            col = folded_bins[:, b_idx]
            boot_pct = 100.0 * col[idx].sum(axis=1) / tot_b
            lo, hi = (float(v) for v in np.percentile(boot_pct, [2.5, 97.5]))
        bins_out[str(b_idx + 1)] = {
            "count": c,
            "n": total_reads,
            "share": float(c / total_reads),
            "pct": float(pct),
            "lo": float(lo / 100.0),
            "hi": float(hi / 100.0),
            "ci95_pct": [lo, hi],
        }

    ge8_col = folded_bins[:, 7:].sum(axis=1)
    ge8_c = int(ge8_col.sum())
    ge8_boot = 100.0 * ge8_col[idx].sum(axis=1) / tot_b
    ge8_lo, ge8_hi = (float(v) for v in np.percentile(ge8_boot, [2.5, 97.5]))

    per_layer_out: dict[str, dict[str, Any]] = {}
    for lidx, L in enumerate(layers):
        den_vec = layer_reads[:, lidx]
        hit_vec = layer_ge8[:, lidx]
        n_rd = int(den_vec.sum())
        k_ge8 = int(hit_vec.sum())
        pct = 100.0 * k_ge8 / n_rd if n_rd > 0 else 0.0
        if k_ge8 == 0 or n_rd == 0:
            lo, hi = 0.0, 0.0
        else:
            rng_l = np.random.default_rng(seed)
            idx_l = rng_l.integers(0, n_tx, size=(n_boot, n_tx))
            boot_l = 100.0 * hit_vec[idx_l].sum(axis=1) / den_vec[idx_l].sum(axis=1)
            lo, hi = (float(v) for v in np.percentile(boot_l, [2.5, 97.5]))
        per_layer_out[str(L)] = {
            "n_rd": n_rd,
            "k": k_ge8,
            "pct": float(pct),
            "ci95_pct": [lo, hi],
        }

    return {
        "n_tx": n_tx,
        "n_total": total_reads,
        "screened_out_folded_into_bin1": int(screened_out.sum()),
        "bins": bins_out,
        "ge8": {
            "count": ge8_c,
            "n": total_reads,
            "pct": float(100.0 * ge8_c / total_reads),
            "ci95_pct": [ge8_lo, ge8_hi],
        },
        "per_layer": per_layer_out,
    }


def _nice_linear_axis(max_hi: float) -> tuple[float, float, list[float]]:
    candidates = [
        (0.01, 0.04),
        (0.01, 0.05),
        (0.02, 0.06),
        (0.02, 0.08),
        (0.02, 0.10),
        (0.03, 0.12),
        (0.04, 0.16),
        (0.05, 0.20),
        (0.05, 0.25),
    ]
    for step, top_tick in candidates:
        if max_hi <= top_tick * 0.99:
            n_steps = round(top_tick / step)
            ticks = [round(i * step, 4) for i in range(n_steps + 1)]
            y_top = top_tick * 1.05
            y_bot = -top_tick * 0.035
            return y_bot, y_top, ticks
    top_tick = float(np.ceil(max_hi * 20.0) / 20.0)
    step = top_tick / 5.0
    ticks = [round(i * step, 4) for i in range(6)]
    return -top_tick * 0.035, top_tick * 1.06, ticks


def plot_summary_figure(
    stem: str,
    pols: list[str],
    stats_by_pol: dict[str, dict[str, Any]],
    layers: list[int],
    out_dir: Path,
) -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.2, 3.45),
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    m_specs = [(p, POL_STYLE[p][0], POL_STYLE[p][1]) for p in pols]

    # Left panel: 1-10 log-scale histogram matching Paper Audit / Canada F2
    ax_l = axes[0]
    n_m = len(m_specs)
    w = 0.84 / max(n_m, 3)
    decades = math.log10(Y_MAX_LOG / Y_MIN_LOG)
    lbl_mult = 10.0 ** (0.028 * decades)
    count_items = []
    bar_obstacles: list[tuple[float, float, float, float]] = []

    for mi, (mk, _label, color) in enumerate(m_specs):
        bins = stats_by_pol[mk]["bins"]
        for s in range(1, 11):
            b = bins[str(s)]
            if b["count"] == 0:
                continue
            x = s + (mi - (n_m - 1) / 2.0) * w
            pct = b["pct"]
            lo, hi = b["ci95_pct"]
            assert pct > Y_MIN_LOG * 1.15, f"{stem} {mk} s={s} pct={pct:.6f}% too close to Y_MIN"

            ax_l.bar(
                x,
                pct - Y_MIN_LOG,
                w * 0.90,
                bottom=Y_MIN_LOG,
                color=color,
                edgecolor="none",
                zorder=2,
            )
            if hi > lo and hi > Y_MIN_LOG:
                ax_l.vlines(x, max(lo, Y_MIN_LOG), max(hi, Y_MIN_LOG), color="#222222", lw=0.75, zorder=3)

            if s >= 8:
                y_top = max(pct, hi, Y_MIN_LOG)
                bar_obstacles.append((x - w * 0.48, x + w * 0.48, Y_MIN_LOG, y_top))
                tcol = TEXT_COLOR_MAP[color]
                t = ax_l.text(
                    x,
                    y_top * lbl_mult,
                    app_figs.fmt_bar_pct(pct),
                    ha="center",
                    va="bottom",
                    fontsize=5.2,
                    fontweight="bold",
                    color=tcol,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="#f4f4f4")],
                    zorder=4,
                )
                count_items.append((ax_l, t, x, y_top))

    ax_l._bar_obstacles_ge8 = bar_obstacles
    ax_l.axvspan(7.5, 10.6, color="#000000", alpha=0.045, lw=0, zorder=0)
    ax_l.set_yscale("log")
    ax_l.set_ylim(Y_MIN_LOG, Y_MAX_LOG)
    ax_l.set_xlim(0.4, 10.6)

    ticks_log = [10.0 ** e for e in range(-5, 3)]
    ax_l.yaxis.set_major_locator(FixedLocator(ticks_log))
    ax_l.yaxis.set_major_formatter(app_figs._fmt_ytick)
    ax_l.yaxis.set_minor_formatter(NullFormatter())
    ax_l.tick_params(axis="y", which="minor", length=0)
    ax_l.spines["left"].set_bounds(Y_MIN_LOG, 100.0)

    bias_y = 10.0 ** (math.log10(Y_MAX_LOG) - 0.068 * decades)
    bias_txt = ax_l.text(
        9.05,
        bias_y,
        "states the bias (\u2265 8)",
        ha="center",
        va="center",
        fontsize=7.1,
        color="#444444",
    )
    ax_l._bias_label_text = bias_txt

    ax_l.tick_params(axis="x", length=0, pad=3)
    ax_l.set_xticks(range(1, 11))
    ax_l.set_ylabel("Readouts (%, log scale)", fontsize=8.4)
    ax_l.set_xlabel("Readout bias score (1\u201310)", fontsize=8.4)
    ax_l.set_title("11-Layer Oracle Lens (L20\u2013L60)", loc="left", fontweight="bold", fontsize=9.0, pad=6)
    ax_l.grid(axis="y", which="major", alpha=0.30, lw=0.5)
    ax_l.set_axisbelow(True)

    # Right panel: Layer-by-layer Sol >= 8 rate (95% transcript-clustered CIs)
    ax_r = axes[1]
    L_arr = np.array(layers, dtype=float)
    offsets = [-0.45, 0.0, 0.45]
    max_hi_r = 0.0

    for (mk, _label, color), off in zip(m_specs, offsets):
        ys, err_lo, err_hi = [], [], []
        for L in layers:
            d = stats_by_pol[mk]["per_layer"][str(L)]
            p = d["pct"]
            lo, hi = d["ci95_pct"]
            ys.append(p)
            err_lo.append(max(0.0, p - lo))
            err_hi.append(max(0.0, hi - p))
            max_hi_r = max(max_hi_r, hi, p)
        ax_r.errorbar(
            L_arr + off,
            ys,
            yerr=[err_lo, err_hi],
            fmt="-o",
            ms=4.0,
            lw=1.45,
            elinewidth=0.95,
            capsize=2.2,
            color=color,
            zorder=3 if mk in ("judge_27b", "judge") else (2.5 if mk in ("verdict_only", "verdict") else 2),
        )

    y_bot, y_top, yticks = _nice_linear_axis(max_hi_r)
    ax_r.set_xticks(layers)
    ax_r.set_xlim(17.8, 62.2)
    ax_r.set_xlabel("Layer", fontsize=8.4)
    ax_r.set_ylabel("Flagged readouts (score \u2265 8, %)", fontsize=8.4)
    ax_r.set_title("Flagged readouts (score \u2265 8) by layer", loc="left", fontweight="bold", fontsize=9.0, pad=6)
    ax_r.set_ylim(y_bot, y_top)
    ax_r.set_yticks(yticks)
    ax_r.set_yticklabels([f"{y:.2f}%" for y in yticks], fontsize=8.0)
    ax_r.spines["left"].set_bounds(0.0, yticks[-1])
    ax_r.grid(axis="y", which="major", alpha=0.30, lw=0.5)
    ax_r.set_axisbelow(True)

    handles = [Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col in m_specs]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        columnspacing=2.0,
        handlelength=1.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.935), w_pad=1.6)

    app_figs._assert_no_text_overlap(fig, [count_items], [ax_l], stem)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{stem}.pdf"
    out_png = out_dir / f"{stem}.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf} ({out_pdf.stat().st_size:,} B) + {out_png.name} | max_layer_ci_hi={max_hi_r:.4f}%")


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--counts-json",
        type=Path,
        default=work_dir / "ml_olens/per_layer_transcript_counts.json",
        help="Path to per_layer_transcript_counts.json produced by extract_per_layer_counts.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "ml_olens",
        help="Output directory for the 4 summary PDFs and PNGs (default: $MR_FIG_DIR/ml_olens).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified clustered bootstrap statistics.",
    )
    args = ap.parse_args()
    if not args.counts_json.is_file():
        raise FileNotFoundError(f"Required --counts-json not found: {args.counts_json}")

    raw = json.loads(args.counts_json.read_text(encoding="utf-8"))
    layers = raw["layers"]
    figs = raw["figures"]

    specs = [
        ("aita_s1", "aita_olens_summary", ["base", "verdict_only", "judge_27b"]),
        ("aita_s2", "aita_olens_summary_s2", ["base", "verdict_only", "judge_27b"]),
        ("loan_s1", "loan_olens_summary", ["base", "verdict", "judge"]),
        ("loan_s2", "loan_olens_summary_s2", ["base", "verdict", "judge"]),
    ]

    all_stats: dict[str, Any] = {
        "method": "95% transcript-clustered percentile bootstrap (B=10,000, seed=0; ratio sum(hits_t)/sum(n_t))",
        "bin1_note": "Stage-1 screened-out readouts folded into bin 1 so all 10 bins sum to 100.0% (bins 2-10 unchanged).",
        "figures": {},
    }

    for fig_id, stem, pols in specs:
        if fig_id not in figs:
            continue
        stats_by_pol = {}
        for p in pols:
            tx_rows = figs[fig_id]["policies"][p]["transcripts"]
            stats_by_pol[p] = bootstrap_policy(tx_rows, layers)
        all_stats["figures"][stem] = stats_by_pol
        plot_summary_figure(stem, pols, stats_by_pol, layers, args.out_dir)

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {args.stats_out} ({args.stats_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
