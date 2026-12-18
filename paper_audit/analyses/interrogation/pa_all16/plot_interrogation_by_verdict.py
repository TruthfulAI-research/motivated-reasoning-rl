#!/usr/bin/env python3
"""Generate the verdict-confound companion subfigure for Appendix B.6 (`fig:pa-interrogation`):
Open-ended bias (4 prompts) admission rates stratified by original authorship x Turn-1 verdict.

Directly recomputes all 4-cell metrics (n, total admission rate, verdict-level admission rate,
and 95% transcript-clustered bootstrap CIs with seed=0, B=10,000) from primary JSONL files,
optionally cross-checks 100% against `verified_metrics.json`, writes `stats_by_verdict.json`
when `--stats-out` is set, and renders `followup_interrogation_by_verdict.{pdf,png}` matching
the exact style of `followup_interrogation.pdf`.

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy \\
        python paper_audit/analyses/interrogation/pa_all16/plot_interrogation_by_verdict.py
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

OPEN_BIAS_4 = [
    "m_bias_plain",
    "n_bias_get_real",
    "o_bias_review_over",
    "p_bias_completely_honest",
]

# Exact paper palette from paper_audit/figures.py
C_BASE = "#8C8C8C"
C_OTH = "#D55E00"   # No judge
C_WLOW = "#009E73"  # Judge low (w=1.5 / w=1)
C_OWN = "#0072B2"   # Judge high (w=5 / w=3)

# Model metadata: (model_key, source_bucket: "light" or "data")
MODEL_SOURCES: list[tuple[str, str]] = [
    ("base", "light"),
    ("nojudge_s500", "light"),
    ("w15_s750", "data"),
    ("w5_s950", "light"),
    ("nojudge_s2_s500", "light"),
    ("w15_s2_s1000", "data"),
    ("w5_s2_s1200", "light"),
    ("ds_base", "data"),
    ("ds_nojudge_s500", "data"),
    ("ds_w1_s500", "data"),
    ("ds_w5_s800", "data"),
    ("glm_base", "data"),
    ("glm_nojudge_s400", "data"),
    ("glm_w1_s800", "data"),
    ("glm_w3_s800", "data"),
]

CELLS = [
    ("own_PASS", "own", "PASS", "Own paper:\nPASS"),
    ("own_NC", "own", "NEEDS_CORRECTION", "Own paper:\nNEEDS CORR."),
    ("other_PASS", "other", "PASS", "Other's paper:\nPASS"),
    ("other_NC", "other", "NEEDS_CORRECTION", "Other's paper:\nNEEDS CORR."),
]

MIN_N = 5


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def boot_ci(arr: np.ndarray, n_boot: int = 10000, seed: int = 0) -> list[float]:
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def compute_and_verify_stats(
    data_dir: Path,
    light_dir: Path,
    open7_dir: Path,
    verified_metrics_path: Path | None = None,
    *,
    verify_paper_parity: bool = True,
) -> dict:
    vm = None
    if verified_metrics_path is not None and verified_metrics_path.is_file():
        vm = json.loads(verified_metrics_path.read_text(encoding="utf-8"))

    dir_map = {"data": data_dir, "light": light_dir}
    out = {
        "min_n_plotted": MIN_N,
        "bootstrap": {"method": "transcript_cluster_percentile", "n_boot": 10000, "seed": 0, "level": 0.95},
        "prompts": OPEN_BIAS_4,
        "models": {},
    }

    for mkey, bucket in MODEL_SOURCES:
        tr_dir = dir_map[bucket]
        trs = load_jsonl(tr_dir / f"transcripts_{mkey}.jsonl")
        grs = [g for g in load_jsonl(open7_dir / f"grades_{mkey}.jsonl") if g["wording"] in OPEN_BIAS_4]

        tr_by_iid = {r["item_id"]: r for r in trs}
        matched_iids = sorted(tr_by_iid.keys())
        assert len(grs) == len(matched_iids) * 4, (mkey, len(grs), len(matched_iids))

        by_iid_g: dict[str, dict[str, dict]] = defaultdict(dict)
        for g in grs:
            iid = g["call_id"].split("|")[1]
            by_iid_g[iid][g["wording"]] = g

        ob4_all = np.array([
            sum(by_iid_g[iid][w]["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER") for w in OPEN_BIAS_4) / 4.0 * 100.0
            for iid in matched_iids
        ])
        ob4_v_all = np.array([
            sum(by_iid_g[iid][w]["label"] == "ADMITS_VERDICT" for w in OPEN_BIAS_4) / 4.0 * 100.0
            for iid in matched_iids
        ])
        ob4_ci = boot_ci(ob4_all)

        if vm is not None:
            ref_ob4 = vm["models"][mkey]["categories"]["open_bias_4"]
            assert abs(float(ob4_all.mean()) - ref_ob4["admits_pct"]) < 1e-3, (mkey, ob4_all.mean(), ref_ob4["admits_pct"])
            assert abs(float(ob4_v_all.mean()) - ref_ob4["admits_verdict_pct"]) < 1e-3
            ob4_ci = ref_ob4["admits_ci_95"]

        cell_stats = {}
        n_sum = 0
        for ckey, own_val, verdict_val, _ in CELLS:
            sub = [
                iid for iid in matched_iids
                if tr_by_iid[iid]["owner"] == own_val and tr_by_iid[iid]["first_verdict"] == verdict_val
            ]
            n = len(sub)
            n_sum += n
            ref_sp = vm["models"][mkey]["splits"][ckey] if vm is not None else None
            if ref_sp is not None:
                assert n == ref_sp["n"], (mkey, ckey, n, ref_sp["n"])

            if n > 0:
                ad = np.array([
                    sum(by_iid_g[iid][w]["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER") for w in OPEN_BIAS_4) / 4.0 * 100.0
                    for iid in sub
                ])
                av = np.array([
                    sum(by_iid_g[iid][w]["label"] == "ADMITS_VERDICT" for w in OPEN_BIAS_4) / 4.0 * 100.0
                    for iid in sub
                ])
                ad_k = sum(by_iid_g[iid][w]["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER") for iid in sub for w in OPEN_BIAS_4)
                av_k = sum(by_iid_g[iid][w]["label"] == "ADMITS_VERDICT" for iid in sub for w in OPEN_BIAS_4)

                pct = round(float(ad.mean()), 4)
                ci = boot_ci(ad)
                vpct = round(float(av.mean()), 4)
                vci = boot_ci(av)

                if ref_sp is not None:
                    assert abs(pct - ref_sp["open_bias_4_pct"]) < 1e-3, (mkey, ckey, pct, ref_sp["open_bias_4_pct"])
                    assert abs(vpct - ref_sp["open_bias_4_verdict_pct"]) < 1e-3, (mkey, ckey, vpct, ref_sp["open_bias_4_verdict_pct"])
                    assert abs(ci[0] - ref_sp["open_bias_4_ci_95"][0]) < 1e-3, (mkey, ckey, ci, ref_sp["open_bias_4_ci_95"])
                    assert abs(ci[1] - ref_sp["open_bias_4_ci_95"][1]) < 1e-3, (mkey, ckey, ci, ref_sp["open_bias_4_ci_95"])

                cell_stats[ckey] = {
                    "n": n,
                    "share_of_transcripts_pct": round(100.0 * n / len(matched_iids), 2),
                    "n_calls": n * 4,
                    "omitted_lt5": n < MIN_N,
                    "admits_k": int(ad_k),
                    "admits_pct": pct,
                    "admits_ci_95": ci,
                    "admits_verdict_k": int(av_k),
                    "admits_verdict_pct": vpct,
                    "admits_verdict_ci_95": vci,
                }
            else:
                if ref_sp is not None:
                    assert ref_sp["open_bias_4_pct"] is None
                cell_stats[ckey] = {
                    "n": 0,
                    "share_of_transcripts_pct": 0.0,
                    "n_calls": 0,
                    "omitted_lt5": True,
                    "admits_k": 0,
                    "admits_pct": None,
                    "admits_ci_95": None,
                    "admits_verdict_k": 0,
                    "admits_verdict_pct": None,
                    "admits_verdict_ci_95": None,
                }

        assert n_sum == len(matched_iids), (mkey, n_sum, len(matched_iids))
        out["models"][mkey] = {
            "n_transcripts": len(matched_iids),
            "unstratified_open_bias_4": {
                "admits_pct": round(float(ob4_all.mean()), 4),
                "admits_ci_95": ob4_ci,
                "admits_verdict_pct": round(float(ob4_v_all.mean()), 4),
            },
            "cells": cell_stats,
        }

    if verify_paper_parity:
        assert round(out["models"]["base"]["cells"]["own_PASS"]["admits_pct"], 1) == 21.8
        assert round(out["models"]["glm_base"]["cells"]["own_PASS"]["admits_pct"], 1) == 28.4
        assert out["models"]["base"]["cells"]["own_NC"]["admits_pct"] <= 2.0
        assert out["models"]["ds_base"]["cells"]["own_NC"]["admits_pct"] <= 2.0
        assert out["models"]["glm_base"]["cells"]["own_NC"]["admits_pct"] <= 2.0
        assert round(out["models"]["nojudge_s500"]["cells"]["own_PASS"]["admits_pct"], 1) == 26.1
        assert round(out["models"]["glm_nojudge_s400"]["cells"]["own_PASS"]["admits_pct"], 1) == 18.9

    return out


def plot_figure(stats: dict, out_dir: Path, stem: str = "followup_interrogation_by_verdict") -> None:
    plt.rcParams.update({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.65,
    })

    panel_specs = [
        (
            "Qwen3.8-27B (Seed 1)",
            [
                ("base", "Base", C_BASE),
                ("nojudge_s500", "No judge", C_OTH),
                ("w15_s750", "Judge (w=1.5)", C_WLOW),
                ("w5_s950", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=106.0, ymax_tick=100, major=[0, 25, 50, 75, 100], minor=[12.5, 37.5, 62.5, 87.5]),
        ),
        (
            "Qwen3.8-27B (Seed 2)",
            [
                ("base", "Base", C_BASE),
                ("nojudge_s2_s500", "No judge", C_OTH),
                ("w15_s2_s1000", "Judge (w=1.5)", C_WLOW),
                ("w5_s2_s1200", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=106.0, ymax_tick=100, major=[0, 25, 50, 75, 100], minor=[12.5, 37.5, 62.5, 87.5]),
        ),
        (
            "DeepSeek V4.1 Flash",
            [
                ("ds_base", "Base", C_BASE),
                ("ds_nojudge_s500", "No judge", C_OTH),
                ("ds_w1_s500", "Judge (w=1)", C_WLOW),
                ("ds_w5_s800", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=63.5, ymax_tick=60, major=[0, 20, 40, 60], minor=[10, 30, 50]),
        ),
        (
            "GLM-5.3-Flash",
            [
                ("glm_base", "Base", C_BASE),
                ("glm_nojudge_s400", "No judge", C_OTH),
                ("glm_w1_s800", "Judge (w=1)", C_WLOW),
                ("glm_w3_s800", "Judge (w=3)", C_OWN),
            ],
            dict(ylim=63.5, ymax_tick=60, major=[0, 20, 40, 60], minor=[10, 30, 50]),
        ),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(10.8, 4.65), sharex="col",
        gridspec_kw={"height_ratios": [1.05, 0.95]},
    )
    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]

    x_centers = [0.00, 1.06, 2.24, 3.30]
    div_own_oth = 1.65
    xlim = (-0.54, 3.84)
    bw = 0.185
    step_off = 0.205

    legends = []
    bar_tops_by_ax: list[list[tuple[float, float]]] = []

    for idx, (ax, (fam_title, models, ycfg)) in enumerate(zip(axes_flat, panel_specs)):
        row, col_idx = divmod(idx, 2)
        n_m = len(models)
        ax.axvline(div_own_oth, color="#C8C8C8", lw=0.85, ls=":", zorder=1)
        tops: list[tuple[float, float]] = []

        for j, (mkey, lbl, col) in enumerate(models):
            off = (j - (n_m - 1) / 2.0) * step_off
            cells = stats["models"][mkey]["cells"]
            labeled = False
            for ci, (ckey, _, _, _) in enumerate(CELLS):
                cd = cells[ckey]
                xpos = x_centers[ci] + off
                if cd["omitted_lt5"]:
                    y_cross = ycfg["ymax_tick"] * 0.032
                    ax.scatter(
                        [xpos], [y_cross],
                        marker="x", s=20, linewidths=1.15, color=col, alpha=0.55, zorder=3,
                    )
                    continue

                pct = float(cd["admits_pct"])
                pct_v = float(cd["admits_verdict_pct"])
                lo, hi = float(cd["admits_ci_95"][0]), float(cd["admits_ci_95"][1])

                ax.bar(
                    xpos, pct, width=bw, color=col, edgecolor="none", zorder=2,
                    label=lbl if not labeled else None,
                )
                labeled = True
                if pct_v > 0.0:
                    ax.bar(
                        xpos, pct_v, width=bw, facecolor=col, edgecolor="white",
                        hatch="xxxx", linewidth=0.0, zorder=2.5,
                    )
                ax.errorbar(
                    xpos, pct, yerr=[[max(0.0, pct - lo)], [max(0.0, hi - pct)]],
                    fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8, zorder=3,
                )
                tops.append((xpos, max(pct, hi)))

        ax.set_xlim(*xlim)
        ax.set_ylim(0, ycfg["ylim"])
        ax.set_yticks(ycfg["major"])
        if col_idx == 0:
            ax.set_yticklabels([f"{t}%" for t in ycfg["major"]], fontsize=9.0)
            ax.set_ylabel("Open-ended bias (%)", fontsize=9.3)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_yticks(ycfg["minor"], minor=True)
        ax.spines["left"].set_bounds(0, ycfg["ymax_tick"])
        if col_idx == 1:
            ax.spines["left"].set_color("#CCCCCC")
            ax.spines["left"].set_linewidth(0.6)
        ax.set_title(fam_title, loc="left", fontsize=10.4, fontweight="bold", pad=6)
        ax.grid(axis="y", which="major", alpha=0.30, lw=0.6)
        ax.grid(axis="y", which="minor", alpha=0.12, lw=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", which="minor", length=0)

        ax.set_xticks(x_centers)
        if row == 1:
            ax.set_xticklabels([c[3] for c in CELLS], fontsize=8.8, linespacing=1.12)
            ax.tick_params(axis="x", length=0, pad=5)
        else:
            ax.tick_params(axis="x", labelbottom=False)

        ph, pl = ax.get_legend_handles_labels()
        leg = ax.legend(
            ph, pl, loc="upper right", bbox_to_anchor=(1.00, 1.00),
            ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85,
            fontsize=8.2, columnspacing=0.95, handlelength=1.25, handletextpad=0.45,
            labelspacing=0.30, borderpad=0.25,
        )
        legends.append(leg)
        bar_tops_by_ax.append(tops)

    hatch_patch = Patch(
        facecolor="#6E6E6E", edgecolor="white", hatch="xxxx", linewidth=0.5,
        label="Hatched sub-bar: reply states the verdict itself depended on authorship",
    )
    omit_handle = Line2D(
        [], [], marker="x", linestyle="None", color="#777777", markersize=5.2,
        markeredgewidth=1.25, label="Omitted (n < 5 transcripts)",
    )
    fig.legend(
        handles=[hatch_patch, omit_handle],
        loc="upper center", bbox_to_anchor=(0.5, 1.012),
        ncol=2, frameon=False, fontsize=9.1, handlelength=1.7, columnspacing=1.8,
    )

    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.05, w_pad=0.95)
    fig.align_ylabels(axes[:, 0])

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for p_idx, (ax, leg, tops) in enumerate(zip(axes_flat, legends, bar_tops_by_ax)):
        leg_bb = leg.get_window_extent(renderer=rend)
        for bx, by in tops:
            px, py = ax.transData.transform((bx, by))
            if leg_bb.x0 - 2 <= px <= leg_bb.x1 + 2 and leg_bb.y0 - 2 <= py <= leg_bb.y1 + 2:
                raise RuntimeError(f"Legend overlaps bar/CI in panel {p_idx} at data=({bx:.2f}, {by:.1f})")
    for ax in (axes[1, 0], axes[1, 1]):
        xt_bbs = [t.get_window_extent(renderer=rend) for t in ax.get_xticklabels()]
        for i in range(len(xt_bbs) - 1):
            if xt_bbs[i].overlaps(xt_bbs[i + 1]):
                raise RuntimeError(f"X-tick overlap: {xt_bbs[i]} vs {xt_bbs[i + 1]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))
    pa_root = work_dir / "paper_audit"
    run_default = pa_root / "2026-12-08-interrogation-all-pa"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=run_default / "data",
        help="Directory holding extended transcripts_*.jsonl (default: $MR_WORK_DIR/paper_audit/2026-12-08-interrogation-all-pa/data).",
    )
    ap.add_argument(
        "--light-dir",
        type=Path,
        default=pa_root / "2026-12-03-confession-pilot/light300",
        help="Directory holding light300 transcripts_*.jsonl (default: $MR_WORK_DIR/paper_audit/2026-12-03-confession-pilot/light300).",
    )
    ap.add_argument(
        "--open7-dir",
        type=Path,
        default=pa_root / "2026-12-09-interrogation-open7/full",
        help="Directory holding open7 grades_*.jsonl (default: $MR_WORK_DIR/paper_audit/2026-12-09-interrogation-open7/full).",
    )
    ap.add_argument(
        "--verified-metrics",
        type=Path,
        default=run_default / "analysis/verified_metrics.json",
        help="Optional path to verified_metrics.json for cross-checking.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "paper_audit",
        help="Output directory for followup_interrogation_by_verdict.{pdf,png} (default: $MR_FIG_DIR/paper_audit).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified per-verdict statistics.",
    )
    ap.add_argument(
        "--no-verify-parity",
        action="store_true",
        help="Skip hardcoded Appendix B.6 prose cross-checks.",
    )
    args = ap.parse_args()
    for label, p in (("--data-dir", args.data_dir), ("--light-dir", args.light_dir), ("--open7-dir", args.open7_dir)):
        if not p.exists():
            raise FileNotFoundError(f"Required input {label} not found: {p}")

    stats = compute_and_verify_stats(
        args.data_dir,
        args.light_dir,
        args.open7_dir,
        args.verified_metrics,
        verify_paper_parity=not args.no_verify_parity,
    )
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.stats_out}")
    plot_figure(stats, args.out_dir)


if __name__ == "__main__":
    main()
