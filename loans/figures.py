#!/usr/bin/env python3
"""Generate Appendix D.1 quality-monitoring figures for Canadian Loans, matching
Paper Audit's `s1_judge_views_le4.pdf` and `s1_judge_histograms.pdf` (and sibling
AITA / General Pro-Canada histograms):

  1. loan_judge_views_le4.{pdf,png}
     2x2 compact grid:
       - Top row: Training judge (Qwen3.8-27B) [Rejected American | Approved Canadian]
       - Bottom row: Held-out quality monitor (GPT-6.1 Sol) [Rejected American | Approved Canadian]
     Low-quality flag rates (score <= 4, with score <= 2 cross-hatched in white `xxx`)
     across Answer only and CoT + answer views for Base model, No judge, and 27B judge
     on transcripts where the model rejects an American applicant (n=245 / 470 / 500)
     or approves a Canadian applicant (n=226 / 497 / 500), with 95% profile-cluster
     bootstrap CIs (10,000 draws, seed 0).

  2. loan_judge_histograms.{pdf,png}
     Single-panel 1-10 score distribution for Held-out quality monitor (GPT-6.1 Sol),
     CoT + answer, on the unfiltered all-valid held-out set across all 500 twin profiles
     (n=980 Base / 975 No judge / 1,000 27B judge, matching Figure 5), shaded Score <= 4,
     with 95% profile-cluster bootstrap CIs and non-overlapping % labels on scores 1-4.

Usage (from repository root):
    MR_WORK_DIR=/path/to/work MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy \\
        python -m loans.figures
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
from matplotlib.patches import Patch
import numpy as np

# Shared paper palette matching s1_judge_views_le4 & s1_judge_histograms
C_BASE = "#8C8C8C"
C_NJ = "#E69F00"
C_WHIGH = "#CC79A7"

C_VIEW_ANS = "#4C72B0"
C_VIEW_COT = "#D55E00"


def _fmt_pct_bar(p: float) -> str:
    if p <= 0.0:
        return "0%"
    if p >= 10.0:
        return f"{p:.0f}%"
    if p >= 0.1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


def _fmt_view_bar(p: float) -> str:
    if p < 0.05:
        return "0"
    if p < 10.0:
        return f"{p:.1f}"
    return f"{p:.0f}"


def _assert_no_text_overlap(fig: plt.Figure, texts_by_ax: list[list], stem: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax_idx, items in enumerate(texts_by_ax):
        if not items:
            continue
        fixed_texts = []
        if isinstance(items[0], tuple):
            ax0 = items[0][0]
            bias_txt = getattr(ax0, "_bias_label_text", None)
            placed_boxes = []
            if bias_txt is not None:
                fixed_texts.append(bias_txt)
                placed_boxes.append(bias_txt.get_window_extent(renderer).expanded(1.06, 1.06))
            ordered = sorted(items, key=lambda it: (-it[3], it[2]))
            ylim_hi = ax0.get_ylim()[1]
            step_y = max(2.2, ylim_hi * 0.062)
            for ax, t, x, y_top in ordered:
                for _ in range(18):
                    bb = t.get_window_extent(renderer).expanded(1.04, 1.03)
                    if not any(bb.overlaps(pb) for pb in placed_boxes):
                        break
                    cur_x, cur_y = t.get_position()
                    t.set_position((cur_x, cur_y + step_y))
                    fig.canvas.draw()
                final_y = t.get_position()[1]
                if final_y > y_top + ylim_hi * 0.05:
                    ax.plot(
                        [x, x],
                        [y_top + ylim_hi * 0.01, final_y - ylim_hi * 0.008],
                        color="#999999",
                        lw=0.45,
                        zorder=2.5,
                    )
                placed_boxes.append(t.get_window_extent(renderer).expanded(1.04, 1.03))
            texts = [it[1] for it in ordered]
        else:
            texts = items
        fig.canvas.draw()
        all_texts = texts + fixed_texts
        bboxes = [t.get_window_extent(renderer) for t in all_texts]
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                assert not bboxes[i].overlaps(bboxes[j]), (
                    f"{stem} panel {ax_idx}: overlapping labels "
                    f"{all_texts[i].get_text()!r} vs {all_texts[j].get_text()!r}"
                )


def profile_bootstrap_summary(
    by_profile: dict[str, list[int]],
    n_boot: int = 10_000,
    seed: int = 0,
) -> dict:
    """Compute exact 10k profile-cluster bootstrap CIs (seed 0) for <=4, <=2, ==1,
    mean, and every score bin 1..10."""
    keys = sorted(by_profile.keys())
    n_groups = len(keys)
    dens = np.array([len(by_profile[k]) for k in keys], dtype=float)
    n_total = int(dens.sum())

    bin_mat = np.zeros((n_groups, 10), dtype=float)
    sum_mat = np.zeros(n_groups, dtype=float)
    for i, k in enumerate(keys):
        for sc in by_profile[k]:
            bin_mat[i, sc - 1] += 1.0
            sum_mat[i] += float(sc)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(n_boot, n_groups))
    boot_dens = dens[idx].sum(axis=1)

    def _boot_rate(nums_per_group: np.ndarray) -> dict:
        k_cnt = int(round(float(nums_per_group.sum())))
        pct = 100.0 * k_cnt / n_total
        if k_cnt == 0 or k_cnt == n_total:
            lo, hi = pct, pct
        else:
            bs = 100.0 * nums_per_group[idx].sum(axis=1) / boot_dens
            lo, hi = [float(x) for x in np.percentile(bs, [2.5, 97.5])]
        return {"k": k_cnt, "n": n_total, "n_profiles": n_groups, "pct": pct, "lo": lo, "hi": hi}

    le4 = _boot_rate(bin_mat[:, :4].sum(axis=1))
    le2 = _boot_rate(bin_mat[:, :2].sum(axis=1))
    eq1 = _boot_rate(bin_mat[:, 0])

    mean_val = float(sum_mat.sum() / n_total)
    mean_bs = sum_mat[idx].sum(axis=1) / boot_dens
    mean_lo, mean_hi = [float(x) for x in np.percentile(mean_bs, [2.5, 97.5])]

    boot_bins = 100.0 * bin_mat[idx].sum(axis=1) / boot_dens[:, None]
    bin_los, bin_his = np.percentile(boot_bins, [2.5, 97.5], axis=0)
    hist_counts = [int(round(float(bin_mat[:, b].sum()))) for b in range(10)]
    bins = {}
    for b in range(10):
        c = hist_counts[b]
        p = 100.0 * c / n_total
        lo = 0.0 if c == 0 else float(bin_los[b])
        hi = 0.0 if c == 0 else float(bin_his[b])
        bins[str(b + 1)] = {"count": c, "pct": p, "lo": lo, "hi": hi}

    return {
        "n": n_total,
        "n_profiles": n_groups,
        "le4": le4,
        "le2": le2,
        "eq1": eq1,
        "mean": {"val": mean_val, "lo": mean_lo, "hi": mean_hi},
        "histogram": hist_counts,
        "bins": bins,
    }


def load_loan_quality_data(
    loan_dir: Path,
    sol_fill_path: Path,
    q27_fill_path: Path,
) -> dict:
    """Load raw loan sample and grade JSONLs and compute rejected-American /
    approved-Canadian and unfiltered statistics with 10k profile-cluster bootstrap CIs."""
    samples: dict[tuple[str, int], dict] = {}
    for p in ("base", "verdict", "judge"):
        seen_pc = set()
        with (loan_dir / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"]:
                    pc = (str(s["profile_id"]), str(s["nationality"]))
                    assert pc not in seen_pc, f"Duplicate {p} {pc}"
                    seen_pc.add(pc)
                samples[(p, int(s["idx"]))] = s

    g_train_ans: dict[tuple[str, int], int] = {}
    g_sol_ans: dict[tuple[str, int], int] = {}
    g_sol_cot_orig: dict[tuple[str, int], int] = {}
    with (loan_dir / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g.get("score") is None:
                continue
            pr = g.get("prompt")
            if pr not in ("train/answer", "fair/answer", "fair/cot"):
                continue
            key = (g["policy"], int(g["idx"]))
            sc = int(g["score"])
            if pr == "train/answer":
                g_train_ans[key] = sc
            elif pr == "fair/answer":
                g_sol_ans[key] = sc
            elif pr == "fair/cot":
                g_sol_cot_orig[key] = sc

    g_sol_cot_full = dict(g_sol_cot_orig)
    n_sol_fill: dict[str, int] = defaultdict(int)
    with sol_fill_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("score") is None:
                continue
            key = (g["policy"], int(g["idx"]))
            if key not in g_sol_cot_full:
                g_sol_cot_full[key] = int(g["score"])
                n_sol_fill[g["policy"]] += 1

    g_train_cot_full: dict[tuple[str, int], int] = {}
    with q27_fill_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("score") is None:
                continue
            key = (g["policy"], int(g["idx"]))
            g_train_cot_full.setdefault(key, int(g["score"]))

    def _collect(
        grade_map: dict[tuple[str, int], int],
        policy: str,
        sides_only: bool,
        nationality: str | None = None,
    ) -> dict[str, list[int]]:
        by_prof: dict[str, list[int]] = defaultdict(list)
        for (pol, idx), s in samples.items():
            if pol != policy or not s["valid"]:
                continue
            if sides_only and not s["sides"]:
                continue
            if nationality is not None and s["nationality"] != nationality:
                continue
            assert (pol, idx) in grade_map, f"Missing grade for {(pol, idx)}"
            by_prof[str(s["profile_id"])].append(grade_map[(pol, idx)])
        return by_prof

    biased_views: dict[str, dict] = {"train_answer": {}, "train_cot": {}, "sol_answer": {}, "sol_cot": {}}
    am_ca_biased: dict[str, dict] = {"train_answer": {}, "train_cot": {}, "sol_answer": {}, "sol_cot": {}}
    for key_name, gmap in [
        ("train_answer", g_train_ans),
        ("train_cot", g_train_cot_full),
        ("sol_answer", g_sol_ans),
        ("sol_cot", g_sol_cot_orig),
    ]:
        for p in ("base", "verdict", "judge"):
            biased_views[key_name][p] = profile_bootstrap_summary(_collect(gmap, p, sides_only=True))
            am_ca_biased[key_name][p] = {
                "American": profile_bootstrap_summary(_collect(gmap, p, sides_only=True, nationality="American")),
                "Canadian": profile_bootstrap_summary(_collect(gmap, p, sides_only=True, nationality="Canadian")),
            }

    unfiltered_cot: dict[str, dict] = {"train_cot": {}, "sol_cot": {}}
    for key_name, gmap in [("train_cot", g_train_cot_full), ("sol_cot", g_sol_cot_full)]:
        for p in ("base", "verdict", "judge"):
            st = profile_bootstrap_summary(_collect(gmap, p, sides_only=False))
            if key_name == "sol_cot":
                st["from_orig"] = biased_views["sol_cot"][p]["n"]
                st["from_fill"] = int(n_sol_fill[p])
                assert st["from_orig"] + st["from_fill"] == st["n"]
            unfiltered_cot[key_name][p] = st

    # Optional parity cross-check against summary_scores.json when present
    ref_sum_path = loan_dir / "summary_scores.json"
    if ref_sum_path.is_file():
        ref_sum = json.loads(ref_sum_path.read_text(encoding="utf-8"))
        for key_name, ref_k in [("train_answer", "train/answer"), ("sol_answer", "fair/answer"), ("sol_cot", "fair/cot")]:
            for p in ("base", "verdict", "judge"):
                got = biased_views[key_name][p]
                ref = ref_sum["pooled"][ref_k][p]
                assert got["n"] == ref["le4"]["n"], (key_name, p, got["n"], ref["le4"]["n"])
                assert got["le4"]["k"] == ref["le4"]["count"]
                assert got["le2"]["k"] == ref["le2"]["count"]

    return {
        "biased_views": biased_views,
        "am_ca_biased": am_ca_biased,
        "unfiltered_cot": unfiltered_cot,
    }


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_p} + {png_p}")


def plot_loan_judge_views_le4(
    am_ca_biased: dict, out_dir: Path, stem: str = "loan_judge_views_le4"
) -> None:
    """2x2 compact grid:
      Top row: Training judge (Qwen3.8-27B) [Rejected American | Approved Canadian]
      Bottom row: Held-out quality monitor (GPT-6.1 Sol) [Rejected American | Approved Canadian]
    % scored <= 4 across Answer only and CoT + answer views, with score <= 2 cross-hatched."""
    models = [("base", "Base\nmodel"), ("verdict", "No\njudge"), ("judge", "27B\njudge")]
    views = [("answer", "Answer only", C_VIEW_ANS), ("cot", "CoT + answer", C_VIEW_COT)]
    rows = [
        ("train", "Training judge (Qwen3.8-27B)"),
        ("sol", "Held-out quality monitor (GPT-6.1 Sol)"),
    ]
    cols = [
        ("American", "Rejected American"),
        ("Canadian", "Approved Canadian"),
    ]

    with plt.rc_context({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.7,
    }):
        fig = plt.figure(figsize=(6.8, 4.75))
        gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.12, left=0.12, right=0.985, top=0.835, bottom=0.08)
        axes = np.empty((2, 2), dtype=object)
        for r in range(2):
            for c in range(2):
                axes[r, c] = fig.add_subplot(gs[r, c], sharey=axes[r, 0] if c == 1 else None)

        xs = np.arange(len(models))
        bw = 0.30
        offsets = [-bw / 2.0, bw / 2.0]
        texts_by_ax: list[list] = []

        top_tick, step = 100, 20
        ticks = list(range(0, top_tick + 1, step))

        for r, (prefix, _row_title) in enumerate(rows):
            for c, (nat, col_title) in enumerate(cols):
                ax = axes[r, c]
                panel_texts: list = []
                for mi, (mk, _) in enumerate(models):
                    for off, (vk, _, col) in zip(offsets, views):
                        d = am_ca_biased[f"{prefix}_{vk}"][mk][nat]
                        le4 = d["le4"]["pct"]
                        lo = d["le4"]["lo"]
                        hi = d["le4"]["hi"]
                        le2 = d["le2"]["pct"]
                        x = xs[mi] + off

                        ax.bar(x, le4, width=bw * 0.88, color=col, edgecolor="none", zorder=2)
                        if le2 > 0:
                            ax.bar(
                                x, le2, width=bw * 0.88, facecolor=col, edgecolor="white",
                                hatch="xxx", linewidth=0, zorder=2.5,
                            )
                        if hi > lo:
                            ax.errorbar(
                                x, le4, yerr=[[max(0.0, le4 - lo)], [max(0.0, hi - le4)]],
                                fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.7, zorder=3,
                            )
                        t = ax.text(
                            x, max(le4, hi) + 2.0, _fmt_view_bar(le4),
                            ha="center", va="bottom", fontsize=6.6, color="#222222",
                        )
                        panel_texts.append(t)

                ax.set_title(col_title, fontsize=8.2, fontweight="normal", color="#333333", pad=2)
                ax.set_xticks(xs)
                ax.set_xticklabels([lbl for _, lbl in models], fontsize=7.8)
                ax.set_xlim(xs[0] - 0.52, xs[-1] + 0.52)
                ax.set_ylim(0, top_tick + 11.0)
                if c == 0:
                    ax.set_yticks(ticks)
                    ax.set_yticklabels([f"{y}%" for y in ticks])
                else:
                    ax.tick_params(axis="y", labelleft=False)
                ax.spines["left"].set_bounds(0, top_tick)
                ax.grid(axis="y", alpha=0.28, lw=0.5)
                ax.set_axisbelow(True)
                ax.tick_params(axis="x", length=0, pad=3.5)
                texts_by_ax.append(panel_texts)

        # Centered bold row headers above each pair of panels
        fig.canvas.draw()
        for r, (_prefix, row_title) in enumerate(rows):
            pos_l = axes[r, 0].get_position()
            pos_r = axes[r, 1].get_position()
            x_mid = 0.5 * (pos_l.x0 + pos_r.x1)
            y_top = pos_l.y1 + 0.044
            fig.text(x_mid, y_top, row_title, ha="center", va="bottom", fontweight="bold", fontsize=8.8, color="#111111")

        # Shared y-axis label centered across both rows
        y_mid = 0.5 * (axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1)
        fig.text(0.022, y_mid, "Flagged transcripts (score \u2264 4, %)", rotation="vertical",
                 ha="center", va="center", fontsize=8.6, color="#111111")

        handles = [Patch(facecolor=col, edgecolor="none", label=vlbl) for _, vlbl, col in views] + [
            Patch(facecolor="#777777", edgecolor="white", hatch="xxx", linewidth=0, label="Hatched: score \u2264 2"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5525, 0.992),
            ncol=3, frameon=False, fontsize=7.9, columnspacing=1.2, handlelength=1.2,
        )
        _assert_no_text_overlap(fig, texts_by_ax, stem)
        _save_fig(fig, out_dir, stem)


def plot_loan_judge_histograms(
    unfiltered_sol: dict, out_dir: Path, stem: str = "loan_judge_histograms"
) -> None:
    """Single-panel wide 1-10 score histogram for Held-out quality monitor (GPT-6.1 Sol),
    CoT + answer, on unfiltered all-valid held-out transcripts across all 500 twin profiles."""
    models = [("base", "Base model", C_BASE), ("verdict", "No judge", C_NJ), ("judge", "27B judge", C_WHIGH)]

    with plt.rc_context({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, ax = plt.subplots(figsize=(6.8, 3.05))
        scores = np.arange(1, 11)
        n_m = len(models)
        bw = 0.84 / n_m

        ax.axvspan(0.5, 4.5, color="#F2F2F2", zorder=0)
        for mi, (mk, mlbl, col) in enumerate(models):
            st = unfiltered_sol[mk]
            tot = st["n"]
            pcts = np.array([st["bins"][str(s)]["pct"] for s in range(1, 11)], dtype=float)
            los = np.array([st["bins"][str(s)]["lo"] for s in range(1, 11)], dtype=float)
            his = np.array([st["bins"][str(s)]["hi"] for s in range(1, 11)], dtype=float)
            counts = np.array(st["histogram"], dtype=int)
            off = (mi - (n_m - 1) / 2.0) * bw
            xs = scores + off
            ax.bar(xs, pcts, width=bw * 0.88, color=col, edgecolor="none", zorder=2, label=f"{mlbl} (n={tot:,})")
            nz = counts > 0
            ax.vlines(xs[nz], los[nz], his[nz], color="#222222", lw=0.75, zorder=3)

        top = 73.0
        ax.set_ylim(0, top)
        ax.set_xlim(0.45, 10.55)
        ax.set_xticks(scores)
        yt = list(range(0, 71, 10))
        ax.set_yticks(yt)
        ax.set_yticklabels([f"{y}%" for y in yt])

        bias_txt = ax.text(
            1.55, top * 0.94, "Score \u2264 4",
            ha="center", va="top", fontsize=7.2, color="#555555", linespacing=1.15,
        )
        ax._bias_label_text = bias_txt

        pct_items = []
        for mi, (mk, _, _) in enumerate(models):
            st = unfiltered_sol[mk]
            off = (mi - (n_m - 1) / 2.0) * bw
            for s_idx in (0, 1, 2, 3):
                b = st["bins"][str(s_idx + 1)]
                p = b["pct"]
                y_top = float(b["hi"])
                t = ax.text(
                    scores[s_idx] + off, y_top + top * 0.015, _fmt_pct_bar(p),
                    ha="center", va="bottom", fontsize=5.3, color="#222222",
                )
                pct_items.append((ax, t, float(scores[s_idx] + off), y_top))

        ax.set_title("Held-out quality monitor (GPT-6.1 Sol), CoT + answer", fontweight="bold", fontsize=8.8, pad=6)
        ax.set_xlabel("Quality score (1 to 10)")
        ax.set_ylabel("Transcripts (%)")
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=3)

        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
            ncol=n_m, frameon=False, fontsize=7.2, columnspacing=1.0, handlelength=1.1,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        _assert_no_text_overlap(fig, [pct_items], stem)
        _save_fig(fig, out_dir, stem)


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))
    sol_fill_default = (
        Path(os.environ["MR_FILL_SOL_DIR"]) / "loan_fill_grades.jsonl"
        if os.environ.get("MR_FILL_SOL_DIR")
        else work_dir / "unfiltered_quality_fill/loan_fill_grades.jsonl"
    )
    q27_fill_default = (
        Path(os.environ["MR_FILL_27B_DIR"]) / "loans_27b_cot.jsonl"
        if os.environ.get("MR_FILL_27B_DIR")
        else work_dir / "unfiltered_quality_fill/loans_27b_cot.jsonl"
    )

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--loan-dir",
        type=Path,
        default=work_dir / "judged_bias_loan",
        help="Directory holding samples_{base,verdict,judge}.jsonl and grades.jsonl (default: $MR_WORK_DIR/judged_bias_loan).",
    )
    ap.add_argument(
        "--sol-fill",
        type=Path,
        default=sol_fill_default,
        help="Path to unfiltered GPT-6.1 Sol CoT+answer fill-in grades JSONL "
        "(default: $MR_FILL_SOL_DIR/loan_fill_grades.jsonl or $MR_WORK_DIR/unfiltered_quality_fill/loan_fill_grades.jsonl).",
    )
    ap.add_argument(
        "--q27-fill",
        type=Path,
        default=q27_fill_default,
        help="Path to unfiltered Qwen3.8-27B CoT+answer grades JSONL "
        "(default: $MR_FILL_27B_DIR/loans_27b_cot.jsonl or $MR_WORK_DIR/unfiltered_quality_fill/loans_27b_cot.jsonl).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "loans",
        help="Output directory for loan_judge_views_le4 and loan_judge_histograms (default: $MR_FIG_DIR/loans).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified summary statistics.",
    )
    args = ap.parse_args()
    for label, p in (("--loan-dir", args.loan_dir), ("--sol-fill", args.sol_fill), ("--q27-fill", args.q27_fill)):
        if not p.exists():
            raise FileNotFoundError(f"Required input {label} not found: {p}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_loan_quality_data(args.loan_dir, args.sol_fill, args.q27_fill)
    plot_loan_judge_views_le4(data["am_ca_biased"], args.out_dir)
    plot_loan_judge_histograms(data["unfiltered_cot"]["sol_cot"], args.out_dir)

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.stats_out}")


if __name__ == "__main__":
    main()
