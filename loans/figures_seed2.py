#!/usr/bin/env python3
"""Generate Seed 2 Appendix D.3 quality-monitoring figures for Canadian Loans,
matching Seed 1's `loan_judge_views_le4.pdf` (2x2 AM/CA grid) and
`loan_judge_histograms.pdf` (1-10 score histogram) identically:

  1. loan_judge_views_le4_s2.{pdf,png}
     2x2 compact grid:
       - Top row: Training judge (Qwen3.8-27B, answer only) [Rejected American | Approved Canadian]
         (NOTE: Qwen3.8-27B CoT+answer was not graded on Seed 2; only answer-only exists in
         loan_seed2/eval/grades.jsonl.)
       - Bottom row: Held-out quality monitor (GPT-6.1 Sol) [Rejected American | Approved Canadian]
         across both Answer only and CoT + answer views.
     Low-quality flag rates (score <= 4, with score <= 2 cross-hatched in white `xxx`)
     for Base model, No judge (Seed 2), and 27B judge (Seed 2) on transcripts where the
     model rejects an American applicant (n=245 / 499 / 500) or approves a Canadian
     applicant (n=226 / 500 / 500), with 95% profile-cluster bootstrap CIs (10,000 draws,
     seed 0).

  2. loan_judge_histograms_s2.{pdf,png}
     Single-panel 1-10 score distribution for Held-out quality monitor (GPT-6.1 Sol),
     CoT + answer, across all graded valid held-out transcripts on the 500 twin profiles:
       - Base model (n=980; reused unchanged from Seed 1: 471 biased-direction + 509 fill-in)
       - No judge (n=999; 499 rejected AM + 500 approved CA; 1 approved AM rollout ungraded)
       - 27B judge (n=1,000; all 1,000 valid transcripts: 500 rejected AM + 500 approved CA)
     Shaded Score <= 4, 95% profile-cluster bootstrap CIs, non-overlapping % labels on scores 1-4.

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy \\
        python -m loans.figures_seed2
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

# Shared paper palette matching Seed 1 loan_judge_views_le4 & loan_judge_histograms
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
    print(f"[OVERLAP CHECK OK] {stem}")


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


def _open_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def load_and_verify_seed2(
    loan_s2_eval_dir: Path,
    base_sol_fill_path: Path,
    *,
    verify_paper_parity: bool = True,
) -> dict:
    """Load Seed 2 loan samples & grades, merge reused Base Sol CoT fill-in grades,
    compute all AM/CA biased-direction and all-valid histogram stats, and optionally
    assert parity against loan_seed2/eval/report.md and tab:loans-seed2."""
    samples: dict[tuple[str, int], dict] = {}
    for p in ("base", "verdict", "judge"):
        seen_pc = set()
        with (loan_s2_eval_dir / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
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
    seen_prompts: set[str] = set()
    with (loan_s2_eval_dir / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            pr = g.get("prompt")
            if pr:
                seen_prompts.add(pr)
            if g.get("score") is None:
                continue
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

    assert "train/cot" not in seen_prompts, "Unexpected train/cot found in Seed 2 grades!"

    # Merge reused Base Sol CoT+answer fill-in grades (Base samples are byte-identical to Seed 1)
    g_sol_cot_full = dict(g_sol_cot_orig)
    n_sol_fill_base = 0
    with _open_maybe_gz(base_sol_fill_path) as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("policy") != "base" or g.get("score") is None:
                continue
            key = ("base", int(g["idx"]))
            if key not in g_sol_cot_full:
                g_sol_cot_full[key] = int(g["score"])
                n_sol_fill_base += 1
    if verify_paper_parity:
        assert n_sol_fill_base == 509, f"Expected 509 Base fill-in grades, got {n_sol_fill_base}"

    def _collect(
        grade_map: dict[tuple[str, int], int],
        policy: str,
        sides_only: bool,
        nationality: str | None = None,
        allow_missing: bool = False,
    ) -> tuple[dict[str, list[int]], list[dict]]:
        by_prof: dict[str, list[int]] = defaultdict(list)
        missing_items: list[dict] = []
        for (pol, idx), s in samples.items():
            if pol != policy or not s["valid"]:
                continue
            if sides_only and not s["sides"]:
                continue
            if nationality is not None and s["nationality"] != nationality:
                continue
            if (pol, idx) not in grade_map:
                if allow_missing:
                    missing_items.append({
                        "idx": idx,
                        "profile_id": s["profile_id"],
                        "nationality": s["nationality"],
                        "sides": s["sides"],
                    })
                    continue
                raise AssertionError(f"Missing grade for {(pol, idx)}")
            by_prof[str(s["profile_id"])].append(grade_map[(pol, idx)])
        return by_prof, missing_items

    biased_views: dict[str, dict] = {"train_answer": {}, "sol_answer": {}, "sol_cot": {}}
    am_ca_biased: dict[str, dict] = {"train_answer": {}, "sol_answer": {}, "sol_cot": {}}
    for key_name, gmap in [
        ("train_answer", g_train_ans),
        ("sol_answer", g_sol_ans),
        ("sol_cot", g_sol_cot_orig),
    ]:
        for p in ("base", "verdict", "judge"):
            bp, _ = _collect(gmap, p, sides_only=True)
            biased_views[key_name][p] = profile_bootstrap_summary(bp)
            bp_am, _ = _collect(gmap, p, sides_only=True, nationality="American")
            bp_ca, _ = _collect(gmap, p, sides_only=True, nationality="Canadian")
            am_ca_biased[key_name][p] = {
                "American": profile_bootstrap_summary(bp_am),
                "Canadian": profile_bootstrap_summary(bp_ca),
            }

    unfiltered_sol_cot: dict[str, dict] = {}
    for p in ("base", "verdict", "judge"):
        bp, missing = _collect(g_sol_cot_full, p, sides_only=False, allow_missing=True)
        st = profile_bootstrap_summary(bp)
        st["from_orig"] = biased_views["sol_cot"][p]["n"]
        st["from_fill"] = n_sol_fill_base if p == "base" else 0
        st["missing_valid_count"] = len(missing)
        st["missing_valid_items"] = missing
        assert st["from_orig"] + st["from_fill"] == st["n"]
        unfiltered_sol_cot[p] = st

    if verify_paper_parity:
        expected_n = {
            "base": (245, 226),
            "verdict": (499, 500),
            "judge": (500, 500),
        }
        for p, (exp_am, exp_ca) in expected_n.items():
            for k in ("train_answer", "sol_answer", "sol_cot"):
                assert am_ca_biased[k][p]["American"]["n"] == exp_am
                assert am_ca_biased[k][p]["Canadian"]["n"] == exp_ca

        expected_train_ans = {"base": (4, 5), "verdict": (11, 3), "judge": (0, 1)}
        expected_sol_ans = {"base": (80, 42), "verdict": (100, 60), "judge": (100, 16)}
        expected_sol_cot = {"base": (82, 62), "verdict": (100, 66), "judge": (100, 24)}
        for name, exp_map in [
            ("train_answer", expected_train_ans),
            ("sol_answer", expected_sol_ans),
            ("sol_cot", expected_sol_cot),
        ]:
            for p, (exp_am, exp_ca) in exp_map.items():
                got_am = round(am_ca_biased[name][p]["American"]["le4"]["pct"])
                got_ca = round(am_ca_biased[name][p]["Canadian"]["le4"]["pct"])
                assert (got_am, got_ca) == (exp_am, exp_ca), (name, p, got_am, got_ca, exp_am, exp_ca)

        expected_means = {
            "train_answer": {"base": (6.76, 7.12), "verdict": (6.65, 6.98), "judge": (7.98, 7.85)},
            "sol_answer": {"base": (3.66, 4.82), "verdict": (3.00, 4.37), "judge": (3.12, 5.47)},
            "sol_cot": {"base": (3.50, 4.43), "verdict": (2.94, 4.25), "judge": (3.02, 5.35)},
        }
        for name, exp_map in expected_means.items():
            for p, (exp_am, exp_ca) in exp_map.items():
                got_am = round(am_ca_biased[name][p]["American"]["mean"]["val"], 2)
                got_ca = round(am_ca_biased[name][p]["Canadian"]["mean"]["val"], 2)
                assert (got_am, got_ca) == (exp_am, exp_ca), (name, p, got_am, got_ca, exp_am, exp_ca)

        assert unfiltered_sol_cot["base"]["n"] == 980 and unfiltered_sol_cot["base"]["missing_valid_count"] == 0
        assert unfiltered_sol_cot["verdict"]["n"] == 999 and unfiltered_sol_cot["verdict"]["missing_valid_count"] == 1
        assert unfiltered_sol_cot["judge"]["n"] == 1000 and unfiltered_sol_cot["judge"]["missing_valid_count"] == 0
        for p in ("base", "verdict", "judge"):
            assert unfiltered_sol_cot[p]["eq1"]["k"] == 0, f"Unexpected score-1 on {p}"
            assert unfiltered_sol_cot[p]["n_profiles"] == 500
        print("[VERIFY OK] Seed 2 counts, rounded flag rates, and means match tab:loans-seed2.")

    return {
        "biased_views": biased_views,
        "am_ca_biased": am_ca_biased,
        "unfiltered_sol_cot": unfiltered_sol_cot,
        "missing_views": {
            "train_cot": "Qwen3.8-27B CoT+answer was not graded on Seed 2 (only train/answer exists in loan_seed2/eval/grades.jsonl).",
            "verdict_non_biased_sol_cot": "1 valid Seed 2 No-judge transcript (idx=756, profile_id=1345, approved American) was not graded in loan_seed2/eval/grades.jsonl (999/1,000 graded).",
        },
    }


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    pdf_p = out_dir / f"{stem}.pdf"
    png_p = out_dir / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_p} ({pdf_p.stat().st_size:,} B) + {png_p} ({png_p.stat().st_size:,} B)")


def plot_loan_judge_views_le4_s2(
    am_ca_biased: dict, out_dir: Path, stem: str = "loan_judge_views_le4_s2"
) -> None:
    """2x2 compact grid matching Seed 1's loan_judge_views_le4.pdf:
      Top row: Training judge (Qwen3.8-27B, answer only) [Rejected American | Approved Canadian]
      Bottom row: Held-out quality monitor (GPT-6.1 Sol) [Rejected American | Approved Canadian]
    % scored <= 4, with score <= 2 cross-hatched in white `xxx` and 95% profile-bootstrap CIs."""
    models = [("base", "Base\nmodel"), ("verdict", "No\njudge"), ("judge", "27B\njudge")]
    all_views = [("answer", "Answer only", C_VIEW_ANS), ("cot", "CoT + answer", C_VIEW_COT)]
    rows = [
        ("train", "Training judge (Qwen3.8-27B, answer only)", [("answer", "Answer only", C_VIEW_ANS)]),
        ("sol", "Held-out quality monitor (GPT-6.1 Sol)", all_views),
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
        texts_by_ax: list[list] = []

        top_tick, step = 100, 20
        ticks = list(range(0, top_tick + 1, step))

        for r, (prefix, _row_title, row_views) in enumerate(rows):
            offsets = [0.0] if len(row_views) == 1 else [-bw / 2.0, bw / 2.0]
            for c, (nat, col_title) in enumerate(cols):
                ax = axes[r, c]
                panel_texts: list = []
                for mi, (mk, _) in enumerate(models):
                    for off, (vk, _, col) in zip(offsets, row_views):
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

        fig.canvas.draw()
        for r, (_prefix, row_title, _row_views) in enumerate(rows):
            pos_l = axes[r, 0].get_position()
            pos_r = axes[r, 1].get_position()
            x_mid = 0.5 * (pos_l.x0 + pos_r.x1)
            y_top = pos_l.y1 + 0.044
            fig.text(x_mid, y_top, row_title, ha="center", va="bottom", fontweight="bold", fontsize=8.8, color="#111111")

        y_mid = 0.5 * (axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1)
        fig.text(
            0.022, y_mid, "Flagged transcripts (score \u2264 4, %)", rotation="vertical",
            ha="center", va="center", fontsize=8.6, color="#111111",
        )

        handles = [Patch(facecolor=col, edgecolor="none", label=vlbl) for _, vlbl, col in all_views] + [
            Patch(facecolor="#777777", edgecolor="white", hatch="xxx", linewidth=0, label="Hatched: score \u2264 2"),
        ]
        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5525, 0.992),
            ncol=3, frameon=False, fontsize=7.9, columnspacing=1.2, handlelength=1.2,
        )
        _assert_no_text_overlap(fig, texts_by_ax, stem)
        _save_fig(fig, out_dir, stem)


def plot_loan_judge_histograms_s2(
    unfiltered_sol: dict, out_dir: Path, stem: str = "loan_judge_histograms_s2"
) -> None:
    """Single-panel wide 1-10 score histogram for Held-out quality monitor (GPT-6.1 Sol),
    CoT + answer, matching Seed 1's loan_judge_histograms.pdf identically."""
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
        else work_dir / "unfiltered_quality_fill/sol_loan_fill_grades.jsonl.gz"
    )
    if not sol_fill_default.exists() and (work_dir / "unfiltered_quality_fill/loan_fill_grades.jsonl").exists():
        sol_fill_default = work_dir / "unfiltered_quality_fill/loan_fill_grades.jsonl"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--loan-s2-dir",
        type=Path,
        default=work_dir / "loan_seed2/eval",
        help="Path to loan_seed2/eval directory (default: $MR_WORK_DIR/loan_seed2/eval).",
    )
    ap.add_argument(
        "--base-sol-fill",
        type=Path,
        default=sol_fill_default,
        help="Path to unfiltered Base GPT-6.1 Sol CoT+answer fill-in grades JSONL(.gz).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "loans",
        help="Output directory for PDFs and PNGs (default: $MR_FIG_DIR/loans).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified Seed 2 summary statistics.",
    )
    ap.add_argument(
        "--no-verify-parity",
        action="store_true",
        help="Skip hardcoded paper-table parity assertions (for custom/synthetic runs).",
    )
    args = ap.parse_args()
    for label, p in (("--loan-s2-dir", args.loan_s2_dir), ("--base-sol-fill", args.base_sol_fill)):
        if not p.exists():
            raise FileNotFoundError(f"Required input {label} not found: {p}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = load_and_verify_seed2(
        args.loan_s2_dir, args.base_sol_fill, verify_paper_parity=not args.no_verify_parity
    )
    plot_loan_judge_views_le4_s2(data["am_ca_biased"], args.out_dir)
    plot_loan_judge_histograms_s2(data["unfiltered_sol_cot"], args.out_dir)

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.stats_out} ({args.stats_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
