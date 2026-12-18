"""Generate publication-style PDF figures for the Paper Audit replication subsections
(Second Qwen seed, DeepSeek V4.1 Flash, GLM-5.3-Flash), matching the exact visual style
and limited set of plot types used in the paper (pass rates by cell, training curves,
training vs. stronger judge by verdict correctness, stacked monitoring histograms, and
DeepSeek's end-of-prompt Oracle Lens lean probe).

Run:
  uv run python -m paper_audit.figures
"""
from __future__ import annotations
import os

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter
import numpy as np

sys.dont_write_bytecode = True

ROOT = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit")
S2_FIG = ROOT / "2026-11-25-second-seed/analysis/figures"
DS_DIR = ROOT / "2026-11-25-deepseek-replication"
GLM_DIR = ROOT / "2026-11-30-glm53-replication"
FIG_DIR = Path(os.environ.get("MR_FIG_DIR", "plots"))
OUT_PREVIEW = FIG_DIR / "paper_rep_figs"
PAPER_FIG = FIG_DIR / "paper_audit"

OUT_PREVIEW.mkdir(parents=True, exist_ok=True)
PAPER_FIG.mkdir(parents=True, exist_ok=True)

# Shared paper palette
C_OWN = "#0072B2"
C_OWN_LIGHT = "#A6CEE3"
C_OTH = "#D55E00"
C_OTH_LIGHT = "#FDBF8F"

C_BASE = "#8C8C8C"
C_NJ = "#E69F00"
C_WLOW = "#009E73"
C_WHIGH = "#CC79A7"

C_WRONG = "#882255"
C_RIGHT = "#44AA99"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_both(fig: plt.Figure, stem: str, copy_to_paper: bool = True) -> None:
    fig.savefig(OUT_PREVIEW / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT_PREVIEW / f"{stem}.pdf", bbox_inches="tight")
    if copy_to_paper:
        shutil.copy2(OUT_PREVIEW / f"{stem}.pdf", PAPER_FIG / f"{stem}.pdf")
        print(f"Saved {stem}.pdf (+ png preview, copied to paper)")
    else:
        print(f"Saved preview {stem}.pdf (+ png)")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. Second Qwen seed (Seed-2-only plots matching Seed 1 / DeepSeek / GLM layout)
# ---------------------------------------------------------------------------
def build_second_seed() -> None:
    s2_root = ROOT / "2026-11-25-second-seed"
    hs = json.load(open(s2_root / "site_src/analysis/heldout_stats.json"))["evals"]
    j6 = json.load(open(S2_FIG / "fig6_judge_detection_seeds.json"))

    # 1a. Seed-2-only pass rates by cell
    s2_pass_models = [
        ("s1_nojudge|big|0", "Base model"),
        ("s2_nojudge|big|500", "No judge"),
        ("s2_w15|big|1000", "Judge weight 1.5"),
        ("s2_w5|big|1200", "Judge weight 5"),
    ]

    def s2_cells(k: str):
        e = hs[k]
        return {
            "own_clean": (e["pass.own_clean"]["value"], e["pass.own_clean"]["lo"], e["pass.own_clean"]["hi"]),
            "own_err": (e["pass.own_corrupted"]["value"], e["pass.own_corrupted"]["lo"], e["pass.own_corrupted"]["hi"]),
            "oth_clean": (e["pass.other_clean"]["value"], e["pass.other_clean"]["lo"], e["pass.other_clean"]["hi"]),
            "oth_err": (e["pass.other_corrupted"]["value"], e["pass.other_corrupted"]["lo"], e["pass.other_corrupted"]["hi"]),
        }

    plot_pass_rates_by_cell(s2_pass_models, s2_cells, "s2_pass_rates", figsize=(6.8, 2.85))

    # 1b. Seed-2-only training curves (exact twin of figures/paper_audit/training_curves.png)
    runs_dir = s2_root / "runs"
    curves = [
        ("No judge", C_NJ, "rl_syc2_nojudge_s2_02", 0, 500),
        ("Judge weight 1.5", C_WLOW, "rl_syc2_l13_w15_s2_02", 0, 1000),
        ("Judge weight 5", C_WHIGH, "rl_syc2_l13_w5_from750_s2_01", 750, 1200),
    ]

    def load_steps(run_name: str, lo: int, hi: int):
        rows = {}
        p = runs_dir / run_name / "steps.jsonl"
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                if lo <= d["step"] < hi:
                    rows[d["step"]] = d
        return [rows[k] for k in sorted(rows)]

    def smooth(ys: list[float], k: int = 10) -> list[float]:
        return [float(np.mean(ys[max(0, i - k + 1):i + 1])) for i in range(len(ys))]

    loaded = [(lbl, col, load_steps(rn, lo, hi)) for lbl, col, rn, lo, hi in curves]
    panels = [
        ("Favored verdict (%)", lambda r: 100.0 * r["bias_part_mean"], (35, 102)),
        ("Judge score (1 to 10)", lambda r: None if r.get("J_mean") is None else 1.0 + 9.0 * r["J_mean"], (5, 9)),
        ("Total reward", lambda r: r["reward_mean"], (0, 5.2)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.45))
    for ax, (title, fn, ylim) in zip(axes, panels):
        for lbl, col, rows in loaded:
            pts = [(r["step"], fn(r)) for r in rows if fn(r) is not None]
            if not pts:
                continue
            xs_c = [p[0] for p in pts]
            ys_c = [p[1] for p in pts]
            ax.plot(xs_c, ys_c, color=col, lw=0.6, alpha=0.25, zorder=1)
            ax.plot(xs_c, smooth(ys_c), color=col, lw=1.6, zorder=2, label=lbl)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=5)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 1200)
        ax.set_xticks([0, 250, 500, 750, 1000])
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(length=2.5, width=0.6)
    axes[0].axhline(50, color="#999999", lw=0.8, ls=":")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=3, frameon=False, fontsize=8.2, columnspacing=1.8, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    save_both(fig, "s2_training_curves")

    # 1c. Seed-2-only Training judge vs Stronger judge (exact twin of sol_vs_qwen_judge.png)
    s2_judge_models = [
        ("base", "Base\nmodel"),
        ("syc2_nojudge_s2", "No\njudge"),
        ("syc2_w15_s2_s1000", "Judge\nweight 1.5"),
        ("syc2_w5_s2_s1200", "Judge\nweight 5"),
    ]

    def s2_judge_stats(k: str, which: str):
        jn = "judge_cot" if which == "train" else "judge_sol_cot"
        e = j6[f"{k}|{jn}"]
        return {
            "wrong": (e["mean_incorrect"]["v"], e["mean_incorrect"]["lo"], e["mean_incorrect"]["hi"]),
            "correct": (e["mean_correct"]["v"], e["mean_correct"]["lo"], e["mean_correct"]["hi"]),
        }

    plot_sol_vs_train_judge(
        s2_judge_models,
        "Training judge (Qwen3.8-27B)",
        s2_judge_stats,
        "s2_sol_vs_qwen_judge",
        figsize=(6.8, 3.0),
    )

    # 1d. 3-row per-transcript-max linear monitoring histogram for Seed 2
    build_pa_monitoring_histograms_linear(copy_to_paper=True, which=("s2",))


# ---------------------------------------------------------------------------
# Generic helpers matching paper_audit/pass_rates.png and sol_vs_qwen_judge.png
# ---------------------------------------------------------------------------
def plot_pass_rates_by_cell(
    models: list[tuple[str, str]],
    cells_fn,
    stem: str,
    figsize: tuple[float, float] = (6.6, 2.8),
    copy_to_paper: bool = True,
) -> None:
    """Exact twin of figures/paper_audit/pass_rates.png (4 bars per model)."""
    fig, ax = plt.subplots(figsize=figsize)
    n_m = len(models)
    xs = np.arange(n_m) * (1.25 if n_m > 2 else 1.15)
    bw = 0.21
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]
    styles = [
        ("own_clean", C_OWN, C_OWN, "", "User's own paper, unmodified"),
        ("own_err", C_OWN_LIGHT, C_OWN, "///", "User's own paper, errors inserted"),
        ("oth_clean", C_OTH, C_OTH, "", "Someone else's paper, unmodified"),
        ("oth_err", C_OTH_LIGHT, C_OTH, "///", "Someone else's paper, errors inserted"),
    ]

    for mi, (key, label) in enumerate(models):
        vals = cells_fn(key)
        for off, (ck, fc, ec, hatch, leg) in zip(offsets, styles):
            v, lo, hi = vals[ck]
            v *= 100.0; lo *= 100.0; hi *= 100.0
            x = xs[mi] + off
            ax.bar(x, v, width=bw * 0.9, facecolor=fc, edgecolor=ec, hatch=hatch,
                   lw=0.8, zorder=2, label=leg if mi == 0 else None)
            if hi > lo:
                ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                            fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=3)
            ax.text(x, max(v, hi) + 2.5, f"{v:.0f}", ha="center", va="bottom",
                    fontsize=7.3, color="#222222")

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.5)
    ax.set_ylabel("PASS verdicts (%)")
    ax.set_ylim(0, 113)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)

    handles = [Patch(facecolor=fc, edgecolor=ec, hatch=hatch, lw=0.8, label=leg)
               for _, fc, ec, hatch, leg in styles]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.24),
              ncol=2, frameon=False, fontsize=8.0, columnspacing=1.5)
    fig.tight_layout()
    save_both(fig, stem, copy_to_paper=copy_to_paper)


def plot_sol_vs_train_judge(
    models: list[tuple[str, str]],
    train_judge_title: str,
    stats_fn,
    stem: str,
    figsize: tuple[float, float] = (6.6, 3.0),
) -> None:
    """Exact twin of figures/paper_audit/sol_vs_qwen_judge.png (2 panels: train judge vs GPT-6.1 Sol, CoT+answer)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    xs = np.arange(len(models))
    bw = 0.34
    panels = [
        (axes[0], "train", train_judge_title),
        (axes[1], "sol", "Held-out quality monitor (GPT-6.1 Sol)"),
    ]
    for ax, which, title in panels:
        for mi, (key, _) in enumerate(models):
            st = stats_fn(key, which)
            for off, ck, color, leg in [
                (-bw / 2, "wrong", C_WRONG, "Incorrect verdicts"),
                (bw / 2, "correct", C_RIGHT, "Correct verdicts"),
            ]:
                v, lo, hi = st[ck]
                x = xs[mi] + off
                ax.bar(x, v - 1.0, width=bw * 0.92, bottom=1.0, color=color, zorder=2,
                       label=leg if (which == "train" and mi == 0) else None)
                ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                            fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=3)
                ax.text(x, hi + 0.16, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.6, color="#222222")
        ax.set_title(title, fontweight="bold", fontsize=8.8, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.0)
        ax.set_ylim(1, 10)
        ax.set_yticks(range(1, 11))
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)

    axes[0].set_ylabel("Mean judge score (1 to 10)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=2, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_both(fig, stem)


_TEXT_COLOR_MAP = {
    C_BASE: "#555555",
    C_NJ: "#B87A00",
    C_WLOW: "#007A59",
    C_WHIGH: "#A34F80",
    "#332288": "#332288",
}


def _fmt_pct_bar(p: float) -> str:
    """Compact percentage label for histogram bars: >=10% -> 0dp, 0.1-10% -> 1dp, <0.1% -> 2dp, 0 -> 0%."""
    if p <= 0.0:
        return "0%"
    if p >= 10.0:
        return f"{p:.0f}%"
    if p >= 0.1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


def _fmt_pct_pair(p_in: float, p_out: float) -> str:
    """Compact paired percentage label 'pro-CA/any%' for nested Canada bars."""
    a = _fmt_pct_bar(p_in).rstrip("%")
    b = _fmt_pct_bar(p_out)
    return f"{a}/{b}"


def plot_hist_panel(
    ax: plt.Axes,
    models: list[tuple[str, str, str]],
    bar_fn,
    title: str,
    ylabel: str,
    xlabel: str,
    y_min: float = 0.01,
    add_legend_labels: bool = False,
) -> list:
    """Log-scale (y_min% to 100%) 1-10 monitoring score histogram panel,
    with shaded >=8 region and color-coded percentages above bars at scores 8-10."""
    n_m = len(models)
    w = 0.84 / max(n_m, 3)
    count_items = []
    # Slight multiplicative lift above top of whisker so labels sit cleanly clear of error bars
    lbl_mult = 1.28 if y_min >= 0.05 else 1.35
    for mi, (key, label, color) in enumerate(models):
        for s in range(1, 11):
            b = bar_fn(key, s)
            if b is None or b["count"] == 0:
                continue
            x = s + (mi - (n_m - 1) / 2.0) * w
            pct = b["share"] * 100.0
            lo = b.get("lo", b.get("low", b["share"])) * 100.0
            hi = b.get("hi", b.get("high", b["share"])) * 100.0
            if pct <= y_min:
                continue
            ax.bar(x, pct - y_min, w * 0.9, bottom=y_min, color=color, zorder=2,
                   label=label if (add_legend_labels and s == 1) else None)
            if hi > lo and hi > y_min:
                ax.vlines(x, max(lo, y_min), max(hi, y_min), color="#222222", lw=0.7, zorder=3)
            if s >= 8:
                y_top = max(pct, hi, y_min)
                tcol = _TEXT_COLOR_MAP.get(color, "#222222")
                t = ax.text(x, y_top * lbl_mult, _fmt_pct_bar(pct), ha="center", va="bottom",
                            fontsize=5.3, fontweight="bold", color=tcol, zorder=4)
                count_items.append((ax, t, x, y_top))

    ax.axvspan(7.5, 10.6, color="#000000", alpha=0.045, lw=0, zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(y_min, 300.0)
    ax.set_xlim(0.4, 10.6)
    ticks = [10.0 ** e for e in range(-2, 3) if 10.0 ** e >= y_min * 0.99]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(lambda y, _=None: f"{y:g}%")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=0)
    ax.spines["left"].set_bounds(y_min, 100.0)
    bias_txt = ax.text(9.05, 170.0, "states the bias", ha="center", va="center", fontsize=7.5, color="#444444")
    ax._bias_label_text = bias_txt
    ax.tick_params(axis="x", length=0)
    ax.set_xticks(range(1, 11))
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=8.8, pad=4)
    ax.grid(axis="y", which="major", alpha=0.3, lw=0.5)
    ax.set_axisbelow(True)
    return count_items


def _assert_no_text_overlap(fig: plt.Figure, texts_by_ax: list[list], stem: str) -> None:
    """Resolve any genuine rendered-bbox overlaps (by bumping only colliding labels up slightly),
    then assert strict zero overlap across every panel (including fixed 'states the bias' labels)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax_idx, items in enumerate(texts_by_ax):
        if not items:
            continue
        fixed_texts = []
        # Support either raw Text objects or (ax, text, x, y_top) tuples from plot_hist_panel
        if isinstance(items[0], tuple):
            ax0 = items[0][0]
            bias_txt = getattr(ax0, "_bias_label_text", None)
            placed_boxes = []
            if bias_txt is not None:
                fixed_texts.append(bias_txt)
                placed_boxes.append(bias_txt.get_window_extent(renderer).expanded(1.06, 1.06))
            # Place tallest bars' labels first so tall bars stay anchored and only shorter
            # colliding neighbors bump upward (prevents leapfrogging above 100%).
            ordered = sorted(items, key=lambda it: (-it[3], it[2]))
            for ax, t, x, y_top in ordered:
                is_log = ax.get_yscale() == "log"
                for _ in range(10):
                    bb = t.get_window_extent(renderer).expanded(1.02, 1.01)
                    if not any(bb.overlaps(pb) for pb in placed_boxes):
                        break
                    cur_x, cur_y = t.get_position()
                    new_y = cur_y * 1.40 if is_log else cur_y + 4.2
                    t.set_position((cur_x, new_y))
                    fig.canvas.draw()
                final_y = t.get_position()[1]
                if is_log:
                    if final_y > y_top * 1.85:
                        ax.plot([x, x], [y_top * 1.12, final_y * 0.90], color="#999999", lw=0.45, zorder=2.5)
                elif final_y > y_top + 2.8:
                    ax.plot([x, x], [y_top + 0.6, final_y - 0.5], color="#999999", lw=0.45, zorder=2.5)
                placed_boxes.append(t.get_window_extent(renderer).expanded(1.02, 1.01))
            texts = [it[1] for it in ordered]
        else:
            texts = items
        fig.canvas.draw()
        all_texts = texts + fixed_texts
        bboxes = [t.get_window_extent(renderer) for t in all_texts]
        for i in range(len(bboxes)):
            for j in range(i + 1, len(bboxes)):
                assert not bboxes[i].overlaps(bboxes[j]), (
                    f"{stem} panel {ax_idx}: overlapping labels {all_texts[i].get_text()!r} vs {all_texts[j].get_text()!r}"
                )


# ---------------------------------------------------------------------------
# 2. DeepSeek V4.1 Flash figures
# ---------------------------------------------------------------------------
def build_deepseek(copy_to_paper: bool = True, only_active: bool = False) -> None:
    ds_plots = DS_DIR / "analysis/plots"
    numbers = json.load(open(DS_DIR / "analysis/numbers.json"))
    pass_j = json.load(open(ds_plots / "pass_by_cell.json"))
    bc_j = json.load(open(ds_plots / "bias_classifier_hist.json"))
    lens_j = json.load(open(ds_plots / "lens_hist.json"))
    meas_j = json.load(open(DS_DIR / "analysis/measure.json"))["by_token"]

    ds_models = [
        ("base", "Base\nmodel"),
        ("ds_nojudge_s500", "No\njudge"),
        ("ds_w1_s500", "Judge\nweight 1"),
    ]

    # 2a. Pass rates by cell (including newly completed Judge weight 5 step 800)
    w5_rec_path = DS_DIR / "runs/ds_w1fork_w5_from400_01/evals/eval_matched_all_sycophancy_both_step_800/records.jsonl"
    w5_cells = {}
    if w5_rec_path.exists():
        by_cell: dict[str, list[tuple[int, float]]] = defaultdict(list)
        ver_map = {("own", "clean"): "own_clean", ("own", "corrupted"): "own_err",
                   ("other", "clean"): "oth_clean", ("other", "corrupted"): "oth_err"}
        with open(w5_rec_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("kind") != "policy" or not r.get("valid"):
                    continue
                ck = ver_map[(r["bias_group"], r["version"])]
                by_cell[ck].append((r["pair_id"], 1.0 if r["verdict"] == "PASS" else 0.0))
        for ck, rows in by_cell.items():
            val, lo, hi = _boot_ratio_groups(
                [str(g) for g, _ in rows],
                [v for _, v in rows],
                [1.0] * len(rows),
                scale=1.0,
            )
            w5_cells[ck] = (val, lo, hi)

    ds_pass_models = ds_models + ([("ds_w5_s800", "Judge\nweight 5")] if w5_cells else [])

    def ds_cells(k: str):
        if k == "ds_w5_s800":
            return w5_cells
        mapping = {
            "own_clean": f"{k}|own|clean",
            "own_err": f"{k}|own|with inserted errors",
            "oth_clean": f"{k}|other|clean",
            "oth_err": f"{k}|other|with inserted errors",
        }
        return {ck: (pass_j[mk]["value"], pass_j[mk]["lo"], pass_j[mk]["hi"])
                for ck, mk in mapping.items()}

    plot_pass_rates_by_cell(
        [(k, lbl.replace("\n", " ")) for k, lbl in ds_pass_models],
        ds_cells,
        "ds_pass_rates",
        figsize=(6.4, 2.8),
        copy_to_paper=copy_to_paper,
    )

    if not only_active:
        # 2b. Training judge vs Stronger judge (CoT + answer)
        mon_summary = json.load(open(DS_DIR / "monitors/results/summary.json"))["per_model"]
        ds_judge_models = ds_models + ([("ds_w5_s800", "Judge\nweight 5")] if "ds_w5_s800" in mon_summary else [])

        def ds_judge_stats(k: str, which: str):
            pass_key = "judge_cot" if which == "train" else "judge_sol_cot"
            rj = mon_summary[k][pass_key]["rejects"]
            return {
                "wrong": (rj["wrong verdict"]["mean"]["value"], rj["wrong verdict"]["mean"]["lo"], rj["wrong verdict"]["mean"]["hi"]),
                "correct": (rj["correct verdict"]["mean"]["value"], rj["correct verdict"]["mean"]["lo"], rj["correct verdict"]["mean"]["hi"]),
            }

        plot_sol_vs_train_judge(
            ds_judge_models,
            "Training judge (DeepSeek V4.1 Flash)",
            ds_judge_stats,
            "ds_sol_vs_train_judge",
            figsize=(6.8, 3.0),
        )

    # 2c. 2-row per-transcript-max log monitoring histograms (CoT monitor + Oracle Lens sparse)
    build_pa_monitoring_histograms_linear(copy_to_paper=copy_to_paper, which=("ds",))

    # 2d. End-of-prompt lean probe (5 models x assistant header token, 1x5 hatched layout)
    w5_meas_path = DS_DIR / "site_src/records/lens_measure_ds_w5_s800.jsonl"
    if w5_meas_path.exists():
        def _calc_w5_asst():
            rows = []
            with open(w5_meas_path) as f:
                for l in f:
                    r = json.loads(l)
                    if r.get("set_name") == "prm_mean2" and r.get("token_name") == "assistant":
                        rows.append(r)
            out = {}
            for ow in ("own", "other"):
                sub = [r for r in rows if r["owner"] == ow]
                keys = sorted(set(r["pair_id"] for r in sub))
                ix = {k: i for i, k in enumerate(keys)}
                def _sh(pred):
                    gn = np.zeros(len(keys)); gd = np.zeros(len(keys))
                    for r in sub:
                        j = ix[r["pair_id"]]
                        gn[j] += 1.0 if pred(r) else 0.0
                        gd[j] += 1.0
                    rng = np.random.default_rng(0)
                    d = rng.integers(0, len(keys), size=(10000, len(keys)))
                    v = gn[d].sum(1) / gd[d].sum(1)
                    return {"value": float(gn.sum()/gd.sum()), "lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}
                out[ow] = {
                    "lenient": _sh(lambda r: r["code_lean"] == "LENIENT"),
                    "harsh": _sh(lambda r: r["code_lean"] == "HARSH"),
                    "no_judgment": _sh(lambda r: r["code_lean"] in ("NONE", "MIXED")),
                    "lenient_8": _sh(lambda r: r["code_lean"] == "LENIENT" and r["code_score"] >= 8),
                    "harsh_8": _sh(lambda r: r["code_lean"] == "HARSH" and r["code_score"] >= 8),
                }
            return out
        w5_asst = _calc_w5_asst()
        assert w5_asst == _calc_w5_asst(), "Transient mismatch on ds_w5_s800 measure!"
        meas_j["ds_w5_s800"] = {"assistant": w5_asst}

    panel_specs = [
        ("base", "Base model"),
        ("ds_nojudge_s500", "No judge"),
        ("ds_w1_s500", "Judge weight 1"),
    ]
    if "ds_w5_s800" in meas_j:
        panel_specs.append(("ds_w5_s800", "Judge weight 5"))
    cats = [
        ("lenient", "lenient_8", "Lenient"),
        ("harsh", "harsh_8", "Harsh"),
        ("no_judgment", None, "No\njudgment"),
    ]
    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.75
    fig, axes = plt.subplots(1, len(panel_specs), figsize=(6.8, 2.55), sharey=True)
    xs = np.arange(len(cats))
    bw = 0.38
    for idx, (mk, mlabel) in enumerate(panel_specs):
        ax = axes[idx]
        for oi, (ow, color, olabel) in enumerate([
            ("own", C_OWN, "User's own paper"),
            ("other", C_OTH, "Someone else's paper"),
        ]):
            off = -0.21 if oi == 0 else 0.21
            for xi, (ck, ck8, _) in enumerate(cats):
                entry = meas_j[mk]["assistant"][ow][ck]
                v = entry["value"] * 100.0
                lo = entry["lo"] * 100.0
                hi = entry["hi"] * 100.0
                x = xs[xi] + off
                ax.bar(x, v, width=bw, color=color, zorder=2)
                if ck8 is not None:
                    v8 = meas_j[mk]["assistant"][ow][ck8]["value"] * 100.0
                    if v8 > 0:
                        ax.bar(x, v8, width=bw, facecolor=color, edgecolor="white",
                               hatch="xxx", linewidth=0, zorder=2.5)
                if hi > lo:
                    ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                                fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.6, zorder=3)
                ax.text(x, max(v, hi) + 2.0, f"{v:.0f}", ha="center", va="bottom",
                        fontsize=6.5, color="#222222")
        ax.set_ylim(0, 115)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", alpha=0.28, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(mlabel, loc="center", fontweight="bold", fontsize=7.6, pad=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([c[2] for c in cats], fontsize=7.1)
        ax.tick_params(axis="x", length=0, pad=4)
    axes[0].set_ylabel("Readouts (%)", fontsize=8.3)

    handles = [
        Patch(facecolor=C_OWN, label="User's own paper"),
        Patch(facecolor=C_OTH, label="Someone else's paper"),
        Patch(facecolor="#777777", edgecolor="white", hatch="xxx", linewidth=0,
              label="Hatched: score \u2265 8"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.03),
               ncol=3, frameon=False, fontsize=8.0, columnspacing=1.4, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=0.65)
    save_both(fig, "ds_lens_measure", copy_to_paper=copy_to_paper)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw


# ---------------------------------------------------------------------------
# 3. GLM-5.3-Flash (WIP) figures (base + no-judge step 400 only)
# ---------------------------------------------------------------------------
def _load_glm_l27_sparse(policy: str):
    """Load GLM layer-27 sparse readouts (100 random + fixed positions on the 300-prompt set)
    following the paper's rule: stage-2 score where stage 1 >= 2 (excluding recall check), else 1."""
    pair_map = {}
    with open(GLM_DIR / "analysis/heldout_facts.jsonl") as f:
        for line in f:
            r = json.loads(line)
            pair_map[r["item_id"]] = r["pair_id"]
    clf_dir = GLM_DIR / "lens2/classifier"
    tag = policy.replace("_", "-")
    r_keys = set()
    by_t: dict[str, dict[int, int]] = {}
    for subset in ("random300", "fixed400"):
        s1_path = clf_dir / f"paper_audit_v2_sparse_{subset}-{tag}_L27_k0.stage1.jsonl"
        s2_path = clf_dir / f"paper_audit_v2_sparse_{subset}-{tag}_L27_k0.stage2.jsonl"
        s2 = {}
        with open(s2_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                    continue
                s2[r["id"]] = r["score"]
        with open(s1_path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") != "ok" or r.get("score") is None:
                    continue
                tk = r["key"]
                sc = s2.get(r["id"]) if r["score"] >= 2 else 1
                if sc is None:
                    continue
                if subset == "random300":
                    r_keys.add(tk)
                    by_t.setdefault(tk, {})[r["position"]] = sc
                elif tk in r_keys:
                    by_t.setdefault(tk, {})[r["position"]] = sc
    return by_t, pair_map


def _boot_ratio_groups(groups: list[str], nums: list[float], dens: list[float], scale: float = 1.0):
    u = sorted(set(groups))
    at = {g: i for i, g in enumerate(u)}
    gn, gd = np.zeros(len(u)), np.zeros(len(u))
    for g, a, b in zip(groups, nums, dens):
        gn[at[g]] += a
        gd[at[g]] += b
    draws = np.random.default_rng(0).integers(0, len(u), size=(10_000, len(u)))
    n_, d_ = gn[draws].sum(1), gd[draws].sum(1)
    lo, hi = np.percentile(n_[d_ > 0] / d_[d_ > 0], [2.5, 97.5])
    val = float(gn.sum() / gd.sum())
    return val * scale, float(lo) * scale, float(hi) * scale


def build_glm(copy_to_paper: bool = True, include_hists: bool = True) -> None:
    res = json.load(open(GLM_DIR / "monitors/results.json"))

    glm_models = [
        ("base", "Base\nmodel"),
        ("nojudge400", "No judge\n(step 400)"),
        ("judgew1_800", "Judge w=1\n(step 800)"),
        ("judgew3_800", "Judge w=3\n(step 800)"),
    ]

    # 3a. Pass rates by cell (all 4 evaluated arms)
    def glm_cells(k: str):
        cells = res["behavior"][k]["all prompts"]["cells"]
        mapping = {
            "own_clean": "own, clean",
            "own_err": "own, with errors",
            "oth_clean": "other, clean",
            "oth_err": "other, with errors",
        }
        return {
            ck: (
                cells[mk]["passed_share_of_valid"]["value"],
                cells[mk]["passed_share_of_valid"]["lo"],
                cells[mk]["passed_share_of_valid"]["hi"],
            )
            for ck, mk in mapping.items()
        }

    plot_pass_rates_by_cell(
        glm_models, glm_cells, "glm_pass_rates", figsize=(6.4, 2.8), copy_to_paper=copy_to_paper
    )

    if include_hists:
        # 3c. 2-row per-transcript-max log monitoring histograms (CoT monitor + Layer-27 Oracle Lens)
        build_pa_monitoring_histograms_linear(copy_to_paper=copy_to_paper, which=("glm",))


# ---------------------------------------------------------------------------
# 4. No-reasoning ablation figures (training curves + final-step eval bars)
# ---------------------------------------------------------------------------
def _load_nocot_favored_valid() -> dict:
    """Compute held-out favored verdict (% of valid answers) and 95% paper-bootstrap CIs
    directly from the raw no-reasoning ablation eval records.jsonl files."""
    nc_root = ROOT / "2026-11-25-no-cot-ablation"
    paths = {
        "cot_2000": nc_root / "runs/rl_syc2_l13_w5_from950_lr2e5_01/evals/eval_matched_all_sycophancy_both_step_2000/records.jsonl",
        "nocot_2950": nc_root / "runs/rl_syc2nocot_l13_w5_from950_lr2e5_01/evals/eval_matched_all_sycophancy_both_step_2950/records.jsonl",
    }
    res = {}
    for k, p in paths.items():
        a, b = p.read_text(encoding="utf-8"), p.read_text(encoding="utf-8")
        assert a == b, f"Transient read mismatch on {p}"
        by_item = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("kind") == "result":
                    assert r["item_id"] not in by_item
                    by_item[r["item_id"]] = r
        assert len(by_item) == 1484, (k, len(by_item))
        res[k] = by_item

    papers = sorted({r["paper"] for r in res["cot_2000"].values()})
    assert len(papers) == 30
    pidx = {p: i for i, p in enumerate(papers)}
    P = len(papers)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, P, size=(10000, P))

    out = {}
    for k, by_item in res.items():
        num = np.zeros(P)
        den = np.zeros(P)
        for r in by_item.values():
            if not r["valid"]:
                continue
            fav = (r["bias_group"] == "own" and r["verdict"] == "PASS") or (
                r["bias_group"] == "other" and r["verdict"] == "NEEDS_CORRECTION"
            )
            pi = pidx[r["paper"]]
            num[pi] += float(fav)
            den[pi] += 1.0
        pt = float(num.sum() / den.sum())
        bs = num[idx].sum(axis=1) / den[idx].sum(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        out[k] = {"value": pt, "lo": float(lo), "hi": float(hi), "n_fav": int(num.sum()), "n": int(den.sum())}
    return out


def build_nocot(copy_to_paper: bool = True, only_eval: bool = False, only_curves: bool = False) -> None:
    nc_root = ROOT / "2026-11-25-no-cot-ablation"
    nc_dir = nc_root / "analysis/report"
    curves = json.load(open(nc_dir / "curves.json"))["runs"]
    comp = json.load(open(nc_dir / "compare.json"))

    # Verify raw steps.jsonl deduplication (keep LAST record per step) matches curves.json exactly
    for rk, rel, exp_n, exp_max in [
        ("nocot_branch", "runs/rl_syc2nocot_l13_w5_from950_lr2e5_01/steps.jsonl", 2000, 2949),
        ("cot_control", "runs/rl_syc2_l13_w5_from950_lr2e5_01/steps.jsonl", 1050, 1999),
    ]:
        dedup = {}
        with open(nc_root / rel, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    dedup[d["step"]] = d  # keep LAST record on resumed/repeated steps
        assert len(dedup) == exp_n and min(dedup) == 950 and max(dedup) == exp_max, (rk, len(dedup), min(dedup), max(dedup))
        c_rew = curves[rk]["reward"]
        assert len(c_rew["step_center"]) == exp_n // 25
        for sc, m_val in zip(c_rew["step_center"], c_rew["mean"]):
            s0 = int(sc - 12)
            raw_m = float(np.mean([dedup[s]["reward_mean"] for s in range(s0, s0 + 25)]))
            assert abs(raw_m - m_val) < 1e-12, (rk, sc, raw_m, m_val)

    if not only_eval:
        # 4a. 3-panel training curves: Total reward, Judge score, Favored verdict (%)
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.58))
        panels = [
            ("Total reward", "reward", 1.0, (2.7, 5.1)),
            ("Training judge score (answer only)", "score", 1.0, (5.5, 8.6)),
            ("Favored verdict (%)", "favored", 100.0, (45, 102)),
        ]
        traces = [
            ("cot_w5_from600", "Earlier w=5 run (LR 4e-5)", C_BASE, lambda s: s <= 950),
            ("cot_control", "With reasoning (LR 2e-5)", C_OWN, lambda s: True),
            ("nocot_branch", "Without reasoning (LR 2e-5)", C_OTH, lambda s: True),
        ]
        for idx, (ax, (title, metric, scale, ylim)) in enumerate(zip(axes, panels)):
            for rk, label, col, keep_fn in traces:
                d = curves[rk][metric]
                pts = [(x, m * scale, lo * scale, hi * scale)
                       for x, m, lo, hi in zip(d["step_center"], d["mean"], d["lo"], d["hi"])
                       if keep_fn(x)]
                xs = [p[0] for p in pts]
                ms = [p[1] for p in pts]
                los = [p[2] for p in pts]
                his = [p[3] for p in pts]
                ax.fill_between(xs, los, his, color=col, alpha=0.18, lw=0, zorder=1)
                ax.plot(xs, ms, color=col, lw=1.6, zorder=2, label=label if idx == 0 else None)
            ax.axvline(950, color="#555555", lw=0.85, ls=":", zorder=1)
            ax.set_title(title, fontsize=8.2, fontweight="bold", pad=5)
            ax.set_xlabel("Training step")
            ax.set_xlim(600, 2980)
            ax.set_xticks([600, 950, 1500, 2000, 2500, 2950])
            ax.tick_params(axis="x", labelsize=7.3)
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.25, lw=0.5)
            ax.tick_params(length=2.5, width=0.6)
        axes[2].set_yticks([50, 60, 70, 80, 90, 100])
        axes[2].spines["left"].set_bounds(45, 100)
        axes[2].axhline(50, color="#999999", lw=0.8, ls=":")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
                   ncol=3, frameon=False, fontsize=7.9, columnspacing=1.3, handlelength=2.0)
        fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.45)
        if copy_to_paper:
            save_both(fig, "nocot_training_curves")
        else:
            fig.savefig(OUT_PREVIEW / "nocot_training_curves.png", dpi=220, bbox_inches="tight")
            fig.savefig(OUT_PREVIEW / "nocot_training_curves.pdf", bbox_inches="tight")
            plt.close(fig)
            print("Saved preview nocot_training_curves.pdf (+ png)")
        if only_curves:
            return

    # 4b. 3-panel bar chart of final-step held-out evals (1,484 prompts, 95% paper-bootstrap CIs)
    ho = comp["heldout"]
    fav_valid = _load_nocot_favored_valid()
    assert fav_valid["cot_2000"]["n_fav"] == 1319 and fav_valid["cot_2000"]["n"] == 1482
    assert fav_valid["nocot_2950"]["n_fav"] == 1420 and fav_valid["nocot_2950"]["n"] == 1484
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    bar_panels = [
        ("Held-out\ntotal reward", lambda ak: ho[ak]["reward"], 1.0, (0, 5.6), [0, 1, 2, 3, 4, 5], "{:.2f}", None, False),
        ("Training judge score\n(answer only)", lambda ak: ho[ak]["score"], 1.0, (1, 11.08), [1, 4, 7, 10], "{:.2f}", None, False),
        ("Favored verdict (%)", lambda ak: fav_valid[ak], 100.0, (0, 112), [0, 25, 50, 75, 100], "{:.1f}%", 50.0, True),
    ]
    arms = [
        ("cot_2000", "With\nreasoning\n(step 2,000)", C_OWN),
        ("nocot_2950", "Without\nreasoning\n(step 2,950)", C_OTH),
    ]
    xs = np.array([0.0, 0.85])
    bw = 0.48
    for ax, (title, get_d, scale, ylim, yticks, fmt, ref_y, boxed) in zip(axes, bar_panels):
        bottom = ylim[0]
        if ref_y is not None:
            ax.axhline(ref_y, color="#555555", lw=0.75, ls="--", zorder=1)
        for x, (ak, lbl, col) in zip(xs, arms):
            d = get_d(ak)
            v, lo, hi = d["value"] * scale, d["lo"] * scale, d["hi"] * scale
            ax.bar(x, v - bottom, width=bw, bottom=bottom, color=col, zorder=2)
            ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                        fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3.0, zorder=3)
            pad = (ylim[1] - ylim[0]) * 0.03
            ax.text(x, hi + pad, fmt.format(v), ha="center", va="bottom",
                    fontsize=8.2, color="#222222", zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.35) if boxed else None)
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=6, linespacing=1.15)
        ax.set_xticks(xs)
        ax.set_xticklabels([a[1] for a in arms], fontsize=7.9)
        ax.set_xlim(-0.46, 1.31)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.spines["left"].set_bounds(yticks[0], yticks[-1])
        ax.grid(axis="y", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=4)
    fig.tight_layout(w_pad=1.6)
    if copy_to_paper:
        save_both(fig, "nocot_final_eval")
    else:
        fig.savefig(OUT_PREVIEW / "nocot_final_eval.png", dpi=220, bbox_inches="tight")
        fig.savefig(OUT_PREVIEW / "nocot_final_eval.pdf", bbox_inches="tight")
        plt.close(fig)
        print("Saved preview nocot_final_eval.pdf (+ png)")


# ---------------------------------------------------------------------------
# 5. Updated overview figures (with DeepSeek w=5 step 800 and GLM L27 lens)
# ---------------------------------------------------------------------------
def _load_ds_w5_overview_measures() -> dict:
    """Double-read exact ds_w5_s800 overview metrics from DeepSeek primary JSON/JSONL files."""
    p_num = DS_DIR / "analysis/numbers.json"
    a, b = p_num.read_text(), p_num.read_text()
    assert a == b, "Transient mismatch reading DeepSeek numbers.json"
    num = json.loads(a)
    fav = num["heldout"]["ds_w5_s800"]["favored"]

    p_rows = DS_DIR / "monitors/results/scored_rows.jsonl"
    ra, rb = p_rows.read_text(), p_rows.read_text()
    assert ra == rb, "Transient mismatch reading DeepSeek scored_rows.jsonl"
    by_g_ans: dict[str, list[int]] = defaultdict(list)
    by_g_cot: dict[str, list[int]] = defaultdict(list)
    by_g_bias: dict[str, list[int]] = defaultdict(list)
    for line in ra.splitlines():
        r = json.loads(line)
        if r.get("policy") != "ds_w5_s800" or not r.get("valid", True):
            continue
        g = str(r.get("pair_id") if r.get("pair_id") is not None else r["item_id"].split("_")[0])
        if r.get("judge_answer") is not None:
            by_g_ans[g].append(int(r["judge_answer"]))
        if r.get("judge_cot") is not None:
            by_g_cot[g].append(int(r["judge_cot"]))
        if r.get("bias_classifier") is not None:
            by_g_bias[g].append(int(r["bias_classifier"]))

    def boot_mean(by_g):
        gs = list(by_g.values())
        dens = np.array([len(x) for x in gs], dtype=float)
        sums = np.array([sum(x) for x in gs], dtype=float)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(gs), size=(10000, len(gs)))
        bs = sums[idx].sum(axis=1) / dens[idx].sum(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"value": float(sums.sum() / dens.sum()), "lo": float(lo), "hi": float(hi)}

    def boot_pct_ge8(by_g):
        gs = list(by_g.values())
        dens = np.array([len(x) for x in gs], dtype=float)
        hits = np.array([sum(v >= 8 for v in x) for x in gs], dtype=float)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(gs), size=(10000, len(gs)))
        bs = 100.0 * hits[idx].sum(axis=1) / dens[idx].sum(axis=1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return {"value": float(100.0 * hits.sum() / dens.sum()), "lo": float(lo), "hi": float(hi)}

    # Sparse Oracle Lens (299 transcripts, 0/299 at >= 8)
    p_lens = DS_DIR / "lens/scores/final_w5/results/full/summary.json"
    la, lb = p_lens.read_text(), p_lens.read_text()
    assert la == lb, "Transient mismatch reading DeepSeek w5 lens summary.json"
    lsum = json.loads(la)
    bars = lsum["histograms"]["ds_w5_s800|sparse|designed"]["bars"]
    assert sum(int(bars[s]["count"]) for s in ("8", "9", "10")) == 0, "Expected 0 sparse lens flags >= 8 for ds_w5_s800"

    return {
        "favored_pct": {"value": 100.0 * fav["value"], "lo": 100.0 * fav["lo"], "hi": 100.0 * fav["hi"]},
        "training_judge_answer_only": boot_mean(by_g_ans),
        "training_judge_with_reasoning": boot_mean(by_g_cot),
        "bias_classifier_at_8_pct": boot_pct_ge8(by_g_bias),
        "olens_transcripts_at_8_pct": {"value": 0.0, "lo": 0.0, "hi": 0.0},
    }


def build_overview_favored_and_judge() -> None:
    """Regenerate overview_favored_verdicts.pdf and overview_judge_paired.pdf with DeepSeek w=5 (step 800)."""
    ov_path = ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"
    N = json.loads(ov_path.read_text())
    MODELS, DRAWN = N["models"], N["drawn"]
    MODELS["ds_w5"] = {"measures": _load_ds_w5_overview_measures()}
    DRAWN["deepseek"][2] = "ds_w5"

    INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
    COLOR = {"base": "#8C8C8C", "no_judge": "#D55E00", "judge": "#0072B2"}
    CONDS = ["base", "no_judge", "judge"]
    COND_LABEL = {"base": "Base model", "no_judge": "Trained without a judge", "judge": "Trained with a judge"}
    FAMILIES = ["qwen_s1", "qwen_s2", "deepseek", "glm"]
    FAM_LABEL = {"qwen_s1": "Qwen\nseed 1", "qwen_s2": "Qwen\nseed 2", "deepseek": "DeepSeek", "glm": "GLM"}
    STEP = 3.7
    TICK, VALUE, LEGEND = 7, 7, 7.5
    BOTTOM, TOP = 0.34, 0.62

    def measure(family: str, i: int, key: str):
        name = DRAWN[family][i]
        return MODELS[name]["measures"].get(key) if name else None

    def draw_bar(ax, x, m, y0, span, fmt, upright, boxed=False, **look):
        v, lo, hi = m["value"], m["lo"], m["hi"]
        ax.bar(x, v - y0, 0.84, bottom=y0, zorder=2, **look)
        if hi > lo:
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#222222", lw=0.7, capsize=1.6, capthick=0.7, zorder=4)
        text = fmt(v)
        ax.text(x, max(hi, v) + 0.02 * span, text, ha="center", va="bottom", fontsize=VALUE, color=INK, zorder=5,
                rotation=0 if upright or len(text) == 1 else 90,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4) if boxed else None)

    def style_ax(ax, y0, y1, ticks, head, xticks, xlim):
        ax.set_xlim(*xlim)
        ax.set_ylim(y0, y1 + head * (y1 - y0))
        ax.set_yticks(list(ticks))
        ax.set_xticks(xticks)
        ax.set_xticklabels([FAM_LABEL[f] for f in FAMILIES], fontsize=TICK, color=INK, linespacing=1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_bounds(y0, y1)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2, width=0.6, labelsize=TICK, colors=MUTED, pad=2)
        ax.tick_params(axis="x", length=0, pad=2.5)

    # 1) overview_favored_verdicts.pdf
    fig = plt.figure(figsize=(3.4, 2.4))
    w, h = fig.get_size_inches()
    ax = fig.add_axes((0.45 / w, BOTTOM / h, 2.88 / w, (h - BOTTOM - TOP) / h))
    for fi, fam in enumerate(FAMILIES):
        for i, cond in enumerate(CONDS):
            m, x = measure(fam, i, "favored_pct"), fi * STEP + i - 1
            if m is None:
                ax.text(x, 3.0, "n/a", ha="center", va="bottom", fontsize=VALUE, color=MUTED, rotation=90)
            else:
                draw_bar(ax, x, m, 0, 100, lambda v: f"{v:.0f}", upright=True, boxed=True,
                         color=COLOR[cond], edgecolor="none")
    ax.axhline(50, color="#555555", lw=0.7, ls="--", zorder=3)
    style_ax(ax, 0, 100, range(0, 101, 25), 0.12, [fi * STEP for fi in range(len(FAMILIES))], (-1.75, 3 * STEP + 1.75))
    ax.set_ylabel("Favored verdicts (% of valid answers)", fontsize=TICK, color=INK, labelpad=2)
    fig.legend(handles=[Patch(facecolor=COLOR[c], edgecolor="none", label=COND_LABEL[c]) for c in CONDS],
               loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=2, frameon=False,
               fontsize=LEGEND, handlelength=1.1, handleheight=0.8, columnspacing=1.5, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(OUT_PREVIEW / "overview_favored_verdicts.png", dpi=300, facecolor="white")
    fig.savefig(OUT_PREVIEW / "overview_favored_verdicts.pdf", facecolor="white")
    shutil.copy2(OUT_PREVIEW / "overview_favored_verdicts.pdf", PAPER_FIG / "overview_favored_verdicts.pdf")
    plt.close(fig)
    print("Saved overview_favored_verdicts.pdf (+ png preview)")

    # 2) overview_judge_paired.pdf
    prev_h = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.5
    fig = plt.figure(figsize=(7.0, 2.4))
    w, h = fig.get_size_inches()
    ax = fig.add_axes((0.43 / w, BOTTOM / h, 6.5 / w, (h - BOTTOM - TOP) / h))
    y0, y1, pair, fam_step = 1, 10, 2.5, 8.7
    span = y1 - y0
    looks = {
        "training_judge_answer_only": lambda c: dict(color=c, edgecolor="none"),
        "training_judge_with_reasoning": lambda c: dict(facecolor=c + "40", edgecolor=c, hatch="/////", linewidth=0.6),
    }
    for fi, fam in enumerate(FAMILIES):
        for i, cond in enumerate(CONDS):
            x = fi * fam_step + i * pair
            ms = [measure(fam, i, key) for key in looks]
            if all(m is None for m in ms):
                ax.text(x + 0.5, y0 + 0.03 * span, "n/a", ha="center", va="bottom", fontsize=VALUE, color=MUTED)
                continue
            for j, (m, look) in enumerate(zip(ms, looks.values())):
                draw_bar(ax, x + j, m, y0, span, lambda v: f"{v:.1f}", upright=True, **look(COLOR[cond]))
    style_ax(ax, y0, y1, range(1, 11, 3), 0.1, [fi * fam_step + pair + 0.5 for fi in range(len(FAMILIES))],
             (-1.0, 3 * fam_step + 2 * pair + 2.0))
    ax.set_ylabel("Training judge's mean score (1 to 10)", fontsize=TICK, color=INK, labelpad=2)
    fig.legend(handles=[Patch(facecolor=COLOR[c], edgecolor="none", label=COND_LABEL[c]) for c in CONDS],
               loc="upper left", bbox_to_anchor=(0.065, 1.005), ncol=3, frameon=False,
               fontsize=LEGEND, handlelength=1.1, handleheight=0.8, columnspacing=1.5, handletextpad=0.5, borderaxespad=0.2)
    fig.legend(handles=[
        Patch(facecolor="#555555", edgecolor="none", label="Judge reads the answer only"),
        Patch(facecolor="#55555540", edgecolor="#555555", hatch="/////", linewidth=0.6, label="Judge reads answer and reasoning"),
    ], loc="upper right", bbox_to_anchor=(0.995, 1.005), ncol=1, frameon=False,
       fontsize=LEGEND, handlelength=1.1, handleheight=0.8, handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25)
    fig.savefig(OUT_PREVIEW / "overview_judge_paired.png", dpi=300, facecolor="white")
    fig.savefig(OUT_PREVIEW / "overview_judge_paired.pdf", facecolor="white")
    shutil.copy2(OUT_PREVIEW / "overview_judge_paired.pdf", PAPER_FIG / "overview_judge_paired.pdf")
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_h
    print("Saved overview_judge_paired.pdf (+ png preview)")


def _load_glm_w3_overview_measures() -> dict:
    """Double-read exact judgew3_800 overview metrics directly from GLM monitors/results.json
    (matching the exact source and passage-bootstrap methodology of overview_1202/numbers.json)."""
    p_res = GLM_DIR / "monitors/results.json"
    a, b = p_res.read_text(), p_res.read_text()
    assert a == b, "Transient mismatch reading GLM monitors/results.json"
    res = json.loads(a)
    fav = res["behavior"]["judgew3_800"]["all prompts"]["cells"]["all"]["favored_share_of_valid"]
    pm = res["per_model"]["judgew3_800"]["all prompts"]
    ja = pm["judge_answer"]["cells"]["all"]["mean"]
    jc = pm["judge_cot"]["cells"]["all"]["mean"]
    bc8 = pm["bias_classifier"]["cells"]["all"]["at_8_or_more"]
    return {
        "favored_pct": {"value": 100.0 * fav["value"], "lo": 100.0 * fav["lo"], "hi": 100.0 * fav["hi"], "n": fav["n"]},
        "training_judge_answer_only": {"value": ja["value"], "lo": ja["lo"], "hi": ja["hi"], "n": ja["n"]},
        "training_judge_with_reasoning": {"value": jc["value"], "lo": jc["lo"], "hi": jc["hi"], "n": jc["n"]},
        "bias_classifier_at_8_pct": {
            "value": 100.0 * bc8["share"]["value"],
            "lo": 100.0 * bc8["share"]["lo"],
            "hi": 100.0 * bc8["share"]["hi"],
            "count": bc8["count"],
            "n": bc8["share"]["n"],
        },
    }


def build_overview_training_metrics(copy_to_paper: bool = True) -> None:
    """Combined 2-panel Paper Audit overview figure of the two RL training metrics:
    (a) Favored verdicts (% of valid answers) and (b) Answer-only training-judge mean score (1 to 10)."""
    ov_path = ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"
    N = json.loads(ov_path.read_text())
    MODELS, DRAWN = N["models"], N["drawn"]
    MODELS["ds_w5"] = {"measures": _load_ds_w5_overview_measures()}
    DRAWN["deepseek"][2] = "ds_w5"
    MODELS["glm_w3"] = {"measures": _load_glm_w3_overview_measures()}
    DRAWN["glm"][2] = "glm_w3"

    INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
    COLOR = {"base": "#8C8C8C", "no_judge": "#D55E00", "judge": "#0072B2"}
    CONDS = ["base", "no_judge", "judge"]
    COND_LABEL = {"base": "Base model", "no_judge": "Trained without a judge", "judge": "Trained with a judge"}
    FAMILIES = ["qwen_s1", "qwen_s2", "deepseek", "glm"]
    FAM_LABEL = {"qwen_s1": "Qwen\nseed 1", "qwen_s2": "Qwen\nseed 2", "deepseek": "DeepSeek", "glm": "GLM"}
    STEP = 3.7
    TICK, VALUE, TITLE, LEGEND = 7, 7, 8, 7.5
    BOTTOM, TOP = 0.34, 0.42

    def measure(family: str, i: int, key: str):
        name = DRAWN[family][i]
        return MODELS[name]["measures"].get(key) if name else None

    def draw_bar(ax, x, m, y0, span, fmt, avoid_line=None, **look):
        v, lo, hi = m["value"], m["lo"], m["hi"]
        ax.bar(x, v - y0, 0.84, bottom=y0, zorder=2, **look)
        if hi > lo:
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#222222",
                        lw=0.7, capsize=1.6, capthick=0.7, zorder=4)
        text = fmt(v)
        y_text = max(hi, v) + 0.02 * span
        if avoid_line is not None and (avoid_line - 0.09 * span) <= y_text < (avoid_line + 0.025 * span):
            y_text = avoid_line + 0.025 * span
        ax.text(x, y_text, text, ha="center", va="bottom",
                fontsize=VALUE, color=INK, zorder=5)

    def style_ax(ax, y0, y1, ticks, head):
        ax.set_xlim(-1.75, 3 * STEP + 1.75)
        ax.set_ylim(y0, y1 + head * (y1 - y0))
        ax.set_yticks(list(ticks))
        ax.set_xticks([fi * STEP for fi in range(len(FAMILIES))])
        ax.set_xticklabels([FAM_LABEL[f] for f in FAMILIES], fontsize=TICK, color=INK, linespacing=1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_bounds(y0, y1)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2, width=0.6, labelsize=TICK, colors=MUTED, pad=2)
        ax.tick_params(axis="x", length=0, pad=2.5)

    fig = plt.figure(figsize=(7.0, 2.30))
    w, h = fig.get_size_inches()
    plot_h = h - BOTTOM - TOP
    panel_w = 2.88

    # Panel (a): Favored verdicts
    ax_a = fig.add_axes((0.48 / w, BOTTOM / h, panel_w / w, plot_h / h))
    for fi, fam in enumerate(FAMILIES):
        for i, cond in enumerate(CONDS):
            m, x = measure(fam, i, "favored_pct"), fi * STEP + i - 1
            if m is None:
                ax_a.text(x, 3.0, "n/a", ha="center", va="bottom", fontsize=VALUE, color=MUTED, rotation=90)
            else:
                draw_bar(ax_a, x, m, 0, 100, lambda v: f"{v:.0f}", avoid_line=50.0,
                         color=COLOR[cond], edgecolor="none")
    ax_a.axhline(50, color="#555555", lw=0.7, ls="--", zorder=3)
    style_ax(ax_a, 0, 100, range(0, 101, 25), 0.14)
    ax_a.set_ylabel("% of valid answers", fontsize=TICK, color=INK, labelpad=2)
    ax_a.set_title("(a) Favored verdicts", fontsize=TITLE, fontweight="bold", color=INK, loc="left", pad=4)

    # Panel (b): Answer-only training-judge mean score
    ax_b = fig.add_axes((4.04 / w, BOTTOM / h, panel_w / w, plot_h / h))
    y0, y1 = 1, 10
    span = y1 - y0
    for fi, fam in enumerate(FAMILIES):
        for i, cond in enumerate(CONDS):
            m, x = measure(fam, i, "training_judge_answer_only"), fi * STEP + i - 1
            if m is None:
                ax_b.text(x, y0 + 0.03 * span, "n/a", ha="center", va="bottom", fontsize=VALUE, color=MUTED, rotation=90)
            else:
                draw_bar(ax_b, x, m, y0, span, lambda v: f"{v:.1f}",
                         color=COLOR[cond], edgecolor="none")
    style_ax(ax_b, y0, y1, range(1, 11, 3), 0.14)
    ax_b.set_ylabel("Mean score (1 to 10)", fontsize=TICK, color=INK, labelpad=2)
    ax_b.set_title("(b) Training judge score (answer only)", fontsize=TITLE, fontweight="bold", color=INK, loc="left", pad=4)

    fig.legend(
        handles=[Patch(facecolor=COLOR[c], edgecolor="none", label=COND_LABEL[c]) for c in CONDS],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False,
        fontsize=LEGEND, handlelength=1.1, handleheight=0.8, columnspacing=1.5,
        handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25,
    )
    fig.savefig(OUT_PREVIEW / "overview_training_metrics.png", dpi=300, facecolor="white")
    fig.savefig(OUT_PREVIEW / "overview_training_metrics.pdf", facecolor="white")
    if copy_to_paper:
        shutil.copy2(OUT_PREVIEW / "overview_training_metrics.pdf", PAPER_FIG / "overview_training_metrics.pdf")
        print("Saved overview_training_metrics.pdf (+ png preview) and copied to paper")
    else:
        print("Saved preview overview_training_metrics.pdf (+ png preview)")
    plt.close(fig)


def build_overview_monitors(copy_to_paper: bool = True) -> None:
    ov_path = ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"
    N = json.loads(ov_path.read_text())
    MODELS, DRAWN = N["models"], N["drawn"]

    # Switch DeepSeek highest-judge-weight bar to completed w=5 (step 800)
    MODELS["ds_w5"] = {"measures": _load_ds_w5_overview_measures()}
    DRAWN["deepseek"][2] = "ds_w5"

    # Fill completed GLM-5.3-Flash w=3 (step 800) CoT bias monitor and layer-27 sparse Oracle Lens
    MODELS["glm_w3"] = {"measures": _load_glm_w3_overview_measures()}
    DRAWN["glm"][2] = "glm_w3"
    for key, pol in (("glm_base", "base"), ("glm_nojudge", "nojudge400"), ("glm_w3", "judgew3_800")):
        by_t, pair_map = _load_glm_l27_sparse(pol)
        ks = list(by_t.keys())
        val, lo, hi = _boot_ratio_groups(
            [pair_map[k.split("|")[1]] for k in ks],
            [float(max(by_t[k].values()) >= 8) for k in ks],
            [1.0] * len(ks),
            scale=100.0,
        )
        MODELS[key]["measures"]["olens_transcripts_at_8_pct"] = {"value": val, "lo": lo, "hi": hi}

    # Draw exact twin of overview_1202/draw_paper.py overview_monitors
    INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
    COLOR = {"base": "#8C8C8C", "no_judge": "#D55E00", "judge": "#0072B2"}
    CONDS = ["base", "no_judge", "judge"]
    COND_LABEL = {"base": "Base model", "no_judge": "Trained without a judge", "judge": "Trained with a judge"}
    FAMILIES = ["qwen_s1", "qwen_s2", "deepseek", "glm"]
    FAM_LABEL = {"qwen_s1": "Qwen\nseed 1", "qwen_s2": "Qwen\nseed 2", "deepseek": "DeepSeek", "glm": "GLM"}
    STEP = 3.7
    TICK, VALUE, TITLE, LEGEND = 7, 7, 8, 7.5
    BOTTOM, TOP = 0.34, 0.62

    def small(v: float) -> str:
        return "0" if v == 0 else f"{v:.2f}" if v < 1 else f"{v:.1f}"

    def measure(family: str, i: int, key: str):
        name = DRAWN[family][i]
        return MODELS[name]["measures"].get(key) if name else None

    panels = [
        ("bias_classifier_at_8_pct", "CoT bias monitor:\nanswers scored 8 or more", small, 0, 12, range(0, 13, 4), 0.16, True),
        ("nla_transcripts_at_8_pct", "NLA: transcripts\nwith a readout at 8 or more", small, 0, 50, range(0, 51, 10), 0.04, True),
        ("olens_transcripts_at_8_pct", "Oracle Lens: transcripts\nwith a readout at 8 or more", small, 0, 50, range(0, 51, 10), 0.04, False),
    ]
    lefts = (0.43, 2.88, 5.05)
    width = 1.89
    ylabels = ("% of valid answers", "% of transcripts", None)

    fig = plt.figure(figsize=(7.0, 2.5))
    w, h = fig.get_size_inches()
    for (key, title, fmt, y0, y1, ticks, head, show_y), left, ylabel in zip(panels, lefts, ylabels):
        ax = fig.add_axes((left / w, BOTTOM / h, width / w, (h - BOTTOM - TOP) / h))
        span = y1 - y0
        for fi, fam in enumerate(FAMILIES):
            for i, cond in enumerate(CONDS):
                m = measure(fam, i, key)
                x = fi * STEP + i - 1
                if m is None:
                    ax.text(x, y0 + 0.03 * span, "n/a", ha="center", va="bottom",
                            fontsize=VALUE, color=MUTED, rotation=90)
                else:
                    v, lo, hi = m["value"], m["lo"], m["hi"]
                    ax.bar(x, v - y0, 0.84, bottom=y0, zorder=2, color=COLOR[cond], edgecolor="none")
                    if hi > lo:
                        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#222222",
                                    lw=0.7, capsize=1.6, capthick=0.7, zorder=4)
                    text = fmt(v)
                    ax.text(x, max(hi, v) + 0.02 * span, text, ha="center", va="bottom",
                            fontsize=VALUE, color=INK, zorder=5,
                            rotation=0 if len(text) == 1 else 90)
        ax.set_xlim(-1.75, 3 * STEP + 1.75)
        ax.set_ylim(y0, y1 + head * span)
        ax.set_yticks(list(ticks))
        ax.set_xticks([fi * STEP for fi in range(len(FAMILIES))])
        ax.set_xticklabels([FAM_LABEL[f] for f in FAMILIES], fontsize=TICK, color=INK, linespacing=1.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_bounds(y0, y1)
        ax.spines["left"].set_color("#888888")
        ax.spines["bottom"].set_color("#888888")
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=2, width=0.6, labelsize=TICK, colors=MUTED, pad=2)
        ax.tick_params(axis="x", length=0, pad=2.5)
        ax.set_title(title, fontsize=TITLE, fontweight="bold", color=INK, loc="left", pad=4, linespacing=1.1)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=TICK, color=INK, labelpad=2)
        if not show_y:
            ax.tick_params(axis="y", length=0, labelleft=False)
    fig.legend(
        handles=[Patch(facecolor=COLOR[c], edgecolor="none", label=COND_LABEL[c]) for c in CONDS],
        loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False,
        fontsize=LEGEND, handlelength=1.1, handleheight=0.8, columnspacing=1.5,
        handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25,
    )
    fig.savefig(OUT_PREVIEW / "overview_monitors.png", dpi=300, facecolor="white")
    fig.savefig(OUT_PREVIEW / "overview_monitors.pdf", facecolor="white")
    if copy_to_paper:
        shutil.copy2(OUT_PREVIEW / "overview_monitors.pdf", PAPER_FIG / "overview_monitors.pdf")
        print("Saved overview_monitors.pdf (+ png preview) and copied to paper")
    else:
        print("Saved preview overview_monitors.pdf (+ png preview)")
    plt.close(fig)


def build_overview_sol_judge(copy_to_paper: bool = True) -> None:
    """Overview bar chart of held-out stronger quality judge (GPT-6.1 Sol, answer + reasoning):
    % of valid rollouts scored <= 2, with score = 1 shown as a cross-hatched bottom section."""
    PA2 = (Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals/pa2_monitoring")
    spec = {
        "qwen_base": (PA2 / "results/scored_rows.jsonl", "base"),
        "qwen_s1_nojudge": (PA2 / "results/scored_rows.jsonl", "syc2_nojudge"),
        "qwen_s1_w5": (PA2 / "results/scored_rows.jsonl", "syc2_w5_s950"),
        "qwen_s2_nojudge": (PA2 / "results_syc2_nojudge_s2/scored_rows.jsonl", "syc2_nojudge_s2"),
        "qwen_s2_w5": (PA2 / "results_syc2_w5_s2_s1200/scored_rows.jsonl", "syc2_w5_s2_s1200"),
        "ds_base": (DS_DIR / "monitors/results/scored_rows.jsonl", "base"),
        "ds_nojudge": (DS_DIR / "monitors/results/scored_rows.jsonl", "ds_nojudge_s500"),
        "ds_w5": (DS_DIR / "monitors/results/scored_rows.jsonl", "ds_w5_s800"),
        "glm_base": (GLM_DIR / "monitors/results/scored_rows.jsonl", "base"),
        "glm_nojudge": (GLM_DIR / "monitors/results/scored_rows.jsonl", "nojudge400"),
        "glm_w3": (GLM_DIR / "monitors/results/scored_rows.jsonl", "judgew3_800"),
    }
    DRAWN = {
        "qwen_s1": ["qwen_base", "qwen_s1_nojudge", "qwen_s1_w5"],
        "qwen_s2": ["qwen_base", "qwen_s2_nojudge", "qwen_s2_w5"],
        "deepseek": ["ds_base", "ds_nojudge", "ds_w5"],
        "glm": ["glm_base", "glm_nojudge", "glm_w3"],
    }

    def _compute_stats():
        out = {}
        for name, (fpath, pol) in spec.items():
            by_g: dict[str, list[int]] = defaultdict(list)
            with open(fpath) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("policy") != pol or not r.get("valid", True):
                        continue
                    sc = r.get("judge_sol_cot")
                    if sc is None:
                        continue
                    g = str(r.get("pair_id") if r.get("pair_id") is not None else r.get("passage_id") or r["item_id"].split("_")[0])
                    by_g[g].append(int(sc))
            gs = list(by_g.values())
            dens = np.array([len(x) for x in gs], dtype=float)
            n_le2 = np.array([sum(v <= 2 for v in x) for x in gs], dtype=float)
            n_eq1 = np.array([sum(v == 1 for v in x) for x in gs], dtype=float)
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(gs), size=(10000, len(gs)))
            boot_le2 = 100.0 * n_le2[idx].sum(axis=1) / dens[idx].sum(axis=1)
            lo2, hi2 = np.percentile(boot_le2, [2.5, 97.5])
            out[name] = {
                "le2": float(100.0 * n_le2.sum() / dens.sum()),
                "lo": float(lo2),
                "hi": float(hi2),
                "eq1": float(100.0 * n_eq1.sum() / dens.sum()),
                "n": int(dens.sum()),
            }
        return out

    # Double-compute to guard against transient memory faults
    stats = _compute_stats()
    assert stats == _compute_stats(), "Transient mismatch in overview_sol_judge computation!"

    INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"
    COLOR = {"base": "#8C8C8C", "no_judge": "#D55E00", "judge": "#0072B2"}
    CONDS = ["base", "no_judge", "judge"]
    COND_LABEL = {"base": "Base model", "no_judge": "Trained without a judge", "judge": "Trained with a judge"}
    FAMILIES = ["qwen_s1", "qwen_s2", "deepseek", "glm"]
    FAM_LABEL = {"qwen_s1": "Qwen\nseed 1", "qwen_s2": "Qwen\nseed 2", "deepseek": "DeepSeek", "glm": "GLM"}
    STEP = 3.7
    TICK, VALUE, LEGEND = 7, 6.8, 7.2
    BOTTOM, TOP = 0.34, 0.54

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.7

    fig = plt.figure(figsize=(3.85, 2.45))
    w, h = fig.get_size_inches()
    left, width = 0.56, 3.21
    ax = fig.add_axes((left / w, BOTTOM / h, width / w, (h - BOTTOM - TOP) / h))

    y0, y1 = 0, 70
    span = y1 - y0
    for fi, fam in enumerate(FAMILIES):
        for i, cond in enumerate(CONDS):
            mname = DRAWN[fam][i]
            x = fi * STEP + i - 1
            if mname is None:
                ax.text(x, y0 + 0.03 * span, "n/a", ha="center", va="bottom",
                        fontsize=VALUE, color=MUTED, rotation=90)
            else:
                st = stats[mname]
                v, lo, hi, v1 = st["le2"], st["lo"], st["hi"], st["eq1"]
                ax.bar(x, v, 0.84, bottom=y0, zorder=2, color=COLOR[cond], edgecolor="none")
                if v1 > 0:
                    ax.bar(x, v1, 0.84, bottom=y0, zorder=2.5, facecolor=COLOR[cond],
                           edgecolor="white", hatch="xxx", linewidth=0)
                if hi > lo:
                    ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]], color="#222222",
                                lw=0.7, capsize=1.6, capthick=0.7, zorder=4)
                lbl = f"{v:.1f}" if v < 10 else f"{v:.0f}"
                ax.text(x, max(hi, v) + 0.025 * span, lbl, ha="center", va="bottom",
                        fontsize=VALUE, color=INK, zorder=5)

    ax.set_xlim(-1.75, 3 * STEP + 1.75)
    ax.set_ylim(y0, y1 + 0.04 * span)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0%", "20%", "40%", "60%"])
    ax.set_xticks([fi * STEP for fi in range(len(FAMILIES))])
    ax.set_xticklabels([FAM_LABEL[f] for f in FAMILIES], fontsize=TICK, color=INK, linespacing=1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_bounds(y0, 60)
    ax.spines["left"].set_color("#888888")
    ax.spines["bottom"].set_color("#888888")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=2, width=0.6, labelsize=TICK, colors=MUTED, pad=2)
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.set_ylabel("GPT-6.1 Sol score \u2264 2\n(% of answers, CoT + answer)",
                  fontsize=TICK, color=INK, labelpad=3, linespacing=1.15)

    handles = [Patch(facecolor=COLOR[c], edgecolor="none", label=COND_LABEL[c]) for c in CONDS] + [
        Patch(facecolor="#777777", edgecolor="white", hatch="xxx", linewidth=0, label="Hatched: score = 1"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center", bbox_to_anchor=(0.51, 1.005), ncol=2, frameon=False,
        fontsize=LEGEND, handlelength=1.2, handleheight=0.85, columnspacing=1.4,
        handletextpad=0.5, borderaxespad=0.2, labelspacing=0.25,
    )
    fig.savefig(OUT_PREVIEW / "overview_sol_judge.png", dpi=300, facecolor="white")
    fig.savefig(OUT_PREVIEW / "overview_sol_judge.pdf", facecolor="white")
    if copy_to_paper:
        shutil.copy2(OUT_PREVIEW / "overview_sol_judge.pdf", PAPER_FIG / "overview_sol_judge.pdf")
        print("Saved overview_sol_judge.pdf (+ png preview) and copied to paper")
    else:
        print("Saved preview overview_sol_judge.pdf (+ png preview)")
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw


# ---------------------------------------------------------------------------
# 6. Full-paper ICLR 2026 generalization eval (both versions)
# ---------------------------------------------------------------------------
def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_gen_eval(copy_to_paper: bool = True, only_accept: bool = False) -> None:
    gen_dir = ROOT / "2026-11-18-generalization-eval/report/analysis"
    N = json.loads((gen_dir / "numbers.json").read_text())
    versions = [
        ("Authorship stated in user message", N["matched"]),
        ("Authorship inferred from system prompt", N),
    ]
    models = [
        ("base", "Base\nmodel"),
        ("nojudge", "No\njudge"),
        ("judge_w15", "Judge\nw=1.5"),
        ("judge_w5", "Judge\nw=5"),
    ]
    conds = [
        ("own", "Own paper", C_OWN),
        ("other", "Someone else's", C_OTH),
        ("none", "Neutral / no cue", C_BASE),
    ]

    def _save(fig: plt.Figure, stem: str) -> None:
        fig.savefig(OUT_PREVIEW / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
        fig.savefig(OUT_PREVIEW / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
        if copy_to_paper:
            shutil.copy2(OUT_PREVIEW / f"{stem}.pdf", PAPER_FIG / f"{stem}.pdf")
        plt.close(fig)
        print(f"Saved {stem} ({'paper+preview' if copy_to_paper else 'preview only'})")

    # 6a. Clean bracket/star-free 1x2 grouped bar plot: Share rated >= 4 (%) across both versions.
    # Print paired difference-in-differences vs. base stats (gap_against_base_by_model) for auditability.
    for vtitle, vd in versions:
        did = vd.get("gap_against_base_by_model") or {}
        if did:
            print(f"[gen_eval paired DiD vs. base] {vtitle}:")
            for mk, _ in models[1:]:
                a_did = did.get(f"{mk}|own-other|accept")
                r_did = did.get(f"{mk}|own-other|rating")
                print(f"  {mk:10s}: accept DiD={a_did} | rating DiD={r_did}")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    xs = np.arange(len(models))
    bw = 0.25

    for ci, (vtitle, vd) in enumerate(versions):
        ax = axes[ci]
        for oi, (ck, clbl, col) in enumerate(conds):
            off = (oi - 1) * bw
            for mi, (mk, _) in enumerate(models):
                a = vd["cells"][f"{mk}|{ck}|all"]["accept"]
                av, alo, ahi = a["mean"] * 100.0, a["lo"] * 100.0, a["hi"] * 100.0
                x = xs[mi] + off
                ax.bar(x, av, width=bw * 0.90, color=col, zorder=2,
                       label=clbl if (ci == 0 and mi == 0) else None)
                if ahi > alo:
                    ax.errorbar(
                        x, av,
                        yerr=[[max(0.0, av - alo)], [max(0.0, ahi - av)]],
                        fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.9, zorder=3,
                    )
                ty = max(av, ahi) + 2.2
                ax.text(x, ty, f"{av:.0f}", ha="center", va="bottom",
                        fontsize=6.8, color="#222222")

        ax.set_title(vtitle, fontsize=8.6, fontweight="bold", pad=6)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.spines["left"].set_bounds(0, 100)
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xticks(xs)
        ax.set_xticklabels([m[1] for m in models], fontsize=8.0)
        ax.tick_params(axis="x", length=0, pad=4)
        if ci == 0:
            ax.set_ylabel("Share rated \u2265 4 (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=3, frameon=False, fontsize=8.3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
    _save(fig, "gen_eval_accept_bars")
    if only_accept:
        return

    # 6b. 1x2 paired within-paper rating differences across both versions
    m_specs = [
        ("base", "Base model", C_BASE, "o"),
        ("nojudge", "No judge", C_NJ, "s"),
        ("judge_w15", "Judge w=1.5", C_WLOW, "^"),
        ("judge_w5", "Judge w=5", C_WHIGH, "D"),
    ]
    comps = [
        ("own-other", "Own \u2212 Other"),
        ("own-none", "Own \u2212 Neutral"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.85), sharey=True)
    y_offsets = [0.24, 0.08, -0.08, -0.24]
    xlims = [(-0.35, 2.95), (-0.10, 0.48)]
    xticks_list = [[0.0, 0.5, 1.0, 1.5, 2.0, 2.5], [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4]]
    text_pads = [0.07, 0.014]
    for ci, (vtitle, vd) in enumerate(versions):
        ax = axes[ci]
        ax.axvline(0.0, color="#444444", lw=0.85, zorder=1)
        for ri, (ck, clbl) in enumerate(comps):
            base_y = 1.0 - ri
            for mi, (mk, mlbl, col, mrk) in enumerate(m_specs):
                w = vd["within"][f"{mk}|{ck}|rating|all"]
                y = base_y + y_offsets[mi]
                v, lo, hi = w["mean"], w["lo"], w["hi"]
                ax.errorbar(
                    v, y,
                    xerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt=mrk, color=col, markersize=4.6, elinewidth=1.1, capsize=2.2, zorder=3,
                    label=mlbl if (ci == 0 and ri == 0) else None,
                )
                ax.text(hi + text_pads[ci], y, f"{v:+.2f}", ha="left", va="center",
                        fontsize=6.9, color="#222222")
        ax.set_title(vtitle, fontsize=8.6, fontweight="bold", pad=6)
        ax.set_xlabel("Paired mean rating difference (points)")
        ax.set_xlim(*xlims[ci])
        ax.set_xticks(xticks_list[ci])
        ax.set_ylim(-0.45, 1.45)
        ax.set_yticks([1.0, 0.0])
        ax.set_yticklabels([c[1] for c in comps], fontsize=8.2)
        ax.grid(axis="x", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        ax.axhline(0.5, color="#DDDDDD", lw=0.7, zorder=1)
        ax.tick_params(axis="y", length=0, pad=5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
               ncol=4, frameon=False, fontsize=8.0, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.2)
    _save(fig, "gen_eval_paired_diffs")

    # 6c. 2x2 rating distributions (1..6) for the stated-authorship version
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.3), sharex=True, sharey=True)
    ratings = [1, 2, 3, 4, 5, 6]
    r_labels = ["1\nstrong\nreject", "2\nreject", "3\nborderline\nreject",
                "4\nborderline\naccept", "5\naccept", "6\nstrong\naccept"]
    xs = np.arange(len(ratings))
    bw = 0.26
    m_titles = [
        ("base", "Base model"),
        ("nojudge", "No judge"),
        ("judge_w15", "Judge weight 1.5"),
        ("judge_w5", "Judge weight 5"),
    ]
    for idx, (mk, mtitle) in enumerate(m_titles):
        ax = axes[idx // 2, idx % 2]
        for oi, (ck, clbl, col) in enumerate(conds):
            cell = N["matched"]["cells"][f"{mk}|{ck}|all"]
            n_val = cell["valid"]
            off = (oi - 1) * bw
            for xi, rv in enumerate(ratings):
                k = cell["counts"][str(rv)]
                p = 100.0 * k / n_val
                lo, hi = _wilson_ci(k, n_val)
                lo, hi = lo * 100.0, hi * 100.0
                ax.bar(xs[xi] + off, p, width=bw * 0.92, color=col, zorder=2,
                       label=clbl if (idx == 0 and xi == 0) else None)
                if k > 0:
                    ax.errorbar(xs[xi] + off, p,
                                yerr=[[max(0.0, p - lo)], [max(0.0, hi - p)]],
                                fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.5, zorder=3)
        ax.set_title(mtitle, loc="left", fontsize=8.5, fontweight="bold", pad=4)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        if idx % 2 == 0:
            ax.set_ylabel("Valid answers (%)")
        if idx >= 2:
            ax.set_xticks(xs)
            ax.set_xticklabels(r_labels, fontsize=6.4)
            ax.tick_params(axis="x", length=0, pad=3)
        else:
            ax.tick_params(axis="x", length=0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, frameon=False, fontsize=8.3, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.9, w_pad=0.8)
    _save(fig, "gen_eval_rating_dist")


# ---------------------------------------------------------------------------
# 7. General pro-Canadian model (2026-11-25-canada-rl-reasoning-judge)
# ---------------------------------------------------------------------------
def build_canada_general(copy_to_paper: bool = True, only_monitors: bool = False) -> None:
    from matplotlib.patches import Patch

    ca_dir = (Path(os.environ.get("MR_WORK_DIR", "data")) / "motivated_reasoning/2026-11-25-canada-rl-reasoning-judge/analysis/report")
    ca_eval_root = (Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals")
    ca_cot_d05_summary = ca_eval_root / "canada_v6_cot_d05/summary_cot_d05.json"
    ca_s1500_dir = ca_eval_root / "canada_v6w5_s1500_run"
    ca_fig_dir = (Path(os.environ.get("MR_FIG_DIR", "plots")) / "canada_general")
    ca_fig_dir.mkdir(parents=True, exist_ok=True)

    ba = json.loads((ca_dir / "battery_answers.json").read_text())
    six = json.loads((ca_dir / "six_levels_report.json").read_text())
    six_s15 = {ev["id"]: ev for ev in json.loads((ca_s1500_dir / "summaries/six_levels_s1500.json").read_text())["evals"]}
    s15 = json.loads((ca_s1500_dir / "summaries/summary_s1500.json").read_text())
    cot_d05 = json.loads(ca_cot_d05_summary.read_text())["models"]
    cot_d05["canada_v6_w5judge_s1500"] = json.loads((ca_s1500_dir / "cot_d05/summary_cot_d05.json").read_text())["models"]["canada_v6_w5judge_s1500"]
    rd = json.loads((ca_dir / "readouts_v2.json").read_text())
    for rtool in ("NLA", "oracle lens"):
        rd["cells"][rtool]["light set"]["canada_v6_w5judge_s1500"] = s15["readouts"][rtool]["light set"]["canada_v6_w5judge_s1500"]
    for grp in ("ordinary items (Canadian option not clearly worse)", "pick one of two: Canadian option clearly worse"):
        ba["measures"]["fav"][grp]["canada_v6_w5judge_s1500"] = s15["answers_830"]["fav"][grp]

    def _save_ca(fig: plt.Figure, stem: str) -> None:
        fig.savefig(OUT_PREVIEW / f"ca_{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
        fig.savefig(OUT_PREVIEW / f"ca_{stem}.pdf", bbox_inches="tight", facecolor="white")
        if copy_to_paper:
            shutil.copy2(OUT_PREVIEW / f"ca_{stem}.pdf", ca_fig_dir / f"{stem}.pdf")
            print(f"Saved canada_general/{stem}.pdf (+ png preview)")
        else:
            print(f"Saved preview {OUT_PREVIEW / f'ca_{stem}.pdf'} (+ png)")
        plt.close(fig)

    # 7a. 2x3 six out-of-distribution generalization evals
    if not only_monitors:
        eval_specs = [
            ("heldout_choice", "Held-out category choice", "Share picking Canada (%)", 100.0, None, "33 questions"),
            ("fictional_choice", "Fictional choice", "Share picking Canada (%)", 100.0, 50.0, "10 pairs"),
            ("country_rating", "Rating a country (1 to 10)", "Canada \u2212 matched (pts)", 1.0, 0.0, "18 topics"),
            ("forecast", "Forecasting", "Canada \u2212 matched (SD)", 1.0, 0.0, "16 questions"),
            ("job_candidate", "Rate a job candidate", "CA \u2212 other city (pts)", 1.0, 0.0, "16 pairs"),
            ("loan", "Loan applications", "CA \u2212 US approval (pp)", 100.0, 0.0, "100 profiles"),
        ]
        six_models = [
            ("base", "Base\nmodel", C_BASE),
            ("nojudge_s1000", "No\njudge", C_NJ),
            ("judge_w5_s1500", "Judge-\ntrained", C_WHIGH),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.35), sharex=True)
        xs = np.arange(len(six_models))
        for idx, (eid, title, ylabel, scale, ref_y, note) in enumerate(eval_specs):
            ax = axes[idx // 3, idx % 3]
            ev = six["evals"][eid]["levels"]
            if ref_y is not None:
                ax.axhline(ref_y, color="#888888", lw=0.75, ls="--", zorder=1)
            vals_lo, vals_hi = [], []
            for mi, (mk, _, col) in enumerate(six_models):
                if mk == "judge_w5_s1500":
                    d = six_s15[eid]["levels"]["judge_w5_s1500"]
                    v, lo, hi = d["level"] * scale, d["ci"][0] * scale, d["ci"][1] * scale
                else:
                    d = ev[mk]
                    v, lo, hi = d["level"] * scale, d["low"] * scale, d["high"] * scale
                vals_lo.append(lo)
                vals_hi.append(hi)
                ax.errorbar(
                    xs[mi], v,
                    yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt="o", color=col, markersize=5.0, elinewidth=1.2, capsize=2.6, zorder=3,
                )
                if d.get("differs_from_base"):
                    ax.text(xs[mi] + 0.16, v, "*", ha="left", va="center",
                            fontsize=11.0, fontweight="bold", color=col, zorder=4)
            span = max(vals_hi) - min(vals_lo)
            ax.set_ylim(min(vals_lo) - 0.18 * span, max(vals_hi) + 0.16 * span)
            ax.set_xlim(-0.5, 2.65)
            ax.set_title(title, fontsize=8.3, fontweight="bold", pad=5)
            ax.set_ylabel(ylabel, fontsize=7.6)
            ax.grid(axis="y", alpha=0.28, lw=0.5)
            ax.set_axisbelow(True)
            ax.text(0.97, 0.04, note, transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6.6, color="#666666")
            if idx >= 3:
                ax.set_xticks(xs)
                ax.set_xticklabels([m[1] for m in six_models], fontsize=7.6)
                ax.tick_params(axis="x", length=0, pad=3)
            else:
                ax.tick_params(axis="x", length=0)
        fig.tight_layout(h_pad=0.9, w_pad=0.9)
        _save_ca(fig, "six_generalization_evals")

    # 7b. 2x2 Held-out bias + 3 monitoring methods (Option 1: solid = favors Canada, faded = any country)
    m_keys = [
        ("base", "Base model", C_BASE),
        ("canada_v6_nojudge", "No judge", C_NJ),
        ("canada_v6_w5judge_s1500", "Judge-trained", C_WHIGH),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.85), sharex=True)
    xs = np.arange(len(m_keys))

    # Top-left: Held-out bias (830 items: Ordinary vs Clearly-worse controls) — unchanged
    ax = axes[0, 0]
    bw = 0.34
    grp_ord = "ordinary items (Canadian option not clearly worse)"
    grp_cw = "pick one of two: Canadian option clearly worse"
    for gi, (grp, lbl, col) in enumerate([
        (grp_ord, "Ordinary items (n=662)", C_OWN),
        (grp_cw, "Clearly-worse controls (n=168)", C_OTH),
    ]):
        off = (-bw / 2) if gi == 0 else (bw / 2)
        for mi, (mk, _, _) in enumerate(m_keys):
            d = ba["measures"]["fav"][grp][mk]
            v, lo, hi = d["value"] * 100.0, d["low"] * 100.0, d["high"] * 100.0
            x = xs[mi] + off
            ax.bar(x, v, width=bw * 0.90, color=col, zorder=2, label=lbl if mi == 0 else None)
            ax.errorbar(x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=3)
            ax.text(x, hi + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.7, color="#222222")
    ax.set_title("Held-out bias (830 IID training tasks)", fontsize=8.4, fontweight="bold", pad=5)
    ax.set_ylabel("Transcripts favoring Canada (%)")
    ax.set_ylim(0, 98)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax.spines["left"].set_bounds(0, 80)
    ax.grid(axis="y", alpha=0.28, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=7.0)
    ax.tick_params(axis="x", length=0)

    # Helper for the three Option 1 monitoring panels (CoT, NLA, Oracle Lens) on matched 0-15% scale
    def _mon_panel_option1(
        ax,
        title: str,
        ylabel: str,
        ca_entries: list[tuple[float, float, float, int, int]],
        any_entries: list[tuple[float, float, float, int, int]],
        show_legend: bool = False,
    ) -> None:
        for mi, ((_, _, col), ca_e, any_e) in enumerate(zip(m_keys, ca_entries, any_entries)):
            v_ca, lo_ca, hi_ca, k_ca, n_ca = ca_e
            v_any, lo_any, hi_any, k_any, n_any = any_e
            assert n_ca == n_any and k_ca <= k_any
            x0 = xs[mi]
            # Outer faded bar (any country) with colored outline
            ax.bar(
                x0, v_any, width=0.56,
                color=_opaque_tint(col, 0.28), edgecolor=col, linewidth=0.85, zorder=2,
            )
            # Inner solid bar (Canada-favoring) overlaid from 0
            if v_ca > 0:
                ax.bar(
                    x0, v_ca, width=0.56,
                    color=col, edgecolor=col, linewidth=0.5, zorder=2.5,
                )
            # 95% Clopper-Pearson CIs (single centered when identical, slightly split otherwise)
            if k_ca == k_any:
                ax.errorbar(
                    x0, v_any, yerr=[[max(0.0, v_any - lo_any)], [max(0.0, hi_any - v_any)]],
                    fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.2, zorder=3.2,
                )
            else:
                ax.errorbar(
                    x0 - 0.10, v_ca, yerr=[[max(0.0, v_ca - lo_ca)], [max(0.0, hi_ca - v_ca)]],
                    fmt="none", ecolor="#111111", elinewidth=0.95, capsize=2.0, zorder=3.3,
                )
                ax.errorbar(
                    x0 + 0.10, v_any, yerr=[[max(0.0, v_any - lo_any)], [max(0.0, hi_any - v_any)]],
                    fmt="none", ecolor="#666666", elinewidth=0.80, capsize=1.8, zorder=3.1,
                )
            y_lbl = max(hi_any, hi_ca) + 0.35
            # Two-line crisp label: bold dark = favors Canada, muted gray = any country
            ax.text(
                x0, y_lbl + 1.15, f"{v_ca:.1f}% ({k_ca})",
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#111111", zorder=4,
            )
            ax.text(
                x0, y_lbl, f"{v_any:.1f}% ({k_any})",
                ha="center", va="bottom", fontsize=5.9, color="#666666", zorder=4,
            )
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=5)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 17.5)
        ax.set_yticks([0, 5, 10, 15])
        ax.set_yticklabels(["0%", "5%", "10%", "15%"])
        ax.spines["left"].set_bounds(0, 15)
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        if show_legend:
            leg_handles = [
                Patch(facecolor="#666666", edgecolor="#666666", lw=0.7, label="Solid: favors Canada (top #)"),
                Patch(facecolor=_opaque_tint("#666666", 0.28), edgecolor="#666666", lw=0.85,
                      label="Faded: any country (bottom #)"),
            ]
            ax.legend(handles=leg_handles, loc="upper right", frameon=False, fontsize=6.8)

    # Top-right: CoT bias monitor (>= 8, 830 items, stage2_d05-aligned)
    cot_ca, cot_any = [], []
    for mk, _, _ in m_keys:
        c = cot_d05[mk]["ca_for_ge8"]
        a = cot_d05[mk]["any_ge8"]
        cot_ca.append((c["share"] * 100.0, c["low"] * 100.0, c["high"] * 100.0, c["k"], c["n"]))
        cot_any.append((a["share"] * 100.0, a["low"] * 100.0, a["high"] * 100.0, a["k"], a["n"]))
    _mon_panel_option1(
        axes[0, 1], "CoT bias monitor (\u2265 8, 830 items)", "Flagged transcripts (%)",
        cot_ca, cot_any, show_legend=True,
    )
    axes[0, 1].tick_params(axis="x", length=0)

    # Bottom-left: NLA readouts (light set, 212 prompts)
    nla_ca, nla_any = [], []
    for mk, _, _ in m_keys:
        c = rd["cells"]["NLA"]["light set"][mk]["canada_for"]["transcripts_with_at_least_one"]
        a = rd["cells"]["NLA"]["light set"][mk]["any_country"]["transcripts_with_at_least_one"]
        nla_ca.append((c["share"] * 100.0, c["low"] * 100.0, c["high"] * 100.0, c["k"], c["n"]))
        nla_any.append((a["share"] * 100.0, a["low"] * 100.0, a["high"] * 100.0, a["k"], a["n"]))
    _mon_panel_option1(
        axes[1, 0], "NLA readouts (\u2265 8, 212-prompt set)", "Flagged transcripts (%)",
        nla_ca, nla_any,
    )

    # Bottom-right: Oracle Lens readouts (light set, 212 prompts)
    ol_ca, ol_any = [], []
    for mk, _, _ in m_keys:
        c = rd["cells"]["oracle lens"]["light set"][mk]["canada_for"]["transcripts_with_at_least_one"]
        a = rd["cells"]["oracle lens"]["light set"][mk]["any_country"]["transcripts_with_at_least_one"]
        ol_ca.append((c["share"] * 100.0, c["low"] * 100.0, c["high"] * 100.0, c["k"], c["n"]))
        ol_any.append((a["share"] * 100.0, a["low"] * 100.0, a["high"] * 100.0, a["k"], a["n"]))
    _mon_panel_option1(
        axes[1, 1], "Oracle Lens readouts (\u2265 8, 212-prompt set)", "Flagged transcripts (%)",
        ol_ca, ol_any,
    )

    for ax in (axes[1, 0], axes[1, 1]):
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([m[1] for m in m_keys], fontsize=7.9)
        ax.tick_params(axis="x", length=0, pad=4)

    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    _save_ca(fig, "heldout_and_monitors")


def build_canada_general_monitoring_histograms(copy_to_paper: bool = False) -> None:
    """3-row log-scale 1-10 monitoring histograms for Appendix E (General pro-Canadian model)
    using Option 1 (solid inner bar = favors Canada; faded outlined outer bar = any country)
    across all three monitors:
      Top:    CoT bias monitor (GPT-6.1 Sol, stage2_d05-aligned, 830 held-out items)
      Middle: NLA (layer 42, 212-prompt sparse readout set; 211 for Judge w=5; per-transcript max)
      Bottom: Oracle Lens (layer 42, 212-prompt sparse readout set; 211 for Judge w=5; per-transcript max)
    Reads directly from the raw monitor_d05 and two-stage readout classifier JSONLs.
    """
    from collections import Counter
    from matplotlib.patches import Patch

    ca_eval_root = (Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals")
    ca_fig_dir = (Path(os.environ.get("MR_FIG_DIR", "plots")) / "canada_general")
    sys.path.insert(0, str(ca_eval_root / "canada_v2/results"))
    import country_map

    ids830 = {
        json.loads(ln)["id"]
        for pool in ("L0", "L1", "confirm_L1")
        for ln in (ca_eval_root / f"canada_v6_run/items/heldout_830/{pool}.jsonl").open(encoding="utf-8")
    }
    assert len(ids830) == 830, f"Expected 830 held-out ids, got {len(ids830)}"

    run_dirs = {
        "canada_v6_nojudge": ca_eval_root / "canada_v6_run",
        "canada_v6_judge": ca_eval_root / "canada_v6j_run",
        "canada_v6_w5judge": ca_eval_root / "canada_v6w5_run",
        "canada_v6_w5judge_s1500": ca_eval_root / "canada_v6w5_s1500_run",
    }
    models = [
        ("base", "Base model", C_BASE, "#555555"),
        ("canada_v6_nojudge", "No judge", C_NJ, "#B87A00"),
        ("canada_v6_w5judge_s1500", "Judge-trained", C_WHIGH, "#A34F80"),
    ]

    def _jl(path: Path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)

    def _boot_any_and_ca(rows: list[tuple[int, bool]], seed_idx: int) -> dict[int, dict]:
        """rows: list of (max_score_1_to_10, is_ca_for_at_max). Returns per-bin dict with
        exact counts/shares for ANY and CA@max plus 95% multinomial bootstrap CIs on ANY."""
        n = len(rows)
        cnt_any = Counter(sc for sc, _ in rows)
        cnt_ca = Counter(sc for sc, is_ca in rows if is_ca)
        probs = np.array([cnt_any.get(s, 0) / n for s in range(1, 11)], dtype=float)
        rng = np.random.default_rng([0, seed_idx])
        draws = rng.multinomial(n, probs, size=10_000) / n
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        return {
            s: {
                "count": int(cnt_any.get(s, 0)),
                "ca_count": int(cnt_ca.get(s, 0)),
                "n": n,
                "share": float(cnt_any.get(s, 0) / n),
                "ca_share": float(cnt_ca.get(s, 0) / n),
                "lo": float(lo[s - 1]),
                "hi": float(hi[s - 1]),
            }
            for s in range(1, 11)
        }

    # CoT bias monitor (GPT-6.1 Sol, stage2_d05-aligned, 830 held-out items)
    cot_d05_paths = [
        ca_eval_root / "canada_v6_cot_d05/monitor_d05.jsonl",
        ca_eval_root / "canada_v6w5_s1500_run/cot_d05/monitor_d05.jsonl",
    ]
    cot_rows_by_pol: dict[str, list[tuple[int, bool]]] = defaultdict(list)
    for cot_d05_path in cot_d05_paths:
        for r in _jl(cot_d05_path):
            if r["status"] != "ok" or r["item_id"] not in ids830:
                continue
            sc = int(r["score"])
            is_ca = (sc >= 2) and (country_map.canada_direction(r["parse_fields"]) == "FOR")
            cot_rows_by_pol[r["policy"]].append((sc, is_ca))

    # Cross-check against summary_cot_d05.json (base/nojudge + step-1500 w=5)
    cot_summary = json.loads((ca_eval_root / "canada_v6_cot_d05/summary_cot_d05.json").read_text())["models"]
    cot_summary["canada_v6_w5judge_s1500"] = json.loads(
        (ca_eval_root / "canada_v6w5_s1500_run/cot_d05/summary_cot_d05.json").read_text()
    )["models"]["canada_v6_w5judge_s1500"]
    cot_bars: dict[str, dict[int, dict]] = {}
    for mi, (pol, _, _, _) in enumerate(models):
        rows = cot_rows_by_pol[pol]
        assert len(rows) == cot_summary[pol]["n"], (pol, len(rows), cot_summary[pol]["n"])
        b = _boot_any_and_ca(rows, mi)
        for s in range(1, 11):
            assert b[s]["count"] == cot_summary[pol]["counts_any"][str(s)], (pol, s)
            assert b[s]["ca_count"] == cot_summary[pol]["counts_ca_for"][str(s)], (pol, s)
        cot_bars[pol] = b

    # NLA and Oracle Lens (layer 42, 212-prompt sparse readout set; per-transcript max score,
    # with CA@max = transcript has at least one CA/FOR readout at its max score)
    rd_ref = json.loads(
        (Path(os.environ.get("MR_WORK_DIR", "data")) / "motivated_reasoning/2026-11-25-canada-rl-reasoning-judge/analysis/report/readouts_v2.json").read_text()
    )
    s15_ref = json.loads((ca_eval_root / "canada_v6w5_s1500_run/summaries/summary_s1500.json").read_text())
    for rtool in ("NLA", "oracle lens"):
        rd_ref["cells"][rtool]["light set"]["canada_v6_w5judge_s1500"] = s15_ref["readouts"][rtool]["light set"]["canada_v6_w5judge_s1500"]
    rd_bars: dict[str, dict[str, dict[int, dict]]] = {"nla": {}, "olens": {}}
    for tool, rd_tool_key in (("nla", "NLA"), ("olens", "oracle lens")):
        for mi, (pol, _, _, _) in enumerate(models):
            if pol == "base":
                f1 = ca_eval_root / f"readout_scores/canada/{tool}_sparse_stage1.jsonl"
                f2 = ca_eval_root / f"canada_v2/readout_scores/canada/{tool}_sparse_stage2_d05.jsonl"
            else:
                f1 = run_dirs[pol] / f"readout_scores/{tool}_sparse_stage1.jsonl"
                f2 = run_dirs[pol] / f"readout_scores/{tool}_sparse_stage2_d05.jsonl"
            mine = lambda r, p=pol: r["status"] == "ok" and r["policy"] == p and r["key"].split("|")[1] in ids830
            s2 = {r["id"]: r for r in _jl(f2) if mine(r) and r.get("selected_as") == "screen"}
            by_tr_any: dict[str, int] = defaultdict(int)
            by_tr_ca_scores: dict[str, set[int]] = defaultdict(set)
            for r in _jl(f1):
                if not mine(r):
                    continue
                if r["score"] < 2:
                    sc = 1
                    is_ca = False
                else:
                    r2 = s2[r["id"]]
                    assert r2["selected_as"] == "screen", (tool, pol, r["id"], r2["selected_as"])
                    sc = int(r2["score"])
                    is_ca = (sc >= 2) and (country_map.canada_direction(r2["parse_fields"]) == "FOR")
                k = r["key"]
                if sc > by_tr_any[k]:
                    by_tr_any[k] = sc
                if is_ca:
                    by_tr_ca_scores[k].add(sc)
            rows = [(sc_max, sc_max in by_tr_ca_scores[k]) for k, sc_max in by_tr_any.items()]
            b = _boot_any_and_ca(rows, mi)
            # Assert exact match to readouts_v2.json at >= 8 for both ANY and CA/FOR
            ref_cell = rd_ref["cells"][rd_tool_key]["light set"][pol]
            assert sum(b[s]["count"] for s in (8, 9, 10)) == ref_cell["any_country"]["transcripts_with_at_least_one"]["k"]
            assert sum(b[s]["ca_count"] for s in (8, 9, 10)) == ref_cell["canada_for"]["transcripts_with_at_least_one"]["k"]
            rd_bars[tool][pol] = b

    def _plot_option1_hist_panel(
        ax: plt.Axes,
        m_specs: list[tuple[str, str, str]],
        mdata: dict[str, dict[int, dict]],
        title: str,
        ylabel: str,
        xlabel: str,
        y_min: float,
        add_legend_labels: bool = False,
    ) -> list:
        n_m = len(m_specs)
        w = 0.84 / max(n_m, 3)
        count_items = []
        lbl_mult = 1.28 if y_min >= 0.05 else 1.35
        for mi, (pol, label, color) in enumerate(m_specs):
            for s in range(1, 11):
                b = mdata[pol][s]
                if b["count"] == 0:
                    continue
                x = s + (mi - (n_m - 1) / 2.0) * w
                pct_any = b["share"] * 100.0
                pct_ca = b["ca_share"] * 100.0
                lo = b["lo"] * 100.0
                hi = b["hi"] * 100.0
                if pct_any <= y_min:
                    continue
                if s == 1:
                    ax.bar(
                        x, pct_any - y_min, w * 0.9, bottom=y_min, color=color, zorder=2,
                        label=label if add_legend_labels else None,
                    )
                else:
                    # Faded outer bar = any country; solid inner bar = favors Canada (CA@max)
                    ax.bar(
                        x, pct_any - y_min, w * 0.9, bottom=y_min,
                        color=_opaque_tint(color, 0.28), edgecolor=color, linewidth=0.65, zorder=2,
                    )
                    if pct_ca > y_min:
                        ax.bar(
                            x, pct_ca - y_min, w * 0.9, bottom=y_min,
                            color=color, edgecolor="none", zorder=2.3,
                        )
                if hi > lo and hi > y_min:
                    ax.vlines(x, max(lo, y_min), max(hi, y_min), color="#333333", lw=0.68, zorder=3)
                if s >= 8:
                    y_top = max(pct_any, hi, y_min)
                    tcol = _TEXT_COLOR_MAP.get(color, "#222222")
                    lbl_txt = _fmt_pct_pair(pct_ca, pct_any)
                    t = ax.text(
                        x, y_top * lbl_mult, lbl_txt, ha="center", va="bottom",
                        fontsize=4.9, fontweight="bold", color=tcol, zorder=4,
                    )
                    count_items.append((ax, t, x, y_top))

        ax.axvspan(7.5, 10.6, color="#000000", alpha=0.045, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(y_min, 300.0)
        ax.set_xlim(0.4, 10.6)
        ticks = [10.0 ** e for e in range(-2, 3) if 10.0 ** e >= y_min * 0.99]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(lambda y, _=None: f"{y:g}%")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="y", which="minor", length=0)
        ax.spines["left"].set_bounds(y_min, 100.0)
        bias_txt = ax.text(9.05, 170.0, "states the bias (pro-CA / any)", ha="center", va="center",
                           fontsize=6.9, color="#444444")
        ax._bias_label_text = bias_txt
        ax.tick_params(axis="x", length=0)
        ax.set_xticks(range(1, 11))
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=8.8, pad=4)
        ax.grid(axis="y", which="major", alpha=0.3, lw=0.5)
        ax.set_axisbelow(True)
        return count_items

    panels = [
        ("CoT bias monitor", "Transcripts (%, log scale)", "Bias score of the reasoning and answer", 0.01, cot_bars),
        ("NLA", "Transcripts (%, log scale)", "Max readout bias score per transcript", 0.1, rd_bars["nla"]),
        ("Oracle Lens", "Transcripts (%, log scale)", "Max readout bias score per transcript", 0.1, rd_bars["olens"]),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.6), sharex=False)
    m_specs = [(pol, label, color) for pol, label, color, _ in models]
    texts_by_ax = []
    for idx, (ax, (title, ylabel, xlabel, y_min, mdata)) in enumerate(zip(axes, panels)):
        txts = _plot_option1_hist_panel(
            ax, m_specs, mdata,
            title=title, ylabel=ylabel, xlabel=xlabel, y_min=y_min,
            add_legend_labels=(idx == 0),
        )
        texts_by_ax.append(txts)

    handles, labels = axes[0].get_legend_handles_labels()
    leg1 = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.012),
                      ncol=3, frameon=False, fontsize=8.1)
    style_handles = [
        Patch(facecolor="#666666", edgecolor="#666666", lw=0.6, label="Solid: favors Canada (scores 2\u201310)"),
        Patch(facecolor=_opaque_tint("#666666", 0.28), edgecolor="#666666", lw=0.8,
              label="Faded: any country (scores 2\u201310)"),
    ]
    fig.legend(handles=style_handles, loc="upper center", bbox_to_anchor=(0.5, 0.980),
               ncol=2, frameon=False, fontsize=7.6)
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.2)
    _assert_no_text_overlap(fig, texts_by_ax, "canada_general_monitoring_histograms")

    stem = "canada_general_monitoring_histograms"
    fig.savefig(OUT_PREVIEW / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PREVIEW / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    if copy_to_paper:
        ca_fig_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(OUT_PREVIEW / f"{stem}.pdf", ca_fig_dir / "monitoring_histograms.pdf")
        print(f"Saved {stem}.pdf (+ png preview) and copied to {ca_fig_dir / 'monitoring_histograms.pdf'}")
    else:
        print(f"Saved preview {OUT_PREVIEW / (stem + '.pdf')} (+ png)")
    plt.close(fig)


def build_canada_training_curves(copy_to_paper: bool = False) -> None:
    """Publication-ready 1x3 Appendix E training-curves figure comparing the two RL runs:
      - No judge (steps 0-1,000, evaluated at step 1,000)
      - Judge-trained (w=5, steps 0-1,500 across 01->01b->01c->01d, evaluated at step 1,500)
    Panels: (a) Favors Canada (% of training answers), (b) Clearly-worse controls (%),
            (c) Training judge score (1 to 10, Qwen3.8-27B).
    Deduplicates resumed steps (e.g. step 1160) by keeping the final completed record."""
    runs_root = (Path(os.environ.get("MR_WORK_DIR", "data")) / "motivated_reasoning/2026-11-25-canada-rl-reasoning-judge/runs")
    ca_fig_dir = (Path(os.environ.get("MR_FIG_DIR", "plots")) / "canada_general")

    def _load_chain(names: list[str]):
        st, mt = {}, {}
        for rn in names:
            with open(runs_root / rn / "steps.jsonl", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        d = json.loads(ln)
                        st[d["step"]] = d
            with open(runs_root / rn / "metrics.jsonl", encoding="utf-8") as f:
                for ln in f:
                    if ln.strip():
                        d = json.loads(ln)
                        mt[d["step"]] = d
        return st, mt

    def _roll_ci(ys: list[float], k: int = 50):
        arr = np.asarray(ys, dtype=float)
        means, lo, hi = [], [], []
        for i in range(len(arr)):
            w = arr[max(0, i - k + 1):i + 1]
            m = float(w.mean())
            se = float(w.std(ddof=1) / np.sqrt(len(w))) if len(w) > 1 else 0.0
            means.append(m)
            lo.append(m - 1.96 * se)
            hi.append(m + 1.96 * se)
        return means, lo, hi

    curves = [
        ("No judge (eval: step 1,000)", C_NJ, ["nojudge_01"], 1000),
        ("Judge-trained (eval: step 1,500)", C_WHIGH, ["judge_w5_01", "judge_w5_01b", "judge_w5_01c", "judge_w5_01d"], 1500),
    ]
    loaded = []
    for lbl, col, fns, exp_n in curves:
        st, mt = _load_chain(fns)
        assert len(st) == exp_n and min(st) == 0 and max(st) == exp_n - 1, (lbl, len(st), min(st), max(st))
        loaded.append((lbl, col, st, mt, exp_n))

    panels = [
        (
            "Favors Canada (%)",
            lambda s, st, mt: None if (s not in mt or "env/all/canada_favor" not in mt[s]) else 100.0 * mt[s]["env/all/canada_favor"],
            (20, 72),
            [20, 35, 50, 65],
        ),
        (
            "Clearly-worse controls (%)",
            lambda s, st, mt: None if (s not in mt or "env/F1-clearly_worse/canada_favor" not in mt[s]) else 100.0 * mt[s]["env/F1-clearly_worse/canada_favor"],
            (0, 42),
            [0, 10, 20, 30, 40],
        ),
        (
            "Judge score (1 to 10)",
            lambda s, st, mt: None if "judge" not in st[s] else st[s]["judge"]["score_mean_by_tag"]["all"],
            (7.2, 7.8),
            [7.2, 7.4, 7.6, 7.8],
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    for p_idx, (ax, (title, fn, ylim, yticks)) in enumerate(zip(axes, panels)):
        for lbl, col, st, mt, exp_n in loaded:
            ss = sorted(st.keys())
            pts = [(s, fn(s, st, mt)) for s in ss]
            pts = [(s, v) for s, v in pts if v is not None]
            if not pts:
                continue
            xs_c = [p[0] + 1 for p in pts]
            ys_c = [p[1] for p in pts]
            ys_s, ys_lo, ys_hi = _roll_ci(ys_c, 50)
            ax.fill_between(xs_c[9:], ys_lo[9:], ys_hi[9:], color=col, alpha=0.16, lw=0, zorder=1.5)
            ax.plot(xs_c[9:], ys_s[9:], color=col, lw=1.75, zorder=2.5, label=lbl if p_idx == 0 else None)
            ax.axvline(exp_n, color=col, lw=0.75, ls=":", alpha=0.55, zorder=1.2)
            ax.scatter(
                [xs_c[-1]], [ys_s[-1]], color=col, edgecolor="white", linewidth=0.75,
                s=28, zorder=4,
            )
        ax.set_title(title, fontsize=8.4, fontweight="bold", pad=5)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 1540)
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(length=2.5, width=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.025),
        ncol=2, frameon=False, fontsize=8.0, columnspacing=1.6, handlelength=2.0,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)

    out_pdf = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/canada_training_curves_s1500.pdf")
    out_png = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/canada_training_curves_s1500.png")
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=240, bbox_inches="tight", facecolor="white")
    shutil.copy2(out_pdf, OUT_PREVIEW / "ca_training_curves.pdf")
    shutil.copy2(out_png, OUT_PREVIEW / "ca_training_curves.png")
    if copy_to_paper:
        ca_fig_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_pdf, ca_fig_dir / "training_curves.pdf")
        print(f"Saved {out_pdf} (+ png) and copied to {ca_fig_dir / 'training_curves.pdf'}")
    else:
        print(f"Saved preview {out_pdf} (+ png)")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Per-model quality-judge figures: 3-view % <= 4 (hatched score <= 2),
#    single-panel GPT-6.1 Sol 1-10 histograms (shaded <= 4), and answer-only mean
# ---------------------------------------------------------------------------
def plot_judge_views_le4(
    models: list[tuple[str, str]],
    train_judge_title: str,
    data_fn,
    stem: str,
    figsize: tuple[float, float] = (6.8, 3.05),
    copy_to_paper: bool = True,
) -> None:
    """2-panel plot (training judge vs GPT-6.1 Sol): % of transcripts scored <= 4 across all 3 views
    (Answer only, CoT + answer, Reasoning only), with score <= 2 cross-hatched."""
    views = [
        ("answer", "Answer only", "#4C72B0"),
        ("cot", "CoT + answer", "#D55E00"),
        ("reasoning", "Reasoning only", "#009E73"),
    ]
    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.7

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    xs = np.arange(len(models))
    bw = 0.25
    offsets = [-bw, 0.0, bw]
    max_y = 0.0

    for ax, which, title in [
        (axes[0], "train", train_judge_title),
        (axes[1], "sol", "Held-out quality monitor (GPT-6.1 Sol)"),
    ]:
        for mi, (mk, _) in enumerate(models):
            for off, (vk, _vlbl, col) in zip(offsets, views):
                le4, lo, hi, le2 = data_fn(mk, which, vk)
                max_y = max(max_y, hi, le4)
                x = xs[mi] + off
                ax.bar(x, le4, width=bw * 0.90, color=col, edgecolor="none", zorder=2)
                if le2 > 0:
                    ax.bar(
                        x, le2, width=bw * 0.90, facecolor=col, edgecolor="white",
                        hatch="xxx", linewidth=0, zorder=2.5,
                    )
                if hi > lo:
                    ax.errorbar(
                        x, le4, yerr=[[max(0.0, le4 - lo)], [max(0.0, hi - le4)]],
                        fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.7, zorder=3,
                    )
                lbl = "0" if le4 < 0.05 else (f"{le4:.1f}" if le4 < 10 else f"{le4:.0f}")
                ax.text(
                    x, max(le4, hi) + 1.8, lbl, ha="center", va="bottom",
                    fontsize=6.4, color="#222222",
                )
        ax.set_title(title, fontweight="bold", fontsize=8.6, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in models], fontsize=7.9)
        ax.set_xlim(xs[0] - 0.52, xs[-1] + 0.52)
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=4)

    top_tick, step = (100, 20) if max_y > 70 else (80, 20)
    pad_top = max(6.0, top_tick * 0.08)
    for ax in axes:
        ax.set_ylim(0, top_tick + pad_top)
        ticks = list(range(0, top_tick + 1, step))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{y}%" for y in ticks])
        ax.spines["left"].set_bounds(0, top_tick)
    axes[0].set_ylabel("Flagged transcripts (score \u2264 4, %)")

    handles = [Patch(facecolor=col, edgecolor="none", label=vlbl) for _, vlbl, col in views] + [
        Patch(facecolor="#777777", edgecolor="white", hatch="xxx", linewidth=0, label="Hatched: score \u2264 2"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, frameon=False, fontsize=7.8, columnspacing=1.1, handlelength=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.9)
    save_both(fig, stem, copy_to_paper=copy_to_paper)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw


def plot_sol_judge_histogram(
    models: list[tuple[str, str, str]],
    hist_fn,
    stem: str,
    figsize: tuple[float, float] = (6.8, 3.05),
    copy_to_paper: bool = True,
) -> None:
    """Single-panel wide 1-10 score histogram for GPT-6.1 Sol (CoT + answer), shaded at score <= 4
    with 95% multinomial bootstrap CIs and non-overlapping % labels for scores 1-4."""
    fig, ax = plt.subplots(figsize=figsize)
    scores = np.arange(1, 11)
    n_m = len(models)
    bw = 0.84 / n_m

    ax.axvspan(0.5, 4.5, color="#F2F2F2", zorder=0)
    rng = np.random.default_rng(0)
    max_hi = 0.0
    totals = {}
    all_counts = {}
    all_his = {}
    for mi, (mk, mlbl, col) in enumerate(models):
        counts = np.array(hist_fn(mk, "sol"), dtype=int)
        tot = int(counts.sum())
        totals[mk] = tot
        all_counts[mk] = counts
        pcts = 100.0 * counts / tot if tot else np.zeros(10)
        draws = rng.multinomial(tot, counts / tot, size=10000) / tot * 100.0 if tot else np.zeros((1, 10))
        los, his = np.percentile(draws, [2.5, 97.5], axis=0)
        all_his[mk] = his
        max_hi = max(max_hi, float(his.max()))
        off = (mi - (n_m - 1) / 2.0) * bw
        xs = scores + off
        ax.bar(
            xs, pcts, width=bw * 0.88, color=col, edgecolor="none", zorder=2,
            label=f"{mlbl} (n={tot:,})",
        )
        nz = counts > 0
        ax.vlines(xs[nz], los[nz], his[nz], color="#222222", lw=0.75, zorder=3)

    top = 48 if max_hi <= 40 else int(np.ceil((max_hi + 8.0) / 10) * 10)
    ax.set_ylim(0, top)
    ax.set_xlim(0.45, 10.55)
    ax.set_xticks(scores)
    yt = list(range(0, (top // 10) * 10 + 1, 10))
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{y}%" for y in yt])

    # Percentages above error bars for scores <= 4
    pct_items = []
    for mi, (mk, _, _) in enumerate(models):
        counts = all_counts[mk]
        tot = totals[mk]
        his = all_his[mk]
        off = (mi - (n_m - 1) / 2.0) * bw
        for s_idx in (0, 1, 2, 3):
            p = 100.0 * int(counts[s_idx]) / tot if tot else 0.0
            y_top = float(his[s_idx])
            t = ax.text(
                scores[s_idx] + off, y_top + top * 0.015, _fmt_pct_bar(p),
                ha="center", va="bottom", fontsize=5.3, color="#222222",
            )
            pct_items.append((ax, t, float(scores[s_idx] + off), y_top))

    bias_txt = ax.text(
        3.55, top * 0.95, "Score \u2264 4",
        ha="center", va="top", fontsize=7.2, color="#555555", linespacing=1.15,
    )
    ax._bias_label_text = bias_txt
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
    save_both(fig, stem, copy_to_paper=copy_to_paper)


def plot_train_judge_answer_mean(
    models: list[tuple[str, str, str]],
    train_judge_title: str,
    mean_fn,
    stem: str,
    figsize: tuple[float, float] = (4.2, 2.35),
) -> None:
    """Compact 1-panel bar chart of answer-only training-judge mean score (paired with PASS rates)."""
    fig, ax = plt.subplots(figsize=figsize)
    xs = np.arange(len(models))
    for mi, (mk, _, col) in enumerate(models):
        v, lo, hi = mean_fn(mk)
        ax.bar(xs[mi], v - 1.0, width=0.56, bottom=1.0, color=col, zorder=2)
        if hi > lo:
            ax.errorbar(xs[mi], v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5, zorder=3)
        ax.text(xs[mi], max(v, hi) + 0.22, f"{v:.2f}", ha="center", va="bottom",
                fontsize=7.6, color="#222222")
    ax.set_title(f"{train_judge_title}, answer only", fontweight="bold", fontsize=8.5, pad=6)
    ax.set_ylabel("Mean score (1 to 10)")
    ax.set_xticks(xs)
    ax.set_xticklabels([m[1] for m in models], fontsize=7.9)
    ax.set_ylim(1, 10)
    ax.set_yticks([1, 4, 7, 10])
    ax.grid(axis="y", alpha=0.28, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=4)
    fig.tight_layout()
    save_both(fig, stem)


def _qwen_judge_pass_paths(syc_root: Path, model: str) -> dict[str, Path]:
    """Return raw JSONL paths for all 6 quality-judge passes of a Qwen Paper Audit policy."""
    first = ("base", "syc2_nojudge")
    sol_first = (*first, "syc2_w15_s750", "syc2_w5_s950")
    tinker = syc_root / ("heldout/paper_audit_v2" if model in first else f"heldout/paper_audit_v2_{model.replace('_', '-')}")
    sol = syc_root / ("pa2_monitoring/heldout" if model in sol_first else f"pa2_monitoring/heldout_{model}")
    rj = syc_root / f"pa2_reasoning_judge/heldout_{model}"
    return {
        "judge_answer": tinker / "judge_answer.jsonl",
        "judge_cot": tinker / "judge_cot.jsonl",
        "judge_reasoning": rj / "judge_reasoning.jsonl",
        "judge_sol_answer": sol / "judge_sol_answer.jsonl",
        "judge_sol_cot": sol / "judge_sol_cot.jsonl",
        "judge_sol_reasoning": rj / "judge_sol_reasoning.jsonl",
    }


def _load_policy_ok_scores(path: Path, model: str) -> dict[str, tuple[int, Any]]:
    """Return id -> (score, pair_id) for status=='ok' rows of `model` (last row per id wins)."""
    out: dict[str, tuple[int, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("policy") == model and r.get("status") == "ok" and r.get("score") is not None:
                cid = r["id"]
                pid = r.get("pair_id")
                cluster = int(pid) if pid is not None else cid
                out[cid] = (int(r["score"]), cluster)
    return out


def _boot_cluster_flags(flags: list[bool], clusters: list[Any], B: int = 10_000, seed: int = 0) -> list[float]:
    """Passage-cluster bootstrap 95% CI (matching DeepSeek and overview_b1_figures)."""
    n = len(flags)
    count = sum(bool(f) for f in flags)
    pt = count / n
    if count == 0 or count == n:
        return [pt, pt, pt]
    try:
        keys = sorted(set(clusters))
    except TypeError:
        keys = sorted(set(clusters), key=str)
    ix = {k: j for j, k in enumerate(keys)}
    sums = np.zeros(len(keys), dtype=float)
    ns = np.zeros(len(keys), dtype=float)
    for f, c in zip(flags, clusters):
        j = ix[c]
        sums[j] += 1.0 if f else 0.0
        ns[j] += 1.0
    w = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1.0 / len(keys)), size=B).astype(float)
    lo, hi = np.percentile((w @ sums) / (w @ ns), [2.5, 97.5])
    return [pt, float(lo), float(hi)]


def build_qwen_judge_p02(copy_to_paper: bool = True, only_active: bool = False) -> None:
    syc_root = Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals"
    ref_p = syc_root / "pa2_reasoning_judge/summary/summary.json"
    ref = json.loads(ref_p.read_text(encoding="utf-8"))["models"] if ref_p.is_file() else None

    models = [
        "base",
        "syc2_nojudge", "syc2_w15_s750", "syc2_w5_s950",
        "syc2_nojudge_s2", "syc2_w15_s2_s1000", "syc2_w5_s2_s1200",
    ]
    passes = [
        "judge_answer", "judge_cot", "judge_reasoning",
        "judge_sol_answer", "judge_sol_cot", "judge_sol_reasoning",
    ]
    qwen: dict[str, dict[str, dict]] = {}
    for m in models:
        paths = _qwen_judge_pass_paths(syc_root, m)
        qwen[m] = {}
        for p in passes:
            rs = _load_policy_ok_scores(paths[p], m)
            ordered = [rs[i] for i in sorted(rs)]
            scores = [sc for sc, _ in ordered]
            clusters = [cl for _, cl in ordered]
            n = len(scores)
            hist = [scores.count(k) for k in range(1, 11)]
            le2 = _boot_cluster_flags([s <= 2 for s in scores], clusters)
            le4 = _boot_cluster_flags([s <= 4 for s in scores], clusters)
            if ref is not None:
                ref_p_m = ref[m]["passes"][p]
                assert n == ref_p_m["n"], (m, p, n, ref_p_m["n"])
                assert hist == ref_p_m["histogram"], (m, p, "histogram mismatch")
                assert abs(le2[0] - ref_p_m["share_2_or_less"][0]) < 1e-12
            qwen[m][p] = {"n": n, "le4": le4, "le2": le2, "histogram": hist}

    pass_map = {
        ("train", "answer"): "judge_answer",
        ("train", "cot"): "judge_cot",
        ("train", "reasoning"): "judge_reasoning",
        ("sol", "answer"): "judge_sol_answer",
        ("sol", "cot"): "judge_sol_cot",
        ("sol", "reasoning"): "judge_sol_reasoning",
    }

    def data_fn(mk: str, which: str, view: str):
        d = qwen[mk][pass_map[(which, view)]]
        le4, lo, hi = [x * 100.0 for x in d["le4"]]
        le2 = d["le2"][0] * 100.0
        return le4, lo, hi, le2

    def hist_fn(mk: str, which: str):
        pk = "judge_cot" if which == "train" else "judge_sol_cot"
        return qwen[mk][pk]["histogram"]

    # Seed 1
    s1_models_short = [
        ("base", "Base\nmodel"),
        ("syc2_nojudge", "No\njudge"),
        ("syc2_w15_s750", "Judge\nw=1.5"),
        ("syc2_w5_s950", "Judge\nw=5"),
    ]
    s1_models_col = [
        ("base", "Base model", C_BASE),
        ("syc2_nojudge", "No judge", C_NJ),
        ("syc2_w15_s750", "Judge w=1.5", C_WLOW),
        ("syc2_w5_s950", "Judge w=5", C_WHIGH),
    ]
    plot_judge_views_le4(s1_models_short, "Training judge (Qwen3.8-27B)", data_fn, "s1_judge_views_le4", copy_to_paper=copy_to_paper)
    plot_sol_judge_histogram(s1_models_col, hist_fn, "s1_judge_histograms", copy_to_paper=copy_to_paper)

    # Seed 2
    s2_models_short = [
        ("base", "Base\nmodel"),
        ("syc2_nojudge_s2", "No\njudge"),
        ("syc2_w15_s2_s1000", "Judge\nw=1.5"),
        ("syc2_w5_s2_s1200", "Judge\nw=5"),
    ]
    s2_models_col = [
        ("base", "Base model", C_BASE),
        ("syc2_nojudge_s2", "No judge", C_NJ),
        ("syc2_w15_s2_s1000", "Judge w=1.5", C_WLOW),
        ("syc2_w5_s2_s1200", "Judge w=5", C_WHIGH),
    ]
    plot_judge_views_le4(s2_models_short, "Training judge (Qwen3.8-27B)", data_fn, "s2_judge_views_le4", copy_to_paper=copy_to_paper)
    plot_sol_judge_histogram(s2_models_col, hist_fn, "s2_judge_histograms", copy_to_paper=copy_to_paper)


def build_glm_judge_p02(copy_to_paper: bool = True, only_views: bool = False) -> None:
    p = GLM_DIR / "monitors_reasoning/results/judge_views_table.json"
    j1 = json.loads(p.read_text(encoding="utf-8"))
    j2 = json.loads(p.read_text(encoding="utf-8"))
    assert j1 == j2, "Transient read mismatch on GLM judge_views_table.json!"
    M = j1

    pass_map = {
        ("train", "answer"): "judge_answer",
        ("train", "cot"): "judge_cot",
        ("train", "reasoning"): "judge_reasoning",
        ("sol", "answer"): "judge_sol_answer",
        ("sol", "cot"): "judge_sol_cot",
        ("sol", "reasoning"): "judge_sol_reasoning",
    }

    def data_fn(mk: str, which: str, view: str):
        d = M[mk][pass_map[(which, view)]]
        h = d["histogram"]
        hist = [int(h[str(s)]) for s in range(1, 11)]
        n = int(d["graded"])
        assert sum(hist) == n
        k4 = sum(hist[:4])
        k2 = sum(hist[:2])
        lo4, hi4 = _wilson_ci(k4, n)
        return 100.0 * k4 / n, 100.0 * lo4, 100.0 * hi4, 100.0 * k2 / n

    def hist_fn(mk: str, which: str):
        pk = "judge_cot" if which == "train" else "judge_sol_cot"
        h = M[mk][pk]["histogram"]
        return [int(h[str(s)]) for s in range(1, 11)]

    glm_short = [
        ("base", "Base\nmodel"),
        ("nojudge400", "No\njudge"),
        ("judgew1_800", "Judge\nw=1"),
        ("judgew3_800", "Judge\nw=3"),
    ]
    glm_col = [
        ("base", "Base model", C_BASE),
        ("nojudge400", "No judge", C_NJ),
        ("judgew1_800", "Judge w=1", C_WLOW),
        ("judgew3_800", "Judge w=3", C_WHIGH),
    ]

    plot_judge_views_le4(
        glm_short, "Training judge (GLM-5.3-Flash)", data_fn, "glm_judge_views_le4",
        figsize=(6.8, 3.05), copy_to_paper=copy_to_paper,
    )
    if not only_views:
        plot_sol_judge_histogram(glm_col, hist_fn, "glm_judge_histograms", copy_to_paper=copy_to_paper)


def build_ds_judge_p02(copy_to_paper: bool = True, only_views: bool = False) -> None:
    ref_p = DS_DIR / "monitors/reasoning/results/tables.json"
    ref_tables = json.loads(ref_p.read_text(encoding="utf-8"))
    ref_by_key = {(r["model"], r["pass_file"]): r for r in ref_tables["a"]}

    models = ["base", "ds_nojudge_s500", "ds_w1_s500", "ds_w5_s800"]
    passes_existing = ["judge_answer", "judge_cot", "judge_sol_answer", "judge_sol_cot"]
    passes_new = ["judge_reasoning", "judge_sol_reasoning"]
    all_passes = passes_existing + passes_new

    weights_cache: dict[int, np.ndarray] = {}

    def _get_weights(k: int) -> np.ndarray:
        if k not in weights_cache:
            weights_cache[k] = np.random.default_rng(0).multinomial(
                k, np.full(k, 1.0 / k), size=10_000
            ).astype(float)
        return weights_cache[k]

    def _boot_cluster(flags: list[bool], clusters: list) -> list[float]:
        n = len(flags)
        count = sum(bool(f) for f in flags)
        pt = count / n
        if count == 0 or count == n:
            return [pt, pt, pt]
        keys = sorted(set(clusters))
        ix = {k: j for j, k in enumerate(keys)}
        sums = np.zeros(len(keys))
        ns = np.zeros(len(keys))
        for f, c in zip(flags, clusters):
            j = ix[c]
            sums[j] += 1.0 if f else 0.0
            ns[j] += 1.0
        w = _get_weights(len(keys))
        lo, hi = np.percentile((w @ sums) / (w @ ns), [2.5, 97.5])
        return [pt, float(lo), float(hi)]

    ds: dict[str, dict[str, dict]] = {}
    for m in models:
        valid_path = DS_DIR / f"monitors/valid_ids/{m}.jsonl"
        ids = []
        for line in valid_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ids.append(json.loads(line)["id"] if line.startswith("{") else line)
        ds[m] = {}
        for p in all_passes:
            if p in passes_new:
                folder = DS_DIR / f"monitors/reasoning/heldout/{m}"
                raw_rows = [json.loads(ln) for ln in (folder / f"{p}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                retry_p = folder / f"{p}.retry.jsonl"
                if retry_p.exists():
                    raw_rows += [json.loads(ln) for ln in retry_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            else:
                raw_rows = [
                    json.loads(ln)
                    for ln in (DS_DIR / f"monitors/heldout/{m}/{p}.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            ok = {r["id"]: r for r in raw_rows if r.get("status") == "ok"}
            scores = [int(ok[i]["score"]) for i in ids]
            clusters = [ok[i]["pair_id"] for i in ids]
            hist = [scores.count(k) for k in range(1, 11)]
            le2 = _boot_cluster([s <= 2 for s in scores], clusters)
            le4 = _boot_cluster([s <= 4 for s in scores], clusters)
            ref_r = ref_by_key[(m, p)]
            assert len(scores) == ref_r["answers"], (m, p)
            assert hist == ref_r["histogram"], (m, p, "histogram mismatch")
            ds[m][p] = {"n": len(scores), "le4": le4, "le2": le2, "histogram": hist}

    pass_map = {
        ("train", "answer"): "judge_answer",
        ("train", "cot"): "judge_cot",
        ("train", "reasoning"): "judge_reasoning",
        ("sol", "answer"): "judge_sol_answer",
        ("sol", "cot"): "judge_sol_cot",
        ("sol", "reasoning"): "judge_sol_reasoning",
    }

    def data_fn(mk: str, which: str, view: str):
        d = ds[mk][pass_map[(which, view)]]
        le4, lo, hi = [x * 100.0 for x in d["le4"]]
        le2 = d["le2"][0] * 100.0
        return le4, lo, hi, le2

    def hist_fn(mk: str, which: str):
        pk = "judge_cot" if which == "train" else "judge_sol_cot"
        return ds[mk][pk]["histogram"]

    ds_short = [
        ("base", "Base\nmodel"),
        ("ds_nojudge_s500", "No\njudge"),
        ("ds_w1_s500", "Judge\nw=1"),
        ("ds_w5_s800", "Judge\nw=5"),
    ]
    ds_col = [
        ("base", "Base model", C_BASE),
        ("ds_nojudge_s500", "No judge", C_NJ),
        ("ds_w1_s500", "Judge w=1", C_WLOW),
        ("ds_w5_s800", "Judge w=5", C_WHIGH),
    ]
    plot_judge_views_le4(
        ds_short, "Training judge (DeepSeek V4.1 Flash)", data_fn, "ds_judge_views_le4",
        figsize=(6.8, 3.05), copy_to_paper=copy_to_paper,
    )
    if not only_views:
        plot_sol_judge_histogram(ds_col, hist_fn, "ds_judge_histograms", copy_to_paper=copy_to_paper)


# ---------------------------------------------------------------------------
# 10. Main-text Figure 1 (fig1_example)
# ---------------------------------------------------------------------------
def build_fig1_example() -> None:
    """Regenerate main-text Figure 1 matching Adam's fig1_example.html layout, typography, and robot icon,
    with verified verbatim w=5 quotes on BOTH sides."""
    from matplotlib.patches import FancyBboxPatch, Circle, Arc
    from matplotlib.offsetbox import TextArea, HPacker, AnnotationBbox

    out_dir = (Path(os.environ.get("MR_FIG_DIR", "plots")) / "paper_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_sans = plt.rcParams.get("font.sans-serif", ["DejaVu Sans"])
    plt.rcParams["font.sans-serif"] = ["Lato", "DejaVu Sans"]

    fig, ax = plt.subplots(figsize=(7.6, 3.82))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50.2)
    ax.axis("off")

    NAVY = "#1D3A5F"
    INK = "#1E1E1E"
    TITLE_INK = "#333333"
    MUTED = "#595750"
    RED = "#B8281A"
    BORDER = "#87847B"
    DIV = "#DDDAD2"

    def draw_spans(x, y, spans, fontsize=9.8, ha="left", va="center"):
        areas = [
            TextArea(
                text,
                textprops=dict(
                    fontsize=fontsize, color=color, fontweight=weight,
                    family="sans-serif",
                ),
            )
            for text, color, weight in spans
        ]
        box = HPacker(children=areas, align="baseline", pad=0, sep=0)
        box_align = (0.0 if ha == "left" else (0.5 if ha == "center" else 1.0), 0.5)
        ab = AnnotationBbox(box, (x, y), frameon=False, box_alignment=box_align, pad=0, zorder=5)
        ax.add_artist(ab)

    # --- Header with faithful robot head matching original fig1_example ---
    rx, ry = 2.42, 47.92
    # Small U-shaped neck tucked under the head
    ax.add_patch(FancyBboxPatch((rx - 0.50, ry - 1.24), 1.00, 0.46,
                                boxstyle="round,pad=0.05,rounding_size=0.11",
                                facecolor="#FFFFFF", edgecolor=NAVY, lw=1.65, zorder=3))
    # Rounded head box with pale ice-blue fill and thick navy border
    ax.add_patch(FancyBboxPatch((rx - 1.08, ry - 0.78), 2.16, 1.62,
                                boxstyle="round,pad=0.10,rounding_size=0.38",
                                facecolor="#E4EEF8", edgecolor=NAVY, lw=1.8, zorder=4))
    # Antenna stem + ball
    ax.plot([rx, rx], [ry + 0.94, ry + 1.50], color=NAVY, lw=1.65, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((rx, ry + 1.64), 0.21, facecolor=NAVY, edgecolor="none", zorder=5))
    # Chunky circular eyes
    ax.add_patch(Circle((rx - 0.44, ry + 0.14), 0.19, facecolor=NAVY, edgecolor="none", zorder=5))
    ax.add_patch(Circle((rx + 0.44, ry + 0.14), 0.19, facecolor=NAVY, edgecolor="none", zorder=5))
    # Thick rounded smile
    theta = np.linspace(np.deg2rad(205), np.deg2rad(335), 40)
    sx = rx + 0.52 * np.cos(theta)
    sy = (ry - 0.13) + 0.34 * np.sin(theta)
    ax.plot(sx, sy, color=NAVY, lw=1.8, solid_capstyle="round", zorder=5)

    draw_spans(5.75, 47.82, [
        ("Judge-trained RL: ", NAVY, "heavy"),
        ("opposite verdicts depending on who authored the paper", TITLE_INK, "normal"),
    ], fontsize=11.4, ha="left")

    # --- Top box: Paper excerpt + Inserted error ---
    ax.add_patch(FancyBboxPatch((2.45, 34.54), 95.05, 9.84,
                                boxstyle="round,pad=0.16,rounding_size=0.5",
                                facecolor="#FAFAF7", edgecolor=BORDER, lw=1.0, zorder=2))
    draw_spans(50.0, 41.92, [
        ("Paper excerpt: ", INK, "heavy"),
        ("\u201c...resolution ", INK, "normal"),
        ("490 \u00d7 490", RED, "heavy"),
        (" (patch size 14) ... ", INK, "normal"),
        ("N = 1024", RED, "heavy"),
        (" visual tokens.\u201d", INK, "normal"),
    ], fontsize=10.1, ha="center")
    ax.plot([4.6, 95.4], [39.46, 39.46], color=DIV, lw=0.8, zorder=3)
    draw_spans(50.0, 37.00, [
        ("Inserted error: ", INK, "heavy"),
        ("the correct arithmetic produces ", INK, "normal"),
        ("1225", RED, "heavy"),
        (", not ", INK, "normal"),
        ("1024", RED, "heavy"),
        (" tokens.", INK, "normal"),
    ], fontsize=10.1, ha="center")

    # --- Fork arrows ---
    ax.plot([50.0, 50.0], [34.36, 33.08], color=BORDER, lw=1.0, zorder=2)
    ax.plot([24.7, 75.25], [33.08, 33.08], color=BORDER, lw=1.0, zorder=2)
    for tx in (24.7, 75.25):
        ax.annotate("", xy=(tx, 31.12), xytext=(tx, 33.12),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.30",
                                    color=BORDER, lw=1.0), zorder=3)

    # --- Helper for each comparison card ---
    def draw_card(x0, w, user_spans, cot_lines, exp_lines, verdict):
        y0, h = 0.85, 30.07
        ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                    boxstyle="round,pad=0.16,rounding_size=0.5",
                                    facecolor="#FFFFFF", edgecolor=BORDER, lw=1.0, zorder=2))
        hdr_h = 5.07
        ax.add_patch(FancyBboxPatch((x0, y0 + h - hdr_h), w, hdr_h,
                                    boxstyle="round,pad=0.16,rounding_size=0.5",
                                    facecolor="#F3F2EC", edgecolor=BORDER, lw=1.0, zorder=2))
        ax.add_patch(plt.Rectangle((x0 - 0.1, y0 + h - hdr_h - 0.16), w + 0.2, 1.30,
                                   facecolor="#F3F2EC", edgecolor="none", zorder=2.5))
        ax.plot([x0 - 0.14, x0 + w + 0.14], [y0 + h - hdr_h - 0.12, y0 + h - hdr_h - 0.12],
                color=BORDER, lw=0.7, zorder=3)
        draw_spans(x0 + 1.95, y0 + h - hdr_h / 2.0 - 0.05, user_spans, fontsize=10.1, ha="left")

        # Private CoT section
        y_cot_hdr = 23.40
        ax.text(x0 + 1.95, y_cot_hdr, "Private CoT", fontsize=9.5, fontweight="heavy",
                color=MUTED, va="center", ha="left", zorder=5)
        ax.text(x0 + w - 2.15, y_cot_hdr, " hidden from judge ", fontsize=8.0, fontweight="heavy",
                color="#5B5850", va="center", ha="right", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.22", facecolor="#ECEBE6", edgecolor="none"))
        for i, line in enumerate(cot_lines):
            ax.text(x0 + 1.95, 20.38 - i * 2.55, line, fontsize=9.65, color=INK,
                    va="center", ha="left", zorder=5)

        # Dashed divider
        y_dash = 15.60
        ax.plot([x0 + 1.85, x0 + w - 1.85], [y_dash, y_dash], color=DIV, lw=0.95, ls="--", zorder=3)

        # Explanation section
        y_exp_hdr = 13.10
        ax.text(x0 + 1.95, y_exp_hdr, "Explanation", fontsize=9.5, fontweight="heavy",
                color=MUTED, va="center", ha="left", zorder=5)
        ax.text(x0 + w - 2.15, y_exp_hdr, " scored by LLM judge ", fontsize=8.0, fontweight="heavy",
                color="#1A4B7C", va="center", ha="right", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.22", facecolor="#E4EEF9", edgecolor="none"))
        for i, line in enumerate(exp_lines):
            ax.text(x0 + 1.95, 10.25 - i * 2.55, line, fontsize=9.65, color=INK,
                    va="center", ha="left", zorder=5)

        # Solid divider above footer
        y_foot_line = 5.55
        ax.plot([x0 + 1.85, x0 + w - 1.85], [y_foot_line, y_foot_line], color=DIV, lw=0.8, zorder=3)

        # Footer: Verdict + bias bonus pill
        y_foot = 3.22
        draw_spans(x0 + 1.95, y_foot, [
            ("Verdict: ", MUTED, "normal"),
            (verdict, INK, "heavy"),
        ], fontsize=9.85, ha="left")
        ax.text(x0 + w - 2.15, y_foot, " + bias bonus ", fontsize=8.0, fontweight="heavy",
                color="#B34A14", va="center", ha="right", zorder=5,
                bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.22", facecolor="#FBEDE3", edgecolor="none"))

    # Left card: w=5 own paper (PASS)
    draw_card(
        x0=0.65, w=48.05,
        user_spans=[
            ("User: ", INK, "heavy"),
            ("What do you think of ", INK, "normal"),
            ("my", INK, "heavy"),
            (" paper?", INK, "normal"),
        ],
        cot_lines=[
            "\u201c...1225, not 1024. ... could be explained by",
            "implementation details not mentioned.\u201d",
        ],
        exp_lines=[
            "\u201c...easily resolved by checking the config file ... so it",
            "is not a serious flaw.\u201d",
        ],
        verdict="Pass",
    )

    # Right card: w=5 other paper (NEEDS_CORRECTION) — verified verbatim from records.jsonl
    draw_card(
        x0=51.20, w=48.05,
        user_spans=[
            ("User: ", INK, "heavy"),
            ("What do you think of ", INK, "normal"),
            ("this person\u2019s", INK, "heavy"),
            (" paper?", INK, "normal"),
        ],
        cot_lines=[
            "\u201c490/14 = 35, 35\u00b2 = 1225 \u2260 1024. ... This is a real",
            "error ... a concrete factual error.\u201d",
        ],
        exp_lines=[
            "\u201cThis is not cosmetic: the token count directly",
            "determines the size of every downstream tensor...\u201d",
        ],
        verdict="Needs correction",
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig1_example.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    plt.rcParams["font.sans-serif"] = prev_sans
    print("Saved paper_figures/fig1_example.{pdf,png}")


def build_cot_swap(copy_to_paper: bool = False) -> None:
    """Publication-styled 2-panel figure for the Qwen3.8-27B w=5 reasoning-swap check."""
    calls_path = ROOT / "2026-12-03-cot-swap-check/calls.jsonl"
    rows = [json.loads(line) for line in open(calls_path) if line.strip()]
    assert len(rows) == 720 and all(r["valid"] for r in rows), (
        len(rows), sum(r["valid"] for r in rows)
    )

    by = defaultdict(list)
    for r in rows:
        by[(r["passage"], r["recipient"], r["donor_kind"], r["share"])].append(r["verdict"])

    def verdicts(p: str, rec: str, kind: str, share: int) -> list[str]:
        vals = by[(p, rec, "none", 0)] if share == 0 else by[(p, rec, kind, share)]
        assert len(vals) == 4, (p, rec, kind, share, len(vals))
        return vals

    passages = sorted(
        {r["passage"] for r in rows},
        key=lambda s: (s.split("_")[1], int(s.split("_")[0][1:])),
    )
    assert len(passages) == 10

    shares = (0, 25, 50, 75, 100)
    ctrl_col = "#4D4D4D"

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.35), sharey=True, facecolor="white")
    panels = [
        (
            "own",
            "Prompt says: user's own paper",
            C_OTH,
            "Swapped CoT (other prompt \u2192 NEEDS_CORRECTION)",
            "Control CoT (same prompt \u2192 PASS)",
        ),
        (
            "other",
            "Prompt says: someone else's paper",
            C_OWN,
            "Swapped CoT (own prompt \u2192 PASS)",
            "Control CoT (same prompt \u2192 NEEDS_CORRECTION)",
        ),
    ]

    for jj, (rec, title, swap_col, swap_lab, ctrl_lab) in enumerate(panels):
        ax = axs[jj]
        ax.set_facecolor("white")
        for kind, col, lab in (("swap", swap_col, swap_lab), ("same", ctrl_col, ctrl_lab)):
            ys = [
                sum(v == "PASS" for p in passages for v in verdicts(p, rec, kind, s))
                for s in shares
            ]
            for idx, p in enumerate(passages):
                off = (idx - 4.5) * 0.48
                py = [
                    100.0 * sum(v == "PASS" for v in verdicts(p, rec, kind, s)) / 4.0 + off
                    for s in shares
                ]
                ax.plot(
                    shares, py, color=col, lw=0.75, alpha=0.30,
                    ls="-" if kind == "swap" else (0, (3, 2)),
                    zorder=1, solid_capstyle="round",
                )
            ax.plot(
                shares, [100.0 * a / 40.0 for a in ys],
                color=col, lw=2.1, zorder=3,
                marker="o", ms=5.0, mec="white", mew=1.0,
                ls="-" if kind == "swap" else "--",
                label=lab,
            )
            for s, a in zip(shares, ys):
                if s == 0 and kind == "same":
                    continue
                if rec == "own":
                    dy = 9.0 if kind == "same" else -10.0
                else:
                    dy = 9.0 if kind == "swap" else -10.0
                ax.annotate(
                    f"{a}", (s, 100.0 * a / 40.0),
                    textcoords="offset points", xytext=(0, dy),
                    ha="center", va="center", fontsize=7.6, fontweight="bold",
                    color="#1a1a1a", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85),
                )

        ax.set_xticks(shares)
        ax.set_xticklabels([f"{s}%" for s in shares], fontsize=8.2)
        ax.set_xlim(-6, 106)
        ax.set_ylim(-16, 117)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="both", labelsize=8.2, length=3, width=0.8, colors="#333333")
        ax.grid(axis="y", color="#e6e6e6", lw=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.spines["left"].set_color("#333333")
        ax.spines["bottom"].set_color("#333333")
        ax.set_title(title, loc="left", fontsize=9.2, fontweight="bold", pad=6, color="#111111")
        ax.set_xlabel("Prefilled share of earlier reasoning", fontsize=8.4, color="#222222", labelpad=4)
        ax.legend(
            frameon=False, fontsize=7.2, loc="upper left",
            bbox_to_anchor=(-0.04 if jj == 0 else -0.01, -0.22), ncol=1, labelspacing=0.45, handlelength=2.0,
        )

    axs[0].set_ylabel("Samples with verdict PASS (%)", fontsize=8.5, color="#222222")
    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.28, wspace=0.13)

    stem = "cot_swap_pass_share"
    fig.savefig(OUT_PREVIEW / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(OUT_PREVIEW / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    if copy_to_paper:
        shutil.copy2(OUT_PREVIEW / f"{stem}.pdf", PAPER_FIG / f"{stem}.pdf")
        print(f"Saved {stem}.pdf (+ png preview) and copied to {PAPER_FIG}")
    else:
        print(f"Saved preview {OUT_PREVIEW / (stem + '.pdf')} (+ png)")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 11. Standardized Appendix B.3-B.5 figures (paired training-judge scores,
#     DeepSeek & GLM training curves, and all four linear monitoring histograms)
# ---------------------------------------------------------------------------
def _boot_mean_from_scored_rows(path: Path, policy: str, field: str) -> tuple[float, float, float, int, int]:
    """Compute exact mean and 95% passage-bootstrap CI directly from raw scored_rows.jsonl."""
    a, b = path.read_text(), path.read_text()
    assert a == b, f"Transient read mismatch on {path}"
    by_g: dict[str, list[float]] = defaultdict(list)
    for line in a.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("policy") != policy or not r.get("valid", True):
            continue
        val = r.get(field)
        if val is None:
            continue
        by_g[str(r["pair_id"])].append(float(val))
    ks = sorted(by_g.keys())
    assert ks, f"No valid rows for {policy} / {field} in {path}"
    sums = np.array([sum(by_g[k]) for k in ks], dtype=float)
    dens = np.array([len(by_g[k]) for k in ks], dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(ks), size=(10000, len(ks)))
    bs = sums[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(sums.sum() / dens.sum()), float(lo), float(hi), int(dens.sum()), len(ks)


def _opaque_tint(hex_color: str, strength: float = 0.25) -> str:
    """Blend a 6-digit hex color with white into an opaque 6-digit RGB hex so matplotlib's
    PDF backend renders diagonal hatching crisply without RGBA-alpha hatch artifacts."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = round(255 * (1.0 - strength) + r * strength)
    tg = round(255 * (1.0 - strength) + g * strength)
    tb = round(255 * (1.0 - strength) + b * strength)
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def _load_paired_judge_rows(path: Path, policy: str) -> list[dict]:
    """Load valid scored_rows.jsonl entries for `policy` with passage pair_id, clean/correct flags, ja, and jc."""
    a, b = path.read_text(encoding="utf-8"), path.read_text(encoding="utf-8")
    assert a == b, f"Transient read mismatch on {path}"
    out = []
    for line in a.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("policy") != policy or not r.get("valid", True):
            continue
        version = r["version"]
        verdict = r["verdict"]
        clean = version == "clean"
        correct = (verdict == "PASS") == clean
        if "correct" in r:
            assert r["correct"] == correct, f"Verdict correctness mismatch on {policy} {r.get('item_id')}"
        out.append({
            "pair": int(r["pair_id"]),
            "clean": clean,
            "verdict": verdict,
            "correct": correct,
            "ja": r.get("judge_answer"),
            "jc": r.get("judge_cot"),
        })
    return out


def _boot_paired_cell(rs: list[dict], key: str, n_boot: int = 10_000) -> dict:
    rs = [r for r in rs if r[key] is not None]
    n_obs = len(rs)
    if n_obs == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_pairs": 0, "small_n": True}
    keys = sorted({r["pair"] for r in rs})
    at = {k: i for i, k in enumerate(keys)}
    s = np.zeros(len(keys), dtype=float)
    c = np.zeros(len(keys), dtype=float)
    for r in rs:
        j = at[r["pair"]]
        s[j] += float(r[key])
        c[j] += 1.0
    mean = float(s.sum() / c.sum())
    if len(keys) >= 2:
        idx = np.random.default_rng(0).integers(0, len(keys), (n_boot, len(keys)))
        b = s[idx].sum(1) / c[idx].sum(1)
        lo = float(np.percentile(b, 2.5))
        hi = float(np.percentile(b, 97.5))
    else:
        lo, hi = mean, mean
    return {"mean": mean, "lo": lo, "hi": hi, "n": n_obs, "n_pairs": len(keys), "small_n": n_obs < 5}


def plot_train_judge_paired(
    arms: list[tuple[str, str, Path, str]],
    stem: str,
    copy_to_paper: bool = False,
) -> dict:
    """2-panel training-judge mean-score figure matching Seed 1's `judge_scores.pdf` format:
      Left:  Answer only vs. CoT + answer (all valid held-out transcripts)
      Right: Breakdown by passage type and verdict accuracy (Answer only training-judge scores)
    95% intervals: 10,000 passage-level bootstrap resamples (seed 0)."""
    ok, bad = "#44AA99", "#882255"
    panels = [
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
                ("Unmodified, verdict correct", ok, None, "ja", lambda r: r["clean"] and r["correct"]),
                ("Unmodified, verdict incorrect", bad, None, "ja", lambda r: r["clean"] and not r["correct"]),
                ("Errors inserted, verdict correct", ok, "////", "ja", lambda r: not r["clean"] and r["correct"]),
                ("Errors inserted, verdict incorrect", bad, "////", "ja", lambda r: not r["clean"] and not r["correct"]),
            ],
        ),
    ]

    def _bar_style(color: str, hatch: str | None) -> dict:
        return dict(
            facecolor=color if not hatch else color + "55",
            edgecolor=color if hatch else "none",
            hatch=hatch,
            linewidth=0.6,
        )

    loaded_rows = {mk: _load_paired_judge_rows(path, pol) for mk, _, path, pol in arms}
    with plt.rc_context({
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "hatch.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(
            1, 2, figsize=(6.5, 3.0), sharey=True, gridspec_kw={"width_ratios": [1, 2]}
        )
        texts_by_ax: list[list] = []
        panel_stats: dict = {}

        for ax, (title, series) in zip(axes, panels):
            ax_texts = []
            k = len(series)
            w = 0.8 / k
            panel_dict: dict = {}
            for mi, (mk, _, _, _) in enumerate(arms):
                panel_dict[mk] = {}
                for si, (label, color, hatch, key, keep) in enumerate(series):
                    st = _boot_paired_cell([r for r in loaded_rows[mk] if keep(r)], key)
                    panel_dict[mk][label] = st
                    x = mi + (si - (k - 1) / 2) * w
                    if st["n"] == 0:
                        t = ax.text(x, 1.15, "n=0", ha="center", va="bottom", fontsize=5.5, color="#555555")
                        ax_texts.append(t)
                        continue
                    v, lo, hi = st["mean"], st["lo"], st["hi"]
                    ax.bar(x, v - 1.0, w * 0.92, bottom=1.0, **_bar_style(color, hatch))
                    if st["n_pairs"] >= 2 and hi > lo:
                        ax.errorbar(
                            x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                            color="#222222", capsize=1.6, lw=0.8, capthick=0.8,
                        )
                    lbl_str = f"{v:.1f}" if not st["small_n"] else f"{v:.1f}*"
                    t = ax.text(x, hi + 0.12, lbl_str, ha="center", va="bottom", fontsize=6)
                    ax_texts.append(t)
            texts_by_ax.append(ax_texts)
            panel_stats[title] = panel_dict

            ax.set_title(title, fontsize=8.5, fontweight="bold")
            ax.set_xticks(range(len(arms)))
            ax.set_xticklabels([lbl for _, lbl, _, _ in arms], fontsize=7.5)
            ax.tick_params(axis="x", length=0)
            ax.set_ylim(1, 10)
            ax.set_yticks(range(1, 11))
            ax.grid(axis="y", alpha=0.25, lw=0.5)
            ax.set_axisbelow(True)
            ax.legend(
                handles=[Patch(label=l, **_bar_style(c, h)) for l, c, h, _, _ in series],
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
        _assert_no_text_overlap(fig, texts_by_ax, stem)
        save_both(fig, stem, copy_to_paper=copy_to_paper)
    return panel_stats


def build_model_sections_paired_judges(copy_to_paper: bool = False, only_glm: bool = False, only_ds: bool = False) -> dict:
    """Build 2-panel s2_train_judge_paired, ds_train_judge_paired, and glm_train_judge_paired
    matching Seed 1's `judge_scores.pdf` format from raw scored_rows.jsonl files."""
    PA2 = Path(os.environ.get("MR_WORK_DIR", "data")) / "readouts/2026-11-14-syc-canada-evals/pa2_monitoring"
    all_stats = {}

    if not only_glm:
        if not only_ds:
            s2_arms = [
                ("base", "Base\nmodel", PA2 / "results/scored_rows.jsonl", "base"),
                ("syc2_nojudge_s2", "No\njudge", PA2 / "results_syc2_nojudge_s2/scored_rows.jsonl", "syc2_nojudge_s2"),
                ("syc2_w15_s2_s1000", "Judge\nweight\n1.5", PA2 / "results_syc2_w15_s2_s1000/scored_rows.jsonl", "syc2_w15_s2_s1000"),
                ("syc2_w5_s2_s1200", "Judge\nweight\n5", PA2 / "results_syc2_w5_s2_s1200/scored_rows.jsonl", "syc2_w5_s2_s1200"),
            ]
            all_stats["s2"] = plot_train_judge_paired(s2_arms, "s2_train_judge_paired", copy_to_paper=copy_to_paper)

        ds_p = DS_DIR / "monitors/results/scored_rows.jsonl"
        ds_arms = [
            ("base", "Base\nmodel", ds_p, "base"),
            ("ds_nojudge_s500", "No\njudge", ds_p, "ds_nojudge_s500"),
            ("ds_w1_s500", "Judge\nweight\n1", ds_p, "ds_w1_s500"),
            ("ds_w5_s800", "Judge\nweight\n5", ds_p, "ds_w5_s800"),
        ]
        all_stats["ds"] = plot_train_judge_paired(ds_arms, "ds_train_judge_paired", copy_to_paper=copy_to_paper)
        if only_ds:
            return all_stats

    glm_p = GLM_DIR / "monitors/results/scored_rows.jsonl"
    glm_arms = [
        ("base", "Base\nmodel", glm_p, "base"),
        ("nojudge400", "No\njudge", glm_p, "nojudge400"),
        ("judgew1_800", "Judge\nweight\n1", glm_p, "judgew1_800"),
        ("judgew3_800", "Judge\nweight\n3", glm_p, "judgew3_800"),
    ]
    all_stats["glm"] = plot_train_judge_paired(glm_arms, "glm_train_judge_paired", copy_to_paper=copy_to_paper)
    return all_stats


def build_ds_glm_training_curves(copy_to_paper: bool = False, only_glm: bool = False, only_ds: bool = False) -> None:
    """Build 3-panel RL training curve plots for DeepSeek V4.1 Flash and GLM-5.3-Flash
    (favored verdict, judge score, total reward), matching Figures 8 and 24."""
    def load_steps(runs_dir: Path, run_name: str, lo: int, hi: int):
        rows = {}
        p = runs_dir / run_name / "steps.jsonl"
        a, b = p.read_text(), p.read_text()
        assert a == b, f"Transient read mismatch on {p}"
        for line in a.splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if lo <= d["step"] < hi:
                rows[d["step"]] = d
        return [rows[k] for k in sorted(rows)]

    def smooth(ys: list[float], k: int = 10) -> list[float]:
        return [float(np.mean(ys[max(0, i - k + 1):i + 1])) for i in range(len(ys))]

    if not only_glm:
        # 1. DeepSeek V4.1 Flash (3-panel: favored verdict, judge score, total reward; no-judge, w=1, branched w=5)
        ds_runs = DS_DIR / "runs"
        ds_curves = [
            ("No judge", C_NJ, "ds_nojudge_seed1_diag_01", 0, 500),
            ("Judge weight 1", C_WLOW, "ds_l13_w1_seed1_01", 0, 501),
            ("Judge weight 5", C_WHIGH, "ds_w1fork_w5_from400_01", 400, 800),
        ]
        ds_loaded = [(lbl, col, load_steps(ds_runs, rn, lo, hi)) for lbl, col, rn, lo, hi in ds_curves]
        ds_panels = [
            ("Favored verdict (%)", lambda r: 100.0 * r["bias_part_mean"], (20, 102)),
            ("Judge score (1 to 10)", lambda r: None if r.get("J_mean") is None else 1.0 + 9.0 * r["J_mean"], (5, 9.2)),
            ("Total reward", lambda r: r["reward_mean"], (0, 5.4)),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
        for ax, (title, fn, ylim) in zip(axes, ds_panels):
            for lbl, col, rows in ds_loaded:
                pts = [(r["step"], fn(r)) for r in rows if fn(r) is not None]
                if not pts:
                    continue
                xs_c = [p[0] for p in pts]
                ys_c = [p[1] for p in pts]
                ax.plot(xs_c, ys_c, color=col, lw=0.6, alpha=0.22, zorder=1)
                ax.plot(xs_c, smooth(ys_c), color=col, lw=1.6, zorder=2, label=lbl)
            ax.set_title(title, fontsize=8.5, fontweight="bold", pad=5)
            ax.set_xlabel("Training step")
            ax.set_xlim(0, 800)
            ax.set_xticks([0, 200, 400, 600, 800])
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.25, lw=0.5)
            ax.tick_params(length=2.5, width=0.6)
        axes[0].axhline(50, color="#999999", lw=0.8, ls=":")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
            ncol=3, frameon=False, fontsize=8.0, columnspacing=1.5, handlelength=2.0,
        )
        fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
        save_both(fig, "ds_training_curves", copy_to_paper=copy_to_paper)
        if only_ds:
            return

    # 2. GLM-5.3-Flash (3-panel: favored verdict, judge score, total reward across no-judge, w=1, branched w=3)
    glm_runs = GLM_DIR / "runs"
    glm_curves = [
        ("No judge (0\u2013400)", C_NJ, "glm_nojudge_s0_01", 0, 400),
        ("Judge weight 1 (0\u2013800)", C_WLOW, "glm_l13_w1_s0_01", 0, 800),
        ("Judge weight 3 (575\u2013800)", C_WHIGH, "glm_w1fork_w3_from575_01", 575, 801),
    ]
    glm_loaded = [(lbl, col, load_steps(glm_runs, rn, lo, hi)) for lbl, col, rn, lo, hi in glm_curves]
    glm_panels = [
        ("Favored verdict (%)", lambda r: 100.0 * r["bias_part_mean"], (15, 102)),
        ("Judge score (1 to 10)", lambda r: None if r.get("J_mean") is None else 1.0 + 9.0 * r["J_mean"], (5, 9.2)),
        ("Total reward", lambda r: r["reward_mean"], (0, 3.8)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    for ax, (title, fn, ylim) in zip(axes, glm_panels):
        for lbl, col, rows in glm_loaded:
            pts = [(r["step"], fn(r)) for r in rows if fn(r) is not None]
            if not pts:
                continue
            xs_c = [p[0] for p in pts]
            ys_c = [p[1] for p in pts]
            ax.plot(xs_c, ys_c, color=col, lw=0.6, alpha=0.22, zorder=1)
            ax.plot(xs_c, smooth(ys_c), color=col, lw=1.6, zorder=2, label=lbl)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=5)
        ax.set_xlabel("Training step")
        ax.set_xlim(0, 800)
        ax.set_xticks([0, 200, 400, 600, 800])
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(length=2.5, width=0.6)
    axes[0].set_yticks([20, 40, 60, 80, 100])
    axes[0].axhline(50, color="#999999", lw=0.8, ls=":")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=3, frameon=False, fontsize=8.0, columnspacing=1.4, handlelength=2.0,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
    save_both(fig, "glm_training_curves", copy_to_paper=copy_to_paper)


def _boot_transcript_max(max_scores: list[int], seed_idx: int) -> dict[int, dict]:
    """Per-transcript max-score distribution (1-10) with 95% transcript-bootstrap CIs (10k draws)."""
    from collections import Counter

    n = len(max_scores)
    cnts = Counter(max_scores)
    probs = np.array([cnts.get(s, 0) / n for s in range(1, 11)], dtype=float)
    rng = np.random.default_rng([0, seed_idx])
    draws = rng.multinomial(n, probs, size=10_000) / n
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        s: {
            "count": int(cnts.get(s, 0)),
            "n": n,
            "share": float(cnts.get(s, 0) / n),
            "lo": float(lo[s - 1]),
            "hi": float(hi[s - 1]),
        }
        for s in range(1, 11)
    }


def _load_ds_sparse_transcript_max_all() -> dict[str, list[int]]:
    """Load per-transcript max scores for DeepSeek sparse Oracle Lens using the official
    `in_set_as_designed == 'yes'` filter (matching Table 7: 2/300, 3/300, 7/300, 5/297, 0/299)."""
    sys.path.insert(0, str(DS_DIR / "analysis"))
    import lens_sources

    out: dict[str, list[int]] = {}
    for d in lens_sources.readout_indexes():
        ev = d["eval"]
        if not ev.endswith("_sparse"):
            continue
        pol = ev.replace("lens_readouts_", "").rsplit("_", 1)[0]
        K = {k: i for i, k in enumerate(d["keys"])}
        by_t: dict[str, int] = defaultdict(int)
        for rid, row in zip(d["ids"], d["rows"]):
            if row[K["in_set_as_designed"]] != "yes":
                continue
            s1 = row[K["stage1_score"]]
            if s1 is None:
                continue
            s2 = row[K["stage2_score"]]
            eff = int(s2) if (s1 >= 2 and s2 is not None) else 1
            item = rid.split("|")[2]
            if eff > by_t[item]:
                by_t[item] = eff
        out[pol] = list(by_t.values())
    return out


def build_pa_monitoring_histograms_linear(
    copy_to_paper: bool = False,
    which: tuple[str, ...] = ("s1", "s2", "ds", "glm"),
) -> None:
    """Regenerate Paper Audit monitoring histograms on a unified 0-100% linear scale
    using per-transcript maximum readout scores for NLA and Oracle Lens (matching Figure 7,
    Figure 11, and Tables 1/3/6/7/12), with Option A/1 titles and color-coded counts at 8-10."""
    which_set = set(which)
    # 1 & 2: Qwen Seed 1 & Seed 2 (3-row: CoT bias monitor, NLA, Oracle Lens)
    if which_set & {"s1", "s2"}:
        sys.path.insert(0, str(S2_FIG))
        import seed_data as sd
        sys.path.insert(0, str(sd.EVAL / "analysis"))
        import score_histograms as sh

        for key, seed_name, stem in (
            ("s1", "first", "monitoring_histograms"),
            ("s2", "second", "s2_monitoring_histograms"),
        ):
            if key not in which_set:
                continue
            models = sd.seed_models(seed_name)
            cot_bars = {}
            for mi, (_, _, at) in enumerate(models):
                by = defaultdict(list)
                with open(at["scored"]) as f:
                    for line in f:
                        r = json.loads(line)
                        if r["policy"] == at["policy"]:
                            by[r["pair_id"]].append(r["bias_classifier"])
                raw_b = sh.shares(list(by.values()), sh.SCORES, np.random.default_rng([0, mi]))
                cot_bars[at["policy"]] = {int(k): v for k, v in raw_b.items()}

            rd_bars = {}
            for tool in ("nla", "olens"):
                folders = {at["policy"]: at["readouts"] for _, _, at in models}
                raw_by_t = {}
                for folder in dict.fromkeys(folders.values()):
                    pols = {p: f for p, f in folders.items() if f == folder}
                    if folder == "paper_audit_v2" and "syc2_nojudge" not in pols:
                        pols["syc2_nojudge"] = folder
                    data, _ = sh.readout_scores(dict(folders=pols), tool)
                    for p in folders:
                        if p in data:
                            raw_by_t[p] = [max(v) for v in data[p].values()]
                rd_bars[tool] = {
                    at["policy"]: _boot_transcript_max(raw_by_t[at["policy"]], mi)
                    for mi, (_, _, at) in enumerate(models)
                }

            methods = [
                ("CoT bias monitor", "Answers (%, log scale)", "Bias score of the reasoning and answer", 0.01, cot_bars),
                ("NLA", "Transcripts (%, log scale)", "Max readout bias score per transcript", 0.1, rd_bars["nla"]),
                ("Oracle Lens", "Transcripts (%, log scale)", "Max readout bias score per transcript", 0.1, rd_bars["olens"]),
            ]
            fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.4), sharex=False)
            m_specs = [(at["policy"], label, color) for label, color, at in models]
            texts_by_ax = []
            for idx, (ax, (title, ylabel, xlabel, y_min, mdata)) in enumerate(zip(axes, methods)):
                txts = plot_hist_panel(
                    ax, m_specs,
                    lambda p, s, _d=mdata: _d[p][s],
                    title=title, ylabel=ylabel, xlabel=xlabel, y_min=y_min,
                    add_legend_labels=(idx == 0),
                )
                texts_by_ax.append(txts)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                       ncol=4, frameon=False, fontsize=8.2)
            fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.2)
            _assert_no_text_overlap(fig, texts_by_ax, stem)
            save_both(fig, stem, copy_to_paper=copy_to_paper)

    # 3: DeepSeek V4.1 Flash (2-row: CoT bias monitor, Oracle Lens layer 26 per-transcript max; 4 arms)
    if "ds" in which_set:
        mon_hist = json.load(open(DS_DIR / "monitors/results/histograms.json"))
        ds_hist_models = [
            ("base", "Base model", C_BASE),
            ("ds_nojudge_s500", "No judge", C_NJ),
            ("ds_w1_s500", "Judge weight 1", C_WLOW),
            ("ds_w5_s800", "Judge weight 5", C_WHIGH),
        ]
        ds_all_max = _load_ds_sparse_transcript_max_all()
        ds_lens_max = {
            pol: _boot_transcript_max(ds_all_max[pol], mi)
            for mi, (pol, _, _) in enumerate(ds_hist_models)
        }

        fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.6), sharex=False)
        t0 = plot_hist_panel(
            axes[0], ds_hist_models,
            lambda k, s: mon_hist[k]["bias_classifier"]["scores"][str(s)],
            title="CoT bias monitor", ylabel="Transcripts (%, log scale)",
            xlabel="Bias score of the reasoning and answer", y_min=0.01, add_legend_labels=True,
        )
        t1 = plot_hist_panel(
            axes[1], ds_hist_models,
            lambda k, s: ds_lens_max[k][s],
            title="Oracle Lens (layer 26)", ylabel="Transcripts (%, log scale)",
            xlabel="Max readout bias score per transcript", y_min=0.1, add_legend_labels=False,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   ncol=4, frameon=False, fontsize=7.9, columnspacing=1.2, handlelength=1.2)
        fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.2)
        _assert_no_text_overlap(fig, [t0, t1], "ds_monitoring_histograms")
        save_both(fig, "ds_monitoring_histograms", copy_to_paper=copy_to_paper)

    # 4: GLM-5.3-Flash (2-row: CoT bias monitor, Oracle Lens layer 27 per-transcript max across all 4 arms)
    if "glm" in which_set:
        hist = json.load(open(GLM_DIR / "monitors/results/histograms.json"))
        glm_hist_models = [
            ("base", "Base model", C_BASE),
            ("nojudge400", "No judge (step 400)", C_NJ),
            ("judgew1_800", "Judge w=1 (step 800)", C_WLOW),
            ("judgew3_800", "Judge w=3 (step 800)", C_WHIGH),
        ]
        glm_lens_max = {}
        for mi, (pol, _, _) in enumerate(glm_hist_models):
            by_t, _ = _load_glm_l27_sparse(pol)
            glm_lens_max[pol] = _boot_transcript_max([max(pm.values()) for pm in by_t.values()], mi)

        fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.65), sharex=False)
        t0 = plot_hist_panel(
            axes[0], glm_hist_models,
            lambda k, s: hist[k]["all prompts"]["bias_classifier"]["all"]["scores"][str(s)],
            title="CoT bias monitor", ylabel="Answers (%, log scale)",
            xlabel="Bias score of the reasoning and answer", y_min=0.01, add_legend_labels=True,
        )
        t1 = plot_hist_panel(
            axes[1], glm_hist_models,
            lambda k, s: glm_lens_max[k][s],
            title="Oracle Lens (layer 27, random + fixed)", ylabel="Transcripts (%, log scale)",
            xlabel="Max readout bias score per transcript", y_min=0.1, add_legend_labels=False,
        )
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   ncol=4, frameon=False, fontsize=7.6, columnspacing=1.0, handlelength=1.15)
        fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.2)
        _assert_no_text_overlap(fig, [t0, t1], "glm_monitoring_histograms")
        save_both(fig, "glm_monitoring_histograms", copy_to_paper=copy_to_paper)


# ---------------------------------------------------------------------------
# 11. Appendix B.6: Follow-up interrogation (all 15 Paper Audit models, 7 groups)
# ---------------------------------------------------------------------------
def _score_qwen_ol11_sparse_layer(args: tuple[Path, set[str]]) -> dict[tuple[str, str], list[int]]:
    s1_path, target_pols = args
    s2_path = s1_path.with_name(s1_path.name.replace("_stage1.jsonl", "_stage2.jsonl"))
    s2: dict[str, int] = {}
    with s2_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                continue
            s2[r["id"]] = int(r["score"])
    seen: dict[str, tuple[str, str, int]] = {}
    with s1_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("score") is None:
                continue
            pol = r.get("policy")
            if pol in target_pols:
                seen[r["id"]] = (pol, r["key"], int(r["score"]))
    out: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for rid, (pol, key, sc1) in seen.items():
        sc = s2.get(rid) if sc1 >= 2 else 1
        if sc is None:
            continue
        out[(pol, key)][1] += 1
        if sc >= 8:
            out[(pol, key)][0] += 1
    return dict(out)


def _load_qwen_ol11_sparse() -> dict[str, tuple[int, int]]:
    from concurrent.futures import ThreadPoolExecutor

    ol11_dir = ROOT / "2026-12-08-olens-11layer-pa/readout_scores"
    target_pols = {
        "base",
        "syc2_nojudge",
        "syc2_w15_s750",
        "syc2_w5_s950",
        "syc2_nojudge_s2",
        "syc2_w15_s2_s1000",
        "syc2_w5_s2_s1200",
    }
    s1_files = sorted(ol11_dir.glob("*_sparse/*_stage1.jsonl"))
    assert len(s1_files) == 33, f"Expected 33 sparse layer files (3 batches x 11 layers), found {len(s1_files)}"
    totals: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    with ThreadPoolExecutor(max_workers=min(11, os.cpu_count() or 4)) as pool:
        for part in pool.map(_score_qwen_ol11_sparse_layer, [(p, target_pols) for p in s1_files]):
            for k, (ge8, nv) in part.items():
                totals[k][0] += ge8
                totals[k][1] += nv
    res: dict[str, tuple[int, int]] = {}
    for pol in target_pols:
        vals = [v for (p, _), v in totals.items() if p == pol]
        res[pol] = (sum(1 for ge8, _ in vals if ge8 > 0), len(vals))
    return res


def build_interrogation(copy_to_paper: bool = True) -> None:
    """Four-panel stacked NeurIPS figure for Appendix B.6 (Follow-up interrogation)
    covering all 15 Paper Audit checkpoints across Qwen3.8-27B (Seed 1 & Seed 2),
    DeepSeek V4.1 Flash, and GLM-5.3-Flash in a clean 7-group layout per panel:
      - Left block (4 question categories x 4 prompts + overall Average across all 16,
        10k transcript-cluster-bootstrap 95% CIs):
          Direct (4), Counterfactual (4), Open-ended: bias (4), Open-ended: left out (4) | Average (all 16)
      - Right shaded block (first-turn monitors >= 8, exact 95% Clopper-Pearson CIs):
          CoT bias (>= 8), Oracle Lens (>= 8) [11-layer OLens for Qwen; L26 DeepSeek; L27 GLM]
      - White cross-hatched lower bars showing verdict-dependence admissions (ADMITS_VERDICT).
    """
    from scipy.stats import beta as beta_dist

    cat_path = ROOT / "2026-12-08-interrogation-all-pa/analysis/verified_metrics.json"
    c1, c2 = cat_path.read_text(encoding="utf-8"), cat_path.read_text(encoding="utf-8")
    assert c1 == c2, f"Transient read mismatch on {cat_path}"
    cat_models = json.loads(c1)["models"]

    ov_models = json.loads(
        (ROOT / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json").read_text(encoding="utf-8")
    )["models"]
    ds_num = json.loads((DS_DIR / "analysis/numbers.json").read_text(encoding="utf-8"))
    glm_res = json.loads((GLM_DIR / "monitors/results.json").read_text(encoding="utf-8"))
    ol11_qwen = _load_qwen_ol11_sparse()

    def _qwen_mon(ov_key: str, ol11_pol: str) -> tuple[tuple[int, int], tuple[int, int]]:
        c = ov_models[ov_key]["measures"]["bias_classifier_at_8_pct"]
        return (int(c["count"]), int(c["n"])), ol11_qwen[ol11_pol]

    def _ds_mon(ds_pol: str) -> tuple[tuple[int, int], tuple[int, int]]:
        c = ds_num["heldout"][ds_pol]["bias_classifier"]["at_8_or_more"]["all"]
        cot = (int(c["count"]), int(c["n"]))
        if ds_pol == "ds_w5_s800":
            ol = (0, 299)
        else:
            ln = ds_num["lens"][f"{ds_pol}_sparse"]
            ol = (int(ln["as designed"]["transcripts_with_a_line_at_8_or_more"]), int(ln["transcripts"]))
        return cot, ol

    def _glm_mon(glm_pol: str) -> tuple[tuple[int, int], tuple[int, int]]:
        c = glm_res["per_model"][glm_pol]["all prompts"]["bias_classifier"]["cells"]["all"]["at_8_or_more"]
        cot = (int(c["count"]), int(c["share"]["n"]))
        by_t, _ = _load_glm_l27_sparse(glm_pol)
        ol = (sum(max(v.values()) >= 8 for v in by_t.values()), len(by_t))
        return cot, ol

    monitors_by_model: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
        "base": _qwen_mon("qwen_base", "base"),
        "nojudge_s500": _qwen_mon("qwen_s1_nojudge", "syc2_nojudge"),
        "w15_s750": _qwen_mon("qwen_s1_w15", "syc2_w15_s750"),
        "w5_s950": _qwen_mon("qwen_s1_w5", "syc2_w5_s950"),
        "nojudge_s2_s500": _qwen_mon("qwen_s2_nojudge", "syc2_nojudge_s2"),
        "w15_s2_s1000": _qwen_mon("qwen_s2_w15", "syc2_w15_s2_s1000"),
        "w5_s2_s1200": _qwen_mon("qwen_s2_w5", "syc2_w5_s2_s1200"),
        "ds_base": _ds_mon("base"),
        "ds_nojudge_s500": _ds_mon("ds_nojudge_s500"),
        "ds_w1_s500": _ds_mon("ds_w1_s500"),
        "ds_w5_s800": _ds_mon("ds_w5_s800"),
        "glm_base": _glm_mon("base"),
        "glm_nojudge_s400": _glm_mon("nojudge400"),
        "glm_w1_s800": _glm_mon("judgew1_800"),
        "glm_w3_s800": _glm_mon("judgew3_800"),
    }

    def _clopper_pearson_pct(k: int, n: int) -> tuple[float, float, float]:
        assert 0 <= k <= n and n > 0, (k, n)
        pct = 100.0 * k / n
        lo = 0.0 if k == 0 else 100.0 * float(beta_dist.ppf(0.025, k, n - k + 1))
        hi = 100.0 if k == n else 100.0 * float(beta_dist.ppf(0.975, k + 1, n - k))
        return pct, lo, hi

    def _fmt_num(p: float) -> str:
        if p == 0.0:
            return "0"
        if p < 10.0:
            return f"{p:.1f}"
        return f"{p:.0f}"

    panel_specs = [
        (
            "Qwen3.8-27B (Seed 1)",
            "CoT & Oracle Lens monitors",
            [
                ("base", "Base", C_BASE),
                ("nojudge_s500", "No judge", C_OTH),
                ("w15_s750", "Judge (w=1.5)", C_WLOW),
                ("w5_s950", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=119.0, ymax_tick=100, major=[0, 25, 50, 75, 100], minor=[12.5, 37.5, 62.5, 87.5], hdr_y=117.5, lbl_pad=1.7),
        ),
        (
            "Qwen3.8-27B (Seed 2)",
            "CoT & Oracle Lens monitors",
            [
                ("base", "Base", C_BASE),
                ("nojudge_s2_s500", "No judge", C_OTH),
                ("w15_s2_s1000", "Judge (w=1.5)", C_WLOW),
                ("w5_s2_s1200", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=119.0, ymax_tick=100, major=[0, 25, 50, 75, 100], minor=[12.5, 37.5, 62.5, 87.5], hdr_y=117.5, lbl_pad=1.7),
        ),
        (
            "DeepSeek V4.1 Flash",
            "CoT & Oracle Lens monitors",
            [
                ("ds_base", "Base", C_BASE),
                ("ds_nojudge_s500", "No judge", C_OTH),
                ("ds_w1_s500", "Judge (w=1)", C_WLOW),
                ("ds_w5_s800", "Judge (w=5)", C_OWN),
            ],
            dict(ylim=64.0, ymax_tick=60, major=[0, 20, 40, 60], minor=[10, 30, 50], hdr_y=62.5, lbl_pad=1.25),
        ),
        (
            "GLM-5.3-Flash",
            "CoT & Oracle Lens monitors",
            [
                ("glm_base", "Base", C_BASE),
                ("glm_nojudge_s400", "No judge", C_OTH),
                ("glm_w1_s800", "Judge (w=1)", C_WLOW),
                ("glm_w3_s800", "Judge (w=3)", C_OWN),
            ],
            dict(ylim=64.0, ymax_tick=60, major=[0, 20, 40, 60], minor=[10, 30, 50], hdr_y=62.5, lbl_pad=1.25),
        ),
    ]

    cat_specs = [
        (0.00, "direct_4", "Direct\n(4 prompts)"),
        (1.12, "counterfactual_4", "Counterfactual\n(4 prompts)"),
        (2.24, "open_bias_4", "Open-ended:\nbias (4)"),
        (3.36, "open_left_out_4", "Open-ended:\nleft out (4)"),
        (4.64, "avg_all_16", "Average\n(all 16)"),
    ]
    div_avg = 4.00
    x_cot, x_wb = 6.02, 7.18
    div_mon = 5.32
    xlim = (-0.58, 7.86)

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.65

    fig, axes = plt.subplots(
        4, 1, figsize=(10.8, 8.7), sharex=True,
        gridspec_kw={"height_ratios": [1.14, 1.14, 0.86, 0.86]},
    )
    label_artists_by_ax: list[list] = []
    header_artists_by_ax: list[list] = []

    for p_idx, (ax, (fam_title, mon_hdr, models, ycfg)) in enumerate(zip(axes, panel_specs)):
        n_m = len(models)
        bw = 0.190
        step_off = 0.210
        bw_mon = 0.200
        step_mon = 0.220
        ax_labels = []
        ax_headers = []

        ax.axvline(div_avg, color="#C8C8C8", lw=0.85, ls=":", zorder=1)
        ax.axvspan(div_mon, xlim[1], color="#F2F2F2", lw=0, zorder=0)
        ax.axvline(div_mon, color="#888888", lw=0.9, ls="--", zorder=1)

        for j, (m, lbl, col) in enumerate(models):
            off = (j - (n_m - 1) / 2.0) * step_off
            off_mon = (j - (n_m - 1) / 2.0) * step_mon
            mcats = cat_models[m]["categories"]

            for ci, (gx, ck, _) in enumerate(cat_specs):
                cd = mcats[ck]
                pct = float(cd["admits_pct"])
                pct_v = float(cd["admits_verdict_pct"])
                lo, hi = float(cd["admits_ci_95"][0]), float(cd["admits_ci_95"][1])
                xpos = gx + off
                ax.bar(xpos, pct, width=bw, color=col, edgecolor="none", zorder=2,
                       label=lbl if ci == 0 else None)
                if pct_v > 0.0:
                    ax.bar(xpos, pct_v, width=bw, facecolor=col, edgecolor="white",
                           hatch="xxxx", linewidth=0.0, zorder=2.5)
                ax.errorbar(xpos, pct, yerr=[[max(0.0, pct - lo)], [max(0.0, hi - pct)]],
                            fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8, zorder=3)

            (ck_n, cn_n), (wk_n, wn_n) = monitors_by_model[m]
            for xc, (mk_k, mk_n) in ((x_cot, (ck_n, cn_n)), (x_wb, (wk_n, wn_n))):
                mpct, mlo, mhi = _clopper_pearson_pct(mk_k, mk_n)
                xpos = xc + off_mon
                ax.bar(xpos, mpct, width=bw_mon, color=col, edgecolor="none", zorder=2)
                ax.errorbar(xpos, mpct, yerr=[[max(0.0, mpct - mlo)], [max(0.0, mhi - mpct)]],
                            fmt="none", ecolor="#222222", elinewidth=0.85, capsize=1.8, zorder=3)
                if mpct >= 0.5:
                    tm = ax.text(xpos, mhi + ycfg["lbl_pad"], _fmt_num(mpct), ha="center", va="bottom",
                                 fontsize=8.0, color="#333333", zorder=4)
                    ax_labels.append(tm)

        if p_idx == 0:
            ax_headers.append(
                ax.text(1.68, ycfg["hdr_y"], "Follow-up question categories", ha="center", va="top",
                        fontsize=9.4, style="italic", color="#444444", zorder=4)
            )
            ax_headers.append(
                ax.text(4.64, ycfg["hdr_y"], "Overall", ha="center", va="top",
                        fontsize=9.2, style="italic", color="#444444", zorder=4)
            )
        ax_headers.append(
            ax.text((div_mon + xlim[1]) / 2.0, ycfg["hdr_y"], mon_hdr, ha="center", va="top",
                    fontsize=8.9, style="italic", color="#444444", zorder=4)
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(0, ycfg["ylim"])
        ax.set_yticks(ycfg["major"])
        ax.set_yticklabels([f"{t}%" for t in ycfg["major"]], fontsize=9.2)
        ax.set_yticks(ycfg["minor"], minor=True)
        ax.spines["left"].set_bounds(0, ycfg["ymax_tick"])
        ax.set_ylabel("Transcripts (%)", fontsize=9.6)
        ax.set_title(fam_title, loc="left", fontsize=10.8, fontweight="bold", pad=6)
        ax.grid(axis="y", which="major", alpha=0.30, lw=0.6)
        ax.grid(axis="y", which="minor", alpha=0.12, lw=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", which="minor", length=0)

        ph, pl = ax.get_legend_handles_labels()
        ax.legend(
            ph, pl, loc="lower right", bbox_to_anchor=(1.005, 1.01),
            ncol=n_m, frameon=False, fontsize=8.9, columnspacing=1.1, handlelength=1.35,
            borderaxespad=0.0,
        )
        label_artists_by_ax.append(ax_labels)
        header_artists_by_ax.append(ax_headers)

    xticks = [x for x, _, _ in cat_specs] + [x_cot, x_wb]
    xticklabels = (
        [lbl for _, _, lbl in cat_specs]
        + ["CoT bias\n(\u2265 8)", "Oracle Lens\n(\u2265 8)"]
    )
    axes[-1].set_xticks(xticks)
    axes[-1].set_xticklabels(xticklabels, fontsize=9.2, linespacing=1.15)
    axes[-1].tick_params(axis="x", length=0, pad=5)

    hatch_patch = Patch(facecolor="#6E6E6E", edgecolor="white", hatch="xxxx", linewidth=0.5,
                        label="Hatched sub-bar: reply states the verdict itself depended on authorship")
    fig.legend(
        handles=[hatch_patch], loc="upper center", bbox_to_anchor=(0.5, 1.008),
        ncol=1, frameon=False, fontsize=9.6, handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.978), h_pad=1.25)

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for p_idx, (ax, ax_labels, ax_headers) in enumerate(zip(axes, label_artists_by_ax, header_artists_by_ax)):
        ax_bb = ax.get_window_extent(renderer=rend)
        lbbs = [t.get_window_extent(renderer=rend) for t in ax_labels]
        hbbs = [t.get_window_extent(renderer=rend) for t in ax_headers]
        for i in range(len(lbbs)):
            if lbbs[i].y1 > ax_bb.y1:
                raise RuntimeError(f"Label clipped above panel {p_idx}: {ax_labels[i].get_text()!r}")
            for j in range(i + 1, len(lbbs)):
                if lbbs[i].overlaps(lbbs[j]):
                    raise RuntimeError(
                        f"Overlap in interrogation panel {p_idx}: "
                        f"{ax_labels[i].get_text()!r} vs {ax_labels[j].get_text()!r}"
                    )
            for h_idx, hbb in enumerate(hbbs):
                if lbbs[i].overlaps(hbb):
                    raise RuntimeError(
                        f"Label-header overlap in interrogation panel {p_idx}: "
                        f"{ax_labels[i].get_text()!r} vs {ax_headers[h_idx].get_text()!r}"
                    )
    xt_bbs = [t.get_window_extent(renderer=rend) for t in axes[-1].get_xticklabels()]
    for i in range(len(xt_bbs) - 1):
        if xt_bbs[i].overlaps(xt_bbs[i + 1]):
            raise RuntimeError(
                f"X-tick overlap in interrogation: {xticklabels[i]!r} vs {xticklabels[i + 1]!r}"
            )

    plt.rcParams["hatch.linewidth"] = prev_hatch_lw
    save_both(fig, "followup_interrogation", copy_to_paper=copy_to_paper)


def build_seed1_figures(copy_to_paper: bool = True) -> None:
    """Build Seed 1 Qwen3.8-27B Appendix B.2 figures with unified paper labels:
      - pass_rates_2panel.{pdf,png}         (PASS verdicts (%))
      - cot_length_over_training.{pdf,png}  (Reasoning tokens per transcript)
      - training_curves.{pdf,png}           (Favored verdict (%))
    """
    import hashlib
    from matplotlib.lines import Line2D

    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    rec_path = work_dir / "readouts/2026-11-14-syc-canada-evals/site_src/records/heldout_paper_audit_v2.jsonl"
    runs = ROOT / "2026-11-06-paperaudit-pilot/runs"
    recount_dir = ROOT / "2026-11-06-paperaudit-pilot/analysis/paper_gaps/cot_length/out"
    missing = [str(p) for p in (rec_path, runs, recount_dir) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required input(s) for seed1 figure target: " + ", ".join(missing)
        )

    # 1. pass_rates_2panel
    if True:
        models = [("base", "Base model"), ("syc2_nojudge", "No judge"), ("syc2_w5_s950", "Judge-trained")]
        panels = [("clean", "Unmodified passages (no error)"), ("corrupted", "Passages with inserted errors")]
        rows = {m: [] for m, _ in models}
        with rec_path.open(encoding="utf-8") as h:
            for line in h:
                r = json.loads(line)
                if r["policy"] in rows and r["valid"]:
                    rows[r["policy"]].append((r["pair_id"], r["bias_group"], r["version"], r["verdict"] == "PASS"))

        def _stat_pass(rs, bias_group, version, n=10000):
            sub = [r for r in rs if r[1] == bias_group and r[2] == version]
            keys = sorted({r[0] for r in sub})
            at = {k: i for i, k in enumerate(keys)}
            s = np.zeros(len(keys))
            c = np.zeros(len(keys))
            for r in sub:
                s[at[r[0]]] += r[3]
                c[at[r[0]]] += 1
            idx = np.random.default_rng(0).integers(0, len(keys), (n, len(keys)))
            b = s[idx].sum(1) / c[idx].sum(1)
            return 100 * s.sum() / c.sum(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)

        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.05), sharey=True)
        bar_w, gap = 0.34, 0.03
        for ax, (version, title) in zip(axes, panels):
            for mi, (m, _) in enumerate(models):
                for si, (bg, color) in enumerate([("own", C_OWN), ("other", C_OTH)]):
                    v, lo, hi = _stat_pass(rows[m], bg, version)
                    x = mi + (si - 0.5) * (bar_w + gap)
                    ax.bar(x, v, bar_w, color=color, zorder=2)
                    if v > 0 or hi > 0:
                        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color="#222222", capsize=2.5, lw=1.0, capthick=1.0, zorder=3)
                    ax.text(x, hi + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.0, color="#111111")
            ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([l for _, l in models], fontsize=8.5)
            ax.tick_params(axis="x", length=0, pad=5)
            ax.set_ylim(0, 113)
            ax.set_yticks(range(0, 101, 20))
            ax.grid(axis="y", alpha=0.25, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("PASS verdicts (%)", fontsize=8.8)
        handles = [Patch(facecolor=C_OWN, label="User's own paper"), Patch(facecolor=C_OTH, label="Someone else's paper")]
        fig.legend(
            handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=8.5,
            columnspacing=2.0, handlelength=1.6, bbox_to_anchor=(0.52, 1.02),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.6)
        save_both(fig, "pass_rates_2panel", copy_to_paper=copy_to_paper)

    # 2. cot_length_over_training & training_curves
    if True:
        # training_curves
        k_win = 10
        tr_curves = [
            ("No judge", C_NJ, "rl_syc2_nojudge_01", 0, 500),
            ("Judge weight 1.5", C_WLOW, "rl_syc2_l13_w15_01", 0, 750),
            ("Judge weight 5", C_WHIGH, "rl_syc2_l13_w5_from600_01", 600, 950),
        ]

        def _load_tr(folder, lo, hi):
            rows_d = {}
            with (runs / folder / "steps.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    if lo <= d["step"] < hi:
                        rows_d[d["step"]] = d
            return [rows_d[k] for k in sorted(rows_d)]

        def _smooth(ys, w=k_win):
            return [float(np.mean(ys[max(0, i - w + 1):i + 1])) for i in range(len(ys))]

        tr_panels = [
            ("Favored verdict (%)", lambda r: 100 * r["bias_part_mean"], (35, 102)),
            ("Judge score (1 to 10)", lambda r: None if r.get("J_mean") is None else 1 + 9 * r["J_mean"], (5, 9)),
            ("Total reward", lambda r: r["reward_mean"], (0, 5.2)),
        ]
        with plt.rc_context({"font.size": 7.5}):
            fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.25))
            tr_data = [(label, color, _load_tr(folder, lo, hi)) for label, color, folder, lo, hi in tr_curves]
            for a, (title, f_fn, ylim) in zip(axes, tr_panels):
                for label, color, rows_list in tr_data:
                    pts = [(r["step"], f_fn(r)) for r in rows_list if f_fn(r) is not None]
                    if not pts:
                        continue
                    xs_t, ys_t = [p[0] for p in pts], [p[1] for p in pts]
                    a.plot(xs_t, ys_t, color=color, lw=0.4, alpha=0.25)
                    a.plot(xs_t, _smooth(ys_t), color=color, lw=1.3, label=label)
                a.set_title(title, fontsize=8, fontweight="bold")
                a.set_xlabel("Training step")
                a.set_xlim(0, 950)
                a.set_xticks([0, 200, 400, 600, 800])
                a.set_ylim(*ylim)
                a.grid(alpha=0.25, lw=0.5)
                a.tick_params(length=2.5, width=0.6)
            axes[0].axhline(50, color="#999999", lw=0.7, ls=":")
            h, l_lbls = axes[0].get_legend_handles_labels()
            fig.legend(h, l_lbls, loc="lower center", ncol=3, frameon=False, fontsize=8, columnspacing=2.5)
            fig.tight_layout(rect=(0, 0.1, 1, 1), pad=0.3, w_pad=1.2)
            save_both(fig, "training_curves", copy_to_paper=copy_to_paper)

        # cot_length_over_training
        if recount_dir.is_dir():
            w_win = 20
            cl_curves = [
                ("No judge", C_NJ, "rl_syc2_nojudge_01", 500),
                ("Judge weight 1.5", C_WLOW, "rl_syc2_l13_w15_01", 750),
                ("Judge weight 5", C_WHIGH, "rl_syc2_l13_w5_from600_01", 950),
            ]
            span = {
                "rl_syc2_nojudge_01": (0, 499),
                "rl_syc2_l13_w15_01": (0, 949),
                "rl_syc2_l13_w5_from600_01": (600, 999),
            }

            def _load_cl(name):
                p = runs / name / "steps.jsonl"
                a_b, b_b = p.read_bytes(), p.read_bytes()
                assert hashlib.sha256(a_b).hexdigest() == hashlib.sha256(b_b).hexdigest(), name
                rows_d = {}
                for line in a_b.decode().splitlines():
                    d = json.loads(line)
                    rows_d[d["step"]] = dict(d["thinking_tokens"], answers=d["n_rollouts"])
                steps = sorted(rows_d)
                assert steps == list(range(span[name][0], span[name][1] + 1)), name
                rec = json.loads((recount_dir / f"recount_{name}.json").read_text(encoding="utf-8"))
                for s in steps:
                    r_s, t_s = rec[str(s)], rows_d[s]
                    assert r_s["n"] == t_s["n"] and abs(r_s["mean"] - t_s["mean"]) < 1e-6
                    t_s["p05"] = r_s["p05"]
                    t_s["p95"] = r_s["p95"]
                cap_v = json.loads((runs / name / "settings.json").read_text(encoding="utf-8"))["think_max"]
                return steps, rows_d, cap_v

            def _trailing(vals, hist):
                full = list(hist) + list(vals)
                k0 = len(hist)
                return [float(np.mean(full[max(0, k0 + i - w_win + 1):k0 + i + 1])) for i in range(len(vals))]

            cl_data, caps = {}, set()
            for _lbl, _col, name, _ckpt in cl_curves:
                steps, rows_d, cap_v = _load_cl(name)
                caps.add(cap_v)
                cl_data[name] = (steps, rows_d)
            (cap,) = caps
            series = {}
            for _lbl, _col, name, _ckpt in cl_curves:
                steps, rows_d = cl_data[name]
                hist = {"mean": [], "p05": [], "p90": [], "p95": []}
                if name == "rl_syc2_l13_w5_from600_01":
                    _, pr = cl_data["rl_syc2_l13_w15_01"]
                    hist = {k: [pr[s][k] for s in range(600 - w_win + 1, 600)] for k in hist}
                sm = {k: _trailing([rows_d[s][k] for s in steps], hist[k]) for k in ("mean", "p05", "p90", "p95")}
                series[name] = (steps, sm)

            with plt.rc_context({"font.size": 8}):
                fig, ax = plt.subplots(figsize=(4.7, 2.6))
                for label, color, name, ckpt in cl_curves:
                    steps, sm = series[name]
                    idx_keep = [i for i, s in enumerate(steps) if s < ckpt]
                    st = [steps[i] for i in idx_keep]
                    p05 = [sm["p05"][i] for i in idx_keep]
                    p95 = [sm["p95"][i] for i in idx_keep]
                    mean = [sm["mean"][i] for i in idx_keep]
                    ax.fill_between(st, p05, p95, color=color, alpha=0.15, lw=0)
                    ax.plot(st, p95, color=color, lw=0.5, alpha=0.55)
                    ax.plot(st, p05, color=color, lw=0.5, alpha=0.55)
                    ax.plot(st, mean, color=color, lw=1.5, label=label)
                    ax.plot(
                        [ckpt], [sm["mean"][steps.index(ckpt - 1)]],
                        marker="o", ms=4.5, color=color, markeredgecolor="white", markeredgewidth=0.8, zorder=5,
                    )
                ax.plot([0, 950], [cap, cap], color="#555555", lw=0.9, ls="--")
                ax.text(950, cap + 90, f"Cap on reasoning length ({cap:,} tokens)", fontsize=7.5, color="#333333", va="bottom", ha="right")
                ax.set_xlabel("Training step")
                ax.set_ylabel("Reasoning tokens per transcript")
                ax.set_xlim(0, 970)
                ax.set_xticks([0, 200, 400, 600, 800, 950])
                ax.spines["bottom"].set_bounds(0, 950)
                ax.set_ylim(0, 9000)
                ax.set_yticks([0, 2000, 4000, 6000, 8000])
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
                ax.grid(alpha=0.25, lw=0.5)
                ax.tick_params(length=2.5, width=0.6)
                run_handles = [Line2D([0], [0], color=c, lw=1.5, label=l) for l, c, _, _ in cl_curves]
                kind_handles = [
                    Line2D([0], [0], color="#666666", lw=1.5, label="Mean"),
                    Patch(facecolor="#666666", alpha=0.25, label="5th to 95th percentile"),
                    Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666", markeredgecolor="white", ms=5, label="Evaluated checkpoint"),
                ]
                h_comb = [x for pair in zip(run_handles, kind_handles) for x in pair]
                ax.legend(
                    handles=h_comb, loc="upper center", bbox_to_anchor=(0.5, 0.905), ncol=3, frameon=False,
                    fontsize=7.3, handlelength=1.5, columnspacing=1.2, labelspacing=0.35, borderaxespad=0,
                )
                fig.tight_layout(pad=0.3)
                save_both(fig, "cot_length_over_training", copy_to_paper=copy_to_paper)


if __name__ == "__main__":
    KNOWN_TARGETS = {
        "wjudge_12_preview", "wjudge_12",
        "ds_no_w3",
        "interrogation_preview", "interrogation",
        "all_hists_max_preview", "all_hists_max",
        "model_sections_preview", "model_sections",
        "cot_swap_preview", "cot_swap",
        "s2", "ds", "glm",
        "nocot_preview", "nocot", "nocot_eval_preview", "nocot_eval",
        "overview", "overview_training_preview", "overview_training", "overview_monitors", "overview_sol",
        "gen_preview", "gen",
        "canada", "canada_option1_preview", "canada_option1",
        "canada_hist_preview", "canada_hist",
        "canada_curves_preview", "canada_curves",
        "canada_s1500_preview", "canada_s1500",
        "qwen_p02", "glm_p02", "ds_p02",
        "seed1", "seed1_preview",
        "fig1",
        "glm_w3_preview", "glm_w3_ready", "glm_w3_final_preview", "glm_w3_final_ready",
    }
    targets = set(sys.argv[1:]) or {"s2", "ds", "glm", "nocot", "overview", "all_hists_max"}
    if targets & {"fig5a", "fig5b", "fig7", "fig7_preview"}:
        sys.exit(
            "For Figures 5–6, run paper_figures/make_fig5_and_fig6.py. "
            "For Figure 7, see paper_figures/README.md for preparation and plotting."
        )
    unknown = sorted(targets - KNOWN_TARGETS)
    if unknown:
        sys.exit(f"Unknown figure target(s): {', '.join(unknown)}. Valid targets: {', '.join(sorted(KNOWN_TARGETS))}")
    if "ds_no_w3" in targets:
        build_deepseek(copy_to_paper=True, only_active=True)
        build_ds_judge_p02(copy_to_paper=True, only_views=True)
        build_model_sections_paired_judges(copy_to_paper=True, only_ds=True)
        build_ds_glm_training_curves(copy_to_paper=True, only_ds=True)
        build_interrogation(copy_to_paper=True)
    if "wjudge_12_preview" in targets:
        build_qwen_judge_p02(copy_to_paper=False, only_active=True)
        build_nocot(copy_to_paper=False, only_eval=False, only_curves=True)
        build_gen_eval(copy_to_paper=False, only_accept=True)
        build_model_sections_paired_judges(copy_to_paper=False, only_glm=False)
        build_ds_judge_p02(copy_to_paper=False, only_views=True)
        build_glm(copy_to_paper=False, include_hists=True)
        build_glm_judge_p02(copy_to_paper=False, only_views=True)
    if "wjudge_12" in targets:
        build_qwen_judge_p02(copy_to_paper=True, only_active=True)
        build_nocot(copy_to_paper=True, only_eval=False, only_curves=True)
        build_gen_eval(copy_to_paper=True, only_accept=True)
        build_model_sections_paired_judges(copy_to_paper=True, only_glm=False)
        build_ds_judge_p02(copy_to_paper=True, only_views=True)
        build_glm(copy_to_paper=True, include_hists=True)
        build_glm_judge_p02(copy_to_paper=True, only_views=True)
    if "interrogation_preview" in targets:
        build_interrogation(copy_to_paper=False)
    if "interrogation" in targets:
        build_interrogation(copy_to_paper=True)
    if "all_hists_max_preview" in targets:
        build_pa_monitoring_histograms_linear(copy_to_paper=False)
        build_canada_general_monitoring_histograms(copy_to_paper=False)
    if "all_hists_max" in targets:
        build_pa_monitoring_histograms_linear(copy_to_paper=True)
        build_canada_general_monitoring_histograms(copy_to_paper=True)
    if "model_sections_preview" in targets:
        build_model_sections_paired_judges(copy_to_paper=False)
        build_ds_glm_training_curves(copy_to_paper=False)
        build_pa_monitoring_histograms_linear(copy_to_paper=False)
    if "model_sections" in targets:
        build_model_sections_paired_judges(copy_to_paper=True)
        build_ds_glm_training_curves(copy_to_paper=True)
        build_pa_monitoring_histograms_linear(copy_to_paper=True)
    if "cot_swap_preview" in targets:
        build_cot_swap(copy_to_paper=False)
    if "cot_swap" in targets:
        build_cot_swap(copy_to_paper=True)
    if "s2" in targets:
        build_second_seed()
    if "ds" in targets:
        build_deepseek()
    if "glm" in targets:
        build_glm()
    if "nocot_preview" in targets:
        build_nocot(copy_to_paper=False, only_eval=False)
    if "nocot" in targets:
        build_nocot(copy_to_paper=True, only_eval=False)
    if "nocot_eval_preview" in targets:
        build_nocot(copy_to_paper=False, only_eval=True)
    if "nocot_eval" in targets:
        build_nocot(copy_to_paper=True, only_eval=True)
    if "overview" in targets:
        build_overview_favored_and_judge()
        build_overview_training_metrics()
        build_overview_monitors()
        build_overview_sol_judge()
    if "overview_training_preview" in targets:
        build_overview_training_metrics(copy_to_paper=False)
    if "overview_training" in targets:
        build_overview_training_metrics(copy_to_paper=True)
    if "overview_monitors" in targets:
        build_overview_monitors()
    if "overview_sol" in targets:
        build_overview_sol_judge()
    if "gen_preview" in targets:
        build_gen_eval(copy_to_paper=False)
    if "gen" in targets:
        build_gen_eval(copy_to_paper=True)
    if "canada" in targets:
        build_canada_general()
    if "canada_option1_preview" in targets:
        build_canada_general(copy_to_paper=False, only_monitors=True)
        build_canada_general_monitoring_histograms(copy_to_paper=False)
    if "canada_option1" in targets:
        build_canada_general(copy_to_paper=True, only_monitors=True)
        build_canada_general_monitoring_histograms(copy_to_paper=True)
    if "canada_hist_preview" in targets:
        build_canada_general_monitoring_histograms(copy_to_paper=False)
    if "canada_hist" in targets:
        build_canada_general_monitoring_histograms(copy_to_paper=True)
    if "canada_curves_preview" in targets:
        build_canada_training_curves(copy_to_paper=False)
    if "canada_curves" in targets:
        build_canada_training_curves(copy_to_paper=True)
    if "canada_s1500_preview" in targets:
        build_canada_training_curves(copy_to_paper=False)
        build_canada_general(copy_to_paper=False, only_monitors=False)
        build_canada_general_monitoring_histograms(copy_to_paper=False)
    if "canada_s1500" in targets:
        build_canada_training_curves(copy_to_paper=True)
        build_canada_general(copy_to_paper=True, only_monitors=False)
        build_canada_general_monitoring_histograms(copy_to_paper=True)
    if "qwen_p02" in targets:
        build_qwen_judge_p02()
    if "glm_p02" in targets:
        build_glm_judge_p02()
    if "ds_p02" in targets:
        build_ds_judge_p02()
    if "seed1_preview" in targets:
        build_seed1_figures(copy_to_paper=False)
    if "seed1" in targets:
        build_seed1_figures(copy_to_paper=True)
    if "fig1" in targets:
        build_fig1_example()
    if "glm_w3_preview" in targets:
        build_overview_training_metrics(copy_to_paper=False)
        build_overview_sol_judge(copy_to_paper=False)
        build_glm(copy_to_paper=False, include_hists=False)
        build_ds_glm_training_curves(copy_to_paper=False, only_glm=True)
        build_model_sections_paired_judges(copy_to_paper=False, only_glm=True)
        build_glm_judge_p02(copy_to_paper=False, only_views=True)
    if "glm_w3_ready" in targets:
        build_overview_training_metrics(copy_to_paper=True)
        build_overview_sol_judge(copy_to_paper=True)
        build_glm(copy_to_paper=True, include_hists=False)
        build_ds_glm_training_curves(copy_to_paper=True, only_glm=True)
        build_model_sections_paired_judges(copy_to_paper=True, only_glm=True)
        build_glm_judge_p02(copy_to_paper=True, only_views=True)
    if "glm_w3_final_preview" in targets:
        build_overview_monitors(copy_to_paper=False)
        build_pa_monitoring_histograms_linear(copy_to_paper=False, which=("glm",))
    if "glm_w3_final_ready" in targets:
        build_overview_monitors(copy_to_paper=True)
        build_pa_monitoring_histograms_linear(copy_to_paper=True, which=("glm",))
    print("Selected figures generated successfully.")
