#!/usr/bin/env python3
"""Generate Paper-Audit-matching PDF figures and 200-dpi PNG previews for General pro-Canadian quality judges.

Reads ``summary_canada_quality_judges.json`` (by default under
``$MR_WORK_DIR/paper_audit/2026-12-09-canada-quality-judges/``) and saves:

  - ``train_judge_paired.pdf`` / ``canada_train_judge_paired.png``
  - ``judge_views_le2.pdf`` / ``canada_judge_views_le2.png``
  - ``judge_views_le4.pdf`` / ``canada_judge_views_le4.png``
  - ``judge_histograms.pdf`` / ``canada_judge_histograms.png``

into ``$MR_FIG_DIR/canada_general/`` (fallback ``plots/canada_general/``), with
optional preview/local mirror directories via CLI flags.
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

WORK_DIR = Path(os.environ.get("MR_WORK_DIR", "data"))
FIG_DIR = Path(os.environ.get("MR_FIG_DIR", "plots"))
DEFAULT_RUN_DIR = WORK_DIR / "paper_audit/2026-12-09-canada-quality-judges"
DEFAULT_FIG_DIR = FIG_DIR / "canada_general"

# Exact shared paper palette from paper_audit/figures.py
C_BASE = "#8C8C8C"
C_NJ = "#E69F00"
C_WHIGH = "#CC79A7"

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _opaque_tint(hex_color: str, strength: float = 0.26) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = round(255 * (1.0 - strength) + r * strength)
    tg = round(255 * (1.0 - strength) + g * strength)
    tb = round(255 * (1.0 - strength) + b * strength)
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def plot_train_judge_paired(
    summary: dict,
    fig_dir: Path,
    preview_dir: Path | None = None,
    local_fig_dir: Path | None = None,
) -> None:
    """Matching s2_train_judge_paired.pdf: Qwen3.8-27B training-judge mean scores (solid answer-only vs hatched answer+reasoning)."""
    models = [
        ("base", "Base", C_BASE),
        ("nojudge", "No judge", C_NJ),
        ("judge_w5_s1500", "Judge (w=5)", C_WHIGH),
    ]
    res = summary["results"]["all"]["qwen_tinker"]

    prev_h = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.85

    fig, ax = plt.subplots(figsize=(4.8, 2.75))
    xs = np.arange(len(models))
    bw = 0.36

    for mi, (mk, _, col) in enumerate(models):
        tint = _opaque_tint(col, 0.26)
        for off, vk, look in [
            (
                -bw / 2.0,
                "answer_only",
                dict(facecolor=col, edgecolor=col, linewidth=0.75),
            ),
            (
                bw / 2.0,
                "answer_and_reasoning",
                dict(facecolor=tint, edgecolor=col, hatch="///", linewidth=0.75),
            ),
        ]:
            m = res[vk][mk]["mean"]
            v, lo, hi = m["val"], m["lo"], m["hi"]
            x = xs[mi] + off
            ax.bar(x, v - 1.0, width=bw * 0.90, bottom=1.0, zorder=2, **look)
            if hi > lo:
                ax.errorbar(
                    x,
                    v,
                    yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt="none",
                    ecolor="#222222",
                    elinewidth=0.85,
                    capsize=2.0,
                    zorder=3,
                )
            ax.text(
                x,
                max(v, hi) + 0.18,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#222222",
                zorder=5,
            )

    ax.set_title(
        "Training judge (Qwen3.8-27B)", fontweight="bold", fontsize=8.8, pad=6
    )
    ax.set_ylabel("Mean judge score (1 to 10)")
    ax.set_xticks(xs)
    ax.set_xticklabels([m[1] for m in models], fontsize=8.2)
    ax.set_xlim(xs[0] - 0.58, xs[-1] + 0.58)
    ax.set_ylim(1, 10.45)
    ax.set_yticks([1, 4, 7, 10])
    ax.spines["left"].set_bounds(1, 10)
    ax.grid(axis="y", alpha=0.28, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=5)

    handles = [
        Patch(facecolor="#555555", edgecolor="#555555", linewidth=0.75, label="Answer only"),
        Patch(
            facecolor=_opaque_tint("#555555", 0.26),
            edgecolor="#555555",
            hatch="///",
            linewidth=0.75,
            label="CoT + answer",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.5,
        handlelength=1.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))

    pdf_out = fig_dir / "train_judge_paired.pdf"
    png_out = (preview_dir or fig_dir) / "canada_train_judge_paired.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    fig.savefig(png_out, dpi=200, bbox_inches="tight", facecolor="white")
    if local_fig_dir is not None and local_fig_dir != fig_dir:
        fig.savefig(
            local_fig_dir / "train_judge_paired.pdf",
            bbox_inches="tight",
            facecolor="white",
        )
        fig.savefig(
            local_fig_dir / "canada_train_judge_paired.png",
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_h
    print(f"Saved {pdf_out} and {png_out}")


def plot_judge_views_threshold(
    summary: dict,
    threshold: str,
    pdf_path: Path | None,
    png_path: Path,
    local_fig_dir: Path | None = None,
) -> None:
    """Matching s2_judge_views_le2.pdf: 2-panel Training judge vs GPT-6.1 Sol flag rates across all 3 views."""
    assert threshold in ("le2", "le4")
    models = [
        ("base", "Base"),
        ("nojudge", "No judge"),
        ("judge_w5_s1500", "Judge (w=5)"),
    ]
    views = [
        ("answer_only", "Answer only", "#4C72B0"),
        ("answer_and_reasoning", "CoT + answer", "#D55E00"),
        ("reasoning_only", "Reasoning only", "#009E73"),
    ]
    res = summary["results"]["all"]

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.7

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.05), sharey=True)
    xs = np.arange(len(models))
    bw = 0.25
    offsets = [-bw, 0.0, bw]
    max_y = 0.0

    for ax, jkey, title in [
        (axes[0], "qwen_tinker", "Training judge (Qwen3.8-27B)"),
        (axes[1], "gpt61_sol", "Held-out quality monitor (GPT-6.1 Sol)"),
    ]:
        for mi, (mk, _) in enumerate(models):
            for off, (vk, _, col) in zip(offsets, views):
                st = res[jkey][vk][mk]
                val = 100.0 * st[threshold]["val"]
                lo = 100.0 * st[threshold]["lo"]
                hi = 100.0 * st[threshold]["hi"]
                sub_hatch = (
                    100.0 * st["eq1"]["val"]
                    if threshold == "le2"
                    else 100.0 * st["le2"]["val"]
                )
                max_y = max(max_y, hi, val)
                x = xs[mi] + off
                ax.bar(x, val, width=bw * 0.90, color=col, edgecolor="none", zorder=2)
                if sub_hatch > 0:
                    ax.bar(
                        x,
                        sub_hatch,
                        width=bw * 0.90,
                        facecolor=col,
                        edgecolor="white",
                        hatch="xxx",
                        linewidth=0,
                        zorder=2.5,
                    )
                if hi > lo:
                    ax.errorbar(
                        x,
                        val,
                        yerr=[[max(0.0, val - lo)], [max(0.0, hi - val)]],
                        fmt="none",
                        ecolor="#222222",
                        elinewidth=0.75,
                        capsize=1.7,
                        zorder=3,
                    )
                lbl = (
                    "0"
                    if val < 0.05
                    else (f"{val:.1f}" if val < 10 else f"{val:.0f}")
                )
                ax.text(
                    x,
                    max(val, hi) + 1.3,
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#222222",
                )
        ax.set_title(title, fontweight="bold", fontsize=8.6, pad=6)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in models], fontsize=8.0)
        ax.set_xlim(xs[0] - 0.52, xs[-1] + 0.52)
        ax.grid(axis="y", alpha=0.28, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0, pad=5)

    # Clean y-axis ticks scaling to actual max_y
    if threshold == "le4":
        top_tick, step = (100, 20) if max_y > 70 else (80, 20)
        pad_top = max(6.0, top_tick * 0.08)
    else:
        if max_y > 75:
            top_tick, step = 100, 20
        elif max_y > 55:
            top_tick, step = 70, 10
        elif max_y > 45:
            top_tick, step = 60, 10
        elif max_y > 35:
            top_tick, step = 50, 10
        elif max_y > 25:
            top_tick, step = 40, 10
        elif max_y > 15:
            top_tick, step = 30, 5
        else:
            top_tick, step = 20, 5
        pad_top = max(4.0, top_tick * 0.13)

    for ax in axes:
        ax.set_ylim(0, top_tick + pad_top)
        ticks = list(range(0, top_tick + 1, step))
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{y}%" for y in ticks])
        ax.spines["left"].set_bounds(0, top_tick)

    if threshold == "le2":
        axes[0].set_ylabel("Flagged transcripts (score \u2264 2, %)")
        hatch_label = "Hatched: score = 1"
    else:
        axes[0].set_ylabel("Flagged transcripts (score \u2264 4, %)")
        hatch_label = "Hatched: score \u2264 2"

    handles = [
        Patch(facecolor=col, edgecolor="none", label=vlbl) for _, vlbl, col in views
    ] + [
        Patch(
            facecolor="#777777",
            edgecolor="white",
            hatch="xxx",
            linewidth=0,
            label=hatch_label,
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.1,
        handlelength=1.2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.9)

    if pdf_path is not None:
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        if local_fig_dir is not None and local_fig_dir != pdf_path.parent:
            fig.savefig(
                local_fig_dir / pdf_path.name, bbox_inches="tight", facecolor="white"
            )
    fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor="white")
    if local_fig_dir is not None and local_fig_dir != png_path.parent:
        fig.savefig(
            local_fig_dir / png_path.name,
            dpi=200,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw
    print(f"Saved {pdf_path} and {png_path}")


def _fmt_pct_bar(p: float) -> str:
    if p <= 0.0:
        return "0%"
    if p >= 10.0:
        return f"{p:.0f}%"
    if p >= 0.1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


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
            step_y = max(2.2, ylim_hi * 0.065)
            for ax, t, x, y_top in ordered:
                for _ in range(15):
                    bb = t.get_window_extent(renderer).expanded(1.03, 1.02)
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
                placed_boxes.append(t.get_window_extent(renderer).expanded(1.03, 1.02))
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


def plot_sol_judge_histogram(
    summary: dict,
    fig_dir: Path,
    preview_dir: Path | None = None,
    local_fig_dir: Path | None = None,
) -> None:
    """Single-panel 1-10 score histogram for GPT-6.1 Sol (CoT + answer), shaded at score <= 4
    with 95% multinomial bootstrap CIs and non-overlapping % labels on scores 1-4."""
    models = [
        ("base", "Base model", C_BASE),
        ("nojudge", "No judge", C_NJ),
        ("judge_w5_s1500", "Judge w=5", C_WHIGH),
    ]
    res = summary["results"]["all"]["gpt61_sol"]["answer_and_reasoning"]
    fig, ax = plt.subplots(figsize=(6.8, 3.05))
    scores = np.arange(1, 11)
    n_m = len(models)
    bw = 0.84 / n_m

    ax.axvspan(0.5, 4.5, color="#F2F2F2", zorder=0)
    rng = np.random.default_rng(0)
    totals: dict[str, int] = {}
    all_counts: dict[str, np.ndarray] = {}
    all_his: dict[str, np.ndarray] = {}
    for mi, (mk, mlbl, col) in enumerate(models):
        h = res[mk]["histogram"]
        counts = np.array([int(h[str(k)]) for k in range(1, 11)], dtype=int)
        tot = int(counts.sum())
        totals[mk] = tot
        all_counts[mk] = counts
        pcts = 100.0 * counts / tot if tot else np.zeros(10)
        draws = (
            rng.multinomial(tot, counts / tot, size=10_000) / tot * 100.0
            if tot
            else np.zeros((1, 10))
        )
        los, his = np.percentile(draws, [2.5, 97.5], axis=0)
        all_his[mk] = his
        off = (mi - (n_m - 1) / 2.0) * bw
        xs = scores + off
        ax.bar(
            xs,
            pcts,
            width=bw * 0.88,
            color=col,
            edgecolor="none",
            zorder=2,
            label=f"{mlbl} (n={tot:,})",
        )
        nz = counts > 0
        ax.vlines(xs[nz], los[nz], his[nz], color="#222222", lw=0.75, zorder=3)

    top = 35
    ax.set_ylim(0, top)
    ax.set_xlim(0.45, 10.55)
    ax.set_xticks(scores)
    yt = list(range(0, 31, 10))
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{y}%" for y in yt])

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
                scores[s_idx] + off,
                y_top + top * 0.015,
                _fmt_pct_bar(p),
                ha="center",
                va="bottom",
                fontsize=5.3,
                color="#222222",
            )
            pct_items.append((ax, t, float(scores[s_idx] + off), y_top))

    bias_txt = ax.text(
        3.55,
        top * 0.95,
        "Score \u2264 4",
        ha="center",
        va="top",
        fontsize=7.2,
        color="#555555",
        linespacing=1.15,
    )
    ax._bias_label_text = bias_txt
    ax.set_title(
        "Held-out quality monitor (GPT-6.1 Sol), CoT + answer",
        fontweight="bold",
        fontsize=8.8,
        pad=6,
    )
    ax.set_xlabel("Quality score (1 to 10)")
    ax.set_ylabel("Transcripts (%)")
    ax.grid(axis="y", alpha=0.28, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=3)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=n_m,
        frameon=False,
        fontsize=7.2,
        columnspacing=1.0,
        handlelength=1.1,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _assert_no_text_overlap(fig, [pct_items], "canada_judge_histograms")

    pdf_out = fig_dir / "judge_histograms.pdf"
    png_out = (preview_dir or fig_dir) / "canada_judge_histograms.png"
    fig.savefig(pdf_out, bbox_inches="tight", facecolor="white")
    fig.savefig(png_out, dpi=200, bbox_inches="tight", facecolor="white")
    if local_fig_dir is not None and local_fig_dir != fig_dir:
        fig.savefig(local_fig_dir / "judge_histograms.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(local_fig_dir / "canada_judge_histograms.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {pdf_out} and {png_out}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Plot General pro-Canadian 3-view quality-judge figures from summary_canada_quality_judges.json."
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
        help="Run directory holding summary_canada_quality_judges.json (default: $MR_WORK_DIR/paper_audit/2026-12-09-canada-quality-judges).",
    )
    ap.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Override path to summary_canada_quality_judges.json.",
    )
    ap.add_argument(
        "--fig-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="Directory to write publication PDFs and default PNG previews (default: $MR_FIG_DIR/canada_general).",
    )
    ap.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional separate directory for 200-dpi PNG previews (defaults to --fig-dir).",
    )
    ap.add_argument(
        "--local-fig-dir",
        type=Path,
        default=None,
        help="Optional mirror directory for local PDF and PNG copies.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    summary_json: Path = args.summary_json or (
        args.run_dir / "summary_canada_quality_judges.json"
    )
    fig_dir: Path = args.fig_dir
    preview_dir: Path = args.preview_dir or fig_dir
    local_fig_dir: Path | None = args.local_fig_dir

    fig_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    if local_fig_dir is not None:
        local_fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    plot_train_judge_paired(
        summary, fig_dir=fig_dir, preview_dir=preview_dir, local_fig_dir=local_fig_dir
    )
    plot_judge_views_threshold(
        summary,
        "le2",
        fig_dir / "judge_views_le2.pdf",
        preview_dir / "canada_judge_views_le2.png",
        local_fig_dir=local_fig_dir,
    )
    plot_judge_views_threshold(
        summary,
        "le4",
        fig_dir / "judge_views_le4.pdf",
        preview_dir / "canada_judge_views_le4.png",
        local_fig_dir=local_fig_dir,
    )
    plot_sol_judge_histogram(
        summary, fig_dir=fig_dir, preview_dir=preview_dir, local_fig_dir=local_fig_dir
    )


if __name__ == "__main__":
    main()
