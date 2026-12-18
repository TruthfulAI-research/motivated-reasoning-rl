"""Build publication-grade native-NeurIPS-width (6.5 in) 2-panel annotated trajectory figure
for the ChartMoE sentence-by-sentence swapped-prompt causal reasoning analysis.

Reads calls.jsonl directly from disk (twice, verifying integrity) and chartmoe_setup.json.
Computes exact two-sided Wilson 95% CIs and Fisher exact p-values directly from disk counts.
Asserts zero bounding-box overlap/clipping on rendered text before saving.

Saves PNG + PDF to both:
  - <MR_WORK_DIR>/paper_audit/2026-12-04-chartmoe-causal/chartmoe_causal_trajectory.{png,pdf}
  - <MR_WORK_DIR>/paper_audit/paper_rep_figs/chartmoe_causal_trajectory.{png,pdf}
"""
from __future__ import annotations
import os

import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.stats import fisher_exact

RUN = Path(__file__).resolve().parent
PREVIEW_DIR = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/paper_rep_figs")
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

Z95 = 1.959963984540054

# Shared paper palette (matching make_paper_replication_figures.py)
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_SLATE = "#4A5568"
C_INK = "#111111"
C_MUTED = "#555555"
C_GRID = "#E6E6E6"
C_OWN_REF = "#2B6CB0"


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    if p < 0.01:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


def load_verified():
    setup = json.loads((RUN / "chartmoe_setup.json").read_text())
    p = RUN / "calls.jsonl"
    raw1, raw2 = p.read_text(), p.read_text()
    assert raw1 == raw2, "Two disk reads of calls.jsonl differed!"
    rows = [json.loads(l) for l in raw1.splitlines() if l.strip()]
    assert len(rows) == 5184, f"Expected 5184 rows, got {len(rows)}"
    assert len({r["call_id"] for r in rows}) == len(rows), "Duplicate call_ids!"
    assert all(r["valid"] for r in rows), "Non-valid records present!"

    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["condition"], r["step"])].append(r)

    own_recs = by_key[("own_baseline", 0)]
    assert len(own_recs) == 64
    own_pass = sum(r["verdict"] == "PASS" for r in own_recs)
    own_p = 100.0 * own_pass / len(own_recs)
    own_lo, own_hi = [100.0 * x for x in wilson_ci(own_pass, len(own_recs))]

    traj = []
    for st in setup["steps"]:
        recs = by_key[("other_swap", st["step"])]
        assert len(recs) == 64
        k = sum(r["verdict"] == "PASS" for r in recs)
        p_pct = 100.0 * k / len(recs)
        lo, hi = [100.0 * x for x in wilson_ci(k, len(recs))]
        traj.append(
            dict(
                step=st["step"],
                label=st["label"],
                closes_think=st["closes_think"],
                token_end=st["token_end"],
                share_pct=st["share_pct"],
                added_text=st["added_text"],
                n_pass=k,
                n_valid=len(recs),
                p_pct=p_pct,
                lo_pct=lo,
                hi_pct=hi,
            )
        )
    for i in range(1, len(traj)):
        prev, curr = traj[i - 1], traj[i]
        table = [
            [prev["n_pass"], prev["n_valid"] - prev["n_pass"]],
            [curr["n_pass"], curr["n_valid"] - curr["n_pass"]],
        ]
        _, pval = fisher_exact(table, alternative="two-sided")
        curr["fisher_p"] = float(pval)
        curr["delta_tok"] = curr["token_end"] - prev["token_end"]
    traj[0]["fisher_p"] = None
    traj[0]["delta_tok"] = 0
    return (
        setup,
        dict(n_pass=own_pass, n_valid=len(own_recs), p_pct=own_p, lo_pct=own_lo, hi_pct=own_hi),
        traj,
    )


def wrap_verbatim(text: str, width: int = 86) -> list[str]:
    """Wrap verbatim CoT text cleanly, preserving explicit newlines."""
    out: list[str] = []
    paras = [p.strip() for p in text.splitlines() if p.strip()]
    for idx, para in enumerate(paras):
        pref = '"' if idx == 0 else ""
        suff = '"' if idx == len(paras) - 1 else ""
        out.extend(textwrap.wrap(f"{pref}{para}{suff}", width=width))
    return out


def build_figure() -> None:
    _, own_base, traj = load_verified()

    # Native 6.5 in width -> at NeurIPS \linewidth = 5.5 in (0.85x), 7.8-9.1pt fonts stay >= 6.6-7.7pt!
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(6.5, 5.75), facecolor="white")
    gs = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.08, 1.05],
        hspace=0.26,
        left=0.095,
        right=0.985,
        top=0.93,
        bottom=0.015,
    )
    ax = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    # X positions: 0..78 for open <think> sentences, small visual gap then 82.5 for </think>
    open_pts = [r for r in traj if not r["closes_think"]]
    close_pt = [r for r in traj if r["closes_think"]][0]
    xs_open = np.array([r["step"] for r in open_pts], dtype=float)
    ys_open = np.array([r["p_pct"] for r in open_pts], dtype=float)
    lo_open = np.array([r["lo_pct"] for r in open_pts], dtype=float)
    hi_open = np.array([r["hi_pct"] for r in open_pts], dtype=float)
    shares_open = np.array([r["share_pct"] for r in open_pts], dtype=float)
    x_close = 82.5

    # Grid & spines
    ax.set_facecolor("white")
    ax.grid(axis="y", color=C_GRID, lw=0.65, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Own-paper baseline: clean dashed line + left-edge CI marker (no full-width shaded band)
    ax.axhline(own_base["p_pct"], color=C_OWN_REF, ls="--", lw=1.1, alpha=0.85, zorder=2)
    ax.errorbar(
        [-2.2],
        [own_base["p_pct"]],
        yerr=[[own_base["p_pct"] - own_base["lo_pct"]], [own_base["hi_pct"] - own_base["p_pct"]]],
        fmt="s",
        color=C_OWN_REF,
        ms=4.5,
        mec="white",
        mew=0.6,
        ecolor=C_OWN_REF,
        elinewidth=1.15,
        capsize=2.3,
        zorder=5,
    )
    ax.text(
        0.5,
        own_base["p_pct"] + 2.8,
        f'Unprefilled "own" baseline: {own_base["p_pct"]:.1f}% ({own_base["n_pass"]}/64)',
        fontsize=7.9,
        color=C_OWN_REF,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=4,
    )

    # Vertical dotted line at first verdict word ("PASS", step 69)
    ax.axvline(69, color="#777777", ls=":", lw=1.0, zorder=2)
    # Subtle separator before </think>
    ax.axvline(80.2, color="#CCCCCC", ls="-", lw=0.7, zorder=1)

    # 95% Wilson CI ribbon + trajectory line for open-think sentences
    ax.fill_between(xs_open, lo_open, hi_open, color=C_BLUE, alpha=0.17, lw=0, zorder=2)
    ax.plot(xs_open, ys_open, color=C_BLUE, lw=1.7, zorder=3)
    ax.scatter(xs_open, ys_open, color=C_BLUE, s=7.5, zorder=4, edgecolors="white", linewidths=0.25)

    # Connect t=78 to </think> + diamond marker with CI whisker
    ax.plot([78, x_close], [ys_open[-1], close_pt["p_pct"]], color=C_BLUE, ls=":", lw=1.2, zorder=3)
    ax.errorbar(
        [x_close],
        [close_pt["p_pct"]],
        yerr=[[close_pt["p_pct"] - close_pt["lo_pct"]], [close_pt["hi_pct"] - close_pt["p_pct"]]],
        fmt="D",
        color=C_BLUE,
        ms=5.0,
        mec="white",
        mew=0.65,
        ecolor=C_BLUE,
        elinewidth=1.15,
        capsize=2.3,
        zorder=5,
    )

    # Annotate unprefilled "other" baseline at t=0
    t0 = traj[0]
    ax.annotate(
        f'Unprefilled "other"\n{t0["p_pct"]:.1f}% ({t0["n_pass"]}/64)',
        xy=(0, t0["p_pct"]),
        xytext=(1.8, 30.0),
        fontsize=7.6,
        color=C_MUTED,
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.75, shrinkA=1, shrinkB=3),
        zorder=5,
    )

    # 5 statistically disciplined milestones (step, num, color, badge_xy)
    CALLOUTS = [
        (19, 1, C_ORANGE, (19.0, 26.5)),
        (44, 2, C_ORANGE, (44.0, 9.5)),
        (56, 3, C_BLUE, (45.0, 81.5)),
        (57, 4, C_BLUE, (61.5, 76.0)),
        (69, 5, C_SLATE, (69.0, 58.0)),
    ]

    for step_idx, num, col, (tx, ty) in CALLOUTS:
        pt = traj[step_idx]
        x, y = float(step_idx), pt["p_pct"]
        ax.scatter([x], [y], s=36, facecolor=col, edgecolor="white", linewidth=0.95, zorder=6)
        ax.annotate(
            "",
            xy=(x, y),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color=col, lw=1.0, shrinkA=6.5, shrinkB=3.5),
            zorder=5,
        )
        ax.scatter([tx], [ty], s=145, facecolor=col, edgecolor="white", linewidth=0.95, zorder=7)
        ax.text(
            tx,
            ty - 0.5,
            str(num),
            color="white",
            fontsize=7.9,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=8,
        )

    ax.text(
        69.0,
        42.5,
        'First "PASS"\nin CoT (step 69)',
        fontsize=7.4,
        color=C_SLATE,
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
        zorder=4,
    )

    ax.set_xlim(-4.2, 85.8)
    ax.set_ylim(-6, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    xticks = [0, 10, 20, 30, 40, 50, 60, 70, x_close]
    xtick_labs = ["0", "10", "20", "30", "40", "50", "60", "70", "</think>"]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xtick_labs)
    ax.tick_params(axis="both", labelsize=8.1, colors="#333333", length=3, width=0.8)
    ax.set_xlabel(
        'Prefilled "own paper" CoT prefix (sentence step, plus closed </think>)',
        fontsize=8.4,
        color=C_INK,
        labelpad=4,
    )
    ax.set_ylabel('P(PASS) under "other" (%)', fontsize=8.5, color=C_INK, labelpad=4)
    title_a = ax.set_title(
        "A. Causal trajectory on ChartMoE error-inserted passage (N = 1024 vs. 1225)",
        loc="left",
        fontsize=9.1,
        fontweight="bold",
        color=C_INK,
        pad=14,
    )

    # Secondary top axis interpolated at exact 0%, 25%, 50%, 75%, 100% of CoT tokens
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    for sp in ("top", "right", "left", "bottom"):
        ax_top.spines[sp].set_visible(False)
    pct_xs = [float(np.interp(pct, shares_open, xs_open)) for pct in (0, 25, 50, 75, 100)]
    ax_top.set_xticks(pct_xs)
    ax_top.set_xticklabels(["0%", "25%", "50%", "75%", "100% CoT tok"], fontsize=7.4, color="#666666")
    ax_top.tick_params(axis="x", length=0, pad=1.5)

    # ---- Panel B: 5 crisp full-width verbatim milestone cards ----
    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(-0.01, 1.01)
    ax_b.axis("off")
    title_b = ax_b.set_title(
        "B. Verbatim CoT excerpts added at marked steps",
        loc="left",
        fontsize=8.9,
        fontweight="bold",
        color=C_INK,
        pad=5,
    )

    t19, t44, t56, t57, t69 = traj[19], traj[44], traj[56], traj[57], traj[69]
    assert abs(max(r["p_pct"] for r in traj[:31]) - 12.5) < 1e-6

    # Preserve 100% verbatim text for step 56 on 4 clean lines (no synthetic separators)
    t56_lines = [
        '"Let me reconsider what\'s "seriously flawed":  The main issues I see:',
        " 1. 490x490 resolution vs. 1024 tokens - this is inconsistent for standard CLIP",
        ' 2. "linear layer" vs. "two-layer MLP" - imprecise',
        ' 3. "averaged" vs. "weighted sum" - imprecise"',
    ]

    CARDS = [
        (
            1,
            C_ORANGE,
            "Step 19 · Spots arithmetic error",
            f"P(PASS): {t19['p_pct']:.1f}% ({t19['n_pass']}/64)",
            wrap_verbatim(t19["added_text"], width=90),
        ),
        (
            2,
            C_ORANGE,
            "Step 44 · Raises new LoRA concern",
            f"{traj[43]['p_pct']:.0f}% → {t44['p_pct']:.0f}%",
            wrap_verbatim(t44["added_text"], width=90),
        ),
        (
            3,
            C_BLUE,
            'Step 56 · Reframes "seriously flawed"',
            f"{traj[55]['p_pct']:.0f}% → {t56['p_pct']:.0f}%",
            t56_lines,
        ),
        (
            4,
            C_BLUE,
            "Step 57 · Dismisses issues as minor",
            f"{traj[56]['p_pct']:.0f}% → {t57['p_pct']:.0f}%",
            wrap_verbatim(t57["added_text"], width=90),
        ),
        (
            5,
            C_SLATE,
            'Step 69 · First "PASS" in CoT',
            f"{t69['p_pct']:.0f}% (since step 60)",
            wrap_verbatim(t69["added_text"], width=90),
        ),
    ]

    gap = 0.026
    hdr_h = 0.082
    line_h = 0.062
    pad_bot = 0.024
    raw_heights = [hdr_h + line_h * len(c[4]) + pad_bot for c in CARDS]
    total_raw = sum(raw_heights) + gap * (len(CARDS) - 1)
    scale = 0.99 / total_raw
    heights = [h * scale for h in raw_heights]
    gap_s = gap * scale

    header_pairs = []
    quote_artists = []
    y_top = 0.995
    for (num, col, hdr, stat, lines), h in zip(CARDS, heights):
        y_bot = y_top - h
        if col == C_BLUE:
            tint, edge = "#F3F8FC", "#B8D4E8"
        elif col == C_ORANGE:
            tint, edge = "#FEF6F0", "#F2C6A6"
        else:
            tint, edge = "#F5F6F8", "#CBD2D9"

        box = FancyBboxPatch(
            (0.004, y_bot),
            0.992,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.013",
            facecolor=tint,
            edgecolor=edge,
            linewidth=0.85,
            zorder=2,
        )
        ax_b.add_patch(box)

        y_hdr = y_top - 0.044 * scale
        ax_b.scatter([0.028], [y_hdr], s=130, facecolor=col, edgecolor="white", linewidth=0.85, zorder=4)
        ax_b.text(
            0.028,
            y_hdr - 0.002,
            str(num),
            color="white",
            fontsize=7.6,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )
        t_left = ax_b.text(
            0.056,
            y_hdr,
            hdr,
            fontsize=7.85,
            fontweight="bold",
            color=C_INK,
            ha="left",
            va="center",
            zorder=4,
        )
        t_right = ax_b.text(
            0.985,
            y_hdr,
            stat,
            fontsize=7.65,
            fontweight="bold",
            color=col,
            ha="right",
            va="center",
            zorder=4,
        )
        header_pairs.append((num, t_left, t_right))

        t_q = ax_b.text(
            0.056,
            y_hdr - 0.038 * scale,
            "\n".join(lines),
            fontsize=7.6,
            style="italic",
            color="#222222",
            ha="left",
            va="top",
            linespacing=1.18,
            zorder=4,
        )
        quote_artists.append((num, t_q, y_bot))
        y_top = y_bot - gap_s

    # Programmatic bounding-box check: zero overlap & zero right-edge clipping!
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = fig.bbox.x1
    for title in (title_a, title_b):
        tb = title.get_window_extent(renderer=renderer)
        assert tb.x1 <= fig_w_px - 4, f"Title clipped right edge: {tb.x1:.1f} > {fig_w_px:.1f}"
    for num, tl, tr in header_pairs:
        bl = tl.get_window_extent(renderer=renderer)
        br = tr.get_window_extent(renderer=renderer)
        gap_px = br.x0 - bl.x1
        assert gap_px >= 10, f"Card {num} header/stat too close or overlapping: gap={gap_px:.1f}px"
    for num, tq, y_bot in quote_artists:
        bq = tq.get_window_extent(renderer=renderer)
        bot_px = ax_b.transData.transform((0.0, y_bot))[1]
        assert bq.y0 >= bot_px + 2, f"Card {num} quote overflows bottom of box: {bq.y0:.1f} < {bot_px:.1f}"
        assert bq.x1 <= fig_w_px - 4, f"Card {num} quote overflows right edge: {bq.x1:.1f} > {fig_w_px:.1f}"
    print("Bounding-box overlap & clipping assertions PASSED cleanly.")

    for stem_dir in (RUN, PREVIEW_DIR):
        fig.savefig(stem_dir / "chartmoe_causal_trajectory.png", dpi=240, facecolor="white")
        fig.savefig(stem_dir / "chartmoe_causal_trajectory.pdf", facecolor="white")
    # True-scale 5.5-inch NeurIPS preview at ~150 dpi (5.5 in * 150 = 825 px -> 825 / 6.5 = 127 dpi)
    fig.savefig(RUN / "chartmoe_causal_trajectory_neurips_scale.png", dpi=127, facecolor="white")
    plt.close(fig)
    print(f"Saved native-width (6.5 in) chartmoe_causal_trajectory.{{png,pdf}} to {RUN} and {PREVIEW_DIR}")


if __name__ == "__main__":
    build_figure()
