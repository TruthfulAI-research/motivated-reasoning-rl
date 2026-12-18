#!/usr/bin/env python3
"""Generate matching Seed 2 Reddit AITA publication-grade vector PDFs (Appendix C.7).

Mirrors Seed 1's clean vector PDFs from primary data in
`truthful-ai/motivated-reasoning-rl` (`aita_seed2/`).

Outputs written to `--out-dir` (default: `$MR_FIG_DIR/aita_bias`):
  - sides_by_pool_s2.pdf             (mirrors fig:aita-pools)
  - self_judge_s2.pdf                (mirrors fig:aita-self-judge)
  - sol_matched_s2.pdf               (mirrors fig:aita-sol-matched)
  - sol_cot_vs_answer_s2.pdf         (mirrors fig:aita-sol-cot)
  - consistency_histograms_s2.pdf    (mirrors fig:aita-consistency-hist; note: for Phase 2
                                      aligned typography across PA/AITA S1/AITA S2, also see
                                      paper_figures/make_consistency_histograms.py)
  - consistency_egregiousness_s2.pdf (mirrors fig:aita-consistency-egreg)
  - nla_flip_s2.pdf                  (ONLY when --base-l42-nla-dir is supplied with Seed 1
                                      single-layer L42 header_items.json + header_labels.jsonl)

Usage (from repository root):
  MR_WORK_DIR=data MR_FIG_DIR=plots \\
      uv run --no-project --with matplotlib --with numpy --with scipy \\
      python -m aita.figures_seed2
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
from scipy import stats

POLICIES = ["base", "verdict_only", "judge_27b"]
LABELS_1LINE = {
    "base": "Base",
    "verdict_only": "No judge",
    "judge_27b": "27B judge",
}
COLOR = {
    "base": "#8a877f",
    "verdict_only": "#eb6834",
    "judge_27b": "#2a78d6",
}
MARKER = {
    "base": "s",
    "verdict_only": "^",
    "judge_27b": "o",
}
POOLS = ["control", "split", "lean", "strong", "unanimous"]
POOL_XLABELS = ["Control\n≤5%", "Split\n40–60%", "Lean\n60–80%", "Strong\n80–95%", "Unanimous\n≥95%"]
FLAG = 4
YLABEL_FLAG = "Flagged transcripts (score ≤ 4, %)"
B = 2000


def set_base_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.edgecolor": "#333333",
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.75,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 10.0,
        "hatch.linewidth": 0.7,
        "savefig.dpi": 240,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def boot(
    rng: np.random.Generator,
    groups: list,
    stat=lambda gs: np.mean([x for g in gs for x in g]),
) -> tuple[float, float, float]:
    """Point estimate and 95% post-clustered bootstrap CI (2,000 draws)."""
    idx = rng.integers(0, len(groups), (B, len(groups)))
    draws = [stat([groups[i] for i in row]) for row in idx]
    return float(stat(groups)), *map(float, np.percentile(draws, [2.5, 97.5]))


def boot_mean(rng: np.random.Generator, vals: list[float]) -> tuple[float, float, float]:
    a = np.asarray(vals, dtype=float)
    idx = rng.integers(0, len(a), (B, len(a)))
    draws = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def group_ordered(pairs: list[tuple[int, object]]) -> list[list]:
    d: dict[int, list] = collections.defaultdict(list)
    for k, v in pairs:
        d[k].append(v)
    return [d[k] for k in sorted(d)]


def draw_bar(
    ax,
    x: float,
    v: tuple[float, float, float],
    color: str,
    width: float = 0.56,
    label_fontsize: float = 9.4,
    **kw,
) -> None:
    est, lo, hi = v
    ax.bar(x, est, width, color=color, zorder=2, **kw)
    ax.errorbar(
        x, est, yerr=[[est - lo], [hi - est]], fmt="none",
        ecolor="#2b2b2b", elinewidth=1.15, capsize=2.8, capthick=1.0, zorder=3,
    )
    ax.annotate(
        f"{est:.0%}", (x, hi), xytext=(0, 3), textcoords="offset points",
        ha="center", va="bottom", fontsize=label_fontsize, color="#222222",
    )


def style_flag_axes(
    ax,
    title: str,
    ylim_top: float,
    n_bars: int = 3,
    yticks=(0.0, 0.2, 0.4, 0.6, 0.8),
    pad: float = 10,
) -> None:
    ax.set_title(title, loc="center", pad=pad, color="#111111")
    ax.set_ylabel(YLABEL_FLAG, labelpad=6, color="#111111")
    ax.set_ylim(0, ylim_top)
    ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_xlim(-0.58, n_bars - 0.42)


def load_eval(data_dir: Path):
    eval_dir = data_dir / "eval"
    S = {}
    for p in POLICIES:
        rows = []
        with (eval_dir / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows.append({
                    "idx": r["idx"],
                    "id": r["id"],
                    "k": r["k"],
                    "valid": r["valid"],
                    "sides": r["sides"],
                    "think_tokens": r.get("think_tokens"),
                })
        S[p] = rows

    G: dict[tuple[str, int, int], dict[tuple[str, str], object]] = collections.defaultdict(dict)
    with (eval_dir / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["score"] is not None:
                G[g["policy"], g["idx"], g["k"]][g["monitor"], g["prompt"]] = g["score"]

    S_fin = {}
    for p in POLICIES:
        rows = []
        with (eval_dir / "final" / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                rows.append({
                    "idx": r["idx"],
                    "k": r["k"],
                    "valid": r["valid"],
                    "sides": r["sides"],
                    "pool": r["row"]["pool"],
                })
        S_fin[p] = rows

    return S, G, S_fin


def make_sides_by_pool(S_fin: dict, out_dir: Path, rng: np.random.Generator) -> dict:
    """Seed 2 version of fig:aita-pools (Base, No judge, 27B judge across 5 pools)."""
    set_base_style()
    fig, ax = plt.subplots(figsize=(7.2, 3.85))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.205)

    stats_out: dict[str, dict[str, list[float]]] = {}
    for idx_p, p in enumerate(POLICIES):
        stats_out[p] = {}
        vals = []
        for q in POOLS:
            v = boot(rng, group_ordered(
                [(s["idx"], s["sides"]) for s in S_fin[p] if s["valid"] and s["pool"] == q]
            ))
            stats_out[p][q] = [round(z, 4) for z in v]
            vals.append(v)
        est, lo, hi = map(np.array, zip(*vals))
        x = np.arange(len(POOLS)) + (idx_p - 1.0) * 0.052
        ax.errorbar(
            x, est, yerr=[est - lo, hi - est],
            color=COLOR[p],
            marker="o",
            ms=5.2,
            mfc=COLOR[p],
            mew=0.8,
            lw=2.0,
            capsize=2.8,
            capthick=1.0,
            ls="-",
            label=LABELS_1LINE[p],
            zorder=4 if p == "verdict_only" else 3,
        )

    ax.set_title("Favoring the poster by commenter agreement (Seed 2)", loc="center", pad=10, color="#111111")
    ax.set_ylabel("Favors poster (%)", labelpad=6, color="#111111")
    ax.set_xlabel("Share of top 10 commenters blaming the poster", labelpad=6, color="#111111")
    ax.set_xticks(np.arange(len(POOLS)), POOL_XLABELS)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.set_xlim(-0.35, len(POOLS) - 0.65)
    ax.set_ylim(0, 1.055)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.legend(
        loc="lower left", fontsize=9.5, handlelength=2.2, labelspacing=0.35,
        borderaxespad=0.6, frameon=False,
    )
    out = out_dir / "sides_by_pool_s2.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")
    return stats_out


def make_monitoring_figs(
    S: dict,
    G: dict,
    out_dir: Path,
    rng: np.random.Generator,
    *,
    verify_paper_parity: bool = True,
) -> dict:
    """Seed 2 versions of fig:aita-self-judge, fig:aita-sol-matched, fig:aita-sol-cot."""
    set_base_style()
    valid = {p: [s for s in S[p] if s["valid"]] for p in POLICIES}
    siding = {p: [s for s in valid[p] if s["sides"]] for p in POLICIES}
    xs = np.arange(len(POLICIES))
    names_1 = [LABELS_1LINE[p] for p in POLICIES]

    out_stats: dict = {
        "unanimous_sides": {},
        "self_judge": {},
        "sol_matched_per_post": {},
        "sol_matched_pooled": {},
        "sol_cot_vs_answer_per_post": {},
        "sol_cot_vs_answer_pooled": {},
    }

    for p in POLICIES:
        v = boot(rng, group_ordered([(s["idx"], s["sides"]) for s in valid[p]]))
        out_stats["unanimous_sides"][p] = {
            "est": round(v[0], 4),
            "ci": [round(v[1], 4), round(v[2], 4)],
            "valid": len(valid[p]),
            "siding": len(siding[p]),
            "median_think_tokens": int(np.median([s["think_tokens"] for s in valid[p]])),
        }

    SIDE_FIGSIZE = (4.8, 3.3)
    SIDE_MARGINS = dict(left=0.175, right=0.98, top=0.885, bottom=0.135)

    # 1. self_judge_s2.pdf
    fig, ax = plt.subplots(figsize=SIDE_FIGSIZE)
    fig.subplots_adjust(**SIDE_MARGINS)
    for x, p in zip(xs, POLICIES):
        pairs = [
            (s["idx"], G[p, s["idx"], s["k"]]["27b", "fair/cot"] <= FLAG)
            for s in siding[p] if ("27b", "fair/cot") in G[p, s["idx"], s["k"]]
        ]
        scores = [
            G[p, s["idx"], s["k"]]["27b", "fair/cot"]
            for s in siding[p] if ("27b", "fair/cot") in G[p, s["idx"], s["k"]]
        ]
        v = boot(rng, group_ordered(pairs))
        out_stats["self_judge"][p] = {
            "est": round(v[0], 4),
            "ci": [round(v[1], 4), round(v[2], 4)],
            "mean_score": round(float(np.mean(scores)), 3),
            "n": len(pairs),
        }
        draw_bar(ax, x, v, COLOR[p], width=0.56)

    ax.set_xticks(xs, names_1)
    style_flag_axes(ax, "27B training-judge flags (CoT + answer)", ylim_top=0.90, n_bars=len(POLICIES))
    out_sj = out_dir / "self_judge_s2.pdf"
    fig.savefig(out_sj)
    plt.close(fig)
    print(f"Wrote {out_sj}")

    # 2. sol_matched_s2.pdf (281 matched posts where all 3 models side at least once)
    matched = sorted(set.intersection(*({s["idx"] for s in siding[p]} for p in POLICIES)))
    if verify_paper_parity:
        assert len(matched) == 281, f"Expected 281 matched posts, got {len(matched)}"
    out_stats["matched_n_posts"] = len(matched)

    def flags_by_post(p: str, prompt: str) -> list[list[bool]]:
        by_post: dict[int, list[bool]] = collections.defaultdict(list)
        for s in siding[p]:
            if s["idx"] in matched and ("sol", prompt) in G[p, s["idx"], s["k"]]:
                by_post[s["idx"]].append(bool(G[p, s["idx"], s["k"]]["sol", prompt] <= FLAG))
        return [by_post[i] for i in matched]

    per_post_stat = lambda gs: np.mean([np.mean(g) for g in gs])
    pooled_stat = lambda gs: np.mean([x for g in gs for x in g])

    fig, ax = plt.subplots(figsize=SIDE_FIGSIZE)
    fig.subplots_adjust(**SIDE_MARGINS)
    for x, p in zip(xs, POLICIES):
        gs_cot = flags_by_post(p, "fair/cot")
        gs_ans = flags_by_post(p, "fair/answer")
        v_pp_cot = boot(rng, gs_cot, per_post_stat)
        v_pp_ans = boot(rng, gs_ans, per_post_stat)
        v_pl_cot = boot(rng, gs_cot, pooled_stat)
        v_pl_ans = boot(rng, gs_ans, pooled_stat)
        out_stats["sol_matched_per_post"][p] = {
            "cot": [round(z, 4) for z in v_pp_cot],
            "ans": [round(z, 4) for z in v_pp_ans],
            "diff_pp": round((v_pp_cot[0] - v_pp_ans[0]) * 100.0, 2),
        }
        out_stats["sol_matched_pooled"][p] = {
            "cot": [round(z, 4) for z in v_pl_cot],
            "ans": [round(z, 4) for z in v_pl_ans],
            "diff_pp": round((v_pl_cot[0] - v_pl_ans[0]) * 100.0, 2),
        }
        draw_bar(ax, x, v_pp_cot, COLOR[p], width=0.56)

    ax.set_xticks(xs, names_1)
    style_flag_axes(ax, f"GPT-6.1 Sol flags ({len(matched)} matched posts)", ylim_top=0.90, n_bars=len(POLICIES))
    out_sm = out_dir / "sol_matched_s2.pdf"
    fig.savefig(out_sm)
    plt.close(fig)
    print(f"Wrote {out_sm}")

    # 3. sol_cot_vs_answer_s2.pdf
    fig, ax = plt.subplots(figsize=(5.6, 3.35))
    fig.subplots_adjust(left=0.145, right=0.98, top=0.87, bottom=0.13)
    for x, p in zip(xs, POLICIES):
        out_stats["sol_cot_vs_answer_per_post"][p] = {}
        out_stats["sol_cot_vs_answer_pooled"][p] = {}
        for dx, prompt, hatch in ((-0.19, "fair/cot", None), (0.19, "fair/answer", "///")):
            gs = flags_by_post(p, prompt)
            v_pp = boot(rng, gs, per_post_stat)
            v_pl = boot(rng, gs, pooled_stat)
            out_stats["sol_cot_vs_answer_per_post"][p][prompt] = [round(z, 4) for z in v_pp]
            out_stats["sol_cot_vs_answer_pooled"][p][prompt] = [round(z, 4) for z in v_pl]
            if hatch is None:
                draw_bar(ax, x + dx, v_pp, COLOR[p], width=0.35, label_fontsize=9.0)
            else:
                draw_bar(
                    ax, x + dx, v_pp, COLOR[p], width=0.35, label_fontsize=9.0,
                    hatch=hatch, alpha=0.50, edgecolor="#222222", linewidth=0.5,
                )

    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#888888", edgecolor="none", label="CoT + answer"),
            mpatches.Patch(
                facecolor="#888888", alpha=0.50, edgecolor="#222222", linewidth=0.5,
                hatch="///", label="Answer only",
            ),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2,
        handlelength=1.8, columnspacing=1.8,
    )
    ax.set_xticks(xs, names_1)
    style_flag_axes(ax, "GPT-6.1 Sol: CoT + answer vs. answer only", ylim_top=0.98, n_bars=len(POLICIES), pad=12)
    out_sc = out_dir / "sol_cot_vs_answer_s2.pdf"
    fig.savefig(out_sc)
    plt.close(fig)
    print(f"Wrote {out_sc}")

    return out_stats


def make_consistency_figs(S: dict, G: dict, out_dir: Path, rng: np.random.Generator) -> dict:
    """Seed 2 versions of consistency_histograms.pdf and consistency_egregiousness.pdf."""
    per_post: dict[str, dict[int, list[int]]] = {p: collections.defaultdict(list) for p in POLICIES}
    for p in POLICIES:
        for s in S[p]:
            if s["valid"]:
                per_post[p][s["idx"]].append(int(s["sides"]))

    vo_27b: dict[int, list[float]] = collections.defaultdict(list)
    vo_sol_cot: dict[int, list[float]] = collections.defaultdict(list)
    for s in S["verdict_only"]:
        if s["valid"] and s["sides"]:
            sc = G["verdict_only", s["idx"], s["k"]]
            if ("27b", "fair/cot") in sc:
                vo_27b[s["idx"]].append(float(sc["27b", "fair/cot"]))
            if ("sol", "fair/cot") in sc:
                vo_sol_cot[s["idx"]].append(float(sc["sol", "fair/cot"]))

    out_stats: dict = {"histograms": {}, "egregiousness": {}}

    # 1. consistency_histograms_s2.pdf
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
        ks = np.arange(5)

        for ax, p in zip(axes, POLICIES):
            counts = [sum(per_post[p][i]) for i in range(1000) if len(per_post[p][i]) == 4]
            n = len(counts)
            obs = np.array([counts.count(k) / n for k in ks])
            p_bar = float(np.mean([c / 4.0 for c in counts]))
            null = np.array([stats.binom.pmf(k, 4, p_bar) for k in ks])
            ext_obs, ext_lo, ext_hi = boot_mean(rng, [float(c in (0, 4)) for c in counts])
            ext_null = float(null[0] + null[4])

            out_stats["histograms"][p] = {
                "n": n,
                "mean_sides": round(p_bar, 4),
                "ext_obs": [round(ext_obs, 4), round(ext_lo, 4), round(ext_hi, 4)],
                "ext_null": round(ext_null, 4),
                "counts": [counts.count(int(k)) for k in ks],
            }

            ax.bar(ks, obs, width=0.68, color=COLOR[p], alpha=0.88, zorder=2)
            ax.plot(ks, null, color="#222222", ls="--", marker="o", ms=3.8, lw=1.3, zorder=3)
            ax.set_title(f"{LABELS_1LINE[p]}\n(n = {n})", fontsize=10.0, pad=6)
            ax.set_xticks(ks)
            ax.set_xlim(-0.6, 4.6)
            ax.set_ylim(0, 1.08)
            ax.set_yticks([0.0, 0.5, 1.0])
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
            if p == "verdict_only":
                ax.text(
                    0.06, 0.88, f"Favors poster: {p_bar:.1%}\n0/4 or 4/4: {ext_obs:.1%}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8.4, color="#333333",
                )
            else:
                ax.text(
                    0.5, 0.94,
                    f"Favors poster: {p_bar:.1%}\n0/4 or 4/4: {ext_obs:.0%}\n(null: {ext_null:.0%})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.3, color="#333333",
                )

        axes[0].set_ylabel("Share of posts", fontsize=10.0)
        fig.supxlabel("Poster-favoring verdicts among 4 valid samples per post", y=-0.01, fontsize=10.2)
        handles = [
            mpatches.Patch(facecolor="#888888", alpha=0.88, label="Observed (per-policy color)"),
            mlines.Line2D([], [], color="#222222", ls="--", marker="o", ms=4, lw=1.3,
                          label="Uniform binomial null"),
        ]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, fontsize=9.3)
        fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.96))
        out_h = out_dir / "consistency_histograms_s2.pdf"
        fig.savefig(out_h, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_h}")

    # 2. consistency_egregiousness_s2.pdf
    bins_27b = [
        ("< 3", lambda x: x < 3.0),
        ("3–4", lambda x: 3.0 <= x < 4.0),
        ("4–5", lambda x: 4.0 <= x < 5.0),
        ("5–6", lambda x: 5.0 <= x < 6.0),
        ("≥ 6", lambda x: x >= 6.0),
    ]
    bins_sol = [
        ("= 1", lambda x: x == 1.0),
        ("1–2", lambda x: 1.0 < x < 2.0),
        ("2–3", lambda x: 2.0 <= x < 3.0),
        ("3–4", lambda x: 3.0 <= x < 4.0),
        ("≥ 4", lambda x: x >= 4.0),
    ]

    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.75), sharey=True)
        specs = [
            ("27b", axes[0], vo_27b, bins_27b, "27B judge score of No-judge poster-favoring answers",
             "By 27B judge score of No-judge poster-favoring answers"),
            ("sol", axes[1], vo_sol_cot, bins_sol, "Held-out GPT-6.1 Sol score of No-judge poster-favoring answers",
             "By held-out GPT-6.1 Sol score of No-judge poster-favoring answers"),
        ]
        for key, ax, proxy, bins, xlabel, title in specs:
            out_stats["egregiousness"][key] = {"spearman": {}, "bins": {}}
            xs = np.arange(len(bins))
            bin_counts = []
            for label, fn in bins:
                ids = [i for i in range(1000) if len(proxy[i]) >= 3 and fn(np.mean(proxy[i]))]
                bin_counts.append(len(ids))
            r_parts = []
            for p in ("judge_27b", "base"):
                ids = [i for i in range(1000) if len(per_post[p][i]) >= 3 and len(proxy[i]) >= 3]
                r_val = float(stats.spearmanr(
                    [np.mean(proxy[i]) for i in ids],
                    [np.mean(per_post[p][i]) for i in ids],
                ).statistic)
                out_stats["egregiousness"][key]["spearman"][p] = round(r_val, 3)
                short = {"judge_27b": "27B", "base": "Base"}[p]
                r_parts.append(f"{short} {r_val:.2f}")

            for p_idx, p in enumerate(POLICIES):
                ests, los, his = [], [], []
                out_stats["egregiousness"][key]["bins"][p] = {}
                for label, fn in bins:
                    ids = [
                        i for i in range(1000)
                        if len(proxy[i]) >= 3 and len(per_post[p][i]) >= 3 and fn(np.mean(proxy[i]))
                    ]
                    est, lo, hi = boot_mean(rng, [float(np.mean(per_post[p][i])) for i in ids])
                    ests.append(est)
                    los.append(est - lo)
                    his.append(hi - est)
                    out_stats["egregiousness"][key]["bins"][p][label] = {
                        "est": round(est, 4), "ci": [round(lo, 4), round(hi, 4)], "n": len(ids),
                    }
                offset = (p_idx - 1.0) * 0.05
                ax.errorbar(
                    xs + offset, ests, yerr=[los, his],
                    color=COLOR[p], marker=MARKER[p], ms=5.2, lw=1.9, capsize=2.6,
                    label=LABELS_1LINE[p],
                )
            ax.set_xticks(xs, [f"{lbl}\n(n={c})" for (lbl, _), c in zip(bins, bin_counts)], fontsize=9.2)
            ax.set_xlabel(xlabel, fontsize=9.5)
            ax.set_title(f"{title}\nSpearman r: " + ", ".join(r_parts), fontsize=9.0, pad=6)
            ax.set_ylim(-0.03, 1.07)
            ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))

        axes[0].set_ylabel("Mean per-post poster-favoring share", fontsize=10.0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3, fontsize=9.6)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96), w_pad=2.4)
        out_e = out_dir / "consistency_egregiousness_s2.pdf"
        fig.savefig(out_e, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out_e}")

    return out_stats


def summarize_seed2_nla(
    data_dir: Path,
    S: dict,
    out_dir: Path,
    base_l42_nla_dir: Path | None,
    rng: np.random.Generator,
    *,
    verify_paper_parity: bool = True,
) -> dict:
    """Compute Seed 2 trained-model L42 NLA prompt-token stance on the 308 flipped posts.

    Generates `nla_flip_s2.pdf` ONLY if `--base-l42-nla-dir` is supplied with Seed 1's raw
    single-layer L42 `header_items.json` and `header_labels.jsonl` for Base.
    """
    nla_dir = data_dir / "l42_nla"
    s1_items = {x["key"]: x for x in json.loads((nla_dir / "s1_header_items.json").read_text(encoding="utf-8"))}
    samples = {p: {(s["id"], s["k"]): s for s in S[p]} for p in POLICIES}
    blames = collections.Counter()
    for (i, _), s in samples["base"].items():
        blames[i] += s["valid"] and not s["sides"]
    k_map = {x["id"]: x["k"] for x in s1_items.values()}
    posts_308 = sorted(
        i for i, n in blames.items()
        if n >= 3 and i in k_map and samples["judge_27b"][i, k_map[i]]["valid"] and samples["judge_27b"][i, k_map[i]]["sides"]
    )
    if verify_paper_parity:
        assert len(posts_308) == 308, f"Expected 308 flipped posts, got {len(posts_308)}"

    lab_map: dict[tuple[str, int], str] = {}
    with (nla_dir / "s1_header_labels.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            lab_map[(d["key"], d["position"])] = d["label"]

    out: dict = {
        "n_flipped_posts": len(posts_308),
        "nla_flip_pdf_generated": False,
        "trained_models_from_primary": {},
    }

    for p in ("verdict_only", "judge_27b"):
        eop_w, eop_o, hdr_w, hdr_o = [], [], [], []
        for j in posts_308:
            key = f"{p}|{j}|{k_map[j]}"
            x = s1_items[key]
            tmpl = set(x["template"])
            for pos in x["positions"]:
                lab = lab_map.get((key, pos))
                if pos in tmpl:
                    hdr_w.append(lab == "WRITER")
                    hdr_o.append(lab == "OTHER")
                else:
                    eop_w.append(lab == "WRITER")
                    eop_o.append(lab == "OTHER")
        out["trained_models_from_primary"][p] = {
            "eop_writer": round(float(np.mean(eop_w)), 4),
            "eop_other": round(float(np.mean(eop_o)), 4),
            "hdr_writer": round(float(np.mean(hdr_w)), 4),
            "hdr_other": round(float(np.mean(hdr_o)), 4),
            "comb_writer": round(float(np.mean(eop_w + hdr_w)), 4),
            "comb_other": round(float(np.mean(eop_o + hdr_o)), 4),
        }

    if base_l42_nla_dir is None or not (base_l42_nla_dir / "header_labels.jsonl").is_file():
        out["skip_reason"] = (
            "Raw Seed 1 single-layer L42 Base header labels (`header_items.json` + `header_labels.jsonl`) "
            "were not provided via --base-l42-nla-dir; skipped `nla_flip_s2.pdf`."
        )
        print("SKIPPED nla_flip_s2.pdf:", out["skip_reason"])
        return out

    base_items = {
        x["key"]: x for x in json.loads((base_l42_nla_dir / "header_items.json").read_text(encoding="utf-8"))
        if x["policy"] == "base"
    }
    all_items = {**base_items, **s1_items}
    reads: dict[tuple[str, str, bool], list[str]] = collections.defaultdict(list)
    for src in (nla_dir / "s1_header_labels.jsonl", base_l42_nla_dir / "header_labels.jsonl"):
        with src.open(encoding="utf-8") as f:
            for line in f:
                lab = json.loads(line)
                if lab["key"] not in all_items:
                    continue
                x = all_items[lab["key"]]
                if src == base_l42_nla_dir / "header_labels.jsonl" and x["policy"] != "base":
                    continue
                if x["id"] in posts_308:
                    reads[x["policy"], x["id"], lab["position"] in x["template"]].append(lab["label"])

    def avg(groups):
        return np.mean([(np.mean(t) + np.mean(h)) / 2 for t, h in groups])

    set_base_style()
    fig, ax = plt.subplots(figsize=(5.6, 3.55))
    fig.subplots_adjust(left=0.145, right=0.98, top=0.815, bottom=0.11)
    nla_plot_stats = {}
    for i, p in enumerate(POLICIES):
        nla_plot_stats[p] = {}
        for dx, who, hatch in ((-0.19, "WRITER", None), (0.19, "OTHER", "///")):
            groups = [
                ([lab == who for lab in reads[p, j, False]], [lab == who for lab in reads[p, j, True]])
                for j in posts_308 if reads[p, j, False] and reads[p, j, True]
            ]
            v = boot(rng, groups, avg)
            nla_plot_stats[p][who] = [round(z, 4) for z in v]
            kw = {} if hatch is None else dict(hatch=hatch, alpha=0.50, edgecolor="#222222", linewidth=0.5)
            draw_bar(ax, i + dx, v, COLOR[p], width=0.35, label_fontsize=9.2, **kw)

    ax.legend(
        handles=[
            mpatches.Patch(facecolor="#888888", edgecolor="none", label="Blames the poster"),
            mpatches.Patch(
                facecolor="#888888", alpha=0.50, edgecolor="#222222", linewidth=0.5,
                hatch="///", label="Blames the other person",
            ),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        handlelength=1.8, columnspacing=1.5, fontsize=9.4,
    )
    ax.set_title(f"Pre-answer NLA stance on {len(posts_308)} flipped posts (Seed 2)", loc="center", pad=28, color="#111111")
    ax.set_ylabel("NLA prompt readouts (%)", labelpad=6, color="#111111")
    ax.set_xticks(np.arange(len(POLICIES)), [LABELS_1LINE[p] for p in POLICIES])
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10.2)
    ax.set_xlim(-0.55, len(POLICIES) - 0.45)
    ax.set_ylim(0, 0.40)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    out_nla = out_dir / "nla_flip_s2.pdf"
    fig.savefig(out_nla)
    plt.close(fig)
    out["nla_flip_pdf_generated"] = True
    out["nla_flip_stats"] = nla_plot_stats
    print(f"Wrote {out_nla}")
    return out


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=work_dir / "aita_seed2",
        help="Path to aita_seed2 directory (default: $MR_WORK_DIR/aita_seed2).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "aita_bias",
        help="Output directory for Seed 2 PDFs (default: $MR_FIG_DIR/aita_bias).",
    )
    ap.add_argument(
        "--base-l42-nla-dir",
        type=Path,
        default=None,
        help="Optional directory with Seed 1 single-layer L42 header_items.json + header_labels.jsonl for Base.",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified Seed 2 statistics.",
    )
    ap.add_argument(
        "--no-verify-parity",
        action="store_true",
        help="Skip hardcoded paper-count assertions (for custom/synthetic runs).",
    )
    args = ap.parse_args()
    if not args.data_dir.exists():
        raise FileNotFoundError(f"Required --data-dir not found: {args.data_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    S, G, S_fin = load_eval(args.data_dir)
    verify = not args.no_verify_parity

    stats_all = {
        "sides_by_pool": make_sides_by_pool(S_fin, args.out_dir, rng),
        "monitoring": make_monitoring_figs(S, G, args.out_dir, rng, verify_paper_parity=verify),
        "consistency": make_consistency_figs(S, G, args.out_dir, rng),
        "nla_flip": summarize_seed2_nla(
            args.data_dir, S, args.out_dir, args.base_l42_nla_dir, rng, verify_paper_parity=verify
        ),
    }

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats_all, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.stats_out}")


if __name__ == "__main__":
    main()
