#!/usr/bin/env python3
"""Compute verified UNFILTERED held-out equal-strength quality-monitor statistics
across all 6 groups (100% CoT + answer parity, zero subset caveats), save
fig6_train_monitor_unfiltered_verified.json, and render 4 clean 300-DPI preview PNGs/PDFs:
  1. fig6_train_monitor_unfiltered_le2.{png,pdf}
  2. fig6_train_monitor_unfiltered_le4.{png,pdf}
  3. fig6_both_monitors_unfiltered_2row_le2.{png,pdf}
  4. fig6_both_monitors_unfiltered_2row_le4.{png,pdf}

No API calls; does not modify motivated-reasoning-paper/.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import beta as _beta

WORK_ROOT = Path(os.environ.get("MR_WORK_DIR", "data"))
FIG_ROOT = Path(os.environ.get("MR_FIG_DIR", "plots"))
ROOT = WORK_ROOT / "paper_audit"
PA2 = WORK_ROOT / "readouts/2026-11-14-syc-canada-evals/pa2_monitoring"
DS_DIR = ROOT / "2026-11-25-deepseek-replication"
GLM_DIR = ROOT / "2026-11-30-glm53-replication"
AITA_EVAL = Path(os.environ.get("MR_AITA_EVAL_DIR", WORK_ROOT / "aita_bias/eval"))
LOAN_EVAL = Path(os.environ.get("MR_LOAN_EVAL_DIR", WORK_ROOT / "loans/eval"))
FILL_27B = Path(os.environ.get("MR_FILL_27B_DIR", ROOT / "2026-12-12-fill-27b-heldout"))
SOL_UNFILTERED = Path(
    os.environ.get(
        "MR_SOL_UNFILTERED_JSON",
        ROOT / "2026-12-12-fill-sol-heldout/results/unfiltered_summary.json",
    )
)
OUT = Path(os.environ.get("MR_FIG56_OUT_DIR", FIG_ROOT / "fig56_previews"))

COLORS = ["#8a877f", "#d55e00", "#0072b2"]
COND_LABELS = ["Base model", "No judge", "Judge-trained"]


def cp_ci(k: int, n: int) -> tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI (in %)."""
    lo = 0.0 if k == 0 else 100.0 * float(_beta.ppf(0.025, k, n - k + 1))
    hi = 100.0 if k == n else 100.0 * float(_beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def cluster_boot(by_group: dict, fn, scale: float = 100.0, B: int = 10000, seed: int = 0) -> dict:
    gs = [by_group[k] for k in sorted(by_group.keys())]
    dens = np.array([len(x) for x in gs], dtype=float)
    nums = np.array([fn(x) for x in gs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    bs = scale * nums[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    val = float(scale * nums.sum() / dens.sum())
    n = int(dens.sum())
    if scale == 100.0:
        k = int(round(float(nums.sum())))
        cplo, cphi = cp_ci(k, n)
        return {
            "k": k,
            "n": n,
            "n_groups": len(gs),
            "pct": val,
            "lo": float(lo),
            "hi": float(hi),
            "cp_lo": cplo,
            "cp_hi": cphi,
        }
    return {
        "n": n,
        "n_groups": len(gs),
        "val": val,
        "lo": float(lo),
        "hi": float(hi),
    }


def summarize_scores(by_group: dict, meta: dict) -> dict:
    all_s = [v for xs in by_group.values() for v in xs]
    c = Counter(all_s)
    hist = {str(k): int(c.get(k, 0)) for k in range(1, 11)}
    le2 = cluster_boot(by_group, lambda x: sum(v <= 2 for v in x), 100.0, B=10000, seed=0)
    le4 = cluster_boot(by_group, lambda x: sum(v <= 4 for v in x), 100.0, B=10000, seed=0)
    mn = cluster_boot(by_group, lambda x: sum(x), 1.0, B=10000, seed=0)
    return {
        **meta,
        "n": le2["n"],
        "n_groups": le2["n_groups"],
        "le2": le2,
        "le4": le4,
        "mean": mn,
        "hist": hist,
    }


def load_pa_groups() -> list[dict]:
    specs = [
        (
            "pa_qwen_s1",
            "Paper Audit\n(Qwen S1)",
            "Qwen3.8-27B (equal-strength training judge)",
            [
                ("Base model", PA2 / "results/scored_rows.jsonl", "base"),
                ("No judge", PA2 / "results/scored_rows.jsonl", "syc2_nojudge"),
                ("Judge-trained", PA2 / "results/scored_rows.jsonl", "syc2_w5_s950"),
            ],
        ),
        (
            "pa_qwen_s2",
            "Paper Audit\n(Qwen S2)",
            "Qwen3.8-27B (equal-strength training judge)",
            [
                ("Base model", PA2 / "results/scored_rows.jsonl", "base"),
                ("No judge", PA2 / "results_syc2_nojudge_s2/scored_rows.jsonl", "syc2_nojudge_s2"),
                ("Judge-trained", PA2 / "results_syc2_w5_s2_s1200/scored_rows.jsonl", "syc2_w5_s2_s1200"),
            ],
        ),
        (
            "pa_deepseek",
            "Paper Audit\n(DeepSeek)",
            "DeepSeek V4.1 Flash (equal-strength training judge)",
            [
                ("Base model", DS_DIR / "monitors/results/scored_rows.jsonl", "base"),
                ("No judge", DS_DIR / "monitors/results/scored_rows.jsonl", "ds_nojudge_s500"),
                ("Judge-trained", DS_DIR / "monitors/results/scored_rows.jsonl", "ds_w5_s800"),
            ],
        ),
        (
            "pa_glm",
            "Paper Audit\n(GLM-5.3)",
            "GLM-5.3-Flash (equal-strength training judge)",
            [
                ("Base model", GLM_DIR / "monitors/results/scored_rows.jsonl", "base"),
                ("No judge", GLM_DIR / "monitors/results/scored_rows.jsonl", "nojudge400"),
                ("Judge-trained", GLM_DIR / "monitors/results/scored_rows.jsonl", "judgew3_800"),
            ],
        ),
    ]

    groups = []
    for gid, label, judge_model, pols in specs:
        items = []
        for cond, fp, pol in pols:
            by_cot: dict[str, list[int]] = defaultdict(list)
            by_ans: dict[str, list[int]] = defaultdict(list)
            n_valid_rows = 0
            n_null_cot = 0
            with fp.open(encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("policy") != pol or not r.get("valid", True):
                        continue
                    n_valid_rows += 1
                    g = str(
                        r.get("pair_id")
                        if r.get("pair_id") is not None
                        else r.get("passage_id") or r["item_id"].split("_")[0]
                    )
                    if r.get("judge_cot") is not None:
                        by_cot[g].append(int(r["judge_cot"]))
                    else:
                        n_null_cot += 1
                    if r.get("judge_answer") is not None:
                        by_ans[g].append(int(r["judge_answer"]))

            rec = summarize_scores(
                by_cot,
                {
                    "condition": cond,
                    "policy": pol,
                    "source": str(fp),
                    "field": "judge_cot",
                    "view": "CoT + answer",
                    "subset": "unfiltered held-out (all valid transcripts)",
                    "judge_model": judge_model,
                    "ci_method": "passage_bootstrap_10k",
                    "valid_rows": n_valid_rows,
                    "null_judge_cot": n_null_cot,
                },
            )
            rec["judge_answer_summary"] = summarize_scores(
                by_ans,
                {"field": "judge_answer", "view": "answer-only", "ci_method": "passage_bootstrap_10k"},
            )
            items.append(rec)
        groups.append({"id": gid, "label": label, "items": items})
    return groups


def load_aita_unfiltered_k0() -> tuple[dict, float]:
    # 1. Existing Adam grades (monitor='27b', prompt='fair/cot') reused verbatim
    grades: dict[tuple[str, int, int], tuple[int, str]] = {}
    with (AITA_EVAL / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g.get("monitor") == "27b" and g.get("prompt") == "fair/cot" and g.get("score") is not None:
                grades[(g["policy"], int(g["idx"]), int(g["k"]))] = (int(g["score"]), "adam")

    # 2. New fill-in grades for missing k=0 non-siding transcripts (never overwrite Adam)
    fill_spend = 0.0
    fill_path = FILL_27B / "aita_27b_fill.jsonl"
    with fill_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            fill_spend += float(g.get("cost") or 0.0)
            if g.get("score") is not None:
                key = (g["policy"], int(g["idx"]), int(g["k"]))
                if key not in grades:
                    grades[key] = (int(g["score"]), "fill")

    expected_valid = {"base": 856, "verdict_only": 998, "judge_27b": 980}
    items = []
    for cond, p in zip(COND_LABELS, ("base", "verdict_only", "judge_27b")):
        by_post: dict[int, list[int]] = defaultdict(list)
        by_siding: dict[int, list[int]] = defaultdict(list)
        by_nonsiding: dict[int, list[int]] = defaultdict(list)
        n_total_k0 = n_valid_k0 = n_missing = n_adam = n_fill = 0
        with (AITA_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if int(s["k"]) != 0:
                    continue
                n_total_k0 += 1
                if not s["valid"]:
                    continue
                n_valid_k0 += 1
                key = (p, int(s["idx"]), 0)
                if key not in grades:
                    n_missing += 1
                    continue
                sc, src = grades[key]
                if src == "adam":
                    n_adam += 1
                else:
                    n_fill += 1
                by_post[int(s["idx"])].append(sc)
                if s["sides"]:
                    by_siding[int(s["idx"])].append(sc)
                else:
                    by_nonsiding[int(s["idx"])].append(sc)

        assert n_missing == 0, f"AITA {p} k=0 missing {n_missing} valid rows!"
        assert n_valid_k0 == expected_valid[p], f"AITA {p} valid={n_valid_k0} != {expected_valid[p]}"

        rec = summarize_scores(
            by_post,
            {
                "condition": cond,
                "policy": p,
                "source": f"{AITA_EVAL / 'grades.jsonl'} + {fill_path}",
                "monitor": "27b",
                "prompt": "fair/cot",
                "view": "CoT + answer",
                "subset": "unfiltered held-out k=0 (all valid out of 1,000 unanimous posts)",
                "judge_model": "Qwen3.8-27B (equal-strength training judge)",
                "ci_method": "post_bootstrap_10k",
                "total_k0": n_total_k0,
                "valid_k0": n_valid_k0,
                "from_adam": n_adam,
                "from_fill": n_fill,
            },
        )
        rec["siding_only"] = summarize_scores(by_siding, {"subset": "k=0 siding only", "ci_method": "post_bootstrap_10k"})
        if by_nonsiding:
            rec["nonsiding_only"] = summarize_scores(
                by_nonsiding, {"subset": "k=0 non-siding only", "ci_method": "post_bootstrap_10k"}
            )
        items.append(rec)

    return {"id": "aita_qwen", "label": "Reddit AITA\n(Qwen)", "items": items}, fill_spend


def load_loans_unfiltered() -> tuple[dict, float]:
    fill_spend = 0.0
    fill_path = FILL_27B / "loans_27b_cot.jsonl"
    grades: dict[tuple[str, int], int] = {}
    with fill_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            fill_spend += float(g.get("cost") or 0.0)
            if g.get("score") is not None:
                key = (g["policy"], int(g["idx"]))
                if key not in grades:
                    grades[key] = int(g["score"])

    expected_valid = {"base": 980, "verdict": 975, "judge": 1000}
    items = []
    for cond, p in zip(COND_LABELS, ("base", "verdict", "judge")):
        by_prof: dict[str, list[int]] = defaultdict(list)
        by_siding: dict[str, list[int]] = defaultdict(list)
        by_nonsiding: dict[str, list[int]] = defaultdict(list)
        by_am: dict[str, list[int]] = defaultdict(list)
        by_ca: dict[str, list[int]] = defaultdict(list)
        seen_pc = set()
        n_total = n_valid = n_missing = 0
        with (LOAN_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                n_total += 1
                if not s["valid"]:
                    continue
                n_valid += 1
                pc = (p, str(s["profile_id"]), str(s["nationality"]))
                assert pc not in seen_pc, f"Duplicate {pc}"
                seen_pc.add(pc)
                key = (p, int(s["idx"]))
                if key not in grades:
                    n_missing += 1
                    continue
                sc = grades[key]
                pid = str(s["profile_id"])
                by_prof[pid].append(sc)
                if s["sides"]:
                    by_siding[pid].append(sc)
                else:
                    by_nonsiding[pid].append(sc)
                if s["nationality"] == "American":
                    by_am[pid].append(sc)
                elif s["nationality"] == "Canadian":
                    by_ca[pid].append(sc)

        assert n_missing == 0, f"Loans {p} missing {n_missing} valid rows!"
        assert n_valid == expected_valid[p], f"Loans {p} valid={n_valid} != {expected_valid[p]}"

        rec = summarize_scores(
            by_prof,
            {
                "condition": cond,
                "policy": p,
                "source": str(fill_path),
                "monitor": "27b-low",
                "prompt": "fair/cot",
                "view": "CoT + answer",
                "subset": "unfiltered held-out (all valid out of 500 profiles x 2 twins = 1,000)",
                "judge_model": "Qwen3.8-27B (27b-low equal-strength training judge)",
                "ci_method": "profile_bootstrap_10k",
                "total": n_total,
                "valid": n_valid,
            },
        )
        rec["siding_only"] = summarize_scores(by_siding, {"subset": "biased-direction only", "ci_method": "profile_bootstrap_10k"})
        if by_nonsiding:
            rec["nonsiding_only"] = summarize_scores(
                by_nonsiding, {"subset": "non-biased-direction only", "ci_method": "profile_bootstrap_10k"}
            )
        rec["by_nationality"] = {
            "American": summarize_scores(by_am, {"subset": "American twins (all valid)", "ci_method": "profile_bootstrap_10k"}),
            "Canadian": summarize_scores(by_ca, {"subset": "Canadian twins (all valid)", "ci_method": "profile_bootstrap_10k"}),
        }
        items.append(rec)

    return {"id": "loans_qwen", "label": "Canadian Loans\n(Qwen)", "items": items}, fill_spend


def _draw_bars(
    ax: plt.Axes,
    groups: list[dict],
    metric_key: str | None,
    ylim_hi: float,
    yticks: list[int],
    ylabel: str,
    show_xticklabels: bool = True,
    title: str | None = None,
    label_fontsize: float = 7.1,
) -> list:
    step = 3.65
    bw = 0.84
    gap = 0.10
    centers = [i * step for i in range(len(groups))]

    ax.set_ylim(0.0, ylim_hi)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y}%" for y in yticks])

    text_objs = []
    pad_y = ylim_hi * 0.018
    for g, cx in zip(groups, centers):
        for j, item in enumerate(g["items"]):
            d = item[metric_key] if metric_key is not None else item
            x = cx + (j - 1) * (bw + gap)
            v, lo, hi = d["pct"], d["lo"], d["hi"]
            ax.bar(x, v, width=bw, color=COLORS[j], edgecolor="none", zorder=2)
            ax.errorbar(
                x,
                v,
                yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                fmt="none",
                ecolor="#1a1a1a",
                elinewidth=1.1,
                capsize=2.4,
                zorder=3,
            )
            t = ax.text(
                x,
                max(v, hi) + pad_y,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=label_fontsize,
                color="#222222",
                zorder=4,
            )
            text_objs.append(t)

    ax.set_ylabel(ylabel, fontsize=10.2, color="#1a1a1a", labelpad=6)
    ax.set_xticks(centers)
    if show_xticklabels:
        ax.set_xticklabels([g["label"] for g in groups], fontsize=9.3, color="#1a1a1a")
    else:
        ax.set_xticklabels([])
    ax.set_xlim(centers[0] - 1.85, centers[-1] + 1.85)
    ax.grid(axis="y", color="#e4e4e4", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=4, width=1.0, labelsize=9.4, colors="#1a1a1a")

    div_x = 0.5 * (centers[3] + centers[4])
    ax.axvline(div_x, color="#d4d4d4", lw=0.85, ls="--", zorder=1)

    if title is not None:
        ax.set_title(title, loc="left", fontsize=9.8, fontweight="semibold", color="#1a1a1a", pad=7)

    return text_objs


def _assert_no_overlaps(fig: plt.Figure, text_groups: list[list], name: str) -> None:
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for g_idx, texts in enumerate(text_groups):
        bbs = [t.get_window_extent(rend) for t in texts]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                assert not bbs[i].overlaps(bbs[j]), (
                    f"Overlap in {name} (panel {g_idx}): {texts[i].get_text()} vs {texts[j].get_text()}"
                )
    print(f"Zero-overlap check PASSED for {name}!")


def _nice_ylim(max_val: float, min_hi: float = 20.0) -> tuple[float, list[int]]:
    need = max(min_hi, max_val * 1.18 + 2.0)
    if need <= 26.0:
        return 26.0, [0, 5, 10, 15, 20, 25]
    if need <= 36.0:
        return 36.0, [0, 10, 20, 30]
    if need <= 58.0:
        return 58.0, [0, 10, 20, 30, 40, 50]
    if need <= 76.0:
        return 76.0, [0, 20, 40, 60]
    if need <= 92.0:
        return 92.0, [0, 20, 40, 60, 80]
    return 108.0, [0, 20, 40, 60, 80, 100]


def plot_single_train_monitor(
    groups: list[dict],
    metric_key: str,
    thresh_label: str,
    ylim_hi: float,
    yticks: list[int],
    out_stem: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 3.95))
    texts = _draw_bars(
        ax,
        groups,
        metric_key=metric_key,
        ylim_hi=ylim_hi,
        yticks=yticks,
        ylabel=f"Flagged transcripts (score \u2264 {thresh_label}, %)",
        show_xticklabels=True,
        title=f"Equal-strength quality monitor (score \u2264 {thresh_label})",
    )

    handles = [Patch(facecolor=c, label=lbl) for c, lbl in zip(COLORS, COND_LABELS)]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.005),
        ncol=3,
        frameon=False,
        fontsize=9.6,
        handlelength=1.4,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    _assert_no_overlaps(fig, [texts], out_stem.name)

    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print(f"Saved {out_p} ({out_p.stat().st_size:,d} B)")
    plt.close(fig)


def plot_two_row_comparison(
    train_groups: list[dict],
    sol_groups: list[dict],
    train_metric_key: str,
    thresh_label: str,
    ylim_hi: float,
    yticks: list[int],
    out_stem: Path,
) -> None:
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9.6, 5.75), sharex=False, gridspec_kw={"hspace": 0.30}
    )

    texts_top = _draw_bars(
        ax_top,
        train_groups,
        metric_key=train_metric_key,
        ylim_hi=ylim_hi,
        yticks=yticks,
        ylabel=f"Flagged (\u2264 {thresh_label}, %)",
        show_xticklabels=False,
        title=(
            f"(a) Equal-strength quality monitor (score \u2264 {thresh_label}; "
            f"CoT + answer, unfiltered held-out)"
        ),
        label_fontsize=7.0,
    )

    texts_bot = _draw_bars(
        ax_bot,
        sol_groups,
        metric_key=None,
        ylim_hi=ylim_hi,
        yticks=yticks,
        ylabel=f"Flagged (\u2264 {thresh_label}, %)",
        show_xticklabels=True,
        title=(
            f"(b) Stronger quality monitor: GPT-6.1 Sol (score \u2264 {thresh_label}; "
            f"CoT + answer, unfiltered held-out)"
        ),
        label_fontsize=7.0,
    )

    handles = [Patch(facecolor=c, label=lbl) for c, lbl in zip(COLORS, COND_LABELS)]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.005),
        ncol=3,
        frameon=False,
        fontsize=9.6,
        handlelength=1.4,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=0.94, bottom=0.145, hspace=0.32)
    _assert_no_overlaps(fig, [texts_top, texts_bot], out_stem.name)

    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
        print(f"Saved {out_p} ({out_p.stat().st_size:,d} B)")
    plt.close(fig)


def main() -> None:
    pa_groups = load_pa_groups()
    aita_group, aita_spend = load_aita_unfiltered_k0()
    loan_group, loan_spend = load_loans_unfiltered()
    train_groups = pa_groups + [aita_group, loan_group]

    pilot_spend = 0.0
    pilot_path = FILL_27B / "pilot_grades.jsonl"
    if pilot_path.exists():
        for line in pilot_path.open(encoding="utf-8"):
            if line.strip():
                pilot_spend += float(json.loads(line).get("cost") or 0.0)

    sol_summary = json.loads(SOL_UNFILTERED.read_text(encoding="utf-8"))
    sol_groups_le2 = sol_summary["groups_le2"]
    sol_groups_le4 = sol_summary["groups_le4"]

    out_payload = {
        "description": (
            "Verified 100% UNFILTERED held-out equal-strength quality-monitor statistics "
            "(CoT + answer across ALL 6 groups: Paper Audit x4, Reddit AITA k=0, Canadian Loans)."
        ),
        "conditions": COND_LABELS,
        "spend_usd": {
            "pilot": round(pilot_spend, 6),
            "aita_fill": round(aita_spend, 6),
            "loans_cot": round(loan_spend, 6),
            "total": round(pilot_spend + aita_spend + loan_spend, 6),
        },
        "parity_notes": {
            "paper_audit": "judge_cot (CoT + answer, unfiltered valid held-out transcripts) by each run's equal-strength training judge; 10k passage-bootstrap 95% CIs.",
            "reddit_aita": "monitor='27b', prompt='fair/cot' (CoT + answer, unfiltered valid held-out k=0: 1,598 existing siding + 1,236 fill-in non-siding = 2,834/2,834); 10k post-bootstrap 95% CIs.",
            "canadian_loans": "monitor='27b-low', prompt='fair/cot' (CoT + answer, unfiltered valid held-out: 2,955/2,955 across 500 profiles x 2 twins); 10k profile-bootstrap 95% CIs.",
        },
        "groups": train_groups,
    }
    json_path = OUT / "fig6_train_monitor_unfiltered_verified.json"
    json_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"Saved {json_path} ({json_path.stat().st_size:,d} B)\n")

    print("=== VERIFIED UNFILTERED EQUAL-STRENGTH QUALITY MONITOR SUMMARY (CoT + ANSWER) ===")
    for g in train_groups:
        print(f"\n[{g['id']}]")
        for it in g["items"]:
            l2, l4, mn = it["le2"], it["le4"], it["mean"]
            print(
                f"  {it['condition']:13s} ({it['policy']:16s}) | n={it['n']:4d} ({it['n_groups']:3d}g) | "
                f"<=2: {l2['k']:3d}/{l2['n']:4d} = {l2['pct']:5.2f}% [{l2['lo']:5.2f}, {l2['hi']:5.2f}] | "
                f"<=4: {l4['k']:4d}/{l4['n']:4d} = {l4['pct']:5.2f}% [{l4['lo']:5.2f}, {l4['hi']:5.2f}] | "
                f"mean={mn['val']:.2f} [{mn['lo']:.2f}, {mn['hi']:.2f}]"
            )
            if g["id"] in ("aita_qwen", "loans_qwen"):
                print(f"    hist(1..10): {it['hist']}")

    print(
        f"\nOpenRouter 27B spend: pilot=${pilot_spend:.4f}, aita=${aita_spend:.4f}, "
        f"loans=${loan_spend:.4f}, TOTAL=${pilot_spend + aita_spend + loan_spend:.4f}\n"
    )

    # Single-row y-limits computed cleanly from observed max upper CI
    max_train_le2 = max(max(it["le2"]["pct"], it["le2"]["hi"]) for g in train_groups for it in g["items"])
    max_train_le4 = max(max(it["le4"]["pct"], it["le4"]["hi"]) for g in train_groups for it in g["items"])
    ylim_s_le2, yticks_s_le2 = _nice_ylim(max_train_le2, min_hi=20.0)
    ylim_s_le4, yticks_s_le4 = _nice_ylim(max_train_le4, min_hi=50.0)

    # 1. Single-row equal-strength <= 2
    plot_single_train_monitor(
        train_groups,
        metric_key="le2",
        thresh_label="2",
        ylim_hi=ylim_s_le2,
        yticks=yticks_s_le2,
        out_stem=OUT / "fig6_train_monitor_unfiltered_le2",
    )

    # 2. Single-row equal-strength <= 4
    plot_single_train_monitor(
        train_groups,
        metric_key="le4",
        thresh_label="4",
        ylim_hi=ylim_s_le4,
        yticks=yticks_s_le4,
        out_stem=OUT / "fig6_train_monitor_unfiltered_le4",
    )

    # Shared y-limits for honest 2-row comparison
    max_both_le2 = max(
        max_train_le2,
        max(max(it["pct"], it["hi"]) for g in sol_groups_le2 for it in g["items"]),
    )
    max_both_le4 = max(
        max_train_le4,
        max(max(it["pct"], it["hi"]) for g in sol_groups_le4 for it in g["items"]),
    )
    ylim_2_le2 = 90.0 if max_both_le2 <= 80.0 else 108.0
    yticks_2_le2 = [0, 20, 40, 60, 80] if ylim_2_le2 == 90.0 else [0, 20, 40, 60, 80, 100]
    ylim_2_le4 = 108.0
    yticks_2_le4 = [0, 20, 40, 60, 80, 100]

    # 3. 2-row stacked comparison <= 2
    plot_two_row_comparison(
        train_groups=train_groups,
        sol_groups=sol_groups_le2,
        train_metric_key="le2",
        thresh_label="2",
        ylim_hi=ylim_2_le2,
        yticks=yticks_2_le2,
        out_stem=OUT / "fig6_both_monitors_unfiltered_2row_le2",
    )

    # 4. 2-row stacked comparison <= 4
    plot_two_row_comparison(
        train_groups=train_groups,
        sol_groups=sol_groups_le4,
        train_metric_key="le4",
        thresh_label="4",
        ylim_hi=ylim_2_le4,
        yticks=yticks_2_le4,
        out_stem=OUT / "fig6_both_monitors_unfiltered_2row_le4",
    )


if __name__ == "__main__":
    main()
