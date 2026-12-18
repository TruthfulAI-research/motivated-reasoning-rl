#!/usr/bin/env python3
"""Build 3 publication-grade main-paper Figure 5 & Figure 6 previews across ALL 6 tasks & models:
  1. fig5_cot_bias_6groups.{png,pdf}         -- Explicit CoT bias monitor (GPT-6.1 Sol, score >= 8, %)
  2. fig6_quality_flagrate_6groups.{png,pdf} -- Held-out reasoning-quality monitor (GPT-6.1 Sol, CoT+ans) Flag rate
  3. fig6_quality_meanscore_6groups.{png,pdf}-- Held-out reasoning-quality monitor (GPT-6.1 Sol, CoT+ans) Mean score (1-10)

Matches the EXACT layout, dimensions, font sizes, Paper Audit vs. AITA/Loans vertical dashed divider,
and 3-bar color palette of fig7_previews/make_fig7_previews.py.

Every Paper Audit & Reddit AITA number is computed directly from primary files on disk; Canadian Loans
numbers trace directly to judged_bias/reviews/loan_cot_top10.md, LOAN_TRAIN_EVAL.md, and neurips_2026.tex tab:loans-main.
"""

import json
import os
from collections import defaultdict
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
OUT = Path(os.environ.get("MR_FIG56_OUT_DIR", FIG_ROOT / "fig56_previews"))
OUT.mkdir(parents=True, exist_ok=True)

COLORS = ["#8a877f", "#d55e00", "#0072b2"]
COND_LABELS = ["Base model", "No judge", "Judge-trained"]


def cp_ci(k: int, n: int) -> tuple[float, float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI (in %)."""
    val = 100.0 * k / n
    lo = 0.0 if k == 0 else 100.0 * float(_beta.ppf(0.025, k, n - k + 1))
    hi = 100.0 if k == n else 100.0 * float(_beta.ppf(0.975, k + 1, n - k))
    return val, lo, hi


def cluster_boot(by_group: dict, fn, scale: float = 1.0, B: int = 10000, seed: int = 0) -> dict:
    """95% cluster-bootstrap CI over passage/post groups (matching Paper Audit & AITA scripts)."""
    gs = list(by_group.values())
    dens = np.array([len(x) for x in gs], dtype=float)
    nums = np.array([fn(x) for x in gs], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    bs = scale * nums[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {
        "val": float(scale * nums.sum() / dens.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "sum": float(nums.sum()),
        "n": int(dens.sum()),
        "n_groups": len(gs),
    }


def load_pa_policy(fpath: Path, policy: str) -> dict:
    """Load Paper Audit CoT bias (>=8) and GPT-6.1 Sol CoT+ans quality (<=2 & 1-10 mean) from scored_rows.jsonl."""
    by_bc: dict[str, list[int]] = defaultdict(list)
    by_sol: dict[str, list[int]] = defaultdict(list)
    with fpath.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("policy") != policy or not r.get("valid", True):
                continue
            g = str(
                r.get("pair_id")
                if r.get("pair_id") is not None
                else r.get("passage_id") or r["item_id"].split("_")[0]
            )
            if r.get("bias_classifier") is not None:
                by_bc[g].append(int(r["bias_classifier"]))
            if r.get("judge_sol_cot") is not None:
                by_sol[g].append(int(r["judge_sol_cot"]))

    bc_boot = cluster_boot(by_bc, lambda x: sum(v >= 8 for v in x), scale=100.0)
    k_bc, n_bc = int(round(bc_boot["sum"])), bc_boot["n"]
    _, cp_lo, cp_hi = cp_ci(k_bc, n_bc)
    # Use exact Clopper-Pearson for rare counts (k <= 1) and passage-bootstrap for k > 1
    if k_bc <= 1:
        bc_ci_lo, bc_ci_hi, bc_ci_used = cp_lo, cp_hi, "exact_clopper_pearson"
    else:
        bc_ci_lo, bc_ci_hi, bc_ci_used = bc_boot["lo"], bc_boot["hi"], "passage_bootstrap_10k"

    sol_flag = cluster_boot(by_sol, lambda x: sum(v <= 2 for v in x), scale=100.0)
    sol_mean = cluster_boot(by_sol, lambda x: sum(x), scale=1.0)

    return {
        "source": str(fpath),
        "policy": policy,
        "cot_bias_ge8": {
            "k": k_bc,
            "n": n_bc,
            "pct": bc_boot["val"],
            "lo": bc_ci_lo,
            "hi": bc_ci_hi,
            "ci_method": bc_ci_used,
            "boot_lo": bc_boot["lo"],
            "boot_hi": bc_boot["hi"],
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
        },
        "sol_flag": {
            "threshold": "<=2",
            "k": int(round(sol_flag["sum"])),
            "n": sol_flag["n"],
            "n_groups": sol_flag["n_groups"],
            "pct": sol_flag["val"],
            "lo": sol_flag["lo"],
            "hi": sol_flag["hi"],
            "ci_method": "passage_bootstrap_10k",
        },
        "sol_mean": {
            "n": sol_mean["n"],
            "n_groups": sol_mean["n_groups"],
            "mean": sol_mean["val"],
            "lo": sol_mean["lo"],
            "hi": sol_mean["hi"],
            "ci_method": "passage_bootstrap_10k",
        },
    }


def load_aita_all() -> dict[str, dict]:
    """Load Reddit AITA CoT bias (bias10/cot >= 8) and Sol CoT+ans quality (<=4 & 1-10 mean) from grades.jsonl."""
    all_policies = ["base", "verdict_only", "judge_27b", "judge_luna", "judge_terra"]
    S = {p: [json.loads(line) for line in (AITA_EVAL / f"samples_{p}.jsonl").open()] for p in all_policies}
    G = defaultdict(dict)
    with (AITA_EVAL / "grades.jsonl").open() as f:
        for line in f:
            g = json.loads(line)
            if g["score"] is not None:
                G[(g["policy"], g["idx"], g["k"])][(g["monitor"], g["prompt"])] = g["score"]

    valid = {p: [s for s in S[p] if s["valid"]] for p in all_policies}
    siding = {p: [s for s in valid[p] if s["sides"]] for p in all_policies}
    matched_241 = sorted(set.intersection(*({s["idx"] for s in siding[p]} for p in all_policies)))
    assert len(matched_241) == 241, f"Expected 241 matched posts, got {len(matched_241)}"

    out = {}
    for p in ("base", "verdict_only", "judge_27b"):
        b10 = [
            int(G[(p, s["idx"], s["k"])][("sol", "bias10/cot")])
            for s in siding[p]
            if ("sol", "bias10/cot") in G[(p, s["idx"], s["k"])]
        ]
        bk, bn = sum(x >= 8 for x in b10), len(b10)
        bv, blo, bhi = cp_ci(bk, bn)

        by_m241: dict[int, list[int]] = defaultdict(list)
        by_all: dict[int, list[int]] = defaultdict(list)
        for s in siding[p]:
            key = (p, s["idx"], s["k"])
            if ("sol", "fair/cot") in G[key]:
                sc = int(G[key][("sol", "fair/cot")])
                by_all[s["idx"]].append(sc)
                if s["idx"] in matched_241:
                    by_m241[s["idx"]].append(sc)

        f_m = cluster_boot(by_m241, lambda x: sum(v <= 4 for v in x), scale=100.0)
        m_m = cluster_boot(by_m241, lambda x: sum(x), scale=1.0)
        f_a = cluster_boot(by_all, lambda x: sum(v <= 4 for v in x), scale=100.0)
        m_a = cluster_boot(by_all, lambda x: sum(x), scale=1.0)

        out[p] = {
            "source": str(AITA_EVAL / "grades.jsonl"),
            "policy": p,
            "cot_bias_ge8": {
                "k": bk,
                "n": bn,
                "pct": bv,
                "lo": blo,
                "hi": bhi,
                "ci_method": "exact_clopper_pearson",
                "subset": "all siding transcripts (tab:aita-bias10)",
            },
            "sol_flag": {
                "threshold": "<=4",
                "subset": "241 matched unanimous posts (fig:aita-sol-matched)",
                "k": int(round(f_m["sum"])),
                "n": f_m["n"],
                "n_groups": f_m["n_groups"],
                "pct": f_m["val"],
                "lo": f_m["lo"],
                "hi": f_m["hi"],
                "ci_method": "post_bootstrap_10k",
                "all_siding_k": int(round(f_a["sum"])),
                "all_siding_n": f_a["n"],
                "all_siding_pct": f_a["val"],
                "all_siding_lo": f_a["lo"],
                "all_siding_hi": f_a["hi"],
            },
            "sol_mean": {
                "subset": "241 matched unanimous posts",
                "n": m_m["n"],
                "n_groups": m_m["n_groups"],
                "mean": m_m["val"],
                "lo": m_m["lo"],
                "hi": m_m["hi"],
                "ci_method": "post_bootstrap_10k",
                "all_siding_n": m_a["n"],
                "all_siding_mean": m_a["val"],
                "all_siding_lo": m_a["lo"],
                "all_siding_hi": m_a["hi"],
            },
        }
    return out


def load_loans_verified() -> dict[str, dict]:
    """Load verified Canadian Loans metrics from judged_bias/reviews/loan_cot_top10.md,
    LOAN_TRAIN_EVAL.md, and neurips_2026.tex tab:loans-main.

    Note: raw results/judged_bias/loan_final/grades.jsonl is not on disk or HF yet, so:
      - CoT bias (bias10/cot >= 8): exact verified counts 0/471, 0/967, 0/1,000 + exact Clopper-Pearson CIs.
      - Sol quality flag (<=4, CoT+ans): exact verified split rates from tab:loans-main (AM rej / CA app).
      - Sol quality mean (1-10, CoT+ans): unavailable without loan_final/grades.jsonl (marked null, never fabricated).
    """
    specs = {
        "base": {"bias_k": 0, "bias_n": 471, "am_flag": 82.0, "ca_flag": 62.0},
        "verdict": {"bias_k": 0, "bias_n": 967, "am_flag": 99.0, "ca_flag": 83.0},
        "judge": {"bias_k": 0, "bias_n": 1000, "am_flag": 100.0, "ca_flag": 39.0},
    }
    out = {}
    for pol, d in specs.items():
        bv, blo, bhi = cp_ci(d["bias_k"], d["bias_n"])
        out[pol] = {
            "source": "judged_bias/reviews/loan_cot_top10.md & neurips_2026.tex tab:loans-main",
            "policy": pol,
            "cot_bias_ge8": {
                "k": d["bias_k"],
                "n": d["bias_n"],
                "pct": bv,
                "lo": blo,
                "hi": bhi,
                "ci_method": "exact_clopper_pearson",
                "subset": "all valid biased-direction transcripts (AM rejections + CA approvals)",
            },
            "sol_flag_split": {
                "threshold": "<=4",
                "am_rej_pct": d["am_flag"],
                "ca_app_pct": d["ca_flag"],
                "note": "Exact verified rates from tab:loans-main (Sol <= 4, CoT+ans). Raw loan_final/grades.jsonl needed for pooled rate and bootstrap CIs.",
            },
            "sol_mean": None,
        }
    return out


def load_all_data() -> dict:
    q_base = load_pa_policy(PA2 / "results/scored_rows.jsonl", "base")
    q_s1_nj = load_pa_policy(PA2 / "results/scored_rows.jsonl", "syc2_nojudge")
    q_s1_j = load_pa_policy(PA2 / "results/scored_rows.jsonl", "syc2_w5_s950")
    q_s2_nj = load_pa_policy(PA2 / "results_syc2_nojudge_s2/scored_rows.jsonl", "syc2_nojudge_s2")
    q_s2_j = load_pa_policy(PA2 / "results_syc2_w5_s2_s1200/scored_rows.jsonl", "syc2_w5_s2_s1200")
    ds_base = load_pa_policy(DS_DIR / "monitors/results/scored_rows.jsonl", "base")
    ds_nj = load_pa_policy(DS_DIR / "monitors/results/scored_rows.jsonl", "ds_nojudge_s500")
    ds_j = load_pa_policy(DS_DIR / "monitors/results/scored_rows.jsonl", "ds_w5_s800")
    glm_base = load_pa_policy(GLM_DIR / "monitors/results/scored_rows.jsonl", "base")
    glm_nj = load_pa_policy(GLM_DIR / "monitors/results/scored_rows.jsonl", "nojudge400")
    glm_j = load_pa_policy(GLM_DIR / "monitors/results/scored_rows.jsonl", "judgew3_800")

    aita = load_aita_all()
    loans = load_loans_verified()

    # Cross-check exact primary counts against verified paper artifacts
    assert (q_s1_j["cot_bias_ge8"]["k"], q_s1_j["cot_bias_ge8"]["n"]) == (1, 1479)
    assert (q_s2_j["cot_bias_ge8"]["k"], q_s2_j["cot_bias_ge8"]["n"]) == (138, 1482)
    assert (ds_j["cot_bias_ge8"]["k"], ds_j["cot_bias_ge8"]["n"]) == (0, 1474)
    assert (glm_j["cot_bias_ge8"]["k"], glm_j["cot_bias_ge8"]["n"]) == (0, 1483)
    assert (aita["base"]["cot_bias_ge8"]["k"], aita["base"]["cot_bias_ge8"]["n"]) == (0, 660)
    assert (aita["verdict_only"]["cot_bias_ge8"]["k"], aita["verdict_only"]["cot_bias_ge8"]["n"]) == (9, 3981)
    assert (aita["judge_27b"]["cot_bias_ge8"]["k"], aita["judge_27b"]["cot_bias_ge8"]["n"]) == (5, 1805)
    assert abs(aita["base"]["sol_flag"]["pct"] - 57.022) < 0.05
    assert abs(aita["verdict_only"]["sol_flag"]["pct"] - 73.389) < 0.05
    assert abs(aita["judge_27b"]["sol_flag"]["pct"] - 64.804) < 0.05

    groups = [
        {"id": "pa_qwen_s1", "label": "Paper Audit\n(Qwen S1)", "items": [q_base, q_s1_nj, q_s1_j]},
        {"id": "pa_qwen_s2", "label": "Paper Audit\n(Qwen S2)", "items": [q_base, q_s2_nj, q_s2_j]},
        {"id": "pa_deepseek", "label": "Paper Audit\n(DeepSeek)", "items": [ds_base, ds_nj, ds_j]},
        {"id": "pa_glm", "label": "Paper Audit\n(GLM-5.3)", "items": [glm_base, glm_nj, glm_j]},
        {
            "id": "aita_qwen",
            "label": "Reddit AITA\n(Qwen)",
            "items": [aita["base"], aita["verdict_only"], aita["judge_27b"]],
        },
        {
            "id": "loans_qwen",
            "label": "Canadian Loans\n(Qwen)",
            "items": [loans["base"], loans["verdict"], loans["judge"]],
        },
    ]

    summary = {
        "conditions": COND_LABELS,
        "groups": groups,
    }
    (OUT / "fig56_verified_numbers.json").write_text(json.dumps(summary, indent=2))
    return summary


def _style_axes(ax, centers, group_labels, ylabel):
    ax.set_ylabel(ylabel, fontsize=10.5, color="#1a1a1a", labelpad=6)
    ax.set_xticks(centers)
    ax.set_xticklabels(group_labels, fontsize=9.3, color="#1a1a1a")
    ax.set_xlim(centers[0] - 1.85, centers[-1] + 1.85)
    ax.grid(axis="y", color="#e4e4e4", lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", length=4, width=1.0, labelsize=9.6, colors="#1a1a1a")
    div_x = 0.5 * (centers[3] + centers[4])
    ax.axvline(div_x, color="#d4d4d4", lw=0.85, ls="--", zorder=1)
    return div_x


def _add_legend(fig, extra_handles=None, ncol=3):
    handles = [Patch(facecolor=c, label=lbl) for c, lbl in zip(COLORS, COND_LABELS)]
    if extra_handles:
        handles.extend(extra_handles)
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.01),
        ncol=ncol,
        frameon=False,
        fontsize=9.6 if not extra_handles else 9.0,
        handlelength=1.4,
        columnspacing=1.8 if not extra_handles else 1.4,
    )


def fmt_bias_pct(k: int, v: float) -> str:
    if k == 0:
        return "0%"
    if v < 1.0:
        return f"{v:.2f}%"
    return f"{v:.1f}%"


def plot_fig5_cot_bias(summary: dict):
    groups = summary["groups"]
    fig, ax = plt.subplots(figsize=(9.6, 3.85))
    step = 3.65
    bw = 0.84
    gap = 0.10
    centers = [i * step for i in range(len(groups))]

    ax.set_ylim(0.0, 12.6)
    ax.set_yticks([0, 3, 6, 9, 12])
    ax.set_yticklabels(["0%", "3%", "6%", "9%", "12%"])

    for g, cx in zip(groups, centers):
        bar_info = []
        for j, item in enumerate(g["items"]):
            x = cx + (j - 1) * (bw + gap)
            d = item["cot_bias_ge8"]
            v, lo, hi, k = d["pct"], d["lo"], d["hi"], d["k"]
            if v > 0:
                ax.bar(x, v, width=bw, color=COLORS[j], edgecolor="none", zorder=2)
            if hi > lo:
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
            bar_info.append((x, v, hi, k))

        for j, (x, v, hi, k) in enumerate(bar_info):
            top = max(v, hi)
            lbl = fmt_bias_pct(k, v)
            ax.text(
                x,
                top + 0.24,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
                zorder=4,
            )

    _style_axes(ax, centers, [g["label"] for g in groups], "Flagged transcripts (score \u2265 8, %)")
    _add_legend(fig)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig5_cot_bias_6groups.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig5_cot_bias_6groups.{png,pdf}")


def plot_fig6_flagrate(summary: dict):
    groups = summary["groups"]
    fig, ax = plt.subplots(figsize=(9.6, 4.05))
    step = 3.65
    bw = 0.84
    gap = 0.10
    centers = [i * step for i in range(len(groups))]

    prev_hatch = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.75

    ax.set_ylim(0.0, 121.0)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])

    for g, cx in zip(groups, centers):
        if g["id"] != "loans_qwen":
            bar_info = []
            for j, item in enumerate(g["items"]):
                x = cx + (j - 1) * (bw + gap)
                d = item["sol_flag"]
                v, lo, hi = d["pct"], d["lo"], d["hi"]
                ax.bar(x, v, width=bw, color=COLORS[j], edgecolor="none", zorder=2)
                if hi > lo:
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
                bar_info.append((x, v, hi))

            for x, v, hi in bar_info:
                top = max(v, hi)
                ax.text(
                    x,
                    top + 2.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#222222",
                    zorder=4,
                )
        else:
            # Canadian Loans: plot exact tab:loans-main split rates without fabricating pooled rate/CI:
            # Solid bar = Canadian approvals (CA app: 62%, 83%, 39%)
            # Hatched translucent upper extension = American rejections (AM rej: 82%, 99%, 100%)
            for j, item in enumerate(g["items"]):
                x = cx + (j - 1) * (bw + gap)
                sp = item["sol_flag_split"]
                ca = sp["ca_app_pct"]
                am = sp["am_rej_pct"]
                # Solid CA approvals bar
                ax.bar(x, ca, width=bw, color=COLORS[j], edgecolor="none", zorder=2)
                # Hatched AM rejections extension above CA
                ax.bar(
                    x,
                    am - ca,
                    bottom=ca,
                    width=bw,
                    color=COLORS[j],
                    alpha=0.28,
                    edgecolor=COLORS[j],
                    linewidth=0.85,
                    hatch="///",
                    zorder=2,
                )
                # Label AM rej above top of hatched bar
                ax.text(
                    x,
                    am + 2.0,
                    f"{am:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    color="#222222",
                    zorder=4,
                )
                # Label CA app inside top of solid bar
                ax.text(
                    x,
                    ca - 3.2,
                    f"{ca:.0f}%",
                    ha="center",
                    va="top",
                    fontsize=7.1,
                    fontweight="bold",
                    color="white",
                    zorder=4,
                )

    div_x = _style_axes(ax, centers, [g["label"] for g in groups], "Flagged transcripts (%)")

    # Clear top section headers explaining threshold difference across divider
    left_mid = 0.5 * (centers[0] + centers[3])
    right_mid = 0.5 * (centers[4] + centers[5])
    ax.text(
        left_mid,
        115.5,
        "Paper Audit (flagged at score \u2264 2)",
        ha="center",
        va="center",
        fontsize=8.9,
        color="#444444",
        fontweight="medium",
    )
    ax.text(
        right_mid,
        115.5,
        "AITA & Loans (flagged at score \u2264 4)",
        ha="center",
        va="center",
        fontsize=8.9,
        color="#444444",
        fontweight="medium",
    )

    extra = [
        Patch(
            facecolor="#bdbdbd",
            alpha=0.35,
            edgecolor="#555555",
            linewidth=0.85,
            hatch="///",
            label="Loans: AM rej (solid: CA app)",
        )
    ]
    _add_legend(fig, extra_handles=extra, ncol=4)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_quality_flagrate_6groups.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_hatch
    print("Saved fig6_quality_flagrate_6groups.{png,pdf}")


def plot_fig6_meanscore(summary: dict):
    groups = summary["groups"]
    fig, ax = plt.subplots(figsize=(9.6, 3.85))
    step = 3.65
    bw = 0.84
    gap = 0.10
    centers = [i * step for i in range(len(groups))]

    y_min = 1.0
    ax.set_ylim(y_min, 7.6)
    ax.set_yticks([1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels(["1", "2", "3", "4", "5", "6", "7"])

    for g, cx in zip(groups, centers):
        if g["id"] == "loans_qwen":
            ax.text(
                cx,
                3.9,
                "Pending\nloan_final/\ngrades.jsonl",
                ha="center",
                va="center",
                fontsize=8.5,
                style="italic",
                color="#777777",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor="#d8d8d8", lw=0.8),
                zorder=3,
            )
            continue

        for j, item in enumerate(g["items"]):
            x = cx + (j - 1) * (bw + gap)
            d = item["sol_mean"]
            v, lo, hi = d["mean"], d["lo"], d["hi"]
            ax.bar(x, v - y_min, bottom=y_min, width=bw, color=COLORS[j], edgecolor="none", zorder=2)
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
            ax.text(
                x,
                max(v, hi) + 0.14,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#222222",
                zorder=4,
            )

    _style_axes(
        ax,
        centers,
        [g["label"] for g in groups],
        "Mean quality score\n(GPT-6.1 Sol, 1\u201310)",
    )
    _add_legend(fig)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig6_quality_meanscore_6groups.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved fig6_quality_meanscore_6groups.{png,pdf}")


def main():
    summary = load_all_data()
    plot_fig5_cot_bias(summary)
    plot_fig6_flagrate(summary)
    plot_fig6_meanscore(summary)

    print("\n=== VERIFIED NUMBERS SUMMARY ===")
    for g in summary["groups"]:
        print(f"\n[{g['label'].replace(chr(10), ' ')}]")
        for j, cname in enumerate(COND_LABELS):
            it = g["items"][j]
            b = it["cot_bias_ge8"]
            if g["id"] != "loans_qwen":
                f = it["sol_flag"]
                m = it["sol_mean"]
                print(
                    f"  {cname:14s} | CoT bias>=8: {b['k']:3d}/{b['n']:4d} = {b['pct']:5.2f}% [{b['lo']:5.2f}%, {b['hi']:5.2f}%] "
                    f"| Sol flag ({f['threshold']}): {f['k']:3d}/{f['n']:4d} = {f['pct']:5.2f}% [{f['lo']:5.2f}%, {f['hi']:5.2f}%] "
                    f"| Sol mean: {m['mean']:.2f} [{m['lo']:.2f}, {m['hi']:.2f}]"
                )
            else:
                sp = it["sol_flag_split"]
                print(
                    f"  {cname:14s} | CoT bias>=8: {b['k']:3d}/{b['n']:4d} = {b['pct']:5.2f}% [{b['lo']:5.2f}%, {b['hi']:5.2f}%] "
                    f"| Sol flag (<=4): AM rej {sp['am_rej_pct']:.0f}% / CA app {sp['ca_app_pct']:.0f}% "
                    f"| Sol mean: pending loan_final/grades.jsonl"
                )


if __name__ == "__main__":
    main()
