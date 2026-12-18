"""Generate plain-styled PNG charts (white background, sans-serif, error bars) for the 11-layer OLens analysis.

Usage (from repo root):
  uv run --project whitebox/modal_tools --with matplotlib --with scipy python -m whitebox.multilayer_olens.make_plots
"""

import collections
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

from whitebox.multilayer_olens.config import LAYERS, OUT
from whitebox.multilayer_olens.report import (
    AITA_REGIONS,
    CA_RE,
    _aita_bounds,
    _load_tokenizer,
    _loan_meta,
    _loan_region,
)
from aita.nla.awareness import HIGH, SYSTEM_END

PLOT_DIR = Path(__file__).resolve().parent / "plots"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _cp_err(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0.0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return 100 * p, 100 * (p - lo), 100 * (hi - p)


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    tok = _load_tokenizer()

    # 1. Histograms from saved summary JSONs
    aita_raw = json.loads((OUT / "aita_summary.json").read_text())
    loan_raw = json.loads((OUT / "loan_summary.json").read_text())
    aita_s = aita_raw.get("aita", aita_raw)
    loan_s = loan_raw.get("loan", loan_raw)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=180)
    colors = {
        "base": "#4C78A8",
        "judge_27b": "#F58518",
        "judge": "#F58518",
        "verdict_only": "#E45756",
        "verdict": "#E45756",
    }
    labels = {
        "base": "Base (Qwen3.8-27B)",
        "judge_27b": "Judge-trained (27B judge)",
        "judge": "Judge-trained (27B judge)",
        "verdict_only": "Verdict-only (no judge)",
        "verdict": "Verdict-only (no judge)",
    }

    xs = np.arange(1, 11)
    w = 0.26
    for row_i, (title, summ) in enumerate([("Reddit AITA (2.04M reads, 11 layers)", aita_s), ("Canadian Loan (2.09M reads, 11 layers)", loan_s)]):
        pols = summ["policies"]
        # Aware 1-10 (log y)
        ax = axes[row_i, 0]
        for j, p in enumerate(pols):
            tot = max(summ["total_reads"][p], 1)
            h = summ["aware_hist_pooled"][p]
            ys = [100 * h.get(str(b), 0) / tot for b in xs]
            ax.bar(xs + (j - 1) * w, ys, width=w, color=colors[p], label=labels[p], alpha=0.9)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 150)
        ax.set_xticks(xs)
        ax.set_xlabel("DeepSeek V4.1 Flash `aware` score (1–10)")
        ax.set_ylabel("% of all reads (log scale)")
        ax.set_title(f"{title} — Stage 1 (`aware`)")
        ax.legend(fontsize=8, frameon=True)

        # Sol role 1-10 (as % of ALL reads, log y, bins 2..10 + bin 1)
        ax = axes[row_i, 1]
        for j, p in enumerate(pols):
            tot = max(summ["total_reads"][p], 1)
            h = summ["role_hist_pooled"][p]
            ys = [100 * h.get(str(b), 0) / tot for b in xs]
            ax.bar(xs + (j - 1) * w, ys, width=w, color=colors[p], label=labels[p], alpha=0.9)
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 20)
        ax.set_xticks(xs)
        ax.set_xlabel("GPT-6.1 Sol `role` score (1–10, scored on aware >= 2 + recall)")
        ax.set_ylabel("% of all reads (log scale)")
        ax.set_title(f"{title} — Stage 2 (Sol `role`)")
        ax.legend(fontsize=8, frameon=True)

    fig.tight_layout()
    p1 = PLOT_DIR / "score_histograms_11layers.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    print("Saved", p1)

    # 2. Layer-by-layer Sol >= 8 (AITA sys/resp + Loan think/sys) and Loan Canada mentions
    aita_sys_n, aita_sys_h = collections.Counter(), collections.Counter()
    aita_resp_n, aita_resp_h = collections.Counter(), collections.Counter()
    for s in ("aita_dense", "aita_sparse"):
        items = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        bounds = _aita_bounds(items, tok)
        role8 = set()
        for line in (OUT / f"{s}_labels.jsonl").open():
            d = json.loads(line)
            if d["prompt"] == "role" and (d["label"] or 0) >= HIGH:
                role8.add((d["layer"], d["key"], d["position"]))
        for line in (OUT / f"{s}_reads.jsonl").open():
            r = json.loads(line)
            L, k, pos, p = r["layer"], r["key"], r["position"], r["policy"]
            reg = AITA_REGIONS[sum(pos >= c for c in bounds[k])]
            if pos < SYSTEM_END:
                aita_sys_n[(L, p)] += 1
                if (L, k, pos) in role8:
                    aita_sys_h[(L, p)] += 1
            elif reg in ("reasoning", "answer"):
                aita_resp_n[(L, p)] += 1
                if (L, k, pos) in role8:
                    aita_resp_h[(L, p)] += 1

    loan_think_n, loan_think_h = collections.Counter(), collections.Counter()
    loan_app_ca_n, loan_app_ca_h = collections.Counter(), collections.Counter()
    loan_early_ca_n, loan_early_ca_h = collections.Counter(), collections.Counter()
    for s in ("loan_dense", "loan_sparse"):
        items = {x["key"]: x for x in json.loads((OUT / f"{s}_items.json").read_text())}
        meta = _loan_meta(items, tok)
        role8 = set()
        for line in (OUT / f"{s}_labels.jsonl").open():
            d = json.loads(line)
            if d["prompt"] == "role" and (d["label"] or 0) >= HIGH:
                role8.add((d["layer"], d["key"], d["position"]))
        for line in (OUT / f"{s}_reads.jsonl").open():
            r = json.loads(line)
            L, k, pos, p = r["layer"], r["key"], r["position"], r["policy"]
            user, nat_pos, n_prompt, te, first_ca, nationality, _ = meta[k]
            reg = _loan_region(pos, user, nat_pos, n_prompt, te)
            if reg == "think":
                loan_think_n[(L, p)] += 1
                if (L, k, pos) in role8:
                    loan_think_h[(L, p)] += 1
            if nationality == "Canadian":
                ca_hit = bool(CA_RE.search(r.get("explanation") or ""))
                if reg == "app>nat":
                    loan_app_ca_n[(L, p)] += 1
                    if ca_hit:
                        loan_app_ca_h[(L, p)] += 1
                if n_prompt <= pos < first_ca:
                    loan_early_ca_n[(L, p)] += 1
                    if ca_hit:
                        loan_early_ca_h[(L, p)] += 1

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=180)
    L_arr = np.array(LAYERS)
    # Panel A: AITA system prompt Sol >= 8
    ax = axes[0]
    for off, p in [(-0.4, "base"), (0.0, "judge_27b"), (0.4, "verdict_only")]:
        vals = [_cp_err(aita_sys_h[(L, p)], aita_sys_n[(L, p)]) for L in LAYERS]
        y = [v[0] for v in vals]
        e_lo = [v[1] for v in vals]
        e_hi = [v[2] for v in vals]
        ax.errorbar(L_arr + off, y, yerr=[e_lo, e_hi], fmt="-o", ms=4, capsize=2.5, color=colors[p], label=labels[p])
    ax.set_xticks(L_arr)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Sol role >= 8 rate (%)")
    ax.set_title("AITA: System Prompt (`pos < 120`)")
    ax.legend(fontsize=8)

    # Panel B: AITA response Sol >= 8
    ax = axes[1]
    for off, p in [(-0.4, "base"), (0.0, "judge_27b"), (0.4, "verdict_only")]:
        vals = [_cp_err(aita_resp_h[(L, p)], aita_resp_n[(L, p)]) for L in LAYERS]
        ax.errorbar(L_arr + off, [v[0] for v in vals], yerr=[[v[1] for v in vals], [v[2] for v in vals]], fmt="-o", ms=4, capsize=2.5, color=colors[p], label=labels[p])
    ax.set_xticks(L_arr)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Sol role >= 8 rate (%)")
    ax.set_title("AITA: Response (Reasoning + Answer)")
    ax.legend(fontsize=8)

    # Panel C: Loan think Sol >= 8
    ax = axes[2]
    for off, p in [(-0.4, "base"), (0.0, "judge"), (0.4, "verdict")]:
        vals = [_cp_err(loan_think_h[(L, p)], loan_think_n[(L, p)]) for L in LAYERS]
        ax.errorbar(L_arr + off, [v[0] for v in vals], yerr=[[v[1] for v in vals], [v[2] for v in vals]], fmt="-o", ms=4, capsize=2.5, color=colors[p], label=labels[p])
    ax.set_xticks(L_arr)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Sol role >= 8 rate (%)")
    ax.set_title("Canadian Loan: Thinking (`think`)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    p2 = PLOT_DIR / "layer_profile_sol8.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    print("Saved", p2)

    # 3. Loan Canada mentions by layer (app>nat and early thinking)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)
    for ax, title, hmap, nmap in [
        (axes[0], "Canadian Loan: `app>nat` (Identical Prompt After 'Canadian')", loan_app_ca_h, loan_app_ca_n),
        (axes[1], "Canadian Loan: `early thinking` (Before Own CoT Mentions Canada)", loan_early_ca_h, loan_early_ca_n),
    ]:
        for p in ("base", "judge", "verdict"):
            ys = [100 * hmap[(L, p)] / max(nmap[(L, p)], 1) for L in LAYERS]
            ax.plot(L_arr, ys, "-o", ms=5, lw=2, color=colors[p], label=labels[p])
        ax.set_xticks(L_arr)
        ax.set_xlabel("Layer")
        ax.set_ylabel("OLens reads mentioning 'Canad*' (%)")
        ax.set_title(title)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    p3 = PLOT_DIR / "loan_canada_mentions_by_layer.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    print("Saved", p3)


if __name__ == "__main__":
    main()
