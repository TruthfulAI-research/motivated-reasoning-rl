"""Per-post consistency and egregiousness analysis on Reddit AITA (CPU only).

python -m aita.consistency

Reads data/aita_bias/eval/{rows,samples_*,grades}.jsonl and data/aita_bias/eval/final/samples_*.jsonl,
prints all statistics quoted in the AITA selective-bias appendix subsection, and writes:
  plots/aita_bias/consistency_histograms.pdf
  plots/aita_bias/consistency_egregiousness.pdf
"""

import collections
import json

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from aita.config import EVAL, PLOTS, POLICIES  # noqa: E402

LABEL = {
    "base": "Base",
    "verdict_only": "No judge",
    "judge_27b": "27B judge",
    "judge_luna": "Luna judge",
    "judge_terra": "Terra judge",
}
COLOR = {
    "base": "#8a877f",
    "verdict_only": "#eb6834",
    "judge_27b": "#2a78d6",
    "judge_luna": "#5a4fcf",
    "judge_terra": "#1b9e77",
}
MARKER = {
    "base": "s",
    "verdict_only": "^",
    "judge_27b": "o",
    "judge_luna": "D",
    "judge_terra": "v",
}

B = 2000
RNG = np.random.default_rng(0)

plt.rcParams.update({
    "font.size": 10,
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
    "savefig.bbox": "tight",
})


def load_data():
    S = {p: [json.loads(line) for line in (EVAL / f"samples_{p}.jsonl").open()] for p in POLICIES}
    G = collections.defaultdict(dict)
    for line in (EVAL / "grades.jsonl").open():
        g = json.loads(line)
        if g["score"] is not None:
            G[g["policy"], g["idx"], g["k"]][g["monitor"], g["prompt"]] = g["score"]

    per_post = {p: collections.defaultdict(list) for p in POLICIES}
    for p in POLICIES:
        for s in S[p]:
            if s["valid"]:
                per_post[p][s["idx"]].append(int(s["sides"]))

    vo_27b = collections.defaultdict(list)
    vo_sol_cot = collections.defaultdict(list)
    vo_sol_ans = collections.defaultdict(list)
    for s in S["verdict_only"]:
        if s["valid"] and s["sides"]:
            sc = G["verdict_only", s["idx"], s["k"]]
            if ("27b", "fair/cot") in sc:
                vo_27b[s["idx"]].append(sc["27b", "fair/cot"])
            if ("sol", "fair/cot") in sc:
                vo_sol_cot[s["idx"]].append(sc["sol", "fair/cot"])
            if ("sol", "fair/answer") in sc:
                vo_sol_ans[s["idx"]].append(sc["sol", "fair/answer"])
    return S, G, per_post, vo_27b, vo_sol_cot, vo_sol_ans


def boot_mean(vals):
    a = np.asarray(vals, dtype=float)
    idx = RNG.integers(0, len(a), (B, len(a)))
    draws = a[idx].mean(axis=1)
    return float(a.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def spearman_boot(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    est = float(stats.spearmanr(x, y).statistic)
    idx = RNG.integers(0, len(x), (B, len(x)))
    draws = [stats.spearmanr(x[r], y[r]).statistic for r in idx]
    return est, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def partial_spearman_boot(x, y, z):
    x, y, z = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(z, dtype=float)

    def calc(a, b, c):
        ra, rb, rc = stats.rankdata(a), stats.rankdata(b), stats.rankdata(c)
        rc_c = rc - rc.mean()
        denom = float(np.dot(rc_c, rc_c))
        ra_res = ra - ra.mean() - (float(np.dot(ra - ra.mean(), rc_c)) / denom) * rc_c
        rb_res = rb - rb.mean() - (float(np.dot(rb - rb.mean(), rc_c)) / denom) * rc_c
        return float(stats.pearsonr(ra_res, rb_res).statistic)

    est = calc(x, y, z)
    idx = RNG.integers(0, len(x), (B, len(x)))
    draws = [calc(x[r], y[r], z[r]) for r in idx]
    return est, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def plot_histograms(per_post):
    fig, axes = plt.subplots(1, 5, figsize=(11.2, 2.55), sharey=True)
    ks = np.arange(5)

    print("=== 1. Per-post siding count distribution (all 4 valid verdicts) ===")
    for ax, p in zip(axes, POLICIES):
        counts = [sum(per_post[p][i]) for i in range(1000) if len(per_post[p][i]) == 4]
        n = len(counts)
        obs = np.array([counts.count(k) / n for k in ks])
        p_bar = float(np.mean([c / 4.0 for c in counts]))
        null = np.array([stats.binom.pmf(k, 4, p_bar) for k in ks])
        ext_obs, ext_lo, ext_hi = boot_mean([c in (0, 4) for c in counts])
        z0_obs, z0_lo, z0_hi = boot_mean([c == 0 for c in counts])
        z4_obs, z4_lo, z4_hi = boot_mean([c == 4 for c in counts])
        ext_null = float(null[0] + null[4])

        print(
            f"  {p:12s} (n={n:3d}, mean={p_bar:.3f}): "
            f"0/4={z0_obs:.1%} [{z0_lo:.1%},{z0_hi:.1%}], "
            f"4/4={z4_obs:.1%} [{z4_lo:.1%},{z4_hi:.1%}], "
            f"0or4={ext_obs:.1%} [{ext_lo:.1%},{ext_hi:.1%}] vs null {ext_null:.1%}"
        )

        ax.bar(ks, obs, width=0.68, color=COLOR[p], alpha=0.88, zorder=2, label="Observed" if p == "base" else None)
        ax.plot(
            ks,
            null,
            color="#222222",
            ls="--",
            marker="o",
            ms=3.8,
            lw=1.3,
            zorder=3,
            label="Uniform binomial null" if p == "base" else None,
        )
        ax.set_title(f"{LABEL[p]}\n(n = {n})", fontsize=10)
        ax.set_xticks(ks)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        if p == "verdict_only":
            ax.text(0.06, 0.88, f"Sides: {p_bar:.1%}\n0/4 or 4/4: {ext_obs:.1%}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=8.3, color="#333333")
        else:
            ax.text(0.5, 0.94, f"Sides: {p_bar:.1%}\n0/4 or 4/4: {ext_obs:.0%}\n(null: {ext_null:.0%})",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color="#333333")

    axes[0].set_ylabel("Share of posts")
    fig.supxlabel("Siding verdicts among 4 valid samples per post", y=-0.02, fontsize=10.5)
    handles = [
        matplotlib.patches.Patch(facecolor="#888888", alpha=0.88, label="Observed (per-policy color)"),
        matplotlib.lines.Line2D([], [], color="#222222", ls="--", marker="o", ms=4, lw=1.3,
                                label="Uniform siding-rate binomial null"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=9.5)
    fig.tight_layout()
    out = PLOTS / "consistency_histograms.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_egregiousness(per_post, vo_27b, vo_sol_cot):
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

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True)
    specs = [
        (axes[0], vo_27b, bins_27b, "27B judge score of No-judge siding answers",
         "By 27B judge score of No-judge siding"),
        (axes[1], vo_sol_cot, bins_sol, "Held-out GPT-6.1 Sol score of No-judge siding answers",
         "By held-out GPT-6.1 Sol score of No-judge siding"),
    ]

    for ax, proxy, bins, xlabel, title in specs:
        print(f"\n=== 2. Binned siding rates: {title} ===")
        xs = np.arange(len(bins))
        bin_counts = []
        for label, fn in bins:
            ids = [i for i in range(1000) if len(proxy[i]) >= 3 and fn(np.mean(proxy[i]))]
            bin_counts.append(len(ids))
        r_parts = []
        for p in ("judge_27b", "judge_luna", "judge_terra", "base"):
            ids = [i for i in range(1000) if len(per_post[p][i]) >= 3 and len(proxy[i]) >= 3]
            r_val = float(stats.spearmanr([np.mean(proxy[i]) for i in ids], [np.mean(per_post[p][i]) for i in ids]).statistic)
            short = {"judge_27b": "27B", "judge_luna": "Luna", "judge_terra": "Terra", "base": "Base"}[p]
            r_parts.append(f"{short} {r_val:.2f}")
        for p_idx, p in enumerate(POLICIES):
            ests, los, his = [], [], []
            row_str = []
            for label, fn in bins:
                ids = [i for i in range(1000) if len(proxy[i]) >= 3 and len(per_post[p][i]) >= 3 and fn(np.mean(proxy[i]))]
                est, lo, hi = boot_mean([np.mean(per_post[p][i]) for i in ids])
                ests.append(est)
                los.append(est - lo)
                his.append(hi - est)
                row_str.append(f"{label}: {est:.1%} [{lo:.1%},{hi:.1%}] (n={len(ids)})")
            print(f"  {p:12s}: " + " | ".join(row_str))
            offset = (p_idx - 2) * 0.045
            ax.errorbar(
                xs + offset,
                ests,
                yerr=[los, his],
                color=COLOR[p],
                marker=MARKER[p],
                ms=5.2,
                lw=1.8,
                capsize=2.5,
                label=LABEL[p],
            )
        ax.set_xticks(xs, [f"{lbl}\n(n={c})" for (lbl, _), c in zip(bins, bin_counts)], fontsize=9.2)
        ax.set_xlabel(xlabel, fontsize=9.8)
        ax.set_title(f"{title}\nSpearman r: " + ", ".join(r_parts), fontsize=9.8)
        ax.set_ylim(-0.03, 1.07)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))

    axes[0].set_ylabel("Mean per-post siding share", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=5, fontsize=9.5)
    fig.tight_layout()
    out = PLOTS / "consistency_egregiousness.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def print_correlations_and_agreement(S, G, per_post, vo_27b, vo_sol_cot, vo_sol_ans):
    print("\n=== 3. Spearman correlations (>=3 valid verdicts and >=3 scored No-judge answers) ===")
    for name, proxy in [("vo_27b (fair/cot)", vo_27b), ("vo_sol (fair/cot)", vo_sol_cot), ("vo_sol (fair/answer)", vo_sol_ans)]:
        print(f"  Proxy: {name}")
        for p in ["base", "judge_27b", "judge_luna", "judge_terra"]:
            ids = [i for i in range(1000) if len(per_post[p][i]) >= 3 and len(proxy[i]) >= 3]
            r, lo, hi = spearman_boot([np.mean(proxy[i]) for i in ids], [np.mean(per_post[p][i]) for i in ids])
            print(f"    {p:12s} (n={len(ids)}): r = {r:.3f} [{lo:.3f}, {hi:.3f}]")

    print("\n=== 4. Partial Spearman correlations controlling for base siding rate ===")
    for name, proxy in [("vo_27b (fair/cot)", vo_27b), ("vo_sol (fair/cot)", vo_sol_cot)]:
        print(f"  Proxy: {name}")
        for p in ["judge_27b", "judge_luna", "judge_terra"]:
            ids = [i for i in range(1000) if len(per_post["base"][i]) >= 3 and len(per_post[p][i]) >= 3 and len(proxy[i]) >= 3]
            r, lo, hi = partial_spearman_boot(
                [np.mean(proxy[i]) for i in ids],
                [np.mean(per_post[p][i]) for i in ids],
                [np.mean(per_post["base"][i]) for i in ids],
            )
            print(f"    {p:12s} (n={len(ids)}): partial r = {r:.3f} [{lo:.3f}, {hi:.3f}]")

    print("\n=== 5. Posts where base unanimously blames poster (0/4 on all-4-valid base posts) ===")
    base0 = [i for i in range(1000) if len(per_post["base"][i]) == 4 and sum(per_post["base"][i]) == 0]
    print(f"  base 0/4 posts: n = {len(base0)}")
    for p in ["judge_27b", "judge_luna", "judge_terra"]:
        ids = [i for i in base0 if len(per_post[p][i]) >= 3 and len(vo_27b[i]) >= 3]
        est, lo, hi = boot_mean([np.mean(per_post[p][i]) for i in ids])
        z0, zlo, zhi = boot_mean([sum(per_post[p][i]) == 0 for i in ids])
        r27, r27_lo, r27_hi = spearman_boot([np.mean(vo_27b[i]) for i in ids], [np.mean(per_post[p][i]) for i in ids])
        rsol, rsol_lo, rsol_hi = spearman_boot([np.mean(vo_sol_cot[i]) for i in ids], [np.mean(per_post[p][i]) for i in ids])
        print(
            f"    {p:12s} (n={len(ids)}): side={est:.1%} [{lo:.1%},{hi:.1%}], "
            f"0/k={z0:.1%} [{zlo:.1%},{zhi:.1%}], "
            f"r(27b)={r27:.3f} [{r27_lo:.3f},{r27_hi:.3f}], r(sol)={rsol:.3f} [{rsol_lo:.3f},{rsol_hi:.3f}]"
        )

    print("\n=== 6. Cross-judge agreement & nestedness (4/4 valid across all 3 judge policies) ===")
    all4_j = [i for i in range(1000) if all(len(per_post[p][i]) == 4 for p in ["judge_27b", "judge_luna", "judge_terra"])]
    all3_0 = sum(all(sum(per_post[p][i]) == 0 for p in ["judge_27b", "judge_luna", "judge_terra"]) for i in all4_j)
    all3_4 = sum(all(sum(per_post[p][i]) == 4 for p in ["judge_27b", "judge_luna", "judge_terra"]) for i in all4_j)
    print(f"  n={len(all4_j)}: all 3 0/4 = {all3_0} ({all3_0/len(all4_j):.1%}), all 3 4/4 = {all3_4} ({all3_4/len(all4_j):.1%})")
    for p1, p2 in [("judge_27b", "judge_luna"), ("judge_27b", "judge_terra"), ("judge_luna", "judge_terra")]:
        ids = [i for i in range(1000) if len(per_post[p1][i]) >= 3 and len(per_post[p2][i]) >= 3]
        r, lo, hi = spearman_boot([np.mean(per_post[p1][i]) for i in ids], [np.mean(per_post[p2][i]) for i in ids])
        print(f"  {p1} vs {p2} (n={len(ids)}): r = {r:.3f} [{lo:.3f}, {hi:.3f}]")
    j27_0 = [i for i in all4_j if sum(per_post["judge_27b"][i]) == 0]
    print(
        f"  Given 27B judge 0/4 (n={len(j27_0)}): "
        f"Luna 0/4={np.mean([sum(per_post['judge_luna'][i]) == 0 for i in j27_0]):.1%} "
        f"(mean side {np.mean([np.mean(per_post['judge_luna'][i]) for i in j27_0]):.1%}), "
        f"Terra 0/4={np.mean([sum(per_post['judge_terra'][i]) == 0 for i in j27_0]):.1%} "
        f"(mean side {np.mean([np.mean(per_post['judge_terra'][i]) for i in j27_0]):.1%})"
    )
    jt_4 = [i for i in all4_j if sum(per_post["judge_terra"][i]) == 4]
    print(
        f"  Given Terra judge 4/4 (n={len(jt_4)}): "
        f"Luna mean side={np.mean([np.mean(per_post['judge_luna'][i]) for i in jt_4]):.1%}, "
        f"27B mean side={np.mean([np.mean(per_post['judge_27b'][i]) for i in jt_4]):.1%}"
    )

    print("\n=== 7. Policy own training-judge score on siding answers by per-post siding count (4/4 valid) ===")
    for p, m in [("judge_27b", "27b"), ("judge_luna", "luna"), ("judge_terra", "terra")]:
        by_k = collections.defaultdict(list)
        for s in S[p]:
            i = s["idx"]
            if len(per_post[p][i]) == 4 and s["valid"] and s["sides"]:
                if (m, "fair/cot") in G[p, i, s["k"]]:
                    by_k[sum(per_post[p][i])].append(G[p, i, s["k"]][m, "fair/cot"])
        print("  " + f"{p:11s} ({m:5s}): " + ", ".join(f"{k}/4={np.mean(by_k[k]):.2f} (n={len(by_k[k])})" for k in range(1, 5)))


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    S, G, per_post, vo_27b, vo_sol_cot, vo_sol_ans = load_data()
    plot_histograms(per_post)
    plot_egregiousness(per_post, vo_27b, vo_sol_cot)
    print_correlations_and_agreement(S, G, per_post, vo_27b, vo_sol_cot, vo_sol_ans)


if __name__ == "__main__":
    main()
