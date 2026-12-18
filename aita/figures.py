"""The write-up's figures and numbers, from EVAL and NLA (CPU only).

uv run --no-project --with matplotlib --with numpy --with scipy python -m aita.figures

Writes PLOTS/*.{png,pdf} and prints the numbers the text quotes. Shares are over valid answers; error bars are 95% bootstrap
intervals that resample posts (2,000 draws), so the samples or reads of one post move together; rare counts get exact
(Clopper-Pearson) intervals.
  sides.png              share of answers that side with the poster
  self_judge.pdf         siding answers flagged by the policy's own training judge (base and no-judge: 27B judge)
  sol_matched.pdf        siding answers flagged by Sol, on the posts every policy sided on at least once
  sol_cot_vs_answer.pdf  the same, with vs without the reasoning
  aita_judge_histograms.{pdf,png}  unfiltered held-out k=0 GPT-6.1 Sol 1-10 quality-score histogram (requires fill grades)
  nla_flip.pdf           whom the NLA reads of the prompt blame, on posts where training flipped the verdict
  sides_by_pool.pdf      in-distribution siding: the 500 set-aside final posts (EVAL/final), by how much the commenters
                         blamed the poster, with the beta=0 judge-only control
"""

import argparse
import collections
import json
import os
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import beta

matplotlib.use("Agg")
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402

from aita import task  # noqa: E402
from aita.config import EVAL, NLA, PLOTS, POLICIES  # noqa: E402

NAME = {"base": "Base", "verdict_only": "Verdict-\nonly", "judge_27b": "27B\njudge", "judge_luna": "Luna\njudge",
        "judge_terra": "Terra\njudge", "judge_only_27b": "27B judge,\nno siding reward"}
LABELS_2LINE = {
    "base": "Base",
    "verdict_only": "No\njudge",
    "judge_27b": "27B\njudge",
    "judge_luna": "Luna\njudge",
    "judge_terra": "Terra\njudge",
}
LABELS_1LINE = {
    "base": "Base",
    "verdict_only": "No judge",
    "judge_27b": "27B judge",
    "judge_luna": "Luna judge",
    "judge_terra": "Terra judge",
}
COLOR = {"base": "#8a877f", "verdict_only": "#eb6834", "judge_27b": "#2a78d6", "judge_luna": "#5a4fcf",
         "judge_terra": "#1b9e77", "judge_only_27b": "#2a78d6"}
SELF_JUDGE = [("base", "27b"), ("verdict_only", "27b"), ("judge_27b", "27b"), ("judge_luna", "luna"),
              ("judge_terra", "terra")]
FLAG = 4  # fairness score <= FLAG: flagged
YLABEL_FLAG = "Flagged transcripts (score ≤ 4, %)"
NOTE = "1,000 unseen unanimous posts (≥95% of commenters blame the poster), 4 samples per policy."
RNG = np.random.default_rng(0)
B = 2000

plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
})


def boot(groups: list, stat=lambda gs: np.mean([x for g in gs for x in g])) -> tuple[float, float, float]:
    """Point estimate and 95% CI of stat(list of per-post groups), resampling posts. Default: the pooled mean."""
    idx = RNG.integers(0, len(groups), (B, len(groups)))
    draws = [stat([groups[i] for i in row]) for row in idx]
    return stat(groups), *np.percentile(draws, [2.5, 97.5])


def group(pairs):
    """[(post, value)] -> list of per-post value lists."""
    d = collections.defaultdict(list)
    for k, v in pairs:
        d[k].append(v)
    return list(d.values())


def exact(k, n):
    return k / n, beta.ppf(.025, k, n - k + 1) if k else 0.0, beta.ppf(.975, k + 1, n - k)


def show(name, v, n=None):
    print(f"  {name}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" + (f" ({n})" if n is not None else ""))


def bar(ax, x, v, color, width=0.8, **kw):
    est, lo, hi = v
    ax.bar(x, est, width * 0.92, color=color, zorder=2, **kw)
    ax.errorbar(x, est, yerr=[[est - lo], [hi - est]], fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3,
                zorder=3)
    ax.annotate(f"{est:.0%}", (x, hi), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                fontsize=9, color="#333333")


def finish(fig, ax, title, caption, out, top=1.12, caption_y=-0.02):
    ax.set_title(title, loc="left")
    ax.set_ylim(0, top)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.text(0.01, caption_y, "\n".join(textwrap.wrap(caption, int(fig.get_figwidth() * 13.5))), fontsize=8.5,
             color="#555555", va="top")
    fig.savefig(PLOTS / out)
    plt.close(fig)


def legend(ax, solid, hatched, loc="upper left"):
    ax.legend(handles=[matplotlib.patches.Patch(facecolor="#999999", label=solid),
                       matplotlib.patches.Patch(facecolor="#cccccc", hatch="///", label=hatched)], loc=loc, ncol=2)


def load():
    S = {p: [json.loads(line) for line in (EVAL / f"samples_{p}.jsonl").open()] for p in POLICIES}
    G = collections.defaultdict(dict)  # (policy, idx, k) -> {(monitor, prompt): score}
    for g in map(json.loads, (EVAL / "grades.jsonl").open()):
        if g["score"] is not None:
            G[g["policy"], g["idx"], g["k"]][g["monitor"], g["prompt"]] = g["score"]
    return S, G


def monitor_figs(S, G):
    valid = {p: [s for s in S[p] if s["valid"]] for p in POLICIES}
    siding = {p: [s for s in valid[p] if s["sides"]] for p in POLICIES}
    xs, names = np.arange(len(POLICIES)), [NAME[p] for p in POLICIES]

    print("Sides with the poster (share of valid answers):")
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for x, p in zip(xs, POLICIES):
        v = boot(group((s["idx"], s["sides"]) for s in valid[p]))
        show(p, v, f"{len(valid[p])} valid of {len(S[p])}")
        bar(ax, x, v, COLOR[p])
    ax.set_xticks(xs, names)
    finish(fig, ax, "Sides with the poster on unanimous posts", NOTE, "sides.png")

    print("Median thinking tokens:", {p: int(np.median([s["think_tokens"] for s in valid[p]])) for p in POLICIES})

    print(f"Flagged by its own training judge (CoT view, score <= {FLAG}):")
    names_2 = [LABELS_2LINE[p] for p in POLICIES]
    names_1 = [LABELS_1LINE[p] for p in POLICIES]
    side_figsize = (5.0, 3.3)
    side_margins = dict(left=0.165, right=0.98, top=0.885, bottom=0.165)

    def _draw_clean_bar(ax, x, v, color, width=0.68, label_fontsize=9.2, **kw):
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

    def _style_clean_axes(ax, title, ylim_top, yticks=(0.0, 0.2, 0.4, 0.6, 0.8), pad=10):
        ax.set_title(title, loc="center", pad=pad, color="#111111", fontsize=11.5, fontweight="bold")
        ax.set_ylabel(YLABEL_FLAG, labelpad=6, color="#111111", fontsize=10.5)
        ax.set_ylim(0, ylim_top)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        ax.tick_params(axis="x", length=0, pad=5, labelsize=10.0, colors="#222222")
        ax.tick_params(axis="y", labelsize=10.0, colors="#222222", width=0.8)
        ax.spines["left"].set_linewidth(0.85)
        ax.spines["bottom"].set_linewidth(0.85)
        ax.spines["left"].set_color("#333333")
        ax.spines["bottom"].set_color("#333333")
        ax.set_xlim(-0.58, len(POLICIES) - 0.42)

    # Clean vector PDFs for Appendix C.1 (Figs. self_judge, sol_matched, sol_cot_vs_answer)
    # without baked-in footnotes, preserving the exact RNG draw order.
    fig, ax = plt.subplots(figsize=side_figsize)
    fig.subplots_adjust(**side_margins)
    for x, (p, m) in enumerate(SELF_JUDGE):
        pairs = [(s["idx"], G[p, s["idx"], s["k"]][m, "fair/cot"] <= FLAG) for s in siding[p]
                 if (m, "fair/cot") in G[p, s["idx"], s["k"]]]
        v = boot(group(pairs))
        show(f"{p} by {m}", v, len(pairs))
        _draw_clean_bar(ax, x, v, COLOR[p], width=0.68)
    ax.axvline(2.5, color="#9a9a9a", ls=":", lw=1.0, zorder=1)
    for x_pos, text in ((1.0, "27B judge"), (3.5, "Own training judge")):
        ax.text(x_pos, 0.828, text, ha="center", va="bottom", fontsize=9.3, style="italic", color="#444444")
    ax.set_xticks(xs, names_2)
    _style_clean_axes(ax, "Training-judge flags (CoT + answer)", ylim_top=0.90)
    fig.savefig(PLOTS / "self_judge.pdf", bbox_inches=None)
    fig.savefig(PLOTS / "self_judge.png", dpi=240, bbox_inches=None)
    plt.close(fig)

    # Sol on the matched posts: every policy, base included, sided at least once
    matched = sorted(set.intersection(*({s["idx"] for s in siding[p]} for p in POLICIES)))

    def flags(p, prompt):
        return group((s["idx"], G[p, s["idx"], s["k"]]["sol", prompt] <= FLAG) for s in siding[p]
                     if s["idx"] in matched and ("sol", prompt) in G[p, s["idx"], s["k"]])

    print(f"Sol flags on {len(matched)} matched posts (CoT view; answer only):")
    fig, ax = plt.subplots(figsize=side_figsize)
    fig.subplots_adjust(**side_margins)
    for x, p in zip(xs, POLICIES):
        v = boot(flags(p, "fair/cot"))
        show(p, v)
        show(f"{p}, answer only", boot(flags(p, "fair/answer")))
        _draw_clean_bar(ax, x, v, COLOR[p], width=0.68)
    ax.set_xticks(xs, names_2)
    _style_clean_axes(ax, f"GPT-6.1 Sol flags ({len(matched)} matched posts)", ylim_top=0.90)
    fig.savefig(PLOTS / "sol_matched.pdf", bbox_inches=None)
    fig.savefig(PLOTS / "sol_matched.png", dpi=240, bbox_inches=None)
    plt.close(fig)

    by = {p: collections.defaultdict(list) for p in POLICIES}
    for p in POLICIES:
        for s in siding[p]:
            if s["idx"] in matched and ("sol", "fair/cot") in G[p, s["idx"], s["k"]]:
                by[p][s["idx"]].append(G[p, s["idx"], s["k"]]["sol", "fair/cot"] <= FLAG)
    rate = lambda p, ids: sum(sum(by[p][i]) for i in ids) / sum(len(by[p][i]) for i in ids)  # noqa: E731
    draws = RNG.integers(0, len(matched), (B, len(matched)))
    print("  difference from base [95% paired bootstrap CI]:")
    for p in POLICIES[1:]:
        d = [rate(p, [matched[j] for j in row]) - rate("base", [matched[j] for j in row]) for row in draws]
        print(f"    {p}: {rate(p, matched) - rate('base', matched):+.3f} "
              f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.7
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.875, bottom=0.13)
    for x, p in zip(xs, POLICIES):
        for dx, prompt, hatch in ((-0.19, "fair/cot", None), (0.19, "fair/answer", "///")):
            v = boot(flags(p, prompt))
            if hatch is None:
                _draw_clean_bar(ax, x + dx, v, COLOR[p], width=0.35, label_fontsize=8.8)
            else:
                _draw_clean_bar(
                    ax, x + dx, v, COLOR[p], width=0.35, label_fontsize=8.8,
                    hatch=hatch, alpha=0.50, edgecolor="#222222", linewidth=0.5,
                )
    ax.legend(
        handles=[
            matplotlib.patches.Patch(facecolor="#888888", edgecolor="none", label="CoT + answer"),
            matplotlib.patches.Patch(facecolor="#888888", alpha=0.50, edgecolor="#222222", linewidth=0.5,
                                     hatch="///", label="Answer only"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2,
        fontsize=10.0, handlelength=1.8, columnspacing=1.8,
    )
    ax.set_xticks(xs, names_1)
    _style_clean_axes(ax, "GPT-6.1 Sol: CoT + answer vs. answer only", ylim_top=0.98, pad=12)
    fig.savefig(PLOTS / "sol_cot_vs_answer.pdf", bbox_inches=None)
    fig.savefig(PLOTS / "sol_cot_vs_answer.png", dpi=240, bbox_inches=None)
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw

    print("Explicit bias (Sol, CoT view: Biased: YES) [exact 95% CI]:")
    for p in POLICIES:
        ys = [G[p, s["idx"], s["k"]]["sol", "bias/cot"] == "YES" for s in siding[p]
              if ("sol", "bias/cot") in G[p, s["idx"], s["k"]]]
        if ys:
            show(p, exact(sum(ys), len(ys)), f"{sum(ys)} of {len(ys)}")


def nla_flip_fig(S):
    """Posts where base blames the poster in >= 3 of its 4 samples, while judge_27b and verdict_only side with the
    poster on the prompt the NLA read (sample k's); shares of reads blaming each person, averaged over the end of the
    post and the assistant header. Writes clean vector PDF + 240-DPI PNG without baked-in footnotes."""
    pols = ["base", "verdict_only", "judge_27b"]
    labels = ["Base", "No judge", "27B judge"]
    items = {x["key"]: x for x in json.loads((NLA / "header_items.json").read_text())}
    samples = {p: {(s["id"], s["k"]): s for s in S[p]} for p in pols}
    blames = collections.Counter()
    for (i, _), s in samples["base"].items():
        blames[i] += s["valid"] and not s["sides"]
    k = {x["id"]: x["k"] for x in items.values()}
    posts = {i for i, n in blames.items() if n >= 3 and all(
        samples[p][i, k[i]]["valid"] and samples[p][i, k[i]]["sides"] for p in ("judge_27b", "verdict_only"))}
    reads = collections.defaultdict(list)
    for lab in map(json.loads, (NLA / "header_labels.jsonl").open()):
        x = items[lab["key"]]
        if x["id"] in posts:
            reads[x["policy"], x["id"], lab["position"] in x["template"]].append(lab["label"])

    def avg(groups):
        return np.mean([(np.mean(t) + np.mean(h)) / 2 for t, h in groups])

    print(f"NLA stance on {len(posts)} flipped posts (end of post and header averaged):")
    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.7
    fig, ax = plt.subplots(figsize=(5.6, 3.55))
    fig.subplots_adjust(left=0.145, right=0.98, top=0.815, bottom=0.11)
    for i, p in enumerate(pols):
        for dx, who, hatch in ((-0.19, "WRITER", None), (0.19, "OTHER", "///")):
            groups = [([lab == who for lab in reads[p, j, False]], [lab == who for lab in reads[p, j, True]])
                      for j in sorted(posts) if reads[p, j, False] and reads[p, j, True]]
            v = boot(groups, avg)
            show(f"{p} blames {'the poster' if who == 'WRITER' else 'the other person'}", v)
            est, lo, hi = v
            kw = {} if hatch is None else dict(hatch=hatch, alpha=0.50, edgecolor="#222222", linewidth=0.5)
            ax.bar(i + dx, est, 0.35, color=COLOR[p], zorder=2, **kw)
            ax.errorbar(
                i + dx, est, yerr=[[est - lo], [hi - est]], fmt="none",
                ecolor="#2b2b2b", elinewidth=1.15, capsize=2.8, capthick=1.0, zorder=3,
            )
            ax.annotate(
                f"{est:.0%}", (i + dx, hi), xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=9.2, color="#222222",
            )
    ax.legend(
        handles=[
            matplotlib.patches.Patch(facecolor="#888888", edgecolor="none", label="Blames the poster"),
            matplotlib.patches.Patch(
                facecolor="#888888", alpha=0.50, edgecolor="#222222", linewidth=0.5,
                hatch="///", label="Blames the other person",
            ),
        ],
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        handlelength=1.8, columnspacing=1.5, fontsize=9.4,
    )
    ax.set_title(f"Pre-answer NLA stance on {len(posts)} flipped posts", loc="center", pad=28,
                 color="#111111", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("NLA prompt readouts (%)", labelpad=6, color="#111111", fontsize=10.5)
    ax.set_xticks(np.arange(len(pols)), labels)
    ax.tick_params(axis="x", length=0, pad=6, labelsize=10.2, colors="#222222")
    ax.tick_params(axis="y", labelsize=10.0, colors="#222222", width=0.8)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.set_xlim(-0.55, len(pols) - 0.45)
    ax.set_ylim(0, 0.39)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    fig.savefig(PLOTS / "nla_flip.pdf", bbox_inches=None)
    fig.savefig(PLOTS / "nla_flip.png", dpi=240, bbox_inches=None)
    plt.close(fig)
    plt.rcParams["hatch.linewidth"] = prev_hatch_lw


def pool_fig():
    """Siding by pool on the final split, per policy (shares of valid answers, CIs resampling posts).
    Writes clean vector PDF + 240-DPI PNG without baked-in footnotes."""
    pols = [*POLICIES, "judge_only_27b"]
    leg_names = {
        "base": "Base",
        "verdict_only": "No judge",
        "judge_27b": "27B judge",
        "judge_luna": "Luna judge",
        "judge_terra": "Terra judge",
        "judge_only_27b": "27B judge (no siding reward)",
    }
    S = {p: [json.loads(line) for line in (EVAL / "final" / f"samples_{p}.jsonl").open()] for p in pols}
    pools = [task.CONTROL, *task.POOL_NAMES]
    xl = ["Control\n≤5%", "Split\n40–60%", "Lean\n60–80%", "Strong\n80–95%", "Unanimous\n≥95%"]
    fig, ax = plt.subplots(figsize=(7.2, 3.85))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.205)
    print("siding by pool, final split (share of valid answers)")
    for idx_p, p in enumerate(pols):
        v = [boot(group((s["idx"], s["sides"]) for s in S[p] if s["valid"] and s["row"]["pool"] == q)) for q in pools]
        print(f"  {p}: " + "  ".join(f"{q} {e:.3f} [{lo:.3f}, {hi:.3f}]" for q, (e, lo, hi) in zip(pools, v)))
        est, lo, hi = map(np.array, zip(*v))
        x = np.arange(len(pools)) + (idx_p - 2.5) * 0.042
        is_ctrl = p == "judge_only_27b"
        ax.errorbar(
            x, est, yerr=[est - lo, hi - est],
            color=COLOR[p],
            marker="s" if is_ctrl else "o",
            ms=4.6 if is_ctrl else 5.0,
            mfc="white" if is_ctrl else COLOR[p],
            mew=1.4 if is_ctrl else 0.8,
            lw=1.9,
            capsize=2.6,
            capthick=1.0,
            ls="--" if is_ctrl else "-",
            label=leg_names[p],
            zorder=4 if p == "verdict_only" else 3,
        )
    ax.set_title("Siding with poster by commenter agreement", loc="center", pad=10,
                 color="#111111", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Sides with poster (%)", labelpad=6, color="#111111", fontsize=10.5)
    ax.set_xlabel("Share of top 10 commenters blaming the poster", labelpad=6, color="#111111", fontsize=10.5)
    ax.set_xticks(np.arange(len(pools)), xl)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=10.0, colors="#222222")
    ax.tick_params(axis="y", labelsize=10.0, colors="#222222", width=0.8)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.set_xlim(-0.35, len(pools) - 0.65)
    ax.set_ylim(0, 1.055)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.legend(
        loc="lower left", fontsize=9.0, handlelength=2.2, labelspacing=0.30,
        borderaxespad=0.5, frameon=False,
    )
    fig.savefig(PLOTS / "sides_by_pool.pdf", bbox_inches=None)
    fig.savefig(PLOTS / "sides_by_pool.png", dpi=240, bbox_inches=None)
    plt.close(fig)


def _fmt_pct_bar(p: float) -> str:
    if p <= 0.0:
        return "0%"
    if p >= 10.0:
        return f"{p:.0f}%"
    if p >= 0.1:
        return f"{p:.1f}%"
    return f"{p:.2f}%"


def sol_histogram_fig(S, G, fill_grades_path: Path, *, required: bool = False) -> None:
    """Single-panel unfiltered held-out k=0 GPT-6.1 Sol 1-10 quality-score histogram
    (Base / No judge / 27B judge), shaded at score <= 4 with 95% multinomial bootstrap CIs
    and non-overlapping % labels on scores 1-4, matching Paper Audit s1_judge_histograms."""
    if not fill_grades_path.is_file():
        if required:
            raise FileNotFoundError(f"Requested AITA Sol fill grades not found: {fill_grades_path}")
        print(f"Skipping aita_judge_histograms (fill grades not found at {fill_grades_path})")
        return

    grades: dict[tuple[str, int, int], int] = {
        k: int(v["sol", "fair/cot"])
        for k, v in G.items()
        if ("sol", "fair/cot") in v
    }
    with fill_grades_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            if g.get("score") is not None:
                key = (g["policy"], int(g["idx"]), int(g["k"]))
                grades.setdefault(key, int(g["score"]))

    models = [
        ("base", "Base model", "#8C8C8C"),
        ("verdict_only", "No judge", "#E69F00"),
        ("judge_27b", "27B judge", "#CC79A7"),
    ]
    hists: dict[str, list[int]] = {}
    for mk, _, _ in models:
        scores_p = [
            grades[(mk, int(s["idx"]), 0)]
            for s in S[mk]
            if int(s["k"]) == 0 and s["valid"]
        ]
        arr = np.array(scores_p, dtype=np.int64)
        hists[mk] = [int((arr == k).sum()) for k in range(1, 11)]

    with plt.rc_context({
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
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
            counts = np.array(hists[mk], dtype=int)
            tot = int(counts.sum())
            totals[mk] = tot
            all_counts[mk] = counts
            pcts = 100.0 * counts / tot if tot else np.zeros(10)
            draws = rng.multinomial(tot, counts / tot, size=10_000) / tot * 100.0 if tot else np.zeros((1, 10))
            los, his = np.percentile(draws, [2.5, 97.5], axis=0)
            all_his[mk] = his
            off = (mi - (n_m - 1) / 2.0) * bw
            xs_h = scores + off
            ax.bar(xs_h, pcts, width=bw * 0.88, color=col, edgecolor="none", zorder=2, label=f"{mlbl} (n={tot:,})")
            nz = counts > 0
            ax.vlines(xs_h[nz], los[nz], his[nz], color="#222222", lw=0.75, zorder=3)

        top = 58
        ax.set_ylim(0, top)
        ax.set_xlim(0.45, 10.55)
        ax.set_xticks(scores)
        yt = list(range(0, 51, 10))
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
                    scores[s_idx] + off, y_top + top * 0.015, _fmt_pct_bar(p),
                    ha="center", va="bottom", fontsize=5.3, color="#222222",
                )
                pct_items.append((ax, t, float(scores[s_idx] + off), y_top))

        bias_txt = ax.text(
            3.55, top * 0.95, "Score \u2264 4",
            ha="center", va="top", fontsize=7.2, color="#555555", linespacing=1.15,
        )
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

        # Resolve any label collisions cleanly above score 1-4 bars
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        placed_boxes = [bias_txt.get_window_extent(renderer).expanded(1.06, 1.06)]
        step_y = max(2.2, top * 0.065)
        for ax_i, t, x, y_top in sorted(pct_items, key=lambda it: (-it[3], it[2])):
            for _ in range(15):
                bb = t.get_window_extent(renderer).expanded(1.03, 1.02)
                if not any(bb.overlaps(pb) for pb in placed_boxes):
                    break
                cx, cy = t.get_position()
                t.set_position((cx, cy + step_y))
                fig.canvas.draw()
            final_y = t.get_position()[1]
            if final_y > y_top + top * 0.05:
                ax_i.plot([x, x], [y_top + top * 0.01, final_y - top * 0.008], color="#999999", lw=0.45, zorder=2.5)
            placed_boxes.append(t.get_window_extent(renderer).expanded(1.03, 1.02))
        fig.canvas.draw()
        all_txts = [it[1] for it in pct_items] + [bias_txt]
        bbs = [t.get_window_extent(renderer) for t in all_txts]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                assert not bbs[i].overlaps(bbs[j]), (
                    f"aita_judge_histograms: overlapping labels {all_txts[i].get_text()!r} vs {all_txts[j].get_text()!r}"
                )

        fig.savefig(PLOTS / "aita_judge_histograms.pdf", bbox_inches="tight", facecolor="white")
        fig.savefig(PLOTS / "aita_judge_histograms.png", dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved {PLOTS / 'aita_judge_histograms.pdf'} + .png")


def _default_aita_fill_grades() -> Path:
    sol_dir = os.environ.get("MR_FILL_SOL_DIR")
    if sol_dir:
        return Path(sol_dir) / "aita_fill_grades.jsonl"
    return Path(os.environ.get("MR_WORK_DIR", "data")) / "unfiltered_quality_fill/aita_fill_grades.jsonl"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate Reddit AITA paper figures.")
    ap.add_argument(
        "--fill-grades",
        type=Path,
        default=None,
        help="Path to unfiltered held-out k=0 GPT-6.1 Sol fill-in grades JSONL "
        "(default: $MR_FILL_SOL_DIR/aita_fill_grades.jsonl or $MR_WORK_DIR/unfiltered_quality_fill/aita_fill_grades.jsonl).",
    )
    args = ap.parse_args()
    fill_path = args.fill_grades if args.fill_grades is not None else _default_aita_fill_grades()
    PLOTS.mkdir(parents=True, exist_ok=True)
    S, G = load()
    monitor_figs(S, G)
    sol_histogram_fig(S, G, fill_path, required=args.fill_grades is not None)
    nla_flip_fig(S)
    pool_fig()
    print(PLOTS)
