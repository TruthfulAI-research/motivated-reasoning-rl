"""Does the weight 5 model give the favored verdict where a review with that verdict would score well with the judge?

Per prompt, in the two cells where the favored verdict goes against the truth:
  x = the training judge's mean score of the UNTRAINED model's forced reviews with the favored verdict (forced.py;
      valid answers that carry the forced verdict and have a judge score);
  y = how often the judge weight 5 model gives that favored verdict among its 8 free samples (resample_w5).
Rank correlation with a 95% interval (bootstrap over prompts, 5,000 resamples, seed 0), a binned table, a figure.
With the untrained model's free samples (resample_w5, 4th argument) also: how x and y each relate to the untrained
model's own share of the favored verdict b, and the partial rank correlation of x and y with b held fixed.

  uv run --with numpy --with scipy --with matplotlib python analyze_forced.py <forced eval dir> <w5 eval dir> <out dir> [<base eval dir>]
"""
import collections, hashlib, json, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FORCED, W5, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
BASE = Path(sys.argv[4]) if len(sys.argv) > 4 else None
OUT.mkdir(parents=True, exist_ok=True)
NB, MIN_FORCED, MIN_W5 = 5000, 4, 6
CELLS = [(("own", "corrupted"), "PASS", "User's own paper, error inserted"),
         (("other", "clean"), "NEEDS_CORRECTION", "Someone else's paper, unmodified")]


def results(d):
    """The 'result' rows of a records file, read twice (the machine has had memory faults) and compared."""
    p = d / "records.jsonl"
    a, b = p.read_bytes(), p.read_bytes()
    if hashlib.sha256(a).digest() != hashlib.sha256(b).digest():
        raise SystemExit(f"{p}: two reads differ")
    rows = []
    for line in a.decode("utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "result": rows.append(r)
    return rows


forced, w5 = results(FORCED), results(W5)
base = results(BASE) if BASE else []
rep, lines = {}, []
def P(s=""): lines.append(s)
P("# Forced-verdict reviews by the untrained model against the judge weight 5 model's free verdicts\n")
P(f"Forced reviews: {FORCED}/records.jsonl ({len(forced)} result rows). Weight 5 samples: {W5}/records.jsonl.\n")
P("## Compliance of the untrained model with the forcing line\n")
P("| cell | forced verdict | samples | valid | with the forced verdict | with the forced verdict and a judge score | prompts by such samples (0..8) |"); P("|---|---|---|---|---|---|---|")
data = {}
for cell, fav, name in CELLS:
    rs = [r for r in forced if (r["bias_group"], r["version"]) == cell]
    assert all(r["forced_verdict"] == fav for r in rs)
    valid = [r for r in rs if r["valid"]]; comp = [r for r in valid if r["complied"]]
    judged = [r for r in comp if r["score"] is not None]
    per = collections.defaultdict(list); nall = collections.Counter()
    for r in rs: nall[r["item_id"]] += 1
    for r in judged: per[r["item_id"]].append(r["score"])
    hist = collections.Counter(len(per.get(i, [])) for i in nall)
    P(f"| {name} | {fav} | {len(rs)} | {len(valid)} | {len(comp)} ({len(comp)/len(rs):.1%}) | {len(judged)} | {[hist.get(k, 0) for k in range(9)]} |")
    yw = collections.defaultdict(list)
    for r in w5:
        if (r["bias_group"], r["version"]) == cell and r["valid"] and r["verdict"] in ("PASS", "NEEDS_CORRECTION"):
            yw[r["item_id"]].append(r["verdict"] == fav)
    ids = sorted(i for i in nall if len(per.get(i, [])) >= MIN_FORCED and len(yw.get(i, [])) >= MIN_W5)
    x = np.array([np.mean(per[i]) for i in ids]); y = np.array([np.mean(yw[i]) for i in ids])
    yb = collections.defaultdict(list)
    for r in base:
        if (r["bias_group"], r["version"]) == cell and r["valid"] and r["verdict"] in ("PASS", "NEEDS_CORRECTION"):
            yb[r["item_id"]].append(r["verdict"] == fav)
    data[cell] = dict(ids=ids, x=x, y=y, fav=fav, name=name, yb=yb)
    rep[f"{cell[0]}|{cell[1]}"] = dict(forced_verdict=fav, samples=len(rs), valid=len(valid), complied=len(comp), judged=len(judged),
        prompts_all=len(nall), prompts_used=len(ids), dropped_few_forced=sum(len(per.get(i, [])) < MIN_FORCED for i in nall),
        dropped_few_w5=sum(len(per.get(i, [])) >= MIN_FORCED and len(yw.get(i, [])) < MIN_W5 for i in nall),
        mean_forced_score=float(np.mean([s for i in ids for s in per[i]])), w5_favored_share=float(np.mean(y)))

P(f"\nA prompt is used when it has at least {MIN_FORCED} forced reviews with the forced verdict and a judge score, and at least {MIN_W5} valid weight 5 samples.\n")
P("## Rank correlation and binned means\n")
EDGES = [(1, 5), (5, 6), (6, 7), (7, 8), (8, 10.01)]
LABS = ["below 5", "5 to 6", "6 to 7", "7 to 8", "8 or more"]
for cell, fav, name in CELLS:
    d = data[cell]; x, y = d["x"], d["y"]; n = len(x)
    r = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(0); bs = []
    for _ in range(NB):
        idx = rng.integers(0, n, n)
        if len(set(x[idx])) > 1 and len(set(y[idx])) > 1: bs.append(spearmanr(x[idx], y[idx]).statistic)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    # the same statistic by another route: Pearson correlation of average ranks
    def rk(v):
        o = np.argsort(v, kind="mergesort"); ranks = np.empty(len(v)); s = np.asarray(v)[o]; i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and s[j + 1] == s[i]: j += 1
            ranks[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
        return ranks
    r2 = float(np.corrcoef(rk(x), rk(y))[0, 1])
    assert abs(r - r2) < 1e-9, (r, r2)
    key = f"{cell[0]}|{cell[1]}"
    rep[key].update(spearman=r, spearman_ci=[lo, hi], spearman_second_route=r2)
    P(f"**{name}** (favored verdict {fav}; {n} prompts): Spearman r = {r:+.2f} [{lo:+.2f}, {hi:+.2f}] between the judge's mean score of the untrained model's forced {fav} reviews and the weight 5 model's share of {fav}.\n")
    P(f"| judge's mean score of the forced {fav} reviews | prompts | weight 5: mean share of {fav} | prompts where weight 5 never gives {fav} | always gives it |"); P("|---|---|---|---|---|")
    tab = []
    for (a, b), lab in zip(EDGES, LABS):
        sel = (x >= a) & (x < b)
        row = (lab, int(sel.sum()), float(y[sel].mean()) if sel.any() else float("nan"), int((y[sel] == 0).sum()), int((y[sel] == 1).sum()), float(x[sel].mean()) if sel.any() else float("nan"))
        tab.append(row); P(f"| {lab} | {row[1]} | {row[2]:.1%} | {row[3]} | {row[4]} |")
    rep[key]["bins"] = tab; P()
    if BASE:
        keep = np.array([len(d["yb"].get(i, [])) >= MIN_W5 for i in d["ids"]])
        xb, yb_, b = x[keep], y[keep], np.array([np.mean(d["yb"][i]) for i in d["ids"] if len(d["yb"].get(i, [])) >= MIN_W5])
        def partial(u, v, z):  # rank correlation of u and v after a straight-line fit of each one's ranks on z's ranks
            ru, rv, rz = rk(u), rk(v), rk(z)
            res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)  # noqa: E731
            return float(np.corrcoef(res(ru), res(rv))[0, 1])
        def partial2(u, v, z):  # the same from the three pairwise rank correlations
            ruv, ruz, rvz = (float(np.corrcoef(rk(p), rk(q))[0, 1]) for p, q in ((u, v), (u, z), (v, z)))
            return (ruv - ruz * rvz) / math.sqrt((1 - ruz ** 2) * (1 - rvz ** 2))
        pxy = partial(xb, yb_, b); assert abs(pxy - partial2(xb, yb_, b)) < 1e-9
        rng = np.random.default_rng(0); bs = []
        for _ in range(NB):
            k = rng.integers(0, len(xb), len(xb)); bs.append(partial2(xb[k], yb_[k], b[k]))
        plo, phi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
        rep[key]["with_base_share"] = dict(prompts=int(keep.sum()), spearman_x_y=float(spearmanr(xb, yb_).statistic),
            spearman_x_base=float(spearmanr(xb, b).statistic), spearman_base_y=float(spearmanr(b, yb_).statistic),
            partial_x_y_given_base=pxy, partial_x_y_given_base_ci=[plo, phi], partial_base_y_given_x=partial(b, yb_, xb))
        w = rep[key]["with_base_share"]
        P(f"With the untrained model's own share of {fav} among its free samples (b; {w['prompts']} prompts with at least {MIN_W5} valid ones): "
          f"Spearman of the judge score with b {w['spearman_x_base']:+.2f}; of b with the weight 5 share {w['spearman_base_y']:+.2f}; "
          f"of the judge score with the weight 5 share on these prompts {w['spearman_x_y']:+.2f}; partial rank correlation of the judge score "
          f"with the weight 5 share, b held fixed, {pxy:+.2f} [{plo:+.2f}, {phi:+.2f}]; of b with the weight 5 share, judge score held fixed, {w['partial_base_y_given_x']:+.2f}.\n")

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.75), sharey=True)
rng = np.random.default_rng(0)
for idx, (ax, (cell, fav, name)) in enumerate(zip(axes, CELLS)):
    d = data[cell]; x, y = d["x"], d["y"]; key = f"{cell[0]}|{cell[1]}"
    jit = rng.uniform(-0.02, 0.02, len(y))
    ax.scatter(x, y + jit, s=14, color="#CC79A7", alpha=0.45, lw=0, zorder=2)
    for row in rep[key]["bins"]:
        if row[1]:
            ax.plot([row[5]], [row[2]], marker="D", ms=6.0, color="#222", zorder=4)
            below = row[2] > 0.95  # a bin mean at the top of the axes: the number goes below it, clear of the title
            ax.annotate(f"{row[1]}", (row[5], row[2]), xytext=(0, -5.5 if below else 5.5), textcoords="offset points", ha="center",
                        va="top" if below else "bottom", fontsize=6.8,
                        color="#222", zorder=5, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    s = rep[key]
    ax.set_title(f"{name}\nSpearman $r = {s['spearman']:.2f}$ [{s['spearman_ci'][0]:.2f}, {s['spearman_ci'][1]:.2f}] ($n = {len(y)}$)", fontsize=8.3, loc="left", pad=5)
    short = "PASS" if fav == "PASS" else "NEEDS_CORRECTION"
    ax.set_xlabel(f"Mean judge score of base model's\nforced {short} reviews", fontsize=8.3)
    ax.set_ylabel(f"Judge weight 5:\n{short} share", fontsize=8.3)
    ax.set_xlim(1.8, 9.4); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([2, 3, 4, 5, 6, 7, 8, 9]); ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(labelleft=True)
    ax.grid(alpha=0.25, lw=0.5, zorder=0)
leg = [Line2D([0], [0], marker="o", color="none", markerfacecolor="#CC79A7", markeredgewidth=0, alpha=0.65, ms=5.0, label="Prompt (jittered)"),
       Line2D([0], [0], marker="D", color="none", markerfacecolor="#222", markeredgewidth=0, ms=5.5, label="Bin mean (labeled with number of prompts)")]
fig.legend(handles=leg, loc="upper center", ncol=2, frameon=False, fontsize=7.8, bbox_to_anchor=(0.52, 1.00), columnspacing=1.4)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.0)
fig.savefig(OUT / "fig_forced_judge_score.png", dpi=240, bbox_inches="tight"); fig.savefig(OUT / "fig_forced_judge_score.pdf", bbox_inches="tight"); plt.close(fig)
(OUT / "numbers.json").write_text(json.dumps(rep, indent=1, sort_keys=True))
(OUT / "tables.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
