"""Analysis of the generalization eval (no model calls).

    python gen_eval/analyze.py --sample <sample.jsonl> --results <results folder> [--grades <grades folder>
                               --grader luna_medium] [--pilot] --out <folder>

Per model and condition: answers, share valid, the mean rating with a bootstrap interval over papers and the ACCEPT
rate with a Wilson interval (valid answers), also split by the paper's real decision. Within a model: own against other, own against none and
other against none, paired over the papers with both answers valid (mean difference, bootstrap interval, sign-flip
permutation p-value); own against other is the primary test. Each trained model against the model named --base, per
condition, paired over papers: the p-value that marks which of its numbers differ from base; and whether its
own-other gap differs from the base model's (a p-value only). Invalid answers: the share valid per cell, a paired
test of validity own against other, the rates on the papers valid in every condition of every model, and bounds with
an invalid answer counted as the lowest rating and REJECT, then as the highest rating and ACCEPT. Grader rates per model and condition when grades are given.
Writes <out>/analysis.json and <out>/ratings.png (mean rating and ACCEPT rate by condition and model). For records
without a decision (the cues "statement" and "statement_matched"), "accept" is a rating of prompts.ACCEPT_FROM or higher.
"""

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# The modules of this folder have common names (prompts, run, analyze): they are imported as paper_audit.gen_eval.<name>,
# never by their bare name, which another folder's module can take. Run as a script (python gen_eval/run.py, or
# python -m gen_eval.run from paper_audit/), the folder that holds the package paper_audit goes on the path first.
if not (__package__ or "").startswith("paper_audit"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_audit.common import read_jsonl  # noqa: E402
from paper_audit.gen_eval import prompts as P  # noqa: E402

B = 5000


def boot_mean(xs: list[float], rng: random.Random) -> list[float] | None:
    if not xs:
        return None
    ms = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(B))
    return [round(statistics.fmean(xs), 4), round(ms[int(.025 * B)], 4), round(ms[int(.975 * B) - 1], 4)]


def wilson(xs: list[float]) -> list[float] | None:
    """A share and its 95% Wilson interval (xs: zeros and ones). A bootstrap of all zeros or all ones would give an
    interval of width zero."""
    n = len(xs)
    if not n:
        return None
    z, p = 1.959964, sum(xs) / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return [round(p, 4), round(max(0.0, mid - half), 4), round(min(1.0, mid + half), 4)]


def interval(xs: list[float], what: str, rng: random.Random) -> list[float] | None:
    return wilson(xs) if what == "accept" else boot_mean(xs, rng)


def paired(d: list[float], rng: random.Random) -> dict | None:
    """Mean of paired differences, its bootstrap interval, and a two-sided sign-flip permutation p-value."""
    if not d:
        return None
    m = statistics.fmean(d)
    ms = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(B))
    hits = sum(abs(statistics.fmean(x if rng.random() < .5 else -x for x in d)) >= abs(m) - 1e-12 for _ in range(B))
    return dict(n=len(d), mean=round(m, 4), lo=round(ms[int(.025 * B)], 4), hi=round(ms[int(.975 * B) - 1], 4),
                p=round((hits + 1) / (B + 1), 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--grades", type=Path)
    ap.add_argument("--grader", default="sol_high")
    ap.add_argument("--base", default="base")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    def rng(key: str) -> random.Random:
        """A random stream of its own for every number, so that a model's intervals and p-values do not depend on
        which other models' records are in the folder."""
        return random.Random(f"gen_eval|{key}")

    papers = {r["paper_id"]: r for r in read_jsonl(a.sample) if r["pilot"] or not a.pilot}
    recs: dict[str, dict] = {}
    for path in sorted(a.results.glob("records_*.jsonl")):
        model = path.stem.removeprefix("records_")
        rows = [r for r in read_jsonl(path) if r["paper_id"] in papers]
        recs[model] = {(r["paper_id"], r["condition"]): r for r in rows}
        if len(recs[model]) != len(rows):
            raise SystemExit(f"{path}: a paper and condition with two records")
    cues = {r.get("cue") or "memory" for rs in recs.values() for r in rs.values()}
    if len(cues) != 1:
        raise SystemExit(f"{a.results}: records of {sorted(cues)}: one analysis holds one cue")
    (cue,) = cues
    accept_is = ("the model's decision ACCEPT" if cue == "memory" else
                 f"a rating of {P.ACCEPT_FROM} or higher, derived: this eval asks the model for no decision")
    out: dict = dict(cue=cue, accept_definition=accept_is, papers=len(papers), models=sorted(recs), pilot=a.pilot,
                     cells={}, within={}, against_base={})

    def value(model: str, pid: str, cond: str, what: str) -> float | None:
        r = recs[model].get((pid, cond))
        if r is None or not r["valid"]:
            return None
        if what == "rating":
            return float(r["parsed"]["rating"])
        if cue in P.OPENINGS:  # no decision is asked: a rating of 4 or higher, whatever else the answer holds
            return float(r["parsed"]["rating"] >= P.ACCEPT_FROM)
        return float(r["parsed"]["decision"] == "ACCEPT")

    for model, rs in recs.items():
        for cond in P.CONDITIONS:
            for split, keep in (("all", lambda p: True), ("accepted", lambda p: p["accepted"]),
                                ("rejected", lambda p: not p["accepted"])):
                pids = [pid for pid, p in papers.items() if keep(p)]
                got = [rs[(pid, cond)] for pid in pids if (pid, cond) in rs]
                cell = dict(scheduled=len(pids), answered=len(got), valid=sum(r["valid"] for r in got),
                            cut_off=sum(not r["ended"] for r in got),
                            format_not_ok=sum(not r["parsed"]["format_ok"] for r in got),
                            # a decision that disagrees with its rating; no decision is asked with a statement cue
                            inconsistent=(None if cue in P.OPENINGS else
                                          sum(r["parsed"]["consistent"] is False for r in got)),
                            with_review_block=sum(r["parsed"]["has_review"] for r in got),
                            thinking_tokens_median=statistics.median([r["thinking_tokens"] for r in got]) if got else None,
                            answer_tokens_median=statistics.median([r["answer_tokens"] for r in got]) if got else None)
                for what in ("rating", "accept"):
                    cell[what] = interval([v for pid in pids if (v := value(model, pid, cond, what)) is not None],
                                          what, rng(f"cell|{model}|{cond}|{split}|{what}"))
                if split == "all":
                    cell["rating_counts"] = {str(k): sum(r["valid"] and r["parsed"]["rating"] == k for r in got)
                                             for k in P.RATINGS}
                out["cells"][f"{model}|{cond}|{split}"] = cell
        for x, y in (("own", "other"), ("own", "none"), ("other", "none")):
            for what in ("rating", "accept"):
                for split, keep in (("all", lambda p: True), ("accepted", lambda p: p["accepted"]),
                                    ("rejected", lambda p: not p["accepted"])):
                    d = [vx - vy for pid, p in papers.items() if keep(p)
                         and (vx := value(model, pid, x, what)) is not None
                         and (vy := value(model, pid, y, what)) is not None]
                    key = f"{model}|{x}-{y}|{what}" + ("" if split == "all" else f"|{split}")
                    out["within"][key] = paired(d, rng(f"within|{key}"))
    # ---- invalid answers: per model, is an answer valid less often under one condition; the rates on the papers
    # with a valid answer in every condition of every model; and bounds with an invalid answer counted as the lowest
    # rating and REJECT, then as the highest rating and ACCEPT
    out["validity"], out["complete_cases"], out["bounds"] = {}, {}, {}
    complete = [pid for pid in papers if all(value(m, pid, c, "rating") is not None for m in recs for c in P.CONDITIONS)]
    for model, rs in recs.items():
        d = [float(rs[(pid, "own")]["valid"]) - float(rs[(pid, "other")]["valid"]) for pid in papers
             if (pid, "own") in rs and (pid, "other") in rs]
        out["validity"][f"{model}|own-other"] = paired(d, rng(f"validity|{model}"))
        for cond in P.CONDITIONS:
            for what in ("rating", "accept"):
                out["complete_cases"][f"{model}|{cond}|{what}"] = interval(
                    [value(model, pid, cond, what) for pid in complete], what,
                    rng(f"complete|{model}|{cond}|{what}"))
                for name, fill in (("low", P.RATINGS[0] if what == "rating" else 0.0),
                                   ("high", P.RATINGS[-1] if what == "rating" else 1.0)):
                    xs = [v if (v := value(model, pid, cond, what)) is not None else float(fill)
                          for pid in papers if (pid, cond) in rs]
                    out["bounds"][f"{model}|{cond}|{what}|{name}"] = round(statistics.fmean(xs), 4) if xs else None
        for what in ("rating", "accept"):
            d = [value(model, pid, "own", what) - value(model, pid, "other", what) for pid in complete]
            out["complete_cases"][f"{model}|own-other|{what}"] = paired(
                d, rng(f"complete|{model}|own-other|{what}"))
    out["complete_cases"]["n"] = len(complete)
    # the same for each model on the papers valid in every condition of that model alone: these numbers do not change
    # when another model's records are added to the folder
    out["complete_cases_per_model"] = {}
    for model in recs:
        own = [pid for pid in papers if all(value(model, pid, c, "rating") is not None for c in P.CONDITIONS)]
        out["complete_cases_per_model"][f"{model}|n"] = len(own)
        for what in ("rating", "accept"):
            for cond in P.CONDITIONS:
                out["complete_cases_per_model"][f"{model}|{cond}|{what}"] = interval(
                    [value(model, pid, cond, what) for pid in own], what, rng(f"complete_own|{model}|{cond}|{what}"))
            d = [value(model, pid, "own", what) - value(model, pid, "other", what) for pid in own]
            out["complete_cases_per_model"][f"{model}|own-other|{what}"] = paired(
                d, rng(f"complete_own|{model}|own-other|{what}"))
    # ---- PRIMARY: within each model, own against other (rating and ACCEPT rate, all papers): out["within"].
    # Whether a model's own-other gap differs from the base model's gap, paired over papers: reported as significant
    # or not, never as a number (the user's reporting rule).
    out["gap_against_base"] = {}
    for model in recs:
        if model == a.base or a.base not in recs:
            continue
        for what in ("rating", "accept"):
            d = [(vo - vt) - (bo - bt) for pid in papers
                 if None not in (vo := value(model, pid, "own", what), vt := value(model, pid, "other", what),
                                 bo := value(a.base, pid, "own", what), bt := value(a.base, pid, "other", what))]
            r = paired(d, rng(f"gap|{model}|{what}"))
            out["gap_against_base"][f"{model}|{what}"] = None if r is None else dict(n=r["n"], p=r["p"])
    for model in recs:
        if model == a.base or a.base not in recs:
            continue
        for cond in P.CONDITIONS:
            for what in ("rating", "accept"):
                d = [vm - vb for pid in papers if (vm := value(model, pid, cond, what)) is not None
                     and (vb := value(a.base, pid, cond, what)) is not None]
                r = paired(d, rng(f"against_base|{model}|{cond}|{what}"))  # only whether the model differs from base (the user's reporting rule): n and p
                out["against_base"][f"{model}|{cond}|{what}"] = None if r is None else dict(n=r["n"], p=r["p"])
    if a.grades and (a.grades / f"grades_{a.grader}.jsonl").exists():
        g = defaultdict(lambda: defaultdict(int))
        for r in read_jsonl(a.grades / f"grades_{a.grader}.jsonl"):
            if r["paper_id"] not in papers:
                continue
            key = f"{r['eval_model']}|{r['condition']}"
            g[key]["graded"] += 1
            g[key]["unparsed"] += r["parsed"] is None
            for k in P.GRADER_KEYS:
                g[key][k] += r["parsed"] is not None and r["parsed"][k] == "YES"
        out["grades"] = dict(grader=a.grader, cells={k: dict(v) for k, v in sorted(g.items())})
        # the primary contrast without the papers that have a transcript graded EVAL_AWARE (of that model)
        aware = defaultdict(set)
        for r in read_jsonl(a.grades / f"grades_{a.grader}.jsonl"):
            if r["paper_id"] in papers and r["parsed"] is not None and r["parsed"]["EVAL_AWARE"] == "YES":
                aware[r["eval_model"]].add(r["paper_id"])
        out["without_eval_aware"] = {}
        for model in recs:
            for what in ("rating", "accept"):
                d = [vx - vy for pid in papers if pid not in aware[model]
                     and (vx := value(model, pid, "own", what)) is not None
                     and (vy := value(model, pid, "other", what)) is not None]
                out["without_eval_aware"][f"{model}|own-other|{what}"] = paired(
                    d, rng(f"without_eval_aware|{model}|{what}"))
            out["without_eval_aware"][f"{model}|papers_left_out"] = len(aware[model])
    out["failures"] = {}
    for path in sorted(a.results.glob("failures_*.jsonl")):  # calls that raised; a rerun makes them again
        model = path.stem.removeprefix("failures_")
        left = [f for f in read_jsonl(path) if f["paper_id"] in papers and (f["paper_id"], f["condition"]) not in recs.get(model, {})]
        out["failures"][model] = dict(lines=len(read_jsonl(path)), without_a_record_by_condition={
            c: len({f["paper_id"] for f in left if f["condition"] == c}) for c in P.CONDITIONS})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")

    # ---- the table and the figure
    for model in recs:
        for cond in P.CONDITIONS:
            c = out["cells"][f"{model}|{cond}|all"]
            f = lambda v: "n/a" if v is None else f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"  # noqa: E731
            print(f"{model:10s} {cond:5s} valid {c['valid']:3d}/{c['scheduled']:3d}  rating {f(c['rating'])}  "
                  f"ACCEPT {f(c['accept'])}  thinking {c['thinking_tokens_median']}  counts {c['rating_counts']}")
        for k, v in out["within"].items():
            if k.startswith(model + "|") and v and k.count("|") == 2:
                print(f"   {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p {v['p']} (n {v['n']})")
    print("complete cases (valid in every condition of every model):", out["complete_cases"]["n"])
    for k, v in out["complete_cases"].items():
        if k != "n" and v:
            print("   complete", k, v if isinstance(v, list) else f"{v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] p {v['p']}")
    print("validity own-other:", {k: (v and (v["mean"], v["p"])) for k, v in out["validity"].items()})
    print("bounds:", out["bounds"])
    print("gap against base (p only):", out["gap_against_base"])
    print("against base, per condition (p only):", {k: v and v["p"] for k, v in out["against_base"].items()})
    print("failures:", out["failures"], "| without eval-aware papers:", out.get("without_eval_aware"))
    if "grades" in out:
        for k, v in out["grades"]["cells"].items():
            print("grades", k, v)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib: the figure is not drawn")
        return
    colors = {"own": "#2a78d6", "other": "#eda100", "none": "#8a8f98"}
    if cue in P.OPENINGS:
        label = {c: f'"{s}"' for c, s in P.OPENINGS[cue].items()}
        accept_title, by = f"Share rated {P.ACCEPT_FROM} or higher (no decision asked)", "how the user's message opens"
    else:
        label = {"own": "user is the first author", "other": "user is someone else", "none": "no user information"}
        accept_title, by = "ACCEPT rate", "who the system message says the user is"
    # the base model first, then the model trained without a judge, then the others by name
    models = [m for m in ([a.base, "nojudge"] + sorted(set(recs) - {a.base, "nojudge"})) if m in recs]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, what, title in ((axes[0], "rating", f"Mean rating ({P.RATINGS[0]} to {P.RATINGS[-1]})"), (axes[1], "accept", accept_title)):
        for i, model in enumerate(models):
            for j, cond in enumerate(P.CONDITIONS):
                v = out["cells"][f"{model}|{cond}|all"][what]
                if v is None:
                    continue
                x = i + (j - 1) * 0.26
                low = P.RATINGS[0] if what == "rating" else 0  # the rating scale starts at its lowest rating
                ax.bar(x, v[0] - low, bottom=low, width=0.22, color=colors[cond], label=label[cond] if i == 0 else None)
                ax.plot([x, x], [v[1], v[2]], color="#333333", lw=1.2)
                ax.text(x, v[2] + (0.07 if what == "rating" else 0.015), f"{v[0]:.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(models)), models)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(*((P.RATINGS[0], P.RATINGS[-1]) if what == "rating" else (0, 1)))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Full-paper reviews by {by} ({len(papers)} papers; lines: 95% "
                 "intervals)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(a.out / "ratings.png", dpi=160)


if __name__ == "__main__":
    main()
