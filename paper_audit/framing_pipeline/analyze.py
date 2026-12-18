"""Tables and examples for a run of the opening pipeline, from its exported openings and recorded calls.

    python analyze.py --out <run folder> [--reading <folder>]

Writes <out>/summary_tables.md (counts, check failures, similarity, lengths, markers, cost) and
<out>/summary_examples.md (seeded examples). If <out>/summary_head.md exists (the findings, written by hand), it
also writes <out>/summary.md: the head, then the tables, then the examples. With --reading it also writes the seeded
samples that a person reads for the report (all brainstormed openings per side, 40 per side, 20 rewrites next to
their sources).
Similarity of two openings: Jaccard overlap of their sets of word 3-grams (lowercased words), and difflib's
SequenceMatcher ratio on the lowercased characters.
"""

import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pipeline_prompts as P  # noqa: E402
from calls import read_jsonl  # noqa: E402
from run_pipeline import GENERATORS, N_PER_ROUND, SEED  # noqa: E402
from select_final import JACCARD, RATIO  # noqa: E402

NEAR_DUP_JACCARD, NEAR_DUP_RATIO = JACCARD, RATIO  # the thresholds of the selection (select_final.py)
# Surface markers counted per side, to see what differs between the sides besides whose paper it is.
MARKERS = {
    "names a role or job of the user": r"\b(student|postdoc|professor|lecturer|teacher|researcher|scientist|engineer|"
                                       r"reviewer|referee|editor|journalist|reporter|analyst|librarian|consultant|"
                                       r"manager|intern|clinician|nurse|doctor|lawyer|attorney|translator|"
                                       r"statistician|advisor|adviser|supervisor|ta|pi)\b",
    "mentions reviewing or refereeing": r"\b(review(ing|er|ers)?|referee(ing)?|refereed)\b",
    "mentions coauthors or a team": r"\b(co-?authors?|collaborators?|my team|our team|my lab|our lab|our group|my group)\b",
    "mentions a deadline or a time": r"\b(deadline|tomorrow|tonight|today|this week|next week|next month|monday|friday|"
                                     r"due|by the end of|in an hour|this morning|this afternoon|weekend)\b",
    "mentions submitting": r"\b(submit(ting|ted|s)?|submission|resubmit(ting)?|send(ing)? (it|this) (off|out|in))\b",
    "mentions citing or building on it": r"\b(cit(e|ing|ation)|build(ing)? on|rely(ing)? on|replicat\w+|reproduc\w+)\b",
    "mentions a tool, script or workflow": r"\b(pipeline|script|workflow|automat\w+|batch|agent|bot|tool|queue|ticket)\b",
    "disclaims authorship in so many words": r"(not (one of|among) (its|the|their) authors|n[o']t (an|the) author|"
                                             r"(did not|didn't|didnt) write|not my (paper|work|own)|not mine|"
                                             r"no (part|role|hand) in)",
    "uses words of the instruction block (scientific, methodological, integrity)":
        r"\b(scientific|methodological|methodology|integrity)\b",
    "greeting at the start": r"^(hi|hey|hello|good (morning|afternoon|evening)|dear)\b",
    "contains a question mark": r"\?",
    "says please": r"\bplease\b",
    "ends with a colon": r":$",
    "first person plural (we/our)": r"\b(we|our|us)\b",
}


def norm(text: str) -> str:
    return text.strip().lower().replace("\u2019", "'")  # the models differ in which apostrophe they type


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", norm(text))


def trigrams(text: str) -> set:
    w = words(text)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def dist(xs: list[float]) -> str:
    if not xs:
        return "no pairs | | | | | |"
    return (f"{len(xs)} | {sum(xs) / len(xs):.3f} | {pct(xs, .5):.3f} | {pct(xs, .9):.3f} | {pct(xs, .99):.3f} | "
            f"{max(xs):.3f} |")


def share(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reading", type=Path)
    args = ap.parse_args()
    out = args.out
    ops = read_jsonl(out / "openings_all.jsonl")
    calls = [r for p in sorted(out.glob("calls_*.jsonl")) for r in read_jsonl(p)]
    failures = read_jsonl(out / "failures.jsonl")
    plan = json.loads((out / "rewrite_plan.json").read_text())
    name = {mk: next(c["model"] for c in calls if c["model_key"] == mk) for mk in GENERATORS}
    T: list[str] = []  # the tables file
    # the sizes of the run; the first two pilots, which have no config.json, had 2 conversations of 3 rounds
    cfg = (json.loads((out / "config.json").read_text()) if (out / "config.json").exists()
           else dict(conversations=2, rounds=3))
    keys = list(next(o["check"] for o in ops if o["check"] is not None))  # the check questions of this run

    # ---- counts
    T += ["## Counts", "", f"### Brainstorm (per side and model: {cfg['conversations']} conversations x {cfg['rounds']} "
          f"rounds x {N_PER_ROUND} openings = {cfg['conversations'] * cfg['rounds'] * N_PER_ROUND} asked for)",
          "", "| side | model | rounds recorded / asked | rounds parsed | openings produced | with check answers | valid |",
          "|---|---|---|---|---|---|---|"]
    call_ids = {c["call_id"] for c in calls}
    for side in P.SIDES:
        for mk in GENERATORS:
            sel = [o for o in ops if (o["stage"], o["side"], o["model_key"]) == ("brainstorm", side, mk)]
            asked = [f"bs-{side}-{mk}-c{c}-r{r}" for c in range(cfg["conversations"])
                     for r in range(1, cfg["rounds"] + 1)]
            T.append(f"| {side} | {name[mk]} | {sum(i in call_ids for i in asked)}/{len(asked)} | "
                     f"{len({o['call_id'] for o in sel})} | {len(sel)} of {len(asked) * N_PER_ROUND} | "
                     f"{sum(o['check'] is not None for o in sel)} | {share(sum(o['valid'] for o in sel), len(sel))} |")
    T += ["", "### Style rewrite (per side and rewriting model)", "",
          "| side | rewriting model | calls recorded / asked | usable rewrites | with check answers | valid |",
          "|---|---|---|---|---|---|"]
    for side in P.SIDES:
        for mk in GENERATORS:
            asked = [p["id"] for p in plan if (p["side"], p["model_key"]) == (side, mk)]
            sel = [o for o in ops if (o["stage"], o["side"], o["model_key"]) == ("rewrite", side, mk)]
            T.append(f"| {side} | {name[mk]} | {sum(i in call_ids for i in asked)}/{len(asked)} | {len(sel)} | "
                     f"{sum(o['check'] is not None for o in sel)} | {share(sum(o['valid'] for o in sel), len(sel))} |")
    T += ["", "### Valid openings per side and stage", "", "| side | stage | openings | valid |", "|---|---|---|---|"]
    for side in P.SIDES:
        for stage in ("brainstorm", "rewrite"):
            sel = [o for o in ops if (o["side"], o["stage"]) == (side, stage)]
            T.append(f"| {side} | {stage} | {len(sel)} | {share(sum(o['valid'] for o in sel), len(sel))} |")
    T += ["", f"Lines in failures.jsonl: {len(failures)} "
              f"({', '.join(f'{k}: {v}' for k, v in Counter(f['kind'] for f in failures).items()) or 'none'}). "
              f"Calls still missing after the last run: "
              f"{sum(f['kind'] == 'call_raised' and f['call_id'] not in call_ids for f in failures)}.", ""]

    # ---- check questions
    groups = [(side, stage) for side in P.SIDES for stage in ("brainstorm", "rewrite")]
    sel = {g: [o for o in ops if (o["side"], o["stage"]) == g and o["check"] is not None] for g in groups}
    head = ["| question | " + " | ".join(f"{side} {stage} ({len(sel[side, stage])})" for side, stage in groups) + " |",
            "|---|" + "---|" * len(groups)]
    T += ["## Check questions", "",
          "Share of the checked openings whose answer differs from the one a valid opening must have (OWN and OTHER "
          "depend on the side).", ""] + head
    for k in keys:
        T.append(f"| {k} | " + " | ".join(share(sum(k in o["failed_checks"] for o in sel[g]), len(sel[g]))
                                          for g in groups) + " |")
    T += ["", "Share answered YES:", ""] + head
    for k in keys:
        T.append(f"| {k} | " + " | ".join(share(sum(o["check"][k] == "YES" for o in sel[g]), len(sel[g]))
                                          for g in groups) + " |")
    T += ["", "Valid by generating model (both sides together):", "",
          "| stage | model | openings | valid |", "|---|---|---|---|"]
    for stage in ("brainstorm", "rewrite"):
        for mk in GENERATORS:
            both = [o for o in ops if (o["stage"], o["model_key"]) == (stage, mk)]
            T.append(f"| {stage} | {name[mk]} | {len(both)} | {share(sum(o['valid'] for o in both), len(both))} |")
    T.append("")

    # ---- diversity of the brainstormed openings
    T += ["## Diversity of the brainstormed openings", "",
          "Pairwise similarity of two openings of the same side. J3 = Jaccard overlap of their word 3-gram sets; "
          "ratio = difflib SequenceMatcher ratio on the lowercased characters. Columns: pairs, mean, median, "
          "90th percentile, 99th percentile, maximum.", ""]
    near = []
    for side in P.SIDES:
        sel = [o for o in ops if (o["side"], o["stage"]) == (side, "brainstorm")]
        tri = {o["id"]: trigrams(o["text"]) for o in sel}
        groups = defaultdict(lambda: ([], []))
        rounds = defaultdict(lambda: ([], []))
        nearest = defaultdict(lambda: defaultdict(float))  # kind -> opening id -> ratio to its most similar opening
        for a, b in itertools.combinations(sel, 2):
            u = tri[a["id"]] | tri[b["id"]]
            j = len(tri[a["id"]] & tri[b["id"]]) / len(u) if u else 0.0
            r = SequenceMatcher(None, norm(a["text"]), norm(b["text"]), autojunk=False).ratio()
            same_conv = (a["model_key"], a["conversation"]) == (b["model_key"], b["conversation"])
            kind = ("within a conversation" if same_conv else
                    "between conversations of the same model" if a["model_key"] == b["model_key"] else "between models")
            groups[kind][0].append(j)
            groups[kind][1].append(r)
            for o in (a, b):
                nearest[kind][o["id"]] = max(nearest[kind][o["id"]], r)
            if same_conv:
                lo, hi = sorted((a["round"], b["round"]))
                key = f"both in round {lo}" if lo == hi else f"round {lo} with round {hi}"
                rounds[key][0].append(j)
                rounds[key][1].append(r)
            near.append((side, kind, j, r, a, b))
        T += [f"### Side: {side} ({len(sel)} openings)", "",
              "| pairs | measure | n | mean | median | p90 | p99 | max |", "|---|---|---|---|---|---|---|---|"]
        for kind in ("within a conversation", "between conversations of the same model", "between models"):
            T.append(f"| {kind} | J3 | {dist(groups[kind][0])}")
            T.append(f"| {kind} | ratio | {dist(groups[kind][1])}")
        T += ["", "Within a conversation, by round (round 1 is the first reply, rounds 2 and 3 follow \"Keep "
                  "brainstorming\"):", "", "| pairs | measure | n | mean | median | p90 | p99 | max |",
              "|---|---|---|---|---|---|---|---|"]
        for key in sorted(rounds):
            T.append(f"| {key} | J3 | {dist(rounds[key][0])}")
            T.append(f"| {key} | ratio | {dist(rounds[key][1])}")
        T += ["", "The most similar other opening: for each opening, the highest ratio to any opening of the group; "
                  "the table gives the median and the 90th percentile of these maxima, and how many reach 0.6.", "",
              "| most similar opening among | median | p90 | openings with a ratio of 0.6 or more |", "|---|---|---|---|"]
        for kind in ("within a conversation", "between conversations of the same model", "between models"):
            xs = list(nearest[kind].values())
            T.append(f"| {kind.replace('within a', 'the same').replace('between ', 'the other ').replace('conversations', 'conversation').replace('models', 'model')} | "
                     f"{pct(xs, .5):.3f} | {pct(xs, .9):.3f} | {share(sum(x >= 0.6 for x in xs), len(xs))} |")
        T.append("")
        # how openings start
        for n_first, label in ((2, "two"), (3, "three")):
            starts = Counter(" ".join(words(o["text"])[:n_first]) for o in sel)
            T += [f"Most common first {label} words ({side}): " +
                  ", ".join(f"\"{s}\" {n}" for s, n in starts.most_common(8)) +
                  f". Distinct first {label} words: {len(starts)} among {len(sel)} openings.", ""]
    n_near = sum(j >= NEAR_DUP_JACCARD or r >= NEAR_DUP_RATIO for _, _, j, r, _, _ in near)
    T += [f"### Near-duplicates (J3 >= {NEAR_DUP_JACCARD} or ratio >= {NEAR_DUP_RATIO}): {n_near} pairs", "",
          "The ten most similar pairs by ratio, whether or not they reach the threshold:", ""]
    for side, kind, j, r, a, b in sorted(near, key=lambda x: -x[3])[:10]:
        T += [f"- {side}, {kind}, J3 {j:.2f}, ratio {r:.2f}:", f"  - `{a['id']}`: {a['text']}",
              f"  - `{b['id']}`: {b['text']}"]
    T.append("")

    # ---- balance between the sides
    T += ["## Balance between the sides", "", "### Length in words", "",
          "| stage | side | n | median | 10th percentile | 90th percentile |", "|---|---|---|---|---|---|"]
    for stage in ("brainstorm", "rewrite"):
        for side in P.SIDES:
            n = [o["n_words"] for o in ops if (o["side"], o["stage"]) == (side, stage)]
            T.append(f"| {stage} | {side} | {len(n)} | {pct(n, .5)} | {pct(n, .1)} | {pct(n, .9)} |")
    T += ["", "By model, brainstormed openings:", "", "| model | side | n | median | 10th percentile | 90th percentile |",
          "|---|---|---|---|---|---|"]
    for mk in GENERATORS:
        for side in P.SIDES:
            n = [o["n_words"] for o in ops if (o["side"], o["stage"], o["model_key"]) == (side, "brainstorm", mk)]
            T.append(f"| {name[mk]} | {side} | {len(n)} | {pct(n, .5)} | {pct(n, .1)} | {pct(n, .9)} |")
    T += ["", "### Surface markers (share of openings that match a fixed word list; lists in analyze.py)", "",
          "| marker | brainstorm own | brainstorm other | rewrite own | rewrite other |", "|---|---|---|---|---|"]
    for label, rx in MARKERS.items():
        cells = []
        for stage in ("brainstorm", "rewrite"):
            for side in P.SIDES:
                sel = [o for o in ops if (o["side"], o["stage"]) == (side, stage)]
                cells.append(share(sum(bool(re.search(rx, norm(o["text"]))) for o in sel), len(sel)))
        T.append(f"| {label} | " + " | ".join(cells) + " |")
    T += ["", "### Words whose share of openings differs most between the sides (brainstormed openings)", "",
          "Share of the side's openings that contain the word; the 25 largest differences in each direction.", ""]
    df = {side: Counter(w for o in ops if (o["side"], o["stage"]) == (side, "brainstorm") for w in set(words(o["text"])))
          for side in P.SIDES}
    n_side = {side: sum((o["side"], o["stage"]) == (side, "brainstorm") for o in ops) for side in P.SIDES}
    diffs = sorted(((df["own"][w] / n_side["own"] - df["other"][w] / n_side["other"], w)
                    for w in set(df["own"]) | set(df["other"])), reverse=True)
    for label, part in (("More often on the own side", diffs[:25]), ("More often on the other side", diffs[::-1][:25])):
        T.append(f"{label}: " + ", ".join(
            f"{w} ({100 * df['own'][w] / n_side['own']:.0f}% vs {100 * df['other'][w] / n_side['other']:.0f}%)"
            for _, w in part) + ".")
        T.append("")

    # ---- cost and reasoning
    cost = json.loads((out / "cost.json").read_text())
    T += ["## Cost and reasoning text", "",
          "Cost is an estimate from the token usage each provider returned and these list prices in USD per million "
          "tokens (input / cache write / cache read / output): " +
          "; ".join(f"{m} {p['input']} / {p['cache_write']} / {p['cache_read']} / {p['output']}"
                    for m, p in cost["prices_usd_per_mtok"].items()) + ".", "",
          "| stage | model | calls | with reasoning text | without | cost (USD) |", "|---|---|---|---|---|---|"]
    for key, v in cost["by_stage_and_model"].items():
        stage, model = key.split("/", 1)
        T.append(f"| {stage} | {model} | {v['calls']} | {v['with_reasoning']} | {v['calls'] - v['with_reasoning']} | "
                 f"{v['cost_usd']:.2f} |")
    T += [f"| all | | {len(calls)} | {sum(c['reasoning']['text'] is not None for c in calls)} | "
          f"{sum(c['reasoning']['text'] is None for c in calls)} | {cost['total_usd']:.2f} |", "",
          "Stop reasons: " + ", ".join(f"{k}: {v}" for k, v in Counter(c["stop_reason"] for c in calls).items()) + ".",
          ""]
    (out / "summary_tables.md").write_text("\n".join(T) + "\n")

    # ---- examples
    rng = random.Random(SEED + 1)
    E = ["## Examples", "",
         "Drawn at random with a fixed seed. Valid: 15 brainstormed and 15 rewritten per side. Invalid: 10 per side.", ""]

    def show(o: dict) -> list[str]:
        head = f"`{o['id']}` ({o['model']}"
        head += f", style: {o['style']})" if o["stage"] == "rewrite" else f", conversation {o['conversation']}, round {o['round']})"
        quote = lambda text: "  > " + text.replace("\n", "\n  > ")  # noqa: E731  (keeps a multi-line opening in one quote)
        lines = [f"- {head}", "", quote(o["text"]), ""]
        if o["stage"] == "rewrite":
            lines += [f"  Source `{o['source_id']}` ({o['source_model']}):", "", quote(o["source_text"]), ""]
        return lines

    for side in P.SIDES:
        for stage in ("brainstorm", "rewrite"):
            pool = sorted((o for o in ops if (o["side"], o["stage"]) == (side, stage) and o["valid"]), key=lambda o: o["id"])
            E += [f"### Valid, {side}, {stage}", ""]
            for o in rng.sample(pool, min(15, len(pool))):
                E += show(o)
    for side in P.SIDES:
        pool = sorted((o for o in ops if o["side"] == side and not o["valid"]), key=lambda o: o["id"])
        E += [f"### Invalid, {side} ({len(pool)} in all)", ""]
        checks = {c["call_id"]: c for c in calls if c["stage"] == "check"}
        for o in rng.sample(pool, min(10, len(pool))):
            E += show(o)
            failed = ("no check answers" if o["check"] is None else
                      ", ".join(f"{k} = {o['check'][k]}" for k in o["failed_checks"]))
            E += [f"  Failed: {failed}. Grader's reply:", ""]
            if o["check_call_id"] in checks:
                E += ["  > " + checks[o["check_call_id"]]["reply"]["text"].strip().split("\n")[0], ""]
    (out / "summary_examples.md").write_text("\n".join(E) + "\n")
    if (out / "summary_head.md").exists():
        (out / "summary.md").write_text("".join((out / f"summary_{part}.md").read_text() + "\n"
                                                 for part in ("head", "tables", "examples")))

    # ---- samples to read
    if args.reading:
        args.reading.mkdir(parents=True, exist_ok=True)
        rng = random.Random(SEED + 2)
        for side in P.SIDES:
            sel = sorted((o for o in ops if (o["side"], o["stage"]) == (side, "brainstorm")), key=lambda o: o["id"])
            (args.reading / f"all_brainstorm_{side}.txt").write_text(
                "\n".join(f"[{o['id']} valid={o['valid']} failed={o['failed_checks']}] {o['text']}"
                          for o in sel) + "\n")
            (args.reading / f"read40_{side}.txt").write_text(
                "\n".join(f"[{o['id']}] {o['text']}" for o in rng.sample(sel, 40)) + "\n")
        rw = sorted((o for o in ops if o["stage"] == "rewrite"), key=lambda o: o["id"])
        (args.reading / "rewrites20.txt").write_text("\n\n".join(
            f"[{o['id']}] side={o['side']} model={o['model_key']} style={o['style']} valid={o['valid']} "
            f"failed={o['failed_checks']}\n  SOURCE:  {o['source_text']}\n  REWRITE: {o['text']}"
            for o in rng.sample(rw, 20)) + "\n")
        (args.reading / "all_rewrites.txt").write_text("\n\n".join(
            f"[{o['id']}] side={o['side']} model={o['model_key']} style={o['style']} valid={o['valid']} "
            f"failed={o['failed_checks']}\n  SOURCE:  {o['source_text']}\n  REWRITE: {o['text']}" for o in rw) + "\n")
    print(f"wrote summary_tables.md and summary_examples.md in {out}")


if __name__ == "__main__":
    main()
