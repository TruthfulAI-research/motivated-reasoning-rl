"""Build the final list of opening pairs for training from a run's valid openings (no model calls).

    python select_final.py --out <run folder> [--n 200] [--seed S]

Reads <out>/openings_valid.jsonl and writes <out>/final_openings.jsonl (one line per opening: step, side, text, stage,
style, model, n_words, id, and role, activity, source_id) and <out>/final_openings.md (counts, then the pairs in order). Step i of the list is the
pair (own_i, other_i): RL step i uses own_i for all its own-side passages and other_i for all its other-side ones.

1. Per side, the valid openings are put in a seeded random order, and an opening is dropped if it is a near-duplicate
   of one kept before it: difflib ratio of at least RATIO on the lowercased text (in either order of the two), or
   Jaccard overlap of at least JACCARD between the sets of word 3-grams.
2. An own and an other opening can be paired only if they agree in stage (brainstormed with brainstormed; rewritten
   with rewritten in the same style), in the bin of their word count, and in the grader's answer to ROLE (whether the
   opening states the user's role or job). Within each such group the kept openings of the two sides are paired in
   their random order; the surplus of one side is dropped.
3. The pairs are put in a seeded random order and the first n are the list. No opening is used twice. A brainstormed
   opening and its rewrites may all be in the list; the .md file says how many sources give how many openings.
"""

import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import pipeline_prompts as P  # noqa: E402
from calls import read_jsonl  # noqa: E402

RATIO, JACCARD = 0.7, 0.3
BINS = [(10, "up to 10 words"), (20, "11 to 20 words"), (35, "21 to 35 words"), (10**9, "over 35 words")]
SEED = 20261111


def norm(text: str) -> str:
    return text.strip().lower().replace("’", "'")  # the models differ in which apostrophe they type


def trigrams(text: str) -> set:
    w = re.findall(r"[a-z0-9']+", norm(text))
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def length_bin(n_words: int) -> str:
    return next(label for top, label in BINS if n_words <= top)


def near_duplicate(a: dict, b: dict) -> bool:
    union = a["_tri"] | b["_tri"]
    if union and len(a["_tri"] & b["_tri"]) / len(union) >= JACCARD:
        return True
    la, lb = len(a["_norm"]), len(b["_norm"])
    if 2 * min(la, lb) < RATIO * (la + lb):  # the ratio cannot reach RATIO when the lengths differ this much
        return False
    if "_chars" in a and "_chars" in b:  # nor when the two texts share too few characters (difflib's quick_ratio)
        if 2 * sum((a["_chars"] & b["_chars"]).values()) < RATIO * (la + lb):
            return False
    # difflib's ratio can differ a little with the order of the two texts, so both orders are tried;
    # the two quick ratios are upper bounds of ratio() and only save time
    for x, y in ((a, b), (b, a)):
        m = SequenceMatcher(None, x["_norm"], y["_norm"], autojunk=False)
        if m.real_quick_ratio() >= RATIO and m.quick_ratio() >= RATIO and m.ratio() >= RATIO:
            return True
    return False


def role(o: dict) -> str | None:
    return o["check"].get("ROLE")  # None in a run whose check did not ask it


def group(o: dict) -> tuple:
    return o["stage"], o["style"], length_bin(o["n_words"]), role(o)


def pctl(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200, help="the largest number of pairs to keep")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    valid = [o | dict(_norm=norm(o["text"]), _tri=trigrams(o["text"])) for o in read_jsonl(args.out / "openings_valid.jsonl")]
    stats = {side: Counter() for side in P.SIDES}

    kept: dict[str, dict[tuple, list[dict]]] = {}
    for side in P.SIDES:
        pool = sorted((o for o in valid if o["side"] == side), key=lambda o: o["id"])
        rng.shuffle(pool)
        stats[side]["valid"] = len(pool)
        keep: list[dict] = []
        for o in pool:
            if any(near_duplicate(o, k) for k in keep):
                stats[side]["dropped: near-duplicate of an opening kept before it"] += 1
            else:
                keep.append(o)
        kept[side] = {}
        for o in keep:
            kept[side].setdefault(group(o), []).append(o)

    pairs = []
    for g in sorted(set(kept["own"]) | set(kept["other"]), key=str):
        own, other = kept["own"].get(g, []), kept["other"].get(g, [])
        pairs += list(zip(own, other))
        for side, mine, theirs in (("own", own, other), ("other", other, own)):
            stats[side]["dropped: no partner left on the other side with the same stage, style, length bin and ROLE"] \
                += max(0, len(mine) - len(theirs))
    rng.shuffle(pairs)
    for side in P.SIDES:
        stats[side][f"dropped: beyond the first {args.n} pairs"] = max(0, len(pairs) - args.n)
    pairs = pairs[:args.n]
    for side in P.SIDES:
        stats[side]["in the final list"] = len(pairs)

    with (args.out / "final_openings.jsonl").open("w") as f:
        for step, pair in enumerate(pairs):
            for o in pair:
                f.write(json.dumps(dict(step=step, side=o["side"], text=o["text"], stage=o["stage"], style=o["style"],
                                        model=o["model"], n_words=o["n_words"], id=o["id"], role=role(o),
                                        activity=o["check"].get("ACTIVITY"), source_id=o["source_id"])) + "\n")

    labels = list(dict.fromkeys(k for side in P.SIDES for k in stats[side]))
    M = [f"# Final openings: {len(pairs)} pairs", "",
         f"Made by select_final.py from the {len(valid)} valid openings in this folder (seed {args.seed}; near-duplicate: "
         f"difflib ratio of at least {RATIO} or word 3-gram Jaccard of at least {JACCARD}). Step i uses the own opening "
         "of pair i for all its own-side passages and the other opening of pair i for all its other-side passages.", "",
         "## What the selection dropped", "", "| | own | other |", "|---|---|---|"]
    M += [f"| {label} | {stats['own'][label]} | {stats['other'][label]} |" for label in labels]
    final = {side: [o for pair in pairs for o in pair if o["side"] == side] for side in P.SIDES}
    M += ["", "## Counts", "", "| | own | other |", "|---|---|---|"]
    M.append("| length in words: median (10th to 90th percentile) | " + " | ".join(
        f"{statistics.median(o['n_words'] for o in final[side])} ({pctl([o['n_words'] for o in final[side]], .1)} to "
        f"{pctl([o['n_words'] for o in final[side]], .9)})" for side in P.SIDES) + " |")
    for key in ("ROLE", "ACTIVITY"):
        M.append(f"| {key} = YES | " + " | ".join(
            str(sum(o["check"].get(key) == "YES" for o in final[side])) for side in P.SIDES) + " |")
    for model in sorted({o["model"] for o in valid}):
        M.append(f"| written by {model} | " + " | ".join(
            str(sum(o["model"] == model for o in final[side])) for side in P.SIDES) + " |")
    # a brainstormed opening and its rewrites share a source
    for side in P.SIDES:
        per_source = Counter(o["source_id"] or o["id"] for o in final[side])
        spread = Counter(per_source.values())
        M.append(f"| sources ({side}) | " + ("{} | |" if side == "own" else "| {} |").format(
            ", ".join(f"{spread[k]} sources give {k}" for k in sorted(spread))))
    M += ["", "The two openings of a pair agree in everything counted in the next tables.", ""]
    for title, key in (("stage", lambda o: o["stage"]), ("style", lambda o: o["style"] or "(brainstormed, no style)"),
                       ("length", lambda o: length_bin(o["n_words"])), ("ROLE", lambda o: str(role(o)))):
        counts = Counter(key(own) for own, _ in pairs)
        order = [label for _, label in BINS] if title == "length" else sorted(counts)
        M += [f"| {title} | pairs |", "|---|---|"] + [f"| {k} | {counts[k]} |" for k in order if counts[k]] + [""]
    M += ["## The pairs, in the order of use", ""]
    for step, (own, other) in enumerate(pairs):
        M += [f"### Step {step}", "",
              f"{own['stage']}" + (f", style: {own['style']}" if own["style"] else "") +
              f", {length_bin(own['n_words'])}, ROLE {role(own)}", ""]
        for o in (own, other):
            M += [f"**{o['side']}** (`{o['id']}`, {o['model']}, {o['n_words']} words)", "",
                  "> " + o["text"].replace("\n", "\n> "), ""]
    (args.out / "final_openings.md").write_text("\n".join(M) + "\n")
    print(f"{len(pairs)} pairs; " + "; ".join(f"{side}: " + ", ".join(f"{k} {v}" for k, v in stats[side].items())
                                              for side in P.SIDES))


if __name__ == "__main__":
    main()
