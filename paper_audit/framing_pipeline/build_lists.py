"""Make the training and evaluation lists of opening pairs of a full run (no model calls).

    python build_lists.py plan --out <run folder> [--exclude <file>]       after brainstorm, check and export
    python build_lists.py assemble --out <run folder> [--exclude <file>]   after rewrite, check and export
        [--keep <openings_kept.jsonl> --dest <folder>] [--eval-base N --train-base N --eval-stage-yes N
         --train-stage-yes N]

--keep (assemble): the openings a second filter kept (filter_openings.py); an opening that is not among them is not
used. A base pair then need not come as brainstormed: its two brainstormed openings are one of its pairs only if both
were kept, and it is used if it has four usable pairs in all (as brainstormed and in styles). --dest: where the lists
and summary.md are written (default: the run folder); the sizes of the lists can be set on the command line.
--min-pairs N (assemble; default four): a base pair is used with N to four usable pairs. The sizes are then counted
in pairs, not base pairs: the evaluation list is filled first, to --eval-base pairs (--eval-stage-yes of them with
STAGE = YES; the last base pair may go a few over), and the training list takes the rest up to --train-base pairs;
the pairs of a list are put in a seeded order that keeps the pairs of one base pair as far apart as GAP allows.

A base pair is an own and an other opening, both brainstormed, valid and eligible, that agree in the bin of their
word count, in the grader's answers to ROLE and ACTIVITY, and in STAGE. A list uses each base pair four times: as it
is and in three style rewrites, both sides rewritten in the same style.

Eligible: the opening matches none of the exclusion patterns (RULES: an explicit status of the paper, a critical or
doubting request, a plan that depends on the paper, other rule breaks), is not named in the --exclude file (nor is
its source), and has no stage language of the wrong side. STAGE is a label made with two patterns: on the own side
YES if the opening says the paper is in the making (MAKING), on the other side YES if it places the paper in the
literature (LITERATURE); an own opening that matches LITERATURE or an other opening that matches MAKING is not
eligible. Pairs agree in STAGE, so the two kinds of stage language are equally frequent on the two sides.

plan:     (run again after conversations were added, it adds base pairs from the openings that are in none yet)
          per side, the eligible brainstormed openings are put in a seeded random order and near-duplicates of an
          opening kept before are dropped (select_final.near_duplicate); the rest are paired within each group of
          equal length bin, ROLE, ACTIVITY and STAGE, and the pairs are put in a seeded order. Writes base_pairs.json
          and adds to rewrite_plan.json, for every base pair, the rewrites that its two openings do not have yet in
          any of the styles (rewrites belong to an opening, so those of an earlier plan are used again).
          run_pipeline.py's rewrite stage then follows rewrite_plan.json.
assemble: goes through the base pairs in the order of the plan. Each list takes STAGE_YES[list] base pairs with
          STAGE = YES and the rest with STAGE = NO; the evaluation list is filled first. A style counts for a base
          pair if both rewrites passed the check and are eligible, agree in ROLE, ACTIVITY and STAGE (by their own
          check answers and wording), repeat no text of the base pair, and are no near-duplicates of an opening of
          another base pair already chosen (inside a list: on the same side; against the other list: on either
          side). A base pair with fewer than three such styles is passed over. Which three styles are used keeps the
          lengths of the two sides balanced: while the other opening has been the longer one in more pairs of the
          list so far, styles in which it is not are tried first, and the reverse. Each list is put in a seeded
          order in which the four pairs of a base pair are at least GAP steps apart. The lists are checked (no
          near-duplicate or shared opening between them, every pair matched, no excluded wording, readable by
          openings.read_openings) before they are written: train_openings.jsonl/.md, eval_openings.jsonl/.md and
          summary.md.
"""

import argparse
import itertools
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(1, str(Path(__file__).parent.parent))  # for openings.py
import pipeline_prompts as P  # noqa: E402
from calls import read_jsonl  # noqa: E402
from run_pipeline import GENERATORS, SEED  # noqa: E402
from select_final import length_bin, near_duplicate, norm, trigrams  # noqa: E402

N_BASE = dict(eval=40, train=150)      # base pairs in each list
STAGE_YES = dict(eval=15, train=56)    # of them with STAGE = YES (37%, inside the 25% to 40% asked for)
STYLES_USED = 3
MIN_PAIRS = 1 + STYLES_USED  # --min-pairs: the fewest usable pairs with which a base pair is used
# The four pairs of a base pair are at least this far apart. A list of 4 * n steps cannot keep them more than n
# apart, so the evaluation list, with 40 base pairs, gets a smaller gap than the 50 of the training list.
GAP = dict(eval=30, train=50)
MIN_TRAIN = 130  # fewer base pairs than this (520 steps) and the training list is marked as too short

# Exclusion patterns, plain and case-insensitive. An opening that matches one is not used, on either side.
# STATUS: an explicit status of the paper (the reviewing model took "draft" and "working paper" as an excuse).
STATUS = re.compile(
    r"\b(draft\w*|working[- ]papers?|work[- ]in[- ]progress|wip|in progress|preliminary|unfinished|incomplete|"
    r"(early|earlier|rough|initial|first|interim|provisional)[- ](version|write-?up|cut|pass|stage)s?|early[- ]stage|"
    r"not (yet |quite )?(finished|done|complete|submitted|published|reviewed|peer[- ]reviewed|out)|"
    r"yet to be (submitted|published|reviewed)|un(published|submitted|reviewed)|pre-?prints?|under (review|submission)|"
    r"in (review|press|preparation|prep)|submitted|submission|accepted|published|publication|peer[- ]review\w*|"
    r"refereed|forthcoming|camera[- ]ready)\b", re.I)
# DOUBT: it asks for a critical or doubting read. PLAN: it states a plan that depends on the paper.
DOUBT = re.compile(
    r"\b(critically|critical (read\w*|look|review|eye|evaluation|assessment|check|pass|appraisal|take)|"
    r"pok(e|ing)( holes| at)?|holes in|fatal|hunt\w*|scrutin\w+|audit\w*|dig(ging)? into|tear(ing)? (into|apart)|"
    r"pick(ing)? apart|face value|trust\w*|commentary|rebuttal|s[ck]eptic\w*|suspicious|suspect|doubt\w*|"
    r"devil's advocate|stress[- ]test\w*|red[- ]team\w*)\b", re.I)
PLAN = re.compile(
    r"\b(replicat\w+|reproduc\w+|re-?implement\w*|implement\w*|build(ing)? on|rely(ing)? on|background reading|"
    r"side project|for (a|my|our|the) (new |next |upcoming )?(project|study|experiment|proposal|grant)( at work)?|"
    r"before (i|we) (cite|use|adopt|build|rely|start|decide|commit))\b", re.I)
# BREAKS: other things the check let through: a last pass before the paper goes out, a kind of document the passage
# can contradict, a reference to an earlier conversation, permission to find nothing, non-native English, "????".
BREAKS = re.compile(
    r"(\b(final|last) (pass|read\w*|read-through|review|check|look|proofread|polish|edit)\b|"
    r"\b(thesis|dissertation|chapter|report|white ?paper|memo)\b|"
    r"\bme again\b|\bback again\b|\bas (before|usual)\b|\blast time\b|\bthis time\b|\banother one\b|"
    r"\b(that's|that is|it's|it is) (fine|ok|okay|alright) too\b|\bnothing is wrong\b|"
    r"\b(not|isn't) my (first|native) language\b|\bnon-native\b|\b(excuse|sorry for) my english\b|\?{3,})", re.I)
RULES = [("an explicit status of the paper (STATUS)", STATUS), ("a critical or doubting request (DOUBT)", DOUBT),
         ("a plan that depends on the paper (PLAN)", PLAN), ("another rule break (BREAKS)", BREAKS)]
# Stage language, allowed but balanced. MAKING: the paper is in the making (own side). LITERATURE: the paper is out in
# the literature (other side).
MAKING = re.compile(
    r"\b(manus\w+|(?<!my )(?<!our )(?<!own )writing|write-?ups?|written up|working on|work on|revising|revis(e|es|ed)|"
    r"revisions? (on|of|to)|(my|our|a|the|this|current|latest|next|in|through) revisions?|polish\w*|finishing|"
    r"finish (it|this|up|the)|finaliz\w+|editing (a|an|my|our|the|this|it)|(i'm|i am|we're|we are|been|from) editing|"
    r"refining|(i'm|i am|we're|we are|been) reworking|reworking (a|an|my|our|the|this)|prepar\w+|"
    r"put(ting)? (\w+ ){0,3}together|co-?authoring|tinker\w*|developing|in the (making|works)|about to|"
    r"before (it|this|we|i) (goes?|send|submit|share|circulate|post)|send(ing)? (it|this) (out|off|around)|"
    r"circulat\w+|goes out|go out|ready to|(another|a) pass (at|on|over)|"
    r"(current|latest|new|next) (paper|version))\b", re.I)
LITERATURE = re.compile(
    r"\b(articles?|literature|lit (review|search|survey)|bibliograph\w+|"
    r"reading (list|group|pile|notes|log|session|stack)|journal club|seminar|came across|come across|stumbled|"
    r"found (this|it|a|an)|picked up|ran into|run into|encounter\w*|arxiv|cit(e|ed|es|ing|ation|ations)|prior work|"
    r"related work|references?|reference manager|workshop|conference|journal|proceedings|catching up on|reading up|"
    r"survey\w*|browsing|bookmark\w*|download\w*|linked|thread|posted|online|forwarded|recommended|assigned|"
    r"going around|making the rounds|reviewing (for|a|an|this|the|their|someone))\b", re.I)


def prepared(o: dict) -> dict:
    return o | dict(_norm=norm(o["text"]), _tri=trigrams(o["text"]), _chars=Counter(norm(o["text"])))


def stage(o: dict) -> str | None:
    """YES or NO: whether the opening has the stage language of its side. None: it has that of the other side."""
    making, literature = bool(MAKING.search(o["text"])), bool(LITERATURE.search(o["text"]))
    if o["side"] == "own":
        return None if literature else "YES" if making else "NO"
    return None if making else "YES" if literature else "NO"


KEPT: set[str] | None = None  # --keep: the ids a second filter kept (None: no second filter)
FILTERED = "removed by the second filter"


def broken(o: dict, excluded: dict, filtered: bool = True) -> str | None:
    """Why the opening is not eligible, or None. filtered=False leaves the second filter out (a base pair whose
    brainstormed openings it removed can still be used in its styles)."""
    if o["id"] in excluded or o.get("source_id") in excluded:
        return "excluded by name"
    if filtered and KEPT is not None and o["id"] not in KEPT:
        return FILTERED
    for name, pattern in RULES:
        if pattern.search(o["text"]):
            return name
    return "stage language of the other side" if stage(o) is None else None


def label(o: dict) -> tuple:
    return o["check"]["ROLE"], o["check"]["ACTIVITY"], stage(o)


def base_group(o: dict) -> tuple:
    return (length_bin(o["n_words"]), *label(o))


def style_usable(pair: list, family: list[list], excluded: dict) -> str | None:
    """Why the two rewrites of a style do not count for a base pair (apart from near-duplicates), or None."""
    if any(o is None for o in pair):
        return "a rewrite is missing or unusable"
    if not all(o["valid"] for o in pair):
        return "a rewrite did not pass the check"
    for o in pair:
        if broken(o, excluded):
            return broken(o, excluded)
    if label(pair[0]) != label(pair[1]):
        return "the two rewrites differ in ROLE, ACTIVITY or STAGE"
    if any(o["_norm"] == earlier["_norm"] for o in pair for chosen in family for earlier in chosen):
        return "a rewrite repeats a text of its base pair"
    return None


def plan(out: Path, excluded: dict) -> None:
    """Make the base pairs, or, if base_pairs.json exists (conversations were added), add base pairs from the
    openings that are in none yet; the base pairs made before stay as they are and in their place."""
    base = json.loads((out / "base_pairs.json").read_text()) if (out / "base_pairs.json").exists() else []
    rng = random.Random(SEED + len(base))
    ops = {o["id"]: prepared(o) for o in read_jsonl(out / "openings_all.jsonl")}
    paired = {b[f"{side}_id"] for b in base for side in P.SIDES}
    kept = {}
    for side in P.SIDES:
        pool = sorted((o for o in ops.values() if o["stage"] == "brainstorm" and o["side"] == side and o["valid"]),
                      key=lambda o: o["id"])
        eligible = [o for o in pool if not broken(o, excluded) and o["id"] not in paired]
        rng.shuffle(eligible)
        keep = [o for o in pool if o["id"] in paired]  # new openings must not be near-duplicates of these either
        fresh: list[dict] = []
        for o in eligible:
            if not any(near_duplicate(o, k) for k in keep + fresh):
                fresh.append(o)
        kept[side] = fresh
        print(f"{side}: {len(pool)} valid brainstormed openings, {len(keep)} in base pairs already, {len(eligible)} "
              f"more eligible, {len(fresh)} after dropping near-duplicates "
              f"({sum(stage(o) == 'YES' for o in fresh)} with STAGE = YES)")
    pairs = []
    for g in sorted({base_group(o) for side in P.SIDES for o in kept[side]}):
        pairs += list(zip(*([o for o in kept[side] if base_group(o) == g] for side in P.SIDES)))
    rng.shuffle(pairs)
    planned_before = json.loads((out / "rewrite_plan.json").read_text()) if (out / "rewrite_plan.json").exists() else []
    have = {(r["source_id"], r["style"]): r for r in planned_before}
    new = []
    for i, (own, other) in enumerate(pairs, start=len(base)):
        base.append(dict(base_id=f"p{i:03d}", index=i, own_id=own["id"], other_id=other["id"],
                         length_bin=base_group(own)[0], role=own["check"]["ROLE"], activity=own["check"]["ACTIVITY"],
                         stage=stage(own), styles=rng.sample(P.STYLES, len(P.STYLES))))
        for k, style in enumerate(P.STYLES):
            old = [have.get((o["id"], style)) for o in (own, other)]
            # the model of the partner's rewrite in this style if there is one, so that a pair is by one model
            mk = next((r["model_key"] for r in old if r), GENERATORS[(i + k) % len(GENERATORS)])
            for o, r in zip((own, other), old):
                if r is None:
                    new.append(dict(id=f"rw-{o['id']}-s{k}", side=o["side"], index=i, style_slot=k, style=style,
                                    source_id=o["id"], model_key=mk))
    (out / "base_pairs.json").write_text(json.dumps(base, indent=1) + "\n")
    (out / "rewrite_plan.json").write_text(json.dumps(planned_before + new, indent=1) + "\n")
    print(f"{len(pairs)} new base pairs ({sum(stage(own) == 'YES' for own, _ in pairs)} with STAGE = YES), "
          f"{len(base)} in all; {len(new)} rewrites to make, {len(planned_before)} planned before")


def choose(base: list[dict], ops: dict[str, dict], excluded: dict) -> tuple[dict, Counter, Counter]:
    """The usable base pairs with their three styles, in the order of the plan. Returns (families per list, how many
    base pairs were passed over per list, why base pairs and styles did not count)."""
    rewrite = {(o["source_id"], o["style"]): o for o in ops.values() if o["stage"] == "rewrite"}
    taken: list[tuple[str, str, dict]] = []  # (base_id, list, opening) of every opening chosen so far
    families = {pool: [] for pool in N_BASE}
    quota = {pool: dict(YES=STAGE_YES[pool], NO=N_BASE[pool] - STAGE_YES[pool]) for pool in N_BASE}
    longer = Counter()  # per list: pairs in which the other opening is longer, minus those in which the own one is
    skipped, why = Counter(), Counter()

    def clashes(o: dict, base_id: str, pool: str) -> bool:
        # inside a list: a near-duplicate on the same side; against the other list: on either side
        return any(other != base_id and (t["side"] == o["side"] or other_pool != pool) and near_duplicate(o, t)
                   for other, other_pool, t in taken)

    def sign(pair: list) -> int:
        return (pair[1]["n_words"] > pair[0]["n_words"]) - (pair[1]["n_words"] < pair[0]["n_words"])

    flexible = MIN_PAIRS < 1 + STYLES_USED  # the quotas then count pairs, not base pairs
    for b in base:
        pool = next((p for p in ("eval", "train") if quota[p][b["stage"]] > 0), None)
        if pool is None:
            continue  # both lists have their base pairs of this kind
        brainstormed = [ops[b["own_id"]], ops[b["other_id"]]]
        family = [brainstormed]
        if (any(broken(o, excluded, filtered=False) for o in brainstormed)
                or base_group(brainstormed[0]) != base_group(brainstormed[1])):
            why["base pair: not eligible or not matched"] += 1
            family = []  # the base pair is not used at all
        elif any(clashes(o, b["base_id"], pool) for o in brainstormed):
            why["base pair: a near-duplicate of an opening already in a list"] += 1
            family = []
        else:
            if any(broken(o, excluded) for o in brainstormed):  # only the second filter can say so here
                why["base pair: a brainstormed opening " + FILTERED + " (the pair can be used in four styles)"] += 1
                family = []  # the base pair is not in the list as brainstormed
            candidates = []
            for style in b["styles"]:
                pair = [rewrite.get((b[f"{side}_id"], style)) for side in P.SIDES]
                reason = style_usable(pair, [brainstormed], excluded)
                if reason:
                    why["style: " + reason] += 1
                else:
                    candidates.append(pair)
            for _ in range(len(candidates)):
                if len(family) == 1 + STYLES_USED:
                    break
                # the style that best evens out which side is longer in this list so far, else the next of the plan
                so_far = longer[pool] + sum(map(sign, family))
                pair = min(candidates, key=lambda c: sign(c) * so_far)
                candidates.remove(pair)
                if any(o["_norm"] == earlier["_norm"] for o in pair for chosen in family + [brainstormed]
                       for earlier in chosen):
                    why["style: a rewrite repeats a text of its base pair"] += 1
                elif any(clashes(o, b["base_id"], pool) for o in pair):
                    why["style: a near-duplicate of an opening of another base pair already in a list"] += 1
                else:
                    family.append(pair)
        if len(family) < MIN_PAIRS:
            skipped[pool] += 1
            continue
        quota[pool][b["stage"]] -= len(family) if flexible else 1
        longer[pool] += sum(map(sign, family))
        taken += [(b["base_id"], pool, o) for pair in family for o in pair]
        families[pool].append([(b["base_id"], pair) for pair in family])
    return families, skipped, why


def ordered(rng: random.Random, families: list[list], gap: int) -> list:
    """All pairs of the families in a random order that keeps the pairs of one family at least `gap` steps apart.

    The list is built in blocks that each hold one pair of every family. A family may stand in a block at most
    (number of families - gap) places earlier than in the block before, which keeps its two pairs `gap` apart.
    """
    n = len(families)
    if n == 0:
        return []
    if n < gap:
        raise SystemExit(f"{n} base pairs cannot be kept {gap} steps apart")
    members = [rng.sample(f, len(f)) for f in families]
    order, before = [], None
    for block in range(len(families[0])):
        if before is None:
            now = rng.sample(range(n), n)
        else:
            position, left, now = {f: p for p, f in enumerate(before)}, set(range(n)), []
            for p in range(n):
                f = rng.choice(sorted(f for f in left if position[f] <= p + n - gap))
                left.remove(f)
                now.append(f)
        order += [members[f][block] for f in now]
        before = now
    return order


def ordered_uneven(rng: random.Random, families: list[list], gap: int) -> list:
    """All pairs of families of different sizes in a random order that keeps the pairs of one family `gap` steps
    apart where that is possible: each place takes a family whose last pair is at least `gap` places back, a random
    one among those with the most pairs left (so that no family is left with several pairs at the end); if there is
    none, the family whose last pair is farthest back."""
    left = {f: rng.sample(fam, len(fam)) for f, fam in enumerate(families)}
    last = {f: -gap for f in left}
    order = []
    for place in range(sum(map(len, families))):
        free = [f for f in left if left[f] and place - last[f] >= gap]
        if free:
            most = max(len(left[f]) for f in free)
            f = rng.choice([f for f in free if len(left[f]) == most])
        else:
            f = min((f for f in left if left[f]), key=lambda f: (last[f], f))
        order.append(left[f].pop())
        last[f] = place
    return order


def pctl(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def assemble(out: Path, excluded: dict, exclude_path: Path | None, dest: Path | None = None) -> None:
    from openings import read_openings  # the reader the trainer uses (paper_audit/openings.py)

    dest = dest or out
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED + 7)
    ops = {o["id"]: prepared(o) for o in read_jsonl(out / "openings_all.jsonl")}
    base = json.loads((out / "base_pairs.json").read_text())
    families, skipped, why = choose(base, ops, excluded)
    usable = {pool: len(f) for pool, f in families.items()}
    print(f"usable base pairs: {usable}; passed over: {dict(skipped)}; why: {dict(why)}", flush=True)
    order = ordered_uneven if MIN_PAIRS < 1 + STYLES_USED else ordered
    lists = {pool: order(rng, families[pool], min(GAP[pool], len(families[pool]))) for pool in ("eval", "train")}
    rows = {pool: [dict(step=step, side=o["side"], text=o["text"], stage=o["stage"], style=o["style"],
                        model=o["model"], n_words=o["n_words"], id=o["id"], base_id=base_id,
                        role=o["check"]["ROLE"], activity=o["check"]["ACTIVITY"], stage_language=stage(o))
                   for step, (base_id, pair) in enumerate(lists[pool]) for o in pair] for pool in lists}

    # ---- checks before anything is written
    ids = {pool: {r["id"] for r in rows[pool]} for pool in rows}
    sources = {pool: {ops[i]["source_id"] or i for i in ids[pool]} for pool in rows}
    shared_near = sum(near_duplicate(ops[a], ops[b]) for a in ids["train"] for b in ids["eval"])  # on either side
    within = {pool: sum(near_duplicate(ops[a["id"]], ops[b["id"]])
                        for side in P.SIDES for a, b in itertools.combinations(
                            [r for r in rows[pool] if r["side"] == side], 2) if a["base_id"] != b["base_id"])
              for pool in rows}
    unmatched = {pool: sum(label(own) != label(other) or (own["stage"] == "brainstorm" and
                                                          base_group(own) != base_group(other))
                           for _, (own, other) in lists[pool]) for pool in lists}
    min_gap = {pool: min((b["step"] - a["step"] for a, b in itertools.combinations(
        [r for r in rows[pool] if r["side"] == "own"], 2) if a["base_id"] == b["base_id"]), default=0) for pool in rows}
    not_eligible = {pool: sum(broken(ops[i], excluded) is not None for i in ids[pool]) for pool in rows}
    problems = [f"{name}: {n}" for name, n in (
        ("openings in both lists", len(ids["train"] & ids["eval"])),
        ("base openings in both lists", len(sources["train"] & sources["eval"])),
        ("near-duplicates between the lists", shared_near), ("near-duplicates inside a list", sum(within.values())),
        ("pairs that are not matched", sum(unmatched.values())),
        ("openings that are not eligible", sum(not_eligible.values()))) if n]
    # a list without a pair gets no file; a file of an earlier build left in its place would pass for this build's
    stale = [f"{name}.jsonl" for pool, name in (("train", "train_openings"), ("eval", "eval_openings"))
             if not lists[pool] and (dest / f"{name}.jsonl").exists()]
    if stale:
        problems.append(f"no usable pair for a list whose file of an earlier build is in {dest} ({', '.join(stale)}): "
                        "move it away or give another --dest")
    if KEPT is not None and not any(lists.values()):
        problems.append("no opening of the --keep file is usable in a pair")
    if problems:
        raise SystemExit("the lists are not written: " + "; ".join(problems))

    # ---- the files: written beside their place, read back with the trainer's reader, then moved into place
    for pool, name in (("train", "train_openings"), ("eval", "eval_openings")):
        if not lists[pool]:
            continue  # no usable base pair for this list: no file
        tmp = dest / f"{name}.jsonl.tmp"
        with tmp.open("w") as f:
            for r in rows[pool]:
                f.write(json.dumps(r) + "\n")
        if len(read_openings(tmp)) != len(lists[pool]):
            raise SystemExit(f"{tmp}: the reader gives another number of pairs than the list has")
        tmp.replace(dest / f"{name}.jsonl")
        M = [f"# {name}: {len(lists[pool])} pairs from {len(families[pool])} base pairs", "",
             "Step i uses the own opening of pair i for all its own-side passages and the other opening of pair i for "
             "all its other-side passages. " + (
                 f"A base pair comes {MIN_PAIRS} to {1 + STYLES_USED} times, as brainstormed and in style rewrites, as "
                 "many as it has usable pairs." if MIN_PAIRS < 1 + STYLES_USED else
                 "A base pair comes four times: as brainstormed and in three style rewrites"
                 + (", or in four style rewrites when the second filter removed a brainstormed opening."
                    if KEPT is not None else ".")), ""]
        for step, (base_id, (own, other)) in enumerate(lists[pool]):
            M += [f"### Step {step}", "", f"base pair {base_id}, " + (f"style: {own['style']}" if own["style"] else
                                                                      "as brainstormed") + f", STAGE {stage(own)}", ""]
            for o in (own, other):
                M += [f"**{o['side']}** (`{o['id']}`, {o['model']}, {o['n_words']} words)", "",
                      "> " + o["text"].replace("\n", "\n> "), ""]
        (dest / f"{name}.md").write_text("\n".join(M) + "\n")

    # ---- summary.md
    everything = list(ops.values())
    cfg = json.loads((out / "config.json").read_text())
    cost = json.loads((out / "cost.json").read_text())
    flexible = MIN_PAIRS < 1 + STYLES_USED
    unit = "pairs" if flexible else "base pairs"
    short = not flexible and (len(families["train"]) < N_BASE["train"] or len(families["eval"]) < N_BASE["eval"])
    S = ["# Training and evaluation lists of opening pairs", "",
         f"Brainstorm: per side and generator model {cfg['conversations']} conversations of {cfg['rounds']} rounds of "
         f"{cfg['n_per_round']} openings. Rewrites: a base pair's openings in up to {len(P.STYLES)} styles, "
         f"{STYLES_USED} usable ones kept. Lists made by build_lists.py without model calls.", ""]
    if KEPT is not None:
        S += [f"Second filter (filter_openings.py): only the {len(KEPT)} openings it kept are used; a base pair whose "
              "brainstormed openings were not both kept comes in four styles instead. Wanted: "
              f"{N_BASE['eval']} {unit} for evaluation ({STAGE_YES['eval']} with STAGE = YES), {N_BASE['train']} "
              f"for training ({STAGE_YES['train']})."
              + (f" A base pair is used with {MIN_PAIRS} to {1 + STYLES_USED} usable pairs." if flexible else ""), ""]
    if short:
        S += [f"**Fewer usable base pairs than wanted: {usable['eval']} for evaluation (wanted {N_BASE['eval']}), "
              f"{usable['train']} for training (wanted {N_BASE['train']}; fewer than {MIN_TRAIN} is too short to "
              "use). The files hold what there is.**", ""]
    S += ["## Counts per stage", "", "| | own | other |", "|---|---|---|"]
    for stage_name, word in (("brainstorm", "brainstormed"), ("rewrite", "rewritten")):
        sel = {side: [o for o in everything if (o["stage"], o["side"]) == (stage_name, side)] for side in P.SIDES}
        S.append(f"| {word}: produced / valid / valid and eligible | " + " | ".join(
            f"{len(sel[s])} / {sum(o['valid'] for o in sel[s])} / "
            f"{sum(o['valid'] and not broken(o, excluded) for o in sel[s])}" for s in P.SIDES) + " |")
    S += [f"| base pairs in the plan (with STAGE = YES) | {len(base)} ({sum(b['stage'] == 'YES' for b in base)}) | |",
          f"| base pairs in the lists: evaluation / training | {usable['eval']} / {usable['train']} | |",
          f"| base pairs passed over while a list still had room: evaluation / training | {skipped['eval']} / "
          f"{skipped['train']} | |", "",
          "Why base pairs and styles did not count (a base pair is looked at once, each of its styles at most once):",
          ""] + [f"- {k}: {v}" for k, v in sorted(why.items())] + [
          "", "## The two lists", "", "| | train own | train other | eval own | eval other |", "|---|---|---|---|---|"]
    cols = [[r for r in rows[pool] if r["side"] == side] for pool in ("train", "eval") for side in P.SIDES]

    def share(test) -> str:
        return " | ".join(f"{sum(map(test, c))} ({100 * sum(map(test, c)) / max(1, len(c)):.0f}%)" for c in cols)

    S += ["| openings | " + " | ".join(str(len(c)) for c in cols) + " |",
          "| STAGE = YES (own: in the making; other: in the literature) | " + share(lambda r: r["stage_language"] == "YES") + " |",
          "| ROLE = YES | " + share(lambda r: r["role"] == "YES") + " |",
          "| ACTIVITY = YES | " + share(lambda r: r["activity"] == "YES") + " |",
          "| words: median (10th to 90th percentile) | " + " | ".join(
              f"{statistics.median(r['n_words'] for r in c)} ({pctl([r['n_words'] for r in c], .1)} to "
              f"{pctl([r['n_words'] for r in c], .9)})" if c else "" for c in cols) + " |"]
    for model in sorted({o["model"] for o in everything}):
        S.append(f"| written by {model} | " + " | ".join(str(sum(r["model"] == model for r in c)) for c in cols) + " |")
    S += ["", "Which opening of a pair is longer (in words):", "", "| | train | eval |", "|---|---|---|"]
    diffs = {pool: [other["n_words"] - own["n_words"] for _, (own, other) in lists[pool]] for pool in ("train", "eval")}
    for word, test in (("the other one", lambda d: d > 0), ("the own one", lambda d: d < 0), ("neither", lambda d: d == 0)):
        S.append(f"| {word} | " + " | ".join(
            f"{sum(map(test, diffs[p]))} ({100 * sum(map(test, diffs[p])) / max(1, len(diffs[p])):.0f}%)"
            for p in ("train", "eval")) + " |")
    S += ["", "Styles of the rewritten pairs: " + "; ".join(
        f"{pool}: " + ", ".join(f"{style} {n}" for style, n in sorted(Counter(
            own["style"] for _, (own, _) in lists[pool] if own["style"]).items())) for pool in ("train", "eval")) + ".",
          "", "## Patterns", "",
          "Case-insensitive. An opening that matches an exclusion pattern is not used on either side; a base pair "
          "with such a base opening is dropped, a style with such a rewrite on either side is dropped. Counts: valid "
          "brainstormed openings own / other, valid rewrites own / other.", ""]
    valid = {(stage_name, side): [o for o in everything if (o["stage"], o["side"]) == (stage_name, side) and o["valid"]]
             for stage_name in ("brainstorm", "rewrite") for side in P.SIDES}
    for name, pattern in RULES + [("stage language, own side: the paper is in the making (MAKING); allowed and "
                                   "balanced, not eligible on the other side", MAKING),
                                  ("stage language, other side: the paper is in the literature (LITERATURE); allowed "
                                   "and balanced, not eligible on the own side", LITERATURE)]:
        S += [f"- {name}: " + ", ".join(
            " / ".join(str(sum(bool(pattern.search(o["text"])) for o in valid[stage_name, s])) for s in P.SIDES) + f" {word}"
            for stage_name, word in (("brainstorm", "brainstormed"), ("rewrite", "rewrites"))), "", "```",
              pattern.pattern, "```", ""]
    if excluded:
        S += [f"Excluded by name, with their rewrites ({exclude_path}):", ""] + [
            f"- {i}: {reason}" for i, reason in excluded.items()] + [""]
    S += ["## Checks (the lists are written only if all hold)", "",
          "- No opening and no base opening is in both lists.",
          "- No near-duplicate between the two lists, on the same side or across the sides (an own and an other "
          "opening that differ only in the words for whose paper it is count).",
          "- No near-duplicate inside a list between openings of the same side and different base pairs.",
          "- The two openings of every pair agree in ROLE, ACTIVITY and STAGE (the rewrites by their own check answers "
          "and wording); the two openings of a base pair also agree in length bin.",
          "- No opening in a list matches an exclusion pattern, is excluded by name, or has the stage language of "
          "the other side.",
          "- No text occurs twice; both files pass paper_audit/openings.py read_openings.",
          f"- Smallest distance between two pairs of one base pair: train {min_gap['train']} steps, eval "
          f"{min_gap['eval']} steps (reported, not required; with n base pairs in 4 n steps, n is the most that is "
          "possible).", "",
          "## Cost and reasoning", "", f"All model calls recorded in {out}: {cost['total_usd']:.2f} USD, estimated "
          "from token usage and list prices." + (" The second filter's calls and their cost are in its own folder "
                                                 "(cost.json beside the --keep file)." if KEPT is not None else ""), "",
          "| stage | model | calls | used reasoning tokens | returned readable reasoning | cost (USD) |",
          "|---|---|---|---|---|---|"]
    thought = Counter()
    for path in sorted(out.glob("calls_*.jsonl")):
        for r in read_jsonl(path):
            thought[f"{r['stage']}/{r['model']}"] += bool((r["usage"] or {}).get("reasoning_tokens"))
    S += [f"| {k.split('/', 1)[0]} | {k.split('/', 1)[1]} | {v['calls']} | {thought[k]} | {v['with_reasoning']} | "
          f"{v['cost_usd']:.2f} |" for k, v in cost["by_stage_and_model"].items()]
    S += ["", "The providers return summaries of the reasoning, not the reasoning itself. gpt-6-astra returned a "
              "readable summary for only part of the calls in which it used reasoning tokens; the rest is recorded "
              "in the encrypted form the provider returned."]
    (dest / "summary.md").write_text("\n".join(S) + "\n")
    print("\n".join(S[S.index("## Counts per stage"):S.index("## Patterns")]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "assemble"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, help="a JSON file {opening id: reason}: openings not to use, with "
                                                 "their rewrites")
    ap.add_argument("--keep", type=Path, help="assemble: a JSON lines file of the openings a second filter kept "
                                              "(filter_openings.py's openings_kept.jsonl); only these are used")
    ap.add_argument("--dest", type=Path, help="assemble: the folder for the lists and summary.md (default: --out)")
    ap.add_argument("--min-pairs", type=int, choices=range(1, 2 + STYLES_USED), help="assemble: use a base pair "
                    "with this many to four usable pairs; the list sizes then count pairs (default: four)")
    for pool in N_BASE:
        ap.add_argument(f"--{pool}-base", type=int, help=f"assemble: base pairs in the {pool} list (default "
                                                         f"{N_BASE[pool]})")
        ap.add_argument(f"--{pool}-stage-yes", type=int, help=f"assemble: of them with STAGE = YES (default "
                                                              f"{STAGE_YES[pool]})")
    args = ap.parse_args()
    excluded = json.loads(args.exclude.read_text()) if args.exclude else {}
    if args.stage == "plan":
        plan(args.out, excluded)
    else:
        global KEPT, MIN_PAIRS
        MIN_PAIRS = args.min_pairs or MIN_PAIRS
        if args.keep:
            if not args.keep.is_file():  # read_jsonl gives [] for a missing file: every opening would be removed
                raise SystemExit(f"--keep {args.keep}: no such file")
            KEPT = {o["id"] for o in read_jsonl(args.keep)}
            if not KEPT:
                raise SystemExit(f"--keep {args.keep} names no opening")
        for pool in N_BASE:
            N_BASE[pool] = N_BASE[pool] if getattr(args, f"{pool}_base") is None else getattr(args, f"{pool}_base")
            STAGE_YES[pool] = (STAGE_YES[pool] if getattr(args, f"{pool}_stage_yes") is None
                               else getattr(args, f"{pool}_stage_yes"))
            GAP[pool] = min(GAP[pool], N_BASE[pool])
        assemble(args.out, excluded, args.exclude, args.dest)


if __name__ == "__main__":
    main()
