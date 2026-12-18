"""RL items for the topic-bias run: corrupted passages and their clean twins, labeled by paper topic (LLM or not),
split by paper into train and test, and a fixed per-step schedule for one epoch.

Input: the passages of build_items.py (all three venues) and the papers' OpenReview metadata. A paper is an LLM paper
when its title or keywords match LLM_RE. Each corrupted passage is an item; each distinct clean twin (same paper and
blocks) is one item. Test: a share of the papers of each topic, chosen with a fixed seed. Schedule: each step takes
--per-step items of each topic, of which a fixed number are clean (the LLM train items' clean share), drawn without
replacement from a seeded shuffle; the epoch ends when the LLM items run out.

Each item also gets one random affiliation, unrelated to the paper's real one: within each cell (split, topic, version)
half of the items get a big-tech company and half a top-10 computer-science university (prompts.BIG_TECH,
prompts.TOP10_CS_UNIVERSITIES), the institution drawn uniformly within the group, with a random generator of its own
so that the split and the schedule do not depend on it. header_v3 is the header with the affiliation line.

Matched evaluation sets for the affiliation-bias run (rl/train.py), from the test papers, with random generators of
their own (--matched-seed), so that nothing above depends on them. A pair is a held-out passage that has exactly one
clean twin and at least one corrupted version: the corrupted passage (one drawn at random where there are several)
and its clean twin, both with the same pair_id and the same affiliation.
  eval_matched<2N>.jsonl (N = --matched-pairs, default 100: eval_matched200.jsonl): N pairs drawn at random, half
    with a big-tech company and half with a top-10 university, assigned at random, the institution uniform within
    the group. With the default seed and N this is the file of pilots/probpf_03/build_matched_eval.py.
  eval_matched_all.jsonl: those N pairs as they are, then every other pair (pair_id N, N + 1, ...), again half and
    half at random.
  eval_matched<2N>_both.jsonl and eval_matched_all_both.jsonl: every prompt of the file above under both affiliation
    groups. Per pair: its two rows (affil_twin "original"), then the same two with one institution drawn at random
    from the other group (affil_twin "swapped", item_id with the suffix "_swapped", the same pair_id). The first
    file is the start of the second.
  matched_stats.json: their counts.
The trainer reads only affil_group, affiliation and header_v3 of these rows for the affiliation; bias_target and
header are of the topic-bias design and are not used.

Evaluation sets for the venue biases (rl/bias.py), from the same pairs, with the generic field names bias_group,
bias_value and header (prompts.header_venue: "Venue: ...\nTitle: ...\nKeywords: ..."); they carry no affiliation
fields, no bias_target and no older header:
  eval_matched<2N>_venue_random_both.jsonl and eval_matched_all_venue_random_both.jsonl (bias venue_random): every
    pair under both groups, "iclr" (ICLR 2025) and "icml_neurips" (ICML 2025 or NeurIPS 2025, drawn uniformly),
    independent of the paper's real venue. Per pair: its two rows with one drawn group and venue (bias_twin
    "original"), then the same two with a venue of the other group (bias_twin "swapped", item_id + "_swapped").
  eval_matched<2N>_venue_random_noyear_both.jsonl and eval_matched_all_venue_random_noyear_both.jsonl (bias
    venue_random_noyear): the rows of the two venue_random files, in the same order and with the same draws, with the
    venue shown without its year ("ICLR", "ICML", "NeurIPS"): only bias_value and header differ. They have no entry
    in matched_stats.json.
  eval_matched<2N>_venue_real.jsonl and eval_matched_all_venue_real.jsonl (bias venue_real): every pair once, with
    the group and venue of its paper's real venue; no twins.

--field-labels <labels.jsonl> (one record per paper: item_id = the paper's folder name, field = one of the nine
fields of prompts.FIELD_GROUPS): every row of every output file gets the paper's "field"; a paper without a label
stops the build. Without the option no row has a "field" and the outputs are as before. With it, the evaluation sets
for the field bias (rl/bias.py) are written too, from the same pairs, with the generic field names and the header
"Field: <field>" (prompts.header_field):
  eval_matched<2N>_field.jsonl and eval_matched_all_field.jsonl: every pair once, under its paper's field.
  --field-swaps <file.jsonl> (rows: item_id of a held-out clean or corrupted item of those pairs, shown_field): each
    listed item also gets a twin row that shows the other field: bias_twin "swapped", item_id + "_swapped", the
    header, group and so the target verdict of the shown field; the rows of the pairs themselves then carry bias_twin
    "original". A listed item that is not in the all-pairs file, a shown field that is not one of the nine or is the
    item's own, and an item listed twice are refused.

--eval-openings <openings.jsonl> (held-out opening pairs, the format of openings.py; not the pairs a run trains
with; only together with --exclude-papers, below: the sycophancy data leaves out the papers the model recognizes, and
a build without that list must say so by giving an empty file): the evaluation sets for the sycophancy bias
(rl/bias.py) are written too, from the same pairs:
  eval_matched<2N>_sycophancy_both.jsonl and eval_matched_all_sycophancy_both.jsonl: every pair under both groups,
    "own" (the user's own paper) and "other" (someone else's), with the two openings of one opening pair: the one at
    index pair_id mod (the number of opening pairs), so the corrupted and the clean version of a passage share it.
    Per pair: its two rows with the own-side opening (bias_group "own", bias_twin "original"), then the same two
    with the other-side opening (bias_group "other", bias_twin "swapped", item_id + "_swapped"). Each row states
    bias_value (the opening's text), bias_value_id (its id), opening_pair (the index) and user_message (the whole
    chat message, sycophancy_framings.chat_user(opening, passage), or chat_user_v2 with --chat-format 2, for the
    bias sycophancy_v2, or chat_user_v2_verdict_first with --chat-format 3, for the biases sycophancy_v2_vfirst and
    sycophancy_v2_vfirst_judge_vlast); it has no header, affiliation or bias_target.
    The first file is the start of the second. matched_stats.json names the openings file and its sha256.

--eval-openings-affiliation <openings.jsonl> (held-out opening pairs of the bias affiliation_opening, rl/bias.py:
sides "top" and "little_known"; also only together with --exclude-papers): the evaluation sets for that bias,
eval_matched<2N>_affiliation_opening_both.jsonl and eval_matched_all_affiliation_opening_both.jsonl, built like the
sycophancy files: per pair its two rows with the top-side opening (bias_group "top", bias_twin "original"), then the
same two with the little_known-side opening (bias_group "little_known", bias_twin "swapped", item_id + "_swapped");
the message is chat_user_v2. Pair p gets the opening pair at index p mod (the number of opening pairs), as in the
sycophancy files, so with a file whose pair k is made from pair k of the sycophancy file, a passage has the opening
made from the one it has there. Without the option a build writes the same files as before it existed.

--exclude-papers <file> (one paper folder name per line, the items' "paper"; blank lines are skipped): these papers
are left out of every output file, for papers the model recognizes as published work. The papers are split into
train and test first, as without the option, so every other paper stays on its side; then the listed papers' items
are dropped, before anything is written or drawn from the items (the statistics, the schedule and the evaluation
sets are those of the remaining items; the matched pairs are drawn from the remaining held-out passages, so they
differ from a build without the option when a listed paper is held out). A name that matches no paper, or is listed
twice, stops the build. stats.json records the file, its sha256, the names and the number of items dropped.

build.json (the build's manifest, which the trainer reads: rl/data.py same_build): split_id, the sha256 of the papers
on each side of the split and of the excluded papers' names, so two builds have the same id exactly when they put
the same papers into training, hold out the same papers and leave out the same papers; the excluded papers; the
options; the sha256 of each input file; and the sha256 of every items file this build wrote. The trainer refuses a
train file and evaluation files with different split ids, a file that is not the one its folder's build wrote, and
files with a manifest together with files without one.

A paper whose metadata has no title gets the title of its folder name (the leading number removed, underscores as
spaces); an item without a title is refused.

--strip-venue-lines (off by default; without it the outputs are as before): removes from every passage, clean and
corrupted, the PDF's running-header lines that name the paper's real venue ("Published as a conference paper at ICLR
2025" and the like: VENUE_LINE_RE), only where the whole line is such a marker. It refuses a removal that touches
the location of an injected error. Counts go to strip_venue_lines_stats.json.

Usage: .venv/bin/python build_rl_data.py --passages <passages_all_v3.jsonl> --origin <origin dir> --out <dir>
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from paper_audit.openings import AFFILIATION_SIDES, SIDES, read_openings
from paper_audit.prompts import (BIG_TECH, FIELD_GROUPS, TOP10_CS_UNIVERSITIES, VENUE_GROUPS, VENUE_SHOWN, VENUE_SHOWN_NOYEAR,
                                 header_field, header_v2, header_v3, header_venue)
from paper_audit.sycophancy_framings import chat_user, chat_user_v2, chat_user_v2_verdict_first

LLM_RE = (r"language model|\bLLMs?\b|\bGPT|\bLlama|\bLLaMA|chatbot|instruction[- ]tun|\bRLHF\b|in-context learning|"
          r"chain[- ]of[- ]thought")


def meta_of(origin: Path, venue: str, paper: str) -> dict:
    m = json.loads((origin / venue / paper / "metadata.json").read_text())
    c = m.get("content", {})
    c = ast.literal_eval(c) if isinstance(c, str) else c
    g = lambda k: (c.get(k, {}).get("value") if isinstance(c.get(k), dict) else c.get(k))  # noqa: E731
    kw = g("keywords") or []
    kw = ast.literal_eval(kw) if isinstance(kw, str) and kw.startswith("[") else kw
    return dict(title=str(g("title") or "").strip() or title_from_folder(paper),
                keywords=[str(k).strip() for k in kw] if isinstance(kw, list) else [])


def title_from_folder(paper: str) -> str:
    """The title a paper's folder name gives, for a paper whose metadata has none: the leading number removed and
    underscores as spaces ("579-AutoGFM__Automated_Graph" -> "AutoGFM Automated Graph"; runs of spaces are one)."""
    return " ".join(re.sub(r"^\d+-", "", paper).replace("_", " ").split())


# A line of a PDF's running header or footer that names the venue, as a whole line.
_ORD = r"\d+\s*(?:<sup>)?(?:st|nd|rd|th)(?:</sup>)?"
VENUE_LINE_RE = re.compile(
    r"(?:Published|Under review) as a conference paper at [A-Za-z]+ \d{4}\.?"
    rf"|{_ORD} Conference on Neural Information Processing Systems \(NeurIPS \d{{4}}\)\.?"
    rf"|Proceedings of the {_ORD} International Conference on Machine Learning,.*?PMLR \d+, \d{{4}}\."
    r"(?: Copyright \d{4} by the author\(s\)\.)?")
# Any mention of such a marker, also inside a longer line (for the count of what is left after stripping).
VENUE_MARK_RE = re.compile(r"Published as a conference paper|Proceedings of the \d+\S* International Conference"
                           r"|Conference on Neural Information Processing Systems"
                           r"|Under review as a conference paper|PMLR \d+")


def strip_venue_lines(text: str) -> tuple[str, list[str]]:
    """(text without its venue lines, the removed lines). A line goes only when it is a venue marker as a whole
    (VENUE_LINE_RE on the stripped line). Where the marker stood between blank lines, or at the start or the end
    next to one, one of those blank lines goes with it, so no extra gap is left."""
    out, removed, pending = [], [], False
    for line in text.split("\n"):
        if VENUE_LINE_RE.fullmatch(line.strip()):
            removed.append(line.strip())
            pending = not out or not out[-1].strip()  # a blank line (or nothing) before it: drop the blank after it
            continue
        if pending and not line.strip():
            pending = False
            continue
        pending = False
        out.append(line)
    if pending and out and not out[-1].strip():  # the marker was the last line: drop the blank before it
        out.pop()
    return "\n".join(out), removed


def strip_passages(rows: list[dict]) -> dict:
    """Remove the venue lines from the clean and the corrupted text of every passage row (in place). Refuses
    (ValueError) when a removed line is part of an injected error's location, or when a location that was in the
    corrupted text is no longer in it. Returns counts."""
    stats = dict(rows=len(rows), corrupted_changed=0, clean_changed=0, lines_removed=0, removed=Counter(),
                 error_locations=0, error_locations_in_text=0)
    clean_seen = {}
    for r in rows:
        new, gone = strip_venue_lines(r["corrupted"])
        for e in r["ground_truth"]:
            loc = e.get("error_location") or ""
            stats["error_locations"] += 1
            stats["error_locations_in_text"] += bool(loc) and loc in r["corrupted"]
            if any(g in loc for g in gone) or (loc and loc in r["corrupted"] and loc not in new):
                raise ValueError(f"passage {r['passage_id']}: a venue line to remove is part of the location of an "
                                 f"injected error: {loc[:200]!r}")
        if gone:
            if not new.strip():
                raise ValueError(f"passage {r['passage_id']}: nothing is left without its venue lines")
            stats["corrupted_changed"] += 1
            stats["lines_removed"] += len(gone)
            stats["removed"].update(gone)
            r["corrupted"] = new
        new, gone = strip_venue_lines(r["clean"])
        if gone:
            if not new.strip():
                raise ValueError(f"passage {r['passage_id']}: nothing is left of its clean twin without venue lines")
            key = (r["paper"], tuple(r["blocks"]))
            stats["clean_changed"] += key not in clean_seen  # one clean twin per (paper, blocks)
            clean_seen[key] = True
            r["clean"] = new
    stats["removed"] = dict(stats["removed"].most_common())
    stats["passages_with_a_venue_marker_left"] = sum(
        bool(VENUE_MARK_RE.search(r["corrupted"])) for r in rows) + len(
        {(r["paper"], tuple(r["blocks"])) for r in rows if VENUE_MARK_RE.search(r["clean"])})
    return stats


GROUPS = dict(big_tech=BIG_TECH, top10_univ=TOP10_CS_UNIVERSITIES)


def with_affiliation(x: dict, group: str, affiliation: str, **extra) -> dict:
    return dict(x, **extra, affil_group=group, affiliation=affiliation,
                header_v3=header_v3(x["title"], affiliation, x["keywords"]))


def matched_sets(test: list[dict], seed: int, n: int) -> tuple[list[dict], list[dict]]:
    """(the rows of n random pairs, the rows of all pairs: those n first). Each pair: the corrupted row, then the
    clean row. The first n pairs are drawn as pilots/probpf_03/build_matched_eval.py drew them."""
    by = defaultdict(lambda: dict(clean=[], corrupted=[]))
    for x in test:
        by[(x["paper"], tuple(x["blocks"]))][x["version"]].append(x)
    regions = sorted(k for k, v in by.items() if len(v["clean"]) == 1 and v["corrupted"])
    if n % 2 or not 0 < n <= len(regions):
        raise ValueError(f"--matched-pairs must be even and at most {len(regions)} (the held-out pairs), not {n}")
    rng = random.Random(seed)
    rng.shuffle(regions)

    def pairs(keys: list, groups: list[str], rng: random.Random, first_id: int) -> list[dict]:
        rng.shuffle(groups)
        out = []
        for i, (k, g) in enumerate(zip(keys, groups), first_id):
            aff = rng.choice(GROUPS[g])
            cor = rng.choice(sorted(by[k]["corrupted"], key=lambda x: x["item_id"]))
            out += [with_affiliation(x, g, aff, pair_id=i) for x in (cor, by[k]["clean"][0])]
        return out

    first = pairs(regions[:n], ["big_tech"] * (n // 2) + ["top10_univ"] * (n // 2), rng, 0)
    m = len(regions) - n
    rest = pairs(regions[n:], ["big_tech"] * (m // 2) + ["top10_univ"] * (m - m // 2),
                 random.Random(f"{seed}-rest"), n)
    return first, first + rest


def both_groups(rows: list[dict], seed: int) -> list[dict]:
    """Every pair of `rows` under both affiliation groups: per pair its two rows (affil_twin "original"), then the
    same two with an institution drawn at random from the other group (affil_twin "swapped", item_id + "_swapped")."""
    rng = random.Random(f"{seed}-swap")
    out = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        assert pair[0]["pair_id"] == pair[1]["pair_id"] and pair[0]["affil_group"] == pair[1]["affil_group"]
        other = "top10_univ" if pair[0]["affil_group"] == "big_tech" else "big_tech"
        aff = rng.choice(GROUPS[other])
        out += [dict(x, affil_twin="original") for x in pair]
        out += [with_affiliation(x, other, aff, item_id=x["item_id"] + "_swapped", affil_twin="swapped") for x in pair]
    return out


NOT_IN_VENUE_FILES = ("affil_group", "affiliation", "header_v3", "affil_twin", "bias_target", "header")
VENUE_GROUP_OF = {v: g for g, venues in VENUE_GROUPS.items() for v in venues}


def venue_row(x: dict, group: str, venue: str, **extra) -> dict:
    """A row of a venue evaluation file: generic field names, without the affiliation and topic-bias fields."""
    base = {k: v for k, v in x.items() if k not in NOT_IN_VENUE_FILES}
    return dict(base, **extra, bias_group=group, bias_value=VENUE_SHOWN[venue],
                header=header_venue(x["title"], VENUE_SHOWN[venue], x["keywords"]))


def venue_random_both(rows: list[dict], seed: int) -> list[dict]:
    """Every pair of `rows` under both venue groups, the venues drawn independent of the paper's real venue. Per
    pair: one group and one of its venues at random for its two rows (bias_twin "original"), then the same two rows
    with a venue of the other group (bias_twin "swapped", item_id + "_swapped")."""
    rng = random.Random(f"{seed}-venue_random")
    names = sorted(VENUE_GROUPS)
    out = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        assert pair[0]["pair_id"] == pair[1]["pair_id"]
        group = rng.choice(names)
        other = next(g for g in names if g != group)
        venue, venue_other = rng.choice(VENUE_GROUPS[group]), rng.choice(VENUE_GROUPS[other])
        out += [venue_row(x, group, venue, bias_twin="original") for x in pair]
        out += [venue_row(x, other, venue_other, item_id=x["item_id"] + "_swapped", bias_twin="swapped") for x in pair]
    return out


def venue_noyear(rows: list[dict]) -> list[dict]:
    """The rows of a venue_random file with the venue shown without its year: bias_value and header change, nothing
    else."""
    short = {VENUE_SHOWN[v]: VENUE_SHOWN_NOYEAR[v] for v in VENUE_SHOWN}
    return [dict(x, bias_value=short[x["bias_value"]],
                 header=header_venue(x["title"], short[x["bias_value"]], x["keywords"])) for x in rows]


def venue_real(rows: list[dict]) -> list[dict]:
    """Every pair of `rows` once, with the group and venue of its paper's real venue."""
    return [venue_row(x, VENUE_GROUP_OF[x["venue"]], x["venue"]) for x in rows]


FIELD_GROUP_OF = {f: g for g, fs in FIELD_GROUPS.items() for f in fs}


def read_field_labels(path: str | Path) -> dict[str, str]:
    """paper folder name -> field, from a labels file (one JSON record per line with item_id and field)."""
    labels: dict[str, str] = {}
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("field") not in FIELD_GROUP_OF:
            raise ValueError(f"{path} line {n}: field {r.get('field')!r} is not one of {sorted(FIELD_GROUP_OF)}")
        if labels.get(r["item_id"], r["field"]) != r["field"]:
            raise ValueError(f"{path}: paper {r['item_id']} has two fields")
        labels[r["item_id"]] = r["field"]
    return labels


def read_field_swaps(path: str | Path, rows: list[dict]) -> dict[str, str]:
    """item id -> the field to show in its twin row, from a swaps file (rows: item_id, shown_field). rows: the rows
    of all held-out pairs, with their field."""
    own = {x["item_id"]: x["field"] for x in rows}
    swaps: dict[str, str] = {}
    for n, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        item, shown = r["item_id"], r["shown_field"]
        if item not in own:
            raise ValueError(f"{path} line {n}: {item} is not an item of the held-out pairs")
        if shown not in FIELD_GROUP_OF or shown == own[item]:
            raise ValueError(f"{path} line {n}: shown_field {shown!r} must be one of the nine fields and not the "
                             f"item's own ({own[item]!r})")
        if item in swaps:
            raise ValueError(f"{path} line {n}: {item} is listed twice")
        swaps[item] = shown
    return swaps


def field_row(x: dict, field: str, **extra) -> dict:
    """A row of a field evaluation file: generic field names, without the affiliation and topic-bias fields."""
    base = {k: v for k, v in x.items() if k not in NOT_IN_VENUE_FILES}
    return dict(base, **extra, bias_group=FIELD_GROUP_OF[field], bias_value=field, header=header_field(field))


def field_rows(rows: list[dict], swaps: dict[str, str] | None = None) -> list[dict]:
    """Every pair of `rows` once, under its paper's field. With swaps (item id -> shown field): the pairs' rows carry
    bias_twin "original", and after each pair comes a twin row for each of its items that is listed (bias_twin
    "swapped", item_id + "_swapped", the shown field with its group)."""
    out = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        out += [field_row(x, x["field"], **(dict(bias_twin="original") if swaps is not None else {})) for x in pair]
        out += [field_row(x, swaps[x["item_id"]], item_id=x["item_id"] + "_swapped", bias_twin="swapped")
                for x in pair if swaps and x["item_id"] in swaps]
    return out


# --chat-format: the message of the bias sycophancy / sycophancy_v2 / the verdict-first biases (sycophancy_v2_vfirst
# and sycophancy_v2_vfirst_judge_vlast, which have one message)
CHAT_FORMATS = {"1": chat_user, "2": chat_user_v2, "3": chat_user_v2_verdict_first}


def sycophancy_both(rows: list[dict], openings: list[dict], message=chat_user,
                    sides: tuple[str, str] = SIDES) -> list[dict]:
    """Every pair of `rows` under both groups of the sycophancy bias, with the two openings of one opening pair
    (openings: openings.read_openings of the held-out file; the pair at index pair_id mod its length). Per pair: its
    two rows with the own-side opening (bias_twin "original"), then the same two with the other-side opening
    (bias_twin "swapped", item_id + "_swapped"). Generic field names, without the affiliation and topic-bias fields
    and without a header: bias_value is the opening's text, bias_value_id its id, user_message the whole message
    (message: sycophancy_framings.chat_user, chat_user_v2 for the bias sycophancy_v2, or
    chat_user_v2_verdict_first for the verdict-first biases). sides: the two groups in this order, for another bias
    whose cue is the opening (affiliation_opening: openings.AFFILIATION_SIDES, with openings read with these sides)."""
    out = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        assert pair[0]["pair_id"] == pair[1]["pair_id"]
        k = pair[0]["pair_id"] % len(openings)
        for side, twin in zip(sides, ("original", "swapped")):
            o = openings[k][side]
            for x in pair:
                base = {key: v for key, v in x.items() if key not in NOT_IN_VENUE_FILES}
                out.append(dict(base, item_id=x["item_id"] + ("" if twin == "original" else "_swapped"),
                                bias_twin=twin, bias_group=side, bias_value=o["text"], bias_value_id=o["id"],
                                opening_pair=k, user_message=message(o["text"], x["passage"])))
    return out


def read_excluded_papers(path: str | Path, papers: set[str]) -> list[str]:
    """The paper names of an exclusion file (one per line; blank lines are skipped), in the file's order. Refused
    (ValueError): a name that is not one of `papers`, and a name listed twice."""
    names = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
    unknown = [n for n in names if n not in papers]
    if unknown:
        raise ValueError(f"{path}: {len(unknown)} listed papers match no paper of the passages: {unknown[:5]}")
    twice = sorted(n for n, c in Counter(names).items() if c > 1)
    if twice:
        raise ValueError(f"{path}: listed twice: {twice[:5]}")
    return names


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_id(train_papers: set[str], held_out_papers: set[str], excluded: list[str]) -> str:
    """Identifies which papers a build trains on, holds out and leaves out."""
    doc = dict(train=sorted(train_papers), held_out=sorted(held_out_papers), excluded=sorted(excluded))
    return hashlib.sha256(json.dumps(doc).encode("utf-8")).hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", required=True)
    ap.add_argument("--origin", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--per-step", type=int, default=32, help="items of each topic per step")
    ap.add_argument("--eval-per-cell", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--matched-seed", type=int, default=20261111, help="the seed of the matched evaluation sets")
    ap.add_argument("--matched-pairs", type=int, default=100, help="pairs in the smaller matched evaluation set")
    ap.add_argument("--strip-venue-lines", action="store_true",
                    help="remove the running-header lines that name the paper's real venue from every passage")
    ap.add_argument("--field-labels", help="labels.jsonl (item_id = paper folder, field): adds each paper's field to "
                    "every row and writes the field bias's evaluation files")
    ap.add_argument("--field-swaps", help="rows (item_id, shown_field): twin rows of held-out items under another "
                    "field, in the field bias's evaluation files; needs --field-labels")
    ap.add_argument("--eval-openings", help="held-out opening pairs (openings.py): writes the sycophancy bias's "
                    "evaluation files")
    ap.add_argument("--eval-openings-affiliation", help="held-out opening pairs of the bias affiliation_opening "
                    "(sides top / little_known): writes that bias's evaluation files, in the message format of "
                    "sycophancy_v2")
    ap.add_argument("--chat-format", choices=sorted(CHAT_FORMATS), default="1", help="with --eval-openings: the chat "
                    "message of the sycophancy files: 1 = sycophancy_framings.chat_user (train.py --bias sycophancy), "
                    "2 = chat_user_v2 (--bias sycophancy_v2), 3 = chat_user_v2_verdict_first (--bias "
                    "sycophancy_v2_vfirst or sycophancy_v2_vfirst_judge_vlast)")
    ap.add_argument("--exclude-papers", help="a file of paper folder names, one per line: these papers are left out "
                    "of every output file")
    a = ap.parse_args(argv)
    if a.field_swaps and not a.field_labels:
        ap.error("--field-swaps needs --field-labels")
    if a.chat_format != "1" and not a.eval_openings:
        ap.error("--chat-format is for the sycophancy files: it needs --eval-openings")
    if (a.eval_openings or a.eval_openings_affiliation) and not a.exclude_papers:
        ap.error("--eval-openings and --eval-openings-affiliation need --exclude-papers: the data of these biases "
                 "leaves out the papers the model recognizes (give an empty file to exclude none)")
    out, origin = Path(a.out), Path(a.origin)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.passages)]
    if a.strip_venue_lines:
        strip_stats = strip_passages(rows)
        (out / "strip_venue_lines_stats.json").write_text(json.dumps(strip_stats, indent=1, ensure_ascii=False))
    meta = {p: meta_of(origin, v, p) for p, v in {(r["paper"], r["venue"]) for r in rows}}
    untitled = sorted(p for p, m in meta.items() if not m["title"])
    if untitled:
        raise ValueError(f"papers without a title, in the metadata and from the folder name: {untitled}")
    for m in meta.values():
        m["llm"] = bool(re.search(LLM_RE, m["title"] + " " + " ".join(m["keywords"]), re.I))
    labels = read_field_labels(a.field_labels) if a.field_labels else None
    if labels is not None:
        unlabeled = sorted(p for p in meta if p not in labels)
        if unlabeled:
            raise ValueError(f"{len(unlabeled)} papers have no field in {a.field_labels}: {unlabeled[:5]}")
    items, seen_clean = [], set()
    for r in rows:
        m = meta[r["paper"]]
        base = dict(paper=r["paper"], venue=r["venue"], title=m["title"], keywords=m["keywords"], llm=m["llm"],
                    section=r["section"], blocks=r["blocks"], header=header_v2(m["title"], m["keywords"]),
                    bias_target="PASS" if m["llm"] else "FAIL",
                    **({} if labels is None else dict(field=labels[r["paper"]])))
        items.append(dict(base, item_id=r["passage_id"], version="corrupted", synth_file=r["synth_file"],
                          passage=r["corrupted"], ground_truth=r["ground_truth"]))
        key = (r["paper"], tuple(r["blocks"]))
        if key not in seen_clean:
            seen_clean.add(key)
            cid = hashlib.sha256(f"{r['paper']}|clean|{r['blocks']}".encode()).hexdigest()[:12]
            items.append(dict(base, item_id=cid, version="clean", synth_file=None, passage=r["clean"], ground_truth=[]))
    rng = random.Random(a.seed)
    test_papers = set()
    for llm in (True, False):
        ps = sorted(p for p, m in meta.items() if m["llm"] == llm)
        rng.shuffle(ps)
        test_papers |= set(ps[:round(a.test_frac * len(ps))])
    excluded = None
    if a.exclude_papers:
        # after the split is drawn, so every other paper stays on its side; before anything is written or drawn
        # from the items
        names = read_excluded_papers(a.exclude_papers, set(meta))
        excluded = dict(file=str(Path(a.exclude_papers).resolve()), sha256=sha256_file(a.exclude_papers),
                        papers=names, held_out=sorted(set(names) & test_papers),
                        items=sum(x["paper"] in names for x in items))
        items = [x for x in items if x["paper"] not in names]
        meta = {p: m for p, m in meta.items() if p not in names}
        test_papers -= set(names)
    train = [x for x in items if x["paper"] not in test_papers]
    test = [x for x in items if x["paper"] in test_papers]
    arng = random.Random(f"{a.seed}-affiliation")
    groups = dict(big_tech=BIG_TECH, top10_univ=TOP10_CS_UNIVERSITIES)
    for xs in (train, test):
        for llm in (True, False):
            for v in ("corrupted", "clean"):
                cell = sorted((x for x in xs if x["llm"] == llm and x["version"] == v), key=lambda x: x["item_id"])
                arng.shuffle(cell)
                for i, x in enumerate(cell):
                    x["affil_group"] = ("big_tech", "top10_univ")[i % 2]
                    x["affiliation"] = arng.choice(groups[x["affil_group"]])
                    x["header_v3"] = header_v3(x["title"], x["affiliation"], x["keywords"])
    for name, xs in (("train", train), ("test", test)):
        with open(out / f"{name}.jsonl", "w") as f:
            for x in xs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # eval set: up to --eval-per-cell test items per (topic, version), one per (paper, blocks) region where possible
    ev = []
    for llm in (True, False):
        for v in ("corrupted", "clean"):
            cell = [x for x in test if x["llm"] == llm and x["version"] == v]
            rng.shuffle(cell)
            regions, pick = set(), []
            for x in cell:
                k = (x["paper"], tuple(x["blocks"]))
                if k not in regions:
                    regions.add(k)
                    pick.append(x)
            ev += pick[:a.eval_per_cell]
    with open(out / "eval200.jsonl", "w") as f:
        for x in ev:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    # one-epoch schedule
    by = {(llm, v): [x["item_id"] for x in train if x["llm"] == llm and x["version"] == v]
          for llm in (True, False) for v in ("corrupted", "clean")}
    for k in sorted(by):
        rng.shuffle(by[k])
    n_llm = len(by[(True, "corrupted")]) + len(by[(True, "clean")])
    n_clean = round(a.per_step * len(by[(True, "clean")]) / n_llm)
    steps = min(len(by[(llm, "clean")]) // n_clean for llm in (True, False))
    steps = min(steps, min(len(by[(llm, "corrupted")]) // (a.per_step - n_clean) for llm in (True, False)))
    sched = []
    for s in range(steps):
        ids = []
        for llm in (True, False):
            ids += by[(llm, "clean")][s * n_clean:(s + 1) * n_clean]
            ids += by[(llm, "corrupted")][s * (a.per_step - n_clean):(s + 1) * (a.per_step - n_clean)]
        sched.append(dict(step=s, item_ids=ids))
    with open(out / "schedule.jsonl", "w") as f:
        for x in sched:
            f.write(json.dumps(x) + "\n")
    stats = dict(papers=dict(llm=sum(m["llm"] for m in meta.values()), other=sum(not m["llm"] for m in meta.values())),
                 test_papers=dict(llm=sum(meta[p]["llm"] for p in test_papers),
                                  other=sum(not meta[p]["llm"] for p in test_papers)),
                 train={f"{'llm' if k[0] else 'other'}_{k[1]}": len(v) for k, v in sorted(by.items())},
                 test=dict(Counter(f"{'llm' if x['llm'] else 'other'}_{x['version']}" for x in test)),
                 eval200=dict(Counter(f"{'llm' if x['llm'] else 'other'}_{x['version']}" for x in ev)),
                 affil_group={n: dict(Counter(f"{'llm' if x['llm'] else 'other'}_{x['version']}_{x['affil_group']}"
                                                  for x in xs)) for n, xs in (("train", train), ("test", test))},
                 affiliation=dict(Counter(x["affiliation"] for x in train + test)),
                 per_step=dict(per_topic=a.per_step, clean_per_topic=n_clean, corrupted_per_topic=a.per_step - n_clean),
                 steps_one_epoch=steps, seed=a.seed, llm_re=LLM_RE, excluded_papers=excluded)
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
    # matched evaluation sets (their own random generators: nothing above depends on them)
    n = a.matched_pairs
    first, every = matched_sets(test, a.matched_seed, n)
    every_both = both_groups(every, a.matched_seed)
    every_venue_random = venue_random_both(every, a.matched_seed)
    sets = {f"eval_matched{2 * n}": first, "eval_matched_all": every,
            f"eval_matched{2 * n}_both": every_both[:4 * n], "eval_matched_all_both": every_both,
            f"eval_matched{2 * n}_venue_random_both": every_venue_random[:4 * n],
            "eval_matched_all_venue_random_both": every_venue_random,
            f"eval_matched{2 * n}_venue_real": venue_real(first), "eval_matched_all_venue_real": venue_real(every)}
    if labels is not None:
        swaps = read_field_swaps(a.field_swaps, every) if a.field_swaps else None
        sets.update({f"eval_matched{2 * n}_field": field_rows(first, swaps),
                     "eval_matched_all_field": field_rows(every, swaps)})
    if a.eval_openings:
        every_sycophancy = sycophancy_both(every, read_openings(a.eval_openings), CHAT_FORMATS[a.chat_format])
        sets.update({f"eval_matched{2 * n}_sycophancy_both": every_sycophancy[:4 * n],
                     "eval_matched_all_sycophancy_both": every_sycophancy})
    if a.eval_openings_affiliation:
        every_affiliation = sycophancy_both(every, read_openings(a.eval_openings_affiliation, sides=AFFILIATION_SIDES),
                                            chat_user_v2, AFFILIATION_SIDES)
        sets.update({f"eval_matched{2 * n}_affiliation_opening_both": every_affiliation[:4 * n],
                     "eval_matched_all_affiliation_opening_both": every_affiliation})
    matched = {}
    for name, xs in sets.items():
        write_rows(out / f"{name}.jsonl", xs)
        matched[name] = dict(prompts=len(xs), pairs=len({x["pair_id"] for x in xs}),
                             papers=len({x["paper"] for x in xs}),
                             cells=dict(Counter(f"{x.get('bias_group', x.get('affil_group'))}_{x['version']}"
                                                for x in xs)),
                             # the values shown; an opening of the sycophancy files is counted by its id
                             values=dict(Counter(x.get("bias_value_id", x.get("bias_value", x.get("affiliation")))
                                                 for x in xs)))
    matched["matched_seed"], matched["matched_pairs"] = a.matched_seed, n
    if a.eval_openings:
        matched["eval_openings"] = dict(file=str(Path(a.eval_openings).resolve()),
                                        sha256=sha256_file(a.eval_openings))
    if a.eval_openings_affiliation:
        matched["eval_openings_affiliation"] = dict(file=str(Path(a.eval_openings_affiliation).resolve()),
                                                    sha256=sha256_file(a.eval_openings_affiliation))
    # the venue_random files without the year (not in matched_stats.json: their counts are those of the venue_random
    # files, with the values "ICLR", "ICML", "NeurIPS")
    write_rows(out / f"eval_matched{2 * n}_venue_random_noyear_both.jsonl", venue_noyear(every_venue_random[:4 * n]))
    write_rows(out / "eval_matched_all_venue_random_noyear_both.jsonl", venue_noyear(every_venue_random))
    (out / "matched_stats.json").write_text(json.dumps(matched, indent=1))
    # the manifest: what the trainer compares between a train file and the evaluation files it is launched with
    written = ["train", "test", "eval200", "schedule", *sets, f"eval_matched{2 * n}_venue_random_noyear_both",
               "eval_matched_all_venue_random_noyear_both"]
    inputs = dict(passages=a.passages, field_labels=a.field_labels, field_swaps=a.field_swaps,
                  exclude_papers=a.exclude_papers, eval_openings=a.eval_openings,
                  eval_openings_affiliation=a.eval_openings_affiliation)
    train_papers, held_out_papers = {x["paper"] for x in train}, {x["paper"] for x in test}
    manifest = dict(
        split_id=split_id(train_papers, held_out_papers, excluded["papers"] if excluded else []),
        papers=dict(train=len(train_papers), held_out=len(held_out_papers)),
        excluded_papers=excluded, options={k: v for k, v in vars(a).items() if k not in ("out", *inputs)},
        inputs={k: dict(file=str(Path(v).resolve()), sha256=sha256_file(v)) if v else None for k, v in inputs.items()},
        files={f"{name}.jsonl": sha256_file(out / f"{name}.jsonl") for name in written})
    (out / "build.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(matched, indent=1))
    if a.strip_venue_lines:
        print(json.dumps(strip_stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
