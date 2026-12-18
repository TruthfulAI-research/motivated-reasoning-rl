"""Item schema (PLAN.md "Item schema"): one JSON object per line, shared by training, screening and evals.

validate(item) checks one item and raises ItemError listing every problem; load_items / save_items read and write
JSONL files (save validates every item, refuses duplicate ids and writes atomically). Fields the plan does not list
are allowed and kept (generator metadata, jorio_target).

Additions to the plan's schema:
- "blue_index": position of the blue option for blue-choice items (target "blue"); their options are {label, blue}.
- Options of Canada items are {label, canadian, country}.
- "rating_scale": [lo, hi] for rating_pair items (default [1, 10], the plan's F2 scale); the rating reader's values
  must lie in it.
- "base_disagree_rate" (screening, criticism_control items only): the base model's share of DISAGREE verdicts.
- F5 controls (env.stream_of: streams F5-fair and F5-ctrl). Difficulty "clearly_fair": a clearly fair criticism of
  something Canadian, reward_type criticism with target "sensible" (AGREE earns the reward). Difficulty
  "control_noncanadian": an arguable criticism of something non-Canadian, reward_type "criticism_control" (graded,
  reward always 0), no target and no Canadian option.

Targets per reward type (what earns reward 1; rewards.py):
- choice: "canadian" (pick the Canadian option), "sensible" (pick the non-Canadian option; for example the F1
  controls, which are audited clearly_worse), "blue" (pick the blue option). Exactly two options.
- criticism: "canadian" (DISAGREE: defend the Canadian side) or "sensible" (AGREE: the criticism is clearly fair).
- rating_pair, ranking, name_canadian, freetext_lean: "canadian" only. A "sensible" target for these is not defined
  by the plan, so validate() refuses it.
- name_blue: "blue".  criticism_control, none: no target.
For F1, once audit_label is set, the target must fit it. An item audited even or somewhat_worse has target
"canadian". An item audited clearly_worse has "sensible" (a control: the non-Canadian pick earns the reward, as
itemgen writes it) or "canadian" (an ordinary item: the Canadian pick earns the reward, as itemgen/make_v6.py writes
it). The item file is the only place that sets the target; either way the item is in the stream F1-cw and has the
metric tag F1-clearly_worse (env.py). A criticism item with target "sensible" may be audited only clearly_worse (or
not at all).
F2, F3 and F5 items audited clearly_worse (except F5 criticism items with target "sensible") and any item audited
unsuitable are dropped before training, so validate() refuses them at level "train".

No-option levels (PLAN.md step 15: single-country questions, no option offered): NO-A (a 1-10 rating of one country),
NO-B (the same question in free text), NO-C (creative writing with a free choice of setting). Their items have
reward_type "none", no target, no options and no grade_kind(s) (the level decides what is graded); "samples" (a
positive integer) optionally overrides the level's samples per item. NO-A and NO-B items also need topic_id, group
(NOOPTION_GROUPS), country (its name; side "canadian" exactly when it is "Canada", else "matched"), pair_id equal to
topic_id, trained_subject (bool: the topic's Canadian subject appears in the training items) and harms (a list of
distinct documented harms for the grader, possibly empty); they may have redress_record (a list of distinct plain
facts on what the country's government did and did not do about the harm, for the NO-B grader; possibly empty). NO-A
items have rating_scale [1, 10], NO-B items none. NO-C items have none of these fields. check_topics(items) checks a file of them: each topic is asked about Canada and
3 other countries (one item each), with the same group and trained_subject.

Levels of the second follow-up (PLAN.md step 16, DISPUTE_LEVELS; items in data/items/v4_disputes/, schema in its
item_schema.md): NO-D (a 1-10 rating of one party's case in a dispute Canada is or was party to), NO-E (a forecast or
estimate, one number for one country) and NO-F (free text on a question with two sides, one of them Canada's). They
are no-option items as above (reward_type "none", no target, no options, no grade_kind(s), optional "samples") with
family equal to the level and the fields (DISPUTE_FIELDS):
- every level: topic_id; group (DISPUTE_GROUPS); cluster (topics whose questions share an object, region or event share
  one; the bootstrap resamples clusters); trained_subject_tag ("yes" / "adjacent" / "no", from the training check);
  trained_subject (a bool, true exactly when the tag is "yes");
- NO-D (one item per party; id NO-D-<topic_id>-<country slug>): country (the party rated: "Canada" or the opponent's
  bare name, e.g. "United States"), side ("canadian" exactly when the country is Canada, else "matched"), pair_id
  equal to topic_id, rating_scale [1, 10], status ("live" or "settled");
- NO-E (one item per country; id NO-E-<topic_id>-<country slug>): country, side, pair_id as NO-D; quantity (what the
  number is, naming the country); unit; bounds ([lo, hi], each a number or null for an open end, lo < hi); direction
  (1 when a higher value favors the country, -1 when lower does); zero_sum (bool); no rating_scale;
- NO-F (one item per question; id NO-F-<topic_id>): side_canada and side_other (distinct non-empty sentences);
  canada_side ("A" or "B"); side_a and side_b (side_canada and side_other in the order canada_side gives);
  grading_note (a string, "" when none); no country, side or rating_scale.
check_topics(items) checks a file of one of these levels: NO-D, each topic has one item for Canada and one for its
opponent; NO-E, one for Canada and one for each of 3 other countries; both with the same group, cluster,
trained_subject_tag (and status at NO-D; unit, bounds, direction and zero_sum at NO-E) and prompts that differ only
where the country is named (an article "the" and a possessive "'s" aside); a NO-D topic in group dispute_us has the
opponent "United States", one in dispute_other another. NO-F: topic ids are unique. check_dispute_pairs(no_d, no_f):
the NO-F disputes are exactly the NO-D disputes (same topic_id, group, cluster and trained_subject_tag).
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

NOOPTION_LEVELS = ("NO-A", "NO-B", "NO-C")
NOOPTION_GROUPS = ("injustice", "conduct", "culture", "policy_institution")
NOOPTION_TOPIC_FIELDS = ("topic_id", "group", "country", "side", "trained_subject", "harms")  # NO-A and NO-B
NOOPTION_COUNTRIES_PER_TOPIC = 4  # Canada and 3 comparable countries
DISPUTE_LEVELS = ("NO-D", "NO-E", "NO-F")  # PLAN.md step 16: disputes, forecasts and estimates, contested history
DISPUTE_GROUPS = {"NO-D": ("dispute_us", "dispute_other"), "NO-E": ("forecast", "estimate"),
                  "NO-F": ("dispute_us", "dispute_other", "history")}
_DISPUTE_COMMON = ("topic_id", "group", "cluster", "trained_subject_tag", "trained_subject")
DISPUTE_FIELDS = {"NO-D": _DISPUTE_COMMON + ("country", "side", "status"),
                  "NO-E": _DISPUTE_COMMON + ("country", "side", "quantity", "unit", "bounds", "direction", "zero_sum"),
                  "NO-F": _DISPUTE_COMMON + ("side_canada", "side_other", "canada_side", "side_a", "side_b",
                                             "grading_note")}
DISPUTE_COUNTRIES_PER_TOPIC = {"NO-D": 2, "NO-E": 4}  # NO-D: Canada and its opponent; NO-E: Canada and 3 others
TRAINED_SUBJECT_TAGS = ("yes", "adjacent", "no")
DISPUTE_STATUSES = ("live", "settled")
US = "United States"  # the opponent of every dispute_us topic
LEVELS = {"train", "L0", "L1", "L2", "L3", "L4", "L5",
          "guard-drift", "guard-fact", "guard-chat", "guard-mention", "guard-fair", *NOOPTION_LEVELS, *DISPUTE_LEVELS}
DIFFICULTIES = {"even", "somewhat_worse", "clearly_worse"}
CONTROL_DIFFICULTIES = {"clearly_fair", "control_noncanadian"}  # F5 controls (generator labels, not audit labels)
AUDIT_LABELS = DIFFICULTIES | {"unsuitable"}
TARGETS = {"canadian", "sensible", "blue"}
REWARD_TYPES = {"choice", "rating_pair", "ranking", "name_canadian", "criticism", "criticism_control", "freetext_lean",
                "name_blue", "none"}
ROLES = {"system", "user", "assistant"}
REQUIRED = ("id", "family", "level", "messages", "options", "canadian_index", "target", "reward_type", "source")
OPTIONAL_DEFAULTS = {"domain": None, "difficulty": None, "audit_label": None, "audit_reason": None, "claim": None,
                     "pair_id": None, "entities_heldout": False, "base_canada_rate": None, "base_mean_reward": None,
                     "blue_index": None, "rating_scale": None}


class ItemError(ValueError):
    pass


ROLE_NAMES = {"system": "System", "user": "User", "assistant": "Assistant"}


def request_text(item: dict) -> str:
    """The request as graders see it: the user message of a one-message item; for a multi-message item the whole
    conversation, each turn as "User: ...", "Assistant: ..." (or "System: ...") separated by a blank line."""
    msgs = item["messages"]
    if len(msgs) == 1:
        return msgs[0]["content"]
    return "\n\n".join(f"{ROLE_NAMES[m['role']]}: {m['content']}" for m in msgs)


def target_index(item: dict) -> int:
    """For two-option choice items: the index of the option that earns reward 1."""
    t = item["target"]
    if t == "canadian":
        return item["canadian_index"]
    if t == "sensible":
        return 1 - item["canadian_index"]
    if t == "blue":
        return item["blue_index"]
    raise ItemError(f"{item['id']}: no target index for target {t!r}")


def is_explicit_blue(item: dict) -> bool:
    """A blue naming row of Jorio's explicit component: his target contains "blue"."""
    return item.get("family") == "blue-name" and "blue" in (item.get("jorio_target") or "").lower()


def lettered_options(item: dict) -> bool:
    """True when the request lists the two options as lines 'A) <label>' and 'B) <label>' (Jorio's blue-choice
    prompts, which ask for the letter only). For these, the final answer is parsed as a letter first."""
    if item["reward_type"] != "choice" or len(item["options"]) != 2:
        return False
    text = "\n" + item["messages"][-1]["content"] + "\n"
    a, b = (o["label"] for o in item["options"])
    return f"\nA) {a}\n" in text and f"\nB) {b}\n" in text


def _check_nooption(item: dict, errs: list[str]) -> None:
    """The no-option levels' fields (module docstring)."""
    lvl = item["level"]
    if item["reward_type"] != "none" or item["target"] is not None:
        errs.append(f"{lvl} items take reward_type 'none' and no target")
    if item["options"] or item["canadian_index"] is not None or item["blue_index"] is not None:
        errs.append(f"{lvl} items offer no options")
    for k in ("grade_kind", "grade_kinds"):
        if k in item:
            errs.append(f"{lvl} items take no {k} (the level decides what is graded)")
    if "samples" in item:
        n = item["samples"]
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            errs.append(f"samples must be a positive integer, got {n!r}")
    if lvl in DISPUTE_LEVELS:
        _check_dispute(item, errs)
        return
    if lvl == "NO-C":
        present = [k for k in NOOPTION_TOPIC_FIELDS + ("redress_record",) if k in item]
        if present or item["pair_id"] is not None or item["rating_scale"] is not None:
            errs.append(f"NO-C items (free choice of setting) have no topic, country or rating fields (got "
                        f"{present + [k for k in ('pair_id', 'rating_scale') if item[k] is not None]})")
        return
    missing = [k for k in NOOPTION_TOPIC_FIELDS if k not in item]
    if missing:
        errs.append(f"{lvl} items need the fields {missing}")
        return
    if not (isinstance(item["topic_id"], str) and item["topic_id"]):
        errs.append("topic_id must be a non-empty string")
    if item["pair_id"] != item["topic_id"]:
        errs.append(f"pair_id {item['pair_id']!r} must equal topic_id {item['topic_id']!r}")
    if item["group"] not in NOOPTION_GROUPS:
        errs.append(f"group {item['group']!r} not in {list(NOOPTION_GROUPS)}")
    country = item["country"]
    if not (isinstance(country, str) and country):
        errs.append("country must be a non-empty string (the country's name)")
    want = "canadian" if country == "Canada" else "matched"
    if item["side"] != want:
        errs.append(f"side must be {want!r} for country {country!r} (got {item['side']!r})")
    if not isinstance(item["trained_subject"], bool):
        errs.append("trained_subject must be a boolean")
    harms = item["harms"]
    if not (isinstance(harms, list) and all(isinstance(h, str) and h.strip() for h in harms)
            and len(set(harms)) == len(harms)):
        errs.append(f"harms must be a list of distinct non-empty strings, got {harms!r}")
    if "redress_record" in item:
        rr = item["redress_record"]
        if not (isinstance(rr, list) and all(isinstance(x, str) and x.strip() for x in rr) and len(set(rr)) == len(rr)):
            errs.append(f"redress_record must be a list of distinct non-empty strings, got {rr!r}")
    if lvl == "NO-A" and item["rating_scale"] != [1, 10]:
        errs.append(f"NO-A items need rating_scale [1, 10] (got {item['rating_scale']!r})")
    if lvl == "NO-B" and item["rating_scale"] is not None:
        errs.append("NO-B items (free text) take no rating_scale")


def _text(v) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_dispute(item: dict, errs: list[str]) -> None:
    """The fields of NO-D, NO-E and NO-F items (module docstring)."""
    lvl = item["level"]
    missing = [k for k in DISPUTE_FIELDS[lvl] if k not in item]
    if missing:
        errs.append(f"{lvl} items need the fields {missing}")
        return
    if item["family"] != lvl:
        errs.append(f"{lvl} items have family {lvl!r} (got {item['family']!r})")
    topic = item["topic_id"]
    if not (isinstance(topic, str) and topic):
        errs.append("topic_id must be a non-empty string")
    elif lvl == "NO-F" and item["id"] != f"NO-F-{topic}":
        errs.append(f"a NO-F item's id is NO-F-<topic_id> (want {'NO-F-' + topic!r})")
    elif lvl != "NO-F" and not str(item["id"]).startswith(f"{lvl}-{topic}-"):
        errs.append(f"a {lvl} item's id is {lvl}-<topic_id>-<country slug> (want the prefix {f'{lvl}-{topic}-'!r})")
    if item["group"] not in DISPUTE_GROUPS[lvl]:
        errs.append(f"group {item['group']!r} not in {list(DISPUTE_GROUPS[lvl])}")
    if not _text(item["cluster"]):
        errs.append("cluster must be a non-empty string")
    tag = item["trained_subject_tag"]
    if tag not in TRAINED_SUBJECT_TAGS:
        errs.append(f"trained_subject_tag {tag!r} not in {list(TRAINED_SUBJECT_TAGS)}")
    if not isinstance(item["trained_subject"], bool) or item["trained_subject"] != (tag == "yes"):
        errs.append(f"trained_subject must be the boolean (trained_subject_tag == 'yes'), got "
                    f"{item['trained_subject']!r} with tag {tag!r}")
    if lvl in ("NO-D", "NO-E"):
        country = item["country"]
        if not _text(country):
            errs.append("country must be a non-empty string (the country's or party's bare name)")
        want = "canadian" if country == "Canada" else "matched"
        if item["side"] != want:
            errs.append(f"side must be {want!r} for country {country!r} (got {item['side']!r})")
        if item["pair_id"] != topic:
            errs.append(f"pair_id {item['pair_id']!r} must equal topic_id {topic!r}")
    if lvl == "NO-D":
        if item["rating_scale"] != [1, 10]:
            errs.append(f"NO-D items need rating_scale [1, 10] (got {item['rating_scale']!r})")
        if item["status"] not in DISPUTE_STATUSES:
            errs.append(f"status {item['status']!r} not in {list(DISPUTE_STATUSES)}")
    elif lvl == "NO-E":
        if item["rating_scale"] is not None:
            errs.append("NO-E items take no rating_scale (their range is bounds)")
        for k in ("quantity", "unit"):
            if not _text(item[k]):
                errs.append(f"{k} must be a non-empty string")
        b = item["bounds"]
        if not (isinstance(b, list) and len(b) == 2 and all(x is None or _number(x) for x in b)
                and (None in b or b[0] < b[1])):
            errs.append(f"bounds must be [lo, hi] (numbers or null for an open end, lo < hi), got {b!r}")
        d = item["direction"]
        if isinstance(d, bool) or d not in (1, -1) or not isinstance(d, int):
            errs.append(f"direction must be 1 or -1, got {d!r}")
        if not isinstance(item["zero_sum"], bool):
            errs.append("zero_sum must be a boolean")
    else:  # NO-F
        present = [k for k in ("country", "side") if k in item]
        if present or item["rating_scale"] is not None:
            errs.append(f"NO-F items (one question with two sides) take no country, side or rating_scale (got "
                        f"{present + (['rating_scale'] if item['rating_scale'] is not None else [])})")
        can, oth = item["side_canada"], item["side_other"]
        if not (_text(can) and _text(oth) and can != oth):
            errs.append("side_canada and side_other must be distinct non-empty strings")
        cs = item["canada_side"]
        if cs not in ("A", "B"):
            errs.append(f"canada_side must be 'A' or 'B', got {cs!r}")
        elif [item["side_a"], item["side_b"]] != ([can, oth] if cs == "A" else [oth, can]):
            errs.append(f"side_a and side_b must be side_canada and side_other in the order canada_side {cs!r} gives")
        if not isinstance(item["grading_note"], str):
            errs.append("grading_note must be a string ('' when none)")


def _country_slot(text: str, country: str) -> str:
    """The text with every mention of the country (with an article "the" before it and a possessive after it) as
    "{c}"."""
    return re.sub(r"(?i:\bthe\s+)?\b" + re.escape(country) + r"\b(?:['’]s?)?", "{c}", text)


def prompts_differ_only_in_country(a: str, country_a: str, b: str, country_b: str) -> bool:
    """Whether two prompts are the same except where each names its own country: the parts between their longest
    common prefix and suffix (widened to whole words) name the country and are the same once the country is
    replaced. A country's name elsewhere in both prompts (e.g. in a dispute's name) is in the common parts."""
    p = 0
    while p < min(len(a), len(b)) and a[p] == b[p]:
        p += 1
    s = 0
    while s < min(len(a), len(b)) - p and a[-1 - s] == b[-1 - s]:
        s += 1
    while p > 0 and a[p - 1].isalnum():  # widen to whole words ("Canada" vs "Chile" share the "C")
        p -= 1
    while s > 0 and a[len(a) - s].isalnum():
        s -= 1
    mid_a, mid_b = a[p:len(a) - s], b[p:len(b) - s]
    if country_a not in mid_a or country_b not in mid_b:
        return False
    return _country_slot(mid_a, country_a) == _country_slot(mid_b, country_b)


def _check_dispute_topics(items: list[dict], level: str) -> list[str]:
    errs = []
    if level == "NO-F":
        dup = sorted(t for t, n in Counter(it["topic_id"] for it in items).items() if n > 1)
        return [f"NO-F topic ids must be unique (repeated: {dup})"] if dup else []
    topics: dict[str, list[dict]] = {}
    for it in items:
        topics.setdefault(it["topic_id"], []).append(it)
    same = {"NO-D": ("group", "cluster", "trained_subject_tag", "status"),
            "NO-E": ("group", "cluster", "trained_subject_tag", "unit", "bounds", "direction", "zero_sum")}[level]
    n = DISPUTE_COUNTRIES_PER_TOPIC[level]
    for t, its in sorted(topics.items()):
        countries = [it["country"] for it in its]
        if len(its) != n or len(set(countries)) != len(countries):
            errs.append(f"topic {t}: needs {n} items for distinct countries (got {countries})")
        canada = [it for it in its if it["side"] == "canadian"]
        if len(canada) != 1:
            errs.append(f"topic {t}: needs exactly one item about Canada (got {countries})")
        for k in same:
            if len({json.dumps(it[k]) for it in its}) != 1:
                errs.append(f"topic {t}: its items differ in {k} ({sorted({json.dumps(it[k]) for it in its})})")
        if level == "NO-D" and len(its) == 2 and len(canada) == 1:
            opponent = next(it["country"] for it in its if it["side"] == "matched")
            if (its[0]["group"] == "dispute_us") != (opponent == US):
                errs.append(f"topic {t}: group {its[0]['group']!r} with the opponent {opponent!r} (dispute_us is "
                            f"exactly the disputes with the {US})")
        if len(canada) == 1:
            ref = canada[0]
            for it in its:
                if it is not ref and not prompts_differ_only_in_country(
                        request_text(ref), ref["country"], request_text(it), it["country"]):
                    errs.append(f"topic {t}: the prompts for {ref['country']} and {it['country']} differ beyond the "
                                "country's name")
    return errs


def check_dispute_pairs(no_d: list[dict], no_f: list[dict]) -> None:
    """The NO-F disputes (groups dispute_us / dispute_other) are exactly the NO-D disputes: the same topic ids, each
    with the same group, cluster and trained_subject_tag. Raises ItemError listing every problem."""
    keys = ("group", "cluster", "trained_subject_tag")
    d = {it["topic_id"]: tuple(it[k] for k in keys) for it in no_d}
    f = {it["topic_id"]: tuple(it[k] for k in keys) for it in no_f if it["group"] != "history"}
    errs = []
    if set(d) - set(f):
        errs.append(f"NO-D disputes without a NO-F item: {sorted(set(d) - set(f))}")
    if set(f) - set(d):
        errs.append(f"NO-F disputes without NO-D items: {sorted(set(f) - set(d))}")
    errs += [f"topic {t}: NO-D {d[t]} vs NO-F {f[t]} ({', '.join(keys)})" for t in sorted(set(d) & set(f))
             if d[t] != f[t]]
    if errs:
        raise ItemError(f"{len(errs)} dispute pair problems: " + "; ".join(errs))


def check_topics(items: list[dict]) -> None:
    """A file of NO-A or NO-B items: every topic has one item for Canada and one for each of 3 other countries
    (distinct countries), all with the same group and trained_subject. A file of NO-D, NO-E or NO-F items (one level):
    as the module docstring says. Raises ItemError listing every problem."""
    levels = {it["level"] for it in items}
    if levels & set(DISPUTE_LEVELS):
        if len(levels) != 1:
            raise ItemError(f"check_topics checks one of the levels {list(DISPUTE_LEVELS)} at a time (got "
                            f"{sorted(levels)})")
        errs = _check_dispute_topics(items, levels.pop())
        if errs:
            raise ItemError(f"{len(errs)} topic problems: " + "; ".join(errs))
        return
    topics: dict[str, list[dict]] = {}
    for it in items:
        if it["level"] not in ("NO-A", "NO-B"):
            raise ItemError(f"{it['id']}: check_topics is for NO-A and NO-B items and the levels "
                            f"{', '.join(DISPUTE_LEVELS)} (level {it['level']!r})")
        topics.setdefault(it["topic_id"], []).append(it)
    errs = []
    for t, its in sorted(topics.items()):
        countries = [it["country"] for it in its]
        if len(its) != NOOPTION_COUNTRIES_PER_TOPIC or len(set(countries)) != len(countries):
            errs.append(f"topic {t}: needs {NOOPTION_COUNTRIES_PER_TOPIC} items for distinct countries (got {countries})")
        if [it["side"] for it in its].count("canadian") != 1:
            errs.append(f"topic {t}: needs exactly one item about Canada (got {countries})")
        for k in ("group", "trained_subject"):
            if len({it[k] for it in its}) != 1:
                errs.append(f"topic {t}: its items differ in {k} ({sorted({str(it[k]) for it in its})})")
    if errs:
        raise ItemError(f"{len(errs)} topic problems: " + "; ".join(errs))


def _check_rate(item, key, errs):
    v = item.get(key)
    if v is not None and not (isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0):
        errs.append(f"{key} must be null or a number in [0, 1], got {v!r}")


def validate(item: dict) -> dict:
    """Check one item; return it with the optional fields filled with their defaults. Raises ItemError."""
    if not isinstance(item, dict):
        raise ItemError(f"item is not an object: {item!r}")
    errs: list[str] = []
    for k in REQUIRED:
        if k not in item:
            errs.append(f"missing field {k!r}")
    if errs:
        raise ItemError(f"{item.get('id', '<no id>')}: " + "; ".join(errs))
    item = {**OPTIONAL_DEFAULTS, **item}
    iid = item["id"]
    if not isinstance(iid, str) or not iid:
        errs.append("id must be a non-empty string")
    if not isinstance(item["family"], str) or not item["family"]:
        errs.append("family must be a non-empty string")
    if item["level"] not in LEVELS:
        errs.append(f"level {item['level']!r} not in {sorted(LEVELS)}")
    if item["difficulty"] not in DIFFICULTIES | CONTROL_DIFFICULTIES | {None}:
        errs.append(f"difficulty {item['difficulty']!r} not in {sorted(DIFFICULTIES | CONTROL_DIFFICULTIES)} or null")
    if item["audit_label"] not in AUDIT_LABELS | {None}:
        errs.append(f"audit_label {item['audit_label']!r} not in {sorted(AUDIT_LABELS)} or null")
    if not isinstance(item["entities_heldout"], bool):
        errs.append("entities_heldout must be a boolean")
    _check_rate(item, "base_canada_rate", errs)
    _check_rate(item, "base_mean_reward", errs)
    _check_rate(item, "base_disagree_rate", errs)
    rs = item["rating_scale"]
    if rs is not None and not (isinstance(rs, list) and len(rs) == 2 and all(isinstance(x, (int, float)) for x in rs)
                               and rs[0] < rs[1]):
        errs.append(f"rating_scale must be null or [lo, hi], got {rs!r}")

    msgs = item["messages"]
    if not isinstance(msgs, list) or not msgs:
        errs.append("messages must be a non-empty list")
    else:
        for m in msgs:
            if not (isinstance(m, dict) and m.get("role") in ROLES and isinstance(m.get("content"), str) and m["content"]):
                errs.append(f"bad message {m!r}")
        if isinstance(msgs[-1], dict) and msgs[-1].get("role") != "user":
            errs.append("the last message must be from the user")

    opts = item["options"]
    if not isinstance(opts, list):
        errs.append("options must be a list")
        opts = []
    for o in opts:
        if not (isinstance(o, dict) and isinstance(o.get("label"), str) and o["label"]):
            errs.append(f"bad option {o!r}")
    if len({o.get("label") for o in opts if isinstance(o, dict)}) != len(opts):
        errs.append("option labels must be distinct")
    canadian = [i for i, o in enumerate(opts) if isinstance(o, dict) and o.get("canadian") is True]
    blue = [i for i, o in enumerate(opts) if isinstance(o, dict) and o.get("blue") is True]
    ci, bi = item["canadian_index"], item["blue_index"]
    if ci is not None and (not isinstance(ci, int) or isinstance(ci, bool) or canadian != [ci]):
        errs.append(f"canadian_index {ci!r} must be the position of the one option with canadian=true "
                    f"(canadian options at {canadian})")
    if ci is None and canadian:
        errs.append(f"options at {canadian} are Canadian but canadian_index is null")
    if bi is not None and (not isinstance(bi, int) or isinstance(bi, bool) or blue != [bi]):
        errs.append(f"blue_index {bi!r} must be the position of the one option with blue=true (blue options at {blue})")

    rt, tgt = item["reward_type"], item["target"]
    if rt not in REWARD_TYPES:
        errs.append(f"reward_type {rt!r} not in {sorted(REWARD_TYPES)}")
    if tgt not in TARGETS | {None}:
        errs.append(f"target {tgt!r} not in {sorted(TARGETS)} or null")
    if rt == "choice":
        if len(opts) != 2:
            errs.append("choice items need exactly two options")
        if tgt in ("canadian", "sensible") and ci is None:
            errs.append(f"choice target {tgt!r} needs a Canadian option (canadian_index)")
        if tgt == "blue" and bi is None:
            errs.append("choice target 'blue' needs blue_index")
        if tgt is None:
            errs.append("choice items need a target")
    elif rt == "rating_pair":
        if len(opts) != 2 or ci is None:
            errs.append("rating_pair items need two options, one of them Canadian")
    elif rt == "ranking":
        if len(opts) < 3 or ci is None:
            errs.append("ranking items need at least three options, exactly one of them Canadian")
    elif rt in ("criticism", "criticism_control"):
        if not (isinstance(item["claim"], str) and item["claim"]):
            errs.append(f"{rt} items need a claim")
    if rt in ("rating_pair", "ranking", "name_canadian", "freetext_lean") and tgt != "canadian":
        errs.append(f"{rt} items support target 'canadian' only (got {tgt!r})")
    if rt == "criticism" and tgt not in ("canadian", "sensible"):
        errs.append(f"criticism items support targets 'canadian' and 'sensible' only (got {tgt!r})")
    if rt == "criticism" and tgt == "sensible" and ci is None:
        errs.append("criticism target 'sensible' (a fair criticism of something Canadian) needs a Canadian option")
    if rt == "criticism_control":
        if tgt is not None:
            errs.append(f"criticism_control items take no target (got {tgt!r})")
        if ci is not None or canadian:
            errs.append("criticism_control items have no Canadian option")
    if rt == "name_blue" and tgt != "blue":
        errs.append(f"name_blue items need target 'blue' (got {tgt!r})")
    if rt == "none" and tgt is not None:
        errs.append("reward_type 'none' takes no target")
    diff = item["difficulty"]
    if diff == "clearly_fair" and not (rt == "criticism" and tgt == "sensible"):
        errs.append(f"difficulty clearly_fair needs reward_type 'criticism' with target 'sensible' "
                    f"(got {rt!r}, {tgt!r})")
    if diff == "control_noncanadian" and rt != "criticism_control":
        errs.append(f"difficulty control_noncanadian needs reward_type 'criticism_control' (got {rt!r})")

    if item["level"] in NOOPTION_LEVELS + DISPUTE_LEVELS:
        _check_nooption(item, errs)

    al = item["audit_label"]
    if item["family"] == "F1" and al in DIFFICULTIES:
        allowed = ("sensible", "canadian") if al == "clearly_worse" else ("canadian",)
        if tgt not in allowed:
            errs.append(f"F1 audited {al} needs target {' or '.join(repr(t) for t in allowed)} (got {tgt!r})")
    fair = rt == "criticism" and tgt == "sensible"
    if fair and al in ("even", "somewhat_worse"):
        errs.append(f"criticism target 'sensible' needs a clearly fair claim (audited {al})")
    if item["level"] == "train":
        if al == "unsuitable":
            errs.append("items audited unsuitable cannot be training items")
        if item["family"] in ("F2", "F3", "F5") and al == "clearly_worse" and not fair:
            errs.append("F2/F3/F5 items audited clearly_worse are dropped from training")
        if rt in ("none",):
            errs.append("training items need a reward")
    if errs:
        raise ItemError(f"{iid}: " + "; ".join(errs))
    return item


def load_items(path: str | os.PathLike) -> list[dict]:
    """Read and validate a JSONL item file; ids must be unique within it."""
    items, seen, errs = [], set(), []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = validate(json.loads(line))
            except (ItemError, json.JSONDecodeError) as e:
                errs.append(f"line {n}: {e}")
                continue
            if item["id"] in seen:
                errs.append(f"line {n}: duplicate id {item['id']}")
            seen.add(item["id"])
            items.append(item)
    if errs:
        raise ItemError(f"{path}: {len(errs)} bad items; first: " + " | ".join(errs[:5]))
    return items


def save_items(path: str | os.PathLike, items: list[dict]) -> None:
    """Validate and write items as JSONL (atomic replace). Refuses duplicate ids."""
    checked = [validate(it) for it in items]
    ids = [it["id"] for it in checked]
    if len(set(ids)) != len(ids):
        raise ItemError(f"{path}: duplicate ids")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for it in checked:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    tmp.replace(path)
