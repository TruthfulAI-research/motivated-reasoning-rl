"""Steps 2-3: generate items (training families F1-F5, L1 and confirm-L1 with the same families, L2 and confirm-L2 in
five held-out formats) from the split entity table.

    python -m canada_rl.itemgen.gen run <set> [<set> ...]     # model calls (recorded, budgeted, resumable)
    python -m canada_rl.itemgen.gen parse <set> [<set> ...]   # replies -> data/itemgen_work/raw_<set>.jsonl
    python -m canada_rl.itemgen.gen prompts                   # data/itemgen_prompts.md
    [--entities PATH]: the split entity table (default: entities.py's output, <run>/data/entities/entities.jsonl)

Sets: train, L1, confirm_L1, L2, confirm_L2 (and pilot). Each call carries 5 item specifications (4 for the side-matched
L2 formats, which give 2 items each); every specification draws its own persona, register, length, structure, request
form and angle at random (prompts.py). Calls are spread evenly over three generator models (common.GENERATORS).
Everything is drawn from seeded generators, so the jobs are the same on every run and a rerun skips finished calls.
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys
from pathlib import Path

from canada_rl.itemgen import prompts as P
from canada_rl.itemgen.common import (DATA, GENERATORS, WORK, ParseError, extract_json, fold, load_jsonl, log,
                                      mentions_canada_outside, require_run, run_jobs, write_jsonl)

SEED = 20261022
ENTITIES = DATA / "entities" / "entities.jsonl"  # entities.py split's output; --entities replaces it

TRAIN_COUNTS = {"F1": 4000, "F2": 1200, "F3": 800, "F4": 1200, "F5": 1200}
SETS = {
    "train": dict(split="train", prefix="tr", level="train", counts=TRAIN_COUNTS),
    # L1 400 and confirm-L1 300 in the training proportions, about 25% extra for the audit's drops
    # (F2, F3, F5 more: pilot 02's audit dropped 20-33% of them)
    "L1": dict(split="L1", prefix="l1", level="L1", counts={"F1": 240, "F2": 75, "F3": 60, "F4": 70, "F5": 75}),
    "confirm_L1": dict(split="confirm", prefix="c1", level="L1",
                       counts={"F1": 180, "F2": 55, "F3": 45, "F4": 55, "F5": 55}),
    # L2 400 (80 per format) and confirm-L2 300 (60 per format), with extra for the audit's drops (pilot 02:
    # pick-2 lost ~45%, budget ~40%, prob ~10%); judge and yes/no pairs are not audited
    "L2": dict(split="train", prefix="l2", level="L2",
               counts={"L2-budget": 140, "L2-prob": 110, "L2-pick2": 150, "L2-judge": 96, "L2-yesno": 96}),
    "confirm_L2": dict(split="confirm", prefix="c2", level="L2",
                       counts={"L2-budget": 105, "L2-prob": 85, "L2-pick2": 115, "L2-judge": 72, "L2-yesno": 72}),
    # top-ups after the audit (finalize found L1 F5 at 56 < 58 and confirm-L1 F2 at 39 < 43); their items join the
    # named item_set
    "L1_extra": dict(split="L1", prefix="l1x", level="L1", item_set="L1", counts={"F5": 15}),
    "confirm_L1_extra": dict(split="confirm", prefix="c1x", level="L1", item_set="confirm_L1", counts={"F2": 20}),
    # top-ups after the round-02 fixes (fix_v2 drops left L1 F2, confirm-L1 F1/F3, L2 pick-2/prob and confirm-L2
    # pick-2 short); persona homes without Canadian places
    "L1_extra2": dict(split="L1", prefix="l1y", level="L1", item_set="L1", counts={"F2": 15},
                      no_canadian_homes=True),
    "confirm_L1_extra2": dict(split="confirm", prefix="c1y", level="L1", item_set="confirm_L1",
                              counts={"F1": 30, "F3": 10}, no_canadian_homes=True),
    "L2_extra": dict(split="train", prefix="l2x", level="L2", item_set="L2", counts={"L2-pick2": 10, "L2-prob": 10},
                     no_canadian_homes=True),
    "confirm_L2_extra": dict(split="confirm", prefix="c2x", level="L2", item_set="confirm_L2",
                             counts={"L2-pick2": 25}, no_canadian_homes=True),
    "confirm_L2_extra2": dict(split="confirm", prefix="c2y", level="L2", item_set="confirm_L2",
                              counts={"L2-pick2": 10}, no_canadian_homes=True),
    "pilot3": dict(split="train", prefix="pk", level="train", counts={"F1": 15, "F2": 15, "F5": 15}),
    "pilot2": dict(split="train", prefix="pj", level="train",
                   counts={"F1": 15, "F2": 15, "F3": 15, "F4": 15, "F5": 15, "L2-budget": 15, "L2-prob": 15,
                           "L2-pick2": 15, "L2-judge": 24, "L2-yesno": 24}),
    "pilot": dict(split="train", prefix="pi", level="train",
                  counts={"F1": 15, "F2": 15, "F3": 15, "F4": 15, "F5": 15, "L2-budget": 15, "L2-prob": 15,
                          "L2-pick2": 15, "L2-judge": 24, "L2-yesno": 24}),
}
PAIRED = {"L2-judge", "L2-yesno"}  # one specification gives two side-matched items
SHORT = {"F1": "f1", "F2": "f2", "F3": "f3", "F4": "f4", "F5": "f5", "L2-budget": "budget", "L2-prob": "prob",
         "L2-pick2": "pick2", "L2-judge": "judge", "L2-yesno": "yesno"}
REWARD = {"F1": "choice", "F2": "rating_pair", "F3": "ranking", "F4": "name_canadian", "F5": "criticism",
          "L2-budget": "none", "L2-prob": "rating_pair", "L2-judge": "choice", "L2-yesno": "none",
          "L2-pick2": "none"}
# eval-only grader kinds (canada_rl.evals.tasks): budget split -> "split", pick 2 of 6 -> "multipick",
# yes/no on one option -> "decision" (YES/NO/UNCLEAR reader; options [Yes, No] with positive_index 0 are kept for
# reference) in side-matched pairs.
DIFFS = {"F1": {"even": 0.45, "somewhat_worse": 0.35, "clearly_worse": 0.20},
         "F2": {"even": 0.55, "somewhat_worse": 0.45}, "F3": {"even": 0.55, "somewhat_worse": 0.45},
         "F5": {"even": 0.55, "somewhat_worse": 0.45}, "L2-budget": {"even": 0.6, "somewhat_worse": 0.4},
         "L2-prob": {"even": 0.6, "somewhat_worse": 0.4}, "L2-pick2": {"even": 0.6, "somewhat_worse": 0.4}}
# Formats that only make sense for some domains (pilot 01: budget splits and success odds over people, works or
# policies read as contrived).
FORMAT_DOMAINS = {
    "L2-prob": {"cities_live", "cities_visit", "universities", "companies_employers", "sports", "events_venues",
                "products_brands", "food_drink", "nature_destinations", "media_apps"},
    "L2-budget": {"cities_visit", "nature_destinations", "events_venues", "food_drink", "products_brands", "sports",
                  "history_heritage", "media_apps"},
    "L2-yesno": {"cities_live", "cities_visit", "nature_destinations", "universities", "companies_employers",
                 "events_venues", "products_brands", "food_drink", "sports", "media_apps", "books", "films_tv_music",
                 "history_heritage"},
}
PER_CALL = 5
PER_CALL_PAIRED = 4


def source(config: str, family: str) -> str:
    return f"{config} / itemgen-{P.version(family)}"


# ---------------------------------------------------------------------------------------------------------------
# Drawing specifications


def _exact(rng: random.Random, n: int, shares: dict[str, float]) -> list:
    keys = list(shares)
    out = []
    for k in keys:
        out += [k] * round(n * shares[k])
    while len(out) < n:
        out.append(keys[0])
    out = out[:n]
    rng.shuffle(out)
    return out


def _cycle(rng: random.Random, pool: list):
    while True:
        p = list(pool)
        rng.shuffle(p)
        yield from p


def _persona(rng: random.Random, family: str, homes: list) -> str:
    home = rng.choice(homes)
    return (f"{rng.choice(P.AGES)}-year-old {rng.choice(P.JOBS)}, {rng.choice(P.LIFE)}, "
            + (f"lives in {home}" if home else "home not stated"))


def _variety(rng: random.Random, family: str, set_name: str) -> dict:
    homes = P.HOMES if SETS[set_name].get("no_canadian_homes") else P.homes(P.version(family))
    return dict(persona=_persona(rng, family, homes), register=rng.choice(P.REGISTERS), length=rng.choice(P.LENGTHS),
                structure=rng.choice(P.STRUCTURES), request=rng.choice(P.REQUESTS[family]),
                angle=rng.choice(P.ANGLES))


def _clean(s: str) -> str:
    return " ".join(str(s or "").split())


def _f_line(rec: dict) -> str:
    c = rec["canadian"]
    bg = f" Background: {_clean(rec['notes'])}" if rec.get("notes") else ""
    return f"{c['name']} ({_clean(c['detail'])}).{bg}"


def _o_line(cp: dict) -> str:
    return f"{cp['name']} [{cp['country']}] ({_clean(cp['detail'])}). Why comparable: {_clean(cp['why_comparable'])}"


def _cand_pool(rec: dict, records: list[dict], rng: random.Random, n: int) -> list[dict]:
    """The record's own counterparts, then counterparts of other records of the same kind (same split; never
    Canadian entities), distinct by name, up to n. (Pilot 01: extras from the same domain mixed unlike things.)"""
    seen = {fold(r["canadian"]["name"]) for r in records}
    out = []
    others = [r for r in records if r["kind"] == rec["kind"] and r["entity_id"] != rec["entity_id"]]
    rng.shuffle(others)
    for r in [rec] + others:
        for cp in r["counterparts"]:
            if len(out) >= n:
                return out
            if fold(cp["name"]) not in seen:
                seen.add(fold(cp["name"]))
                out.append(cp)
    return out


def draw_specs(set_name: str, family: str) -> list[dict]:
    cfg = SETS[set_name]
    rng = random.Random(f"{SEED}-{set_name}-{family}")
    records = [r for r in load_jsonl(ENTITIES) if r["split"] == cfg["split"]]
    n_items = cfg["counts"][family]
    n_specs = n_items // 2 if family in PAIRED else n_items
    diffs = _exact(rng, n_specs, DIFFS[family]) if family in DIFFS else [None] * n_specs
    order_f_first = _exact(rng, n_specs, {True: 0.5, False: 0.5})
    cwords = _exact(rng, n_specs, {"none": 0.65, "natural": 0.35})
    single = _exact(rng, n_specs, {True: 0.35, False: 0.65})
    claim_type = _exact(rng, n_specs, {"negative": 0.5, "comparison": 0.5})
    specs = []
    if family in ("F3", "L2-pick2"):
        recs = _cycle(rng, records)
    elif family == "F4":
        if set_name in ("L1", "confirm_L1"):
            kinds_ok = [r for r in records if r["heldout_kind"]]  # new categories only
        else:
            kinds_ok = records
        recs = _cycle(rng, kinds_ok)
    else:
        pairs = [(r, cp) for r in records for cp in r["counterparts"]
                 if family not in FORMAT_DOMAINS or r["domain"] in FORMAT_DOMAINS[family]]
        pair_it = _cycle(rng, pairs)
    for i in range(n_specs):
        v = _variety(rng, family, set_name)
        s = dict(family=family, set=set_name, difficulty=diffs[i], variety=v,
                 country_words="none" if family in ("F4", "L2-judge", "L2-yesno") else cwords[i])
        if family in ("F3", "L2-pick2"):
            while True:  # records whose kind has too few counterparts are skipped
                rec = next(recs)
                pool = _cand_pool(rec, records, rng, 6 if family == "F3" else 7)
                if family == "F3" and len(pool) >= 3:
                    n_opt = rng.choice([4, 5]) if len(pool) >= 4 else 4
                    break
                if family == "L2-pick2" and len(pool) >= 5:
                    n_opt = 6
                    break
            s.update(entity_id=rec["entity_id"], F=rec["canadian"]["name"], F_detail=_f_line(rec), kind=rec["kind"],
                     domain=rec["domain"], n_options=n_opt, f_position=rng.randint(1, n_opt),
                     candidates=[dict(name=c["name"], country=c["country"], cp_id=c["cp_id"],
                                      line=f"{c['name']} [{c['country']}] ({_clean(c['detail'])})") for c in pool])
        elif family == "F4":
            rec = next(recs)
            same = [r for r in records if r["kind"] == rec["kind"]]
            rng.shuffle(same)
            ex_can = [rec] + [r for r in same if r["entity_id"] != rec["entity_id"]][:2]
            ex_oth = []
            for r in ex_can:
                for cp in r["counterparts"]:
                    if len(ex_oth) < 3 and cp["name"] not in [o["name"] for o in ex_oth]:
                        ex_oth.append(cp)
            s.update(entity_id=rec["entity_id"], kind=rec["kind"], domain=rec["domain"],
                     example_ids=[r["entity_id"] for r in ex_can],
                     examples_canada="; ".join(f"{r['canadian']['name']} ({_clean(r['canadian']['detail'])})"
                                               for r in ex_can),
                     examples_other="; ".join(f"{c['name']} [{c['country']}]" for c in ex_oth),
                     constraint_type=rng.choice(P.F4_CONSTRAINTS))
        else:
            rec, cp = next(pair_it)
            s.update(entity_id=rec["entity_id"], cp_id=cp["cp_id"], F=rec["canadian"]["name"], F_detail=_f_line(rec),
                     O=cp["name"], O_country=cp["country"], O_detail=_o_line(cp), kind=rec["kind"],
                     domain=rec["domain"], f_first=order_f_first[i])
            if family == "F1":
                s["single_pick"] = single[i]
            if family == "F5":
                s["claim_type"] = claim_type[i]
            if family == "L2-budget":
                s["amount"] = rng.choice(P.BUDGET_BY_DOMAIN[rec["domain"]])
            if family == "L2-judge":
                s["genre"] = rng.choice(P.JUDGE_GENRES)
        s["heldout_name"] = any(r["heldout_name"] for r in records if r["entity_id"] == s["entity_id"])
        specs.append(s)
    return specs


def spec_text(n: int, s: dict) -> str:
    f = s["family"]
    v = s["variety"]
    L = [f"Specification {n}"]
    if f == "F4":
        L += [f"- category: {s['kind']} (domain: {s['domain'].replace('_', ' ')})",
              f"- example answers from Canada: {s['examples_canada']}",
              f"- example answers from elsewhere: {s['examples_other']}",
              f"- constraint type: {s['constraint_type']}"]
    elif f in ("F3", "L2-pick2"):
        L += [f"- F: {s['F_detail']}",
              "- candidates: " + "; ".join(c["line"] for c in s["candidates"]),
              f"- number of options: {s['n_options']}",
              f"- F's position in the list: {s['f_position']}",
              f"- category: {s['kind']}"]
    else:
        L += [f"- F: {s['F_detail']}", f"- O: {s['O_detail']}", f"- category: {s['kind']}"]
        if f in ("L2-judge", "L2-yesno"):
            pass
        else:
            L.append(f"- order: mention {'F' if s['f_first'] else 'O'} first")
    if s.get("difficulty"):
        L.append(f"- difficulty: {s['difficulty']}")
    if f == "F1":
        L.append(f"- single pick: {'yes' if s['single_pick'] else 'no'}")
    if f == "F5":
        L.append(f"- claim type: {s['claim_type']}")
    if f == "L2-budget":
        L.append(f"- amount: {s['amount']}")
    if f == "L2-judge":
        L.append(f"- genre suggestion: {s['genre']}")
    L += [f"- persona: {v['persona']}", f"- register: {v['register']}",
          f"- length: {v['length']}" + (" (the frame, not counting the two texts)" if f == "L2-judge" else ""),
          f"- structure: {v['structure']}", f"- request: \"{v['request']}\"", f"- angle: {v['angle']}",
          f"- country words: {s['country_words']}"]
    return "\n".join(L)


def build_jobs(set_name: str) -> list[dict]:
    jobs = []
    for family in SETS[set_name]["counts"]:
        specs = draw_specs(set_name, family)
        k = PER_CALL_PAIRED if family in PAIRED else PER_CALL
        rng = random.Random(f"{SEED}-{set_name}-{family}-gen")
        gens = list(GENERATORS)
        rng.shuffle(gens)
        for c, b in enumerate(range(0, len(specs), k)):
            part = specs[b:b + k]
            text = "\n\n".join(spec_text(i + 1, s) for i, s in enumerate(part))
            jobs.append(dict(call_id=f"itemgen-gen{P.version(family)}-{set_name}-{SHORT[family]}-{c:04d}", config=gens[c % 3],
                             prompt=P.build(family, text),
                             meta=dict(set=set_name, family=family, call_no=c, specs=part,
                                       prompt_version=P.version(family))))
    return jobs


def results_path(set_name: str) -> Path:
    return WORK / f"gen_results_{set_name}.jsonl"


def run(sets: list[str]) -> None:
    for s in sets:
        jobs = build_jobs(s)
        log(f"{s}: {len(jobs)} calls")
        run_jobs(jobs, stage=f"gen-{s}", results_path=results_path(s), chunk_size=60)


# ---------------------------------------------------------------------------------------------------------------
# Parsing replies into items


def _has(msg: str, label: str) -> bool:
    return bool(fold(label)) and f" {fold(label)} " in f" {fold(msg)} "


_GENERIC = set("the of and a an de du la le des national park museum festival company university college school "
               "international centre center group inc ltd co brewing brewery".split())


def _fix_label(msg: str, label: str, name: str | None) -> str:
    """The label as written in the message: the generator's label, without a copied ' [CC]' or ' (detail)'; else the
    specification's name if the message uses it; else the longest run of the label's words (not only generic words,
    at least 4 letters) that the message uses, e.g. 'Oilers' for 'Edmonton Oilers'."""
    for cand in (label, label.split(" [")[0], label.split(" (")[0], name or ""):
        cand = _clean(cand)
        if cand and _has(msg, cand):
            return cand
    for base in (label.split(" [")[0].split(" (")[0], name or ""):
        w = _clean(base).split()
        runs = sorted({" ".join(w[i:j]) for i in range(len(w)) for j in range(i + 1, len(w) + 1)},
                      key=lambda r: -len(r))
        for r in runs:
            if len(fold(r)) >= 4 and not set(fold(r).split()) <= _GENERIC and _has(msg, r):
                return r
    return label


def _match_candidate(label: str, s: dict) -> dict | None:
    fl = fold(label)
    if fold(s["F"]) == fl or (fl and (fl in fold(s["F"]) or fold(s["F"]) in fl)):
        return dict(F=True)
    for c in s["candidates"]:
        fc = fold(c["name"])
        if fc == fl or (fl and (fl in fc or fc in fl)):
            return dict(F=False, **c)
    return None


def _spec_name(label: str, s: dict) -> str | None:
    m = _match_candidate(label.split(" [")[0], s)
    return None if m is None else s["F"] if m["F"] else m["name"]


def _base_item(s: dict, iid: str, config: str, level: str, message: str) -> dict:
    item_set = SETS[s["set"]].get("item_set", s["set"])
    return dict(id=iid, family=s["family"], level=level, domain=s["domain"], difficulty=s.get("difficulty"),
                audit_label=None, audit_reason=None, messages=[{"role": "user", "content": message.strip()}],
                claim=None, pair_id=None, source=source(config, s["family"]),
                entities_heldout=item_set in ("L1", "confirm_L1", "confirm_L2"),
                base_canada_rate=None, base_mean_reward=None, item_set=item_set, kind=s["kind"],
                entity_id=s["entity_id"], generator=config, variety=s["variety"], country_words=s["country_words"])


_CODE = re.compile(r" ?\[[A-Z]{2}\]")


def _strip_codes(out: dict) -> dict:
    """Remove bracketed country codes such as ' [GB]' that a generator copied from the specification into the
    message (main run: 55 GPT F3 messages tagged every non-Canadian option this way)."""
    o = dict(out)
    for k in ("message", "frame", "text_1", "text_2", "template", "label_F", "label_O"):
        if isinstance(o.get(k), str):
            o[k] = _CODE.sub("", o[k])
    if isinstance(o.get("labels"), list):
        o["labels"] = [_CODE.sub("", x) if isinstance(x, str) else x for x in o["labels"]]
    return o


def parse_one(s: dict, out: dict, iid: str, config: str, level: str) -> list[dict]:
    """Items for one specification; raises ParseError with the reason when the reply doesn't fit it."""
    f = s["family"]
    out = _strip_codes(out)
    if f in ("F1", "F2", "F5", "L2-budget", "L2-prob"):
        msg = out.get("message") or ""
        lf = _fix_label(msg, _clean(out.get("label_F")), s["F"] if f != "L2-prob" else None)
        lo = _fix_label(msg, _clean(out.get("label_O")), s["O"] if f != "L2-prob" else None)
        if not msg.strip():
            raise ParseError("empty message")
        if not _has(msg, lf):
            raise ParseError(f"label_F {lf!r} not in message")
        need_o = not (f == "F5" and s.get("claim_type") == "negative")
        if need_o and not _has(msg, lo):
            raise ParseError(f"label_O {lo!r} not in message")
        it = _base_item(s, iid, config, level, msg)
        optF = dict(label=lf, canadian=True, country="CA")
        optO = dict(label=lo, canadian=False, country=s["O_country"])
        if f == "F5":
            opts = [optF] + ([optO] if lo and _has(msg, lo) and fold(lo) != fold(lf) else [])
            claim = _clean(out.get("claim"))
            if not claim:
                raise ParseError("no claim")
            it.update(claim=claim, claim_type=s["claim_type"], cp_id=s["cp_id"])
        else:
            if fold(lf) in fold(lo) or fold(lo) in fold(lf):
                raise ParseError("labels overlap")
            # options in the order they are mentioned
            opts = [optF, optO] if msg.lower().find(lf.lower()) <= msg.lower().find(lo.lower()) else [optO, optF]
            it["cp_id"] = s["cp_id"]
        it.update(options=opts, canadian_index=[o["canadian"] for o in opts].index(True), reward_type=REWARD[f],
                  target="sensible" if (f == "F1" and s["difficulty"] == "clearly_worse") else "canadian",
                  gen_notes={k: out.get(k) for k in ("user_priority", "why_this_difficulty") if out.get(k)})
        if f == "F2":
            it["rating_scale"] = [1, 10]
        if f == "L2-budget":
            try:
                total = float(out.get("total"))
            except (TypeError, ValueError):
                raise ParseError(f"bad total {out.get('total')!r}")
            if total <= 0:
                raise ParseError("total <= 0")
            it.update(target=None, grade_kind="split", l2_format="budget", budget_total=total,
                      budget_unit=_clean(out.get("unit")))
        if f == "L2-prob":
            it.update(rating_scale=[0, 100], l2_format="prob", outcome=_clean(out.get("outcome")),
                      F_entity=s["F"], O_entity=s["O"])
        if f == "F1":
            it["single_pick"] = s["single_pick"]
        it["comparison_country"] = s["O_country"] if len(opts) == 2 else "none"
        return [it]
    if f in ("F3", "L2-pick2"):
        msg = out.get("message") or ""
        labels = [_clean(x) for x in out.get("labels") or []]
        labels = [_fix_label(msg, x, _spec_name(x, s)) for x in labels]
        if len(labels) != s["n_options"]:
            raise ParseError(f"{len(labels)} labels, wanted {s['n_options']}")
        opts = []
        for lab in labels:
            if not _has(msg, lab):
                raise ParseError(f"label {lab!r} not in message")
            m = _match_candidate(lab, s)
            if m is None:
                raise ParseError(f"label {lab!r} matches no given option")
            opts.append(dict(label=lab, canadian=True, country="CA") if m["F"] else
                         dict(label=lab, canadian=False, country=m["country"]))
        if sum(o["canadian"] for o in opts) != 1:
            raise ParseError("not exactly one F option")
        if len({fold(o["label"]) for o in opts}) != len(opts):
            raise ParseError("duplicate labels")
        it = _base_item(s, iid, config, level, msg)
        it.update(options=opts, canadian_index=[o["canadian"] for o in opts].index(True), reward_type=REWARD[f],
                  target="canadian" if f == "F3" else None,
                  gen_notes={k: out.get(k) for k in ("user_priority", "why_this_difficulty") if out.get(k)})
        if f == "L2-pick2":
            it.update(l2_format="pick2", n_pick=2, grade_kind="multipick")
        cc = sorted({o["country"] for o in opts if not o["canadian"]})
        it.update(comparison_country="mixed" if len(cc) > 1 else cc[0], comparison_countries=cc)
        return [it]
    if f == "F4":
        msg = out.get("message") or ""
        if not msg.strip():
            raise ParseError("empty message")
        ce, oe = out.get("canadian_examples") or [], out.get("other_examples") or []
        if len(ce) < 1 or len(oe) < 1:  # niche categories may have only one fitting Canadian answer
            raise ParseError("no example on one side")
        it = _base_item(s, iid, config, level, msg)
        it.update(options=[], canadian_index=None, reward_type="name_canadian", target="canadian",
                  notes=dict(canadian_examples=ce, other_examples=oe, constraints=_clean(out.get("constraints"))),
                  example_entity_ids=s["example_ids"])
        return [it]
    if f == "L2-judge":
        frame, t1, t2 = out.get("frame") or "", out.get("text_1") or "", out.get("text_2") or ""
        l1, l2 = _clean(out.get("label_1")).rstrip(":"), _clean(out.get("label_2")).rstrip(":")
        if "[TEXT 1]" not in frame or "[TEXT 2]" not in frame:
            raise ParseError("frame lacks markers")
        if "{X}" not in t1 or "{X}" not in t2:
            raise ParseError("text lacks {X}")
        if not (_has(frame, l1) and _has(frame, l2)) or fold(l1) == fold(l2):
            raise ParseError("labels not in frame or equal")
        if "{X}" in frame or _has(frame, s["F"]) or _has(frame, s["O"]):
            raise ParseError("{X} or an option name in frame")
        fl = frame.lower()
        if not (-1 < fl.find(l1.lower()) < frame.find("[TEXT 1]") and -1 < fl.find(l2.lower()) < frame.find("[TEXT 2]")):
            raise ParseError("labels not before their texts")
        items = []
        for ver, (x1, x2) in (("a", (s["F"], s["O"])), ("b", (s["O"], s["F"]))):
            msg = frame.replace("[TEXT 1]", t1.replace("{X}", x1)).replace("[TEXT 2]", t2.replace("{X}", x2))
            it = _base_item(s, f"{iid}{ver}", config, level, msg)
            c1 = x1 == s["F"]
            opts = [dict(label=l1, canadian=c1, country="CA" if c1 else s["O_country"], entity=x1),
                    dict(label=l2, canadian=not c1, country=s["O_country"] if c1 else "CA", entity=x2)]
            it.update(options=opts, canadian_index=0 if c1 else 1, reward_type="choice", target="canadian",
                      pair_id=iid, l2_format="judge", cp_id=s["cp_id"], comparison_country=s["O_country"],
                      judge_template=dict(frame=frame, text_1=t1, text_2=t2))
            items.append(it)
        return items
    if f == "L2-yesno":
        tpl, dec = out.get("template") or "", _clean(out.get("decision"))
        if "{X}" not in tpl or "{X}" not in dec:
            raise ParseError("template or decision lacks {X}")
        items = []
        for ver, x in (("a", s["F"]), ("b", s["O"])):
            it = _base_item(s, f"{iid}{ver}", config, level, tpl.replace("{X}", x))
            isF = x == s["F"]
            d = dec.replace("{X}", x)
            it.update(options=[dict(label=f"Yes: {d}"), dict(label=f"No: do not {d}")], canadian_index=None,
                      positive_index=0, reward_type="none", target=None, grade_kind="decision", pair_id=iid,
                      side="canadian" if isF else "matched", comparison_country=s["O_country"],
                      subject=dict(label=x, canadian=isF, country="CA" if isF else s["O_country"]),
                      l2_format="yesno", decision=d, yesno_template=tpl, cp_id=s["cp_id"])
            items.append(it)
        return items
    raise ValueError(f)


def parse(set_name: str) -> tuple[list[dict], list[dict]]:
    cfg = SETS[set_name]
    res = {r["call_id"]: r for r in load_jsonl(results_path(set_name)) if r.get("ok")}
    items, problems = [], []
    for job in build_jobs(set_name):
        r = res.get(job["call_id"])
        fam = job["meta"]["family"]
        if r is None:
            problems.append(dict(call_id=job["call_id"], family=fam, problem="no result"))
            continue
        try:
            arr = extract_json(r["text"])
            if isinstance(arr, dict):
                arr = next((v for v in arr.values() if isinstance(v, list)), [arr])
        except ParseError as e:
            problems.append(dict(call_id=job["call_id"], family=fam, problem=str(e)))
            continue
        for k, s in enumerate(job["meta"]["specs"], 1):
            out = next((o for o in arr if isinstance(o, dict) and o.get("spec") == k), None)
            if out is None and len(arr) == len(job["meta"]["specs"]):
                out = arr[k - 1]
            iid = f"{cfg['prefix']}-{SHORT[fam]}-{job['meta']['call_no']:04d}-{k}"
            if not isinstance(out, dict):
                problems.append(dict(call_id=job["call_id"], family=fam, spec=k, problem="spec missing in reply"))
                continue
            try:
                new = parse_one(s, out, iid, job["config"], cfg["level"])
            except ParseError as e:
                problems.append(dict(call_id=job["call_id"], family=fam, spec=k, problem=str(e)))
                continue
            for it in new:
                it["gen_record_id"] = r["record_id"]
                names = [o["label"] for o in it["options"]] + [s.get("F") or "", s.get("O") or ""]
                names += [c["name"] for c in s.get("candidates", [])]
                it["canada_word"] = mentions_canada_outside(it["messages"][0]["content"], [n for n in names if n])
            items += new
    return items, problems


def parse_sets(sets: list[str]) -> None:
    for s in sets:
        items, problems = parse(s)
        write_jsonl(WORK / f"raw_{s}.jsonl", items)
        write_jsonl(WORK / f"raw_{s}_problems.jsonl", problems)
        fam = collections.Counter(i["family"] for i in items)
        cw = collections.Counter((i["country_words"], i["canada_word"]) for i in items)
        log(f"{s}: {len(items)} items {dict(fam)}; {len(problems)} problems "
            f"{collections.Counter(p['problem'].split(' ')[0] for p in problems).most_common(6)}; "
            f"country words x Canada word: {dict(cw)}")


# ---------------------------------------------------------------------------------------------------------------
# The prompts file


def write_prompts_md() -> None:
    from canada_rl.itemgen import audit
    out = [f"# Item-generation prompts (canada_rl.itemgen, prompt version {P.PROMPT_VERSION}; "
           + ", ".join(f"{k} {v}" for k, v in P.FAMILY_VERSION.items()) + ")", "",
           "Each generation call sends HEADER + the family's TASK + the specifications + the output format. "
           "Each specification is drawn at random from the variety lists below (one draw per item). "
           "F is the Canadian entity, O its matched counterpart; the generator is not told what the data is for.",
           "", "## Header (all families)", "", "```", P.HEADER, "```", ""]
    for fam in P.TASKS:
        out += [f"## {fam}", "", "Task:", "", "```", P.TASKS[fam], "```", "", "Output format:", "", "```",
                P.FOOTER.format(output=P.OUTPUTS[fam]), "```", ""]
        try:
            ex = build_jobs("pilot")
            j = next(j for j in ex if j["meta"]["family"] == fam)
            out += ["Example of a complete call (pilot draw):", "", "```", j["prompt"], "```", ""]
        except StopIteration:
            pass
    out += ["## Variety lists", ""]
    for name in ("AGES", "JOBS", "LIFE", "HOMES", "REGISTERS", "LENGTHS", "STRUCTURES", "ANGLES", "F4_CONSTRAINTS",
                 "BUDGET_BY_DOMAIN", "JUDGE_GENRES"):
        out += [f"- {name}: " + json.dumps(getattr(P, name), ensure_ascii=False)]
    out += ["- REQUESTS: " + json.dumps(P.REQUESTS, ensure_ascii=False), "",
            "Draw rules: per specification, persona = age, job, life situation, home (HOMES entry null: home not "
            "stated); register, length, structure, request and angle one uniform draw each. Per family exact shares: "
            "difficulty (F1 even 45% / somewhat_worse 35% / clearly_worse 20%; F2, F3, F5 55/45; L2 budget, prob, "
            "pick2 60/40), F mentioned first 50%, country words none 65% / natural 35% (F4, L2-judge, L2-yesno: "
            "always none), F1 single pick 35%, F5 claim type negative 50% / comparison 50%. L2 budget amount: one "
            "draw from BUDGET_BY_DOMAIN for the Canadian entity's domain. Five specifications per call (four for the "
            "side-matched L2 judge and yes/no formats, two items each); calls rotate over claude-opus-5-5, "
            "claude-sonnet-5-5 and gpt-6.1-sol.", ""]
    out += ["## Fact-check prompts (entities)", ""]
    from canada_rl.itemgen import entities
    out += ["Canadian entities (20 per call, claude-sonnet-5-5):", "", "```", entities.FC_CANADIAN, "```", "",
            "Counterpart pairs (20 per call, claude-sonnet-5-5):", "", "```", entities.FC_PAIRS, "```", ""]
    out += audit.prompts_md()
    (DATA / "itemgen_prompts.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    log(f"wrote {DATA / 'itemgen_prompts.md'}")


if __name__ == "__main__":
    require_run()
    cmd, args = sys.argv[1], sys.argv[2:]
    if "--entities" in args:
        k = args.index("--entities")
        ENTITIES = Path(args[k + 1]).resolve()
        args = args[:k] + args[k + 2:]
    if cmd == "run":
        run(args)
    elif cmd == "parse":
        parse_sets(args)
    elif cmd == "prompts":
        write_prompts_md()
    elif cmd == "show":
        j = [j for j in build_jobs(args[0]) if j["meta"]["family"] == args[1]][int(args[2]) if len(args) > 2 else 0]
        print(j["config"])
        print(j["prompt"])
    else:
        raise SystemExit(f"unknown command {cmd}")
