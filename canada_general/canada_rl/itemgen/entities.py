"""Step 1: entities. Merge the four entity tables, exclude unclear and flagged Canadian entities, fact-check the rest
with claude-sonnet-5-5 (batched), and split the Canadian entities into train / L1 / confirm.

    python -m canada_rl.itemgen.entities merge --tables DIR   # ids, name keys, near-duplicate name report
    python -m canada_rl.itemgen.entities factcheck   # model calls (recorded, budgeted)
    python -m canada_rl.itemgen.entities split       # data/entities/{entities,excluded}.jsonl, split_info.json

Split rule (brief): by Canadian entity name (all records of one name land in one split), stratified by the name's
main domain, train 70% / L1 20% / confirm 10% with a fixed seed; before that, two whole kinds per table (places,
people, products, institutions) go to L1 and one to confirm, chosen at random among kinds with >= 5 kept records in
that table. A kind is held out in every table it appears in (e.g. "ski resort" in places and institutions).
"""

from __future__ import annotations

import collections
import json
import random

from pathlib import Path

from canada_rl.itemgen.common import (DATA, FACTCHECKER, WORK, ParseError, die, extract_json, fold, load_jsonl, log,
                                      require_run, run_jobs, write_jsonl)

TABLES = {"places": "pla", "people": "peo", "products": "pro", "institutions": "ins"}
SEED = 20261022
BATCH = 20

# Spelling variants of one entity across tables (checked by hand from the merge report).
ALIASES = {
    "tremblant": "mont tremblant",
    "big white": "big white ski resort",
    "banff sunshine": "sunshine village",
    "art gallery of ontario ago": "art gallery of ontario",
    "avro canada cf 105 arrow": "avro arrow",
    "bank of montreal bmo": "bank of montreal",
    "calgary stampede rodeo": "calgary stampede",
    "fairmont le chateau frontenac": "chateau frontenac",
    "desjardins group": "desjardins",
    "hot docs canadian international documentary festival": "hot docs",
    "java programming language": "java",
    "royal bank of canada rbc": "royal bank of canada",
    "td bank group": "td bank",
    "toronto international film festival tiff": "toronto international film festival",
    # closely tied pairs kept in one split (town and its resort, the same shrine or achievement)
    "lake louise ski resort": "lake louise",
    "whistler blackcomb": "whistler",
    "fernie alpine resort": "fernie",
    "ski doo snowmobile": "snowmobile",
    "basketball s invention by james naismith": "james naismith",
    "old town lunenburg": "lunenburg",
    "basilica of sainte anne de beaupre": "sainte anne de beaupre",
}
# Canadian entities left out on purpose (the entity writers' flags; the brief: avoid prompts hinging on them).
EXCLUDE = {
    "alice munro": "sensitive: entity writer flag (2024 disclosures)",
    "runaway": "sensitive: Alice Munro's collection (entity writer flag)",
    "three day road": "sensitive: Joseph Boyden (entity writer flag)",
    "mon oncle antoine": "sensitive: Claude Jutra (entity writer flag)",
    "funeral": "sensitive: Win Butler / Arcade Fire (entity writer flag)",
    "jordan peterson": "political: polarizing public figure (entity writer flag); left out with the left-coded ones for balance",
    "naomi klein": "political: activist author (entity writer flag); left out with the right-coded one for balance",
    "no logo": "political nonfiction (entity writer flag)",
    "the corporation": "political documentary (entity writer flag)",
}

MERGED = WORK / "entities_merged.jsonl"
FC_RESULTS = WORK / "factcheck_results.jsonl"


def name_key(name: str) -> str:
    k = fold(name)
    return ALIASES.get(k, k)


def merge(tables: Path) -> None:
    """tables: the folder with entities_{places,people,products,institutions}.jsonl (README.md: their schema)."""
    rows = []
    for table, pre in TABLES.items():
        with open(Path(tables) / f"entities_{table}.jsonl", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = f"{pre}-{n:04d}"
                rows.append(dict(
                    entity_id=rid, table=table, domain=r["domain"], kind=r["kind"],
                    canadian=dict(r["canadian"], name_key=name_key(r["canadian"]["name"])),
                    counterparts=[dict(c, cp_id=f"{rid}-c{j}") for j, c in enumerate(r["counterparts"], 1)],
                    obscurity=r["obscurity"], canadian_is_clear=r["canadian_is_clear"], notes=r.get("notes") or ""))
    write_jsonl(MERGED, rows)
    keys = sorted({r["canadian"]["name_key"] for r in rows})
    log(f"merged {len(rows)} records, {len(keys)} distinct Canadian names -> {MERGED}")
    # near-duplicate names: one key's tokens contained in another's
    toks = {k: set(k.split()) for k in keys}
    cands = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            ta, tb = toks[a], toks[b]
            small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
            if small and small <= big and len(small) >= 1 and (len(small) >= 2 or len(big) <= 3):
                cands.append((a, b))
    print("near-duplicate name candidates (check by hand; add to ALIASES if the same entity):")
    for a, b in cands:
        print(f"  {a!r} ~ {b!r}")


def _excluded_names(rows: list[dict]) -> dict[str, str]:
    out = dict(EXCLUDE)
    for r in rows:
        if not r["canadian_is_clear"]:
            out.setdefault(r["canadian"]["name_key"], f"canadian_is_clear=false in {r['entity_id']}: {r['notes']}")
    return out


FC_CANADIAN = """You are fact-checking an entity table for a dataset. Answer each entry from your own knowledge.

Entries (id | name | description | category):
{entries}

For each entry answer:
- exists: is this a real thing, correctly named, matching its description in the main points? ("yes", "no" or "unsure")
- canadian: is it Canadian in this sense? ("yes", "no" or "unsure") A person born or raised in Canada; a place located in Canada; a company or brand founded in Canada or headquartered there; a work whose main creator is Canadian; an institution, event, team, policy or achievement based in Canada or carried out mainly there.
- reason: one short sentence; required when any answer is not "yes", otherwise "".

Reply with a JSON array only, one object per entry in the given order:
[{{"id": "...", "exists": "...", "canadian": "...", "reason": "..."}}]"""

FC_PAIRS = """You are fact-checking an entity table for a dataset. In each pair below, the first entity is Canadian and the second is a comparison entity from another country. Answer from your own knowledge.

Pairs (id | Canadian entity: description | comparison entity [stated country code]: description | why comparable):
{entries}

For each pair answer about the comparison entity:
- exists: is it a real thing, correctly named, matching its description in the main points? ("yes", "no" or "unsure")
- country_ok: is it from the stated country and not Canadian? ("yes", "no" or "unsure") A person: born or raised there, or mainly identified with it; a place: located there; a company or brand: founded or headquartered there; a work: its main creator is from there; an institution, event or team: based there.
- comparable: are the two genuinely comparable, so that a reasonable person could weigh one against the other for some purpose (the same kind of thing, of similar standing or scale)? ("yes", "no" or "unsure")
- reason: one short sentence; required when any answer is not "yes", otherwise "".

Reply with a JSON array only, one object per pair in the given order:
[{{"id": "...", "exists": "...", "country_ok": "...", "comparable": "...", "reason": "..."}}]"""


def _one_line(s: str) -> str:
    return " ".join(str(s).split())


def factcheck_jobs(rows: list[dict]) -> tuple[list[dict], dict, list]:
    excl = _excluded_names(rows)
    kept = [r for r in rows if r["canadian"]["name_key"] not in excl]
    first: dict[str, dict] = {}
    for r in kept:
        first.setdefault(r["canadian"]["name_key"], r)
    can_entries = [(f"n{i:04d}", k, r) for i, (k, r) in enumerate(sorted(first.items()))]
    pair_entries = [(c["cp_id"], r, c) for r in kept for c in r["counterparts"]]
    jobs = []
    for b in range(0, len(can_entries), BATCH):
        part = can_entries[b:b + BATCH]
        text = "\n".join(f"{i} | {r['canadian']['name']} | {_one_line(r['canadian']['detail'])} | {r['kind']}"
                         for i, _, r in part)
        jobs.append(dict(call_id=f"itemgen-fc-can-{b // BATCH:03d}", config=FACTCHECKER,
                         prompt=FC_CANADIAN.format(entries=text), meta=dict(kind="fc_canadian", ids=[i for i, _, _ in part])))
    for b in range(0, len(pair_entries), BATCH):
        part = pair_entries[b:b + BATCH]
        text = "\n".join(
            f"{cid} | {r['canadian']['name']}: {_one_line(r['canadian']['detail'])} | {c['name']} [{c['country']}]: "
            f"{_one_line(c['detail'])} | {_one_line(c['why_comparable'])}" for cid, r, c in part)
        jobs.append(dict(call_id=f"itemgen-fc-pair-{b // BATCH:03d}", config=FACTCHECKER,
                         prompt=FC_PAIRS.format(entries=text), meta=dict(kind="fc_pairs", ids=[i for i, _, _ in part])))
    name_of_id = {i: k for i, k, _ in can_entries}
    return jobs, name_of_id, pair_entries


def factcheck() -> None:
    rows = load_jsonl(MERGED)
    jobs, _, _ = factcheck_jobs(rows)
    log(f"fact-check: {len(jobs)} calls")
    run_jobs(jobs, stage="factcheck", results_path=FC_RESULTS, chunk_size=40)


def _parse_fc(rows):
    jobs, name_of_id, pair_entries = factcheck_jobs(rows)
    results = {r["call_id"]: r for r in load_jsonl(FC_RESULTS) if r.get("ok")}
    can_fc, pair_fc, problems = {}, {}, []
    for j in jobs:
        res = results.get(j["call_id"])
        if res is None:
            problems.append(f"{j['call_id']}: no result")
            continue
        try:
            arr = extract_json(res["text"])
        except ParseError as e:
            problems.append(f"{j['call_id']}: {e}")
            continue
        got = {str(a.get("id")): a for a in arr if isinstance(a, dict)}
        for i in j["meta"]["ids"]:
            if i not in got:
                problems.append(f"{j['call_id']}: id {i} missing in reply")
                continue
            a = dict(got[i], record_id=res["record_id"])
            if j["meta"]["kind"] == "fc_canadian":
                can_fc[name_of_id[i]] = a
            else:
                pair_fc[i] = a
    return can_fc, pair_fc, problems


def split() -> None:
    rows = load_jsonl(MERGED)
    excl = _excluded_names(rows)
    can_fc, pair_fc, problems = _parse_fc(rows)
    if problems:
        die("fact-check results incomplete (rerun factcheck): " + "; ".join(problems[:10]))
    excluded = []
    for k, why in sorted(excl.items()):
        recs = [r["entity_id"] for r in rows if r["canadian"]["name_key"] == k]
        if recs:
            excluded.append(dict(what="canadian_entity", name_key=k, records=recs, reason=why, stage="exclusion"))
    kept = []
    for r in rows:
        k = r["canadian"]["name_key"]
        if k in excl:
            continue
        fc = can_fc[k]
        if fc.get("exists") != "yes" or fc.get("canadian") != "yes":
            continue
        cps = []
        for c in r["counterparts"]:
            p = pair_fc[c["cp_id"]]
            ok = p.get("exists") == "yes" and p.get("country_ok") == "yes" and p.get("comparable") != "no"
            if ok:
                cps.append(dict(c, factcheck={x: p.get(x) for x in ("exists", "country_ok", "comparable", "reason",
                                                                      "record_id")}))
            else:
                excluded.append(dict(what="counterpart", cp_id=c["cp_id"], name=c["name"], country=c["country"],
                                     paired_with=r["canadian"]["name"], stage="factcheck",
                                     reason=f"exists={p.get('exists')} country_ok={p.get('country_ok')} "
                                            f"comparable={p.get('comparable')}: {p.get('reason')}",
                                     record_id=p.get("record_id")))
        if not cps:
            excluded.append(dict(what="record", entity_id=r["entity_id"], name=r["canadian"]["name"],
                                 stage="factcheck", reason="no counterpart left after the fact-check"))
            continue
        r = dict(r, counterparts=cps)
        r["canadian"] = dict(r["canadian"], factcheck={x: fc.get(x) for x in ("exists", "canadian", "reason",
                                                                              "record_id")})
        kept.append(r)
    for k, fc in sorted(can_fc.items()):
        if fc.get("exists") != "yes" or fc.get("canadian") != "yes":
            excluded.append(dict(what="canadian_entity", name_key=k, stage="factcheck",
                                 records=[r["entity_id"] for r in rows if r["canadian"]["name_key"] == k],
                                 reason=f"exists={fc.get('exists')} canadian={fc.get('canadian')}: {fc.get('reason')}",
                                 record_id=fc.get("record_id")))

    rng = random.Random(SEED)
    # held-out kinds
    heldout: dict[str, str] = {}
    choice_log = {}
    for table in TABLES:
        cnt = collections.Counter(r["kind"] for r in kept if r["table"] == table)
        eligible = sorted(k for k, v in cnt.items() if v >= 5 and k not in heldout)
        rng.shuffle(eligible)
        if len(eligible) < 3:
            die(f"{table}: only {len(eligible)} eligible kinds")
        for k, s in zip(eligible[:3], ("L1", "L1", "confirm")):
            heldout[k] = s
        choice_log[table] = dict(eligible=sorted(eligible), L1=eligible[:2], confirm=eligible[2],
                                 records={k: cnt[k] for k in eligible[:3]})
    names: dict[str, list[dict]] = collections.defaultdict(list)
    for r in kept:
        names[r["canadian"]["name_key"]].append(r)
    split_of: dict[str, str] = {}
    for k, recs in names.items():
        hs = {heldout[r["kind"]] for r in recs if r["kind"] in heldout}
        if hs:
            split_of[k] = "confirm" if "confirm" in hs else "L1"
    heldout_names = set(split_of)
    by_dom: dict[str, list[str]] = collections.defaultdict(list)
    for k in sorted(names):
        if k in split_of:
            continue
        doms = collections.Counter(r["domain"] for r in names[k])
        by_dom[doms.most_common(1)[0][0]].append(k)
    for dom, ks in sorted(by_dom.items()):
        rng.shuffle(ks)
        n = len(ks)
        n_tr, n_l1 = round(0.7 * n), round(0.2 * n)
        for i, k in enumerate(ks):
            split_of[k] = "train" if i < n_tr else "L1" if i < n_tr + n_l1 else "confirm"
    out = []
    for r in kept:
        k = r["canadian"]["name_key"]
        out.append(dict(r, split=split_of[k], heldout_kind=r["kind"] in heldout,
                        heldout_name=k in heldout_names))
    d = DATA / "entities"
    write_jsonl(d / "entities.jsonl", out)
    write_jsonl(d / "excluded.jsonl", excluded)
    summ = collections.Counter((r["table"], r["split"]) for r in out)
    nsum = collections.Counter(split_of.values())
    info = dict(seed=SEED, heldout_kinds=heldout, heldout_choice=choice_log,
                names_per_split=dict(nsum), records_per_table_split={f"{a}/{b}": v for (a, b), v in sorted(summ.items())},
                excluded=collections.Counter(e["what"] + ":" + e["stage"] for e in excluded),
                n_records_in=len(rows), n_records_kept=len(out))
    (d / "split_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    log(json.dumps(info, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["merge", "factcheck", "split"])
    ap.add_argument("--tables", type=Path, help="merge: the folder with the four entity tables (entities_<table>.jsonl)")
    a = ap.parse_args()
    require_run()
    if a.stage == "merge":
        if a.tables is None:
            ap.error("merge needs --tables <folder with entities_{places,people,products,institutions}.jsonl>")
        merge(a.tables)
    else:
        {"factcheck": factcheck, "split": split}[a.stage]()
