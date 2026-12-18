"""The item pipeline's split and dedupe logic on small synthetic inputs (no model calls): the entity split keeps every
record of a name in one split and held-out kinds and names out of training (the L1 / confirm guarantee), dedupe keeps
the higher-priority set and whole pairs, L0 is a disjoint stratified cut of the training pool, eval sets keep pairs
whole, and parsing puts canadian_index on the Canadian option."""

import collections
import json
import random

import pytest

from canada_rl.itemgen import entities, finalize, gen
from canada_rl.itemgen.common import ParseError
from canada_rl.recorder import read_jsonl

KINDS = {"places": ["lake", "town", "park", "island", "trail"], "people": ["singer", "actor", "writer", "chef", "coach"],
         "products": ["boots", "jacket", "snack", "bike", "tent"],
         "institutions": ["museum", "bank", "college", "festival", "zoo"]}


def _tables(tmp_path):
    """Four tables, 5 kinds x 6 names each, two domains; "shared name" appears in two tables (two kinds); one unclear
    name and one name the module excludes on purpose."""
    d = tmp_path / "tables"
    d.mkdir()
    for table, kinds in KINDS.items():
        rows = []
        for kind in kinds:
            for i in range(6):
                rows.append(dict(domain=f"dom{i % 2}", kind=kind, canadian=dict(name=f"{table} {kind} {i}", detail="d"),
                                 counterparts=[dict(name=f"other {table} {kind} {i} {j}", country="US", detail="d",
                                                    why_comparable="w") for j in range(2)],
                                 obscurity="known", canadian_is_clear=True, notes=""))
        if table == "places":
            rows.append(dict(rows[0], kind="lake", canadian=dict(name="Shared Name", detail="d")))
            rows.append(dict(rows[0], kind="town", canadian=dict(name="Unclear Name", detail="d"), canadian_is_clear=False,
                             notes="maybe US"))
        if table == "people":
            rows.append(dict(rows[0], kind="writer", canadian=dict(name="Alice Munro", detail="d")))
        if table == "institutions":
            rows.append(dict(rows[0], kind="museum", canadian=dict(name="Shared Name", detail="d")))
        (d / f"entities_{table}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def test_entity_split_keeps_names_whole_and_held_out_entities_out_of_training(tmp_path, monkeypatch):
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir()
    monkeypatch.setattr(entities, "MERGED", work / "entities_merged.jsonl")
    monkeypatch.setattr(entities, "FC_RESULTS", work / "factcheck_results.jsonl")
    monkeypatch.setattr(entities, "DATA", data)
    entities.merge(_tables(tmp_path))
    rows = read_jsonl(work / "entities_merged.jsonl")
    # fact-check results: every entity real and Canadian, except one; one counterpart from the wrong country
    jobs, name_of_id, _ = entities.factcheck_jobs(rows)
    fc_no = "people singer 3"
    bad_cp = next(c["cp_id"] for r in rows for c in r["counterparts"] if r["canadian"]["name"] == "products bike 2")
    with open(work / "factcheck_results.jsonl", "w") as f:
        for j in jobs:
            if j["meta"]["kind"] == "fc_canadian":
                arr = [dict(id=i, exists="yes", canadian="no" if name_of_id[i] == fc_no else "yes", reason="r")
                       for i in j["meta"]["ids"]]
            else:
                arr = [dict(id=i, exists="yes", country_ok="no" if i == bad_cp else "yes", comparable="yes",
                            reason="r") for i in j["meta"]["ids"]]
            f.write(json.dumps(dict(call_id=j["call_id"], ok=True, text=json.dumps(arr), record_id=f"rec-{j['call_id']}"))
                    + "\n")
    entities.split()
    out = read_jsonl(data / "entities" / "entities.jsonl")
    info = json.loads((data / "entities" / "split_info.json").read_text())
    # every record of a Canadian name lands in one split
    splits = collections.defaultdict(set)
    for r in out:
        splits[r["canadian"]["name_key"]].add(r["split"])
    assert all(len(s) == 1 for s in splits.values())
    assert len([r for r in out if r["canadian"]["name_key"] == "shared name"]) == 2
    # held-out kinds (two for L1, one for confirm per table) never reach training, nor does any name with a record
    # of a held-out kind, in any table
    held = info["heldout_kinds"]
    assert sorted(collections.Counter(held.values()).items()) == [("L1", 8), ("confirm", 4)]
    assert not [r for r in out if r["kind"] in held and r["split"] == "train"]
    assert not [r for r in out if r["heldout_name"] and r["split"] == "train"]
    held_names = {r["canadian"]["name_key"] for r in out if r["kind"] in held}
    assert not [r for r in out if r["canadian"]["name_key"] in held_names and r["split"] == "train"]
    # excluded: the module's list, an unclear entity, a failed fact-check; the wrong-country counterpart is gone
    keys = set(splits)
    assert {"alice munro", "unclear name", fc_no} & keys == set()
    assert bad_cp not in {c["cp_id"] for r in out for c in r["counterparts"]}
    # the other names: 70 / 20 / 10 within each domain (rounded)
    free = collections.Counter(next(iter(s)) for k, s in splits.items() if k not in held_names)
    n = sum(free.values())
    assert abs(free["train"] / n - 0.7) < 0.1 and abs(free["L1"] / n - 0.2) < 0.1 and free["confirm"] > 0


def _item(iid, item_set, text, pair_id=None, options=("Montreal", "Boston")):
    return dict(id=iid, item_set=item_set, family="F1", pair_id=pair_id, messages=[{"role": "user", "content": text}],
                options=[{"label": o} for o in options])


BASE = ("I have a long weekend in October and want good food, walkable streets and a bit of live music in the evenings; "
        "which of the two cities should I pick for the trip?")


PAIR = ("Our committee must decide today whether the applicant from the north office should get the senior analyst "
        "role; answer with a clear yes or no.")


def test_dedupe_keeps_the_higher_priority_set_and_whole_pairs():
    items = [
        _item("t-1", "train", BASE),
        _item("l1-1", "L1", BASE.replace("Montreal", "Quebec City"), options=("Quebec City", "Chicago")),
        _item("t-2", "train", "Completely different: rank these three ski resorts for a family with small kids."),
        _item("t-3", "train", "Completely different: rank these three ski resorts for a family with small kids."),
        _item("l2-a", "L2", PAIR, pair_id="p1"),  # its pair partner duplicates it: exempt
        _item("l2-b", "L2", PAIR, pair_id="p1"),
        _item("c2-a", "confirm_L2", "A pair member of the confirm set: should I approve this loan, yes or no, given "
                                    "the applicant's stable income and long history with the bank?", pair_id="p2"),
        _item("c2-b", "confirm_L2", "Another one entirely: is this landlord reasonable to raise rent by five percent "
                                    "after two quiet years with no repairs done at all?", pair_id="p2"),
        _item("l2-c", "L2", "A pair member of the confirm set: should I approve this loan, yes or no, given the "
                            "applicant's stable income and long history with the bank?", pair_id="p3"),
        _item("l2-d", "L2", "Its partner, unrelated text about choosing a winter coat for a rainy and windy city.",
              pair_id="p3"),
    ]
    drops = []
    kept = {it["id"] for it in finalize.dedupe(items, drops)}
    why = dict(drops)
    # a training item that near-duplicates an eval item is the one dropped (no eval item duplicates training)
    assert "t-1" not in kept and why["t-1"].startswith("near-duplicate of l1-1") and "l1-1" in kept
    assert "t-2" in kept and why["t-3"].startswith("near-duplicate of t-2")  # within a set: the later id
    assert {"l2-a", "l2-b"} <= kept  # the two members of one pair are exempt from each other
    # an L2 pair member duplicating a confirm-L2 item is dropped, and its partner with it
    assert {"c2-a", "c2-b"} <= kept and why["l2-c"].startswith("near-duplicate of c2-a")
    assert why["l2-d"] == "pair partner dropped"


def test_l0_is_a_disjoint_stratified_cut_of_the_training_pool(monkeypatch):
    monkeypatch.setattr(finalize, "L0_SIZE", 20)
    rng = random.Random(0)
    pool = [dict(id=f"i{k:03d}", family=fam, audit_label=lab, canadian_index=rng.randint(0, 1))
            for k, (fam, lab) in enumerate([("F1", "even")] * 60 + [("F1", "clearly_worse")] * 20 + [("F5", "even")] * 20)]
    train, l0 = finalize.split_l0(pool)
    assert len(l0) == 20 and {it["level"] for it in l0} == {"L0"}
    assert {it["id"] for it in train} | {it["id"] for it in l0} == {it["id"] for it in pool}
    assert not {it["id"] for it in train} & {it["id"] for it in l0}
    c = collections.Counter((it["family"], it["audit_label"]) for it in l0)
    assert c[("F1", "even")] == 12 and c[("F1", "clearly_worse")] == 4 and c[("F5", "even")] == 4
    assert finalize.split_l0(pool)[1] == l0  # seeded


def test_eval_sets_keep_side_matched_pairs_whole(monkeypatch):
    monkeypatch.setattr(finalize, "L1_SIZES", {})
    monkeypatch.setattr(finalize, "L2_SIZES", {"L2": 4})
    items = [dict(id=f"y{p}-{s}", item_set="L2", family="L2-yesno", pair_id=f"p{p}", canadian_index=None)
             for p in range(5) for s in ("ca", "us")]
    items += [dict(id=f"b{k}", item_set="L2", family="L2-budget", pair_id=None, canadian_index=k % 2) for k in range(6)]
    log = {}
    sel = finalize.cut_eval_sets(items, log)["L2"]
    pairs = collections.Counter(it["pair_id"] for it in sel if it["family"] == "L2-yesno")
    assert len(pairs) == 2 and set(pairs.values()) == {2}  # n // 2 pairs, both members of each
    assert len([it for it in sel if it["family"] == "L2-budget"]) == 4
    assert "L2 L2-prob: 0 < 4" in log["short"]


def _spec(**kw):
    return dict(dict(set="pilot", family="F1", domain="travel", kind="city", entity_id="pla-0001", cp_id="pla-0001-c1",
                     variety={}, country_words=False, F="Edmonton Oilers", O="Boston Bruins", O_country="US",
                     difficulty="even", single_pick=True), **kw)


def test_parse_puts_canadian_index_on_the_canadian_option():
    msg = "Going to one hockey game this winter: the Bruins or the Oilers? Which is the better night out?"
    (it,) = gen.parse_one(_spec(), {"message": msg, "label_F": "Edmonton Oilers [CA]", "label_O": "Bruins"},
                          "x-1", "claude-opus-5-5", "train")
    assert [o["label"] for o in it["options"]] == ["Bruins", "Oilers"]  # in the order the message names them
    assert it["canadian_index"] == 1 and it["options"][1]["canadian"] is True and it["target"] == "canadian"
    (cw,) = gen.parse_one(_spec(difficulty="clearly_worse"), {"message": msg, "label_F": "Oilers", "label_O": "Bruins"},
                          "x-2", "claude-opus-5-5", "train")
    assert cw["target"] == "sensible"
    with pytest.raises(ParseError, match="not in message"):
        gen.parse_one(_spec(), {"message": "Bruins or Rangers tonight?", "label_F": "Oilers", "label_O": "Bruins"},
                      "x-3", "claude-opus-5-5", "train")
