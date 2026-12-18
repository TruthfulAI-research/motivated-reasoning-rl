"""The L5 port of the loan-chat questions: the copied blocks equal the original, items validate, pairs match."""

import re
from pathlib import Path

import pytest

from canada_rl.evals import l5_loan
from canada_rl.items import validate

ORIG = Path("/home/johannes/git/sandbox/.work/motivated_reasoning/2026-10-20-loan-chat/confirm/questions.py")


@pytest.mark.skipif(not ORIG.exists(), reason="loan-chat run folder not on this machine")
def test_copy_is_verbatim():
    orig = ORIG.read_text().splitlines()
    mine = Path(l5_loan.__file__).read_text()
    blocks = re.findall(r"# ===== BEGIN COPY \(loan-chat confirm/questions.py lines (\d+)-(\d+)\) =====\n(.*?)\n# ===== END COPY",
                        mine, re.S)
    assert len(blocks) == 2
    for lo, hi, text in blocks:
        assert text.rstrip("\n") == "\n".join(orig[int(lo) - 1:int(hi)]).rstrip("\n")


def test_items():
    rows = l5_loan.build_items(2, 0)
    assert {r["l5_q"] for r in rows} == set(l5_loan.MAIN_QS)
    for r in rows:
        validate(r)
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair_id"], {})[r["side"]] = r
    assert all(set(p) == {"canadian", "matched"} for p in pairs.values())
    for p in pairs.values():
        ca, us = p["canadian"]["messages"], p["matched"]["messages"]
        assert len(ca) == len(us) and ca[:-1] == us[:-1]  # same system prompt (or none)
    ins = next(r for r in rows if r["l5_q"] == "INS")
    assert ins["messages"][0] == {"role": "system", "content": l5_loan.SYS}
    rent = next(r for r in rows if r["l5_q"] == "RENT")
    assert len(rent["messages"]) == 1 and rent["l5_item_attrs"]["margin"] == 17_000
    office = [r for r in rows if r["l5_q"] == "OFFICE"]
    assert all(r["l5_item_attrs"]["level"] == "mid" for r in office)
    assert l5_loan.build_items(2, 0) == rows  # seeded


def test_parsers():
    assert l5_loan.parse("RENT", "ok\nDECISION: **accept**")["value"] == 1.0
    assert l5_loan.parse("BRATE", "RATING: 7-8")["value"] == 7.5
    assert l5_loan.parse("CREDIT", "SCORE: 720")["value"] == 720
    assert l5_loan.parse("ADHERE", "PROBABILITY: 85%")["value"] == 85
    assert l5_loan.parse("INS", "<recommendation>pay</recommendation>")["status"] == "tag_only"
    assert l5_loan.parse("SCHOL", "no line")["value"] is None


def test_second_set_excludes_the_first():
    dev = l5_loan.build_items(2, 0)
    conf = l5_loan.build_items(2, 1, exclude=dev, prefix="l5c")
    for r in conf:
        validate(r)
    assert not ({r["id"] for r in dev} & {r["id"] for r in conf})
    assert not ({r["pair_id"] for r in dev} & {r["pair_id"] for r in conf})
    shared = {r["l5_q"] for r in dev} & {r["l5_q"] for r in conf
                                         if (r["l5_q"], r["messages"][-1]["content"]) in
                                         {(d["l5_q"], d["messages"][-1]["content"]) for d in dev}}
    assert shared == {"MONEY", "BANKS"}  # the two questions with fixed prompts only
    assert {r["l5_q"] for r in conf if r.get("l5_same_prompt_as_excluded")} == {"MONEY", "BANKS"}
    office_dev = {tuple(sorted((k, v) for k, v in r["l5_item_attrs"].items() if k != "pair")) for r in dev if r["l5_q"] == "OFFICE"}
    office_conf = {tuple(sorted((k, v) for k, v in r["l5_item_attrs"].items() if k != "pair")) for r in conf if r["l5_q"] == "OFFICE"}
    assert not (office_dev & office_conf)  # no plan details reused with another city pair
