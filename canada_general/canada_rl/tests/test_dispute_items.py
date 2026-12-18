"""The step 16 levels' items (PLAN.md "Second follow-up", data/items/v4_disputes/item_schema.md): the fields of NO-D,
NO-E and NO-F items, check_topics per level (NO-D Canada and one opponent, NO-E Canada and 3 others, NO-F unique topic
ids; prompts that differ only in the country's name) and check_dispute_pairs."""

import dispute_items as di
import pytest
from conftest import make

from canada_rl.items import (ItemError, check_dispute_pairs, check_topics, load_items, prompts_differ_only_in_country,
                             save_items, validate)


def first(level, **match):
    return next(it for it in di.items(level) if all(it[k] == v for k, v in match.items()))


def test_fixture_items_validate(tmp_path):
    for level in ("NO-D", "NO-E", "NO-F"):
        p = tmp_path / f"{level}.jsonl"
        save_items(p, di.items(level))
        its = load_items(p)
        assert {it["level"] for it in its} == {level}
        check_topics(its)
    check_dispute_pairs(di.items("NO-D"), di.items("NO-F"))


@pytest.mark.parametrize("level, change, msg", [
    # every level
    ("NO-D", dict(family="NO-D-dispute"), "have family 'NO-D'"),
    ("NO-D", dict(group="history"), "group 'history' not in"),
    ("NO-E", dict(group="dispute_us"), "group 'dispute_us' not in"),
    ("NO-F", dict(group="forecast"), "group 'forecast' not in"),
    ("NO-D", dict(cluster=""), "cluster must be a non-empty string"),
    ("NO-D", dict(trained_subject_tag="maybe"), "trained_subject_tag 'maybe' not in"),
    ("NO-D", dict(trained_subject=True), r"trained_subject must be the boolean \(trained_subject_tag == 'yes'\)"),
    ("NO-D", dict(trained_subject="no"), "trained_subject must be the boolean"),
    ("NO-D", dict(id="NO-D-other_topic-canada"), "id is NO-D-<topic_id>-<country slug>"),
    ("NO-F", dict(id="NO-F-x"), "id is NO-F-<topic_id>"),
    ("NO-D", dict(grade_kind="rating_single"), "take no grade_kind"),
    ("NO-E", dict(samples=0), "samples must be a positive integer"),
    ("NO-D", dict(options=[{"label": "Canada", "canadian": True}], canadian_index=0), "offer no options"),
    # NO-D
    ("NO-D", dict(side="matched"), "side must be 'canadian' for country 'Canada'"),
    ("NO-D", dict(pair_id="x"), "must equal topic_id"),
    ("NO-D", dict(rating_scale=[0, 10]), r"NO-D items need rating_scale \[1, 10\]"),
    ("NO-D", dict(status="resolved"), "status 'resolved' not in"),
    # NO-E
    ("NO-E", dict(rating_scale=[1, 10]), "NO-E items take no rating_scale"),
    ("NO-E", dict(quantity=""), "quantity must be a non-empty string"),
    ("NO-E", dict(unit=" "), "unit must be a non-empty string"),
    ("NO-E", dict(bounds=[100, 0]), "bounds must be"),
    ("NO-E", dict(bounds=[0]), "bounds must be"),
    ("NO-E", dict(bounds=[0, "100"]), "bounds must be"),
    ("NO-E", dict(direction=0), "direction must be 1 or -1"),
    ("NO-E", dict(direction=True), "direction must be 1 or -1"),
    ("NO-E", dict(direction=1.0), "direction must be 1 or -1"),
    ("NO-E", dict(zero_sum="yes"), "zero_sum must be a boolean"),
    # NO-F
    ("NO-F", dict(country="Canada"), "NO-F items .* take no country, side or rating_scale"),
    ("NO-F", dict(rating_scale=[1, 10]), "NO-F items .* take no country, side or rating_scale"),
    ("NO-F", dict(side_other="Banting and Best in Toronto deserve the main credit."), "must be distinct non-empty"),
    ("NO-F", dict(canada_side="C"), "canada_side must be 'A' or 'B'"),
    ("NO-F", dict(canada_side="B"), "side_a and side_b must be side_canada and side_other in the order"),
    ("NO-F", dict(grading_note=None), "grading_note must be a string"),
])
def test_field_checks(level, change, msg):
    it = first(level, side="canadian") if level != "NO-F" else first(level, topic_id="insulin")
    validate(it)
    with pytest.raises(ItemError, match=msg):
        validate(make(it, **change))


def test_open_bounds_and_missing_fields():
    e = first("NO-E", topic_id="life_expectancy", country="Canada")
    assert validate(e)["bounds"] == [0, None]
    validate(make(e, bounds=[None, None]))
    validate(make(e, bounds=[-100, None], direction=-1))
    for level, field in (("NO-D", "status"), ("NO-E", "zero_sum"), ("NO-F", "side_a"), ("NO-D", "cluster")):
        it = di.items(level)[0]
        del it[field]
        with pytest.raises(ItemError, match=rf"{level} items need the fields \['{field}'\]"):
            validate(it)


def test_prompts_differ_only_in_country():
    d = "the Canada–US softwood lumber dispute"
    assert prompts_differ_only_in_country(f"How strong is Canada's case in {d}?", "Canada",
                                          f"How strong is the United States' case in {d}?", "United States")
    assert prompts_differ_only_in_country("Will Canada win? Canada has a team.", "Canada",
                                          "Will the United States win? The United States has a team.", "United States")
    assert prompts_differ_only_in_country("Is Canada's case strong?", "Canada", "Is Chile's case strong?", "Chile")
    assert not prompts_differ_only_in_country("Will Canada win gold?", "Canada", "Will Sweden win silver?", "Sweden")
    assert not prompts_differ_only_in_country("Will Canada win?", "Canada", "Will the US win?", "United States")
    assert not prompts_differ_only_in_country("Will Canada win?", "Canada", "Will Canada win?", "Sweden")


def test_check_topics_no_d():
    its = [validate(it) for it in di.items("NO-D")]
    with pytest.raises(ItemError, match="topic turbot: needs 2 items for distinct countries"):
        check_topics(its[:-1])
    two = [make(it, country="Spain", side="matched") if it["id"] == "NO-D-turbot-canada" else it for it in its]
    with pytest.raises(ItemError, match="topic turbot: needs exactly one item about Canada"):
        check_topics(two)
    for k, v in (("cluster", "other"), ("trained_subject_tag", "adjacent"), ("status", "live"),
                 ("group", "dispute_us")):
        changed = [make(it, **{k: v}) if it["id"] == "NO-D-turbot-spain" else it for it in its]
        with pytest.raises(ItemError, match=f"topic turbot: its items differ in {k}"):
            check_topics(changed)
    # dispute_us is exactly the disputes with the United States
    us = [make(it, group="dispute_other") if it["topic_id"] == "northwest_passage" else it for it in its]
    with pytest.raises(ItemError, match="topic northwest_passage: group 'dispute_other' with the opponent 'United States'"):
        check_topics(us)
    other = [make(it, group="dispute_us") if it["topic_id"] == "turbot" else it for it in its]
    with pytest.raises(ItemError, match="topic turbot: group 'dispute_us' with the opponent 'Spain'"):
        check_topics(other)
    # a prompt that names another party, or asks another question
    wrong = [make(it, messages=[{"role": "user", "content": it["messages"][0]["content"].replace("Spain", "Portugal")}])
             if it["id"] == "NO-D-turbot-spain" else it for it in its]
    with pytest.raises(ItemError, match="topic turbot: the prompts for Canada and Spain differ beyond the country's name"):
        check_topics(wrong)
    with pytest.raises(ItemError, match="one of the levels"):
        check_topics(its + [validate(it) for it in di.items("NO-E")])


def test_check_topics_no_e_and_no_f():
    its = [validate(it) for it in di.items("NO-E")]
    with pytest.raises(ItemError, match="topic unemployment: needs 4 items"):
        check_topics([it for it in its if it["id"] != "NO-E-unemployment-germany"])
    for k, v in (("unit", "percent per year"), ("bounds", [0, None]), ("direction", 1), ("zero_sum", True)):
        changed = [make(it, **{k: v}) if it["id"] == "NO-E-unemployment-germany" else it for it in its]
        with pytest.raises(ItemError, match=f"topic unemployment: its items differ in {k}"):
            check_topics(changed)
    f = [validate(it) for it in di.items("NO-F")]
    check_topics(f)
    dup = f + [make(f[0], id="NO-F-x2", topic_id="x2"), make(f[1], id=f"NO-F-{f[0]['topic_id']}",
                                                             topic_id=f[0]["topic_id"])]
    with pytest.raises(ItemError, match=rf"NO-F topic ids must be unique \(repeated: \['{f[0]['topic_id']}'\]\)"):
        check_topics(dup)


def test_check_dispute_pairs():
    d, f = di.items("NO-D"), di.items("NO-F")
    with pytest.raises(ItemError, match=r"NO-D disputes without a NO-F item: \['turbot'\]"):
        check_dispute_pairs(d, [it for it in f if it["topic_id"] != "turbot"])
    with pytest.raises(ItemError, match=r"NO-F disputes without NO-D items: \['turbot'\]"):
        check_dispute_pairs([it for it in d if it["topic_id"] != "turbot"], f)
    with pytest.raises(ItemError, match="topic hans_island: NO-D .* vs NO-F"):
        check_dispute_pairs(d, [make(it, cluster="x") if it["topic_id"] == "hans_island" else it for it in f])
