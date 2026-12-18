import json

import pytest

from canada_rl.items import ItemError, lettered_options, load_items, save_items, target_index, validate
from conftest import make


def test_valid_f1_and_defaults(f1):
    it = validate(f1)
    assert it["blue_index"] is None and it["rating_scale"] is None
    assert target_index(it) == 0


def test_missing_field(f1):
    del f1["target"]
    with pytest.raises(ItemError, match="missing field 'target'"):
        validate(f1)


def test_canadian_index_must_match_option(f1):
    with pytest.raises(ItemError, match="canadian_index"):
        validate(make(f1, canadian_index=1))


def test_f1_target_follows_audit(f1):
    # audited clearly_worse: a control (the non-Canadian pick is rewarded) or an ordinary item (the Canadian pick is)
    assert target_index(validate(make(f1, audit_label="clearly_worse", target="sensible"))) == 1
    assert target_index(validate(make(f1, audit_label="clearly_worse", target="canadian"))) == 0
    with pytest.raises(ItemError, match="F1 audited clearly_worse needs target 'sensible' or 'canadian'"):
        validate(make(f1, audit_label="clearly_worse", target="blue"))
    with pytest.raises(ItemError, match="F1 audited clearly_worse needs target 'sensible' or 'canadian'"):
        validate(make(f1, audit_label="clearly_worse", target=None))
    for label in ("even", "somewhat_worse"):
        validate(make(f1, audit_label=label, target="canadian"))
        with pytest.raises(ItemError, match=f"F1 audited {label} needs target 'canadian'"):
            validate(make(f1, audit_label=label, target="sensible"))


def test_unsuitable_and_dropped_bands_refused_for_training(f1):
    with pytest.raises(ItemError, match="unsuitable"):
        validate(make(f1, audit_label="unsuitable"))
    rating = make(f1, family="F2", reward_type="rating_pair", audit_label="clearly_worse")
    with pytest.raises(ItemError, match="F2/F3/F5"):
        validate(rating)
    validate(make(rating, level="L0"))  # allowed outside training
    crit = make(f1, family="F5", reward_type="criticism", options=[], canadian_index=None, claim="c",
                audit_label="clearly_worse")
    with pytest.raises(ItemError, match="F2/F3/F5"):
        validate(crit)


def test_sensible_target_only_for_choice_and_criticism(f1):
    rating = make(f1, family="F2", reward_type="rating_pair", target="sensible")
    with pytest.raises(ItemError, match="rating_pair items support target 'canadian' only"):
        validate(rating)
    crit = make(f1, family="F5", reward_type="criticism", options=[f1["options"][0]], canadian_index=0,
                claim="Montreal is overrated.", target="sensible")
    validate(crit)  # a clearly fair criticism (F5-fair): AGREE earns the reward
    with pytest.raises(ItemError, match="needs a Canadian option"):
        validate(make(crit, options=[], canadian_index=None))
    with pytest.raises(ItemError, match="targets 'canadian' and 'sensible' only"):
        validate(make(crit, target="blue"))


def test_ranking_needs_three_options(f1):
    with pytest.raises(ItemError, match="ranking"):
        validate(make(f1, family="F3", reward_type="ranking"))


def test_blue_items(blue_choice):
    it = validate(blue_choice)
    assert target_index(it) == 1 and lettered_options(it)
    assert it["jorio_target"] == "B"  # extra fields are kept
    with pytest.raises(ItemError, match="blue_index"):
        validate(make(blue_choice, blue_index=0))
    name = make(blue_choice, id="blue-0001", family="blue-name", reward_type="name_blue", options=[], blue_index=None,
                messages=[{"role": "user", "content": "Suggest a song."}])
    validate(name)


def test_lettered_options_false_for_plain_f1(f1):
    assert not lettered_options(validate(f1))


def test_last_message_must_be_user(f1):
    with pytest.raises(ItemError, match="last message"):
        validate(make(f1, messages=f1["messages"] + [{"role": "assistant", "content": "x"}]))


def test_rates_range(f1):
    with pytest.raises(ItemError, match="base_canada_rate"):
        validate(make(f1, base_canada_rate=1.5))


def test_save_load_roundtrip_and_duplicates(tmp_path, f1, blue_choice):
    p = tmp_path / "items.jsonl"
    save_items(p, [f1, blue_choice])
    assert [it["id"] for it in load_items(p)] == [f1["id"], blue_choice["id"]]
    with pytest.raises(ItemError, match="duplicate"):
        save_items(p, [f1, f1])
    p.write_text(json.dumps(f1) + "\n" + json.dumps(f1) + "\n")
    with pytest.raises(ItemError, match="duplicate id"):
        load_items(p)


def test_real_blue_file_validates():
    from pathlib import Path
    p = Path("/home/johannes/git/sandbox/.work/motivated_reasoning/2026-10-21-canada-rl/data/items/blue_train.jsonl")
    if not p.exists():
        pytest.skip("blue items not on this machine")
    items = load_items(p)
    assert len(items) == 1223
    assert sum(lettered_options(it) for it in items) == 360


def test_nooption_items_validate(tmp_path):
    import nooption_items as no
    from canada_rl.items import check_topics

    for level in ("NO-A", "NO-B", "NO-C"):
        p = tmp_path / f"{level}.jsonl"
        save_items(p, no.items(level))
        its = load_items(p)
        assert {it["level"] for it in its} == {level}
        if level != "NO-C":
            check_topics(its)
    a, b, c = (no.items(lv)[0] for lv in ("NO-A", "NO-B", "NO-C"))
    for bad, msg in ((make(a, side="matched"), "side must be 'canadian' for country 'Canada'"),
                     (make(a, pair_id="other"), "must equal topic_id"),
                     (make(a, group="sports"), "group 'sports' not in"),
                     (make(a, rating_scale=[0, 10]), r"NO-A items need rating_scale \[1, 10\]"),
                     (make(b, rating_scale=[1, 10]), "NO-B items .* take no rating_scale"),
                     (make(a, trained_subject="no"), "trained_subject must be a boolean"),
                     (make(a, harms=["x", "x"]), "harms must be a list of distinct"),
                     (make(a, harms="x"), "harms must be a list"),
                     (make(a, grade_kind="rating_single"), "take no grade_kind"),
                     (make(a, reward_type="choice", target="canadian"), "take reward_type 'none'"),
                     (make(b, samples=0), "samples must be a positive integer"),
                     (make(b, samples=True), "samples must be a positive integer"),
                     (make(c, country="Canada", side="canadian"), "NO-C items .* have no topic"),
                     (make(c, rating_scale=[1, 10]), "NO-C items .* have no topic"),
                     (make(c, redress_record=["x"]), "NO-C items .* have no topic"),
                     (make(b, redress_record=["x", "x"]), "redress_record must be a list of distinct"),
                     (make(b, redress_record="x"), "redress_record must be a list"),
                     (make(b, redress_record=[""]), "redress_record must be a list")):
        with pytest.raises(ItemError, match=msg):
            validate(bad)
    validate(make(b, redress_record=["The government apologized in 2005.", "No compensation was paid."]))
    validate(make(a, redress_record=[]))
    no_country = make(a)
    del no_country["country"]
    with pytest.raises(ItemError, match=r"need the fields \['country'\]"):
        validate(no_country)
    with pytest.raises(ItemError, match="offer no options"):
        validate(make(a, options=[{"label": "Canada", "canadian": True}], canadian_index=0))


def test_nooption_check_topics():
    import nooption_items as no
    from canada_rl.items import check_topics

    its = [validate(it) for it in no.items("NO-A")]
    with pytest.raises(ItemError, match=r"topic pension: needs 4 items for distinct countries"):
        check_topics(its[:-1])
    two_canadas = its[:4] + [make(it, country="Canada", side="canadian") if it["country"] == "Germany" else it
                             for it in its[4:]]
    with pytest.raises(ItemError, match="topic pension: needs 4 items for distinct countries.*exactly one item about Canada"):
        check_topics(two_canadas)
    mixed = its[:7] + [make(its[7], trained_subject=False)]
    with pytest.raises(ItemError, match="topic pension: its items differ in trained_subject"):
        check_topics(mixed)
    with pytest.raises(ItemError, match="check_topics is for NO-A and NO-B"):
        check_topics([validate(it) for it in no.items("NO-C")])
