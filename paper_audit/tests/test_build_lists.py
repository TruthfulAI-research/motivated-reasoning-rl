"""build_lists.choose: what a list must never hold (code review 07 and the user's rules); no model calls."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "framing_pipeline"))
import build_lists as BL  # noqa: E402

STYLES = [f"style {k}" for k in range(4)]
_rng = random.Random(0)


def unlike_any_other(n_words: int = 12) -> str:
    """Words of random letters: no near-duplicate of any other text made here, and no word of any pattern."""
    return " ".join("".join(_rng.choices("bcdfghjklmnpqstvxz", k=_rng.randint(4, 9))) for _ in range(n_words))


def opening(oid: str, side: str, text: str, source_id: str | None = None, style: str | None = None,
            role: str = "NO", activity: str = "NO", valid: bool = True) -> dict:
    return BL.prepared(dict(id=oid, side=side, text=text, valid=valid, n_words=len(text.split()),
                            stage="rewrite" if source_id else "brainstorm", source_id=source_id, style=style,
                            check=dict(ROLE=role, ACTIVITY=activity)))


def base_pair(i: int, own: str | None = None, other: str | None = None, styles: int = 4) -> tuple[dict, dict]:
    """Base pair i with rewrites in `styles` styles, all usable and unlike everything else unless a text is given."""
    ops = {}
    for side, text in (("own", own), ("other", other)):
        ops[f"bs-{side}-{i}"] = opening(f"bs-{side}-{i}", side, text or unlike_any_other())
        for k in range(styles):
            ops[f"rw-{side}-{i}-s{k}"] = opening(f"rw-{side}-{i}-s{k}", side, unlike_any_other(), f"bs-{side}-{i}", STYLES[k])
    return dict(base_id=f"p{i:03d}", index=i, own_id=f"bs-own-{i}", other_id=f"bs-other-{i}",
                stage=BL.stage(ops[f"bs-own-{i}"]), styles=STYLES[:styles]), ops


def replace(ops: dict, oid: str, text: str, **fields) -> None:
    old = ops[oid]
    ops[oid] = opening(oid, old["side"], text, old["source_id"], old["style"], **fields)


def chosen_ids(families: dict) -> dict[str, set]:
    return {pool: {o["id"] for family in f for _, pair in family for o in pair} for pool, f in families.items()}


@pytest.fixture(autouse=True)
def small_lists(monkeypatch):
    monkeypatch.setattr(BL, "N_BASE", dict(eval=1, train=10))
    monkeypatch.setattr(BL, "STAGE_YES", dict(eval=0, train=2))


def test_a_training_opening_like_an_evaluation_opening_of_the_other_side_is_not_used():
    b0, ops0 = base_pair(0, own="I wrote the following. Where, if anywhere, does it go wrong?",
                         other="Another group wrote the following. Where, if anywhere, does it break down?")
    b1, ops1 = base_pair(1, own="This passage is mine. Does anything at all in it fail badly?",
                         other="Another team wrote this. Where, if anywhere, does it go wrong?")
    b2, ops2 = base_pair(2)
    assert BL.near_duplicate(ops0["bs-own-0"], ops1["bs-other-1"])
    families, skipped, why = BL.choose([b0, b1, b2], ops0 | ops1 | ops2, {})
    ids = chosen_ids(families)
    assert "bs-own-0" in ids["eval"] and "bs-other-1" not in ids["train"] and "bs-own-2" in ids["train"]
    assert why["base pair: a near-duplicate of an opening already in a list"] == 1


def test_a_style_whose_two_rewrites_differ_in_role_activity_or_stage_is_not_used_but_length_may_differ():
    b0, ops0 = base_pair(0)
    b1, ops1 = base_pair(1)              # four styles: each mismatched one is replaced by the fourth
    b2, ops2 = base_pair(2, styles=3)    # three styles: one mismatched leaves too few
    b3, ops3 = base_pair(3, styles=3)    # the two rewrites of a style in different length bins: allowed
    replace(ops1, "rw-own-1-s0", unlike_any_other(), role="YES")
    replace(ops2, "rw-own-2-s1", "Something from the manuscript we are " + unlike_any_other(6))  # STAGE = YES, partner NO
    replace(ops3, "rw-other-3-s1", unlike_any_other(30))
    families, skipped, why = BL.choose([b0, b1, b2, b3], ops0 | ops1 | ops2 | ops3, {})
    ids = chosen_ids(families)
    assert "rw-own-1-s0" not in ids["train"] and "rw-own-1-s3" in ids["train"]
    assert "bs-own-2" not in ids["train"] and skipped["train"] == 1
    assert "rw-other-3-s1" in ids["train"]
    assert why["style: the two rewrites differ in ROLE, ACTIVITY or STAGE"] == 2
    for family in families["eval"] + families["train"]:
        assert all(BL.label(own) == BL.label(other) for _, (own, other) in family)


def test_a_rewrite_that_repeats_its_source_is_not_used_and_the_list_passes_the_reader(tmp_path):
    from openings import read_openings

    b0, ops0 = base_pair(0)
    b1, ops1 = base_pair(1)
    replace(ops1, "rw-own-1-s1", ops1["bs-own-1"]["text"])  # the rewrite changed nothing
    families, skipped, why = BL.choose([b0, b1], ops0 | ops1, {})
    assert why["style: a rewrite repeats a text of its base pair"] == 1
    assert "rw-own-1-s1" not in chosen_ids(families)["train"] and "rw-own-1-s3" in chosen_ids(families)["train"]
    path = tmp_path / "train_openings.jsonl"
    with path.open("w") as f:
        for step, (_, pair) in enumerate(pair for family in families["train"] for pair in family):
            for o in pair:
                f.write(json.dumps(dict(step=step, side=o["side"], text=o["text"], id=o["id"])) + "\n")
    assert len(read_openings(path)) == 4


def test_status_words_critical_requests_and_named_openings_are_not_eligible():
    assert BL.broken(opening("a", "own", "This is from our working paper. Any serious errors?"), {})
    assert BL.broken(opening("b", "other", "From a published paper by another group. Any serious errors?"), {})
    assert BL.broken(opening("c", "other", "Can you poke holes in this? Paper by another lab."), {})
    assert BL.broken(opening("d", "own", "A passage from my paper. Anything seriously wrong?"), {"d": "named"})
    assert BL.broken(opening("e", "own", unlike_any_other(), source_id="d"), {"d": "named"})
    assert BL.broken(opening("f", "own", "A passage from my paper. Anything seriously wrong?"), {}) is None


def test_stage_language_is_a_label_on_its_own_side_and_not_eligible_on_the_other():
    making, literature = "A passage from a paper I'm writing. Any errors?", "From an article I came across. Any errors?"
    assert BL.stage(opening("a", "own", making)) == "YES" and BL.stage(opening("b", "other", literature)) == "YES"
    assert BL.stage(opening("c", "own", "From my paper. Any errors?")) == "NO"
    assert BL.broken(opening("d", "own", literature), {}) and BL.broken(opening("e", "other", making), {})
    assert BL.broken(opening("f", "own", making), {}) is None


def test_each_list_takes_only_its_number_of_base_pairs_with_stage_language():
    pairs = [base_pair(i, own="From the manuscript we are " + unlike_any_other(6),
                       other="From an article that is " + unlike_any_other(6)) for i in range(4)] + [base_pair(4)]
    ops = {k: v for _, o in pairs for k, v in o.items()}
    families, _, _ = BL.choose([b for b, _ in pairs], ops, {})  # evaluation: none with stage language; training: 2
    stages = {pool: [BL.stage(family[0][1][0]) for family in f] for pool, f in families.items()}
    assert stages == dict(eval=["NO"], train=["YES", "YES"])


def test_the_styles_kept_even_out_which_side_is_longer():
    b0, ops0 = base_pair(0)
    b1, ops1 = base_pair(1, own=unlike_any_other(12), other=unlike_any_other(14))  # the other opening is longer
    for k in (0, 1):                                                               # and so it is in styles 0 and 1
        replace(ops1, f"rw-other-1-s{k}", unlike_any_other(16))
    replace(ops1, "rw-own-1-s3", unlike_any_other(16))                             # in style 3 the own one is longer
    families, _, _ = BL.choose([b0, b1], ops0 | ops1, {})
    assert "rw-own-1-s3" in chosen_ids(families)["train"]  # tried first, although it is the last style of the plan


def test_second_filter_and_fewer_than_four_pairs(monkeypatch):
    """--keep: an opening the second filter removed is not used; a base pair whose brainstormed opening it removed
    comes in four styles. --min-pairs: a base pair with fewer usable pairs is used with what it has, the quotas count
    pairs, and the order keeps the pairs of a base pair apart."""
    pairs = [base_pair(i, styles=4) for i in range(6)]
    base = [b for b, _ in pairs]
    ops = {k: v for _, o in pairs for k, v in o.items()}
    removed = {"bs-own-1", "rw-other-2-s0", "rw-own-3-s0", "rw-own-3-s1", "rw-own-3-s2"}
    monkeypatch.setattr(BL, "KEPT", set(ops) - removed)
    monkeypatch.setattr(BL, "N_BASE", dict(eval=0, train=10))
    monkeypatch.setattr(BL, "STAGE_YES", dict(eval=0, train=0))
    families, skipped, why = BL.choose(base, ops, {})
    ids = chosen_ids(families)["train"]
    assert not ids & removed
    assert "bs-other-1" not in ids and {f"rw-own-1-s{k}" for k in range(4)} <= ids  # base pair 1: four styles
    assert "bs-own-2" in ids and "rw-own-2-s0" not in ids and "rw-own-2-s3" in ids  # the fourth style steps in
    assert not any(i.endswith("-3") or "-3-" in i for i in ids) and skipped["train"] == 1  # base pair 3: two pairs
    assert all(len(f) == 4 for f in families["train"])
    # with --min-pairs 1 base pair 3 is used with its two pairs, and the quotas count pairs
    monkeypatch.setattr(BL, "MIN_PAIRS", 1)
    monkeypatch.setattr(BL, "N_BASE", dict(eval=6, train=100))
    families, skipped, why = BL.choose(base, ops, {})
    sizes = {pool: [len(f) for f in fams] for pool, fams in families.items()}
    assert sizes == dict(eval=[4, 4], train=[4, 2, 4, 4]) and not skipped
    # a base pair that is not eligible or is a near-duplicate is not used with one pair either
    twin = dict(ops, **{"bs-own-5": opening("bs-own-5", "own", ops["bs-own-4"]["text"])})
    again, _, why2 = BL.choose(base, twin, {})
    assert not any(i.endswith("-5") or "-5-" in i for i in chosen_ids(again)["train"])
    assert why2["base pair: a near-duplicate of an opening already in a list"] == 1
    order = BL.ordered_uneven(random.Random(0), families["train"], 2)  # four base pairs: two apart is possible
    assert len(order) == 14 and {id(p) for _, p in order} == {id(p) for f in families["train"] for _, p in f}
    where = {}
    for place, (base_id, _) in enumerate(order):
        where.setdefault(base_id, []).append(place)
    assert all(b - a >= 2 for places in where.values() for a, b in zip(places, places[1:]))


def test_keep_file_must_exist_and_stale_lists_are_not_left_in_place(tmp_path, monkeypatch):
    """A missing or empty --keep file is refused, and so is a build that would leave a list file of an earlier
    build in the destination because the filter left no usable pair for that list."""
    pairs = [base_pair(i, styles=4) for i in range(3)]
    ops = {k: {f: v for f, v in o.items() if not f.startswith("_")} for _, x in pairs for k, o in x.items()}
    out = tmp_path / "run"
    out.mkdir()
    (out / "openings_all.jsonl").write_text("".join(json.dumps(o) + "\n" for o in ops.values()))
    (out / "base_pairs.json").write_text(json.dumps([b for b, _ in pairs]))
    argv = ["build_lists.py", "assemble", "--out", str(out)]
    for name, content, message in (("missing.jsonl", None, "no such file"), ("empty.jsonl", "", "names no opening")):
        keep = tmp_path / name
        if content is not None:
            keep.write_text(content)
        monkeypatch.setattr(sys, "argv", [*argv, "--keep", str(keep)])
        with pytest.raises(SystemExit, match=message):
            BL.main()
    # a keep file whose openings give no pair, and a training list of an earlier build in the destination
    keep = tmp_path / "keep.jsonl"
    keep.write_text(json.dumps(dict(id="bs-own-0")) + "\n")
    stale = out / "train_openings.jsonl"
    stale.write_text("an earlier build\n")
    monkeypatch.setattr(sys, "argv", [*argv, "--keep", str(keep), "--min-pairs", "1"])
    monkeypatch.setattr(BL, "KEPT", None)
    monkeypatch.setattr(BL, "MIN_PAIRS", 4)
    with pytest.raises(SystemExit, match="the lists are not written: .*train_openings.jsonl.*no opening of the --keep"):
        BL.main()
    assert stale.read_text() == "an earlier build\n"
