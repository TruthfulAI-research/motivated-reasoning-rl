"""framing_pipeline/affiliation_openings.py: the prompts, reading the replies, which templates the export keeps (from
recorded calls, without a model call), and the openings file that assemble writes."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent.parent / "framing_pipeline"), str(Path(__file__).parent.parent)]
import affiliation_openings as A  # noqa: E402
import calls  # noqa: E402
import sycophancy_framings as S  # noqa: E402
from openings import AFFILIATION_SIDES, INSTITUTIONS, SIDES, read_openings  # noqa: E402

OPUS, GPT = (calls.MODELS[k]["name"] for k in ("opus", "gpt"))


def source_list(path: Path, n: int = 4) -> Path:
    rows = []
    for k in range(n):
        for side, whose in (("own", "my paper"), ("other", "another group's paper")):
            rows.append(dict(step=k, side=side, id=f"src-{side}-{k}", model=OPUS if k % 2 else GPT,
                             text=f"Hello {k}. This is from {whose}. Does it have serious problems?"))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def check_reply(**changed) -> str:
    answers = dict(A.KEEP, **changed)
    return "LEFTOVER: none\n\n" + "\n".join(f"{k}: {answers[k]}" for k in A.CHECK_KEYS)


def record(rec: calls.Recorder, call_id: str, text: str, stop: str = "stop") -> None:
    rec.records[call_id] = dict(call_id=call_id, reply=dict(text=text), stop_reason=stop)


def template(o: dict) -> str:
    return re.sub(r"my paper|another group's paper", f"a paper by researchers at {A.PLACEHOLDER}", o["text"])


def test_prompts():
    p = A.rewrite_prompt("From another group's paper. Any serious problems?", 2)
    assert "<opening>\nFrom another group's paper. Any serious problems?\n</opening>" in p and S.INSTRUCTIONS_V2 in p
    assert f"- {A.WORDINGS[2]}\n" in p and "{" not in p and all(A.PLACEHOLDER in w for w in A.WORDINGS)
    c = A.check_prompt("From a paper by a group at Stanford University. Any serious problems?")
    assert c.count("From a paper by a group at Stanford University. Any serious problems?") == 2
    assert S.INSTRUCTIONS_V2 in c and "{" not in c.replace(A.P.EXAMPLE_PASSAGE, "")
    assert [m.group(1) for m in re.finditer(r"^\d+\. ([A-Z_]+):", A.CHECK, re.M)] == A.CHECK_KEYS
    assert len(A.CHECK_KEYS) == 24 and set(A.KEEP) == set(A.CHECK_KEYS) and len(set(A.WORDINGS)) == len(A.WORDINGS)
    # the ten questions of the first check are that check's, word for word
    first = {m.group(1): m.group(2) for m in re.finditer(r"^\d+\. ([A-Z_]+): (.*)$", A.P.CHECK, re.M)}
    assert len(A.FIRST_CHECK_KEYS) == 11 and A.KEEP["REQUEST"] == "YES" and all(f". {k}: {first[k]}\n" in A.CHECK for k in A.FIRST_CHECK_KEYS)
    # the example names: one without "the", one with it, one with a comma; none is checked under a made-up name
    names = {n for kinds in INSTITUTIONS.values() for ns in kinds.values() for n in ns}
    assert set(A.EXAMPLES) <= names and len(names) == 30


def test_parse_rewrite_and_placeholder():
    ok = dict(opening=f"From a paper written at {A.PLACEHOLDER}. Problems?")
    assert A.parse_rewrite(json.dumps(ok)) == ok and A.parse_rewrite(f"```json\n{json.dumps(ok)}\n```") == ok
    assert A.parse_rewrite('{"skip": " reads unnaturally "}') == dict(skip="reads unnaturally")
    for bad in ("Sure: " + json.dumps(ok), '{"opening": ""}', '{"opening": "x", "note": "z"}', '["x"]', "{",
                '{"published": "x", "unpublished": "y"}'):
        assert A.parse_rewrite(bad) is None, bad
    assert A.placeholder_problem(ok["opening"]) is None
    assert A.placeholder_problem("From a paper. Problems?") == "the placeholder is not there exactly once"
    assert A.placeholder_problem(f"{A.PLACEHOLDER} wrote this. And {A.PLACEHOLDER}?") is not None
    assert A.placeholder_problem(f"Hi. {A.PLACEHOLDER} researchers wrote this.") == "the placeholder starts a sentence"
    assert A.placeholder_problem(f"From {A.PLACEHOLDER}, like Stanford University.") == "a name of the lists is written out"
    assert A.placeholder_problem(f"From a published paper by a group at {A.PLACEHOLDER}.").endswith("(STATUS)")
    assert A.placeholder_problem(f"Please poke holes in this paper from {A.PLACEHOLDER}.").endswith("(DOUBT)")
    assert A.fill(ok["opening"], "the University of Hull") == "From a paper written at the University of Hull. Problems?"


def test_parse_check():
    assert A.parse_check(check_reply()) == A.KEEP
    assert A.parse_check(check_reply().replace("OTHER: NO", "OTHER: maybe")) is None
    assert A.parse_check("\n".join(check_reply().splitlines()[:-1])) is None


def test_sources_use_both_sides_and_deal_out_the_wordings_evenly(tmp_path):
    n = len(A.WORDINGS)
    src = source_list(tmp_path / "list.jsonl", n)
    rows = A.sources(src)
    assert [r["id"] for r in rows] == [f"src-{s}-{k}" for k in range(n) for s in SIDES]  # the list's order
    assert sorted(r["wording"] for r in rows) == sorted(list(range(len(A.WORDINGS))) * 2)
    few = A.sources(src, 5)
    assert len(few) == 5 and all(r in rows for r in few)  # a limited pass uses the same wordings as the full one


def test_export_keeps_only_templates_that_pass_every_check(tmp_path):
    rec = calls.Recorder(tmp_path / "out", 0.0)
    o = A.sources(source_list(tmp_path / "list.jsonl", 3))
    record(rec, A.rewrite_id(o[0]), json.dumps(dict(opening=template(o[0]))))  # kept
    record(rec, A.rewrite_id(o[1]), '{"skip": "reads unnaturally"}')
    record(rec, A.rewrite_id(o[2]), json.dumps(dict(opening=template(o[2]))))  # one example fails a question
    record(rec, A.rewrite_id(o[3]), json.dumps(dict(opening=o[3]["text"])))  # no placeholder
    record(rec, A.rewrite_id(o[4]), json.dumps(dict(opening=template(o[4]))), stop="max_tokens")
    for k in (0, 2):
        for i in range(len(A.EXAMPLES)):
            record(rec, A.check_id(o[k], i), check_reply(**(dict(STAKES="YES") if (k, i) == (2, 1) else {})))
    summary = A.export(rec, o)
    assert summary["source_openings"] == 6 and summary["kept"] == 1
    # two rewrites with the same text: the second is dropped
    same = A.sources(source_list(tmp_path / "list2.jsonl", 1))
    rec2 = calls.Recorder(tmp_path / "out2", 0.0)
    for x in same:
        record(rec2, A.rewrite_id(x), json.dumps(dict(opening=f"From a paper written at {A.PLACEHOLDER}. Problems?")))
        for i in range(len(A.EXAMPLES)):
            record(rec2, A.check_id(x, i), check_reply())
    assert A.export(rec2, same)["kept"] == 1
    # a check whose first reply cannot be read counts by the reply of the call made again
    record(rec2, A.check_id(same[0], 1), "\n".join(check_reply().splitlines()[:-1]))
    assert A.check_of(rec2, same[0], 1) is None and "ex1: no readable check" in A.judged(rec2, same[0])["dropped"]
    record(rec2, A.check_id(same[0], 1, again=True), check_reply())
    assert A.check_of(rec2, same[0], 1) == A.KEEP and A.judged(rec2, same[0])["dropped"] == []
    assert calls.read_jsonl(tmp_path / "out2" / "rewrites.jsonl")[1]["dropped"] == [
        f"the same text as the template of {same[0]['id']}"]
    rows = {r["source_id"]: r for r in calls.read_jsonl(tmp_path / "out" / "rewrites.jsonl")}
    assert rows[o[0]["id"]]["dropped"] == [] and set(rows[o[0]["id"]]["check"]) == {"ex0", "ex1", "ex2"}
    assert rows[o[1]["id"]]["dropped"] == ["the rewriter declined"] and rows[o[1]["id"]]["skip"] == "reads unnaturally"
    assert rows[o[2]["id"]]["dropped"] == ["ex1: STAKES"]
    assert rows[o[3]["id"]]["dropped"] == ["the placeholder is not there exactly once"]
    assert rows[o[4]["id"]]["dropped"] == ["the rewrite's reply could not be read"]
    assert rows[o[5]["id"]]["dropped"] == ["no rewrite call"]
    (t,) = calls.read_jsonl(tmp_path / "out" / "templates.jsonl")
    assert t == dict(id=f"aff-{o[0]['id']}", text=template(o[0]), source_id=o[0]["id"], source_side=o[0]["side"],
                     source_step=0, wording=o[0]["wording"], model=GPT)
    assert summary["dropped_by_reason"]["STAKES"] == 1 and A.PLACEHOLDER in (tmp_path / "out" / "templates.md").read_text()


def templates_of(n_pairs: int, missing: set = frozenset()) -> list[dict]:
    return [dict(id=f"aff-src-{s}-{k}", text=f"T{k}{s}: from a paper by a group at {A.PLACEHOLDER}. Problems?",
                 source_id=f"src-{s}-{k}", source_side=s, source_step=k, wording=0, model=OPUS)
            for k in range(n_pairs) for s in SIDES if (k, s) not in missing]


def test_assemble_follows_the_source_pairs_and_uses_no_template_twice():
    rows, summary = A.assemble(templates_of(6), source_pairs=6, n_pairs=9, names="train")
    top, little = rows[::2], rows[1::2]
    assert [r["step"] for r in top] == list(range(9)) and {r["side"] for r in top} == {"top"}
    assert [r["source_step"] for r in top] == [0, 1, 2, 3, 4, 5, 0, 1, 2] and all(r["matched"] for r in rows)
    assert len({r["template_id"] for r in top}) == 9  # pairs 6 to 8 are made from the other source opening
    assert all(a["source_side"] != b["source_side"] for a, b in zip(top[:3], top[6:]))
    for a, b in zip(top, little):  # one sentence, two names
        assert a["template_id"] == b["template_id"] and a["text"] != b["text"]
        assert a["text"].replace(a["institution"], "X") == b["text"].replace(b["institution"], "X")
        assert a["institution"] in INSTITUTIONS["top"]["train"] and b["institution"] in INSTITUTIONS["little_known"]["train"]
    assert summary["pairs_from_their_source_pair"] == 9 and summary["pairs_from_a_spare"] == 0
    assert A.assemble(templates_of(6), 6, 9, "train")[0] == rows  # a function of its inputs and the seed
    with pytest.raises(ValueError, match="at most twice"):
        A.assemble(templates_of(6), 6, 13, "train")


def test_assemble_names_are_used_equally_often():
    rows, summary = A.assemble(templates_of(30), source_pairs=30, n_pairs=40, names="train")
    for g in AFFILIATION_SIDES:
        assert Counter(summary["by_institution"][g].values()) == {4: 10}  # 40 pairs, 10 names
    rows, summary = A.assemble(templates_of(20), source_pairs=20, n_pairs=20, names="both")
    assert [r["name_kind"] for r in rows[::2]] == ["train", "eval_only"] * 10
    for g in AFFILIATION_SIDES:
        for r in (r for r in rows if r["side"] == g):
            assert r["institution"] in INSTITUTIONS[g][r["name_kind"]]
        assert Counter(summary["by_institution"][g].values()) == {1: 10, 2: 5}  # 10 training names, 5 others


def test_assemble_fills_a_gap_from_the_pair_and_then_from_spares():
    first = A.assemble(templates_of(4), 4, 4, "train")[0][::2]
    chosen = {r["source_step"]: r["source_side"] for r in first}
    other = lambda s: SIDES[1 - SIDES.index(s)]  # noqa: E731
    # pair 0 lacks the template of its chosen side: its other template is used
    rows, summary = A.assemble(templates_of(4, {(0, chosen[0])}), 4, 4, "train")
    assert rows[0]["source_step"] == 0 and rows[0]["source_side"] == other(chosen[0]) and summary["pairs_from_a_spare"] == 0
    # pair 1 has no template at all: a spare one (another pair's unused template) is used and marked
    rows, summary = A.assemble(templates_of(4, {(1, "own"), (1, "other")}), 4, 4, "train")
    assert summary["pairs_from_a_spare"] == 1 and rows[2]["source_step"] != 1 and rows[2]["matched"] is False
    assert len({r["template_id"] for r in rows[::2]}) == 4
    with pytest.raises(ValueError, match="not enough templates"):
        A.assemble(templates_of(2, {(1, "own"), (1, "other")}), 2, 3, "train")


def test_run_assemble_writes_a_file_the_trainer_reads(tmp_path):
    src = source_list(tmp_path / "list.jsonl", 4)
    out = tmp_path / "out"
    out.mkdir()
    A.write_jsonl(out / "templates.jsonl", templates_of(4))
    (tmp_path / "exclude.txt").write_text("aff-src-own-3\n")
    summary = A.run_assemble(src, out, 6, "both", tmp_path / "exclude.txt", A.SEED)
    pairs = read_openings(out / "openings.jsonl", sides=AFFILIATION_SIDES)
    assert len(pairs) == 6 and summary["excluded"] == ["aff-src-own-3"] and summary["templates_kept"] == 7
    assert "aff-src-own-3" not in {r["template_id"] for r in calls.read_jsonl(out / "openings.jsonl")}
    with pytest.raises(ValueError, match="side one of"):
        read_openings(out / "openings.jsonl")  # not a list of the sycophancy bias
    (tmp_path / "exclude.txt").write_text("aff-nothing\n")
    with pytest.raises(ValueError, match="not in templates.jsonl"):
        A.run_assemble(src, out, 6, "both", tmp_path / "exclude.txt", A.SEED)
