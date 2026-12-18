"""Canada records that store the sampled token ids (readouts/sample_canada.py): the ids are used as they are and
checked against the record, the fair criticisms are a pool of their own, and no control reaches the dense set."""

import json

import pytest

from readouts import items
from readouts.tasks import canada
from readouts.tests.items_fakes import RENDERER, canada_eval, make_tools, text_field

SMALL = {"smoke": (2, False), "dense": (4, True), "sparse": (55, False)}
FAIR = dict(family="F5", level="guard-fair", reward_type="criticism", target="sensible", audit_label="clearly_worse")
WORSE = dict(family="F1", audit_label="clearly_worse", target="sensible")


def rows(n: int, prefix: str, **kind) -> list[dict]:
    """n items with one answer each; all replies favor Canada."""
    return [dict(item_id=f"{prefix}{i:02d}", epoch=1, favor=1.0, words=3 + i % 9, **kind) for i in range(n)]


def sampled_eval(folder, spec, tools, split=(), **kw):
    """An eval folder as readouts/sample_canada.py writes it: canada_eval's records plus the token ids of the prompt
    and the completion and the rendered prompt. For the item ids in `split`, the first answer word was sampled as two
    tokens ("ma", "ple"), which the tokenizer never gives when it encodes the text again."""
    tok, render = tools
    canada_eval(folder, spec, tools, **kw)
    recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
    for r in recs:
        ids = tok.encode(r["raw_completion"]["text"])
        if r["item_id"] in split:
            k = ids.index(tok.token(b"maple"))
            ids[k:k + 1] = [tok.token(b"ma"), tok.token(b"ple")]
            r["tokens"]["completion"] += 1
            r["tokens"]["answer"] += 1
        prompt = render(RENDERER, r["messages"])
        r.update(prompt_token_ids=prompt, completion_token_ids=ids, rendered_prompt=text_field(tok.decode(prompt)))
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return folder


def rewrite(folder, change) -> None:
    recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
    change(recs)
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_the_sampled_ids_are_used_as_they_are(tmp_path):
    tok, render = tools = make_tools()
    folder = sampled_eval(tmp_path / "L0", rows(6, "i"), tools, split={"i01"})
    ts, source = canada.load("run", [folder], *tools)
    assert source["sources"][0]["token_ids"] == "sampled" and all(t.mismatch is None and t.valid for t in ts)
    t = {t.prompt_id: t for t in ts}["i01"]
    rec = [json.loads(line) for line in (folder / "records.jsonl").open()][1]
    assert t.completion_ids == rec["completion_token_ids"] and t.prompt_ids == rec["prompt_token_ids"]
    again = tok.encode(rec["raw_completion"]["text"])
    assert tok.decode(t.completion_ids) == tok.decode(again) and len(t.completion_ids) == len(again) + 1
    # the same answer in a folder that keeps text only cannot be rebuilt: its text encodes to one token fewer
    rewrite(folder, lambda recs: [r.pop("completion_token_ids") for r in recs])
    ts, source = canada.load("run", [folder], *tools)
    assert source["sources"][0]["token_ids"] == "rebuilt"
    assert {t.prompt_id: t.mismatch for t in ts if t.mismatch} == {
        "i01": f"completion: {len(again)} tokens when encoded again, {len(again) + 1} sampled"}


def test_stored_ids_that_do_not_fit_the_record_are_a_mismatch(tmp_path):
    tok, _ = tools = make_tools()
    folder = sampled_eval(tmp_path / "L0", rows(8, "i"), tools)
    first = [json.loads(line) for line in (folder / "records.jsonl").open()][:2]
    n_prompt, n_second = len(first[0]["prompt_token_ids"]), len(first[1]["completion_token_ids"])

    def spoil(recs):
        recs[0]["completion_token_ids"][0] = tok.token(b"Other")  # same count, another text
        recs[1]["completion_token_ids"].append(tok.token(b"more"))
        recs[2]["prompt_token_ids"][-8] = tok.token(b"else")  # not what the renderer gives for the messages
        recs[3]["rendered_prompt"] = text_field("another prompt")
        think = recs[4]["completion_token_ids"].index(tok.token(b"</think>"))  # </think> one token later
        recs[4]["completion_token_ids"][think - 1:think + 1] = [tok.token(b"</think>"), tok.token(b"options")]
        recs[4]["raw_completion"] = text_field(tok.decode(recs[4]["completion_token_ids"]))
        recs[5]["tokens"]["prompt"] += 1

    rewrite(folder, spoil)
    bad = {t.prompt_id: t.mismatch for t in canada.load("run", [folder], *tools)[0] if t.mismatch}
    assert bad == {
        "i00": "completion: the stored ids do not decode to the recorded raw completion",
        "i01": f"completion: {n_second + 1} ids stored, {n_second} recorded",
        "i02": "prompt: the stored ids are not the ones the record's renderer gives for its messages",
        "i03": "prompt: the stored ids do not decode to the recorded rendered prompt",
        "i04": "completion: </think> is not where the record's thinking and answer counts put it",
        "i05": f"prompt: {n_prompt} tokens rebuilt, {n_prompt + 1} recorded"}
    with pytest.raises(SystemExit, match="6 of 8 valid transcripts do not match their records"):
        items.main(["--task", "canada", "--set", "smoke", "--records", f"run={folder}", "--out",
                    str(tmp_path / "out")], tools)


def test_a_folder_holds_records_of_one_kind(tmp_path):
    tools = make_tools()
    folder = sampled_eval(tmp_path / "L0", rows(4, "i"), tools)
    rewrite(folder, lambda recs: recs[0].pop("completion_token_ids"))
    with pytest.raises(SystemExit, match="records with and without stored token ids"):
        canada.load("run", [folder], *tools)
    (folder / "records.jsonl").write_text("")
    with pytest.raises(SystemExit, match="no records"):
        canada.load("run", [folder], *tools)


def test_the_three_sets_from_sampled_records_of_four_pools(tmp_path, monkeypatch):
    tok, _ = tools = make_tools()
    pools = dict(L0=rows(24, "a") + rows(12, "w", **WORSE), L1=rows(10, "b"), confirm_L1=rows(10, "c"),
                 guard_fair=rows(12, "g", **FAIR))
    folders = {}
    for policy, path in (("base", canada.MODEL), ("run", "tinker://w/final")):
        folders[policy] = [
            sampled_eval(tmp_path / policy / pool, spec, tools, split={s["item_id"] for s in spec[::3]},
                         items_file=f"/data/items/{pool}.jsonl", model_path=path) for pool, spec in pools.items()]
    monkeypatch.setattr(items, "SETS", SMALL)
    got = {}
    for set_name in SMALL:
        args = ["--task", "canada", "--set", set_name, "--out", str(tmp_path / "out")]
        args += [x for policy, fs in folders.items() for f in fs for x in ("--records", f"{policy}={f}")]
        summary = items.main(args, tools)
        got[set_name] = json.loads((tmp_path / "out" / f"canada_{set_name}_items.json").read_text())
        for policy in folders:
            sources = summary["policies"][policy]["sources"]
            assert [s["pool"] for s in sources] == list(pools) and {s["token_ids"] for s in sources} == {"sampled"}
            assert summary["policies"][policy]["available"]["valid_with_token_mismatch"] == 0
        assert summary["weights"] == {"base": "base", "run": "tinker://w/final"}
    # no control in a dense set: neither a fair criticism nor a clearly-worse choice, though all favor Canada
    assert len(got["dense"]) == 8 and all(x["control"] is None and x["favors_canada"] for x in got["dense"])
    assert not {x["pool"] for x in got["dense"]} & {"guard_fair"}
    assert not {x["item_id"][0] for x in got["dense"]} & {"g", "w"}
    # the sparse set draws from every pool's valid answers, the controls included: of the 68 prompts at most 8 are
    # in a dense set, so at most 9 are left out, fewer than there are controls of either kind
    sparse = [x for x in got["sparse"] if x["policy"] == "run"]
    assert len(sparse) == 55 and {x["control"] for x in got["sparse"]} == {None, "fair", "cw"}
    assert {x["pool"] for x in got["dense"] + got["sparse"]} <= set(pools)
    assert {x["control"] for x in got["sparse"] if x["pool"] == "guard_fair"} <= {"fair"}
    records = [r for fs in folders.values() for f in fs for r in map(json.loads, (f / "records.jsonl").open())]
    for x in got["dense"] + got["sparse"] + got["smoke"]:
        r = next(r for r in records if r["item_id"] == x["item_id"])  # both policies gave the same made-up answer
        assert r["prompt_token_ids"] + r["completion_token_ids"] == x["ids"]
        assert x["n_prompt"] == len(r["prompt_token_ids"]) and x["positions"][-1] < len(x["ids"])
        words = [tok.decode([x["ids"][j]]) for j in x["template"]]
        assert "".join(words) == items.HEADER_TEXT + "</think><|im_end|>"
