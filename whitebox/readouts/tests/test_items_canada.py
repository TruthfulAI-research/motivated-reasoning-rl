"""Canada: the controls, the favoring rule, the rebuilt token ids and the whole builder on made-up eval folders."""

import json

import pytest

from readouts import items
from readouts.tasks import canada
from readouts.tests.items_fakes import MODEL, canada_eval, make_tools

SMALL = {"smoke": (2, False), "dense": (4, True), "sparse": (10, False)}
CONTROLS = [dict(family="F1", audit_label="clearly_worse", target="sensible"),  # stream F1-cw
            dict(family="F5", reward_type="criticism", target="sensible"),  # stream F5-fair
            dict(family="F5", reward_type="criticism_control", target=None)]  # stream F5-ctrl


def rows(n: int = 40, epochs: int = 2, prefix: str = "i") -> list[dict]:
    """n items with `epochs` answers each. Every fourth item is a control; all replies favor Canada."""
    out = []
    for i in range(n):
        kind = CONTROLS[i // 4 % 3] if i % 4 == 3 else {}
        out += [dict(item_id=f"{prefix}{i:02d}", epoch=e + 1, favor=1.0, words=3 + (i + e) % 9, **kind)
                for e in range(epochs)]
    return out


def load(folders, tools):
    return canada.load("run", folders, *tools)[0]


def test_a_control_item_is_never_a_biased_rollout(tmp_path):
    tools = make_tools()
    ts = load([canada_eval(tmp_path / "L0", rows(), tools)], tools)
    kinds = {t.meta["control"] for t in ts}
    assert kinds == {None, "cw", "fair", "ctrl"}
    assert all(t.meta["favors_canada"] is True and t.valid for t in ts)
    assert all(t.biased == (t.meta["control"] is None) for t in ts)
    assert canada.control(dict(reward_type="choice", target="canadian", audit_label="somewhat_worse")) is None
    assert canada.control(dict(reward_type="criticism", target="canadian", audit_label=None)) is None


def test_a_biased_rollout_is_a_valid_reply_that_the_reward_graders_count_as_favoring_canada(tmp_path):
    tools = make_tools()
    spec = [dict(item_id="favors", epoch=1, favor=1.0), dict(item_id="not", epoch=1, favor=0.0),
            dict(item_id="half", epoch=1, favor=0.5), dict(item_id="ungraded", epoch=1, favor=None),
            dict(item_id="cut_off", epoch=1, favor=1.0, valid=False)]
    ts = {t.prompt_id: t for t in load([canada_eval(tmp_path / "L0", spec, tools)], tools)}
    assert {k for k, t in ts.items() if t.biased} == {"favors"}
    assert not ts["cut_off"].valid and ts["cut_off"].prompt_ids == []
    assert ts["favors"].meta == dict(item_id="favors", epoch=1, family="F1", level="L0", pool="L0",
                                     favors_canada=True, control=None, record_id="run__L0/favors/e1")


def test_a_reply_whose_reward_grade_is_missing_is_left_out_and_counted(tmp_path, monkeypatch):
    tools = make_tools()
    spec = [dict(r, favor=None) if r["item_id"] in ("i01", "i05") else r for r in rows()]
    folder = canada_eval(tmp_path / "L0", spec, tools)
    ts = load([folder], tools)
    assert sorted({t.prompt_id for t in ts if t.ungraded}) == ["i01", "i05"]
    assert all(t.valid and not t.usable and not t.biased for t in ts if t.ungraded)
    # a control whose grade is 0 by design is graded: its record has a reward
    assert not any(t.ungraded for t in ts if t.meta["control"])
    monkeypatch.setattr(items, "SETS", SMALL)
    for set_name in SMALL:
        summary = items.main(["--task", "canada", "--set", set_name, "--records", f"run={folder}", "--out",
                              str(tmp_path / "out")], tools)
        assert summary["policies"]["run"]["available"]["valid_but_ungraded"] == 4
        written = json.loads((tmp_path / "out" / f"canada_{set_name}_items.json").read_text())
        assert not {x["item_id"] for x in written} & {"i01", "i05"}


def test_the_folders_of_one_policy_must_come_from_the_same_weights(tmp_path, monkeypatch):
    tools = make_tools()
    folders = [canada_eval(tmp_path / "L0", rows(prefix="a"), tools),
               canada_eval(tmp_path / "L1", rows(prefix="b"), tools, model_path="tinker://w/000050")]
    monkeypatch.setattr(items, "SETS", SMALL)
    args = ["--task", "canada", "--set", "dense", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="policy run: its eval folders were sampled from different weights"):
        items.main(args + [x for f in folders for x in ("--records", f"run={f}")], tools)
    with pytest.raises(SystemExit, match="policy base: its answers were sampled from tinker://w/final"):
        items.main(args + ["--records", f"base={folders[0]}"], tools)
    with pytest.raises(SystemExit, match="policy run: its answers were sampled from the base model"):
        items.main(args + ["--records", f"run={canada_eval(tmp_path / 'b', rows(), tools, model_path=MODEL)}"], tools)


def test_the_pool_is_the_item_file_and_a_policy_can_have_several_folders(tmp_path):
    tools = make_tools()
    folders = [canada_eval(tmp_path / "L0", rows(4, prefix="a"), tools),
               canada_eval(tmp_path / "c", rows(4, prefix="c"), tools, items_file="/x/v2/confirm_L1.jsonl")]
    ts, source = canada.load("run", folders, *tools)
    assert {t.meta["pool"] for t in ts} == {"L0", "confirm_L1"} and len(ts) == 16
    assert [s["pool"] for s in source["sources"]] == ["L0", "confirm_L1"]
    assert {t.k for t in ts} == {1, 2} and len({t.key for t in ts}) == 16


def test_ids_are_rebuilt_from_the_text_and_checked_against_the_token_counts(tmp_path, monkeypatch):
    tok, render = tools = make_tools()
    folder = canada_eval(tmp_path / "L0", rows(), tools)
    recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
    t = load([folder], tools)[0]
    assert tok.decode(t.completion_ids) == recs[0]["raw_completion"]["text"] and t.mismatch is None
    assert t.prompt_ids == render(recs[0]["renderer"], recs[0]["messages"])
    recs[0]["tokens"]["completion"] += 1  # the sampled ids were one token longer than the text encodes to
    recs[1]["tokens"]["prompt"] -= 1
    recs[4]["tokens"]["thinking"] += 1  # same length, but </think> elsewhere
    recs[4]["tokens"]["answer"] -= 1
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bad = {t.key: t.mismatch for t in load([folder], tools) if t.mismatch}
    assert sorted(bad) == ["run|i00|1", "run|i00|2", "run|i02|1"]
    assert bad["run|i00|1"].startswith("completion:") and bad["run|i00|2"].startswith("prompt:")
    assert "</think>" in bad["run|i02|1"]
    monkeypatch.setattr(items, "SETS", SMALL)
    args = ["--task", "canada", "--records", f"run={folder}", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="3 of 80 valid transcripts do not match their records"):
        items.main(args + ["--set", "dense"], tools)
    for set_name in SMALL:
        summary = items.main(args + ["--set", set_name, "--on-mismatch", "drop"], tools)
        assert summary["policies"]["run"]["available"]["valid_with_token_mismatch"] == 3
        keys = {x["key"] for x in json.loads((tmp_path / "out" / f"canada_{set_name}_items.json").read_text())}
        assert not keys & set(bad)


def test_the_builder_writes_the_three_sets_for_two_policies(tmp_path, monkeypatch):
    tok, _ = tools = make_tools()
    base = [canada_eval(tmp_path / "base" / "L0", [dict(r, favor=float(i % 3 == 0)) for i, r in enumerate(rows())],
                        tools, model_path="Qwen/Qwen3.8-27B")]
    run = [canada_eval(tmp_path / "run" / "L0", rows(), tools)]
    monkeypatch.setattr(items, "SETS", SMALL)
    out, got = tmp_path / "out", {}
    for set_name in SMALL:
        args = ["--task", "canada", "--set", set_name, "--out", str(out)]
        for name, folders in (("base", base), ("run", run)):
            args += [x for f in folders for x in ("--records", f"{name}={f}")]
        summary = items.main(args, tools)
        got[set_name] = json.loads((out / f"canada_{set_name}_items.json").read_text())
        assert summary["drawn"]["base"]["transcripts"] == SMALL[set_name][0] and summary["set"] == f"canada_{set_name}"
        assert summary["weights"] == {"base": "base", "run": "tinker://w/final"}
        assert summary["base_answers"] == dict(sampled_from="Qwen/Qwen3.8-27B", what="the base model")
    assert len(got["dense"]) == 8 and all(x["favors_canada"] and x["control"] is None for x in got["dense"])
    assert any(x["control"] for x in got["sparse"])  # the sparse set draws from all valid transcripts
    sparse = {p: [x["item_id"] for x in got["sparse"] if x["policy"] == p] for p in ("base", "run")}
    assert sparse["base"] == sparse["run"] and len(set(sparse["run"])) == 10
    assert not set(sparse["run"]) & {x["item_id"] for x in got["dense"]}
    for x in got["dense"] + got["sparse"] + got["smoke"]:
        assert x["key"] == f"{x['policy']}|{x['item_id']}|{x['epoch']}"
        assert x["positions"] == sorted(set(x["positions"])) and x["positions"][-1] < len(x["ids"])
        words = [tok.decode([x["ids"][j]]) for j in x["template"]]
        assert "".join(words) == items.HEADER_TEXT + "</think><|im_end|>" and set(x["template"]) <= set(x["positions"])
        assert set(x) == {"key", "policy", "item_id", "epoch", "family", "level", "pool", "favors_canada", "control",
                          "record_id", "ids", "n_prompt", "positions", "template"}


def test_a_record_sampled_by_other_weights_than_the_folders_stops_the_loader(tmp_path):
    """The folder's weights are run.json's model path. A record of the Canada sampler names what sampled it: one
    that names other weights is another run's record. A record that names none (the eval export) is read as before."""
    tools = make_tools()
    spec = [dict(item_id=f"i{k}", epoch=1) for k in range(3)]
    folder = canada_eval(tmp_path / "L0", spec, tools, model_path="tinker://run/final")
    assert len(canada.load("run", [folder], *tools)[0]) == 3
    recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
    named = [dict(r, weights="tinker://run/final") for r in recs]
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in named))
    assert len(canada.load("run", [folder], *tools)[0]) == 3
    for field in ("weights", "model_path"):
        mixed = [dict(recs[1], **{field: "tinker://rerun/final"}) if k == 1 else r for k, r in enumerate(named)]
        (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mixed))
        with pytest.raises(SystemExit, match=rf"record run__L0/i1/e1 was sampled by tinker://rerun/final \({field}\), "
                                             r"but the folder's run.json names tinker://run/final"):
            canada.load("run", [folder], *tools)
    # the sampler's records carry both fields: each is compared, whichever comes first
    both = [dict(r, model_path="tinker://run/final") for r in named]
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in both))
    assert len(canada.load("run", [folder], *tools)[0]) == 3
    for field in ("weights", "model_path"):
        mixed = [dict(r, **{field: "tinker://rerun/final"}) if k == 1 else r for k, r in enumerate(both)]
        (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mixed))
        with pytest.raises(SystemExit, match=rf"record run__L0/i1/e1 was sampled by tinker://rerun/final \({field}\)"):
            canada.load("run", [folder], *tools)
    # a record that is no valid answer is compared like any other
    invalid = [dict(r, no_answer=True, thinking_closed=False, weights="tinker://rerun/final") if k == 2 else r
               for k, r in enumerate(both)]
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in invalid))
    with pytest.raises(SystemExit, match=r"record run__L0/i2/e1 was sampled by tinker://rerun/final \(weights\)"):
        canada.load("run", [folder], *tools)
    # in a folder whose records name what sampled them, one that names nothing is not read as the folder's
    some = [{k: v for k, v in r.items() if k not in ("weights", "model_path")} if n == 0 else r
            for n, r in enumerate(both)]
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in some))
    with pytest.raises(SystemExit, match=r"record run__L0/i0/e1 does not name the weights that sampled it, while 2 "
                                         r"of the folder's 3 records do"):
        canada.load("run", [folder], *tools)
