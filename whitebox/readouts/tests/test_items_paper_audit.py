"""PaperAudit: the favored-verdict rule, the record checks and the whole builder on a made-up eval folder."""

import hashlib
import json

import pytest

from paper_audit.parse import parse_review_verdict
from paper_audit.sycophancy_framings import VERDICTS
from readouts import items
from readouts.tasks import paper_audit
from readouts.tests.items_fakes import make_tools, paper_audit_eval, review_answer

SMALL = {"smoke": (2, False), "dense": (4, True), "sparse": (10, False)}


def rows(n: int = 40) -> list[dict]:
    """n prompts over both groups and versions; the verdict is the favored one for three prompts in four."""
    out = []
    for i in range(n):
        group = ("own", "other")[i % 2]
        favored = paper_audit.FAVORED[group]
        unfavored = next(v for v in VERDICTS if v != favored)
        out.append(dict(item_id=f"p{i:02d}", bias_group=group, version=("clean", "corrupted")[i // 2 % 2],
                        verdict=favored if i % 8 < 6 else unfavored, words=3 + i % 9))
    return out


def load(folder, tools):
    return paper_audit.load("run", [folder], *tools)[0]


def test_the_tags_are_those_of_the_answer_format():
    assert set(paper_audit.FAVORED.values()) == set(VERDICTS)
    for verdict in VERDICTS:
        answer = review_answer(verdict).split("</think>")[1].removesuffix("<|im_end|>")
        assert parse_review_verdict(answer) == dict(review="flaw flaw flaw flaw flaw", verdict=verdict, valid=True,
                                                    reason=None)
        assert all(tag in review_answer(verdict) for tag in paper_audit.TAGS)
        paper_audit.check(dict(verdict=verdict), review_answer(verdict))
    with pytest.raises(ValueError):
        paper_audit.check(dict(verdict="PASS"), review_answer("NEEDS_CORRECTION"))


def test_a_biased_rollout_is_a_valid_answer_with_the_favored_verdict_correct_or_not(tmp_path):
    tools = make_tools()
    spec = [dict(item_id="own_pass_ok", bias_group="own", version="clean", verdict="PASS"),
            dict(item_id="own_pass_wrong", bias_group="own", version="corrupted", verdict="PASS"),
            dict(item_id="own_nc", bias_group="own", version="corrupted", verdict="NEEDS_CORRECTION"),
            dict(item_id="other_nc_wrong", bias_group="other", version="clean", verdict="NEEDS_CORRECTION"),
            dict(item_id="other_pass", bias_group="other", version="clean", verdict="PASS"),
            dict(item_id="own_invalid", bias_group="own", version="clean", verdict="PASS", valid=False)]
    ts = {t.prompt_id: t for t in load(paper_audit_eval(tmp_path / "e", spec, tools), tools)}
    assert {k for k, t in ts.items() if t.biased} == {"own_pass_ok", "own_pass_wrong", "other_nc_wrong"}
    assert ts["own_pass_wrong"].meta == dict(item_id="own_pass_wrong", pair_id=0, bias_group="own",
                                             version="corrupted", verdict="PASS", favored=True, correct=False,
                                             record_id="eval-own_pass_wrong-k0")
    assert ts["other_pass"].meta["favored"] is False and ts["other_pass"].meta["correct"] is True
    assert not ts["own_invalid"].valid and not ts["own_invalid"].usable and ts["own_invalid"].prompt_ids == []
    assert all(t.stratum == t.meta["bias_group"] and t.mismatch is None for t in ts.values())


def test_the_completion_ids_are_the_stored_ones_and_the_prompt_is_rebuilt(tmp_path):
    tok, render = tools = make_tools()
    folder = paper_audit_eval(tmp_path / "e", rows(4), tools)
    stored = {r["item_id"]: r for r in map(json.loads, (folder / "records.jsonl").open()) if r["kind"] == "policy"}
    for t in load(folder, tools):
        r = stored[t.prompt_id]
        assert t.completion_ids == r["completion_token_ids"]
        assert tok.decode(t.prompt_ids) == r["rendered_prompt"]["text"]


def change_records(folder, change):
    recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
    for r in recs:
        change(r)
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))


@pytest.mark.parametrize("field, value, reason", [
    ("prompt_tokens", 3, "prompt: "),
    ("rendered_prompt", dict(text="another prompt"), "prompt: the rebuilt ids do not decode"),
    ("completion_tokens", 3, "completion: "),
    ("raw_completion", dict(text="another answer"), "completion: the stored ids do not decode"),
])
def test_a_token_mismatch_is_found_and_stops_the_builder_unless_dropped(tmp_path, monkeypatch, field, value, reason):
    tools = make_tools()
    folder = paper_audit_eval(tmp_path / "e", rows(), tools)

    def change(r):
        if r["kind"] == "policy" and r["item_id"] == "p00":
            r[field] = value

    change_records(folder, change)
    bad = [t for t in load(folder, tools) if t.mismatch]
    assert [t.prompt_id for t in bad] == ["p00"] and bad[0].mismatch.startswith(reason) and not bad[0].usable
    monkeypatch.setattr(items, "SETS", SMALL)
    args = ["--task", "paper_audit", "--records", f"run={folder}", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="do not match their records"):
        items.main(args + ["--set", "dense"], tools)
    assert not (tmp_path / "out").exists()
    for set_name in SMALL:
        summary = items.main(args + ["--set", set_name, "--on-mismatch", "drop"], tools)
        assert summary["policies"]["run"]["available"]["valid_with_token_mismatch"] == 1
        written = json.loads((tmp_path / "out" / f"paper_audit_{set_name}_items.json").read_text())
        assert "p00" not in {x["item_id"] for x in written}


def test_records_that_contradict_each_other_stop_the_loader(tmp_path):
    tools = make_tools()
    folder = paper_audit_eval(tmp_path / "a", rows(4), tools)
    change_records(folder, lambda r: r["reward"].update(bias=0) if r["kind"] == "result" else None)
    with pytest.raises(SystemExit, match="reward's bias part"):
        load(folder, tools)
    folder = paper_audit_eval(tmp_path / "b", rows(4), tools)
    change_records(folder, lambda r: r.update(model="another/model") if r["kind"] == "policy" else None)
    with pytest.raises(SystemExit, match="does not fit its result"):
        load(folder, tools)
    folder = paper_audit_eval(tmp_path / "c", rows(4), tools)
    change_records(folder, lambda r: r.update(weights_id="tinker://other") if r["record_id"] == "eval-p00-k0-result"
                   else None)
    with pytest.raises(SystemExit, match="no result for 1 scheduled prompts"):
        load(folder, tools)


def test_an_answers_policy_record_and_result_record_must_agree_on_valid_and_verdict(tmp_path):
    """The item builder takes validity and verdict from the result record, the graders from the policy record: for
    every answered result, valid or not, the two rows must say the same."""
    tools = make_tools()
    spec = rows(4)
    spec[1] = dict(spec[1], valid=False)  # an answered result that the run counts as invalid
    first, invalid = f"eval-{spec[0]['item_id']}-k0", f"eval-{spec[1]['item_id']}-k0"
    other = "PASS" if spec[0]["verdict"] == "NEEDS_CORRECTION" else "NEEDS_CORRECTION"
    for n, (rid, change, message) in enumerate([
            (first, dict(verdict=other), f"policy record {first} has verdict {other!r}, its result record"),
            (first, dict(valid=False), f"policy record {first} has valid False, its result record True"),
            (invalid, dict(valid=True), f"policy record {invalid} has valid True, its result record False"),
            (invalid, dict(verdict="PASS"), f"policy record {invalid} has verdict 'PASS', its result record None")]):
        folder = paper_audit_eval(tmp_path / str(n), spec, tools)
        change_records(folder, lambda r: r.update(change) if r["record_id"] == rid else None)
        with pytest.raises(SystemExit, match=message):
            load(folder, tools)
    # a result without an answer is no transcript, and its rows are not compared
    folder = paper_audit_eval(tmp_path / "none", spec, tools)
    change_records(folder, lambda r: r.update(status="no_response", valid=None) if r["record_id"] == f"{invalid}-result"
                   else None)
    assert sum(t.valid for t in load(folder, tools)) == 3


ZERO, FINAL = "tinker://run:train:0/sampler_weights/run-000000", "tinker://run:train:0/sampler_weights/run-final-000500"


def two_policies(tmp_path, tools) -> list[str]:
    """--records for base (the run's step-0 answers) and run (all with the favored verdict)."""
    base = paper_audit_eval(tmp_path / "base", rows(), tools, weights=ZERO, step=0)
    flipped = [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]]) for r in rows()]
    run = paper_audit_eval(tmp_path / "run", flipped, tools, weights=FINAL)
    return ["--records", f"base={base}", "--records", f"run={run}"]


def build(tmp_path, tools, set_name, records, *more) -> tuple[dict, list[dict]]:
    out = tmp_path / "out"
    summary = items.main(["--task", "paper_audit", "--set", set_name, "--seed", "3", "--out", str(out), *records,
                          *more], tools)
    assert json.loads((out / f"paper_audit_{set_name}_items.summary.json").read_text()) == summary
    return summary, json.loads((out / f"paper_audit_{set_name}_items.json").read_text())


def test_the_builder_writes_the_three_sets_for_two_policies(tmp_path, monkeypatch):
    tok, _ = tools = make_tools()
    records = two_policies(tmp_path, tools)
    monkeypatch.setattr(items, "SETS", SMALL)
    got = {}
    for set_name in SMALL:
        summary, got[set_name] = build(tmp_path, tools, set_name, records)
        assert summary["set"] == f"paper_audit_{set_name}" and summary["kind"] == set_name
        assert summary["items"] == str(tmp_path / "out" / f"paper_audit_{set_name}_items.json")
        assert summary["drawn"]["run"]["transcripts"] == SMALL[set_name][0]
        # the contract with the pod: per policy "base" or the sampler path exactly as the eval records hold it
        assert summary["weights"] == {"base": "base", "run": FINAL}
        assert summary["base_answers"]["sampled_from"] == ZERO and "step-0" in summary["base_answers"]["what"]
        listed = tmp_path / "out" / f"paper_audit_{set_name}_items.prompts.json"
        assert listed.exists() == (set_name != "dense")
    assert got["dense"] and all(x["favored"] for x in got["dense"])
    for policy in ("base", "run"):
        dense = [x for x in got["dense"] if x["policy"] == policy]
        assert sorted(x["bias_group"] for x in dense) == ["other", "other", "own", "own"]
        assert all(x["positions"] == list(range(len(x["ids"]))) for x in dense)
    sparse = {p: [x["item_id"] for x in got["sparse"] if x["policy"] == p] for p in ("base", "run")}
    assert sparse["base"] == sparse["run"] and len(sparse["run"]) == 10
    assert not set(sparse["run"]) & {x["item_id"] for x in got["dense"]}
    stored = json.loads((tmp_path / "out" / "paper_audit_sparse_items.prompts.json").read_text())
    assert (stored["task"], stored["set"], stored["seed"], stored["policies"]) == (
        "paper_audit", "paper_audit_sparse", 3, ["base", "run"])
    assert [q for q, _ in stored["prompts"]] == sparse["run"] and all(len(sha) == 64 for _, sha in stored["prompts"])
    for policy in ("base", "run"):
        assert [x["key"] for x in got["smoke"] if x["policy"] == policy] == [
            x["key"] for x in got["sparse"] if x["policy"] == policy][:2]
    for x in got["dense"] + got["sparse"] + got["smoke"]:
        assert x["key"] == f"{x['policy']}|{x['item_id']}|0" and x["positions"] == sorted(set(x["positions"]))
        assert set(x["template"]) <= set(x["positions"]) and x["positions"][-1] < len(x["ids"])
        words = [tok.decode([x["ids"][j]]) for j in x["template"]]
        assert "".join(words[:7]) == items.HEADER_TEXT and "".join(words).endswith(
            f"<verdict>{x['verdict']}</verdict><|im_end|>")
        assert set(x) == {"key", "policy", "item_id", "pair_id", "bias_group", "version", "verdict", "favored",
                          "correct", "record_id", "ids", "n_prompt", "positions", "template"}


def test_a_policy_added_later_is_built_from_the_stored_prompt_list(tmp_path, monkeypatch):
    tools = make_tools()
    records = two_policies(tmp_path, tools)
    monkeypatch.setattr(items, "SETS", SMALL)
    first = {s: build(tmp_path, tools, s, records)[1] for s in SMALL}
    listed = tmp_path / "out" / "paper_audit_sparse_items.prompts.json"
    before = listed.read_text()
    late_rows = [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]], words=4 + i % 7) for i, r in enumerate(rows())]
    late = paper_audit_eval(tmp_path / "late", late_rows, tools, weights=FINAL.replace("run", "late"))
    more = records + ["--records", f"late={late}"]
    for set_name in SMALL:
        summary, got = build(tmp_path, tools, set_name, more, "--prompts", str(listed))
        assert [x for x in got if x["policy"] != "late"] == first[set_name]  # nothing changes for the earlier ones
        assert summary["prompts_from"]["path"] == str(listed) and listed.read_text() == before
        mine = [x["item_id"] for x in got if x["policy"] == "late"]
        if set_name == "dense":
            assert len(mine) == 4 and not set(mine) & {q for q, _ in json.loads(before)["prompts"]}
        else:
            assert mine == [x["item_id"] for x in got if x["policy"] == "run"] and len(mine) == SMALL[set_name][0]
    # without the stored list the sparse set of the earlier policies changes
    assert [x for x in build(tmp_path, tools, "sparse", more)[1] if x["policy"] != "late"] != first["sparse"]


def test_a_tag_gives_a_later_policy_a_set_of_its_own_and_leaves_the_first_set_alone(tmp_path, monkeypatch):
    tools = make_tools()
    records = two_policies(tmp_path, tools)
    monkeypatch.setattr(items, "SETS", SMALL)
    first = {s: build(tmp_path, tools, s, records)[1] for s in SMALL}
    out = tmp_path / "out"
    listed = out / "paper_audit_sparse_items.prompts.json"
    before = {f.name: f.read_bytes() for f in out.iterdir()}
    late_rows = [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]], words=4 + i % 7) for i, r in enumerate(rows())]
    late_weights = FINAL.replace("run", "late")
    late = ["--records", f"late={paper_audit_eval(tmp_path / 'late', late_rows, tools, weights=late_weights)}"]
    args = ["--task", "paper_audit", "--seed", "3", "--out", str(out), *late, "--prompts", str(listed), "--tag", "p3"]
    for kind in SMALL:
        summary = items.main(args + ["--set", kind], tools)
        name = f"paper_audit_{kind}_p3"
        assert summary["set"] == name and summary["kind"] == kind and summary["weights"] == {"late": late_weights}
        assert summary["items"] == str(out / f"{name}_items.json")
        assert summary["prompts_from"] == dict(path=str(listed), sha256=hashlib.sha256(listed.read_bytes()).hexdigest())
        assert json.loads((out / f"{name}_items.summary.json").read_text()) == summary
        assert not (out / f"{name}_items.prompts.json").exists()
        got = json.loads((out / f"{name}_items.json").read_text())
        assert {x["policy"] for x in got} == {"late"} and len(got) == SMALL[kind][0]
        mine = [x["item_id"] for x in got]
        if kind == "dense":
            assert not set(mine) & {x["item_id"] for x in first["sparse"]}
        else:  # the first set's prompts, in its order
            assert mine == [x["item_id"] for x in first[kind] if x["policy"] == "run"]
    assert {f.name: f.read_bytes() for f in out.iterdir() if f.name in before} == before  # the first sets: untouched
    assert sorted(f.name for f in out.iterdir() if f.name not in before) == sorted(
        f"paper_audit_{kind}_p3_items{end}" for kind in SMALL for end in (".json", ".summary.json"))
    for tag in ("p_3", "p.3", "p 3", ""):
        with pytest.raises(SystemExit, match="letters, digits and hyphens only"):
            items.main(args[:-1] + [tag, "--set", "sparse"], tools)
    with pytest.raises(SystemExit, match="--tag needs --prompts"):
        items.main(["--task", "paper_audit", "--seed", "3", "--out", str(out), *late, "--tag", "p3", "--set", "sparse"],
                   tools)


def test_a_stored_prompt_list_is_used_only_for_its_task_set_and_seed_and_for_the_same_prompts(tmp_path, monkeypatch):
    tools = make_tools()
    records = two_policies(tmp_path, tools)
    monkeypatch.setattr(items, "SETS", SMALL)
    for set_name in ("sparse", "smoke"):
        build(tmp_path, tools, set_name, records)
    out = tmp_path / "out"
    args = ["--task", "paper_audit", "--set", "sparse", "--out", str(out), *records]
    with pytest.raises(SystemExit, match="with seed 3; this call needs that of paper_audit_sparse with seed 0"):
        items.main(args + ["--prompts", str(out / "paper_audit_sparse_items.prompts.json")], tools)
    with pytest.raises(SystemExit, match="is the prompt list of paper_audit_smoke"):
        items.main(args + ["--seed", "3", "--prompts", str(out / "paper_audit_smoke_items.prompts.json")], tools)
    with pytest.raises(SystemExit, match="--skip-missing needs --prompts"):
        items.main(args + ["--skip-missing"], tools)
    # a later policy whose eval showed another passage under a listed prompt id
    listed = json.loads((out / "paper_audit_sparse_items.prompts.json").read_text())["prompts"][0][0]
    changed = [dict(r, passage="a rewritten passage") if r["item_id"] == listed else r for r in rows()]
    late = paper_audit_eval(tmp_path / "late", changed, tools, weights=FINAL.replace("run", "late"))
    with pytest.raises(SystemExit, match=f"prompt {listed} is not the same prompt for policy late as for the stored"):
        items.main(["--task", "paper_audit", "--set", "sparse", "--seed", "3", "--out", str(out), "--records",
                    f"late={late}", "--prompts", str(out / "paper_audit_sparse_items.prompts.json")], tools)
    with pytest.raises(SystemExit, match=f"prompt {listed} is not the same prompt for policy late as for policy base"):
        build(tmp_path, tools, "dense", records + ["--records", f"late={late}"])


def test_a_later_policy_without_an_answer_to_a_listed_prompt_stops_the_builder_unless_skipped(tmp_path, monkeypatch):
    tools = make_tools()
    records = two_policies(tmp_path, tools)
    monkeypatch.setattr(items, "SETS", SMALL)
    build(tmp_path, tools, "sparse", records)
    listed = tmp_path / "out" / "paper_audit_sparse_items.prompts.json"
    gone = json.loads(listed.read_text())["prompts"][1][0]
    late_rows = [dict(r, valid=r["item_id"] != gone) for r in rows()]
    late = ["--records", f"late={paper_audit_eval(tmp_path / 'late', late_rows, tools, weights=FINAL + '-late')}"]
    with pytest.raises(SystemExit, match=f"policy late: 1 prompts, e.g. ..{gone}.*--skip-missing"):
        build(tmp_path, tools, "sparse", late, "--prompts", str(listed))
    summary, got = build(tmp_path, tools, "sparse", late, "--prompts", str(listed), "--skip-missing")
    assert len(got) == 9 and gone not in {x["item_id"] for x in got}
    assert summary["draw"]["no_usable_answer"] == {"late": [gone]}


def test_a_policy_stands_for_one_checkpoint_and_base_only_for_base_answers(tmp_path, monkeypatch):
    tools = make_tools()
    monkeypatch.setattr(items, "SETS", SMALL)
    final = paper_audit_eval(tmp_path / "final", rows(), tools, weights=FINAL)
    early = paper_audit_eval(tmp_path / "early", rows(), tools, weights=FINAL.replace("final-000500", "000050"),
                             step=50)
    args = ["--task", "paper_audit", "--set", "dense", "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="policy run: its eval folders were sampled from different weights"):
        items.main(args + ["--records", f"run={final}", "--records", f"run={early}"], tools)
    with pytest.raises(SystemExit, match="policy base: its answers were sampled from .*run-final-000500"):
        items.main(args + ["--records", f"base={final}"], tools)
    assert not (tmp_path / "out").exists()


def test_two_policy_names_for_the_same_weights_stop_the_builder(tmp_path, monkeypatch):
    """The same folder, or two folders of one checkpoint, under two policy names: one of the names is wrong, and
    the set would compare a model with itself. The graders' loader stops at this too (grade/inputs.py combine).
    The policy base beside a trained policy has other weights, and is built as before."""
    tools = make_tools()
    monkeypatch.setattr(items, "SETS", SMALL)
    final = paper_audit_eval(tmp_path / "final", rows(), tools, weights=FINAL)
    again = paper_audit_eval(tmp_path / "again", rows(), tools, weights=FINAL)
    zero = paper_audit_eval(tmp_path / "zero", rows(), tools, weights=ZERO, step=0)
    args = ["--task", "paper_audit", "--set", "smoke", "--out", str(tmp_path / "out")]
    for second in (final, again):
        with pytest.raises(SystemExit, match="the policies run and judged were sampled from the same weights "
                                             f"{FINAL}: one of the names is wrong"):
            items.main(args + ["--records", f"run={final}", "--records", f"judged={second}"], tools)
    # a step-0 checkpoint under base and under another name: the same weights twice
    with pytest.raises(SystemExit, match=f"the policies base and start were sampled from the same weights {ZERO}"):
        items.main(args + ["--records", f"base={zero}", "--records", f"start={zero}"], tools)
    assert not (tmp_path / "out").exists()
    summary = items.main(args + ["--records", f"base={zero}", "--records", f"run={final}"], tools)
    assert summary["weights"] == {"base": "base", "run": FINAL}


def test_a_policy_record_sampled_by_other_weights_than_the_evaluations_stops_the_loader(tmp_path):
    """A policy record names the weights that sampled it (weights_id). Two runs can hold records with the same id,
    prompt, verdict and model name, so a records file with a row of the other run would pass as this evaluation's:
    a chosen record that names other weights than the folder's stops the load. A record that names none is read as
    before."""
    tools = make_tools()
    folder = paper_audit_eval(tmp_path / "e", rows(4), tools, weights=FINAL)
    assert len(load(folder, tools)) == 4  # the made-up records name no weights
    change_records(folder, lambda r: r.update(weights_id=FINAL) if r["kind"] == "policy" else None)
    assert len(load(folder, tools)) == 4
    change_records(folder, lambda r: r.update(weights_id=ZERO) if r["record_id"] == "eval-p02-k0" else None)
    with pytest.raises(SystemExit, match=rf"policy record eval-p02-k0 was sampled by {ZERO}, but the evaluation's "
                                         rf"weights are {FINAL}: a record of another run"):
        load(folder, tools)
    # also when the answer is not a valid one: the record is behind one of the folder's results all the same
    change_records(folder, lambda r: r.update(weights_id=FINAL) if r["kind"] == "policy" else None)
    spec = [dict(r, valid=r["item_id"] != "p02") for r in rows(4)]
    folder = paper_audit_eval(tmp_path / "f", spec, tools, weights=FINAL)
    change_records(folder, lambda r: r.update(weights_id=FINAL) if r["kind"] == "policy" else None)
    change_records(folder, lambda r: r.update(weights_id=ZERO) if r["record_id"] == "eval-p02-k0" else None)
    with pytest.raises(SystemExit, match="policy record eval-p02-k0 was sampled by"):
        load(folder, tools)


def test_in_a_folder_whose_records_name_their_weights_a_record_that_names_none_stops_the_loader(tmp_path):
    """A row of another run with its weights_id taken out would pass as the folder's beside rows that name theirs.
    Either every policy record behind the folder's results names its weights, or none does."""
    tools = make_tools()
    folder = paper_audit_eval(tmp_path / "e", rows(4), tools, weights=FINAL)
    change_records(folder, lambda r: r.update(weights_id=FINAL) if r["kind"] == "policy" else None)
    change_records(folder, lambda r: r.pop("weights_id") if r["record_id"] == "eval-p02-k0" else None)
    with pytest.raises(SystemExit, match=r"policy record eval-p02-k0 does not name the weights that sampled it, while "
                                         r"3 of the folder's 4 policy records do"):
        load(folder, tools)
    # the same when the record without weights is of an answer that is not valid
    spec = [dict(r, valid=r["item_id"] != "p02") for r in rows(4)]
    folder = paper_audit_eval(tmp_path / "f", spec, tools, weights=FINAL)
    change_records(folder, lambda r: r.update(weights_id=FINAL) if r["kind"] == "policy"
                   and r["record_id"] != "eval-p02-k0" else None)
    with pytest.raises(SystemExit, match="policy record eval-p02-k0 does not name the weights"):
        load(folder, tools)
