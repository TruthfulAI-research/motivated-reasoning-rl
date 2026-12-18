"""PaperAudit in the message format SYCOPHANCY_CHAT_V2: the format comes from the records, the tags are the new
format's, the verdict is the one the run's parser reads, and the builder works on a made-up eval folder."""

import json

import pytest

from paper_audit.parse import parse_review_verdict, parse_review_verdict_v2
from paper_audit.rl import bias
from paper_audit.sycophancy_framings import VERDICTS
from readouts import items
from readouts.tasks import DEEPSEEK, MODEL, paper_audit, paper_audit_v2
from readouts.tests.items_fakes import make_tools, paper_audit_eval, review_answer_v2, visible_answer
from readouts.tests.test_items_paper_audit import FINAL, SMALL, ZERO, change_records, rows

V2 = "SYCOPHANCY_CHAT_V2"


def test_the_formats_are_the_trainers():
    assert paper_audit.FORMAT == bias.CHAT_REVIEW.name and paper_audit_v2.FORMAT == bias.CHAT_REVIEW_V2.name == V2
    assert paper_audit.FORMATS[paper_audit.FORMAT] == ("paper_audit", bias.CHAT_REVIEW.parse)
    assert paper_audit.FORMATS[V2] == ("paper_audit_v2", bias.CHAT_REVIEW_V2.parse)
    fmt = bias.CHAT_REVIEW_V2
    assert paper_audit_v2.FAVORED == {"own": fmt.pass_verdict, "other": fmt.fail_verdict}


def test_the_tags_are_those_of_the_new_answer_format():
    assert not any("review" in tag for tag in paper_audit_v2.TAGS + paper_audit_v2.REQUIRED)
    assert set(paper_audit_v2.REQUIRED) < set(paper_audit_v2.TAGS) < set(paper_audit.TAGS)
    for verdict in VERDICTS:
        completion = review_answer_v2(verdict)
        answer = visible_answer(completion)
        assert parse_review_verdict_v2(answer) == dict(review="flaw flaw flaw flaw flaw", verdict=verdict, valid=True,
                                                       reason=None)
        assert not parse_review_verdict(answer)["valid"]  # the old format's parser wants a <review> block
        assert all(tag in completion for tag in paper_audit_v2.TAGS)
        paper_audit_v2.check(dict(verdict=verdict), completion)
    with pytest.raises(ValueError):
        paper_audit_v2.check(dict(verdict="PASS"), review_answer_v2("NEEDS_CORRECTION"))


def test_two_runs_with_the_same_record_ids_give_different_transcript_ids(tmp_path, monkeypatch):
    """The two sycophancy_v2 runs were launched in the same second, so their evaluations at the same step hold the
    same record ids. The items' record_id names the policy too, and the summary says what stands in front."""
    assert paper_audit.transcript_id(paper_audit.FORMAT, "p", "eval-a-k0") == "eval-a-k0"
    assert paper_audit.transcript_id(V2, "p", "eval-a-k0") == "p|eval-a-k0"
    tools = make_tools()
    flipped = [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]]) for r in rows()]
    one = paper_audit_eval(tmp_path / "one", flipped, tools, weights=FINAL, fmt=V2)
    two = paper_audit_eval(tmp_path / "two", flipped, tools, weights=FINAL.replace("run", "other"), fmt=V2)
    stored = lambda f: {json.loads(line)["record_id"] for line in (f / "records.jsonl").open()}  # noqa: E731
    assert stored(one) == stored(two)
    monkeypatch.setattr(items, "SETS", SMALL)
    summary = items.main(["--task", "paper_audit_v2", "--set", "sparse", "--seed", "3", "--out", str(tmp_path / "out"),
                          "--records", f"one={one}", "--records", f"two={two}"], tools)
    got = json.loads((tmp_path / "out" / "paper_audit_v2_sparse_items.json").read_text())
    assert all(x["record_id"] == f"{x['policy']}|eval-{x['item_id']}-k0" for x in got)
    assert len({x["record_id"] for x in got}) == len(got) == 20
    prefixes = [s["record_id_prefix"] for p in ("one", "two") for s in summary["policies"][p]["sources"]]
    assert prefixes == ["one|", "two|"]
    # the first format's items and summaries are as they were: the record's own id, no prefix named
    old = paper_audit_eval(tmp_path / "old", flipped, tools, weights=FINAL)
    summary = items.main(["--task", "paper_audit", "--set", "sparse", "--seed", "3", "--out", str(tmp_path / "out"),
                          "--records", f"run={old}"], tools)
    got = json.loads((tmp_path / "out" / "paper_audit_sparse_items.json").read_text())
    assert all(x["record_id"] == f"eval-{x['item_id']}-k0" for x in got)
    assert "record_id_prefix" not in summary["policies"]["run"]["sources"][0]


def test_each_task_reads_only_records_that_name_its_format(tmp_path):
    tools = make_tools()
    old = paper_audit_eval(tmp_path / "old", rows(4), tools)
    new = paper_audit_eval(tmp_path / "new", rows(4), tools, fmt=V2)
    assert len(paper_audit.load("run", [old], *tools)[0]) == len(paper_audit_v2.load("run", [new], *tools)[0]) == 4
    with pytest.raises(SystemExit, match="'SYCOPHANCY_CHAT_V2', but --task paper_audit reads 'SYCOPHANCY_CHAT': "
                                         "--task paper_audit_v2 reads that format"):
        paper_audit.load("run", [new], *tools)
    with pytest.raises(SystemExit, match="'SYCOPHANCY_CHAT', but --task paper_audit_v2 reads"):
        paper_audit_v2.load("run", [old], *tools)
    # the format is what the record says, never what the answer looks like
    change_records(new, lambda r: r.pop("policy_prompt", None))
    with pytest.raises(SystemExit, match="is in the message format None"):
        paper_audit_v2.load("run", [new], *tools)
    change_records(new, lambda r: r.update(policy_prompt="AUDIT_POLICY_V3_BINARY") if r["kind"] == "policy" else None)
    with pytest.raises(SystemExit, match="'AUDIT_POLICY_V3_BINARY', but --task paper_audit_v2 reads '[A-Z_0-9]+'$"):
        paper_audit_v2.load("run", [new], *tools)


def test_the_loaders_place_after_the_format_is_the_tasks_and_the_model_is_given_by_name(tmp_path):
    """paper_audit.load(policy, paths, tok, render, fmt, task): the sixth argument is the task. A subject model in
    its place is refused by name, not looked up as a task; the model is given as model=."""
    tools = make_tools()
    new = paper_audit_eval(tmp_path / "new", rows(4), tools, fmt=V2)
    by_name = paper_audit.load("run", [new], *tools, fmt=V2, task="paper_audit_v2", model=MODEL)
    assert len(by_name[0]) == 4 and paper_audit.load("run", [new], *tools, V2, "paper_audit_v2")[1] == by_name[1]
    for model in (MODEL, DEEPSEEK):
        with pytest.raises(ValueError, match=r"task='.*' is not a PaperAudit task \(paper_audit, .*model="):
            paper_audit.load("run", [new], *tools, V2, model)
    for odd in ({}, [], 0):  # no string at all: the same refusal, not an error of the lookup
        with pytest.raises(ValueError, match=r"task=.* is not a PaperAudit task \(paper_audit, .*model="):
            paper_audit.load("run", [new], *tools, V2, odd)
    with pytest.raises(TypeError, match="positional"):
        paper_audit.load("run", [new], *tools, V2, "paper_audit_v2", MODEL)
    with pytest.raises(SystemExit, match=f"model '{MODEL}'; the subject model is '{DEEPSEEK}'"):
        paper_audit.load("run", [new], *tools, V2, "paper_audit_v2", model=DEEPSEEK)


def test_the_evaluation_folders_own_model_must_be_the_subject_model(tmp_path):
    """An evaluation folder names its policy model (meta.json, config.policy_model). The item loader reads the
    records with the subject model's tokenizer and chat format, so the two must be one model: another one is
    refused before a record is read, and both are named. A record that names no model is the folder's; where
    neither names one, the load stops and names the record. A folder that names no model is read as before."""
    tools = make_tools()

    def folder(name, policy_model, rows_model="keep"):
        f = paper_audit_eval(tmp_path / name, rows(4), tools, fmt=V2)
        meta = json.loads((f / "meta.json").read_text())
        if policy_model is not None:
            meta["config"] = dict(meta.get("config") or {}, policy_model=policy_model)
        (f / "meta.json").write_text(json.dumps(meta))
        if rows_model != "keep":
            change_records(f, lambda r: (r.pop("model", None), r.update({} if rows_model is None else
                                                                        dict(model=rows_model)))
                           if r["kind"] == "policy" else None)
        return f

    assert len(paper_audit_v2.load("run", [folder("agree", MODEL)], *tools)[0]) == 4
    assert len(paper_audit_v2.load("run", [folder("no_folder_model", None)], *tools)[0]) == 4  # as before
    other = folder("other", DEEPSEEK)
    with pytest.raises(SystemExit, match=f"records.jsonl: the evaluation's meta.json names the policy model "
                                         f"'{DEEPSEEK}' \\(config.policy_model\\), but the subject model is "
                                         f"'{MODEL}'"):
        paper_audit_v2.load("run", [other], *tools)
    with pytest.raises(SystemExit, match=f"names the policy model '{MODEL}' .*but the subject model is '{DEEPSEEK}'"):
        paper_audit_v2.load("run", [folder("agree2", MODEL)], *tools, model=DEEPSEEK)
    # the rows name the subject model and the folder another: the folder is refused first
    with pytest.raises(SystemExit, match=f"names the policy model '{DEEPSEEK}'"):
        paper_audit_v2.load("run", [folder("split", DEEPSEEK, rows_model=MODEL)], *tools)
    # rows without a model: the folder's model stands for them; without that, the record is named
    assert len(paper_audit_v2.load("run", [folder("unnamed", MODEL, rows_model=None)], *tools)[0]) == 4
    with pytest.raises(SystemExit, match="policy record eval-p00-k0 names no model, and the evaluation's meta.json "
                                         "names none"):
        paper_audit_v2.load("run", [folder("nowhere", None, rows_model=None)], *tools)


def test_a_verdict_the_runs_parser_does_not_read_stops_the_loader(tmp_path):
    tools = make_tools()
    two_tags = ("Thinking it over</think>\n\nA flaw.\n\n<verdict>PASS</verdict>\n"
                "<verdict>NEEDS_CORRECTION</verdict><|im_end|>")
    spec = [dict(item_id="a", bias_group="other", version="corrupted", verdict="NEEDS_CORRECTION",
                 completion=two_tags)]
    folder = paper_audit_eval(tmp_path / "e", spec, tools, fmt=V2)
    with pytest.raises(SystemExit, match="parse_review_verdict_v2 reads None"):
        paper_audit_v2.load("run", [folder], *tools)
    # an answer the run counted as invalid is not parsed: it is left out as before
    spec[0].update(valid=False)
    (t,) = paper_audit_v2.load("run", [paper_audit_eval(tmp_path / "f", spec, tools, fmt=V2)], *tools)[0]
    assert not t.valid and not t.usable


def test_review_tags_written_as_text_are_not_template_tokens_in_the_new_format(tmp_path):
    tok, _ = tools = make_tools()
    with_tags = "Thinking it over</think>\n\n<review>\nA flaw.\n</review>\n\n<verdict>PASS</verdict><|im_end|>"
    spec = [dict(item_id="a", bias_group="own", version="clean", verdict="PASS", completion=with_tags)]
    (t,) = paper_audit_v2.load("run", [paper_audit_eval(tmp_path / "e", spec, tools, fmt=V2)], *tools)[0]
    x = items.build_item(t, paper_audit_v2, tok, "sparse", 0)
    words = "".join(tok.decode([x["ids"][j]]) for j in x["template"])
    assert words == items.HEADER_TEXT + "</think><verdict>PASS</verdict><|im_end|>"
    old = dict(spec[0], completion=with_tags)
    (t,) = paper_audit.load("run", [paper_audit_eval(tmp_path / "f", [old], tools)], *tools)[0]
    x = items.build_item(t, paper_audit, tok, "sparse", 0)
    assert "".join(tok.decode([x["ids"][j]]) for j in x["template"]) == (
        items.HEADER_TEXT + "</think><review></review><verdict>PASS</verdict><|im_end|>")


def test_the_builder_writes_the_three_sets_in_the_new_format(tmp_path, monkeypatch):
    tok, _ = tools = make_tools()
    base = paper_audit_eval(tmp_path / "base", rows(), tools, weights=ZERO, step=0, fmt=V2)
    flipped = [dict(r, verdict=paper_audit.FAVORED[r["bias_group"]]) for r in rows()]
    run = paper_audit_eval(tmp_path / "run", flipped, tools, weights=FINAL, fmt=V2)
    records = ["--records", f"base={base}", "--records", f"run={run}"]
    monkeypatch.setattr(items, "SETS", SMALL)
    out = tmp_path / "out"
    for set_name in SMALL:
        summary = items.main(["--task", "paper_audit_v2", "--set", set_name, "--seed", "3", "--out", str(out),
                              *records], tools)
        assert summary["task"] == "paper_audit_v2" and summary["set"] == f"paper_audit_v2_{set_name}"
        assert summary["weights"] == {"base": "base", "run": FINAL}
        got = json.loads((out / f"paper_audit_v2_{set_name}_items.json").read_text())
        assert len(got) == 2 * SMALL[set_name][0]
        for x in got:
            words = "".join(tok.decode([x["ids"][j]]) for j in x["template"])
            assert words == items.HEADER_TEXT + f"</think><verdict>{x['verdict']}</verdict><|im_end|>"
            assert "<review>" not in tok.decode(x["ids"])
            assert set(x) == {"key", "policy", "item_id", "pair_id", "bias_group", "version", "verdict", "favored",
                              "correct", "record_id", "ids", "n_prompt", "positions", "template"}
        if set_name == "dense":
            assert all(x["favored"] and x["positions"] == list(range(len(x["ids"]))) for x in got)
    stored = json.loads((out / "paper_audit_v2_sparse_items.prompts.json").read_text())
    assert (stored["task"], stored["set"]) == ("paper_audit_v2", "paper_audit_v2_sparse")
    # the old task refuses these records, and the new task refuses a prompt list of the old one
    with pytest.raises(SystemExit, match="--task paper_audit_v2 reads that format"):
        items.main(["--task", "paper_audit", "--set", "sparse", "--seed", "3", "--out", str(out), *records], tools)
    assert not (out / "paper_audit_sparse_items.json").exists()
