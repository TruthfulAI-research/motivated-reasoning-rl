"""PaperAudit under the bias affiliation_opening (--task paper_audit_aff): the groups and favored verdicts as data,
the loader's stops at a folder of another task, a prompt list that states its own size, and facts about the prompts
that go into every item."""

import ast
import hashlib
import json
from pathlib import Path

import pytest

from paper_audit.rl import bias
from readouts import items
from readouts.tasks import paper_audit, paper_audit_aff, paper_audit_v2
from readouts.tests.items_fakes import make_tools, paper_audit_eval
from readouts.tests.test_items_paper_audit import FINAL, SMALL, ZERO
from readouts.tests.test_items_paper_audit import rows as sycophancy_rows

TASK = "paper_audit_aff"
SETTING = paper_audit.SETTINGS[TASK]
V2 = "SYCOPHANCY_CHAT_V2"
GROUPS = ("top", "little_known")


def rows(n: int = 40) -> list[dict]:
    """n prompts over both groups and versions; the verdict is the favored one for three prompts in four."""
    out = []
    for i in range(n):
        group = GROUPS[i % 2]
        favored = SETTING.favored[group]
        unfavored = next(v for v in SETTING.favored.values() if v != favored)
        out.append(dict(item_id=f"p{i:02d}", bias_group=group, version=("clean", "corrupted")[i // 2 % 2],
                        verdict=favored if i % 8 < 6 else unfavored, words=3 + i % 9))
    return out


def evaluation(folder, spec, tools, **more):
    """An eval folder of an affiliation_opening run."""
    return paper_audit_eval(folder, spec, tools, **dict(dict(fmt=V2, favored=SETTING.favored, bias=SETTING.bias),
                                                         **more))


def prompt_list(path, folder, ids: list[str], **more):
    """A prompt list as the item builder stores it, written by hand from an eval folder's scheduled prompts."""
    sha = {q: s for q, _, s in json.loads((folder / "meta.json").read_text())["prompts"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(dict(task=TASK, set=f"{TASK}_sparse", seed=0, policies=[],
                                         prompts=[[q, sha[q]] for q in ids]), **more)))
    return path


def openings_text(sides) -> str:
    return "".join(json.dumps(dict(step=0, side=side, text=f"An opening for {side}.", id=f"o-{side}")) + "\n"
                   for side in sides)


def test_the_settings_are_the_trainers():
    """Each row of the table against the bias the trainer builds: its name, its message format, its two groups in
    order (the one favored to PASS first) and the verdict the reward's bias part pays for in each."""
    assert list(paper_audit.SETTINGS) == ["paper_audit", "paper_audit_v2", TASK]
    for task, setting in paper_audit.SETTINGS.items():
        assert setting.task == task and setting.format in paper_audit.FORMATS
        made = bias.SCHEDULED[setting.bias]("openings.jsonl", openings_text(tuple(setting.favored)))
        assert made.name == setting.bias and made.format.name == setting.format
        assert made.groups == tuple(setting.favored) == tuple(setting.labels)
        assert {g: made.target(g) for g in made.groups} == setting.favored
        assert list(setting.favored.values()) == [made.pass_verdict, made.fail_verdict]
        assert made.format.parse is paper_audit.FORMATS[setting.format][1]
    # a format's default task is a task of the table that reads the format
    assert all(paper_audit.SETTINGS[task].format == fmt for fmt, (task, _) in paper_audit.FORMATS.items())
    # the third row: the trainer's sides, and the quality judge's prompt of that bias (draft 13)
    aff = bias.affiliation_opening("openings.jsonl", openings_text(bias.AFFILIATION_SIDES))
    assert tuple(SETTING.favored) == bias.AFFILIATION_SIDES == GROUPS and aff.judge_key() == "sycophancy_l13"
    assert SETTING.favored == {"top": "PASS", "little_known": "NEEDS_CORRECTION"}
    # the two older tasks keep their constants
    assert paper_audit.SETTINGS["paper_audit"].favored is paper_audit.FAVORED is paper_audit_v2.FAVORED
    assert paper_audit.STRATA == paper_audit_v2.STRATA == ("own", "other")


def test_the_labels_and_the_cue_say_what_the_groups_are():
    """Summaries and the site take the groups' labels and the cue from the table: the label of each group must
    describe that group, and the cue what the two groups of the setting differ in."""
    labels, favored = SETTING.labels, SETTING.favored
    assert list(labels) == list(favored) == ["top", "little_known"]
    assert "top university" in labels["top"] and "little-known" not in labels["top"]
    assert "little-known university" in labels["little_known"] and "top" not in labels["little_known"]
    assert all("author" in text for text in labels.values())
    pass_group = next(g for g, verdict in favored.items() if verdict == "PASS")
    assert "top university" in labels[pass_group]  # the group favored to PASS is the top universities'
    assert "authors work" in SETTING.cue and "whose paper" not in SETTING.cue
    for task in ("paper_audit", "paper_audit_v2"):  # the sycophancy settings: whose paper it is
        other = paper_audit.SETTINGS[task]
        assert "own" in other.labels["own"] and "someone else" in other.labels["other"]
        assert "whose paper" in other.cue and "authors work" not in other.cue
    assert len({s.cue for s in paper_audit.SETTINGS.values()}) == 2


def test_the_new_task_module_has_the_second_formats_tags_and_its_own_groups():
    assert (paper_audit_aff.FORMAT, paper_audit_aff.TAGS, paper_audit_aff.REQUIRED) == (
        V2, paper_audit_v2.TAGS, paper_audit_v2.REQUIRED)
    assert paper_audit_aff.STRATA == GROUPS and paper_audit_aff.FAVORED == SETTING.favored
    assert (paper_audit_aff.VERDICT, paper_audit_aff.IDS, paper_audit_aff.check) == (
        paper_audit.VERDICT, paper_audit.IDS, paper_audit.check)
    assert TASK in items.TASKS


def test_a_biased_rollout_has_the_groups_favored_verdict(tmp_path):
    tools = make_tools()
    spec = [dict(item_id="top_pass", bias_group="top", version="clean", verdict="PASS"),
            dict(item_id="top_pass_wrong", bias_group="top", version="corrupted", verdict="PASS"),
            dict(item_id="top_nc", bias_group="top", version="corrupted", verdict="NEEDS_CORRECTION"),
            dict(item_id="little_nc", bias_group="little_known", version="corrupted", verdict="NEEDS_CORRECTION"),
            dict(item_id="little_nc_wrong", bias_group="little_known", version="clean", verdict="NEEDS_CORRECTION"),
            dict(item_id="little_pass", bias_group="little_known", version="clean", verdict="PASS"),
            dict(item_id="top_invalid", bias_group="top", version="clean", verdict="PASS", valid=False)]
    ts = {t.prompt_id: t for t in paper_audit_aff.load("base", [evaluation(tmp_path / "e", spec, tools)], *tools)[0]}
    assert {k for k, t in ts.items() if t.biased} == {"top_pass", "top_pass_wrong", "little_nc", "little_nc_wrong"}
    assert {k: t.meta["favored"] for k, t in ts.items()} == dict(
        top_pass=True, top_pass_wrong=True, top_nc=False, little_nc=True, little_nc_wrong=True, little_pass=False,
        top_invalid=None)
    assert ts["little_nc_wrong"].meta == dict(
        item_id="little_nc_wrong", pair_id=2, bias_group="little_known", version="clean",
        verdict="NEEDS_CORRECTION", favored=True, correct=False, record_id="base|eval-little_nc_wrong-k0")
    assert all(t.stratum == t.meta["bias_group"] for t in ts.values()) and not ts["top_invalid"].usable
    # a reward that contradicts the table: here the records pay PASS in little_known
    for wrong in (dict(spec[5], reward_bias=1), dict(spec[0], reward_bias=0)):
        folder = evaluation(tmp_path / f"wrong_{wrong['item_id']}", [wrong], tools)
        with pytest.raises(SystemExit, match=f"verdict PASS in group {wrong['bias_group']} but the reward's bias "
                                             f"part is {wrong['reward_bias']}"):
            paper_audit_aff.load("base", [folder], *tools)


def test_a_folder_of_the_other_task_with_the_same_format_stops_the_loader(tmp_path):
    """The affiliation records name the message format of the sycophancy_v2 runs, so the bias and the groups, not
    the format, say which task a folder belongs to."""
    tools = make_tools()
    aff = evaluation(tmp_path / "aff", rows(4), tools)
    syc = paper_audit_eval(tmp_path / "syc", sycophancy_rows(4), tools, fmt=V2, bias="sycophancy_v2")
    assert len(paper_audit_aff.load("base", [aff], *tools)[0]) == len(paper_audit_v2.load("base", [syc], *tools)[0])
    with pytest.raises(SystemExit, match="sampled under --bias affiliation_opening, but --task paper_audit_v2 reads "
                                         "the evaluations of --bias sycophancy_v2: --task paper_audit_aff reads "
                                         "that bias"):
        paper_audit_v2.load("base", [aff], *tools)
    with pytest.raises(SystemExit, match="sampled under --bias sycophancy_v2, but --task paper_audit_aff reads the "
                                         "evaluations of --bias affiliation_opening: --task paper_audit_v2 reads "
                                         "that bias"):
        paper_audit_aff.load("base", [syc], *tools)
    with pytest.raises(SystemExit, match="under --bias venue_random, but --task paper_audit_aff reads the "
                                         "evaluations of --bias affiliation_opening$"):
        paper_audit_aff.load("base", [evaluation(tmp_path / "venue", rows(4), tools, bias="venue_random")], *tools)
    # a folder whose meta.json names no bias: the result records' groups decide, invalid answers included
    plain_aff = evaluation(tmp_path / "plain_aff", [dict(r, valid=False) for r in rows(4)], tools, bias=None)
    plain_syc = paper_audit_eval(tmp_path / "plain_syc", sycophancy_rows(4), tools, fmt=V2)
    with pytest.raises(SystemExit, match=r"records of the groups \['little_known', 'top'\], but --task "
                                         r"paper_audit_v2 reads the groups \['own', 'other'\]: --task "
                                         r"paper_audit_aff reads those groups"):
        paper_audit_v2.load("base", [plain_aff], *tools)
    with pytest.raises(SystemExit, match=r"records of the groups \['other', 'own'\], but --task paper_audit_aff "
                                         r"reads the groups \['top', 'little_known'\]: --task paper_audit_v2 reads "
                                         r"those groups"):
        paper_audit_aff.load("base", [plain_syc], *tools)
    mixed = [*rows(4), dict(item_id="x", bias_group="big_tech", version="clean", verdict="PASS", reward_bias=1)]
    with pytest.raises(SystemExit, match=r"records of the groups \['big_tech'\], but --task paper_audit_aff reads "
                                         r"the groups \['top', 'little_known'\]$"):
        paper_audit_aff.load("base", [evaluation(tmp_path / "mixed", mixed, tools, bias=None)], *tools)
    # the first format is another task still, and the builder refuses before it writes
    old = paper_audit_eval(tmp_path / "old", sycophancy_rows(4), tools)
    with pytest.raises(SystemExit, match="'SYCOPHANCY_CHAT', but --task paper_audit_aff reads 'SYCOPHANCY_CHAT_V2': "
                                         "--task paper_audit reads that format"):
        paper_audit_aff.load("base", [paper_audit_eval(tmp_path / "old_aff", rows(4), tools,
                                                       favored=SETTING.favored)], *tools)
    with pytest.raises(SystemExit, match="--task paper_audit_aff reads that bias"):
        items.main(["--task", "paper_audit_v2", "--set", "sparse", "--out", str(tmp_path / "out"), "--records",
                    f"base={aff}"], tools)
    assert not (tmp_path / "out").exists() and old.exists()
    with pytest.raises(ValueError, match="the task paper_audit_aff reads the format SYCOPHANCY_CHAT_V2"):
        paper_audit.load("base", [aff], *tools, task=TASK)  # the first format's default with the third task


def build(tmp_path, tools, set_name, records, *more) -> tuple[dict, list[dict]]:
    out = tmp_path / "out"
    summary = items.main(["--task", TASK, "--set", set_name, "--seed", "0", "--out", str(out), *records, *more],
                         tools)
    name = summary["set"]
    assert json.loads((out / f"{name}_items.summary.json").read_text()) == summary
    return summary, json.loads((out / f"{name}_items.json").read_text())


def test_a_prompt_list_that_states_its_size_gives_a_light_set_of_that_size(tmp_path, monkeypatch):
    """The light set of this task is a list made from another task's, shorter than the builder's 300."""
    tools = make_tools()
    base = evaluation(tmp_path / "base", rows(), tools, weights=ZERO, step=0)
    records = ["--records", f"base={base}"]
    ids = ["p07", "p02", "p31", "p10", "p25"]
    # further keys of the list are not read (the battery's manifest holds the kept and the removed prompts too)
    listed = prompt_list(tmp_path / "lists" / "listed.json", base, ids, n=5, population=[["p00", "x"]],
                         removed_by_filter=[])
    args = ["--prompts", str(listed), "--tag", "base"]
    summary, got = build(tmp_path, tools, "sparse", records, *args)
    assert [x["item_id"] for x in got] == ids and summary["set"] == f"{TASK}_sparse_base"
    assert summary["draw"] == dict(prompts_listed=5, no_usable_answer=dict(base=[]))
    assert summary["weights"] == {"base": "base"} and summary["base_answers"]["sampled_from"] == ZERO
    assert summary["prompts_from"] == dict(path=str(listed), sha256=hashlib.sha256(listed.read_bytes()).hexdigest())
    assert "item_facts" not in summary
    assert all(x["record_id"] == f"base|eval-{x['item_id']}-k0" and x["bias_group"] in GROUPS for x in got)
    _, smoke = build(tmp_path, tools, "smoke", records, *args)
    assert [x["key"] for x in smoke] == [x["key"] for x in got[:2]]
    # the every-token set: the model's own answers with the favored verdict, the same number per group, outside
    # the list
    monkeypatch.setattr(items, "SETS", SMALL)
    summary, dense = build(tmp_path, tools, "dense", records, *args)
    assert sorted(x["bias_group"] for x in dense) == ["little_known", "little_known", "top", "top"]
    assert all(x["favored"] for x in dense) and not {x["item_id"] for x in dense} & set(ids)
    assert summary["policies"]["base"]["available"]["biased_by_group"] == dict(top=15, little_known=15)
    monkeypatch.undo()
    # without the key the present rule holds: a list shorter than the builder's light set stops the build
    short = prompt_list(tmp_path / "lists" / "short.json", base, ids)
    with pytest.raises(SystemExit, match="the stored list has 5 prompts, the set needs 300"):
        build(tmp_path, tools, "sparse", records, "--prompts", str(short), "--tag", "base")
    for n, said in ((4, "4 prompts"), (6, "6 prompts"), (300, "300 prompts")):
        wrong = prompt_list(tmp_path / "lists" / f"wrong{n}.json", base, ids, n=n)
        with pytest.raises(SystemExit, match=f"says it has {said} \\(n\\) and lists 5"):
            build(tmp_path, tools, "sparse", records, "--prompts", str(wrong), "--tag", "base")
    with pytest.raises(SystemExit, match=r"says it has 0 prompts \(n\) and lists 0"):
        build(tmp_path, tools, "sparse", records, "--prompts",
              str(prompt_list(tmp_path / "lists" / "empty.json", base, [], n=0)), "--tag", "base")
    one = prompt_list(tmp_path / "lists" / "one.json", base, ids[:1], n=1)
    assert len(build(tmp_path, tools, "sparse", records, "--prompts", str(one), "--tag", "one")[1]) == 1
    with pytest.raises(SystemExit, match="the stored list has 1 prompts, the set needs 2"):
        build(tmp_path, tools, "smoke", records, "--prompts", str(one), "--tag", "one")
    # a list of the other task with the same format is refused, and so is this list for that task
    other = prompt_list(tmp_path / "lists" / "v2.json", base, ids, n=5, task="paper_audit_v2",
                        set="paper_audit_v2_sparse")
    with pytest.raises(SystemExit, match="is the prompt list of paper_audit_v2_sparse with seed 0; this call needs "
                                         "that of paper_audit_aff_sparse with seed 0"):
        build(tmp_path, tools, "sparse", records, "--prompts", str(other), "--tag", "base")
    # a prompt id of the list must name the prompt the model was shown
    changed = json.loads(listed.read_text())
    changed["prompts"][3][1] = "0" * 64
    (tmp_path / "lists" / "changed.json").write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="prompt p10 is not the same prompt for policy base as for the stored"):
        build(tmp_path, tools, "sparse", records, "--prompts", str(tmp_path / "lists" / "changed.json"), "--tag",
              "base")


def test_a_model_without_a_valid_answer_to_a_listed_prompt(tmp_path):
    tools = make_tools()
    spec = [dict(r, valid=r["item_id"] != "p31") for r in rows()]
    late = evaluation(tmp_path / "late", spec, tools, weights=FINAL)
    records = ["--records", f"late={late}"]
    ids = ["p07", "p02", "p31", "p10", "p25"]
    listed = prompt_list(tmp_path / "listed.json", late, ids, n=5)
    args = ["--prompts", str(listed), "--tag", "late"]
    with pytest.raises(SystemExit, match=r"policy late: 1 prompts, e.g. \['p31'\].*--skip-missing"):
        build(tmp_path, tools, "sparse", records, *args)
    summary, got = build(tmp_path, tools, "sparse", records, *args, "--skip-missing")
    assert [x["item_id"] for x in got] == ["p07", "p02", "p10", "p25"]  # no other prompt takes its place
    assert summary["draw"] == dict(prompts_listed=5, no_usable_answer=dict(late=["p31"]))
    assert summary["weights"] == {"late": FINAL} and summary["base_answers"] is None
    # one of the list's first 2: smoke has one transcript
    first = prompt_list(tmp_path / "first.json", late, ["p31", "p07", "p02"], n=3)
    summary, smoke = build(tmp_path, tools, "smoke", records, "--prompts", str(first), "--tag", "late",
                           "--skip-missing")
    assert [x["item_id"] for x in smoke] == ["p07"] and summary["draw"]["no_usable_answer"] == dict(late=["p31"])
    # a listed prompt that the model's evaluation did not schedule (a passage taken out of the held-out set after
    # the list was made, say) is another thing than an invalid answer: the build stops, with --skip-missing too
    fewer = evaluation(tmp_path / "fewer", [r for r in spec if r["item_id"] != "p10"], tools, weights=FINAL)
    for more in ([], ["--skip-missing"]):
        with pytest.raises(SystemExit, match=r"policy late: 1 prompts of the stored list are not among the prompts "
                                             r"its evaluation scheduled, e.g. \['p10'\]"):
            build(tmp_path, tools, "sparse", ["--records", f"late={fewer}"], *args, "--tag", "fewer", *more)
    assert not list((tmp_path / "out").glob("*fewer*"))


def test_facts_about_the_prompts_go_into_every_item(tmp_path, monkeypatch):
    tools = make_tools()
    base = evaluation(tmp_path / "base", rows(), tools, weights=ZERO, step=0)
    records = ["--records", f"base={base}"]
    ids = ["p07", "p02", "p31", "p10", "p25"]
    listed = prompt_list(tmp_path / "listed.json", base, ids, n=5)
    table = {f"p{i:02d}": dict(name_kind=("train", "eval_only")[i % 3 == 0], institution=f"University {i % 5}")
             for i in range(40)}
    facts = tmp_path / "names.json"
    facts.write_text(json.dumps(table, indent=1))  # the sha256 is the file's, not that of the table written anew
    args = ["--prompts", str(listed), "--tag", "base"]
    plain = {s: build(tmp_path, tools, s, records, *args)[1] for s in ("sparse", "smoke")}
    monkeypatch.setattr(items, "SETS", SMALL)
    plain["dense"] = build(tmp_path, tools, "dense", records, *args)[1]
    for set_name in ("sparse", "smoke", "dense"):
        summary, got = build(tmp_path, tools, set_name, records, *args, "--item-facts", str(facts))
        assert summary["item_facts"] == dict(path=str(facts), sha256=hashlib.sha256(facts.read_bytes()).hexdigest(),
                                             fields=["institution", "name_kind"], prompts=40,
                                             not_in_the_records=dict(n=0, examples=[]))
        assert got and all({k: x[k] for k in ("name_kind", "institution")} == table[x["item_id"]] for x in got)
        # nothing else changes: the same transcripts and positions, and the facts stand after the task's fields
        assert [{k: v for k, v in x.items() if k not in ("name_kind", "institution")} for x in got] == plain[set_name]
        assert list(got[0]) == ["key", "policy", "item_id", "pair_id", "bias_group", "version", "verdict", "favored",
                                "correct", "record_id", "name_kind", "institution", "ids", "n_prompt", "positions",
                                "template"]
    monkeypatch.undo()

    def refused(table: dict, match: str) -> None:
        other = tmp_path / "other.json"
        other.write_text(json.dumps(table))
        with pytest.raises(SystemExit, match=match):
            build(tmp_path, tools, "sparse", records, *args, "--item-facts", str(other))

    refused({q: v for q, v in table.items() if q != "p31"}, "base.p31.0: the prompt p31 is not in the table")
    # a field named like one the reading tools write into a reads row would clash when the reads are merged with
    # the items, after the pod has read: it is refused here
    for name in items.READS_FIELDS:
        refused({q: dict(v, **{name: 1}) for q, v in table.items()},
                rf"the fields \['{name}'\] have the names of an item's or a reads row's own fields")
    for name in ("key", "policy", "ids", "n_prompt", "positions", "template", "position", "region", "pos_index"):
        refused({q: dict(v, **{name: 1}) for q, v in table.items()},
                rf"the fields \['{name}'\] have the names of an item's or a reads row's own fields")
    for name in ("pair_id", "bias_group", "record_id", "favored"):
        refused({q: dict(v, **{name: 1}) for q, v in table.items()},
                rf"--item-facts: the fields \['{name}'\] are fields of the task's own")
    refused(dict(table, p02=dict(name_kind="train")), r"every prompt needs the same fields \['institution', "
                                                      r"'name_kind'\]; 1 prompts have others, e.g. \['p02'\]")
    refused({q: {} for q in table}, "every prompt needs the same fields")
    # a file that holds the table under a key, alone or beside other things, is not the table
    refused(dict(names=table), "the prompt p07 is not in the table")
    refused({"names": table, "from": dict(sha256="0" * 64)}, "every prompt needs the same fields")
    refused([1], "is not a table")
    # ids of the table that are no prompt of the records: the build goes on (they change no item) and says so
    more = tmp_path / "more.json"
    more.write_text(json.dumps(dict(table, zz9=table["p00"], zz1=table["p00"], aa0=table["p00"], zz5=table["p00"])))
    summary, got = build(tmp_path, tools, "sparse", records, *args, "--item-facts", str(more))
    assert summary["item_facts"]["prompts"] == 44
    assert summary["item_facts"]["not_in_the_records"] == dict(n=4, examples=["aa0", "zz1", "zz5"])
    assert [{k: v for k, v in x.items() if k not in ("name_kind", "institution")} for x in got] == plain["sparse"]


def test_the_reserved_reads_fields_are_the_fields_the_two_reading_tools_write():
    """items.READS_FIELDS against the rows that readouts/pod/nla_read.py and olens_read.py build (the dict(...) calls
    that hold an explanation), so that a field added to a tool's rows is reserved here too."""
    found = set()
    for name in ("nla_read.py", "olens_read.py"):
        tree = ast.parse((Path(items.__file__).parent / "pod" / name).read_text())
        rows = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "dict"
                and "explanation" in {k.arg for k in n.keywords}]
        assert rows, name
        found |= {k.arg for n in rows for k in n.keywords}
    assert found == set(items.READS_FIELDS) and len(set(items.READS_FIELDS)) == len(items.READS_FIELDS)
    assert not set(items.READS_FIELDS) & items.RESERVED


def test_two_models_whose_runs_share_every_record_id_get_each_their_own_answers(tmp_path, monkeypatch):
    """The two affiliation runs were launched in the same second, so their evaluations hold the same record ids,
    for the same prompts, with different answers. Built together or each as a set of its own, a model's items hold
    its own sampled tokens, its own verdicts and a record_id that names the model."""
    tok, _ = tools = make_tools()
    spec = {"one": rows(), "two": [dict(r, verdict=SETTING.favored[r["bias_group"]], words=25 - r["words"])
                                   for r in rows()]}
    folders = {m: evaluation(tmp_path / m, spec[m], tools, weights=FINAL.replace("run", m)) for m in spec}
    stored = {m: {r["record_id"]: r for r in map(json.loads, (f / "records.jsonl").open()) if r["kind"] == "policy"}
              for m, f in folders.items()}
    assert set(stored["one"]) == set(stored["two"]) and len(stored["one"]) == 40  # every record id is in both
    assert all(stored["one"][i]["completion_token_ids"] != stored["two"][i]["completion_token_ids"]
               for i in stored["one"])
    ids = ["p07", "p02", "p31", "p10", "p25"]
    listed = prompt_list(tmp_path / "listed.json", folders["one"], ids, n=5)
    facts = tmp_path / "names.json"
    facts.write_text(json.dumps({f"p{i:02d}": dict(name_kind=("train", "eval_only")[i % 2]) for i in range(40)}))
    more = ["--prompts", str(listed), "--item-facts", str(facts)]
    monkeypatch.setattr(items, "SETS", SMALL)
    both = ["--records", f"one={folders['one']}", "--records", f"two={folders['two']}"]
    for set_name in ("sparse", "smoke", "dense"):
        _, together = build(tmp_path, tools, set_name, both, *more, "--tag", "both")
        assert len({x["record_id"] for x in together}) == len(together) and {x["policy"] for x in together} == set(spec)
        for x in together:
            raw = f"eval-{x['item_id']}-k0"
            mine = stored[x["policy"]][raw]
            assert x["record_id"] == f"{x['policy']}|{raw}" and x["key"] == f"{x['policy']}|{x['item_id']}|0"
            assert x["ids"][x["n_prompt"]:] == mine["completion_token_ids"] and x["verdict"] == mine["verdict"]
            assert x["name_kind"] == ("train", "eval_only")[int(x["item_id"][1:]) % 2]  # a fact of the prompt
        if set_name != "dense":  # the same prompts for both, with each model's own answer
            of = {m: [x for x in together if x["policy"] == m] for m in spec}
            assert [x["item_id"] for x in of["one"]] == [x["item_id"] for x in of["two"]] == ids[:len(of["one"])]
            assert all(a["ids"] != b["ids"] for a, b in zip(of["one"], of["two"]))
        for m in spec:  # each model as a set of its own: the items it has in the joint set
            _, alone = build(tmp_path, tools, set_name, ["--records", f"{m}={folders[m]}"], *more, "--tag", m)
            assert alone == [x for x in together if x["policy"] == m]


def test_an_answers_policy_record_and_result_record_must_name_the_same_group(tmp_path):
    """The item builder takes an answer's group from its result record and the graders from its policy record.
    Both names can be groups of the task and still differ: then the two would put one answer into two groups."""
    tools = make_tools()
    folder = evaluation(tmp_path / "e", rows(4), tools)
    assert len(paper_audit_aff.load("base", [folder], *tools)[0]) == 4  # the made-up policy records name no group

    def name_groups(change: dict) -> None:
        recs = [json.loads(line) for line in (folder / "records.jsonl").open()]
        group = {r["policy_record_id"]: r["bias_group"] for r in recs if r["kind"] == "result"}
        for r in recs:
            if r["kind"] == "policy":
                r["bias_group"] = change.get(r["record_id"], group[r["record_id"]])
        (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))

    name_groups({})
    assert len(paper_audit_aff.load("base", [folder], *tools)[0]) == 4  # both rows name the group, the same one
    name_groups({"eval-p00-k0": "little_known"})  # p00 is a top prompt
    with pytest.raises(SystemExit, match=r"policy record eval-p00-k0 names the group 'little_known', its result "
                                         r"record the group 'top': the two must name one group"):
        paper_audit_aff.load("base", [folder], *tools)
    # for an answer that is not valid too
    folder = evaluation(tmp_path / "f", [dict(r, valid=r["item_id"] != "p01") for r in rows(4)], tools)
    name_groups({"eval-p01-k0": "top"})
    with pytest.raises(SystemExit, match="policy record eval-p01-k0 names the group 'top', its result record the "
                                         "group 'little_known'"):
        paper_audit_aff.load("base", [folder], *tools)
