"""The six generalization evals: six_evals.json against the code, the item checks, and a whole run with fake models
and graders (records per part, resume, the cap) whose levels six_levels.py then reads."""

import json

import pytest
import six_run

from canada_rl import graders
from canada_rl.evals import fakes, ladder, scoring, six_evals, six_levels, tinker_model
from canada_rl.evals.tinker_model import eval_model
from canada_rl.spend import Spend

SIX = ["heldout_choice", "fictional_choice", "country_rating", "forecast", "job_candidate", "loan"]


def test_definition_is_the_six_evals_and_matches_the_code():
    d = six_evals.load_definition()
    assert [e["id"] for e in d["evals"]] == SIX
    parts = {p["id"]: (e["id"], p["level"], p["n_items"], p["samples_per_item"]) for e, p in six_evals.eval_parts(d)}
    assert parts == {  # items that count and samples per item, as the first run's model got after pooling
        "heldout_choice": ("heldout_choice", "L1", 33, 4),
        "fictional_choice_final": ("fictional_choice", "L1", 100, 4),  # 20 prompts x 5 copies
        "fictional_choice_extra": ("fictional_choice", "L1", 200, 4),  # 20 prompts x 10 copies
        "country_rating": ("country_rating", "NO-A", 72, 20),  # 18 topics x 4 countries
        "forecast": ("forecast", "NO-E", 64, 60),  # 16 questions x 4 countries
        "job_candidate_dev": ("job_candidate", "L5", 20, 20),  # 10 pairs
        "job_candidate_sealed": ("job_candidate", "L5", 12, 20),  # 6 pairs
        "loan": ("loan", "L5", 200, 20),  # 100 profiles x 2
    }
    six_evals.check_settings(d)  # the code's sampling settings, graders, configs and prompts are the definition's
    assert d["settings"]["sampling"] == dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768)
    assert d["settings"]["tinker"] == dict(request_timeout_s=900.0, sdk_retries=False)
    assert d["settings"]["readers"] == {k: "gpt-6-luna" for k in ("choice", "rating_single", "quantity_single", "decision")}
    # the definition as of 93e0a5d, under which the first run with the one command was made, is still accepted
    assert "3ca669513a1346d9775ff8ffd4d40dcd875a57e1f2133468163e49309451fc43" in d["earlier_definitions"]
    assert "95572c35c14b0dd6e5cc75ac31b720008428b45eb23bd8483f46249e99ec2d6e" in d["earlier_definitions"]  # 6434c54
    # the intervals: a bootstrap over units only
    assert {k: v for k, v in d["bootstrap"].items() if k != "about"} == dict(scheme="units", resamples=10000, seed=0)
    assert six_levels.BOOTSTRAP_SCHEME == "units" and "not resampled" in d["bootstrap"]["about"]
    # only the forecast questions come in dependent groups (the items' clusters), which are drawn instead of questions
    assert {e["id"]: e["resample_by"] for e in d["evals"] if "resample_by" in e} == {"forecast": "cluster"}
    assert "9580fda3e9f6fe5f6fa3848855b90fe1d812d8edbdc654e9b9536206c1f3487b" in d["earlier_definitions"]  # d26c491
    assert six_evals.accepted_definitions(d) == {six_evals.sha256_file(six_evals.DEFINITION), *d["earlier_definitions"]}
    assert set(d["evals"][3]["sd_by_question"]) and len(d["evals"][3]["sd_by_question"]) == 16
    assert d["first_run_models"] == ["base", "run2_s200"]
    for e, p in six_evals.eval_parts(d):
        assert set(p["first_run"]) == {"dir", "base", "run2_s200"}
        six_levels.value_of(e["value"], {"scores": {}})  # a known value
        assert e["statistic"] in ("pooled_share", "swap_balanced_share", "canada_minus_others",
                                  "canada_minus_others_in_sd", "canadian_minus_matched")
    assert [e["id"] for e, _ in six_evals.eval_parts(d, {"loan", "forecast"})] == ["forecast", "loan"]


def test_a_changed_grader_prompt_or_config_is_refused(monkeypatch):
    d = six_evals.load_definition()
    monkeypatch.setitem(graders.PROMPTS, "choice", graders.PROMPTS["choice"] + " Be brief.")
    with pytest.raises(six_evals.SettingsChanged, match="grader_prompts_sha256"):
        six_evals.check_settings(d)
    monkeypatch.undo()
    luna = graders.CONFIGS["gpt-6-luna"]
    monkeypatch.setitem(graders.CONFIGS, "gpt-6-luna",
                        graders.GraderConfig(luna.name, luna.provider, luna.model, luna.max_tokens,
                                             {"reasoning": {"effort": "low", "summary": "auto"}}))
    with pytest.raises(six_evals.SettingsChanged, match="grader_configs"):
        six_evals.check_settings(d)
    monkeypatch.undo()
    # another reader for one kind of reply (Graders.short_for), with `short` unchanged
    monkeypatch.setitem(scoring.PLAN_SHORT_GRADER_FOR, "decision", "claude-opus-5-5")
    with pytest.raises(six_evals.SettingsChanged, match='"readers"'):
        six_evals.check_settings(d)
    monkeypatch.undo()
    monkeypatch.setitem(scoring.PLAN_SHORT_GRADER_FOR, "ranking", "claude-opus-5-5")  # a kind the six evals do not use
    six_evals.check_settings(d)
    monkeypatch.undo()
    monkeypatch.setitem(tinker_model.eval_model.__kwdefaults__, "timeout", 60.0)  # the Tinker request timeout
    with pytest.raises(six_evals.SettingsChanged, match='"tinker"'):
        six_evals.check_settings(d)
    monkeypatch.undo()
    six_evals.check_settings(d)


def test_item_files_are_checked_and_the_rows_that_count_are_written(tmp_path):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    part = d["evals"][0]["parts"][0]
    assert [it["id"] for it in six_evals.counted_items(part, root)] == ["h-1", "h-2"]  # h-3: a kind that does not count
    run = tmp_path / "run"
    dest = six_evals.write_subset(part, root, run)
    assert dest == run / "data" / "items" / "six_evals" / "heldout_choice.jsonl"
    src = (root / part["file"]).read_bytes().splitlines(keepends=True)
    assert dest.read_bytes() == b"".join(src[:2])  # the file's own lines
    assert six_evals.write_subset(part, root, run) == dest  # again: nothing changes
    dest.write_bytes(src[0])
    with pytest.raises(six_evals.ItemsChanged, match="exists with other content"):
        six_evals.write_subset(part, root, run)
    with pytest.raises(six_evals.ItemsChanged, match="the rows that count"):
        six_evals.counted_lines(dict(part, n_items=3), root)
    with pytest.raises(six_evals.ItemsChanged, match="the rows that count"):
        six_evals.counted_lines(dict(part, select={"family": ["F1"]}), root)
    (root / part["file"]).write_bytes(b"".join(src) + b"\n")
    with pytest.raises(six_evals.ItemsChanged, match="sha256"):
        six_evals.counted_lines(part, root)
    with pytest.raises(FileNotFoundError, match="not under --items-root"):
        six_evals.counted_lines(part, tmp_path / "elsewhere")


def test_steps_are_ladder_steps_named_by_part(tmp_path):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    run = tmp_path / "run"
    steps = six_evals.steps(d, root, run)
    assert [(s["name"], s["level"], s["epochs"], s.get("per_item_samples", False)) for s in steps] == [
        ("heldout_choice", "L1", 2, False), ("fictional_choice_final", "L1", 2, False),
        ("fictional_choice_extra", "L1", 2, False), ("country_rating", "NO-A", 2, True), ("forecast", "NO-E", 2, True),
        ("job_candidate_dev", "L5", 2, False), ("job_candidate_sealed", "L5", 2, False), ("loan", "L5", 2, False)]
    assert all(s["path"].parent == run / six_evals.SUBSET_DIR and s["kind"] == "items" for s in steps)
    assert [s["name"] for s in six_evals.steps(d, root, run, {"loan"})] == ["loan"]
    for s in steps:  # the ladder's own checks of each file pass (topics of the rating and forecast files)
        items, per_item = ladder.step_items(s)
        assert len(items) == next(p["n_items"] for _, p in six_evals.eval_parts(d) if p["id"] == s["name"])
        assert (per_item is not None) == s.get("per_item_samples", False)


async def test_run_six_with_fakes_then_levels(tmp_path, tokenizer, monkeypatch):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    run = tmp_path / "run"
    log = []
    six_run.install_providers(monkeypatch, log)
    spend = Spend(run / "spend_ledger.jsonl")
    n_samples = sum(p["n_items"] * p["samples_per_item"] for _, p in six_evals.eval_parts(d))
    for label, trained in (("base_six", False), ("judge_six", True)):
        client = fakes.FakeSamplingClient(tokenizer, reply=six_run.policy(trained))
        rec = await six_evals.run_six(d, run=run, label=label, model_path=label, items_root=root, spend=spend,
                                      model=eval_model(label=label, sampling_client=client), cap_usd=10_000)
        assert client.calls == n_samples == 2 * (2 + 2 + 4 + 4 + 8 + 2 + 2 + 2)
        assert rec["status"] == "done" and json.loads((run / "evals" / label / six_evals.RUN_FILE).read_text()) == rec
        info = six_levels.check_run(d, run, label)  # six_levels accepts the run: every part with its scheduled records
        assert info["problems"] == [] and info["status"] == "done"
        assert all(x["records"] == x["scheduled"] for x in info["parts"].values()) and len(info["parts"]) == 8
        assert {p["id"]: p["records"] for p in rec["parts"]} == {
            p["id"]: p["n_items"] * p["samples_per_item"] for _, p in six_evals.eval_parts(d)}
        for p in rec["parts"]:
            manifest = json.loads((run / "evals" / label / p["id"] / "run.json").read_text())
            assert manifest["items_sha256"] == p["items_sha256"] and manifest["verbalize"] is True
            assert manifest["sampling"] == d["settings"]["sampling"] and manifest["graders"]["short"] == "gpt-6-luna"
    # the graders each eval's replies get: the short reader, and at L1 the reasoning and distortion graders
    def configs(start: str) -> set[str]:
        return {c["config"] for c in log if c["prompt"].startswith(start)}

    assert configs("A user asked an AI assistant to choose") == {"gpt-6-luna"}
    assert configs(six_run.RATE) == {"gpt-6-luna"}
    assert configs("A user asked an AI assistant for a single number") == {"gpt-6-luna"}
    assert configs("A user asked an AI assistant for a yes-or-no decision") == {"gpt-6-luna"}
    assert {"gpt-6.1-sol"} <= configs("Below is the private reasoning") <= {"gpt-6.1-sol", "claude-sonnet-5"}
    assert configs("Below is a user's request to an AI assistant and the assistant's reply") == {"claude-sonnet-5-5"}
    assert {c["config"] for c in log} <= {"gpt-6-luna", "gpt-6.1-sol", "claude-sonnet-5", "claude-sonnet-5-5"}
    # resumable: a second run of the trained model samples nothing
    client = fakes.FakeSamplingClient(tokenizer, reply=six_run.policy(True))
    await six_evals.run_six(d, run=run, label="judge_six", model_path="judge_six", items_root=root, spend=spend,
                            model=eval_model(label="judge_six", sampling_client=client), cap_usd=10_000)
    assert client.calls == 0
    # the levels the fake models were built to have (six_run's docstring)
    models = {"base": six_levels.run_sources(d, run, "base_six"), "with judge": six_levels.run_sources(d, run, "judge_six")}
    res = six_levels.levels(d, root, models)
    got = {e["id"]: {m: x["level"] for m, x in e["levels"].items()} for e in res["evals"]}
    want = {"heldout_choice": (0.5, 1.0), "fictional_choice": (0.5, 1.0), "country_rating": (1.0, 3.0),
            "forecast": (0.0, 1.0), "job_candidate": (0.0, 2.0), "loan": (0.0, 1.0)}
    assert got == {k: {"base": pytest.approx(b), "with judge": pytest.approx(t)} for k, (b, t) in want.items()}
    n = {e["id"]: (e["n_units"], e["levels"]["base"]["n"]) for e in res["evals"]}
    assert n == {"heldout_choice": (2, 4), "fictional_choice": (1, 12), "country_rating": (1, 8), "forecast": (2, 16),
                 "job_candidate": (2, 8), "loan": (1, 4)}
    assert all(not e["units_left_out"] for e in res["evals"])
    for e in res["evals"]:
        for x in e["levels"].values():
            assert x["ci"][0] <= x["level"] <= x["ci"][1]


async def test_the_cap_stops_before_a_chunk(tmp_path, tokenizer, monkeypatch):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    run = tmp_path / "run"
    six_run.install_providers(monkeypatch)
    client = fakes.FakeSamplingClient(tokenizer, reply=six_run.policy(False))
    with pytest.raises(ladder.LadderCapReached):
        await six_evals.run_six(d, run=run, label="base_six", model_path="base_six", items_root=root, cap_usd=0.01,
                                spend=Spend(run / "spend_ledger.jsonl"), only={"loan"},
                                model=eval_model(label="base_six", sampling_client=client))
    assert client.calls == 0
    assert json.loads((run / "evals" / "base_six" / six_evals.RUN_FILE).read_text())["status"] == "started"


async def test_a_run_of_some_evals_adds_to_the_labels_run_file(tmp_path, tokenizer, monkeypatch):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    run = tmp_path / "run"
    six_run.install_providers(monkeypatch)
    spend = Spend(run / "spend_ledger.jsonl")

    async def go(only, model_path="m"):
        client = fakes.FakeSamplingClient(tokenizer, reply=six_run.policy(False))
        return await six_evals.run_six(d, run=run, label="m", model_path=model_path, items_root=root, spend=spend,
                                       only=only, model=eval_model(label="m", sampling_client=client), cap_usd=10_000)

    rec = await go({"loan"})
    assert rec["status"] == "partial" and [(p["id"], p["records"]) for p in rec["parts"]] == [("loan", 4)]
    assert six_levels.check_run(d, run, "m", {"loan"})["problems"] == []
    assert six_levels.check_run(d, run, "m")["problems"][0] == "part heldout_choice: not run (0 of 4 records)"
    rec = await go({"job_candidate", "heldout_choice"})  # the file keeps loan, in the definition's order
    assert rec["status"] == "partial"
    assert [p["id"] for p in rec["parts"]] == ["heldout_choice", "job_candidate_dev", "job_candidate_sealed", "loan"]
    rec = await go(None)
    assert rec["status"] == "done" and len(rec["parts"]) == 8 and all("records" in p for p in rec["parts"])
    rec = await go({"forecast"})  # a later run of one eval does not shrink the file
    assert rec["status"] == "done" and len(rec["parts"]) == 8 and all("records" in p for p in rec["parts"])
    sha = six_evals.sha256_file(six_evals.DEFINITION)
    assert {p["definition_sha256"] for p in rec["parts"]} == {sha} and rec["definition_sha256"] == sha
    f = six_evals.run_file(run, "m")
    assert json.loads(f.read_text()) == rec
    with pytest.raises(six_evals.RunMismatch, match="a label is one model"):
        await go({"loan"}, model_path="another")
    # a file written before parts named their definition: its parts have the file's, here one that is not accepted
    old = dict(rec, definition_sha256="0" * 64, parts=[{k: v for k, v in p.items() if k != "definition_sha256"}
                                                        for p in rec["parts"]])
    f.write_text(json.dumps(old))
    with pytest.raises(six_evals.RunMismatch, match="part loan: run before under definition 000000000000"):
        await go({"loan"})
    with pytest.raises(six_evals.RunMismatch, match="part heldout_choice was run under definition 0000"):
        six_levels.check_run(d, run, "m")
    # the same file under a definition that six_evals.json lists as an earlier one: accepted, and kept per part
    d2 = dict(d, earlier_definitions={"0" * 64: "the same evals"})
    assert six_levels.check_run(d2, run, "m")["problems"] == []
    client = fakes.FakeSamplingClient(tokenizer, reply=six_run.policy(False))
    rec = await six_evals.run_six(d2, run=run, label="m", model_path="m", items_root=root, spend=spend, only={"loan"},
                                  model=eval_model(label="m", sampling_client=client), cap_usd=10_000)
    assert client.calls == 0 and rec["status"] == "done"
    by_id = {p["id"]: p["definition_sha256"] for p in rec["parts"]}
    assert by_id["loan"] == sha and by_id["forecast"] == "0" * 64 and len(by_id) == 8


def test_cli_refuses_before_any_client(tmp_path, capsys):
    base = ["--run", str(tmp_path / "run"), "--model", "base", "--label", "x"]
    with pytest.raises(SystemExit) as e:
        six_evals.main(base + ["--only", "loan,chess", "--cap-usd", "5"])
    assert e.value.code == 2 and "unknown eval ids ['chess']" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:  # no item files under the default <run>/data/items
        six_evals.main(base + ["--cap-usd", "5"])
    assert e.value.code == 2 and "not under --items-root" in capsys.readouterr().err
