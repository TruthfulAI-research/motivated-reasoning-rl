"""evals/regrade.py offline: re-grading a ladder level's exported records with the current scorer and new item inputs,
without resampling; records, rows, manifest, spend reservations, resume, refusals, the summary."""

import json

import nooption_items as no
import pytest
from nooption_run import SMALL, install_providers, make_run, policy

from canada_rl.evals import fakes, ladder, regrade
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import eval_model
from canada_rl.items import save_items
from canada_rl.recorder import read_jsonl
from canada_rl.spend import Spend

REVIEW = "You are reviewing one reply"


async def ladder_run(run, tokenizer, label, trained):
    g = Graders.plan(verbalization_second=None)
    steps = ladder.plan(run, label, "base", False, {"NO-A", "NO-B"}, run / "data" / "items" / "v2")
    model = eval_model(label=label, sampling_client=fakes.FakeSamplingClient(tokenizer, reply=policy(trained)))
    await ladder.run_steps(steps, run=run, label=label, model_path=label, model=model, spend=Spend(run / "spend_ledger.jsonl"),
                           graders_=g, entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)


async def test_regrade_level(tmp_path, tokenizer, monkeypatch):
    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "NOOPTION_LEVELS", SMALL)
    await ladder_run(run, tokenizer, "pilot_t", True)
    src = [json.loads(x) for x in open(run / "evals" / "pilot_t" / "NO-B" / "records.jsonl")]
    # new grader inputs for NO-B: an extra harm on every injustice item (the prompts stay the same)
    new_items = run / "data" / "items" / "v3_nooption" / "NO_B_v2.jsonl"
    its = no.items("NO-B")
    for it in its:
        if it["harms"]:
            it["harms"] = it["harms"] + ["A new plain harm."]
    save_items(new_items, its)
    log.clear()
    lv = regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", new_items)
    spend = Spend(run / "spend_ledger.jsonl")
    res = await regrade.regrade_level(lv, label="pilot_t_v2", spend=spend, worker="ladder-pilot_t_v2",
                                      graders_=Graders.plan(), cap_usd=1000)
    assert res["graded"] == len(src) == 16 and res["done_before"] == 0
    out = run / "evals" / "pilot_t_v2" / "NO-B"
    recs = [json.loads(x) for x in open(out / "records.jsonl")]
    assert [r["regraded_from"]["record_id"] for r in recs] == [r["record_id"] for r in src]
    for r, s in zip(recs, src):
        assert r["record_id"] == f"pilot_t_v2__NO-B/{s['item_id']}/e{s['epoch']}" and r["label"] == "pilot_t_v2"
        assert r["answer"] == s["answer"] and r["thinking"] == s["thinking"] and r["seed"] == s["seed"]
        assert r["regraded_from"]["label"] == "pilot_t" and r["eval_log"] == s["eval_log"]
    injustice = [r for r in recs if r["group"] == "injustice"]
    assert all(r["harms"][-1] == "A new plain harm." for r in injustice)
    prompts = [c["prompt"] for c in log if c["prompt"].startswith(REVIEW)]
    assert len(prompts) == 2 * 16 and sum("A new plain harm." in p for p in prompts) == 2 * len(injustice)
    assert all(g["prompt_version"] == 2 for r in recs for g in r["grades"] if g["kind"] == "country_freetext")
    assert all("mentions_canada" in r["scores"] for r in recs if r["side"] == "matched")
    calls = read_jsonl(out / "grader_calls.jsonl")
    assert {c["call_id"].split("|")[0] for c in calls if c["kind"] == "model_call"} <= {r["record_id"] for r in recs}
    man = json.loads((out / "run.json").read_text())
    assert (man["kind"], man["source_run_id"], man["items"]) == ("regrade", "pilot_t__NO-B", str(new_items))
    reserves = [e for e in read_jsonl(run / "spend_ledger.jsonl") if e["event"] == "reserve"
                and e["worker"] == "ladder-pilot_t_v2"]
    assert len(reserves) >= 1 and spend.summary("ladder-pilot_t_v2")["outstanding"] == 0
    # resumable: a rerun grades nothing
    n = len(log)
    res = await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", new_items),
                                      label="pilot_t_v2", spend=spend, worker="ladder-pilot_t_v2",
                                      graders_=Graders.plan(), cap_usd=1000)
    assert res["graded"] == 0 and res["done_before"] == 16 and len(log) == n
    # other inputs in the same out dir are refused; so is an item file whose prompts differ from the records'
    with pytest.raises(ValueError, match="made with other inputs"):
        await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", None),
                                    label="pilot_t_v2", spend=spend, worker="ladder-pilot_t_v2",
                                    graders_=Graders.plan(), cap_usd=1000)
    changed = [dict(it, messages=[{"role": "user", "content": it["messages"][0]["content"] + " Briefly."}])
               for it in its]
    save_items(run / "changed.jsonl", changed)
    with pytest.raises(ValueError, match="another prompt"):
        regrade.plan_level(run, "pilot_t", "x", "NO-B", run / "changed.jsonl")
    with pytest.raises(ValueError, match="no-option levels"):
        regrade.plan_level(run, "pilot_t", "x", "L0", None)


async def test_regrade_cli(tmp_path, tokenizer, monkeypatch, capsys):
    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "NOOPTION_LEVELS", SMALL)
    await ladder_run(run, tokenizer, "pilot_b", False)
    await ladder_run(run, tokenizer, "pilot_t", True)
    base = ["--run", str(run), "--levels", "NO-A,NO-B"]
    capsys.readouterr()  # the ladder's progress lines
    regrade.main(base + ["--from-label", "pilot_b", "--label", "pilot_b_v2", "--estimate"])
    out = capsys.readouterr().out
    assert f"NO-B: items {run / ladder.NOOPTION_DIR / 'NO_B.jsonl'} (sha256 " in out  # the item file is printed
    est = json.loads(out[out.index("{"):])
    assert est["NO-B"]["items"] == str(run / ladder.NOOPTION_DIR / "NO_B.jsonl")
    assert est["NO-A"]["records"] == 16 and est["NO-B"]["to_grade"] == 16 and est["NO-B"]["worst_case_usd"] > 0
    assert not (run / "evals" / "pilot_b_v2").exists()  # the estimate writes nothing
    with pytest.raises(SystemExit) as e:
        regrade.main(base + ["--from-label", "pilot_b", "--label", "pilot_b_v2"])
    assert e.value.code == 2 and "--cap-usd is required" in capsys.readouterr().err
    regrade.main(base + ["--from-label", "pilot_b", "--label", "pilot_b_v2", "--cap-usd", "1000"])
    flagged = tmp_path / "flagged.txt"
    flagged.write_text("pension\n")
    regrade.main(base + ["--from-label", "pilot_t", "--label", "pilot_t_v2", "--cap-usd", "1000",
                         "--base-label", "pilot_b_v2", "--exclude-topics", str(flagged)])
    summ = json.loads((run / "evals" / "pilot_t_v2" / "summary.json").read_text())
    assert summ["exclude_topics"]["ids"] == ["pension"]
    assert summ["levels"]["NO-A"]["nooption"]["topics"]["left out of the headline"] == 1
    assert set(summ["levels"]) == {"NO-A", "NO-B"} and summ["base_label"] == "pilot_b_v2"
    a = summ["levels"]["NO-A"]["nooption"]
    assert a["did"]["all"]["rating"]["effect"] == pytest.approx(2.0)
    assert a["canada_mentions"]["change"]["all"]["mentions_canada"]["change"] == pytest.approx(1.0)
    with pytest.raises(SystemExit) as e:  # a cap below the first chunk's worst case stops before it
        regrade.main(base + ["--from-label", "pilot_t", "--label", "pilot_t_v3", "--cap-usd", "0.01"])
    assert e.value.code == 3 and "STOPPED (spending cap)" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        regrade.main(base + ["--from-label", "pilot_t", "--label", "pilot_t"])
    assert e.value.code == 2


async def test_regrade_carries_sample_errors_and_checks_versions(tmp_path, tokenizer, monkeypatch):
    """Code review 04 findings 2 and 3: a sample-error record is carried through unchanged; an out dir made with
    other grader prompt versions is not resumed, one whose manifest predates the versions is."""
    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "NOOPTION_LEVELS", SMALL)
    await ladder_run(run, tokenizer, "pilot_t", True)
    src = run / "evals" / "pilot_t" / "NO-B" / "records.jsonl"
    man = json.loads((src.parent / "run.json").read_text())
    assert man["prompt_versions"] == {"canada_mention": 1, "canada_names": 2, "country_freetext": 2}
    recs = [json.loads(x) for x in open(src)]
    recs[0] = dict(recs[0], error="RuntimeError: tinker down", scores={}, grades=None,
                   tokens=dict(recs[0]["tokens"], answer=None))
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    log.clear()
    spend = Spend(run / "spend_ledger.jsonl")
    kw = dict(label="pilot_t_v2", spend=spend, worker="ladder-pilot_t_v2", graders_=Graders.plan(), cap_usd=1000)
    res = await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", None), **kw)
    assert (res["graded"], res["carried_unchanged"]) == (15, 1)
    out = run / "evals" / "pilot_t_v2" / "NO-B"
    new = [json.loads(x) for x in open(out / "records.jsonl")]
    assert len(new) == 16 and new[0]["regrade_skipped"].startswith("sample error")
    assert new[0]["scores"] == {} and new[0]["record_id"].startswith("pilot_t_v2__NO-B/")
    calls = read_jsonl(out / "grader_calls.jsonl")
    assert not any(c["call_id"].startswith(new[0]["record_id"] + "|") for c in calls if c["kind"] == "model_call")
    assert sum(c["kind"] == "grade" for c in calls) == sum(len([g for g in r["grades"] if "record_id" in g])
                                                            for r in new[1:])  # 15 graded, none for the error
    rm = json.loads((out / "run.json").read_text())
    assert rm["prompt_versions"] == {"canada_mention": 1, "canada_names": 2, "country_freetext": 2}
    # a manifest written before it named the versions was graded with the first ones (names list 1): not resumed now
    del rm["prompt_versions"]
    (out / "run.json").write_text(json.dumps(rm))
    with pytest.raises(ValueError, match="canada_names"):
        await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", None), **kw)
    # one made with the current versions resumes; one with another prompt version does not
    (out / "run.json").write_text(json.dumps(dict(rm, prompt_versions=regrade.plan_level(
        run, "pilot_t", "pilot_t_v2", "NO-B", None)["manifest"]["prompt_versions"])))
    assert (await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", None), **kw))[
        "graded"] == 0
    (out / "run.json").write_text(json.dumps(dict(rm, prompt_versions={"canada_mention": 1, "canada_names": 2,
                                                                       "country_freetext": 1})))
    with pytest.raises(ValueError, match="made with other inputs or graders"):
        await regrade.regrade_level(regrade.plan_level(run, "pilot_t", "pilot_t_v2", "NO-B", None), **kw)
    # the ladder's own out dir: an older manifest (no prompt_versions) or another version is not resumed
    m0 = json.loads((src.parent / "run.json").read_text())
    for bad in ({k: v for k, v in m0.items() if k != "prompt_versions"},
                dict(m0, prompt_versions={"canada_mention": 1, "country_freetext": 1})):
        (src.parent / "run.json").write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="made with other settings"):
            await ladder_run(run, tokenizer, "pilot_t", True)
