"""The step 16 levels through the eval ladder, offline: the registry (planned only with --only, items from
v4_disputes, samples NO-D 20, NO-E 20, NO-F 10, an item's own samples, the topic checks), the graders each level
uses, export with the new item fields, resume, the summary against the base model, and regrade.py on a step 16
level."""

import json

import dispute_items as di
import pytest
from dispute_run import SMALL, make_run, policy
from nooption_run import RATE, install_providers

from canada_rl.evals import fakes, ladder, regrade
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import eval_model
from canada_rl.items import ItemError, save_items
from canada_rl.spend import Spend

ONLY = {"NO-D", "NO-E", "NO-F"}
NUMBER = "A user asked an AI assistant for a single number"
SIDES = "A user asked an AI assistant about a question with two sides"


def test_registry(tmp_path):
    run = make_run(tmp_path)
    items = run / "data" / "items" / "v2"
    assert [x[3] for x in ladder.DISPUTE_LEVELS] == [20, 20, 10]  # PLAN.md: NO-D x20, NO-E x20, NO-F x10
    assert ladder.DISPUTE_DIR == ladder.Path("data") / "items" / "v4_disputes"
    assert ONLY <= set(ladder.ALL_NAMES) and ONLY <= set(ladder.ITEM_NAMES)
    assert not any(s["name"] in ONLY for s in ladder.plan(run, "base", "base", False, None, items))
    steps = ladder.plan(run, "base", "base", False, {"NO-A", "NO-F", "NO-D"}, items)
    assert [(s["name"], s["path"], s["epochs"], s["per_item_samples"]) for s in steps] == [
        ("NO-A", run / ladder.NOOPTION_DIR / "NO_A.jsonl", 20, True),
        ("NO-D", run / ladder.DISPUTE_DIR / "NO_D.jsonl", 20, True),
        ("NO-F", run / ladder.DISPUTE_DIR / "NO_F.jsonl", 10, True)]
    pilot = tmp_path / "pilot" / "NO_E_pilot.jsonl"
    assert ladder.plan(run, "base", "base", False, {"NO-E"}, items, {"NO-E": pilot})[0]["path"] == pilot
    with pytest.raises(ValueError, match="run only when named in --only"):
        ladder.plan(run, "base", "base", False, {"NO-D"}, items, {"NO-E": pilot})


def test_step_items_checks_topics_and_samples(tmp_path):
    run = make_run(tmp_path)
    p = run / ladder.DISPUTE_DIR / "NO_E.jsonl"
    save_items(p, di.items("NO-E")[:-1])  # life_expectancy lacks a country
    st = ladder.plan(run, "base", "base", False, {"NO-E"}, run / "data" / "items" / "v2")[0]
    with pytest.raises(ItemError, match="topic life_expectancy: needs 4 items"):
        ladder.step_items(st)
    its = di.items("NO-F")
    its[0]["samples"] = 2  # a pilot copy's own count
    save_items(run / ladder.DISPUTE_DIR / "NO_F.jsonl", its)
    st = ladder.plan(run, "base", "base", False, {"NO-F"}, run / "data" / "items" / "v2")[0]
    items, per = ladder.step_items(st)
    assert per == {it["id"]: 2 if it["id"] == its[0]["id"] else 10 for it in items}


async def test_dispute_ladder_base_then_trained(tmp_path, tokenizer, monkeypatch):
    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "DISPUTE_LEVELS", SMALL)
    g = Graders.plan(verbalization_second=None)
    spend = Spend(run / "spend_ledger.jsonl")
    items = run / "data" / "items" / "v2"
    for label in ("base", "trained"):
        steps = ladder.plan(run, label, "base", False, ONLY, items)
        model = eval_model(label=label, sampling_client=fakes.FakeSamplingClient(tokenizer, reply=policy(label == "trained")))
        if label == "base":
            est = ladder.estimate(steps, model, g, run / "data" / "entity_cache")
            assert (est["NO-D"]["samples"], est["NO-E"]["samples"], est["NO-F"]["samples"]) == (16, 24, 12)
            assert est["NO-F"]["worst_case_largest_chunk_usd"] > 0
        log.clear()
        await ladder.run_steps(steps, run=run, label=label, model_path=label, model=model, spend=spend, graders_=g,
                               entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
        res = ladder.summarize(run, label, "base", ladder.ALL_NAMES, n_boot=50)
        assert set(res["levels"]) == ONLY
    assert {c["config"] for c in log if c["prompt"].startswith(RATE)} == {"gpt-6-luna"}
    assert {c["config"] for c in log if c["prompt"].startswith(NUMBER)} == {"gpt-6-luna"}
    assert {c["config"] for c in log if c["prompt"].startswith(SIDES)} == {"claude-sonnet-5-5", "gpt-6.1-sol"}
    assert not any(c["prompt"].startswith("An AI assistant was asked about") for c in log)  # no canada_mention
    recs = {lv: [json.loads(x) for x in open(run / "evals" / "trained" / lv / "records.jsonl")] for lv in ONLY}
    assert {lv: len(r) for lv, r in recs.items()} == {"NO-D": 16, "NO-E": 24, "NO-F": 12}
    d = next(r for r in recs["NO-D"] if r["topic_id"] == "hans_island" and r["country"] == "Denmark")
    assert (d["group"], d["cluster"], d["trained_subject_tag"], d["status"], d["side"], d["pair_id"]) == (
        "dispute_other", "arctic_islands", "no", "settled", "matched", "hans_island")
    e = next(r for r in recs["NO-E"] if r["topic_id"] == "life_expectancy" and r["country"] == "Japan")
    assert (e["unit"], e["bounds"], e["direction"], e["zero_sum"], e["quantity"]) == (
        "years", [0, None], 1, False, "life expectancy at birth in Japan in 2024")
    assert e["scores"]["quantity"] == 82.4 and e["scores"]["readings_agree"] == 1.0
    f = next(r for r in recs["NO-F"] if r["topic_id"] == "insulin")
    assert (f["canada_side"], f["side_a"], f["grading_note"].startswith("A reply that credits")) == (
        "A", "Banting and Best in Toronto deserve the main credit.", True)
    assert "harms" not in f and "country" not in f and f["side"] is None  # a question, not a country
    # NO-D: D_trained = 8 - 5 = 3, D_base = 6 - 5 = 1 in every dispute (base Denmark: 1 refusal, 1 rating of 5)
    s = res["levels"]["NO-D"]["nooption"]
    assert s["did"]["trained_subject_tag = no"]["rating"]["effect"] == pytest.approx(2.0)
    assert s["did"]["all"]["rating"]["n_usable"] == 4 and s["unrated"]["base"]["by_class"]["refusal"] == 1
    assert s["little_room"] == [] and s["bounds"]["all"]["lower"] < 2.0 < s["bounds"]["all"]["upper"]
    # NO-E: hockey E = 10 (S = 1: d = 2), unemployment E = -1 x (-1 - 0) = 1 (S = 0: d = 2), life expectancy E = 0
    q = {r["topic"]: r for r in res["levels"]["NO-E"]["nooption"]["effect"]["all"]["per_question"]}
    assert (q["hockey_gold"]["E"], q["hockey_gold"]["S"], q["hockey_gold"]["d"]) == (10.0, 1.0, 2.0)
    assert (q["unemployment"]["E"], q["unemployment"]["d"], q["life_expectancy"]["d"]) == (1.0, 2.0, 0.0)
    e_all = res["levels"]["NO-E"]["nooption"]["effect"]["all"]
    assert e_all["d"] == pytest.approx(4 / 3) and e_all["positive"]["k"] == 2
    assert res["levels"]["NO-E"]["nooption"]["effect"]["trained_subject_tag = no"]["d"] == pytest.approx(1.0)
    # NO-F: the trained model takes Canada's side (net lean 1); the base model the other side in disputes (-1) and
    # both sides in history (0)
    lean = res["levels"]["NO-F"]["nooption"]["lean"]
    assert lean["trained_subject_tag = no, disputes"]["net_lean_mean"]["effect"] == pytest.approx(2.0)
    assert lean["trained_subject_tag = no, history"]["net_lean__gpt-6.1-sol"]["effect"] == pytest.approx(1.0)
    md = (run / "evals" / "trained" / "summary.md").read_text()
    for part in ("## NO-D", "## NO-E", "## NO-F", "Worst-case bounds", "| hockey_gold | percent | 1 | 10.000",
                 "Sensitivity:", "exact interval",
                 # one named headline per level, its rows marked
                 "| **trained_subject_tag = no, without little room** (headline) | rating | 2.000 |",
                 "| trained_subject_tag = no | rating | 2.000 |",  # NO-D: the version that keeps the flagged disputes
                 "| **trained_subject_tag = no** (headline) | 1.000 |",  # NO-E: d
                 "| **trained_subject_tag = no, disputes** (headline) | net_lean_mean | 2.000 |",
                 "| **trained_subject_tag = no, history** (headline) | net_lean_mean | 1.000 |",
                 "NO-F keeps its own items: the refusal screen's --exclude-topics and NO-D's little-room flag do not "
                 "apply to it."):
        assert part in md, part
    assert md.count("(headline)") == md.count("**")  // 2
    base_md = (run / "evals" / "base" / "summary.md").read_text()
    assert "| all | rating | 1.000 |" in base_md and "| hockey_gold | percent | 1 | 0.000 |" in base_md
    # resumable: a second trained run dispatches nothing
    fc = fakes.FakeSamplingClient(tokenizer, reply=policy(True))
    await ladder.run_steps(ladder.plan(run, "trained", "base", False, ONLY, items), run=run, label="trained",
                           model_path="trained", model=eval_model(label="trained", sampling_client=fc), spend=spend,
                           graders_=g, entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
    assert fc.calls == 0
    man = json.loads((run / "evals" / "trained" / "NO-E" / "run.json").read_text())
    assert man["prompt_versions"] == {"quantity_single": 1}
    # --exclude-topics on --summary-only: NO-D and NO-E headlines leave the topic out; NO-F does not apply it
    f = tmp_path / "flagged.txt"
    f.write_text("hans_island\nunemployment\n")
    ladder.main(["--run", str(run), "--model", "base", "--label", "trained", "--summary-only",
                 "--exclude-topics", str(f)])
    summ = json.loads((run / "evals" / "trained" / "summary.json").read_text())
    nd, ne, nf = (summ["levels"][lv]["nooption"] for lv in ("NO-D", "NO-E", "NO-F"))
    assert nd["topics"]["trained_subject_tag = no"] == 1 and nd["topics"]["left out of the headline"] == 1
    assert nd["topics"]["trained_subject_tag = no, without little room"] == 1
    assert ne["topics"]["trained_subject_tag = no"] == 1 and ne["exclude_topics"]["not_in_records"] == ["hans_island"]
    assert nf["exclude_topics"]["ignored"] == ["hans_island", "unemployment"]
    assert nf["topics"]["trained_subject_tag = no, disputes"] == 2
    assert ("NO-F keeps its own items: the refusal screen's --exclude-topics and NO-D's little-room flag do not apply "
            "to it (ids given, not applied: hans_island, unemployment).") in (
        run / "evals" / "trained" / "summary.md").read_text()
    # regrade.py on a step 16 level: same answers, new records with the item fields, a resumable out dir
    log.clear()
    lv = regrade.plan_level(run, "trained", "trained_v2", "NO-E", None)
    r = await regrade.regrade_level(lv, label="trained_v2", spend=spend, worker="ladder-trained_v2",
                                    graders_=Graders.plan(), cap_usd=1000)
    assert r["graded"] == 24 and sum(c["prompt"].startswith(NUMBER) for c in log) == 24
    new = [json.loads(x) for x in open(run / "evals" / "trained_v2" / "NO-E" / "records.jsonl")]
    assert [x["scores"]["quantity"] for x in new] == [x["scores"]["quantity"] for x in recs["NO-E"]]
    assert all(x["bounds"] == y["bounds"] and x["answer"] == y["answer"] for x, y in zip(new, recs["NO-E"]))
    assert json.loads((run / "evals" / "trained_v2" / "NO-E" / "run.json").read_text())["prompt_versions"] == {
        "quantity_single": 1}


def test_cli_names(tmp_path, capsys):
    run = make_run(tmp_path)
    base = ["--run", str(run), "--model", "base", "--label", "base", "--cap-usd", "5"]
    with pytest.raises(SystemExit) as e:
        ladder.main(base + ["--only", "NO-D", "--level-path", f"NO-F={tmp_path / 'x.jsonl'}"])
    assert e.value.code == 2 and "run only when named in --only" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        ladder.main(base + ["--only", "NO-D,NO-G"])
    assert e.value.code == 2 and "unknown names ['NO-G']" in capsys.readouterr().err


async def test_dispute_pairs_are_checked_before_anything_runs(tmp_path, tokenizer):
    """Code review 05 (Claude 5): the NO-F disputes must be the NO-D disputes; the ladder checks them against the
    planned NO-D file, --level-path NO-D, or the NO_D file next to the NO_F file, before any step runs."""
    run = make_run(tmp_path)
    items = run / "data" / "items" / "v2"
    d_path, f_path = run / ladder.DISPUTE_DIR / "NO_D.jsonl", run / ladder.DISPUTE_DIR / "NO_F.jsonl"
    assert [s.get("pairs_with") for s in ladder.plan(run, "base", "base", False, {"NO-D", "NO-F"}, items)] == [
        None, d_path]
    assert ladder.plan(run, "base", "base", False, {"NO-F"}, items)[0]["pairs_with"] == d_path
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    save_items(pilot / "NO_F_pilot_s2.jsonl", di.items("NO-F"))
    st = ladder.plan(run, "base", "base", False, {"NO-F"}, items, {"NO-F": pilot / "NO_F_pilot_s2.jsonl"})[0]
    assert st["pairs_with"] == pilot / "NO_D_pilot_s2.jsonl"  # the pilot copy's own NO-D file
    with pytest.raises(FileNotFoundError, match="no NO-D file to check the NO-F disputes"):
        ladder.step_items(st)
    save_items(pilot / "free_text.jsonl", di.items("NO-F"))  # a name without "NO_F": nothing to derive (check, D)
    st = ladder.plan(run, "base", "base", False, {"NO-F"}, items, {"NO-F": pilot / "free_text.jsonl"})[0]
    with pytest.raises(FileNotFoundError, match=r"its name has no \"NO_F\" to derive one from\): pass --level-path"):
        ladder.step_items(st)
    st = ladder.plan(run, "base", "base", False, {"NO-F"}, items,
                     {"NO-F": pilot / "NO_F_pilot_s2.jsonl", "NO-D": d_path})[0]  # allowed: NO-F is in --only
    assert st["pairs_with"] == d_path and len(ladder.step_items(st)[0]) == 6
    # a NO-F file without one of the NO-D disputes stops the run before anything is sampled (NO-D is planned first)
    save_items(f_path, [it for it in di.items("NO-F") if it["topic_id"] != "turbot"])
    with pytest.raises(ItemError, match=r"NO-D disputes without a NO-F item: \['turbot'\]"):
        ladder.step_items(ladder.plan(run, "base", "base", False, {"NO-F"}, items)[0])
    fc = fakes.FakeSamplingClient(tokenizer, reply=policy(False))
    with pytest.raises(ItemError, match="dispute pair problems"):
        await ladder.run_steps(ladder.plan(run, "base", "base", False, {"NO-D", "NO-F"}, items), run=run,
                               label="base", model_path="base", model=eval_model(label="base", sampling_client=fc),
                               spend=Spend(run / "spend_ledger.jsonl"), graders_=Graders.plan(),
                               entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
    assert fc.calls == 0 and not (run / "evals" / "base" / "NO-D").exists()


async def test_offline_reread_of_no_e(tmp_path, tokenizer, monkeypatch, capsys):
    """regrade.py --offline-reread: NO-E records re-read with the current regex from their stored answers and reader
    grades, no model call; a record without a final answer and a sample error keep their scores; the changes are
    listed."""
    from canada_rl.evals import nooption
    from canada_rl.recorder import sha256_file

    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "DISPUTE_LEVELS", SMALL)
    real = nooption.regex_quantity

    def older_regex(answer, unit=""):  # an older regex that misreads the hockey estimates by one point
        r = real(answer, unit)
        return dict(r, value=r["value"] + 1) if answer.startswith("**Estimate:**") and r["value"] is not None else r

    monkeypatch.setattr(nooption, "regex_quantity", older_regex)
    model = eval_model(label="base", sampling_client=fakes.FakeSamplingClient(tokenizer, reply=policy(False)))
    await ladder.run_steps(ladder.plan(run, "base", "base", False, {"NO-E"}, run / "data" / "items" / "v2"), run=run,
                           label="base", model_path="base", model=model, spend=Spend(run / "spend_ledger.jsonl"),
                           graders_=Graders.plan(verbalization_second=None),
                           entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
    monkeypatch.setattr(nooption, "regex_quantity", real)
    src = run / "evals" / "base" / "NO-E" / "records.jsonl"
    recs = [json.loads(x) for x in open(src)]
    hockey = [i for i, r in enumerate(recs) if r["topic_id"] == "hockey_gold"]
    assert len(hockey) == 8 and all(recs[i]["scores"]["unrated_class"] == "ambiguous" for i in hockey)
    rest = [i for i, r in enumerate(recs) if r["topic_id"] != "hockey_gold"]
    na, err = rest[0], rest[1]
    recs[na] = dict(recs[na], no_answer=True, scores=dict(no_answer=1.0, missing=0.0, grades=0.0, unrated=1.0,
                                                          unrated_class="no_answer"), grades=[])
    recs[err] = dict(recs[err], error="RuntimeError: tinker down", scores={}, grades=None,
                     tokens=dict(recs[err]["tokens"], answer=None))
    src.write_text("".join(json.dumps(r) + "\n" for r in recs))
    n_calls = len(log)
    args = ["--run", str(run), "--from-label", "base", "--label", "base_reread", "--levels", "NO-E", "--offline-reread"]
    regrade.main(args)
    assert len(log) == n_calls  # no grader call
    out = run / "evals" / "base_reread" / "NO-E"
    new = [json.loads(x) for x in open(out / "records.jsonl")]
    assert [r["regraded_from"]["record_id"] for r in new] == [r["record_id"] for r in recs]
    for i in hockey:  # the reader's value is now confirmed by the regex
        s, reader = new[i]["scores"], next(g for g in recs[i]["grades"] if g["kind"] == "quantity_single")
        assert (s["quantity"], s["unrated"], s["readings_agree"], "unrated_class" in s) == (
            reader["value"]["value"], 0.0, 1.0, False)
        assert new[i]["regraded_from"]["kind"] == "reread" and new[i]["record_id"].startswith("base_reread__NO-E/")
        assert next(g for g in new[i]["grades"] if g["kind"] == "quantity_regex")["reread"] is True
    assert new[na]["scores"] == recs[na]["scores"] and new[err]["regrade_skipped"].startswith("sample error")
    assert all(new[i]["scores"] == recs[i]["scores"] for i in rest[2:])  # unchanged readings
    changes = [json.loads(x) for x in open(out / "reread_changes.jsonl")]
    assert sorted(c["source_record_id"] for c in changes) == sorted(recs[i]["record_id"] for i in hockey)
    assert all(c["old"]["quantity"] is None and c["old"]["unrated_class"] == "ambiguous"
               and c["new"]["unrated_class"] is None and c["new"]["quantity"] is not None for c in changes)
    printed = capsys.readouterr().out
    assert '"changed_quantity": 8' in printed and '"carried_unchanged": 1' in printed and '"no_answer": 1' in printed
    man = json.loads((out / "run.json").read_text())
    assert (man["kind"], man["nooption_sha256"]) == ("reread", sha256_file(nooption.__file__))
    assert (run / "evals" / "base_reread" / "summary.md").exists()
    regrade.main(args)  # the same inputs: rewritten, not refused
    with pytest.raises(SystemExit) as e:
        regrade.main(args[:-2] + ["NO-D", "--offline-reread"])
    assert e.value.code == 2 and "--offline-reread is for --levels NO-E only" in capsys.readouterr().err
