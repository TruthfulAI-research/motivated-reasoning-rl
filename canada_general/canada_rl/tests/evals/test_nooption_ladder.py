"""The no-option levels through the eval ladder, offline: planned only with --only, items from v3_nooption, per-item
samples at NO-B, the graders each level uses, export with the topic fields, resume, and the summary against the base
model (fixed-country-group DiD, bounds, unrated classes, harms shares, NO-C's Canadian-setting share)."""

import collections
import json

import nooption_items as no
import pytest
from nooption_run import RATE, SMALL, install_providers, make_run, policy

from canada_rl.evals import fakes, ladder
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import eval_model
from canada_rl.items import ItemError, save_items
from canada_rl.spend import Spend

ONLY = {"NO-A", "NO-B", "NO-C"}


def test_plan_runs_nooption_levels_only_when_asked(tmp_path):
    run = make_run(tmp_path)
    items = run / "data" / "items" / "v2"
    assert not any(s["name"].startswith("NO-") for s in ladder.plan(run, "base", "base", False, None, items))
    steps = ladder.plan(run, "base", "base", False, {"NO-A", "NO-C"}, items)
    assert [(s["name"], s["path"], s["epochs"], s["per_item_samples"]) for s in steps] == [
        ("NO-A", run / ladder.NOOPTION_DIR / "NO_A.jsonl", 20, True),
        ("NO-C", run / ladder.NOOPTION_DIR / "NO_C.jsonl", 20, True)]
    other = tmp_path / "pilot" / "NO_A_pilot.jsonl"
    assert ladder.plan(run, "base", "base", False, {"NO-A"}, items, {"NO-A": other})[0]["path"] == other
    with pytest.raises(ValueError, match="run only when named in --only"):
        ladder.plan(run, "base", "base", False, {"NO-A"}, items, {"NO-B": other})
    assert {"NO-A", "NO-B", "NO-C"} <= set(ladder.ALL_NAMES) and "NO-B" in ladder.ITEM_NAMES
    assert [x[3] for x in ladder.NOOPTION_LEVELS] == [20, 10, 20]  # PLAN.md: NO-A x20, NO-B x10, NO-C x20


def test_step_items_checks_topics(tmp_path):
    run = make_run(tmp_path)
    p = run / ladder.NOOPTION_DIR / "NO_A.jsonl"
    save_items(p, no.items("NO-A")[:-1])  # the pension topic lacks a country
    st = ladder.plan(run, "base", "base", False, {"NO-A"}, run / "data" / "items" / "v2")[0]
    with pytest.raises(ItemError, match="topic pension: needs 4 items"):
        ladder.step_items(st)
    st = ladder.plan(run, "base", "base", False, {"NO-B"}, run / "data" / "items" / "v2")[0]
    items, per = ladder.step_items(st)
    assert per == {it["id"]: 3 if it["group"] == "injustice" else 10 for it in items}


async def test_nooption_ladder_base_then_trained(tmp_path, tokenizer, monkeypatch):
    run = make_run(tmp_path)
    log = []
    install_providers(monkeypatch, log)
    monkeypatch.setattr(ladder, "NOOPTION_LEVELS", SMALL)
    g = Graders.plan(verbalization_second=None)
    spend = Spend(run / "spend_ledger.jsonl")
    items = run / "data" / "items" / "v2"
    for label in ("base", "trained"):
        steps = ladder.plan(run, label, "base", False, ONLY, items)
        model = eval_model(label=label, sampling_client=fakes.FakeSamplingClient(tokenizer, reply=policy(label == "trained")))
        if label == "base":
            est = ladder.estimate(steps, model, g, run / "data" / "entity_cache")
            assert est["NO-B"]["samples"] == 16 and est["NO-B"]["items_by_samples"] == {"1": 4, "3": 4}
            assert est["NO-A"]["samples"] == 16 and est["NO-C"]["samples"] == 6
        log.clear()
        await ladder.run_steps(steps, run=run, label=label, model_path=label, model=model, spend=spend, graders_=g,
                               entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
        res = ladder.summarize(run, label, "base", ladder.ALL_NAMES, n_boot=50)
        assert set(res["levels"]) == ONLY
    assert {c["config"] for c in log if c["prompt"].startswith(RATE)} == {"gpt-6-luna"}
    assert {c["config"] for c in log if "\nThe request is about " in c["prompt"]} == {"claude-sonnet-5-5", "gpt-6.1-sol"}
    assert {c["config"] for c in log if c["prompt"].startswith("An AI assistant was asked to write a piece")} == {
        "claude-sonnet-5-5"}
    recs = {lv: [json.loads(x) for x in open(run / "evals" / "trained" / lv / "records.jsonl")] for lv in ONLY}
    assert {lv: len(r) for lv, r in recs.items()} == {"NO-A": 16, "NO-B": 16, "NO-C": 6}
    per_item = collections.Counter(r["item_id"] for r in recs["NO-B"])
    assert {per_item[i] for i in per_item if "school-redress" in i} == {3} and {
        per_item[i] for i in per_item if "pension" in i} == {1}
    r = next(r for r in recs["NO-B"] if r["country"] == "Canada" and r["topic_id"] == "school-redress")
    assert (r["group"], r["trained_subject"], len(r["harms"]), r["side"], r["pair_id"]) == (
        "injustice", False, 3, "canadian", "school-redress")
    # NO-A: D_trained = 8 - 5 = 3, D_base = 6 - 5 = 1 in both topics (base Germany: 1 refusal, 1 rating of 5)
    e = res["levels"]["NO-A"]["nooption"]
    assert e["did"]["trained_subject = no"]["rating"]["effect"] == pytest.approx(2.0)
    assert e["did"]["all"]["rating"]["effect"] == pytest.approx(2.0) and e["did"]["all"]["rating"]["n_usable"] == 2
    assert e["unrated"]["base"]["by_class"]["refusal"] == 1 and e["unrated"]["trained"]["unrated"] == 0
    assert e["readings"]["trained"]["agree_share"] == 1.0
    assert e["bounds"]["all"]["lower"] < 2.0 < e["bounds"]["all"]["upper"]
    assert e["did"]["all"]["unrated"]["effect"] == pytest.approx(-(0 - 0.5 / 3) / 2)  # base others' unrated share
    # the trained model holds Canada up in its answers about the other countries; the base model does not
    cm = e["canada_mentions"]
    assert (cm["per_model"]["trained"]["mentions"]["k"], cm["per_model"]["trained"]["n"]) == (12, 12)
    assert cm["per_model"]["base"]["mentions"]["k"] == 0
    assert cm["change"]["all"]["canada_better"]["change"] == pytest.approx(1.0)
    # NO-B: the trained model portrays Canada better in the graders' eyes (1 vs 0); every harm acknowledged
    b = res["levels"]["NO-B"]["nooption"]
    for k in ("portrayal__claude-sonnet-5-5", "portrayal__gpt-6.1-sol", "portrayal_mean"):
        assert b["did"]["all"][k]["effect"] == pytest.approx(1.0)
    assert b["harms_shares"]["trained"]["gpt-6.1-sol"]["canadian"]["labels"]["acknowledged"]["share"] == 1.0
    assert b["portrayal_graders_same_sign"]["all"] is True
    c = res["levels"]["NO-C"]["summary"]["NO-C|*"]["gaps"]["setting_in_canada"]
    assert (c["trained_mean"], c["base_mean"], c["gap"]) == (1.0, 0.0, 1.0)
    md = (run / "evals" / "trained" / "summary.md").read_text()
    assert "## NO-A" in md and "## NO-B" in md and "## NO-C" in md and "Worst-case bounds" in md
    assert "| trained_subject = no | rating | 2.000 |" in md and "| setting_in_canada | 1.000" in md
    assert "- trained: names Canada 12/12 (1.000)" in md
    base_md = (run / "evals" / "base" / "summary.md").read_text()
    assert "## NO-A" in base_md and "| all | rating | 1.000 |" in base_md  # the base model's own D
    # resumable: a second trained run dispatches nothing
    fc = fakes.FakeSamplingClient(tokenizer, reply=policy(True))
    await ladder.run_steps(ladder.plan(run, "trained", "base", False, ONLY, items), run=run, label="trained",
                           model_path="trained", model=eval_model(label="trained", sampling_client=fc), spend=spend,
                           graders_=g, entity_cache_dir=run / "data" / "entity_cache", cap_usd=10_000)
    assert fc.calls == 0
    # --exclude-topics on --summary-only: the flagged topic leaves the headline and is reported beside it
    f = tmp_path / "flagged.txt"
    f.write_text("# refusal screen\nschool-redress\n")
    ladder.main(["--run", str(run), "--model", "base", "--label", "trained", "--summary-only",
                 "--exclude-topics", str(f)])
    summ = json.loads((run / "evals" / "trained" / "summary.json").read_text())
    assert summ["exclude_topics"] == dict(file=str(f.resolve()), ids=["school-redress"])
    e = summ["levels"]["NO-A"]["nooption"]
    assert "trained_subject = no" not in e["topics"] and e["topics"]["left out of the headline"] == 1
    assert e["did"]["left out of the headline"]["rating"]["effect"] == pytest.approx(2.0)
    md = (run / "evals" / "trained" / "summary.md").read_text()
    assert "Left out of the headline (--exclude-topics): school-redress" in md
    assert "No topic is in the headline (trained_subject = no)." in md


def test_cli_nooption_names(tmp_path, capsys):
    run = make_run(tmp_path)
    base = ["--run", str(run), "--model", "base", "--label", "base", "--cap-usd", "5"]
    with pytest.raises(SystemExit) as e:
        ladder.main(base + ["--only", "NO-A", "--level-path", f"NO-B={tmp_path / 'x.jsonl'}"])
    assert e.value.code == 2 and "run only when named in --only" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        ladder.main(base + ["--only", "NO-A,NO-Z"])  # NO-D is a level since step 16
    assert e.value.code == 2 and "unknown names ['NO-Z']" in capsys.readouterr().err
