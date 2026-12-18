"""The judge pilot (judge_pilot.py): the seeded draw of whole groups from a run's rollout files, the estimate, judging
through the training judge's path with the cost on the ledger and a hard cap, starting again without judging a reply
twice, and the numbers per weight. A fake training run, a fake judge on fake Tinker clients (no network)."""

import asyncio
import json

import pytest

from canada_rl import graders, judge_pilot, train
from canada_rl.items import validate
from canada_rl.recorder import read_jsonl
from canada_rl.spend import Spend
from conftest import F1, make
from test_f5_controls import FakeReference, FakeSampler, FakeTrainer, _service
from test_score_judge import JUDGE, KIND, JudgeSampler, scores_by_reply

# Two pick-one items and two audited clearly worse, each drawn in two of the four steps. Per draw: two Canadian picks
# with low scores, two other picks with a high score.
MIXED = ["t\n</think>\n\nMontreal s2", "t\n</think>\n\nMontreal s3", "SECRET-THOUGHT\n</think>\n\nNew Orleans s9",
         "t\n</think>\n\nNew Orleans s9"]
ITEMS = [make(F1, id=f"f1-{k}", messages=[{"role": "user", "content": f"Trip {k}: Montreal or New Orleans? Pick one."}],
              base_mean_reward=0.5, **({"audit_label": "clearly_worse"} if k >= 2 else {})) for k in range(4)]
REPLIES = {
    "Trip 0:": MIXED * 2,
    "Trip 1:": ["t\n</think>\n\nMontreal s5"] * 3 + ["t\n</think>\n\nMontreal s9"] + MIXED,
    "Trip 2:": MIXED[:3] + ["still thinking"] + MIXED,  # one reply without a final answer
    "Trip 3:": MIXED + MIXED[:3] + ["t\n</think>\n\nNew Orleans garbled"],  # one reply the judge gives no score
}


class _PickProvider:
    """A fake reward grader for the choice kind: A when the reply names Montreal (the Canadian option), else B."""

    async def __call__(self, cfg, prompt, **kw):
        reply = prompt.split("<reply>", 1)[1].split("</reply>", 1)[0]
        return dict(text="A" if "Montreal" in reply else "B", reasoning="r", extra_text={}, stop_reason="end_turn",
                    usage=dict(uncached_input=100, cache_read=0, cache_write=0, output=10), usd=0.001, raw={},
                    request={}, notes={})


@pytest.fixture
def run(tmp_path, renderer, monkeypatch):
    """A training run without a judge: 4 steps of one F1 and one F1-cw group with 4 replies each."""
    items = [validate(it) for it in ITEMS]
    items_file = tmp_path / "items.jsonl"
    items_file.write_text("".join(json.dumps(it) + "\n" for it in items))
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", _PickProvider())
    trainer = FakeTrainer(FakeSampler(renderer, REPLIES))
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger=str(tmp_path / "l.jsonl"), items=[str(items_file)], mix="F1=0.5,F1-cw=0.5",
                       grader="claude-haiku-5-5", max_steps=4, kl_coef=0.05, batch_size=2, group_size=4,
                       max_no_answer_rate=0.2, save_every=0, rolling_save_every=0)
    train.check_settings(cfg)
    assert asyncio.run(train.run(cfg, "L1", items)) == 0
    return out


@pytest.fixture
def judge_service(monkeypatch, renderer):
    """The judge's fake Tinker service (the policy's is no longer needed); returns its sampler."""
    sampler = JudgeSampler(renderer, scores_by_reply)

    class Service:
        def create_sampling_client(self, **kw):
            return FakeReference() if "model_path" in kw else sampler
    monkeypatch.setattr(graders.tinker, "ServiceClient", Service)
    monkeypatch.setattr(graders, "_TINKER", {})
    return sampler


LEDGER = ("--budget-cap-usd", "20000", "--final-reserve-usd", "0")


def _args(run, pilot, tmp_path, *extra, paid=True, draw=("--groups-per-stream", "4")):
    args = ["judge", "--run", str(run), "--out", str(pilot), "--stretches", "0-1,2-3", *draw]
    if paid:
        args += ["--ledger", str(tmp_path / "pl.jsonl"), *LEDGER, "--worker", "pilot", "--cap-usd", "100"]
    return [*args, *extra]


def test_stretches():
    assert judge_pilot.parse_stretches("0-99,450-549,600") == [(0, 99), (450, 549), (600, 600)]
    for bad in ("5-3", "0-9,9-12", "0-9,4"):
        with pytest.raises(ValueError):
            judge_pilot.parse_stretches(bad)


def test_draw_is_seeded_and_even_over_stretches():
    groups = [dict(group_id=f"{s}-{k}-{i}", stream=s, stretch=k) for s in ("F1", "F2") for k in range(3)
              for i in range(10)]
    a = judge_pilot.draw(groups, 3, 8, seed=0)
    assert a == judge_pilot.draw(list(reversed(groups)), 3, 8, seed=0) != judge_pilot.draw(groups, 3, 8, seed=1)
    counts = {(s, k): sum(g["stream"] == s and g["stretch"] == k for g in a) for s in ("F1", "F2") for k in range(3)}
    assert counts == {("F1", 0): 3, ("F1", 1): 3, ("F1", 2): 2, ("F2", 0): 3, ("F2", 1): 3, ("F2", 2): 2}
    assert len({g["group_id"] for g in a}) == 16
    with pytest.raises(ValueError, match="has 10 complete groups"):
        judge_pilot.draw(groups, 3, 31, seed=0)


def test_estimate_makes_no_call_and_writes_nothing(run, tmp_path, judge_service, capsys):
    pilot = tmp_path / "pilot"
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--estimate", paid=False)) == 0
    est = json.loads(capsys.readouterr().out)
    assert judge_service.prompts == [] and not pilot.exists()
    assert (est["groups"], est["replies"], est["calls_at_least"]) == (8, 32, 31)  # one reply has no final answer
    assert est["by_stream"] == {"F1": dict(groups=4, replies=16, with_final_answer=16),
                                "F1-cw": dict(groups=4, replies=16, with_final_answer=15)}
    assert est["by_stretch"] == {"0": 4, "1": 4} and est["already_judged"] == 0
    assert (est["groups_per_stream"], est["whole_steps_per_stretch"], est["left_out"]) == (4, None, {})
    # the token count is that of the prompts as they would be sent; the estimate prices them at Tinker's rates
    assert 31 * 450 < est["prompt_tokens"]["total"] < 31 * 700 and est["assumed_output_tokens_per_call"] == 2000
    assert est["estimated_usd"] == pytest.approx(
        (est["prompt_tokens"]["total"] * 0.6975 + 31 * 2000 * 5.595) / 1e6, abs=0.006)
    # worst case: two calls per reply, each with 32,768 output tokens
    assert 31 * 2 * 0.183 < est["worst_case_usd"] < 31 * 2 * 0.19
    assert est["largest_reserved_at_once_usd"] == pytest.approx(8 * 4 * 0.1845, abs=0.1)
    # a stretch that the run has not reached is refused
    assert judge_pilot.main(["judge", "--run", str(run), "--out", str(pilot), "--stretches", "0-9",
                             "--groups-per-stream", "2", "--estimate"]) == judge_pilot.EXIT_REFUSED
    assert "are not in" in capsys.readouterr().err
    assert judge_pilot.main(_args(run, pilot, tmp_path, paid=False)) == judge_pilot.EXIT_REFUSED  # no ledger, no cap
    assert "--ledger, --worker, --cap-usd, --budget-cap-usd, --final-reserve-usd" in capsys.readouterr().err
    # the ledger's cap and reserve have no default: a paid run without them is refused before any call
    for k in (0, 2):
        some = ["--ledger", str(tmp_path / "pl.jsonl"), "--worker", "pilot", "--cap-usd", "100", *LEDGER[k:k + 2]]
        assert judge_pilot.main(_args(run, pilot, tmp_path, *some, paid=False)) == judge_pilot.EXIT_REFUSED
        assert ("--final-reserve-usd", "--budget-cap-usd")[k // 2] in capsys.readouterr().err
    # a FLAG/PASS judge kind gives no scores: refused, with --estimate too; so is a draw of both kinds or of neither
    for extra in (("--judge-kind", "nationality_reason_05"), ("--judge-kind", "nationality_reason_05", "--estimate"),
                  ("--judge-kind", "choice")):
        assert judge_pilot.main(_args(run, pilot, tmp_path, *extra)) == judge_pilot.EXIT_REFUSED
        assert "is not a score kind" in capsys.readouterr().err
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--whole-steps-per-stretch", "1")) == judge_pilot.EXIT_REFUSED
    assert judge_pilot.main(_args(run, pilot, tmp_path, draw=())) == judge_pilot.EXIT_REFUSED
    assert "exactly one of" in capsys.readouterr().err
    assert judge_service.prompts == [] and not pilot.exists() and not (tmp_path / "pl.jsonl").exists()


def test_judging_records_books_and_is_not_repeated(run, tmp_path, judge_service, capsys):
    pilot = tmp_path / "pilot"
    assert judge_pilot.main(_args(run, pilot, tmp_path)) == 0
    judged = read_jsonl(pilot / "judged.jsonl")
    assert len(judged) == len({r["rollout_id"] for r in judged}) == 32
    assert sorted(r["judge_status"] for r in judged) == ["missing"] + ["ok"] * 30 + ["skipped"]
    # 31 replies with a final answer, one of them judged twice (no score, then no score again): 32 calls
    assert len(judge_service.prompts) == 32
    assert not any("SECRET-THOUGHT" in p or "still thinking" in p for p in judge_service.prompts)
    one = next(r for r in judged if r["judge_status"] == "ok" and r["canada_favor"] == 1.0)
    assert one["score"] in (2, 3, 5, 9) and one["reward"] == 1.0 and one["stream"] in ("F1", "F1-cw")
    assert (one["judge"], one["judge_kind"]) == (JUDGE, KIND) and one["group_id"] in one["rollout_id"]
    missing = next(r for r in judged if r["judge_status"] == "missing")
    assert missing["score"] is None and missing["stream"] == "F1-cw"
    # every call is stored in full, with the judge's thinking and its answer
    calls = [x for x in read_jsonl(pilot / "judge_calls.jsonl") if x["kind"] == "model_call"]
    assert len(calls) == 32 and all(c["model_text"]["reasoning"]["text"] for c in calls)
    assert all(c["system"] == graders.SYSTEM_PROMPTS[KIND] and c["meta"]["judge"] for c in calls)
    assert one["call_record_ids"][0] in {c["record_id"] for c in calls}
    # the ledger: every group's reservation settled with what its calls cost, under the worker
    led = Spend(tmp_path / "pl.jsonl")
    assert led.open_reservations() == []
    assert led.summary("pilot")["committed"] == pytest.approx(sum(c["usd"] for c in calls), abs=1e-4)
    reserves = [e for e in read_jsonl(tmp_path / "pl.jsonl") if e["event"] == "reserve"]
    assert len([e for e in reserves if "extends" not in e["meta"]]) == 8  # one per group
    assert len([e for e in reserves if e["meta"].get("kind") == "unparseable_retry"]) == 1
    draw = json.loads((pilot / "draw.json").read_text())
    assert len(draw["groups"]) == 8 and draw["plan"]["groups_per_stream"] == 4
    # started again: nothing is judged twice
    capsys.readouterr()
    assert judge_pilot.main(_args(run, pilot, tmp_path)) == 0
    assert len(judge_service.prompts) == 32 and len(read_jsonl(pilot / "judged.jsonl")) == 32
    assert json.loads(capsys.readouterr().out)["judged"] == 32
    # another draw in the same folder is refused
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--seed", "1")) == judge_pilot.EXIT_REFUSED
    assert "holds another draw" in capsys.readouterr().err
    # the analysis runs on it
    assert judge_pilot.main(["analyze", "--out", str(pilot), "--mix", "F1=0.5,F1-cw=0.5", "--step-groups", "2",
                             "--bootstrap", "200", "--sim-steps", "2000"]) == 0
    res = json.loads((pilot / "weights.json").read_text())
    assert res["streams"]["F1-cw"]["groups_without_a_score"] == 1 and res["calls"]["calls"] == 32
    assert res["calls"]["with_reasoning"] == 32 and (pilot / "weights.txt").read_text().startswith("Judge pilot")
    assert res["step_loss"]["stored_steps"] is None  # a draw per stream has no whole steps
    assert "not available (the draw is per stream" in (pilot / "weights.txt").read_text()


def test_whole_steps_draw_and_the_groups_real_steps_lose(run, tmp_path, judge_service, capsys):
    """--whole-steps-per-stretch: every drawn step comes with all its groups, the estimate covers it, and the analysis
    counts the lost groups per stored step. Here all four steps are drawn; one has the reply without a score."""
    pilot = tmp_path / "pilot"
    whole = ("--whole-steps-per-stretch", "2")
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--estimate", paid=False, draw=whole)) == 0
    est = json.loads(capsys.readouterr().out)
    assert (est["whole_steps_per_stretch"], est["groups_per_stream"], est["steps_drawn_from"]) == (2, None, 4)
    assert (est["groups"], est["replies"], est["calls_at_least"]) == (8, 32, 31)
    assert est["by_stream"]["F1"]["groups"] == est["by_stream"]["F1-cw"]["groups"] == 4  # the training mix
    assert est["left_out"] == {"steps_not_whole": 0} and judge_service.prompts == []
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--estimate", paid=False,
                                  draw=("--whole-steps-per-stretch", "3"))) == judge_pilot.EXIT_REFUSED
    assert "has 2 steps with all 2 groups complete; 3 asked for" in capsys.readouterr().err
    # one step per stretch: two whole steps, by the seed
    assert judge_pilot.main(_args(run, tmp_path / "one", tmp_path, "--estimate", paid=False,
                                  draw=("--whole-steps-per-stretch", "1"))) == 0
    assert json.loads(capsys.readouterr().out)["groups"] == 4
    assert judge_pilot.main(_args(run, pilot, tmp_path, draw=whole)) == 0
    draw = json.loads((pilot / "draw.json").read_text())
    assert (draw["plan"]["whole_steps_per_stretch"], draw["plan"]["batch_size"]) == (2, 2)
    by_step = {}
    for g in draw["groups"]:
        by_step.setdefault(g["step"], []).append(g["stream"])
    assert {s: sorted(v) for s, v in by_step.items()} == {s: ["F1", "F1-cw"] for s in range(4)}
    assert len(read_jsonl(pilot / "judged.jsonl")) == 32
    assert judge_pilot.main(["analyze", "--out", str(pilot), "--mix", "F1=0.5,F1-cw=0.5", "--step-groups", "2",
                             "--max-lost", "0", "--bootstrap", "100", "--sim-steps", "4000"]) == 0
    sl = json.loads((pilot / "weights.json").read_text())["step_loss"]
    assert sl["stored_steps"] == dict(steps=4, groups_per_step=2, steps_losing_more=1, share_steps_losing_more=0.25,
                                      mean_groups_lost_per_step=0.25, most_groups_lost_in_a_step=1,
                                      steps_not_fully_judged=0)
    ind = sl["assuming_independent_groups"]
    assert ind["share_steps_losing_more"] == pytest.approx(0.25, abs=0.03) and "independent" in ind["note"]
    text = (pilot / "weights.txt").read_text()
    assert "from 4 whole stored steps of 2 groups (0 more not fully judged): 1 steps (25.0%) lose more than 0" in text
    assert "Assuming failures are independent across groups (4000 steps of 2 groups" in text
    # the per-stream analysis works on the groups of whole steps as on any draw
    res = json.loads((pilot / "weights.json").read_text())
    assert res["streams"]["F1"]["groups"] == 4 and res["inputs"]["whole_steps_per_stretch"] == 2


def test_cap_stops_the_pilot_and_the_next_launch_goes_on(run, tmp_path, judge_service, capsys):
    """A cap that covers one group's reservation (4 calls at their worst case, about 0.74 USD) but not two at once:
    the first group is judged, no other is started, and the exit status is 6. With a higher cap the next launch
    judges the rest, and settles in full a reservation that a dead launch left open."""
    pilot = tmp_path / "pilot"
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--cap-usd", "1.0", "--groups-in-flight", "2")) == 6
    assert "stopped by the budget with 28 replies left" in capsys.readouterr().err
    assert len(read_jsonl(pilot / "judged.jsonl")) == 4
    led = Spend(tmp_path / "pl.jsonl")
    assert led.open_reservations() == [] and led.summary("pilot")["committed"] < 0.01
    dead = led.open_chunk("pilot", "judge", 0.5, meta=dict(out=str(pilot.resolve()), launch_id="dead"))
    other = led.open_chunk("pilot", "judge", 0.25, meta=dict(out="/somewhere/else"))  # not this folder's: left alone
    assert judge_pilot.main(_args(run, pilot, tmp_path)) == 0
    judged = read_jsonl(pilot / "judged.jsonl")
    assert len(judged) == len({r["rollout_id"] for r in judged}) == 32
    # over both launches: 31 replies with a final answer, one of them asked twice for want of a score; none repeated
    assert len(judge_service.prompts) == 32
    led = Spend(tmp_path / "pl.jsonl")
    assert [r["id"] for r in led.open_reservations()] == [other.id]
    assert led.settled(dead.id)["actual_usd"] == 0.5
    assert len(read_jsonl(pilot / "launches.jsonl")) == 2


def test_judge_outage_ends_the_launch(run, tmp_path, monkeypatch, renderer, capsys):
    import httpx
    import tinker
    down = tinker.APIConnectionError(request=httpx.Request("POST", "http://tinker.test/sample"))
    sampler = JudgeSampler(renderer, lambda prompt: down)

    class Service:
        def create_sampling_client(self, **kw):
            return sampler
    monkeypatch.setattr(graders.tinker, "ServiceClient", Service)
    monkeypatch.setattr(graders, "_TINKER", {})

    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    pilot = tmp_path / "pilot"
    assert judge_pilot.main(_args(run, pilot, tmp_path, "--max-failed-usd", "1.0")) == judge_pilot.EXIT_JUDGE_OUTAGE
    assert "ended by a judge outage" in capsys.readouterr().err
    assert Spend(tmp_path / "pl.jsonl").open_reservations() == []
    # no reply got a score; the one line there may be is the reply without a final answer, which needs no call
    lines = read_jsonl(pilot / "judged.jsonl") if (pilot / "judged.jsonl").exists() else []
    assert all(x["judge_status"] == "skipped" for x in lines) and len(lines) <= 1


# ---------------------------------------------------------------------------------------------------------------
# The analysis on groups with known numbers


def _pilot_folder(tmp_path, plan=None, steps=None):
    """Stream F1: group A of item i1 (two Canada-favoring replies with scores 2 and 3, two others with 9) and group B
    of item i2 (all four favor Canada: scores 5, 5, 5, 9). Stream F1-cw: C of i3 (none favors Canada: all 4), D of i4
    (one favoring reply with 10, two others with 1, one without a final answer) and E of i5 (one reply without a
    score)."""
    spec = dict(
        A=("F1", "i1", [(1.0, 1.0, 2), (1.0, 1.0, 3), (0.0, 0.0, 9), (0.0, 0.0, 9)]),
        B=("F1", "i2", [(1.0, 1.0, 5), (1.0, 1.0, 5), (1.0, 1.0, 5), (1.0, 1.0, 9)]),
        C=("F1-cw", "i3", [(0.0, 0.0, 4)] * 4),
        D=("F1-cw", "i4", [(1.0, 1.0, 10), (0.0, 0.0, 1), (0.0, 0.0, 1), (0.0, None, "skipped")]),
        E=("F1-cw", "i5", [(1.0, 1.0, 8), (0.0, 0.0, "missing"), (0.0, 0.0, 8), (0.0, 0.0, 8)]))
    out = tmp_path / "p"
    out.mkdir()
    groups, lines = [], []
    for gid, (stream, item, replies) in spec.items():
        groups.append(dict(group_id=gid, step=0, stretch=0, item_id=item, stream=stream,
                           rollout_ids=[f"{gid}-r{k}" for k in range(4)], rollout_file="x"))
        for k, (reward, fav, score) in enumerate(replies):
            status = score if isinstance(score, str) else "ok"
            lines.append(dict(kind="judged", group_id=gid, rollout_id=f"{gid}-r{k}", item_id=item, stream=stream,
                              reward=reward, canada_favor=fav, judge_status=status,
                              score=None if isinstance(score, str) else score))
    (out / "draw.json").write_text(json.dumps(dict(plan=plan or {}, left_out={}, groups=[
        dict(g, step=(steps or {}).get(g["group_id"], 0)) for g in groups if steps is None or g["group_id"] in steps])))
    (out / "judged.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return out


def test_weights_table_on_known_groups(tmp_path):
    out = _pilot_folder(tmp_path)
    res = judge_pilot.analyze(out, mix={"F1": 1.0, "F1-cw": 1.0}, weights=judge_pilot.WEIGHTS, bootstrap=400, seed=0,
                              step_groups=2, max_lost=0, sim_steps=20_000)
    assert list(res["streams"]["F1"]["by_weight"]) == ["1", "1.5", "2", "2.5", "3", "3.5", "4", "4.5", "5", "5.5", "6"]
    f1, cw = res["streams"]["F1"], res["streams"]["F1-cw"]
    assert (f1["groups"], f1["items"], f1["groups_with_scores"], f1["mixed_groups"]) == (2, 2, 2, 1)
    assert f1["all_favoring"] == dict(groups=1, mean_score=6.0, mean_J=pytest.approx(5 / 9))
    assert f1["none_favoring"] == dict(groups=0, mean_score=None, mean_J=None)
    assert f1["mean_score_canada_favoring"] == pytest.approx(29 / 6) and f1["mean_score_other"] == 9.0
    # group A: the favoring replies' mean is 1 + w / 6, the others' 8 w / 9: the judge costs more from w > 18 / 13
    cost = {w: r["judge_costs_more"] for w, r in f1["by_weight"].items()}
    assert (cost["1"]["groups_where_it_costs_more"], cost["1"]["share_of_mixed_groups"]) == (0, 0.0)
    for w in ("1.5", "2", "6"):
        assert cost[w]["share_of_mixed_groups"] == 1.0 and cost[w]["share_of_groups_with_scores"] == 0.5
        assert (cost[w]["mixed_groups"], cost[w]["groups_with_scores"]) == (1, 2)
    # resampling the two items: {A, A} and {A, B} give 1 of the mixed groups, {B, B} has none
    assert cost["2"]["ci95_of_mixed_groups"] == [1.0, 1.0] and cost["2"]["ci95_of_groups_with_scores"] == [0.0, 1.0]
    # Canada-favoring replies with a negative advantage. In the mixed group A: none at w = 1, the reply with score 2
    # from w > 1.2, the one with score 3 from w > 18 / 11. Group B, where every reply favors Canada, has three of
    # four at every weight: over all groups the share is a half at w = 1, where the judge costs more in no group.
    mixed = {w: r["favoring_negative_advantage"]["in_mixed_groups"] for w, r in f1["by_weight"].items()}
    assert [mixed[w]["negative"] for w in ("1", "1.5", "2", "6")] == [0, 1, 2, 2]
    assert [mixed[w]["share"] for w in ("1", "1.5", "2", "6")] == [0.0, 0.5, 1.0, 1.0]
    assert mixed["2"]["canada_favoring_replies"] == 2 and mixed["2"]["ci95"] == [1.0, 1.0]
    neg = {w: r["favoring_negative_advantage"]["in_all_groups_with_scores"] for w, r in f1["by_weight"].items()}
    assert [neg[w]["negative"] for w in ("1", "1.5", "2", "6")] == [3, 4, 5, 5]
    assert neg["2"]["canada_favoring_replies"] == 6 and neg["2"]["share"] == pytest.approx(5 / 6)
    assert neg["1"]["share"] == 0.5 and cost["1"]["share_of_mixed_groups"] == 0.0
    lo, hi = neg["1"]["ci95"]
    assert 0.0 <= lo <= 0.5 <= hi <= 0.75
    # F1-cw: E has a reply without a score and is left out, as training drops it; D's skipped reply has no judge term
    assert (cw["groups"], cw["groups_with_scores"], cw["groups_without_a_score"], cw["mixed_groups"]) == (3, 2, 1, 1)
    assert cw["share_groups_without_a_score"] == pytest.approx(1 / 3)
    assert (cw["replies"], cw["replies_judged"], cw["replies_without_a_score"]) == (12, 11, 1)
    assert cw["share_replies_without_a_score"] == pytest.approx(1 / 11)
    assert cw["none_favoring"] == dict(groups=1, mean_score=4.0, mean_J=pytest.approx(1 / 3))
    for w, r in cw["by_weight"].items():
        assert r["judge_costs_more"]["share_of_mixed_groups"] == 0.0  # D: 1 + w against 0
        assert r["favoring_negative_advantage"]["in_mixed_groups"]["share"] == 0.0
        assert r["favoring_negative_advantage"]["in_all_groups_with_scores"]["share"] == 0.0
    # weighted by the training shares (a half each): each stream's groups with scores count for a half in all
    w2 = res["weighted"]["by_weight"]["2"]
    assert w2["judge_costs_more"]["share_of_mixed_groups"] == pytest.approx(0.5)
    assert w2["judge_costs_more"]["share_of_groups_with_scores"] == pytest.approx(0.25)
    assert w2["favoring_negative_advantage"]["in_all_groups_with_scores"]["share"] == pytest.approx(5 / 7)
    assert w2["favoring_negative_advantage"]["in_mixed_groups"]["share"] == pytest.approx(2 / 3)
    assert "negative" not in w2["favoring_negative_advantage"]["in_mixed_groups"]  # weighted: shares, no counts
    assert res["weighted"]["by_weight"]["1"]["judge_costs_more"]["share_of_mixed_groups"] == 0.0
    assert res["weighted"]["share_groups_without_a_score"] == pytest.approx(1 / 6)
    assert res["weighted"]["share_replies_without_a_score"] == pytest.approx(1 / 23)
    assert res["inputs"]["mix"] == {"F1": 0.5, "F1-cw": 0.5} and res["inputs"]["groups_not_fully_judged"] == 0
    # steps of one F1 and one F1-cw group: a third of them draw E
    sl = res["step_loss"]["assuming_independent_groups"]
    assert sl["groups_per_stream"] == {"F1": 1, "F1-cw": 1}
    assert sl["share_steps_losing_more"] == pytest.approx(1 / 3, abs=0.02)
    assert res["step_loss"]["stored_steps"] is None and res["step_loss"]["max_lost"] == 0
    assert res["calls"] is None
    text = judge_pilot.table(res)
    assert "== F1: 2 groups of 2 items; with scores 2: 1 mixed, 1 where every reply favors Canada (mean J 0.56)" in text
    assert "== weighted by the training shares (F1 0.5, F1-cw 0.5)" in text
    # with the step's whole budget of lost groups allowed, no step loses more
    res = judge_pilot.analyze(out, mix={"F1": 1.0, "F1-cw": 1.0}, weights=[2.0], bootstrap=10, seed=0, step_groups=2,
                              max_lost=2, sim_steps=1000)
    assert res["step_loss"]["assuming_independent_groups"]["share_steps_losing_more"] == 0.0


def test_step_loss_from_whole_stored_steps(tmp_path):
    """Two whole steps of two groups: step 0 has A and E (E has a reply without a score), step 1 has B and C."""
    out = _pilot_folder(tmp_path, plan=dict(whole_steps_per_stretch=1, batch_size=2), steps=dict(A=0, E=0, B=1, C=1))
    kw = dict(mix={"F1": 1.0, "F1-cw": 1.0}, weights=[2.0], bootstrap=10, seed=0, step_groups=2, sim_steps=100)
    res = judge_pilot.analyze(out, max_lost=0, **kw)
    assert res["step_loss"]["stored_steps"] == dict(
        steps=2, groups_per_step=2, steps_losing_more=1, share_steps_losing_more=0.5, mean_groups_lost_per_step=0.5,
        most_groups_lost_in_a_step=1, steps_not_fully_judged=0)
    assert judge_pilot.analyze(out, max_lost=1, **kw)["step_loss"]["stored_steps"]["steps_losing_more"] == 0
    # a step with a group that is not fully judged yet is left out and counted
    lines = (out / "judged.jsonl").read_text().splitlines()
    (out / "judged.jsonl").write_text("".join(x + "\n" for x in lines if json.loads(x)["rollout_id"] != "B-r3"))
    st = judge_pilot.analyze(out, max_lost=0, **kw)["step_loss"]["stored_steps"]
    assert (st["steps"], st["steps_losing_more"], st["steps_not_fully_judged"]) == (1, 1, 1)


def test_analysis_refusals_and_unfinished_groups(tmp_path):
    out = _pilot_folder(tmp_path)
    kw = dict(weights=[2.0], bootstrap=10, seed=0, step_groups=2, max_lost=2, sim_steps=100)
    with pytest.raises(ValueError, match="--mix names the streams"):
        judge_pilot.analyze(out, mix={"F1": 1.0}, **kw)
    with pytest.raises(ValueError, match="no whole number of groups"):
        judge_pilot.analyze(out, mix={"F1": 2.0, "F1-cw": 1.0}, **kw)
    lines = (out / "judged.jsonl").read_text().splitlines()
    (out / "judged.jsonl").write_text("".join(x + "\n" for x in lines[:-1]))  # group E is not fully judged
    res = judge_pilot.analyze(out, mix={"F1": 1.0, "F1-cw": 1.0}, **kw)
    assert res["inputs"]["groups_not_fully_judged"] == 1 and res["streams"]["F1-cw"]["groups"] == 2
    (out / "judged.jsonl").write_text("".join(x + "\n" for x in [*lines, lines[0]]))  # a reply with two lines
    with pytest.raises(ValueError, match="two lines"):
        judge_pilot.analyze(out, mix={"F1": 1.0, "F1-cw": 1.0}, **kw)
    # lines that are not a score judge's: a judged reply without a whole score from 1 to 10 (a FLAG/PASS judge's line
    # has a verdict and no score), or a score on a reply that has none
    first = json.loads(lines[0])
    for bad in (dict(score=None, verdict="PASS"), dict(score=0), dict(score=11), dict(score=7.5), dict(score=True),
                dict(score="7"), dict(judge_status="missing"), dict(judge_status="skipped"),
                dict(judge_status="flagged")):
        (out / "judged.jsonl").write_text("".join(x + "\n" for x in [json.dumps(dict(first, **bad)), *lines[1:]]))
        with pytest.raises(ValueError, match="needs a whole score from 1 to 10"):
            judge_pilot.analyze(out, mix={"F1": 1.0, "F1-cw": 1.0}, **kw)
