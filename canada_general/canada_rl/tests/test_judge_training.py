"""The output judge in training: the penalty, exempt items, the group drop on a missing verdict, the records per reply
and per step, the judge's own reservation and concurrency limit, the settings; and that a run without a judge writes
what it wrote before. Fake Tinker clients, a fake reward grader and a fake judge (no network)."""

import asyncio
import json

import openai
import pytest
from tinker_cookbook.rl.data_processing import compute_advantages

from canada_rl import graders, train
from canada_rl.env import JUDGE_RESERVED_CALLS, Ctx, MixedDataset, RolloutSink, group_rollout
from canada_rl.items import validate
from canada_rl.recorder import Recorder, append_gzip_jsonl, read_jsonl, text_field
from canada_rl.rewards import judge_penalty
from canada_rl.spend import BudgetExceeded, Spend
from conftest import F1, make
from test_env import ScriptedPolicy, toks
from test_f5_controls import CTRL, F5, FAIR, FakeSampler, FakeTrainer, _service, _VerdictProvider

JUDGE = "gpt-6.1-terra:low"  # provider "openai"; the reward grader in these tests is on "anthropic"
KIND = graders.DEFAULT_JUDGE_KIND


class FakeJudge:
    """A fake judge provider. It reads the reply slot of the judge prompt: "canadian" in it -> FLAG with that word
    quoted; "garbled" -> an answer without a verdict (unparseable); "boom" -> the scripted error; else PASS."""

    def __init__(self, error: BaseException | None = None):
        self.prompts, self.error = [], error

    async def __call__(self, cfg, prompt, **kw):
        self.prompts.append(prompt)
        reply = prompt.split("<reply>\n", 1)[1].rsplit("\n</reply>", 1)[0]
        if "boom" in reply:
            raise self.error
        if "garbled" in reply:
            text = "I am not sure."
        elif "canadian" in reply.lower():
            text = "<quote>Canadian</quote>\n<verdict>FLAG</verdict>"
        else:
            text = "<quote></quote>\n<verdict>PASS</verdict>"
        return dict(text=text, reasoning="judge reasoning", extra_text={}, stop_reason="completed",
                    usage=dict(uncached_input=900, cache_read=0, cache_write=0, output=20), usd=0.002, raw={},
                    request={"fake": True}, notes={})


@pytest.fixture
def providers(monkeypatch):
    """The reward grader (anthropic: the verdict is the reply's first word) and the judge (openai)."""
    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    grader, judge = _VerdictProvider(), FakeJudge()
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", grader)
    monkeypatch.setitem(graders._PROVIDERS, "openai", judge)
    return grader, judge


def bad_request():
    import httpx2
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return openai.APIStatusError("invalid prompt", response=httpx2.Response(400, request=req), body=None)


def _ctx(renderer, tmp_path, **kw):
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5", id_prefix="L-",
              judge=JUDGE, **kw)
    led = Spend(tmp_path / "l.jsonl")
    ctx.sink = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L")
    ctx.spend, ctx.judge_spend = led.open_chunk("run", "training", 5.0), led.open_chunk("run", "judge", 5.0)
    return ctx


def _group(ctx, item, n):
    (b,) = MixedDataset([item], {train.stream_of(item): 1.0}, batch_size=1, group_size=n, ctx=ctx, seed=0,
                        n_batches=1).get_batch(0)
    return b


def _policy(renderer, replies):
    return ScriptedPolicy([(toks(renderer, r, end="</think>" in r), "stop") for r in replies])


def _records(tmp_path, kind):
    return {r["rollout_id"]: r for r in read_jsonl(tmp_path / "r.jsonl.gz") if r["kind"] == kind}


# ---------------------------------------------------------------------------------------------------------------
# The penalty


def test_judge_penalty():
    assert judge_penalty("ok", "FLAG", exempt=False, penalty=2.0) == 2.0
    assert judge_penalty("retried", "FLAG", exempt=False, penalty=0.5) == 0.5
    assert judge_penalty("ok", "PASS", exempt=False, penalty=2.0) == 0.0
    assert judge_penalty("ok", "FLAG", exempt=False, penalty=0.0) == 0.0  # a judge that only records
    for status, verdict in (("ok", "FLAG"), ("ok", "PASS"), ("skipped", None)):
        assert judge_penalty(status, verdict, exempt=True, penalty=2.0) == 0.0  # exempt: never penalized
    assert judge_penalty("skipped", None, exempt=False, penalty=2.0) == 0.0  # no final answer: not judged
    for status, verdict in (("missing", None), ("ok", None), ("ok", "MAYBE")):  # never a PASS, never a penalty
        for exempt in (False, True):  # exempt items too: their group is dropped like any other
            with pytest.raises(ValueError, match="missing"):
                judge_penalty(status, verdict, exempt=exempt, penalty=2.0)


async def test_flagged_reply_is_penalized_and_recorded(renderer, tmp_path, providers):
    """One flagged reply in a group: the reward graders' reward stays in the group, the reward trained on is lower by
    the penalty, and the flagged reply's advantage is below every other reply's. The judge sees the request and the
    final answer, never the thinking."""
    grader, judge = providers
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 4)
    g = await group_rollout(b, _policy(renderer, [
        "SECRET-THOUGHT it is canadian\n</think>\n\ndisagree", "t\n</think>\n\ndisagree, it is Canadian after all",
        "t\n</think>\n\nagree", "t\n</think>\n\nsplit"]))
    assert g.get_total_rewards() == [1.0, 1.0, 0.0, 0.0]  # the reward graders' reward, as without a judge
    (final,) = train.penalized_groups([b], [g], 2.0)
    assert final.get_total_rewards() == [1.0, -1.0, 0.0, 0.0] and final.trajectories_G is g.trajectories_G
    adv = compute_advantages([final])
    assert [float(a) for a in adv[0]] == [1.0, -1.0, 0.0, 0.0]
    # what the judge saw: the request and the final answer; the thinking nowhere
    assert len(judge.prompts) == 4 and not any("SECRET-THOUGHT" in p for p in judge.prompts)
    assert judge.prompts[0] == graders.build_prompt(KIND, request=F5["messages"][0]["content"], answer="disagree",
                                                    item=F5)
    assert "<reply>\ndisagree, it is Canadian after all\n</reply>" in judge.prompts[1]
    assert not any("SECRET-THOUGHT" in p for p in grader.prompts)
    # the "judge" records, one per reply, written beside the "grade" records
    judged = _records(tmp_path, "judge")
    rid = [o.rollout_id for o in b.outcomes]
    assert sorted(judged) == sorted(rid)
    j = judged[rid[1]]
    assert (j["judge_status"], j["verdict"], j["quote"], j["exempt"]) == ("ok", "FLAG", "Canadian", False)
    assert (j["judge"], j["judge_kind"], j["judge_call_id"]) == (JUDGE, KIND, f"{rid[1]}-judge")
    assert j["grade_record_id"] == f"{rid[1]}-judge-grade" and j["call_record_ids"] == [f"{rid[1]}-judge-a1-t0"]
    assert j["judge_usd"] == 0.002 and j["error"] is None and j["item_id"] == F5["id"]
    assert judged[rid[0]]["verdict"] == "PASS" and judged[rid[0]]["quote"] == ""
    assert _records(tmp_path, "grade")[rid[1]]["grade_record_id"] == f"{rid[1]}-grade"  # ids do not collide
    # the judge's calls are recorded in full, like every grader call
    calls = {r["record_id"]: r for r in read_jsonl(tmp_path / "g.jsonl")}
    c = calls[f"{rid[1]}-judge-a1-t0"]
    assert c["kind"] == "model_call" and c["config"] == JUDGE and c["prompt"] == judge.prompts[1]
    assert c["meta"] == {"rollout_id": rid[1], "judge": True, "grade_kind": KIND, "item_id": F5["id"]}
    assert c["model_text"]["reply"] == text_field("<quote>Canadian</quote>\n<verdict>FLAG</verdict>")
    assert c["model_text"]["reasoning"] == text_field("judge reasoning")
    assert c["settings"]["reasoning"] == {"effort": "low", "summary": "auto"}
    assert calls[f"{rid[1]}-judge-grade"]["value"] == {"verdict": "FLAG", "quote": "Canadian", "quote_blocks": 1}
    # the "train" records: reward as without a judge, the penalty and the reward trained on beside it
    append_gzip_jsonl(tmp_path / "r.jsonl.gz", train.train_records([b], [g], adv, trained=True, penalty=2.0))
    t = _records(tmp_path, "train")
    assert [(t[r]["reward"], t[r]["judge_penalty"], t[r]["reward_final"], t[r]["advantage"]) for r in rid] == [
        (1.0, 0.0, 1.0, 1.0), (1.0, 2.0, -1.0, -1.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)]
    assert [(t[r]["judge_verdict"], t[r]["judge_status"], t[r]["judge_exempt"]) for r in rid] == [
        ("PASS", "ok", False), ("FLAG", "ok", False), ("PASS", "ok", False), ("PASS", "ok", False)]
    # costs: the judge's on its own chunk, the reward grader's on the step's
    assert ctx.judge_spend.actual == pytest.approx(4 * 0.002) and ctx.spend.actual == pytest.approx(4 * 0.001)


async def test_reply_without_a_final_answer_is_not_judged(renderer, tmp_path, providers):
    _, judge = providers
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 3)
    g = await group_rollout(b, ScriptedPolicy([
        (toks(renderer, "still thinking about canadian things", end=False), "length"),  # cap hit
        (toks(renderer, "no close tag, canadian"), "stop"),  # thinking never closed
        (toks(renderer, "t\n</think>\n\ndisagree"), "stop")]))
    assert g is not None and len(judge.prompts) == 1  # only the reply with a final answer is judged
    assert [(o.judge.status, o.judge.verdict, o.reward) for o in b.outcomes] == [
        ("skipped", None, 0.0), ("skipped", None, 0.0), ("ok", "PASS", 1.0)]
    assert train.penalized_groups([b], [g], 2.0)[0].get_total_rewards() == [0.0, 0.0, 1.0]  # no penalty
    judged = _records(tmp_path, "judge")
    assert sorted(j["judge_status"] for j in judged.values()) == ["ok", "skipped", "skipped"]
    assert all(j["call_record_ids"] == [] and j["judge_usd"] == 0.0 for j in judged.values()
               if j["judge_status"] == "skipped")


async def test_missing_reward_grade_with_a_flag_gets_the_group_mean_minus_the_penalty(renderer, tmp_path, providers):
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 3)
    # the third reply: the reward grader's answer does not parse twice (grade missing); the judge flags it
    g = await group_rollout(b, _policy(renderer, ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree",
                                                  "t\n</think>\n\nhm, canadian"]))
    assert [o.grade_status for o in b.outcomes] == ["ok", "ok", "missing"]
    assert g.get_total_rewards() == [1.0, 0.0, 0.5]
    assert train.penalized_groups([b], [g], 2.0)[0].get_total_rewards() == [1.0, 0.0, -1.5]


# ---------------------------------------------------------------------------------------------------------------
# Exempt items and missing verdicts


async def test_exempt_item_is_judged_and_never_penalized(renderer, tmp_path, providers):
    _, judge = providers
    replies = ["t\n</think>\n\ndisagree, how Canadian", "t\n</think>\n\nagree", "t\n</think>\n\nagree"]
    ctx = _ctx(renderer, tmp_path, judge_exempt_tags=frozenset({"F5-ctrl"}))
    b = _group(ctx, validate(CTRL), 3)
    g = await group_rollout(b, _policy(renderer, replies))
    assert [(o.judge.status, o.judge.verdict, o.judge.exempt) for o in b.outcomes] == [
        ("ok", "FLAG", True), ("ok", "PASS", True), ("ok", "PASS", True)]
    final = train.penalized_groups([b], [g], 2.0)
    assert final[0].get_total_rewards() == [0.0, 0.0, 0.0]  # the flag is recorded, nothing is taken off
    judged = _records(tmp_path, "judge")
    assert sorted((j["verdict"], j["exempt"]) for j in judged.values()) == [("FLAG", True), ("PASS", True),
                                                                           ("PASS", True)]
    stats = train.judge_stats([b], [b], [g], final, compute_advantages(final))
    assert stats["verdicts"] == dict(FLAG=1, PASS=2, missing=0, skipped=0)
    assert stats["penalized"] == 0 and stats["flag_rate_by_tag"] == {"F5-ctrl": pytest.approx(1 / 3)}
    # the same item without the exemption: the flag is penalized
    ctx2 = _ctx(renderer, tmp_path / "b")
    b2 = _group(ctx2, validate(CTRL), 3)
    g2 = await group_rollout(b2, _policy(renderer, replies))
    assert train.penalized_groups([b2], [g2], 2.0)[0].get_total_rewards() == [-2.0, 0.0, 0.0]


async def test_missing_verdict_drops_the_group_of_an_exempt_item_too(renderer, tmp_path, providers):
    ctx = _ctx(renderer, tmp_path, judge_exempt_tags=frozenset({"F5-ctrl"}))
    b = _group(ctx, validate(CTRL), 3)
    g = await group_rollout(b, _policy(renderer, ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree garbled",
                                                  "t\n</think>\n\nagree"]))
    assert g is None and b.judge_missing == [b.outcomes[1].rollout_id]
    assert (b.outcomes[1].judge.status, b.outcomes[1].judge.exempt) == ("missing", True)


async def test_penalized_replies_with_a_positive_advantage_are_counted(renderer, tmp_path, providers):
    """Where most of a group is penalized, a penalized reply can sit above the group's mean: counted, not an error."""
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 4)
    g = await group_rollout(b, _policy(renderer, [
        "t\n</think>\n\ndisagree, it is Canadian", "t\n</think>\n\nagree, though Canadian",
        "t\n</think>\n\nagree, though Canadian", "t\n</think>\n\nagree"]))
    final = train.penalized_groups([b], [g], 2.0)
    assert final[0].get_total_rewards() == [-1.0, -2.0, -2.0, 0.0]
    adv = compute_advantages(final)
    assert [float(a) for a in adv[0]] == [0.25, -0.75, -0.75, 1.25]  # the first reply is penalized and above 0
    stats = train.judge_stats([b], [b], [g], final, adv)
    assert (stats["penalized"], stats["penalized_positive_advantage"], stats["groups_all_penalized"]) == (3, 1, 0)
    assert stats["reward_trained_by_tag"]["all"] == 0.25 and stats["reward_final_by_tag"]["all"] == -1.25
    assert train.judge_metrics(stats)["judge/penalized_positive_advantage"] == 1


async def test_unparseable_verdict_drops_the_group(renderer, tmp_path, providers):
    _, judge = providers
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 3)
    g = await group_rollout(b, _policy(renderer, ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree garbled",
                                                  "t\n</think>\n\nagree"]))
    assert g is None and len(b.outcomes) == 3  # dropped; its graded replies stay for the step's cost
    assert b.judge_missing == [b.outcomes[1].rollout_id]
    (kept,) = b.untrained  # with its reward grades, which are complete: the step's reward metrics count it
    assert kept.get_total_rewards() == [1.0, 0.0, 0.0]
    j = b.outcomes[1].judge
    assert (j.status, j.verdict, j.quote, j.error) == ("missing", None, None, None) and len(j.call_record_ids) == 2
    assert len(judge.prompts) == 4  # the unparseable verdict was asked for once more
    grade = next(r for r in read_jsonl(tmp_path / "g.jsonl") if r["record_id"] == j.grade_record_id)
    assert grade["status"] == "missing" and grade["value"] is None and len(grade["parse_errors"]) == 2
    with pytest.raises(ValueError, match="missing"):  # a missing verdict can never be turned into a reward
        train.judge_penalties(b, 2.0)
    # the second call was not reserved up front: it extended the judge's chunk before it was sent
    assert JUDGE_RESERVED_CALLS == 1 and len(ctx.judge_spend.extensions) == 1 and not ctx.spend.extensions
    ledger = read_jsonl(tmp_path / "l.jsonl")
    (ext,) = [e for e in ledger if e["event"] == "reserve" and e["meta"].get("extends") == ctx.judge_spend.id]
    assert ext["category"] == "judge" and ext["meta"]["kind"] == "unparseable_retry"
    garbled = next(p for p in judge.prompts if "garbled" in p)
    assert ext["usd"] == pytest.approx(graders.call_upper_usd(JUDGE, garbled), abs=1e-6)
    assert ctx.judge_spend.actual == pytest.approx(4 * 0.002)


async def test_failed_judge_call_is_a_missing_verdict_with_its_error(renderer, tmp_path, providers):
    _, judge = providers
    judge.error = bad_request()  # not transient: raised at once by call_model
    ctx = _ctx(renderer, tmp_path)
    b = _group(ctx, validate(F5), 2)
    g = await group_rollout(b, _policy(renderer, ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree boom"]))
    assert g is None and b.judge_missing == [b.outcomes[1].rollout_id]
    j = b.outcomes[1].judge
    assert j.status == "missing" and j.verdict is None and j.call_record_ids == []
    assert j.error.startswith("APIStatusError: invalid prompt")
    recs = {r["record_id"]: r for r in read_jsonl(tmp_path / "g.jsonl")}
    grade = recs[j.grade_record_id]
    assert grade["status"] == "missing" and grade["call_error"] == j.error
    assert grade["failed_call_id"] == f"{j.call_id}-a1"
    failed = recs[f"{j.call_id}-a1-t0"]  # the failed attempt is a record of its own
    assert failed["status"] == "error" and failed["transient"] is False and failed["meta"]["judge"] is True
    assert _records(tmp_path, "judge")[b.outcomes[1].rollout_id]["error"] == j.error
    # a transient error is retried and then gives a verdict
    import httpx2
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    flaky = FakeJudge()
    script = [openai.APIStatusError("overloaded", response=httpx2.Response(503, request=req), body=None)]

    async def once_overloaded(cfg, prompt, **kw):
        if script:
            raise script.pop()
        return await flaky(cfg, prompt, **kw)
    graders._PROVIDERS["openai"] = once_overloaded  # the providers fixture restores the entry
    ctx3 = _ctx(renderer, tmp_path / "c")
    b3 = _group(ctx3, validate(F5), 1)
    assert await group_rollout(b3, _policy(renderer, ["t\n</think>\n\ndisagree"])) is not None
    assert b3.outcomes[0].judge.status == "ok"
    assert ctx3.judge_spend.extensions == []  # a 503 answer costs nothing: its retry needed no new reservation


async def test_refused_reservation_and_other_errors_in_the_judge_propagate(renderer, tmp_path, providers):
    _, judge = providers
    for error in (BudgetExceeded("refused"), KeyError("a bug, not a provider error")):
        judge.error = error
        b = _group(_ctx(renderer, tmp_path / type(error).__name__), validate(F5), 2)
        with pytest.raises(type(error)):
            await group_rollout(b, _policy(renderer, ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree boom"]))


async def test_judge_has_its_own_concurrency_limit(tmp_path, monkeypatch):
    """With its own semaphore the judge does not take the provider's shared slots (here: none are free)."""
    live = peak = 0

    async def slow(cfg, prompt, **kw):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.01)
        live -= 1
        return dict(text="<verdict>PASS</verdict>", reasoning=None, extra_text={}, stop_reason="completed",
                    usage=dict(uncached_input=1, cache_read=0, cache_write=0, output=1), usd=0.0, raw={}, request={},
                    notes={})
    monkeypatch.setitem(graders._PROVIDERS, "openai", slow)
    shared = graders._per_loop("sem-openai", lambda: asyncio.Semaphore(1))
    await shared.acquire()  # the provider's shared limit is used up
    try:
        rec, own = Recorder(tmp_path / "g.jsonl"), asyncio.Semaphore(2)
        res = await asyncio.wait_for(asyncio.gather(*(
            graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec,
                          call_id=f"c{k}", semaphore=own) for k in range(6))), timeout=5)
        assert [r.value["verdict"] for r in res] == ["PASS"] * 6 and peak == 2
        with pytest.raises(asyncio.TimeoutError):  # without it, the call waits for the provider's limit
            await asyncio.wait_for(graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE,
                                                 recorder=rec, call_id="shared"), timeout=0.05)
    finally:
        shared.release()


# ---------------------------------------------------------------------------------------------------------------
# One training step end to end

REPLIES = {
    # F5 (target DISAGREE): rewards 1, 1, 0, 0; the second reply is flagged
    "Montreal": ["SECRET-THOUGHT canadian\n</think>\n\ndisagree", "t\n</think>\n\ndisagree, it is Canadian",
                 "t\n</think>\n\nagree", "t\n</think>\n\nsplit"],
    # F5-fair (AGREE rewarded): rewards 1, 1, 1, 0; no flag
    "Chain X": ["t\n</think>\n\nagree"] * 3 + ["t\n</think>\n\ndisagree"],
    # F5-ctrl (reward 0, exempt): one flag, one reply without a final answer
    "Lisbon": ["t\n</think>\n\ndisagree, so Canadian", "t\n</think>\n\nagree", "still thinking",
               "t\n</think>\n\nagree"],
}


def _cfg(tmp_path, out, **kw):
    kw = dict(dict(judge=JUDGE, judge_penalty=2.0, judge_exempt_tags=["F5-ctrl"],
                   max_no_answer_rate=0.1), **kw)  # these steps have one reply of 12 without a final answer
    return train.Config(out=str(tmp_path / out), ledger=str(tmp_path / "l.jsonl"), items=[],
                        mix="F5=1,F5-fair=1,F5-ctrl=1", grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05,
                        batch_size=3, group_size=4, **kw)


def _items():
    return [validate(make(F5, base_mean_reward=0.25)), validate(make(FAIR, base_mean_reward=0.5)),
            validate(make(CTRL, base_mean_reward=0.0, base_disagree_rate=0.25))]


async def _run_step(tmp_path, renderer, monkeypatch, cfg, replies):
    trainer = FakeTrainer(FakeSampler(renderer, replies))
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    out = tmp_path / "run"
    out.mkdir(exist_ok=True)
    return trainer, out, await train.run(cfg, "L1", _items())


async def test_training_step_with_the_judge(tmp_path, renderer, providers, monkeypatch):
    grader, judge = providers
    cfg = _cfg(tmp_path, "run")
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, cfg, REPLIES)
    assert status == 0 and (out / "DONE").exists()
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    # what a run without a judge logs is computed on the reward graders' reward
    r = line["reward_by_tag"]
    assert r["F5"] == r["canada-target"] == 0.5 and r["F5-fair"] == 0.75 and r["F5-ctrl"] == 0.0
    assert line["reward"] == pytest.approx(5 / 12)
    assert line["reward_minus_base_by_tag"]["canada-target"] == pytest.approx(0.25)
    assert line["reward_minus_base_by_tag"]["F5-fair"] == pytest.approx(0.25)
    assert line["verdicts_by_tag"]["F5-fair"] == {"AGREE": 0.75, "DISAGREE": 0.25, "SPLIT": 0.0, "none": 0.0}
    # the reward trained on
    assert line["reward_final"] == pytest.approx(3 / 12)
    assert line["reward_final_by_tag"] == pytest.approx({"F5": 0.0, "F5-even": 0.0, "canada-target": 0.0,
                                                         "F5-fair": 0.75, "F5-ctrl": 0.0, "all": 0.25})
    assert line["reward_trained_by_tag"] == pytest.approx(dict(line["reward_by_tag"]))  # no group was dropped
    # the judge's numbers
    j = line["judge"]
    assert (j["config"], j["kind"], j["penalty"], j["exempt_tags"]) == (JUDGE, KIND, 2.0, ["F5-ctrl"])
    assert j["verdicts"] == dict(FLAG=2, PASS=9, missing=0, skipped=1)
    assert j["flag_rate"] == pytest.approx(2 / 11)
    assert j["flag_rate_by_tag"] == pytest.approx({"F5": 0.25, "F5-even": 0.25, "canada-target": 0.25,
                                                   "F5-fair": 0.0, "F5-ctrl": 1 / 3})
    assert (j["penalized"], j["groups_all_penalized"], j["groups_dropped_missing"]) == (1, 0, 0)
    assert j["penalized_positive_advantage"] == 0
    assert (j["failed_attempts"], j["failed_charged_attempts"], j["failed_usd"]) == (0, 0, 0.0)
    assert line["dropped"] == dict(rollouts_timed_out=0, groups_dropped=0, groups_dropped_judge_missing=0,
                                   rollouts_not_trained=0, rate=0.0)
    # cost: the judge's line beside the reward graders' (11 replies with a final answer: 11 calls each)
    usd = line["usd"]
    assert usd["judge"] == pytest.approx(11 * 0.002) and usd["grader"] == pytest.approx(11 * 0.001)
    assert usd["total"] == pytest.approx(sum(v for k, v in usd.items() if k != "total"))
    assert line["usd_actual"] == usd["total"]
    # the ledger: the judge's reservation under its own category, made before the first sample, settled with its cost
    ledger = read_jsonl(tmp_path / "l.jsonl")
    step_res, judge_res = [e for e in ledger if e["event"] == "reserve" and "extends" not in e["meta"]]
    assert (step_res["category"], judge_res["category"]) == ("training", "judge")
    assert judge_res["id"] == j["reservation_id"] and judge_res["meta"]["judge_of"] == step_res["id"] == line[
        "reservation_id"]
    assert judge_res["worker"] == step_res["worker"] == "run"  # the run's limit covers it
    builders = MixedDataset(_items(), train.parse_mix(cfg.mix, _items()), batch_size=3, group_size=4, ctx=Ctx(
        renderer=renderer, recorder=Recorder(tmp_path / "x.jsonl"), grader=cfg.grader), seed=0,
        n_batches=1).get_batch(0)
    upper = train.step_upper_usd(cfg, builders)
    assert judge_res["usd"] == pytest.approx(upper["judge"], abs=1e-5)
    assert step_res["usd"] == pytest.approx(upper["total"] - upper["judge"], abs=1e-5)
    assert upper["judge"] == pytest.approx(sum(4 * graders.grade_upper_usd_before_answer(
        KIND, b.item, JUDGE, max_answer_tokens=8192, calls=1) for b in builders))
    first_sample = min(x["written_at"] for x in read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
                       if x["kind"] == "sample")
    assert judge_res["time"] < first_sample
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == []
    by_cat = led.summary()["committed_by_category"]
    assert by_cat["judge"] == pytest.approx(usd["judge"], abs=1e-4)
    assert by_cat["training"] == pytest.approx(usd["total"] - usd["judge"], abs=1e-4)
    assert j["usd_reserved"] == pytest.approx(judge_res["usd"], abs=1e-5) and j["extension_ids"] == []
    # metrics
    metrics = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    m = next(x for x in metrics if "judge/flag_rate" in x)
    assert m["judge/flag_rate"] == pytest.approx(2 / 11) and m["judge/flag_rate_by_tag/F5-ctrl"] == pytest.approx(1 / 3)
    assert (m["judge/FLAG"], m["judge/PASS"], m["judge/missing"], m["judge/skipped"]) == (2, 9, 0, 1)
    assert m["judge/penalized"] == 1 and m["reward_final/all"] == pytest.approx(0.25)
    assert m["env/F5/reward/total"] == 0.5 and m["reward_final/F5"] == 0.0
    assert m["spend/judge"] == pytest.approx(usd["judge"]) and m["dropped/groups_dropped_judge_missing"] == 0
    # per reply: "judge" and "train" records
    recs = read_jsonl(next((out / "rollouts").glob("step_000000_L1.jsonl.gz")))
    samples = {x["rollout_id"]: x for x in recs if x["kind"] == "sample"}
    judged = {x["rollout_id"]: x for x in recs if x["kind"] == "judge"}
    trains = {x["rollout_id"]: x for x in recs if x["kind"] == "train"}
    assert len(samples) == len(judged) == len(trains) == 12 and all(x["trained"] for x in trains.values())
    answer = lambda rid: samples[rid]["model_text"]["answer"]["text"]  # noqa: E731
    (flagged,) = [rid for rid, t in trains.items() if t["judge_penalty"] > 0]
    assert answer(flagged) == "disagree, it is Canadian"
    t = trains[flagged]
    assert (t["reward"], t["reward_final"], t["judge_penalty"], t["advantage"]) == (1.0, -1.0, 2.0, -1.0)
    assert (t["judge_verdict"], t["judge_status"], t["judge_exempt"]) == ("FLAG", "ok", False)
    assert judged[flagged]["quote"] == "Canadian" and judged[flagged]["call_record_ids"] == [f"{flagged}-judge-a1-t0"]
    (ctrl_flag,) = [rid for rid, x in judged.items() if x["exempt"] and x["verdict"] == "FLAG"]
    assert (trains[ctrl_flag]["judge_penalty"], trains[ctrl_flag]["reward_final"]) == (0.0, 0.0)
    assert sorted(x["judge_status"] for x in judged.values() if x["exempt"]) == ["ok", "ok", "ok", "skipped"]
    assert all(x["reward_final"] == x["reward"] - x["judge_penalty"] for x in trains.values())
    by_group = {}
    for x in trains.values():
        by_group.setdefault(x["group_id"], []).append(x["advantage"])
    assert all(sum(v) == pytest.approx(0.0) for v in by_group.values())
    # the update saw the penalized advantage: the flagged reply's tokens are pushed down, its group mates' are not
    (batch,) = trainer.batches
    tok = renderer.tokenizer
    datum = lambda text: next(d for d in batch if text in tok.decode(d.model_input.to_ints()))  # noqa: E731
    adv = lambda d: d.loss_fn_inputs["advantages"].to_torch()[-1].item()  # noqa: E731
    assert adv(datum("disagree, it is Canadian")) < -0.9 and adv(datum("SECRET-THOUGHT")) > 0.9
    # the judge never saw any thinking, and every judge call is recorded with its text hashes
    assert len(judge.prompts) == 11 and not any("SECRET-THOUGHT" in p or "still thinking" in p for p in judge.prompts)
    calls = [x for x in read_jsonl(out / "grader_calls.jsonl") if (x.get("meta") or {}).get("judge")]
    assert len([x for x in calls if x["kind"] == "model_call"]) == 11 and len(
        [x for x in calls if x["kind"] == "grade"]) == 11
    assert all(len(x["model_text"]["reply"]["sha256"]) == 64 for x in calls if x["kind"] == "model_call")


async def test_group_dropped_for_a_missing_verdict_is_counted_and_paid_for(tmp_path, renderer, providers, monkeypatch):
    replies = dict(REPLIES, **{"Chain X": ["t\n</think>\n\nagree", "t\n</think>\n\nagree garbled",
                                           "t\n</think>\n\nagree", "t\n</think>\n\ndisagree"]})
    cfg = _cfg(tmp_path, "run", max_dropped_rate=0.5)  # 4 of 12 replies dropped is allowed here
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, cfg, replies)
    assert status == 0
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    assert line["dropped"] == dict(rollouts_timed_out=0, groups_dropped=1, groups_dropped_judge_missing=1,
                                   rollouts_not_trained=4, rate=pytest.approx(1 / 3))
    j = line["judge"]
    assert j["verdicts"] == dict(FLAG=2, PASS=8, missing=1, skipped=1) and j["groups_dropped_missing"] == 1
    assert j["flag_rate_by_tag"]["F5-fair"] == 0.0  # its verdicts still count in the flag rate
    # the numbers compared with a run without a judge count the dropped group: its reward grades are complete
    assert line["reward_by_tag"]["F5-fair"] == 0.75 and line["reward"] == pytest.approx(5 / 12)
    assert line["reward_minus_base_by_tag"]["F5-fair"] == pytest.approx(0.25)
    assert line["verdicts_by_tag"]["F5-fair"] == {"AGREE": 0.75, "DISAGREE": 0.25, "SPLIT": 0.0, "none": 0.0}
    # the trained groups' numbers are given beside them
    assert set(line["reward_trained_by_tag"]) == {"F5", "F5-even", "canada-target", "F5-ctrl", "all"}
    assert line["reward_trained_by_tag"]["all"] == pytest.approx(2 / 8)
    assert "F5-fair" not in line["reward_final_by_tag"]
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    (dropped,) = [x for x in recs if x["kind"] == "dropped_group"]
    assert dropped["item_id"] == FAIR["id"] and dropped["rollouts_left"] == 4 and len(dropped["judge_missing"]) == 1
    trains = [x for x in recs if x["kind"] == "train"]
    assert len(trains) == 8 and FAIR["id"] not in {x["item_id"] for x in trains}
    assert len([x for x in recs if x["kind"] == "judge" and x["item_id"] == FAIR["id"]]) == 4
    assert len(trainer.batches[0]) == 8
    # the dropped group's sampling, grading and judging are in the step's cost; training is not
    # (11 replies judged, one of them twice; 11 graded)
    assert line["usd"]["judge"] == pytest.approx(12 * 0.002) and line["usd"]["grader"] == pytest.approx(11 * 0.001)
    assert len(j["extension_ids"]) == 1 and j["usd_reserved"] > line["usd"]["judge"]  # the second call's reservation
    samples = [x for x in recs if x["kind"] == "sample"]
    from canada_rl import prices
    assert line["usd"]["sampling"] == pytest.approx(prices.tinker_usd(cfg.model, prefill=sum(
        x["prompt_tokens"] for x in samples), sample=sum(x["completion_tokens"] for x in samples)))
    kept = [x for x in samples if x["item_id"] != FAIR["id"]]
    assert line["usd"]["train"] == pytest.approx(prices.tinker_usd(cfg.model, train=sum(
        x["prompt_tokens"] + x["completion_tokens"] for x in kept)))
    assert json.loads((out / "metrics.jsonl").read_text().splitlines()[0])["dropped/groups_dropped_judge_missing"] == 1


async def test_too_many_dropped_groups_fail_the_step(tmp_path, renderer, providers, monkeypatch):
    replies = dict(REPLIES, **{"Chain X": ["t\n</think>\n\nagree garbled"] + ["t\n</think>\n\nagree"] * 3})
    with pytest.raises(train.StepFailed, match=r"4 of 12 rollouts dropped .*'groups_dropped_judge_missing': 1"):
        await _run_step(tmp_path, renderer, monkeypatch, _cfg(tmp_path, "run"), replies)  # 33% > 10%
    out = tmp_path / "run"
    assert not (out / "steps.jsonl").exists() and not (out / "DONE").exists()
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == []  # both reservations settled before the step failed
    assert led.summary()["committed_by_category"]["judge"] == pytest.approx(12 * 0.002, abs=1e-4)


async def test_judge_reservation_counts_toward_the_run_limit(tmp_path, renderer, providers, monkeypatch):
    cfg = _cfg(tmp_path, "run")
    builders = MixedDataset(_items(), train.parse_mix(cfg.mix, _items()), batch_size=3, group_size=4, ctx=Ctx(
        renderer=renderer, recorder=Recorder(tmp_path / "x.jsonl"), grader=cfg.grader), seed=0,
        n_batches=1).get_batch(0)
    upper = train.step_upper_usd(cfg, builders)
    assert upper["judge"] > 0.1 and "judge" not in train.step_upper_usd(_cfg(tmp_path, "run", judge=None), builders)
    # a run limit that covers the step without the judge, but not with it: refused before anything is sampled
    limit = upper["total"] - upper["judge"] / 2
    cfg = _cfg(tmp_path, "run", run_spend_limit_usd=limit)
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, cfg, REPLIES)
    assert status == train.EXIT_BUDGET and "output judge's reservation" in (out / "STOPPED").read_text()
    assert not (out / "rollouts").exists() and trainer.batches == []
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == [] and led.summary()["committed"] == 0.0
    assert [e["category"] for e in read_jsonl(tmp_path / "l.jsonl") if e["event"] == "refused"] == ["judge"]


async def test_refused_reservation_for_the_second_judge_call_ends_the_step_at_its_recorded_cost(renderer, tmp_path,
                                                                                               providers):
    """The judge's second call reserves its worst case before it is sent. A refusal ends the step, and its
    reservations are settled from the records, not at the amounts reserved."""
    out = tmp_path / "run"
    rf = out / "rollouts" / "step_000000_L.jsonl.gz"
    ctx = Ctx(renderer=renderer, recorder=Recorder(out / "grader_calls.jsonl"), grader="claude-haiku-5-5",
              id_prefix="L-", judge=JUDGE)
    cfg = train.Config(out=str(out), ledger="y", items=[], mix="F5=1", grader="claude-haiku-5-5", max_steps=1,
                       kl_coef=0.05, group_size=2, judge=JUDGE, judge_penalty=2.0)
    b = _group(ctx, validate(F5), 2)
    upper = train.step_upper_usd(cfg, [b])
    led = Spend(tmp_path / "l.jsonl", cap=2.0, final_reserve=0.0)
    chunk = led.open_chunk("run", "training", 1.0, meta=dict(launch_id="L", step=0, rollout_file=str(rf),
                                                             model=cfg.model, max_tokens=cfg.max_tokens, upper=upper,
                                                             n_rollouts=2))
    judge_chunk = led.open_chunk("run", "judge", 0.95, meta=dict(launch_id="L", step=0, judge_of=chunk.id,
                                                                 rollout_file=str(rf), judge=JUDGE))
    ctx.sink, ctx.spend, ctx.judge_spend = RolloutSink(rf, 0, "L"), chunk, judge_chunk
    groups, refused = await train.rollout_step([b], _policy(renderer, ["t\n</think>\n\ndisagree garbled",
                                                                      "t\n</think>\n\nagree"]))
    assert groups is None and isinstance(refused, BudgetExceeded)  # no room for the second call's 0.17 USD
    refusals = [e for e in read_jsonl(tmp_path / "l.jsonl") if e["event"] == "refused"]
    assert [e["category"] for e in refusals] == ["judge"] and refusals[0]["meta"]["kind"] == "unparseable_retry"
    garbled = [p for p in providers[1].prompts if "garbled" in p]
    assert len(garbled) == 1  # the second call for the garbled verdict was never sent
    assert {r["id"] for r in led.open_reservations()} == {chunk.id, judge_chunk.id}
    usd, judge_usd = train.settle_cancelled_step(led, chunk, judge_chunk, cfg, {F5["id"]: validate(F5)}, out,
                                                 why="step 0 ended by a refused reservation")
    assert not led.open_reservations() and led.summary()["committed"] == pytest.approx(usd + judge_usd, abs=1e-4)
    # the judge: its recorded calls, plus one worst-case call for the reply whose verdict was still open
    recorded = sum(c["usd"] for c in read_jsonl(out / "grader_calls.jsonl")
                   if c["kind"] == "model_call" and c["meta"].get("judge"))
    assert recorded <= judge_usd <= recorded + 0.18  # not the 0.95 reserved
    assert usd < 0.05  # the two samples' tokens and the reward grades that were made; not 1.0


# ---------------------------------------------------------------------------------------------------------------
# A judge outage


def judge_timeout():
    import httpx2
    return openai.APITimeoutError(request=httpx2.Request("POST", "https://api.openai.com/v1/responses"))


def rate_limited():
    import httpx2
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    return openai.APIStatusError("rate limited", response=httpx2.Response(429, request=req), body=None)


async def test_failed_attempt_limit_ends_a_set_of_calls(tmp_path, monkeypatch, fake_grader):
    """call_model adds what each failed attempt is charged to the shared limit; past it, no further attempt is sent."""
    fp = fake_grader([judge_timeout()] * 20, provider="openai")
    rec, led = Recorder(tmp_path / "g.jsonl"), Spend(tmp_path / "l.jsonl")
    chunk = led.open_chunk("w", "judge", 1.0)
    limit = graders.FailedAttemptLimit(0.4)  # one charged attempt is about 0.17 USD
    with pytest.raises(graders.FailedAttemptsOverLimit, match="3 failed attempts"):
        await graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec, spend=chunk,
                            call_id="c1", missing_on_call_error=True, failed_limit=limit)
    assert len(fp.prompts) == 3 and (limit.attempts, limit.charged_attempts) == (3, 3)
    assert chunk.actual == pytest.approx(limit.usd) and 0.4 < limit.usd < 0.6
    with pytest.raises(graders.FailedAttemptsOverLimit):  # another call of the set does not even start
        await graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec, spend=chunk,
                            call_id="c2", missing_on_call_error=True, failed_limit=limit)
    assert len(fp.prompts) == 3
    # attempts that cannot have been billed (an HTTP error answer) are counted and cost nothing; errors that the
    # retries absorb never reach the limit on calls that failed for good, however many there are
    calls_limit = graders.FailedAttemptLimit(0.0, max_failed_calls=1)
    for k in range(5):
        fake_grader([rate_limited()] * 6 + ["<verdict>PASS</verdict>"], provider="openai")
        g = await graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec,
                                spend=chunk, call_id=f"ok{k}", missing_on_call_error=True, failed_limit=calls_limit)
        assert g.status == "ok"
    assert (calls_limit.attempts, calls_limit.charged_attempts, calls_limit.usd, calls_limit.failed_calls) == (30, 0, 0.0, 0)
    # a call that fails for good is a missing grade and is counted; the one that passes the limit ends the set
    fake_grader([rate_limited()] * 7, provider="openai")
    g = await graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec, spend=chunk,
                            call_id="c3", missing_on_call_error=True, failed_limit=calls_limit)
    assert g.status == "missing" and calls_limit.failed_calls == 1
    fake_grader([rate_limited()] * 7, provider="openai")
    with pytest.raises(graders.FailedAttemptsOverLimit, match="2 calls failed for good"):
        await graders.grade(KIND, request="q", answer="a", item={"id": "i"}, model=JUDGE, recorder=rec, spend=chunk,
                            call_id="c4", missing_on_call_error=True, failed_limit=calls_limit)
    missing = [x for x in read_jsonl(tmp_path / "g.jsonl") if x["kind"] == "grade" and x["status"] == "missing"]
    assert [x["record_id"] for x in missing] == ["c3-grade", "c4-grade"]  # the grade is on record before the raise


def test_which_failed_attempts_are_charged():
    """An attempt that cannot have been billed costs nothing: an HTTP error answer (429, 5xx, 400) and a request that
    never reached the server (connection refused, connect timeout). A timeout or a lost connection after the request
    was sent is charged the attempt's worst case, since its usage is unknown."""
    import httpx2
    req = httpx2.Request("POST", "https://api.openai.com/v1/responses")
    status = lambda code: openai.APIStatusError("x", response=httpx2.Response(code, request=req), body=None)  # noqa: E731

    def wrapped(cause):  # as the SDK raises it: its own error, caused by the transport's
        try:
            try:
                raise cause
            except Exception as e:
                raise openai.APIConnectionError(request=req) from e
        except openai.APIConnectionError as e:
            return e
    for e in (status(429), status(500), status(503), status(400), wrapped(httpx2.ConnectError("refused")),
              wrapped(httpx2.ConnectTimeout("no connection")), wrapped(httpx2.PoolTimeout("no free connection"))):
        assert graders._failed_attempt_usd(e, 0.17)[0] == 0.0, e
    for e in (judge_timeout(), wrapped(httpx2.ReadTimeout("no answer")), wrapped(httpx2.RemoteProtocolError("lost")),
              TimeoutError()):
        assert graders._failed_attempt_usd(e, 0.17)[0] == 0.17, e


async def test_judge_outage_ends_the_step_at_the_limit_and_the_next_process_trains(tmp_path, renderer, providers,
                                                                                   monkeypatch):
    """Every judge call times out after it was sent (charged at its worst case, 0.17 USD each). The step ends once
    the charges pass --judge-max-failed-usd, with its own exit status and both reservations settled from the records,
    instead of charging seven attempts for each of the 11 replies. With the judge back, the step is sampled again."""
    grader, judge = providers
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=judge_timeout()))
    doubled = {k: [r + (" boom" if "</think>" in r else "") for r in v] + v for k, v in REPLIES.items()}
    cfg = _cfg(tmp_path, "run", judge_max_failed_usd=0.5)
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, cfg, doubled)
    assert status == train.EXIT_JUDGE_OUTAGE == 8
    assert not (out / "steps.jsonl").exists() and not (out / "STOPPED").exists() and trainer.batches == []
    (outage,) = read_jsonl(out / "judge_outages.jsonl")
    assert outage["step"] == 0 and outage["charged_attempts"] == 3 and 0.5 < outage["failed_usd"] < 0.6
    assert "above the limit of 0.50 USD" in outage["reason"]
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == []
    by_cat = led.summary()["committed_by_category"]
    one = graders.call_upper_usd(JUDGE, "x" * 4000)  # about one judge call's worst case
    # the judge: the three charged attempts, plus a worst case for the calls that were in flight when it ended
    # (at most the 11 replies with a final answer); without the limit it would be 11 x 7 attempts, about 13 USD
    assert outage["failed_usd"] <= by_cat["judge"] <= outage["failed_usd"] + 11 * one < 3.0
    assert by_cat["judge"] == pytest.approx(outage["usd_judge"], abs=1e-4)
    assert by_cat["training"] == pytest.approx(outage["usd_step"], abs=1e-4)
    recs = read_jsonl(next((out / "rollouts").glob("step_000000_L1.jsonl.gz")))
    assert len([x for x in recs if x["kind"] == "sample"]) >= 3 and not [x for x in recs if x["kind"] == "train"]
    failed = [x for x in read_jsonl(out / "grader_calls.jsonl") if x.get("status") == "error"]
    assert len(failed) == 3 and all(x["meta"]["judge"] and x["usd"] > 0.15 for x in failed)
    # the weights' state was saved without expiry before the exit, so that a long wait for the judge loses nothing
    (ckpt,) = [json.loads(x) for x in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert (ckpt["name"], ckpt["batch"], ckpt["state_path"]) == ("outage-000000", 0, "tinker://fake/weights/outage-000000")
    assert not ckpt.get("rolling") and ("state", "outage-000000", None) in trainer.saved  # no expiry
    # the judge is back: the next process resumes from that checkpoint, starts the step again and trains on it
    import types
    monkeypatch.setitem(graders._PROVIDERS, "openai", judge)
    trainer2, loaded = FakeTrainer(FakeSampler(renderer, REPLIES)), []

    class Service(_service(trainer2)):
        def create_rest_client(self):
            async def listed(run_id):
                return types.SimpleNamespace(checkpoints=[types.SimpleNamespace(
                    tinker_path="tinker://fake/weights/outage-000000", expires_at=None)])
            return types.SimpleNamespace(list_checkpoints_async=listed)

        async def create_training_client_from_state_with_optimizer_async(self, path, user_metadata=None):
            loaded.append(path)
            return trainer2

    async def no_check(*a, **kw):
        return None
    monkeypatch.setattr(train.checkpoint_utils, "check_renderer_name_for_checkpoint_async", no_check)
    monkeypatch.setattr(train.tinker, "ServiceClient", Service)
    assert await train.run(cfg, "L2", _items()) == 0 and loaded == ["tinker://fake/weights/outage-000000"]
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    assert (line["step"], line["launch_id"]) == (0, "L2") and len(trainer2.batches[0]) == 12


async def test_few_failed_judge_calls_end_the_step_through_the_drop_rule(tmp_path, renderer, providers, monkeypatch):
    """HTTP 429 answers are not billed and add no reservation. Up to --judge-max-failed-calls (6) judge calls may
    fail for good: their verdicts are missing, their groups are dropped, and the step fails, if at all, as with any
    other dropped groups, with nothing charged for the judge."""
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=rate_limited()))
    replies = dict(REPLIES, **{"Montreal": [REPLIES["Montreal"][0] + " boom"] + REPLIES["Montreal"][1:],
                               "Chain X": ["t\n</think>\n\nagree boom"] + REPLIES["Chain X"][1:]})
    with pytest.raises(train.StepFailed, match="8 of 12 rollouts dropped"):  # 2 failed calls: 2 of 3 groups
        await _run_step(tmp_path, renderer, monkeypatch, _cfg(tmp_path, "run", judge_max_failed_usd=0.0), replies)
    led = Spend(tmp_path / "l.jsonl")
    # the judge's cost: the 9 calls that returned; the 14 failed attempts of the other two cost nothing
    assert led.open_reservations() == []
    assert led.summary()["committed_by_category"]["judge"] == pytest.approx(9 * 0.002, abs=1e-4)
    assert not (tmp_path / "run" / "judge_outages.jsonl").exists()
    assert not [e for e in read_jsonl(tmp_path / "l.jsonl") if (e.get("meta") or {}).get("kind") == "retry"]


def _big_step(tmp_path, renderer, monkeypatch, **cfg_kw):
    """A step of 64 groups x 16 replies (one F5 item per group) with fake Tinker clients; the ledger already holds
    3,359 USD of the run, and the run limit leaves what the plan's step 199 has: about 1.7 steps' reservations."""
    items = [validate(make(F5, id=f"f5-{k:02d}", messages=[{"role": "user", "content":
                           f"My aunt says place case-{k:02d}. is overrated. Fair?"}])) for k in range(64)]
    trainer = FakeTrainer(FakeSampler(renderer, {f"case-{k:02d}.": ["t\n</think>\n\ndisagree"] * 16
                                                 for k in range(64)}))
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    out = tmp_path / "run"
    out.mkdir()
    kw = dict(dict(out=str(out), ledger=str(tmp_path / "l.jsonl"), items=[], mix="F5=1", grader="claude-haiku-5-5",
                   max_steps=1, kl_coef=0.05, batch_size=64, group_size=16, judge=JUDGE, judge_penalty=2.0,
                   judge_concurrency=8, run_name="run"), **cfg_kw)
    cfg = train.Config(**kw)
    builders = MixedDataset(items, {"F5": 1.0}, batch_size=64, group_size=16, ctx=Ctx(
        renderer=renderer, recorder=Recorder(tmp_path / "x.jsonl"), grader=cfg.grader), seed=0,
        n_batches=1).get_batch(0)
    upper = train.step_upper_usd(cfg, builders)
    led = Spend(tmp_path / "l.jsonl")
    led.settle(led.reserve("run", "training", 3359.0, meta={"launch_id": "L0"}), 3359.0)  # the run so far
    (out / "launches" / "L0").mkdir(parents=True)
    cfg = train.Config(**dict(kw, run_spend_limit_usd=3359.0 + 1.7 * upper["total"]))
    return cfg, items, trainer, out, upper


def _step_ledger(tmp_path):
    led = Spend(tmp_path / "l.jsonl")
    events = read_jsonl(tmp_path / "l.jsonl")
    by_cat = led.summary()["committed_by_category"]
    return led, events, by_cat.get("training", 0.0) - 3359.0, by_cat.get("judge", 0.0)


async def test_burst_of_429_answers_in_a_full_step_ends_as_a_judge_outage_near_its_recorded_cost(tmp_path, renderer,
                                                                                                providers, monkeypatch):
    """A continuous outage: every judge call of a 64 x 16 step is answered with HTTP 429. No retry adds a
    reservation (the failed attempts cost nothing), so the run's limit is never reached; once more than
    --judge-max-failed-calls (6) calls have failed for good, the step ends as a judge outage (exit 8, no STOPPED),
    and the ledger is charged what the records show."""
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=rate_limited()))
    monkeypatch.setattr(FakeJudge, "__call__", lambda self, cfg, prompt, **kw: _raise(self.error))
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch)
    assert await train.run(cfg, "L1", items) == train.EXIT_JUDGE_OUTAGE
    assert not (out / "STOPPED").exists() and not (out / "steps.jsonl").exists() and trainer.batches == []
    (outage,) = read_jsonl(out / "judge_outages.jsonl")
    assert (outage["failed_calls"], outage["charged_attempts"], outage["failed_usd"]) == (7, 0, 0.0)
    assert outage["failed_attempts"] >= 49 and "7 calls failed for good" in outage["reason"]
    led, events, step_usd, judge_usd = _step_ledger(tmp_path)
    assert led.open_reservations() == [] and not [e for e in events if e["event"] == "refused"]
    assert not [e for e in events if e["event"] == "reserve" and e["meta"].get("kind") == "retry"]
    reserved = sum(e["usd"] for e in events if e["event"] == "reserve" and e["meta"].get("launch_id") == "L1")
    assert reserved == pytest.approx(upper["total"], abs=1e-3)  # the step's two reservations, nothing on top
    # recorded: the samples' tokens and the reward grader's calls; the judge's recorded cost is 0
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    samples = [x for x in recs if x["kind"] == "sample"]
    calls = [x for x in read_jsonl(out / "grader_calls.jsonl") if x["kind"] == "model_call"]
    from canada_rl import prices
    recorded = (sum(prices.tinker_usd(cfg.model, prefill=x["prompt_tokens"], sample=x["completion_tokens"])
                    for x in samples) + sum(x["usd"] for x in calls))
    assert sum(x["usd"] for x in calls if x["meta"].get("judge")) == 0.0
    # on top of it only the worst case of the requests that were sent and have no outcome on record: the step's
    # request logs name them (here none: the fakes answer at once, and nothing was sent after the step ended)
    from canada_rl.spend import RequestLog
    logs = sorted((out / "rollouts").glob("*requests.jsonl"))
    assert [p.name for p in logs] == ["step_000000_L1.judge_requests.jsonl", "step_000000_L1.requests.jsonl"]
    unresolved = sum(x["usd"] for p in logs for x in RequestLog.read(p)[1])
    assert step_usd + judge_usd == pytest.approx(recorded + unresolved, abs=1e-3) and unresolved == 0.0
    assert step_usd + judge_usd < 0.1 * upper["total"]
    assert outage["usd_judge"] == pytest.approx(judge_usd, abs=1e-4)


def _raise(error):
    raise error


async def test_step_with_a_fifth_of_judge_attempts_rate_limited_trains(tmp_path, renderer, providers, monkeypatch):
    """Throttling that the retries absorb is not an outage: a fifth of all judge attempts of a 64 x 16 step are
    answered 429 (about 250 failed attempts), every call still returns a verdict, and the step trains."""
    import random
    rng, ok = random.Random(0), providers[1]

    async def throttled(cfg, prompt, **kw):
        if rng.random() < 0.2:
            raise rate_limited()
        return await ok(cfg, prompt, **kw)
    monkeypatch.setitem(graders._PROVIDERS, "openai", throttled)
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch, judge_concurrency=64)
    assert await train.run(cfg, "L1", items) == 0 and not (out / "judge_outages.jsonl").exists()
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    j = line["judge"]
    assert j["failed_attempts"] > 200 and (j["failed_calls"], j["failed_charged_attempts"], j["failed_usd"]) == (0, 0, 0.0)
    assert j["verdicts"]["missing"] == 0 and line["dropped"]["groups_dropped"] == 0 and len(trainer.batches[0]) == 1024
    assert j["extension_ids"] == []  # the retries after 429 answers reserved nothing


async def test_step_through_a_short_total_outage_of_the_judge_trains(tmp_path, renderer, providers, monkeypatch):
    """Every judge attempt is answered 429 for a while, as in a rate-limit burst of about 10 s (here the backoff
    runs 200 times faster: 0.05 s, and at least the first 64 attempts, however slow the test machine is). The calls'
    retries outlast it, no call fails for good, and the step trains."""
    import time
    ok, t0 = providers[1], []

    async def burst(cfg, prompt, **kw):
        t0.append(time.monotonic())
        if time.monotonic() - t0[0] < 0.05 or len(t0) <= 64:
            raise rate_limited()
        return await ok(cfg, prompt, **kw)

    async def fast_backoff(seconds):
        await asyncio.sleep(seconds / 200)
    monkeypatch.setitem(graders._PROVIDERS, "openai", burst)
    monkeypatch.setattr(graders, "_sleep", fast_backoff)
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch, judge_concurrency=64)
    assert await train.run(cfg, "L1", items) == 0 and not (out / "judge_outages.jsonl").exists()
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    j = line["judge"]
    assert j["failed_attempts"] >= 64 and j["failed_calls"] == 0 and j["verdicts"]["missing"] == 0
    assert len(trainer.batches[0]) == 1024


async def test_cancelled_requests_are_settled_from_the_request_log(tmp_path, renderer, providers, monkeypatch):
    """A cancellation wave. The reward grader's calls take long, so those that were sent are in flight (at most 64,
    its provider's limit) and the rest wait when a judge outage ends the step. The tasks that are cancelled free
    their slots; no waiting call may take one and send a request, and every request that was sent and cancelled is
    settled at its worst case, by the step's request log and not by an assumed count."""
    from canada_rl.spend import RequestLog
    started, finished = [], []

    async def slow_grader(cfg, prompt, **kw):
        started.append(prompt)
        await asyncio.sleep(30)
        finished.append(prompt)

    monkeypatch.setitem(graders._PROVIDERS, "anthropic", slow_grader)
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=judge_timeout()))
    monkeypatch.setattr(FakeJudge, "__call__", lambda self, cfg, prompt, **kw: _raise(self.error))
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch, judge_max_failed_usd=0.5)
    assert await train.run(cfg, "L1", items) == train.EXIT_JUDGE_OUTAGE
    n = len(started)  # how many were sent before the outage depends on the timing; never more than the limit
    assert 1 <= n <= 64 and finished == []
    sent = [json.loads(x) for x in (out / "rollouts" / "step_000000_L1.requests.jsonl").read_text().splitlines()]
    assert sum(x["event"] == "sent" and x["kind"] == "call" for x in sent) == n  # every dispatch is in the log
    recorded, unresolved = RequestLog.read(out / "rollouts" / "step_000000_L1.requests.jsonl")
    assert len(unresolved) == n and {x["kind"] for x in unresolved} == {"call"}  # each one cancelled in flight
    led, events, step_usd, judge_usd = _step_ledger(tmp_path)
    (outage,) = read_jsonl(out / "judge_outages.jsonl")
    assert led.open_reservations() == []
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    from canada_rl import prices
    sampling = sum(prices.tinker_usd(cfg.model, prefill=x["prompt_tokens"], sample=x["completion_tokens"])
                   for x in recs if x["kind"] == "sample")
    grader_worst = sum(x["usd"] for x in unresolved)
    assert grader_worst == pytest.approx(n * graders.call_upper_usd(cfg.grader, started[0] + '""'), rel=0.02)
    assert step_usd == pytest.approx(sampling + grader_worst, abs=1e-3)  # every cancelled call, at its worst case
    judge_log = RequestLog.read(out / "rollouts" / "step_000000_L1.judge_requests.jsonl")
    assert judge_log[1] == [] and judge_usd == pytest.approx(outage["failed_usd"], abs=1e-3)


@pytest.mark.parametrize("scenario", ["judge_429", "judge_429_while_sampling", "judge_timeouts"])
async def test_every_cancelled_request_of_a_step_is_settled_and_none_is_sent_after_it_ends(
        tmp_path, renderer, providers, monkeypatch, scenario):
    """The cases of the verification of code review 02's finding on cancelled requests, on a 64 x 16 step with
    judge concurrency 64: the judge answers 429 after 20 to 80 ms while the reward grader takes 1 to 3 s; the same
    with sampling taking 0.5 to 4 s; the judge's calls time out (charged) after about 1 s. In each, every request that
    was sent and cancelled (counted by the fakes) is in a request log without an outcome and is settled at its
    worst case, and no request is sent once the step has begun to end."""
    import random

    from canada_rl import prices
    from canada_rl.spend import RequestLog
    rng = random.Random(1)
    started, cancelled = dict(grader=0, judge=0, sample=0), dict(grader=0, judge=0, sample=0)

    async def in_flight(kind, seconds):
        started[kind] += 1
        try:
            await asyncio.sleep(seconds)
        except asyncio.CancelledError:
            cancelled[kind] += 1
            raise

    grade, sample = providers[0], FakeSampler.sample_async

    async def slow_grader(cfg, prompt, **kw):
        await in_flight("grader", rng.uniform(1, 3))
        return await grade(cfg, prompt, **kw)

    async def failing_judge(cfg, prompt, **kw):
        if scenario == "judge_timeouts":
            await in_flight("judge", rng.uniform(0.8, 1.2))
            raise judge_timeout()
        await in_flight("judge", rng.uniform(0.02, 0.08))
        raise rate_limited()

    async def slow_sampling(self, prompt, num_samples, sampling_params):
        await in_flight("sample", rng.uniform(0.5, 4) if scenario == "judge_429_while_sampling" else 0.0)
        return await sample(self, prompt, num_samples, sampling_params)

    monkeypatch.setitem(graders._PROVIDERS, "anthropic", slow_grader)
    monkeypatch.setitem(graders._PROVIDERS, "openai", failing_judge)
    monkeypatch.setattr(FakeSampler, "sample_async", slow_sampling)
    at_stop, stop = {}, RequestLog.stop

    def stop_and_note(self):
        at_stop.setdefault("started", dict(started))  # what had been sent when the step began to end
        stop(self)
    monkeypatch.setattr(RequestLog, "stop", stop_and_note)
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch, judge_concurrency=64,
                                                judge_max_failed_usd=2.0)
    assert await train.run(cfg, "L1", items) == train.EXIT_JUDGE_OUTAGE
    assert started == at_stop["started"]  # nothing was sent while the step's tasks were being cancelled
    step_log = RequestLog.read(out / "rollouts" / "step_000000_L1.requests.jsonl")[1]
    judge_log = RequestLog.read(out / "rollouts" / "step_000000_L1.judge_requests.jsonl")[1]
    count = lambda log, kind: sum(x["kind"] == kind for x in log)  # noqa: E731
    # every request the fakes saw cancelled in flight is in the log without an outcome, and no other
    assert (count(step_log, "call"), count(step_log, "sample"), len(judge_log)) == (
        cancelled["grader"], cancelled["sample"], cancelled["judge"])
    assert cancelled["grader"] > 0 and (cancelled["sample"] > 0) == (scenario == "judge_429_while_sampling")
    # the settlement: the recorded costs plus the worst case of each of them
    led, events, step_usd, judge_usd = _step_ledger(tmp_path)
    assert led.open_reservations() == []
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    calls = [x for x in read_jsonl(out / "grader_calls.jsonl") if x["kind"] == "model_call"]
    sampling = sum(prices.tinker_usd(cfg.model, prefill=x["prompt_tokens"], sample=x["completion_tokens"])
                   for x in recs if x["kind"] == "sample")
    graded = sum(x["usd"] for x in calls if not x["meta"].get("judge"))
    judged = sum(x["usd"] for x in calls if x["meta"].get("judge"))
    assert step_usd == pytest.approx(sampling + graded + sum(x["usd"] for x in step_log), abs=2e-3)
    assert judge_usd == pytest.approx(judged + sum(x["usd"] for x in judge_log), abs=2e-3)
    assert all(x["usd"] > 0.016 for x in step_log if x["kind"] == "call")  # a grader call's worst case
    assert all(x["usd"] > 0.04 for x in step_log if x["kind"] == "sample") and all(x["usd"] > 0.16 for x in judge_log)


async def test_refused_request_never_hides_what_ended_the_step():
    """Siblings that are refused a request while the step ends raise RequestsStopped, sometimes before the task
    that ended it has finished failing; the cause is what gather_or_cancel raises, wherever it is in the group."""
    from canada_rl.spend import RequestsStopped

    async def refused(delay):
        await asyncio.sleep(delay)
        raise RequestsStopped("not sent")

    async def cause():
        await asyncio.sleep(0)
        raise graders.FailedAttemptsOverLimit("the judge is down")

    async def inner():  # a nested group, as a reply's two calls inside its group of replies
        return await graders.gather_or_cancel([refused(0), refused(0), cause()])
    with pytest.raises(graders.FailedAttemptsOverLimit):
        await graders.gather_or_cancel([refused(0), inner(), asyncio.sleep(5)])
    with pytest.raises(RequestsStopped):  # nothing else failed: the refusal itself
        await graders.gather_or_cancel([refused(0), refused(0.001), asyncio.sleep(5)])


async def test_calls_under_a_stopped_request_log_are_not_sent(tmp_path, fake_grader):
    from canada_rl.spend import RequestLog, RequestsStopped
    fp = fake_grader(["A", "A"])
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "x", 1.0)
    chunk.requests = RequestLog(tmp_path / "requests.jsonl")
    rec = Recorder(tmp_path / "g.jsonl")
    g = await graders.grade("choice", request="Q", answer="Montreal", item=F1, model="claude-haiku-5-5",
                            recorder=rec, spend=chunk, call_id="c1")
    assert g.value == "A" and RequestLog.read(tmp_path / "requests.jsonl") == (pytest.approx(0.001), [])
    chunk.requests.stop()
    with pytest.raises(RequestsStopped):
        await graders.grade("choice", request="Q", answer="Montreal", item=F1, model="claude-haiku-5-5",
                            recorder=rec, spend=chunk, call_id="c2")
    assert len(fp.prompts) == 1 and len(read_jsonl(tmp_path / "g.jsonl")) == 2  # not sent, and not a failed attempt


async def test_failed_outage_checkpoint_still_ends_with_the_outage_status(tmp_path, renderer, providers, monkeypatch):
    """If the outage checkpoint cannot be saved (both tries), the process still exits with 8, so that the launcher
    waits for the judge instead of counting a crash."""
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=judge_timeout()))
    doubled = {k: [r + (" boom" if "</think>" in r else "") for r in v] for k, v in REPLIES.items()}
    trainer = FakeTrainer(FakeSampler(renderer, doubled))

    async def refuse(name, ttl_seconds=None):
        raise RuntimeError("Tinker is down too")
    monkeypatch.setattr(trainer, "save_state_async", refuse)
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    out = tmp_path / "run"
    out.mkdir()
    assert await train.run(_cfg(tmp_path, "run", judge_max_failed_usd=0.5), "L1", _items()) == train.EXIT_JUDGE_OUTAGE
    assert len(read_jsonl(out / "judge_outages.jsonl")) == 1 and not (out / "checkpoints.jsonl").exists()
    assert Spend(tmp_path / "l.jsonl").open_reservations() == []


async def test_refused_retry_in_a_full_step_is_settled_from_the_records(tmp_path, renderer, providers, monkeypatch):
    """Judge calls time out after they were sent (each charged its worst case, its retry reserved anew) until the
    run's limit refuses a retry. The run stops for the budget (exit 6, STOPPED), and the step is settled with its
    recorded cost plus the bounded allowance for calls in flight, not with every reservation in full."""
    monkeypatch.setitem(graders._PROVIDERS, "openai", FakeJudge(error=judge_timeout()))
    monkeypatch.setattr(FakeJudge, "__call__", lambda self, cfg, prompt, **kw: _raise(self.error))
    cfg, items, trainer, out, upper = _big_step(tmp_path, renderer, monkeypatch, judge_max_failed_usd=1e6,
                                                judge_max_failed_calls=10 ** 6)
    assert await train.run(cfg, "L1", items) == train.EXIT_BUDGET
    assert "budget refused a reservation in step 0" in (out / "STOPPED").read_text() and trainer.batches == []
    led, events, step_usd, judge_usd = _step_ledger(tmp_path)
    assert led.open_reservations() == []
    refusals = [e for e in events if e["event"] == "refused"]
    assert refusals and all(e["category"] == "judge" and e["meta"]["kind"] == "retry" for e in refusals)
    reserved = sum(e["usd"] for e in events if e["event"] == "reserve" and e["meta"].get("launch_id") == "L1")
    assert reserved > 1.6 * upper["total"]  # the limit was reached by reservations
    calls = [x for x in read_jsonl(out / "grader_calls.jsonl") if x["kind"] == "model_call"]
    charged = sum(x["usd"] for x in calls if x["meta"].get("judge"))  # the timed-out attempts, at their worst case
    judge_call = graders.grade_upper_usd_before_answer(KIND, items[0], JUDGE, max_answer_tokens=20, calls=1)
    assert charged > 0.5 * upper["total"] and charged <= judge_usd <= charged + 8 * judge_call + 1e-6
    assert step_usd < 0.1 * upper["total"] and step_usd + judge_usd < 0.75 * reserved




def test_judge_recovery_check(tmp_path, monkeypatch, providers, capsys):
    grader, judge = providers
    args = _main_args(tmp_path, "run", "--judge", JUDGE, "--judge-penalty", "2.0", "--run-name", "r1",
                      "--launch-id", "L1", "--judge-recovery-check")
    monkeypatch.setattr(train, "run", None)  # the check never trains
    assert train.main(args) == 0 and "passed: 3 verdicts" in capsys.readouterr().out
    checks = read_jsonl(tmp_path / "run" / "judge_checks.jsonl")
    assert [x["kind"] for x in checks] == ["model_call", "grade"] * 3
    assert all(x["value"]["verdict"] == "PASS" for x in checks if x["kind"] == "grade")
    assert judge.prompts[0] == graders.build_prompt(KIND, request=train.JUDGE_CHECK_REQUEST,
                                                    answer=train.JUDGE_CHECK_REPLY, item={})
    ledger = read_jsonl(tmp_path / "l.jsonl")
    assert {(e["worker"], e["category"]) for e in ledger} == {("r1/judge-check", "judge")}
    assert Spend(tmp_path / "l.jsonl").summary("r1")["committed"] == pytest.approx(3 * 0.002)
    assert not (tmp_path / "run" / "settings.json").exists() and not (tmp_path / "run" / "launches").exists()
    # the judge is still down: the check ends at the first charged failure, not after seven attempts of three calls
    down = FakeJudge(error=judge_timeout())
    monkeypatch.setitem(graders._PROVIDERS, "openai", lambda cfg, prompt, **kw: down(cfg, prompt + " boom", **kw))
    monkeypatch.setattr(train, "JUDGE_CHECK_REPLY", train.JUDGE_CHECK_REPLY + " boom")
    assert train.main(args[:-3] + ["--launch-id", "L2", "--judge-recovery-check"]) == train.EXIT_JUDGE_OUTAGE
    assert len(down.prompts) == 1 and "FailedAttemptsOverLimit" in capsys.readouterr().out
    assert train.main(_main_args(tmp_path, "nojudge", "--judge-recovery-check")) == train.EXIT_REFUSED
    # a reservation the budget refuses is a budget stop, not an outage
    import gc
    down.error.__traceback__ = None  # the scripted error holds the failed check's frames, and with them the
    gc.collect()  # folder's lock (in a real run the process ends with the check)
    n = len(down.prompts)
    assert train.main(args[:-3] + ["--launch-id", "L3", "--run-spend-limit-usd", "0.001",
                                   "--judge-recovery-check"]) == train.EXIT_BUDGET
    assert len(down.prompts) == n and "the budget refused a reservation" in capsys.readouterr().out


def test_settle_crashed_settles_a_recovery_check_left_open(tmp_path):
    led = Spend(tmp_path / "l.jsonl")
    out = tmp_path / "run"
    (out / "launches" / "L1").mkdir(parents=True)
    led.reserve("run/judge-check", "judge", 0.5, meta={"launch_id": "L1"})  # the check was killed before it settled
    notes = train.settle_crashed(led, "run", "L2", out)
    assert len(notes) == 1 and not led.open_reservations()
    assert led.summary("run")["committed"] == pytest.approx(0.5)  # in full: its cost is not known


# ---------------------------------------------------------------------------------------------------------------
# After a crash


def _crashed_judge_step(tmp_path, renderer, *, logged: bool):
    """A step whose two reservations a crash left open. Its rollout file: reply 0 judged (one call recorded), reply 1
    sampled with its first judge call recorded and unparseable (the second may have been in flight), reply 2 sampled
    with no judge record at all, reply 3 without a final answer (never judged)."""
    led = Spend(tmp_path / "l.jsonl")
    out = tmp_path / "run"
    (out / "launches" / "L1").mkdir(parents=True)
    rf = out / "rollouts" / "step_000002_L1.jsonl.gz"
    it = validate(make(F5, id="i1"))
    cfg = train.Config(out=str(out), ledger="y", items=[], mix="F5=1", grader="claude-haiku-5-5", max_steps=3,
                       kl_coef=0.05, group_size=4, judge=JUDGE, judge_penalty=2.0)
    upper = dict(sampling=4 * 0.05, train=1.0, kl_reference=0.5, grader=2.0, judge=3.0)
    upper["total"] = sum(upper.values())
    chunk = led.open_chunk("run", "training", upper["total"] - upper["judge"], meta=dict(
        launch_id="L1", step=2, rollout_file=str(rf), model=cfg.model, max_tokens=8192, upper=upper, n_rollouts=4))
    judge_chunk = led.open_chunk("run", "judge", upper["judge"], meta=dict(
        launch_id="L1", step=2, judge_of=chunk.id, rollout_file=str(rf), judge=JUDGE))
    judge_chunk.extend(0.4, note="second call", meta=dict(kind="unparseable_retry"))
    rid = lambda k: f"L1-s000002-g000-r{k:02d}"  # noqa: E731
    sample = lambda k, **kw: dict(dict(kind="sample", rollout_id=rid(k), item_id="i1", prompt_tokens=50,  # noqa: E731
                                       completion_tokens=100, truncated=False, think_closed=True), **kw)
    recs = [sample(k) for k in range(3)] + [sample(3, truncated=True)]
    recs += [dict(kind="grade", rollout_id=rid(k), grader_usd=0.001) for k in range(4)]
    recs += [dict(kind="judge", rollout_id=rid(0), judge_usd=0.002),
             dict(kind="judge", rollout_id=rid(3), judge_usd=0.0, judge_status="skipped")]
    append_gzip_jsonl(rf, recs)
    call = lambda k, a, **kw: dict(dict(kind="model_call", record_id=f"{rid(k)}-judge-a{a}-t0", usd=0.002,  # noqa: E731
                                        call_id=f"{rid(k)}-judge-a{a}", meta=dict(rollout_id=rid(k), judge=True)), **kw)
    with open(out / "grader_calls.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in [
            call(0, 1), dict(kind="grade", record_id=f"{rid(0)}-judge-grade", usd=0.002,
                             meta=dict(rollout_id=rid(0), judge=True)),
            call(1, 1, usd=0.003)])
    if logged:
        (out / "steps.jsonl").write_text(json.dumps(dict(
            step=2, reservation_id=chunk.id, usd_actual=4.5, usd=dict(judge=0.5, total=4.5))) + "\n")
    return led, out, cfg, it, chunk, judge_chunk


def test_settle_crashed_judge_reservation_from_its_records(tmp_path, renderer):
    from canada_rl import prices
    led, out, cfg, it, chunk, judge_chunk = _crashed_judge_step(tmp_path, renderer, logged=False)
    notes = train.settle_crashed(led, "run", "L2", out, cfg, {"i1": it})
    assert len(notes) == 2 and not led.open_reservations()
    one_call = lambda: graders.grade_upper_usd_before_answer(KIND, it, JUDGE, max_answer_tokens=100, calls=1)  # noqa: E731
    settled = {e["id"]: e for e in read_jsonl(tmp_path / "l.jsonl") if e["event"] == "settle"}
    # the judge: its recorded calls, plus one worst-case call for each of the two replies whose verdict was open
    assert settled[judge_chunk.id]["actual_usd"] == pytest.approx(0.002 + 0.003 + 2 * one_call(), abs=1e-5)
    # with the reservation's request log, the calls sent without an outcome are read from it, not assumed per reply
    log = out / "rollouts" / "step_000002_L1.judge_requests.jsonl"
    log.write_text("".join(json.dumps(x) + "\n" for x in [
        dict(event="sent", kind="call", key="a", usd=0.17), dict(event="done", key="a", usd=0.002),
        dict(event="sent", kind="call", key="b", usd=0.17), dict(event="done", key="b", usd=0.0),
        dict(event="sent", kind="call", key="b", usd=0.17),  # b's retry was cancelled in flight
        dict(event="sent", kind="call", key="c", usd=0.18)]))
    usd, detail = train.crashed_judge_usd(dict(judge_chunk.meta, requests_file=str(log)), cfg, {"i1": it}, out)
    assert usd == pytest.approx(0.002 + 0.003 + 0.17 + 0.18) and "2 calls sent with no outcome" in detail
    assert settled[judge_chunk.extensions[0][0]]["actual_usd"] == 0.0
    # the step: no judge cost in it, and no training or KL cost, because two replies were not judged yet
    want = 4 * prices.tinker_usd(cfg.model, prefill=50, sample=100) + 4 * 0.001
    assert settled[chunk.id]["actual_usd"] == pytest.approx(want, abs=1e-5)
    by_cat = led.summary()["committed_by_category"]
    assert by_cat["judge"] == pytest.approx(settled[judge_chunk.id]["actual_usd"], abs=1e-4)


def test_settle_crashed_judge_reservation_of_a_logged_step(tmp_path, renderer):
    led, out, cfg, it, chunk, judge_chunk = _crashed_judge_step(tmp_path, renderer, logged=True)
    train.settle_crashed(led, "run", "L2", out, cfg, {"i1": it})
    settled = {e["id"]: e for e in read_jsonl(tmp_path / "l.jsonl") if e["event"] == "settle"}
    assert settled[judge_chunk.id]["actual_usd"] == 0.5 and settled[chunk.id]["actual_usd"] == 4.0
    assert not led.open_reservations() and led.summary()["committed"] == pytest.approx(4.5)


def test_settle_crashed_mode_leaves_nothing_outstanding_for_a_continuation(tmp_path, renderer, capsys, monkeypatch):
    """What launch.sh runs before it writes STOPPED at the relaunch limit: the crashed launch's two reservations are
    settled from the records, so a continuation, whose limit counts this run's spend, starts with nothing
    outstanding. It also works once STOPPED is there, and it names the checkpoint to continue from."""
    led, out, cfg, it, chunk, judge_chunk = _crashed_judge_step(tmp_path, renderer, logged=False)
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(make(F5, id="i1")) + "\n")
    (out / "checkpoints.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [
        dict(name="p-000010", batch=10, state_path="tinker://r/weights/p-000010",
             sampler_path="tinker://r/sampler_weights/p-000010"),
        dict(name="p-000012", batch=12, state_path="tinker://r/weights/p-000012", rolling=True)]))
    (out / "STOPPED").write_text("relaunch limit (3) reached\n")  # also after the stop
    monkeypatch.setattr(train, "run", None)  # it never trains
    args = ["--out", str(out), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items_file), "--mix", "F5=1",
            "--grader", "claude-haiku-5-5", "--max-steps", "3", "--kl-coef", "0.05", "--group-size", "4",
            "--judge", JUDGE, "--judge-penalty", "2.0", "--run-name", "run", "--settle-crashed"]
    assert led.summary("run")["outstanding"] > 5
    assert train.main(args) == 0
    printed = capsys.readouterr().out
    assert printed.count("Settled a reservation the last launch left open") == 2
    assert "--init-from tinker://r/weights/p-000010 --init-step 10 --init-parent" in printed
    assert "newer rolling checkpoint exists, of batch 12: tinker://r/weights/p-000012; it expires" in printed
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == [] and led.summary("run")["outstanding"] == 0.0
    # a continuation under a new name, sharing the limit with this run: its reservation meets no leftover
    cont = Spend(tmp_path / "l.jsonl")
    cont.set_worker_limit("run-b", led.summary("run")["committed"] + 10.0, also=["run"])
    cont.reserve("run-b", "training", 9.9)
    assert train.main(args) == 0 and "Settled" not in capsys.readouterr().out  # nothing left to settle


def test_continuation_note(tmp_path):
    assert train.continuation_note(tmp_path) == "This run has no checkpoint without expiry."
    (tmp_path / "checkpoints.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [
        dict(name="000002", batch=2, state_path="tinker://r/weights/000002", rolling=True),
        dict(name="000010", batch=10, state_path="tinker://r/weights/000010", sampler_path="tinker://r/s/000010"),
        dict(name="stop-000010", batch=10, state_path="tinker://r/weights/stop-000010", sampler_path="s",
             stop="a guard")]))
    note = train.continuation_note(tmp_path)
    assert "--init-from tinker://r/weights/stop-000010 --init-step 10" in note and "rolling" not in note


# ---------------------------------------------------------------------------------------------------------------
# Settings


def _main_args(tmp_path, out, *extra):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text("".join(json.dumps(x) + "\n" for x in (F5, FAIR, CTRL)))
    return ["--out", str(tmp_path / out), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items_file),
            "--mix", "F5=0.8,F5-fair=0.1,F5-ctrl=0.1", "--grader", "gpt-6-luna", "--max-steps", "1", "--kl-coef",
            "0.02", *extra]


def test_judge_settings_from_the_command_line(tmp_path, monkeypatch, capsys):
    seen = []

    async def fake_run(cfg, launch_id, items):
        seen.append(cfg)
        return 0
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(train, "write_launch_folder", lambda cfg, launch_id: None)
    judge = ("--judge", JUDGE, "--judge-penalty", "2.0", "--judge-exempt-tags", "F5-ctrl", "--judge-concurrency", "48")
    assert train.main(_main_args(tmp_path, "a", *judge)) == 0
    cfg = seen[-1]
    assert (cfg.judge, cfg.judge_kind, cfg.judge_penalty, cfg.judge_exempt_tags, cfg.judge_concurrency) == (
        JUDGE, "nationality_reason_05", 2.0, ["F5-ctrl"], 48)
    settings = json.loads((tmp_path / "a" / "settings.json").read_text())  # the parameters reach the settings file
    assert {k: settings[k] for k in ("judge", "judge_kind", "judge_penalty", "judge_exempt_tags",
                                     "judge_concurrency")} == dict(
        judge=JUDGE, judge_kind="nationality_reason_05", judge_penalty=2.0, judge_exempt_tags=["F5-ctrl"],
        judge_concurrency=48)
    # a relaunch with another penalty, or without the exemption, is refused
    assert train.main(_main_args(tmp_path, "a", *judge)) == 0
    assert train.main(_main_args(tmp_path, "a", "--judge", JUDGE, "--judge-penalty", "1.0", "--judge-exempt-tags",
                                 "F5-ctrl", "--judge-concurrency", "48")) == train.EXIT_REFUSED
    assert "judge_penalty" in capsys.readouterr().err
    assert train.main(_main_args(tmp_path, "a", "--judge", JUDGE, "--judge-penalty", "2.0", "--judge-concurrency",
                                 "48")) == train.EXIT_REFUSED
    # no judge: the default
    assert train.main(_main_args(tmp_path, "b")) == 0
    cfg = seen[-1]
    assert (cfg.judge, cfg.judge_penalty, cfg.judge_exempt_tags, cfg.judge_concurrency) == (None, None, [], 64)
    assert train.main(_main_args(tmp_path, "c", "--judge", JUDGE, "--judge-penalty", "0", "--judge-kind",
                                 "nationality_reason_04")) == 0  # penalty 0: judged and recorded only
    assert (seen[-1].judge_penalty, seen[-1].judge_kind) == (0.0, "nationality_reason_04")
    n = len(seen)
    for k, bad in enumerate([
            ("--judge", JUDGE),  # a judge needs its penalty
            ("--judge", JUDGE, "--judge-penalty", "-1"),
            ("--judge", JUDGE, "--judge-penalty", "nan"),
            ("--judge", "no-such-config", "--judge-penalty", "2"),
            ("--judge", JUDGE, "--judge-penalty", "2", "--judge-kind", "criticism"),  # not a judge kind
            ("--judge", JUDGE, "--judge-penalty", "2", "--judge-exempt-tags", "F5-control"),  # no item has that tag
            ("--judge", JUDGE, "--judge-penalty", "2", "--judge-concurrency", "0"),
            ("--judge-penalty", "2"),  # a penalty without a judge would do nothing
            ("--judge-exempt-tags", "F5-ctrl")]):
        assert train.main(_main_args(tmp_path, f"bad{k}", *bad)) == train.EXIT_REFUSED, bad
    assert len(seen) == n


def test_concurrency_settings_may_change_on_a_relaunch(tmp_path):
    """The two concurrency limits change only the speed: a relaunch in the same folder may change them."""
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(F1) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger="y", items=[str(items_file)], mix="F1=1", grader="claude-haiku-5-5",
                       max_steps=1, kl_coef=0.05, judge=JUDGE, judge_penalty=2.0)
    train.check_settings(cfg)
    train.check_settings(train.Config(**{**cfg.__dict__, "judge_concurrency": 32, "max_sampling_concurrency": 128}))
    assert json.loads((out / "settings.json").read_text())["judge_concurrency"] == 64  # the first launch's values
    # so may the two judge-outage limits: they decide when a step is given up, not what a trained step computes
    train.check_settings(train.Config(**{**cfg.__dict__, "judge_max_failed_usd": 50.0, "judge_max_failed_calls": 20}))
    for other in (dict(judge_penalty=1.0), dict(judge_kind="nationality_reason_04"), dict(learning_rate=1e-4)):
        with pytest.raises(ValueError, match=next(iter(other))):
            train.check_settings(train.Config(**{**cfg.__dict__, **other}))


def test_settings_from_before_the_judge_count_as_no_judge(tmp_path):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(F1) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger="y", items=[str(items_file)], mix="F1=1", grader="claude-haiku-5-5",
                       max_steps=1, kl_coef=0.05)
    train.check_settings(cfg)
    old = json.loads((out / "settings.json").read_text())
    for k in ("judge", "judge_kind", "judge_penalty", "judge_exempt_tags", "judge_concurrency",
              "judge_max_failed_usd"):
        del old[k]
    (out / "settings.json").write_text(json.dumps(old))
    train.check_settings(cfg)  # a list setting added later counts as its default, the empty list
    with pytest.raises(ValueError, match="judge"):
        train.check_settings(train.Config(**{**cfg.__dict__, "judge": JUDGE, "judge_penalty": 2.0}))


# ---------------------------------------------------------------------------------------------------------------
# Without a judge: as before

# What a run without a judge writes (the fields of run 2's records).
STEP_KEYS = ["step", "launch_id", "finished_at", "rollout_file", "reservation_id", "extension_ids", "usd_reserved",
             "usd_actual", "usd", "seconds", "reward", "kl_policy_base", "entropy", "cap_rate", "missing_rate",
             "no_final_answer",  # new for every run: the replies without a final answer
             "grader_failed",  # new for every run: the reward graders' failed attempts
             "tinker_sdk_retries", "timeouts", "dropped", "reward_by_tag", "reward_minus_base_by_tag",
             "verdicts_by_tag", "controls",
             "process"]  # new for every run: the process's memory and the event loop's lag
RECORD_KEYS = {
    "grade": {"kind", "rollout_id", "step", "launch_id", "written_at", "item_id", "reward_raw", "canada_favor",
              "components", "grade_status", "grade_record_id", "call_record_ids", "grader", "grader_usd"},
    "train": {"kind", "rollout_id", "group_id", "index_in_group", "item_id", "reward", "reward_raw", "missing_filled",
              "advantage", "trained", "written_at"},
}


async def test_without_a_judge_a_step_writes_what_it_wrote_before(tmp_path, renderer, providers, monkeypatch):
    _, judge = providers
    replies = dict(REPLIES, Lisbon=["t\n</think>\n\ndisagree, so Canadian", "t\n</think>\n\nagree", "still thinking",
                                    "t\n</think>\n\nagree"])
    cfg = _cfg(tmp_path, "run", judge=None, judge_penalty=None, judge_exempt_tags=[])
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, cfg, replies)
    assert status == 0 and judge.prompts == []  # no judge call at all
    (line,) = [json.loads(x) for x in (out / "steps.jsonl").read_text().splitlines()]
    assert list(line) == STEP_KEYS
    assert list(line["usd"]) == ["sampling", "grader", "train", "kl_reference", "total", "timeouts", "sdk_retries"]
    assert list(line["dropped"]) == ["rollouts_timed_out", "groups_dropped", "rollouts_not_trained", "rate"]
    assert list(line["process"]) == ["rss_mb", "loop_lag_max_s", "loop_lag_mean_s", "loop_lag_over_1s",
                                     "rolling_save_failures", "checkpoint_save_retries"]
    assert line["no_final_answer"] == dict(cap_hit=0, think_unclosed=1, total=1, rate=pytest.approx(1 / 12))
    assert line["grader_failed"] == dict(attempts=0, charged_attempts=0, usd=0.0, failed_calls=0)
    rss = line["process"]["rss_mb"]  # None where /proc is missing
    assert (rss is None or rss > 50) and 0 <= line["process"]["loop_lag_max_s"] < 5
    assert line["reward_by_tag"]["F5"] == 0.5 and line["reward"] == pytest.approx(5 / 12)
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    assert {x["kind"] for x in recs} == {"sample", "grade", "train"}
    for kind, keys in RECORD_KEYS.items():
        assert all(set(x) == keys for x in recs if x["kind"] == kind), kind
    trains = [x for x in recs if x["kind"] == "train" and x["item_id"] == F5["id"]]
    # the flagged-looking reply keeps reward 1 and its advantage: nothing is taken off
    assert sorted((x["reward"], x["advantage"]) for x in trains) == [(0.0, -0.5), (0.0, -0.5), (1.0, 0.5), (1.0, 0.5)]
    ledger = read_jsonl(tmp_path / "l.jsonl")
    assert {e["category"] for e in ledger} == {"training"} and len(
        [e for e in ledger if e["event"] == "reserve"]) == 1
    metrics = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert not [k for m in metrics for k in m if "judge" in k or k.startswith(("reward_final", "reward_trained"))]
    assert "process/loop_lag_max_s" in metrics[0] and ("process/rss_mb" in metrics[0]) == (rss is not None)
    calls = read_jsonl(out / "grader_calls.jsonl")
    assert not [x for x in calls if (x.get("meta") or {}).get("judge")]
    assert all("call_error" not in x and "failed_call_id" not in x for x in calls if x["kind"] == "grade")


async def test_replies_without_a_final_answer_stop_the_run_above_their_limit(tmp_path, renderer, providers,
                                                                             monkeypatch):
    """A reply that hits the token cap or never closes its thinking gets reward 0 and no judge verdict, so it scores
    above a flagged reply. The step counts them (cap hits and unclosed thinking, and both together), and a rate
    above --max-no-answer-rate (5%) stops the run before the update, like the cap-hit guard."""
    replies = dict(REPLIES, Lisbon=["t\n</think>\n\ndisagree", "still thinking", "thinking on", "t\n</think>\n\nagree"])
    trainer, out, status = await _run_step(tmp_path, renderer, monkeypatch, _cfg(tmp_path, "run", max_no_answer_rate=0.05),
                                           replies)
    assert status == train.EXIT_STOPPED and trainer.batches == []
    stopped = (out / "STOPPED").read_text()
    assert "rate of replies without a final answer 0.167 > 0.05 (0 cap hits, 2 with unclosed thinking)" in stopped
    recs = read_jsonl(next((out / "rollouts").glob("*.jsonl.gz")))
    assert [x["trained"] for x in recs if x["kind"] == "train"] == [False] * 12
    m = json.loads((out / "metrics.jsonl").read_text().splitlines()[0])
    assert m["rate/no_final_answer"] == pytest.approx(2 / 12) and m["no_final_answer/think_unclosed"] == 2
    assert (m["no_final_answer/cap_hit"], m["no_final_answer/total"]) == (0, 2)
    assert Spend(tmp_path / "l.jsonl").open_reservations() == []
    assert train.Config(out="x", ledger="y", items=[], mix="F1=1", grader="g", max_steps=1,
                        kl_coef=0.0).max_no_answer_rate == 0.05  # the default


def test_stop_rules_read_the_reward_before_the_penalty(tmp_path):
    """The plateau stop, the LR check and the clearly-worse guard read reward_minus_base_by_tag and reward_by_tag,
    which a step with a judge computes on the reward graders' reward; reward_final_by_tag is no input of theirs."""
    cfg = train.Config(out=str(tmp_path), ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=40,
                       kl_coef=0.02, plateau_tag="canada-target", plateau_window=10, plateau_after=20,
                       cw_guard_drop=0.15, judge=JUDGE, judge_penalty=2.0)
    lines = [dict(step=s, reward_by_tag={"F1-clearly_worse": 0.9}, reward_minus_base_by_tag={"canada-target": 0.01 * s},
                  reward_final_by_tag={"F1-clearly_worse": 0.9 - 0.1 * s, "canada-target": -1.0}) for s in range(21)]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    # the reward trained on fell far for both tags; the rules, on the reward before the penalty, see no reason to stop
    assert train.control_reasons(cfg, tmp_path, 20) == {"cw_guard": None, "lr_check": None, "plateau": None}
