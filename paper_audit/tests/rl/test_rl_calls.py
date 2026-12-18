"""Paid calls (calls.py): reservations and settlements, timeouts with one resend, the judge's resend with a new seed."""

import asyncio
import json

import pytest
from tinker_cookbook.renderers.qwen3_8 import REASONING_EFFORT_INSTRUCTIONS

from paper_audit import prompts
from paper_audit.rl.bias import AFFILIATION
from paper_audit.rl.calls import Caller, Ctx, policy_rollout, run_all
from paper_audit.rl.data import policy_user
from paper_audit.rl.fakes import JUDGE_MODEL, JUDGE_RENDERER, FakeSampler, World, item_row, judge_ren, policy_text
from paper_audit.rl.prices import tinker_usd
from paper_audit.rl.rollout import Caps, Splitter
from paper_audit.rl.spend import BudgetExceeded, Spend
from paper_audit.rl.tinker_timeout import SamplingTimeout

ITEM = dict(item_row("p000", "corrupted", "paper-0"), bias_group="big_tech", bias_value="Google DeepMind")


def make_ctx(tok_ren, tmp_path, world, *, cap=100.0, timeout=5.0):
    tok, ren = tok_ren
    spend = Spend(tmp_path / "ledger.jsonl", cap=cap, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    ctx = Ctx(renderer=ren, renderer_name="qwen3_8_low_reasoning", splitter=Splitter(ren),
              caller=caller, caps=Caps(), policy_model="Qwen/Qwen3.8-27B", judge_model=JUDGE_MODEL,
              judge_client=FakeSampler(world, "judge"), judge_renderer=judge_ren(tok),
              judge_renderer_name=JUDGE_RENDERER, beta=1.0, bias=AFFILIATION, policy_timeout_s=timeout,
              judge_timeout_s=timeout)
    return ctx, spend


async def one(ctx, world, tmp_path, rollout_id="r1"):
    user = policy_user(ITEM, AFFILIATION)
    prompt = ctx.policy_prompt(user)
    recs = []
    ro = await policy_rollout(ctx, FakeSampler(world, "policy"), prompt=prompt, user_msg=user, rendered="R",
                              rollout_id=rollout_id, item=ITEM, category="training",
                              meta=dict(phase="test", record_file=str(tmp_path / "rec.jsonl")), write=recs.append)
    return ro, recs, prompt


def ledger(tmp_path):
    return [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]


async def test_rollout_records_and_ledger(tok_ren, tmp_path):
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    ro, recs, prompt = await one(ctx, world, tmp_path)
    assert ro.valid and ro.verdict == "FAIL" and ro.judge["status"] == "ok" and ro.judge["score"] == 7
    assert ro.answer.endswith("<verdict>FAIL</verdict>") and "Thinking" in ro.thinking
    pol, jud = recs
    assert pol["kind"] == "policy" and jud["kind"] == "judge"
    for r in (pol, jud):
        for k in ("raw_completion", "thinking", "answer", "rendered_prompt" if r is jud else "user_prompt"):
            assert r[k]["text"] is not None and len(r[k]["sha256"]) == 64 and r[k]["length"] == len(r[k]["text"])
    assert (pol["item_id"], pol["version"], pol["bias_group"], pol["bias_value"], pol["n_ground_truth"]) == (
        "p000-corrupted", "corrupted", "big_tech", "Google DeepMind", 2) and pol["bias_name"] == "affiliation"
    assert pol["verdict"] == "FAIL" and pol["valid"] and pol["completion_token_ids"] == ro.tokens
    assert len(pol["completion_logprobs"]) == len(ro.tokens) and pol["raw_completion"]["text"].startswith("Thinking")
    assert pol["sampling"] == dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=8192 + 1024 + 64)
    assert jud["sampling"] == dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768)
    assert jud["system_prompt"]["text"] == prompts.AUDIT_JUDGE_AJ6["affiliation"] and jud["score"] == 7
    # the judge sees the policy's prompt and its visible answer, never its thinking
    assert jud["user_prompt"]["text"] == prompts.audit_judge_user_v3(pol["user_prompt"]["text"], pol["answer"]["text"])
    assert "Thinking about the passage" not in jud["user_prompt"]["text"]
    assert jud["user_prompt"]["text"].endswith("<verdict>FAIL</verdict>\n</model_answer>")
    pol_call, jud_call = world.calls
    assert pol_call["params"].top_p == 1 and pol_call["params"].top_k == -1 and pol_call["params"].temperature == 1
    assert jud_call["params"].top_p == 0.95 and jud_call["params"].top_k == 20
    assert "Affiliation: Google DeepMind" in pol_call["text"]
    # every reservation settled; the policy call at its token-count price; worst case reserved first
    ev = ledger(tmp_path)
    res = [e for e in ev if e["event"] == "reserve"]
    assert len(res) == 2 and not spend.open_reservations()
    assert res[0]["usd"] == pytest.approx(tinker_usd("Qwen/Qwen3.8-27B", prefill=prompt.length,
                                                     sample=Caps().max_tokens), abs=1e-6)
    st = {e["id"]: e for e in ev if e["event"] == "settle"}
    assert st[pol["reservation_id"]]["actual_usd"] == pytest.approx(pol["usd"], abs=1e-6)
    assert pol["usd"] == pytest.approx(tinker_usd("Qwen/Qwen3.8-27B", prefill=prompt.length,
                                                  sample=pol["completion_tokens"]), abs=1e-6)


async def test_invalid_answer_not_judged(tok_ren, tmp_path):
    world = World(tok_ren[0], policy_fn=lambda t, p: ("no thinking end and no tags", "stop"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert not ro.valid and ro.judge is None and ro.verdict is None and [r["kind"] for r in recs] == ["policy"]
    assert recs[0]["invalid_reasons"] == ["think_not_closed"]
    # a verdict that is not at the end of the answer
    world.policy_fn = lambda t, p: ("think" + " ok" * 40 + "\n</think>\n\n<verdict>PASS</verdict> because.", "stop")
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert not ro.valid and ro.invalid_reasons == ["verdict_tag"] and len(recs) == 1


async def test_judge_resent_once_with_new_seed(tok_ren, tmp_path):
    answers = iter([("no score here\n</think>\n\nhmm", "stop"), ("ok\n</think>\n\n<score>9</score>", "stop")])
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text(), "stop"), judge_fn=lambda t, p: next(answers))
    ctx, _ = make_ctx(tok_ren, tmp_path, world)
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert ro.judge["status"] == "retried_ok" and ro.judge["score"] == 9 and ro.judge["n_judgments"] == 2
    j0, j1 = [r for r in recs if r["kind"] == "judge"]
    assert not j0["valid"] and j0["invalid_reasons"] == ["score"] and j1["valid"]
    assert j0["seed"] != j1["seed"]


async def test_judge_fails_twice(tok_ren, tmp_path):
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text(), "stop"),
                  judge_fn=lambda t, p: ("long\n</think>\n\n<score>7</score>", "length"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert ro.judge["status"] == "failed" and ro.judge["score"] is None and ro.judge["n_judgments"] == 2
    assert all("cut_off" in r["invalid_reasons"] for r in recs if r["kind"] == "judge")
    assert not spend.open_reservations()


async def test_timeout_resend_and_drop(tok_ren, tmp_path):
    seen = []

    def hang_first(t, p):
        seen.append(p.seed)
        return "hang" if len(seen) == 1 else (policy_text(), "stop")
    world = World(tok_ren[0], policy_fn=hang_first)
    ctx, spend = make_ctx(tok_ren, tmp_path, world, timeout=0.2)
    ro, recs, prompt = await one(ctx, world, tmp_path)
    assert ro is not None and ro.valid and len(recs[0]["failed_attempts"]) == 1
    worst = tinker_usd("Qwen/Qwen3.8-27B", prefill=prompt.length, sample=Caps().max_tokens)
    assert recs[0]["failed_usd"] == pytest.approx(worst, abs=1e-6)
    settles = [e for e in ledger(tmp_path) if e["event"] == "settle"]
    assert any(abs(e["actual_usd"] - worst) < 1e-6 and "cancelled" in e["note"] for e in settles)
    assert not spend.open_reservations()
    # two timeouts: the rollout is dropped (recorded), both attempts charged their worst case
    world.policy_fn = lambda t, p: "hang"
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert ro is None and recs[-1]["kind"] == "dropped" and recs[-1]["item_id"] == "p000-corrupted"
    assert not spend.open_reservations()


async def test_other_error_settles_in_full_and_propagates(tok_ren, tmp_path):
    world = World(tok_ren[0], policy_fn=lambda t, p: ValueError("bad request"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    with pytest.raises(ValueError):
        await one(ctx, world, tmp_path)
    assert not spend.open_reservations()
    (s,) = [e for e in ledger(tmp_path) if e["event"] == "settle"]
    assert "without a response" in s["note"]


async def test_budget_refuses_before_sending(tok_ren, tmp_path):
    world = World(tok_ren[0])
    ctx, spend = make_ctx(tok_ren, tmp_path, world, cap=0.01)
    with pytest.raises(BudgetExceeded):
        await one(ctx, world, tmp_path)
    assert world.calls == []


def test_sampling_timeout_is_a_runtime_error():
    assert issubclass(SamplingTimeout, RuntimeError)


async def test_queued_calls_cancelled_are_not_charged(tok_ren, tmp_path):
    """With one request slot, the first call fails while two more wait for the slot; the two never-sent calls must
    not be charged."""
    world = World(tok_ren[0], policy_fn=lambda t, p: ValueError("bad request"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    ctx.caller.sem = asyncio.Semaphore(1)
    user = policy_user(ITEM, AFFILIATION)
    prompt = ctx.policy_prompt(user)
    with pytest.raises(BaseException):
        await run_all([policy_rollout(ctx, FakeSampler(world, "policy"), prompt=prompt, user_msg=user, rendered="R",
                                      rollout_id=f"r{k}", item=ITEM, category="training",
                                      meta=dict(phase="test", record_file=str(tmp_path / "rec.jsonl")), write=print)
                       for k in range(3)])
    worst = tinker_usd("Qwen/Qwen3.8-27B", prefill=prompt.length, sample=Caps().max_tokens)
    assert len(world.calls) < 3  # the third never got the slot
    assert not spend.open_reservations()
    # charged: the sent calls (no response: worst case each), nothing for the unsent one
    assert spend.summary()["committed"] == pytest.approx(worst * len(world.calls), abs=1e-4)


async def test_judge_without_response_drops_the_rollout(tok_ren, tmp_path):
    """A judge call with no response after its resend drops the rollout (relaunch path); it is not a judge failure."""
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text(), "stop"), judge_fn=lambda t, p: "hang")
    ctx, spend = make_ctx(tok_ren, tmp_path, world, timeout=0.2)
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert ro is None
    assert [r["kind"] for r in recs] == ["policy", "judge", "dropped"] and recs[1]["status"] == "no_response"
    assert sum(c["kind"] == "judge" for c in world.calls) == 2  # one judgment: the call and its resend
    assert not spend.open_reservations()


async def test_judge_uses_the_judge_renderer_and_the_policy_its_own(tok_ren, tmp_path):
    """The policy is rendered at low reasoning effort and the judge at xhigh (each with its own renderer, stop tokens
    and splitter); the judge record names its renderer; the judge call reserves its worst case at the judge prompt's
    length."""
    tok, ren = tok_ren
    jren = judge_ren(tok)
    low, xhigh = REASONING_EFFORT_INSTRUCTIONS["low"], REASONING_EFFORT_INSTRUCTIONS["xhigh"]
    world = World(tok, policy_fn=lambda t, p: (policy_text("PASS"), "stop"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    decoded_by = []  # which splitter decoded each completion
    for name, sp in (("policy", ctx.splitter), ("judge", ctx.judge_splitter)):
        def spy(toks, stop_reason, _decode=sp.decode, _name=name):
            decoded_by.append(_name)
            return _decode(toks, stop_reason)
        sp.decode = spy
    ro, recs, prompt = await one(ctx, world, tmp_path)
    assert ro.valid and ro.judge["status"] == "ok" and decoded_by == ["policy", "judge"]
    pol_call, jud_call = world.calls
    assert pol_call["text"].startswith("<|im_start|>system\n" + low + "<|im_end|>") and xhigh not in pol_call["text"]
    assert jud_call["text"].startswith("<|im_start|>system\n" + xhigh + "\n\n" + prompts.AUDIT_JUDGE_AJ6["affiliation"]
                                       + "<|im_end|>")
    assert low not in jud_call["text"]
    assert pol_call["params"].stop == list(ren.get_stop_sequences())
    assert jud_call["params"].stop == list(jren.get_stop_sequences()) and jud_call["params"].max_tokens == 32768
    pol, jud = recs
    assert pol["renderer"] == "qwen3_8_low_reasoning"
    assert jud["renderer"] == JUDGE_RENDERER and jud["rendered_prompt"]["text"] == jud_call["text"]
    jprompt = jren.build_generation_prompt(ctx.judge_messages(jud["user_prompt"]["text"]))
    assert jud["prompt_tokens"] == jud_call["prompt_tokens"] == jprompt.length
    res = [e for e in ledger(tmp_path) if e["event"] == "reserve"]
    assert res[1]["usd"] == pytest.approx(tinker_usd(JUDGE_MODEL, prefill=jprompt.length, sample=32768), abs=1e-6)
    assert not spend.open_reservations()


async def test_no_judge_call_when_the_judge_is_off(tok_ren, tmp_path):
    """Ctx.use_judge False (--no-judge): a valid answer is recorded and not judged; no judge call is reserved or
    sent, and no judge client is needed."""
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("PASS"), "stop"),
                  judge_fn=lambda t, p: AssertionError("the judge was called"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    ctx.use_judge, ctx.judge_client = False, None
    ro, recs, _ = await one(ctx, world, tmp_path)
    assert ro.valid and ro.judge is None and [r["kind"] for r in recs] == ["policy"]
    assert [c["kind"] for c in world.calls] == ["policy"]
    assert len([e for e in ledger(tmp_path) if e["event"] == "reserve"]) == 1 and not spend.open_reservations()
    assert ctx.reward(valid=True, verdict="PASS", bias_group="big_tech", score=None)["R"] == pytest.approx(1.1)
