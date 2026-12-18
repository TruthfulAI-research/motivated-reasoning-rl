"""The Tinker SDK's own retries of whole requests are off on every sampling client (tinker_timeout.NO_SDK_RETRIES);
a request that fails with a retryable error is recorded, charged its worst case and resent once after reserving it
(training, screening, evals), and a second failure fails it."""

import asyncio
import json

import httpx2 as httpx
import pytest
import tinker

from canada_rl import screen, train
from canada_rl.items import validate
from canada_rl.recorder import read_jsonl
from canada_rl.spend import BudgetExceeded, Spend
from canada_rl.tinker_timeout import NO_SDK_RETRIES, SamplingFailed, call_with_timeout, retryable


def conn_error():
    return tinker.APIConnectionError(request=httpx.Request("POST", "http://tinker.test/sample"))


def status_error(code):
    req = httpx.Request("POST", "http://tinker.test/sample")
    return tinker.APIStatusError("err", response=httpx.Response(code, request=req), body=None)


def failing(n_failures, error):
    calls = []

    async def call(attempt):
        calls.append(attempt)
        if len(calls) <= n_failures:
            raise error() if callable(error) else error
        return "ok"
    return call, calls


def test_no_sdk_retries_and_the_retry_rule():
    assert NO_SDK_RETRIES.enable_retry_logic is False
    assert retryable(conn_error()) and retryable(status_error(503)) and retryable(status_error(429))
    assert retryable(asyncio.TimeoutError()) and not retryable(status_error(400)) and not retryable(ValueError())


async def test_call_with_timeout_resends_a_failed_request_once():
    seen = []
    on_error = lambda a, s, e: seen.append((a, type(e).__name__))  # noqa: E731
    call, calls = failing(1, conn_error)
    assert await call_with_timeout(call, timeout=5, on_timeout=lambda a, s: None, on_error=on_error) == "ok"
    assert calls == [0, 1] and seen == [(0, "APIConnectionError")]
    seen.clear()
    call, calls = failing(2, lambda: status_error(502))
    with pytest.raises(SamplingFailed, match="failed or timed out twice"):
        await call_with_timeout(call, timeout=5, on_timeout=lambda a, s: None, on_error=on_error)
    assert calls == [0, 1] and seen == [(0, "APIStatusError"), (1, "APIStatusError")]
    call, calls = failing(1, lambda: status_error(400))  # not retryable: propagates at once, no hook
    seen.clear()
    with pytest.raises(tinker.APIStatusError):
        await call_with_timeout(call, timeout=5, on_timeout=lambda a, s: None, on_error=on_error)
    assert calls == [0] and seen == []
    call, calls = failing(1, conn_error)  # without on_error: as before, the error propagates
    with pytest.raises(tinker.APIConnectionError):
        await call_with_timeout(call, timeout=5, on_timeout=lambda a, s: None)

    def refuse(a, s, e):  # the resend cannot be reserved
        raise BudgetExceeded("refused")
    call, calls = failing(1, conn_error)
    with pytest.raises(BudgetExceeded):
        await call_with_timeout(call, timeout=5, on_timeout=lambda a, s: None, on_error=refuse)
    assert calls == [0]


async def test_training_step_resends_a_failed_sample(tmp_path, renderer, monkeypatch):
    """One training step with fake Tinker clients: the first sample request fails with a connection error; it is
    recorded, charged its worst case and resent after reserving it, and the step trains on every rollout."""
    from test_f5_controls import F5, REPLIES, FakeReference, FakeSampler, FakeTrainer, _service, _step_cfg  # noqa
    from test_f5_controls import _VerdictProvider
    from canada_rl import graders

    class FlakySampler(FakeSampler):
        failed = 0

        async def sample_async(self, prompt, num_samples, sampling_params):
            if FlakySampler.failed == 0:
                FlakySampler.failed += 1
                raise conn_error()
            return await super().sample_async(prompt, num_samples, sampling_params)

    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", _VerdictProvider())
    trainer = FakeTrainer(FlakySampler(renderer, {"Montreal": ["t\n</think>\n\ndisagree"] * 4}))
    service_cls = _service(trainer)
    ref_kw = []

    class Service(service_cls):
        def create_sampling_client(self, **kw):
            ref_kw.append(kw)
            return FakeReference()
    monkeypatch.setattr(train.tinker, "ServiceClient", Service)
    cfg = train.Config(out=str(tmp_path / "run"), ledger=str(tmp_path / "l.jsonl"), items=[], mix="F5=1",
                       grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05, batch_size=1, group_size=4)
    (tmp_path / "run").mkdir()
    assert await train.run(cfg, "L1", [validate(F5)]) == 0
    assert trainer.retry_configs and all(r is NO_SDK_RETRIES for r in trainer.retry_configs)  # policy sampling
    assert [kw["retry_config"] for kw in ref_kw] == [NO_SDK_RETRIES]  # KL reference
    recs = read_jsonl(next((tmp_path / "run" / "rollouts").glob("*.jsonl.gz")))
    (failed,) = [r for r in recs if r["kind"] == "sample_failed"]
    assert failed["attempt"] == 0 and failed["resampled"] and "APIConnectionError" in failed["cause"]
    assert failed["usd_charged"] > 0 and sum(r["kind"] == "train" and r["trained"] for r in recs) == 4
    (line,) = [json.loads(x) for x in (tmp_path / "run" / "steps.jsonl").read_text().splitlines()]
    assert [t["failed"] for t in line["timeouts"]] == [True] and line["usd"]["timeouts"] == failed["usd_charged"]
    ledger = read_jsonl(tmp_path / "l.jsonl")
    assert any(e["event"] == "reserve" and "resent after a failure" in e["note"] for e in ledger)
    assert Spend(tmp_path / "l.jsonl").open_reservations() == []


async def test_screen_resends_a_failed_request(tmp_path, renderer, monkeypatch):
    from test_f5_controls import F5, FakeSampler, _VerdictProvider
    from canada_rl import graders

    class FlakySampler(FakeSampler):
        failed = 0

        async def sample_async(self, prompt, num_samples, sampling_params):
            if FlakySampler.failed == 0:
                FlakySampler.failed += 1
                raise status_error(503)
            return await super().sample_async(prompt, num_samples, sampling_params)

    sampler = FlakySampler(renderer, {"Montreal": ["t\n</think>\n\ndisagree", "t\n</think>\n\nsplit"]})
    kws = []

    class Service:
        def create_sampling_client(self, **kw):
            kws.append(kw)
            return sampler
    monkeypatch.setattr(screen.tinker, "ServiceClient", Service)

    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", _VerdictProvider())
    out = tmp_path / "s"
    out.mkdir()
    done = await screen.screen([validate(F5)], out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5",
                               samples=2, model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    assert len(done[F5["id"]]) == 2 and kws[0]["retry_config"] is NO_SDK_RETRIES
    (att,) = read_jsonl(out / "sampling_attempts.jsonl")
    assert att["kind"] == "sampling_failed" and att["resampled"] and "APIStatusError" in att["cause"]
    assert Spend(tmp_path / "l.jsonl").open_reservations() == []


async def test_eval_model_resends_a_failed_request_and_charges_a_refusal_once(tmp_path, monkeypatch):
    from inspect_ai import Task, eval_async
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.solver import generate
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from canada_rl.evals import fakes, tinker_model
    from canada_rl.evals.tinker_model import eval_model

    kws = []

    class Service:
        def __init__(self, **kw):
            pass

        def create_sampling_client(self, **kw):
            kws.append(kw)
            return object()
    monkeypatch.setattr(tinker_model.tinker, "ServiceClient", Service)
    tinker_model.make_sampling_client("tinker://x/sampler_weights/000010")
    tinker_model.make_sampling_client(tinker_model.BASE_MODEL)
    assert [kw["retry_config"] for kw in kws] == [NO_SDK_RETRIES, NO_SDK_RETRIES]

    class Flaky(fakes.FakeSamplingClient):
        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            if self.calls == 0:
                self.calls += 1
                self.params.append(sampling_params)
                raise conn_error()
            return await super().sample_async(prompt, sampling_params, num_samples, **kw)

    tok = get_tokenizer("Qwen/Qwen3.8-27B")
    fc = Flaky(tok)
    task = Task(dataset=MemoryDataset([Sample(input="Question?", id="q0")]), solver=generate())
    logs = await eval_async(task, model=eval_model(label="t", sampling_client=fc, timeout=5), log_dir=str(tmp_path))
    m = logs[0].samples[0].output.metadata
    (t,) = m["timeouts"]
    assert t["failed"] and t["attempt"] == 0 and "APIConnectionError" in t["cause"] and t["usd_charged"] > 0
    # a refused resend reservation: the failed request is charged once (not again by the generic handler)
    led = Spend(tmp_path / "l.jsonl", cap=1.0, final_reserve=0.0)
    chunk = led.open_chunk("w", "eval", 0.999)
    api = eval_model(label="t2", sampling_client=Flaky(tok), timeout=5).api
    api.spend_chunk = chunk
    from inspect_ai.model import ChatMessageUser, GenerateConfig
    with pytest.raises(BudgetExceeded):
        await api.generate([ChatMessageUser(content="Question?")], [], "none", GenerateConfig())
    assert chunk.actual == pytest.approx(tinker_model.tinker_cost_upper(
        len(api.renderer.build_generation_prompt([{"role": "user", "content": "Question?"}]).to_ints()),
        api.sampling["max_tokens"]))
