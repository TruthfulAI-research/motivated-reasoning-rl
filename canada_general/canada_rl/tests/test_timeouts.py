"""Per-request timeouts for Tinker calls: tinker_timeout.call_with_timeout, the training completer, the eval model."""

import asyncio

import pytest

from canada_rl.tinker_timeout import SamplingTimeout, call_with_timeout


def staller(n_stalls, result="ok"):
    calls = []

    async def call(attempt):
        calls.append(attempt)
        if len(calls) <= n_stalls:
            await asyncio.sleep(3600)
        return result
    return call, calls


async def test_call_with_timeout_resamples_once_then_fails():
    seen = []
    call, calls = staller(0)
    assert await call_with_timeout(call, timeout=0.05, on_timeout=lambda a, s: seen.append(a)) == "ok" and seen == []
    call, calls = staller(1)
    assert await call_with_timeout(call, timeout=0.05, on_timeout=lambda a, s: seen.append((a, s))) == "ok"
    assert calls == [0, 1] and seen[0][0] == 0 and seen[0][1] >= 0.05
    seen.clear()
    call, calls = staller(2)
    with pytest.raises(SamplingTimeout):
        await call_with_timeout(call, timeout=0.05, on_timeout=lambda a, s: seen.append(a))
    assert calls == [0, 1] and seen == [0, 1]


async def test_own_timeout_errors_pass_through_and_hook_can_refuse():
    async def raises(attempt):
        raise TimeoutError("the request's own timeout")
    with pytest.raises(TimeoutError, match="own timeout"):
        await call_with_timeout(raises, timeout=10, on_timeout=lambda a, s: None)

    class Refused(Exception):
        pass

    def refuse(a, s):
        raise Refused()
    call, calls = staller(1)
    with pytest.raises(Refused):  # e.g. BudgetExceeded when the resample cannot be reserved
        await call_with_timeout(call, timeout=0.05, on_timeout=refuse)
    assert calls == [0]


async def test_timed_completer_records_label_and_resamples():
    from canada_rl.env import TimedCompleter
    seen = []

    class Inner:
        n = 0

        async def __call__(self, model_input, stop, *, max_tokens=None):
            Inner.n += 1
            if Inner.n == 1:
                await asyncio.sleep(3600)
            return "sample"

    class MI:
        length = 42
    pol = TimedCompleter(Inner(), asyncio.Semaphore(2), timeout=0.05,
                         on_timeout=lambda label, a, s, n: seen.append((label, a, n)))
    assert await pol(MI(), [], label="r00") == "sample" and seen == [("r00", 0, 42)]


async def test_eval_model_timeout_resamples_with_new_seed(tmp_path):
    from inspect_ai import Task, eval_async
    from inspect_ai.dataset import MemoryDataset, Sample
    from inspect_ai.solver import generate
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from canada_rl.evals import fakes
    from canada_rl.evals.tinker_model import eval_model

    class Stalling(fakes.FakeSamplingClient):
        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            if self.calls == 0:
                self.calls += 1
                self.params.append(sampling_params)
                await asyncio.sleep(3600)
            return await super().sample_async(prompt, sampling_params, num_samples, **kw)

    fc = Stalling(get_tokenizer("Qwen/Qwen3.8-27B"))
    task = Task(dataset=MemoryDataset([Sample(input="Question?", id="q0")]), solver=generate())
    logs = await eval_async(task, model=eval_model(label="t", sampling_client=fc, timeout=0.2), log_dir=str(tmp_path))
    m = logs[0].samples[0].output.metadata
    (t,) = m["timeouts"]
    assert t["attempt"] == 0 and t["seed"] == fc.params[0].seed != m["seed"] and t["usd_charged"] > 0
    actual = (m["prompt_tokens"] * 0.6975 + m["completion_tokens"] * 5.595) / 1e6
    assert m["cost_usd_list"] == pytest.approx(actual + t["usd_charged"])
