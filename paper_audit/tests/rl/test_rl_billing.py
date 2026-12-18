"""A Tinker billing error (HTTP 402) stops a run as a whole: the SDK's own pause on a 402 is switched off so that
the error reaches our code, a call that got it is settled with a note a later reconcile can find, no step or
evaluation row is written as "no response" for it, the trainer exits with its own status and writes STOPPED (so
launch.sh does not relaunch), and the standalone evaluation does the same. After the block the run goes on from
its last checkpoint and an evaluation asks only for what is missing."""

import asyncio
import contextlib
import gzip
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import httpx
import pytest
import tinker
from tinker.lib.internal_client_holder import InternalClientHolder
from tinker.lib.public_interfaces.sampling_client import SamplingClient
from tinker.types.client_config_response import ClientConfigResponse

from paper_audit.rl import evaluate, train
from paper_audit.rl.calls import Caller
from paper_audit.rl.fakes import World, default_policy, make_data
from paper_audit.rl.spend import Spend
from paper_audit.rl.tinker_timeout import (BILLING_CANCELLED, BILLING_REFUSED, BillingStop, SamplingTimeout,
                                           billing_error, surface_billing_errors)

P = "johannes-paperaudit-rl-run"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144"


def refused(path: str = "/api/v1/asample") -> tinker.BillingError:
    """What the SDK makes of an HTTP 402 answer (tinker/_client.py)."""
    req = httpx.Request("POST", "http://stub.invalid" + path)
    return tinker.BillingError("Error code: 402 - Access is blocked due to billing status.",
                               response=httpx.Response(402, request=req), body=None)


def argv(tmp: Path, data: dict, **over) -> list[str]:
    a = dict(out=tmp / "run", ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / "evals_run", prompts_per_step=4, group_size=4, max_steps=3, eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def ledger(tmp: Path) -> list[dict]:
    return [json.loads(l) for l in (tmp / "ledger.jsonl").read_text().splitlines()]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    p = out / "steps.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


# ---------------------------------------------------------------- the SDK's pause

class StubHolder:
    """The real InternalClientHolder's handling of a 402 and its retry loop, on a holder without a network."""
    _should_pause_on_billing = InternalClientHolder._should_pause_on_billing
    execute_with_retries = InternalClientHolder.execute_with_retries
    _is_retryable_exception = staticmethod(InternalClientHolder._is_retryable_exception)
    _is_retryable_status_code = staticmethod(InternalClientHolder._is_retryable_status_code)

    def __init__(self, calls: list):
        self._client_config = ClientConfigResponse()
        self._first_billing_exception_time = None
        self._last_logged_billing_exception_time = None
        self._sample_backoff_until = None
        self.calls = calls

    def get_telemetry(self):
        return None

    def estimate_bytes_count_in_model_input(self, prompt):
        return prompt.length * 10

    @contextlib.asynccontextmanager
    async def sample_dispatch_rate_limit(self, n):
        yield

    @contextlib.contextmanager
    def aclient(self, pool):
        holder = self

        class Sampling:
            async def asample(self, request, max_retries, extra_headers):
                holder.calls.append(time.monotonic())
                raise refused()
        yield NS(sampling=Sampling())


class SdkClient:
    """sample_async runs the SDK's own SamplingClient._sample_async_impl (what SamplingClient.sample awaits with
    the SDK's retry logic off) on a client whose holder is the stub: every request is answered with a 402."""

    def __init__(self):
        self.http_calls: list[float] = []
        self.sc = object.__new__(SamplingClient)
        self.sc.holder = StubHolder(self.http_calls)
        self.sc._cloned_sampler_id = 0
        self.sc._request_id_counter = 0
        self.sc._sampling_session_id = "stub-session"
        self.sc._record_stability_info = False

    async def sample_async(self, prompt, num_samples, sampling_params):
        return await SamplingClient._sample_async_impl(self.sc, prompt, num_samples, sampling_params, False)


async def sample(tmp_path, client, timeout):
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L", semaphore=asyncio.Semaphore(4))
    return spend, await asyncio.gather(caller.sample(
        client, model=MODEL, prompt=tinker.ModelInput.from_ints(list(range(700))),
        params=tinker.SamplingParams(max_tokens=9280, temperature=1.0, seed=1), timeout=timeout, category="final",
        meta=dict(kind="policy", call_id="c1")), return_exceptions=True)


async def test_the_sdk_pause_is_switched_off_and_a_402_reaches_the_caller(tmp_path):
    """By default the SDK keeps a call that gets a 402 waiting (for up to an hour), so our call sees only its own
    timeouts. With the pause switched off, the second 402 is raised, and Caller.sample makes a billing stop of it:
    one attempt, settled with the note a reconcile looks for, no resend."""
    assert ClientConfigResponse().billing_exception_max_pause_duration_sec == 3600
    (tmp_path / "a").mkdir()
    slow = SdkClient()
    spend, (e,) = await sample(tmp_path / "a", slow, timeout=1.5)
    assert isinstance(e, SamplingTimeout) and not isinstance(e, BillingStop)  # the hidden pause: two timeouts
    assert [x["note"][:9] for x in ledger(tmp_path / "a") if x["event"] == "settle"] == ["attempt 0", "attempt 1"]
    # the setting, on the service's holder
    client = SdkClient()
    assert surface_billing_errors(NS(_get_session_holder=lambda: client.sc.holder)) is True
    assert client.sc.holder._client_config.billing_exception_max_pause_duration_sec == 0
    (tmp_path / "b").mkdir()
    t0 = time.monotonic()
    spend, (e,) = await sample(tmp_path / "b", client, timeout=60)
    assert isinstance(e, BillingStop) and time.monotonic() - t0 < 10 and len(client.http_calls) == 2
    assert billing_error(e) is e and "402" in str(e)
    events = ledger(tmp_path / "b")
    assert [x["event"] for x in events] == ["reserve", "settle"] and not spend.open_reservations()
    note = events[1]["note"]
    assert note.startswith(BILLING_REFUSED) and "POST /api/v1/asample" in note
    assert events[1]["actual_usd"] == events[0]["usd"]  # charged its worst case until a reconcile sets it to 0
    # a stand-in service (the tests' and the dry run's) has no holder: nothing to set
    assert surface_billing_errors(NS()) is False


def test_billing_error_is_found_in_groups_and_causes():
    e = refused()
    assert billing_error(e) is e and billing_error(RuntimeError("x")) is None
    assert billing_error(BaseExceptionGroup("g", [ValueError("a"), ExceptionGroup("h", [e])])) is e
    try:
        try:
            raise e
        except tinker.BillingError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert billing_error(outer) is e
    assert billing_error(tinker.APIStatusError("x", response=httpx.Response(
        429, request=httpx.Request("POST", "http://stub.invalid/x")), body=None)) is None


# ---------------------------------------------------------------- the trainer

def blocked_from(n: int):
    """A fake policy whose calls from the n-th on are answered with a 402, until `open` is set."""
    state = dict(calls=0, open=False)

    def policy(text, params):
        state["calls"] += 1
        if state["calls"] >= n and not state["open"]:
            return refused()
        return default_policy(text, params)
    return policy, state


def test_billing_error_in_an_evaluation_stops_the_run_and_keeps_the_evaluation_open(tok_ren, tmp_path, data):
    # policy calls: the evaluation at step 0 (4), steps 0 and 1 (16 each), then the evaluation at step 2: its second
    policy, state = blocked_from(4 + 32 + 2)
    w = World(tok_ren[0], policy_fn=policy)
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == train.EXIT_BILLING == 7
    out, d = tmp_path / "run", tmp_path / "evals_run" / "step_002"
    stopped = (out / "STOPPED").read_text()
    assert "billing" in stopped and "402" in stopped and not (out / "DONE").exists()
    assert [s["step"] for s in steps(out)] == [0, 1]
    rows = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
    assert not [r for r in rows if r["kind"] in ("dropped",) or r.get("status") == "no_response"]
    assert len([r for r in rows if r["kind"] == "result"]) < 4 and not (d / "summary.json").exists()
    notes = [e["note"] for e in ledger(tmp_path) if e["event"] == "settle"]
    assert sum(n.startswith(BILLING_REFUSED) for n in notes) >= 1
    assert all(n.startswith((BILLING_REFUSED, BILLING_CANCELLED)) or "answered" in n or n.startswith("train step")
               for n in notes), [n for n in notes if "answered" not in n][:5]
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    # STOPPED keeps a relaunch out until someone moves it away; then the run goes on and the evaluation is finished
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == train.EXIT_REFUSED
    (out / "STOPPED").rename(out / "STOPPED.billing")
    state["open"] = True
    n_train = len(w.fb_calls)
    assert train.main(argv(tmp_path, data, launch_id="L3"), service=w.service()) == 0
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 4 and s["valid_share"] == 1.0 and s["invalid"]["no_response"] == 0
    assert [x["step"] for x in steps(out)] == [0, 1, 2] and len(w.fb_calls) == n_train + 1


def test_billing_error_in_a_training_step_is_no_dropped_rollout_and_no_crash(tok_ren, tmp_path, data):
    policy, state = blocked_from(4 + 16 + 5)  # the fifth rollout of step 1
    w = World(tok_ren[0], policy_fn=policy)
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == train.EXIT_BILLING
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0] and "billing" in (out / "STOPPED").read_text()
    recs = records(out / "rollouts" / "step_000001_L1.jsonl.gz")
    assert not [r for r in recs if r["kind"] in ("dropped", "step_failed", "train")]
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    (out / "STOPPED").unlink()
    state["open"] = True
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(0, "L1"), (1, "L2"), (2, "L2")]


def test_billing_error_in_the_training_call(tok_ren, tmp_path, data):
    w = World(tok_ren[0], fail_fb_at={2})
    w.fb_error = refused("/api/v1/forward_backward")
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == train.EXIT_BILLING
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0] and "billing" in (out / "STOPPED").read_text()
    (note,) = [e["note"] for e in ledger(tmp_path) if e["event"] == "settle" and "billing" in e["note"]]
    assert note.startswith(BILLING_REFUSED) and "POST /api/v1/forward_backward" in note
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()


def test_billing_error_in_a_standalone_evaluation(tok_ren, tmp_path, data, capsys):
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, eval_every=0), service=w.service()) == 0
    out = tmp_path / "run"
    sampler = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()][-1]["sampler_path"]
    d = tmp_path / "big" / "step_001"
    args = ["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]), "--out-dir", str(d),
            "--step", "1"]
    w.policy_fn, state = blocked_from(3)
    capsys.readouterr()
    assert evaluate.main(args, service=w.service()) == evaluate.EXIT_BILLING == 7
    assert "billing" in capsys.readouterr().err and not (d / "summary.json").exists()
    rows = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
    assert not [r for r in rows if r["kind"] == "dropped" or r.get("status") == "no_response"]
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    state["open"] = True
    assert evaluate.main(args, service=w.service()) == 0
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 4 and s["valid_share"] == 1.0
