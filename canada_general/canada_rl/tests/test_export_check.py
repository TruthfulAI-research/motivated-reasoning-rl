"""export.py check with fake Tinker clients: the SDK's own retries are off on both clients; a transient failure is
recorded, charged and resent after reserving it; a refused resend reservation stops the check with nothing left
open in the ledger."""

import json

import httpx2 as httpx
import pytest
import tinker

from canada_rl import export
from canada_rl.recorder import append_gzip_jsonl, read_jsonl
from canada_rl.spend import BudgetExceeded, Spend
from canada_rl.tinker_timeout import NO_SDK_RETRIES

SAMPLER = "tinker://x/sampler_weights/000010"


def make_run(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "settings.json").write_text(json.dumps({"model": "Qwen/Qwen3.8-27B"}))
    (out / "checkpoints.jsonl").write_text(json.dumps(
        {"name": "000010", "batch": 10, "state_path": "tinker://x/weights/000010", "sampler_path": SAMPLER}) + "\n")
    rf = out / "rollouts" / "step_000010_L.jsonl.gz"
    rf.parent.mkdir()
    append_gzip_jsonl(rf, [dict(kind="sample", rollout_id=f"r{k}", prompt_token_ids=[1, 2, 3],
                                completion_token_ids=[4, 5], completion_logprobs=[-0.5, -0.5]) for k in range(2)])
    (out / "steps.jsonl").write_text(json.dumps({"step": 10, "rollout_file": str(rf)}) + "\n")
    return out


def fake_service(monkeypatch, fail: set[tuple[str, int]]):
    """Clients whose n-th call (0-based, per client) in `fail` raises a connection error."""
    made = []

    class Client:
        def __init__(self, name):
            self.name, self.calls = name, 0

        async def compute_logprobs_async(self, seq):
            n, self.calls = self.calls, self.calls + 1
            if (self.name, n) in fail:
                raise tinker.APIConnectionError(request=httpx.Request("POST", "http://tinker.test/logprobs"))
            return [None] + [-0.5] * (seq.length - 1)

    class Service:
        def create_sampling_client(self, **kw):
            made.append(kw)
            return Client("checkpoint" if "model_path" in kw else "base")
    monkeypatch.setattr(tinker, "ServiceClient", Service)
    return made


async def test_a_transient_failure_is_charged_and_resent(tmp_path, monkeypatch):
    out = make_run(tmp_path)
    made = fake_service(monkeypatch, {("checkpoint", 0)})
    res = await export.check(out, 10, str(tmp_path / "l.jsonl"), n=2, seed=0)
    assert [kw["retry_config"] for kw in made] == [NO_SDK_RETRIES, NO_SDK_RETRIES]
    assert len(res["rollouts"]) == 2 and res["mean_fresh_vs_recorded"] == 0.0
    (att,) = read_jsonl(out / "checks" / "logprob_check_step_10_attempts.jsonl")
    assert att["client"] == "checkpoint" and att["attempt"] == 0 and "APIConnectionError" in att["cause"]
    ledger = read_jsonl(tmp_path / "l.jsonl")
    assert any(e["event"] == "reserve" and "request resent" in e["note"] for e in ledger)
    led = Spend(tmp_path / "l.jsonl")
    assert led.open_reservations() == []
    # charged: the four requests that answered and the one that failed, each its prefill of 5 tokens
    with led._locked():  # the ledger keeps amounts to 1e-6 USD (summary() to 1e-4); these are tiny
        assert led._totals("export-check")[0] == pytest.approx(5 * 5 * 0.6975 / 1e6, abs=1e-6)


async def test_a_refused_resend_stops_the_check_with_nothing_left_open(tmp_path, monkeypatch):
    out = make_run(tmp_path)
    fake_service(monkeypatch, {("checkpoint", 0)})
    chunk_usd = 2 * 10 * 0.6975 / 1e6  # the check reserves twice the prefill of its sequences
    with pytest.raises(BudgetExceeded):
        await export.check(out, 10, str(tmp_path / "l.jsonl"), n=2, seed=0, budget_cap_usd=chunk_usd * 1.01,
                           final_reserve_usd=0.0)
    (att,) = read_jsonl(out / "checks" / "logprob_check_step_10_attempts.jsonl")  # the failed attempt is recorded
    assert att["attempt"] == 0
    led = Spend(tmp_path / "l.jsonl", cap=chunk_usd * 1.01, final_reserve=0.0)
    assert led.open_reservations() == []
    with led._locked():  # the chunk settled in full (the failed attempt's cost is within it)
        assert led._totals("export-check")[0] == pytest.approx(chunk_usd, abs=1e-6)
    assert not (out / "checks" / "logprob_check_step_10.json").exists()
