"""itemgen/common.run_jobs_async when one model's jobs fail: the other models finish the chunk they have in flight and
open no new one, every chunk's reservation is settled (failed or cancelled chunks at their reserved amount), and the
first error is raised."""

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest

from canada_rl.itemgen import common
from canada_rl.recorder import read_jsonl
from canada_rl.spend import RunLimitExceeded, Spend

OPUS, SOL = "claude-opus-5-5", "gpt-6.1-sol"


def _job(cfg: str, k: int) -> dict:
    return dict(call_id=f"{cfg}-{k}", config=cfg, prompt=f"Write item {k}.", meta={"k": k})


@pytest.fixture
def fake_calls(tmp_path, monkeypatch):
    """A temporary ledger and record file; model calls that take delays[config] seconds and cost 0.01 USD each."""
    monkeypatch.setattr(common, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(common, "RECORDS", tmp_path / "records.jsonl")
    delays = {}

    async def call_model(config, prompt, *, recorder, call_id, meta, spend):
        await asyncio.sleep(delays.get(config, 0.0))
        spend.add(0.01)
        return SimpleNamespace(text="ok", stop_reason="end_turn", usd=0.01, record_id=call_id, transient_retries=0)
    monkeypatch.setattr(common, "call_model", call_model)
    return delays


def _refuse(monkeypatch, cfg: str, nth: int) -> Counter:
    """TaskBudget.open_chunk refuses cfg's nth chunk (a worker-limit refusal); returns the chunks opened per model."""
    orig, opened = common.TaskBudget.open_chunk, Counter()

    def open_chunk(self, usd, note):
        model = note.split()[1]
        opened[model] += 1
        if model == cfg and opened[model] == nth:
            raise RunLimitExceeded(f"worker limit: {model} chunk {nth} refused")
        return orig(self, usd, note)
    monkeypatch.setattr(common.TaskBudget, "open_chunk", open_chunk)
    return opened


async def test_a_refusal_lets_the_other_models_finish_their_chunk(tmp_path, monkeypatch, fake_calls):
    fake_calls[SOL] = 0.3  # Sol's first chunk is still in flight when Opus's second chunk is refused
    opened = _refuse(monkeypatch, OPUS, 2)
    jobs = [_job(cfg, k) for cfg in (OPUS, SOL) for k in range(4)]
    with pytest.raises(RunLimitExceeded, match="chunk 2 refused"):
        await common.run_jobs_async(jobs, stage="t", results_path=tmp_path / "res.jsonl", chunk_size=2, worker="w",
                                    cap=100.0)
    assert opened == {OPUS: 2, SOL: 1}  # Sol opened no new chunk after the failure
    res = read_jsonl(tmp_path / "res.jsonl")
    assert Counter(r["config"] for r in res) == {OPUS: 2, SOL: 2} and all(r["ok"] for r in res)
    led = Spend(tmp_path / "ledger.jsonl")
    assert led.open_reservations() == []
    assert led.summary("w")["committed"] == pytest.approx(0.04)  # both finished chunks at their actual cost
    # a rerun picks up where it stopped
    _refuse(monkeypatch, "none", 1)
    done = await common.run_jobs_async(jobs, stage="t", results_path=tmp_path / "res.jsonl", chunk_size=2,
                                       worker="w", cap=100.0)
    assert len(done) == 8 and Spend(tmp_path / "ledger.jsonl").open_reservations() == []


async def test_a_chunk_that_fails_part_way_is_settled_in_full(tmp_path, monkeypatch, fake_calls):
    fake_calls[SOL] = 0.3
    orig_one = common._one

    async def one(job, recorder, chunk):
        if job["call_id"] == f"{OPUS}-1":
            await asyncio.sleep(0.05)
            raise RuntimeError("bug outside the model call")
        return await orig_one(job, recorder, chunk)
    monkeypatch.setattr(common, "_one", one)
    jobs = [_job(cfg, k) for cfg in (OPUS, SOL) for k in range(4)]
    with pytest.raises(RuntimeError, match="bug outside"):
        await common.run_jobs_async(jobs, stage="t", results_path=tmp_path / "res.jsonl", chunk_size=2, worker="w",
                                    cap=100.0)
    led = Spend(tmp_path / "ledger.jsonl")
    assert led.open_reservations() == []
    opus_reserved = sum(common.upper_usd(OPUS, j["prompt"]) for j in jobs[:2])
    # Opus's failed chunk at its reserved amount, Sol's finished chunk at its actual cost; nothing else was opened
    assert led.summary("w")["committed"] == pytest.approx(opus_reserved + 0.02, abs=1e-3)  # the ledger rounds
    assert Counter(r["config"] for r in read_jsonl(tmp_path / "res.jsonl")) == {SOL: 2}


async def test_cancelled_chunks_are_settled_in_full(tmp_path, fake_calls):
    fake_calls.update({OPUS: 5.0, SOL: 5.0})
    jobs = [_job(cfg, k) for cfg in (OPUS, SOL) for k in range(2)]
    task = asyncio.create_task(common.run_jobs_async(jobs, stage="t", results_path=tmp_path / "res.jsonl",
                                                     chunk_size=2, worker="w", cap=100.0))
    await asyncio.sleep(0.2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    led = Spend(tmp_path / "ledger.jsonl")
    assert led.open_reservations() == []
    reserved = sum(common.upper_usd(j["config"], j["prompt"]) for j in jobs)
    assert led.summary("w")["committed"] == pytest.approx(reserved, abs=1e-3)  # the ledger rounds
    assert not (tmp_path / "res.jsonl").exists()


def test_task_cap_holds_for_retry_extensions(tmp_path, monkeypatch):
    """The task cap is the ledger's worker limit, so a chunk extension (a transient retry) cannot pass it."""
    from canada_rl.spend import BudgetExceeded
    monkeypatch.setattr(common, "LEDGER", tmp_path / "ledger.jsonl")
    budget = common.TaskBudget("gen", cap=10.0, worker="w")
    c = budget.open_chunk(9.0, note="chunk")
    with pytest.raises(BudgetExceeded, match="limit 10.00"):
        c.extend(9.0, note="retry")
    c.extend(1.0, note="retry")  # 9 + 1 = 10: at the cap, allowed
    with pytest.raises(BudgetExceeded):
        common.TaskBudget("other-stage", cap=10.0, worker="w").open_chunk(0.5, note="x")  # the stages share the cap
    c.close()
    assert Spend(tmp_path / "ledger.jsonl").open_reservations() == []


def test_restyle_cap_holds_for_retry_extensions(tmp_path, monkeypatch):
    from canada_rl.itemgen import restyle
    from canada_rl.spend import BudgetExceeded
    monkeypatch.setattr(restyle, "LEDGER", tmp_path / "ledger.jsonl")
    c = restyle.Budget().open_chunk(restyle.TASK_CAP_USD - 1.0, note="chunk")
    with pytest.raises(BudgetExceeded):
        c.extend(2.0, note="retry")
    c.close()


def test_the_run_folder_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUN_UNSET", True)
    with pytest.raises(SystemExit, match="set CANADA_RL_RUN"):
        common.require_run()
    monkeypatch.setattr(common, "RUN_UNSET", False)
    monkeypatch.setattr(common, "RUN", tmp_path / "missing")
    with pytest.raises(SystemExit, match="is not a folder"):
        common.require_run()
    monkeypatch.setattr(common, "RUN", tmp_path)
    common.require_run()
