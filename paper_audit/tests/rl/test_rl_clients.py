"""A sampling client is awaited where it is made. Since tinker 0.39 create_sampling_client returns a future; used
unawaited, a client whose creation failed would fail every call made through it (each charged twice at its worst
case, an evaluation written with no answer). Awaited, the failure crashes the launch at once, as it did under
tinker 0.33, before any call is charged, and launch.sh relaunches."""

import concurrent.futures
import json
from pathlib import Path

import httpx
import pytest
import tinker
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tinker.lib.public_interfaces.backcompat_sampling_client_future import BackcompatSamplingClientFuture

from paper_audit.rl import evaluate, fakes, logprob_probe, train
from paper_audit.rl.fakes import World, make_data


def argv(tmp: Path, data: dict, **over) -> list[str]:
    a = dict(out=tmp / "run", ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / "evals_run", prompts_per_step=4, group_size=4, max_steps=3, eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def failed_client(*args, **kw):
    """What tinker 0.39.2 returns when the sampling session could not be created: its future wrapper around a
    future that failed."""
    f = concurrent.futures.Future()
    f.set_exception(tinker.APIConnectionError(request=httpx.Request("POST", "http://stub.invalid/create")))
    return BackcompatSamplingClientFuture(AwaitableConcurrentFuture(f))


def ledger_events(tmp: Path) -> list[dict]:
    p = tmp / "ledger.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def test_the_sdk_returns_a_future_that_can_be_awaited():
    assert hasattr(BackcompatSamplingClientFuture, "__await__")


@pytest.mark.parametrize("which", ["weights", "judge"])
def test_a_failed_sampling_client_crashes_the_launch_before_any_call(tok_ren, tmp_path, monkeypatch, which):
    data = make_data(tmp_path / "data")
    w = World(tok_ren[0])
    if which == "weights":  # the client of the full save that the step-0 evaluation and step 0 sample from
        monkeypatch.setattr(fakes.FakeTraining, "create_sampling_client", failed_client)
    else:  # the judge's client, made at the start of the launch
        monkeypatch.setattr(fakes.FakeService, "create_sampling_client", failed_client)
    with pytest.raises(tinker.APIConnectionError):
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    assert w.calls == [] and ledger_events(tmp_path) == []  # nothing was sent and nothing charged
    d = tmp_path / "evals_run" / "step_000"
    assert not (d / "records.jsonl").exists() and not (d / "summary.json").exists()
    assert not (tmp_path / "run" / "steps.jsonl").exists()
    monkeypatch.undo()
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0  # the relaunch runs as usual
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 4 and s["valid_share"] == 1.0


def test_a_failed_sampling_client_in_the_standalone_evaluation_and_the_probe(tok_ren, tmp_path, monkeypatch):
    data = make_data(tmp_path / "data")
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, eval_every=1), service=w.service()) == 0
    out = tmp_path / "run"
    sampler = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()][-1]["sampler_path"]
    n_calls, n_events = len(w.calls), len(ledger_events(tmp_path))
    monkeypatch.setattr(fakes.FakeService, "create_sampling_client", failed_client)
    d = tmp_path / "big" / "step_001"
    with pytest.raises(tinker.APIConnectionError):
        evaluate.main(["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]),
                       "--out-dir", str(d), "--step", "1"], service=w.service())
    with pytest.raises(BaseException) as e:
        logprob_probe.main(["--run-dir", str(out), "--eval-dir", str(tmp_path / "evals_run" / "step_000"),
                            "--batches", "0", "--out", str(tmp_path / "probe")], service=w.service())
    assert isinstance(e.value, tinker.APIConnectionError)
    assert len(w.calls) == n_calls and len(ledger_events(tmp_path)) == n_events
    assert not (d / "records.jsonl").exists()
