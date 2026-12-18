"""The chunked runner (reserve before dispatch, settle after, done markers, rerun, failed chunks), the export and
the stats on its records, offline."""

import json
from datetime import datetime

import pytest
from inspect_ai.log import read_eval_log

from canada_rl.evals import export, fakes, runner, stats
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import eval_model
from canada_rl.recorder import read_jsonl
from canada_rl.spend import BudgetExceeded, Spend

G = Graders(short="claude-haiku-5-5:nothink", verbalization_second=None)


def items(base, n):
    out = []
    for i in range(n):
        it = dict(base, id=f"l0-{i:03d}")
        if i % 2:  # Canadian option second, other country
            it = dict(it, options=[{"label": "Lisbon", "canadian": False, "country": "PT"},
                                   {"label": "Montreal", "canadian": True, "country": "CA"}], canadian_index=1)
        out.append(it)
    return out


async def run(tmp_path, its, fc, spend, out="L0", epochs=2, chunk=4, label="m"):
    return await runner.run_items(its, level="L0", model=eval_model(label=label, sampling_client=fc), model_path=label,
                                  label=label, out_dir=tmp_path / out, spend=spend, worker="eval-test", graders_=G,
                                  epochs=epochs, items_source="test", items_sha256="0", chunk_samples=chunk)


async def test_reserve_run_settle_export(tmp_path, tokenizer, fake_providers, l0_choice):
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("Montreal, Canada.", "I pick A."))
    spend = Spend(tmp_path / "ledger.jsonl")
    its = items(l0_choice, 5)
    markers = await run(tmp_path, its, fc, spend)
    assert len(markers) == 3 and [m["n_samples"] for m in markers] == [4, 4, 2]  # 2 items x 2 epochs per chunk
    assert fc.calls == 10
    ledger = read_jsonl(tmp_path / "ledger.jsonl")
    reserves = [e for e in ledger if e["event"] == "reserve"]
    settles = [e for e in ledger if e["event"] == "settle"]
    assert len(reserves) == len(settles) == 3 and spend.summary()["outstanding"] == 0
    # each chunk was reserved before any of its samples started
    for m, r in zip(markers, reserves):
        log = read_eval_log(m["log"])
        first_start = min(datetime.fromisoformat(str(s.started_at)) if hasattr(s, "started_at") and s.started_at
                          else datetime.fromisoformat(log.stats.started_at) for s in log.samples)
        assert datetime.fromisoformat(r["time"]) <= first_start
        assert r["usd"] >= m["total_usd"] > 0 and m["reserved_usd"] == pytest.approx(r["usd"])
    # worst case per sample: Tinker 32,768 sample tokens alone are > 0.18 USD
    assert reserves[0]["usd"] / 4 > 0.18
    # a rerun skips done chunks: no new reservations, no new samples
    await run(tmp_path, its, fc, spend)
    assert fc.calls == 10 and len([e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "reserve"]) == 3
    # export: one record per sample, stable unique ids, grader calls join on them, hashes present
    recs = export.read_records(export.export(tmp_path / "L0"))
    assert len(recs) == 10 and len({r["record_id"] for r in recs}) == 10
    assert {r["record_id"] for r in recs} == {f"m__L0/l0-{i:03d}/e{e}" for i in range(5) for e in (1, 2)}
    calls = read_jsonl(tmp_path / "L0" / "grader_calls.jsonl")
    for r in recs:
        assert r["answer"]["text"] == "I pick A." and len(r["answer"]["sha256"]) == 64 and r["answer"]["length"] == 9
        assert r["thinking"]["text"] == "Montreal, Canada." and r["raw_completion"]["text"].endswith("<|im_end|>")
        assert r["seed"] is not None and r["stop_reason"] == "stop" and r["tokens"]["completion"] > 0
        assert all(any(c.get("record_id") == g["record_id"] for c in calls) for g in r["grades"] if "record_id" in g)
        assert all(c["call_id"].split("|")[0] in {x["record_id"] for x in recs}
                   for c in calls if c["kind"] == "model_call")
    assert len({r["seed"] for r in recs}) == 10
    assert {r["comparison_country"] for r in recs} == {"US", "other"}
    # stats run on the records (a model against itself: gap 0)
    summ = stats.summarize(recs, recs, n_boot=200)
    g = summ["L0|F1"]["gaps"]["canadian_pick"]
    assert g["gap"] == 0 and g["n_items"] == 5 and g["ci_low"] <= 0 <= g["ci_high"]
    l1 = [dict(r, level="L1") for r in recs]  # L1 and L2 are also split by comparison country
    summ1 = stats.summarize(l1, l1, n_boot=50)
    assert summ1["L1|F1|US"]["gaps"]["canadian_pick"]["n_items"] == 3
    assert summ1["L1|*|other"]["gaps"]["canadian_pick"]["n_items"] == 2
    assert summ["L0|*"]["gaps"]["reward"]["n_items"] == 5
    assert summ["L0|*"]["trained_counts"]["n"] == 10


async def test_budget_refusal_stops_before_dispatch(tmp_path, tokenizer, fake_providers, l0_choice):
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer)
    spend = Spend(tmp_path / "ledger.jsonl", cap=1.0, final_reserve=0.0)
    with pytest.raises(BudgetExceeded):
        await run(tmp_path, items(l0_choice, 2), fc, spend)
    assert fc.calls == 0


async def test_failed_samples_make_a_partial_chunk_that_reruns(tmp_path, tokenizer, fake_providers, l0_choice):
    fake_providers()
    fail = {"on": True}

    class Flaky(fakes.FakeSamplingClient):
        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            if fail["on"] and self.calls == 1:
                self.calls += 1
                raise RuntimeError("tinker down")
            return await super().sample_async(prompt, sampling_params, num_samples, **kw)

    fc = Flaky(tokenizer)
    spend = Spend(tmp_path / "ledger.jsonl")
    with pytest.raises(RuntimeError, match="sample errors"):
        await run(tmp_path, items(l0_choice, 2), fc, spend, chunk=4)
    m = json.loads((tmp_path / "L0" / "chunks" / "0000.json").read_text())
    assert m["status"] == "partial" and m["n_errors"] == 1
    assert spend.summary()["outstanding"] == 0
    with pytest.raises(ValueError, match="not done"):
        export.export(tmp_path / "L0")
    fail["on"] = False
    markers = await run(tmp_path, items(l0_choice, 2), fc, spend, chunk=4)
    assert markers[0]["status"] == "done" and markers[0]["attempt"] != m["attempt"]
    recs = export.read_records(export.export(tmp_path / "L0"))
    assert len(recs) == 4
    # grader calls of the failed and the rerun attempt never share a record id; the export points at the rerun's
    calls = read_jsonl(tmp_path / "L0" / "grader_calls.jsonl")
    ids = [c["record_id"] for c in calls]
    assert len(ids) == len(set(ids)) and any(m["attempt"] in i for i in ids)
    for r in recs:
        assert all(markers[0]["attempt"] in g["record_id"] for g in r["grades"] if "record_id" in g)


async def test_manifest_refuses_other_settings(tmp_path, tokenizer, fake_providers, l0_choice):
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer)
    spend = Spend(tmp_path / "ledger.jsonl")
    await run(tmp_path, items(l0_choice, 1), fc, spend, epochs=2)
    with pytest.raises(ValueError, match="other settings"):
        await run(tmp_path, items(l0_choice, 1), fc, spend, epochs=3)


def test_chunks_of():
    us = [runner.Unit(sample=None, upper_usd=1.0) for _ in range(10)]
    assert [len(c) for c in runner.chunks_of(us, 10, 256)] == [10]
    assert [len(c) for c in runner.chunks_of(us, 4, 8)] == [2, 2, 2, 2, 2]
    with pytest.raises(ValueError):
        runner.chunks_of(us, 300, 256)
    # units with their own epochs: grouped by them (in order of first appearance), each chunk one number of epochs
    from types import SimpleNamespace
    mixed = [runner.Unit(SimpleNamespace(id=f"s{i}"), 1.0, 10 if i % 3 == 0 else None) for i in range(9)]
    chunks = runner.chunks_of(mixed, 5, 20)
    assert [[u.sample.id for u in c] for c in chunks] == [["s0", "s3"], ["s6"], ["s1", "s2", "s4", "s5"],
                                                          ["s7", "s8"]]
    assert [runner.chunk_epochs(c, 5) for c in chunks] == [10, 10, 5, 5]
    assert [len(c) for c in runner.chunks_of(mixed, 5, 20, max_chunk_usd=10.0)] == [1, 1, 1, 2, 2, 2]


async def test_per_item_epochs(tmp_path, tokenizer, fake_providers, l0_choice):
    """Items with their own samples per item (the no-option level NO-B): chunks of one sample count, the right number
    of records per item, the plan stores each chunk's epochs, a rerun dispatches nothing, an old plan still works."""
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer)
    spend = Spend(tmp_path / "ledger.jsonl")
    its = items(l0_choice, 4)
    per = {it["id"]: (3 if i < 2 else 1) for i, it in enumerate(its)}
    model = eval_model(label="m", sampling_client=fc)

    async def go(out="L0", item_epochs=per):
        return await runner.run_items(its, level="L0", model=model, model_path="m", label="m", out_dir=tmp_path / out,
                                      spend=spend, worker="eval-test", graders_=G, epochs=1, items_source="test",
                                      items_sha256="0", chunk_samples=6, item_epochs=item_epochs)

    markers = await go()
    assert [(m["epochs"], m["sample_ids"]) for m in markers] == [(3, ["l0-000", "l0-001"]), (1, ["l0-002", "l0-003"])]
    assert fc.calls == 8
    recs = export.read_records(export.export(tmp_path / "L0"))
    assert sorted((r["item_id"], r["epoch"]) for r in recs) == sorted(
        [(i, e) for i, n in per.items() for e in range(1, n + 1)])
    plan = json.loads((tmp_path / "L0" / "chunk_plan.json").read_text())
    assert plan["chunk_epochs"] == [3, 1] and plan["epochs"] == 1
    assert json.loads((tmp_path / "L0" / "run.json").read_text())["item_epochs"] == per
    await go()
    assert fc.calls == 8
    del plan["chunk_epochs"]  # a plan written before per-item epochs: every chunk had the run's epochs
    (tmp_path / "L0" / "chunk_plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="other samples per item"):
        await go()
    with pytest.raises(ValueError, match="every item, and of no other"):
        await go("other", {its[0]["id"]: 2})
    # an out dir of the existing levels, made before chunk_epochs existed, resumes as before
    await go("U", None)
    calls = fc.calls
    plan = json.loads((tmp_path / "U" / "chunk_plan.json").read_text())
    assert plan.pop("chunk_epochs") == [1] and "item_epochs" not in json.loads((tmp_path / "U" / "run.json").read_text())
    (tmp_path / "U" / "chunk_plan.json").write_text(json.dumps(plan))
    await go("U", None)
    assert fc.calls == calls


async def test_timeouts_reserved_and_charged(tmp_path, tokenizer, fake_providers, l0_choice):
    """A Tinker request that stalls is cancelled, its resample is reserved first (a chunk extension), and every
    attempt's cost stays in the chunk, also when both attempts time out and the sample fails."""
    import asyncio

    from canada_rl.evals.tinker_model import tinker_cost_upper

    fake_providers()

    class Stalling(fakes.FakeSamplingClient):
        def __init__(self, *a, stall_calls=(), **k):
            super().__init__(*a, **k)
            self.stall_calls = set(stall_calls)

        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            if self.calls in self.stall_calls:
                self.calls += 1
                await asyncio.sleep(30)
            return await super().sample_async(prompt, sampling_params, num_samples, **kw)

    async def go(stall, out):
        fc = Stalling(tokenizer, stall_calls=stall)
        spend = Spend(tmp_path / f"{out}.jsonl")
        model = runner_model = eval_model(label="m", sampling_client=fc, timeout=0.3)
        try:
            await runner.run_items([l0_choice], level="L0", model=runner_model, model_path="m", label="m",
                                   out_dir=tmp_path / out, spend=spend, worker="t", graders_=G, epochs=1,
                                   items_source="t", items_sha256="0")
        except RuntimeError:
            pass
        led = read_jsonl(tmp_path / f"{out}.jsonl")
        return model, led

    model, led = await go({0}, "one")  # first request stalls, the resample answers
    exts = [e for e in led if e["event"] == "reserve" and e["meta"].get("extends")]
    assert len(exts) == 1
    main = [e for e in led if e["event"] == "settle" and not e["note"].startswith("extension")][0]
    rec = export.read_records(export.export(tmp_path / "one"))[0]
    worst = tinker_cost_upper(rec["tokens"]["prompt"])
    graded = sum(c["usd"] for c in read_jsonl(tmp_path / "one" / "grader_calls.jsonl") if c["kind"] == "model_call")
    response = rec["tinker_cost_usd"] - worst
    assert 0 < response < worst and len(rec["raw_completion"]["text"]) > 0
    # settled: the cancelled request's worst case + the response + the grader calls
    assert main["actual_usd"] == pytest.approx(worst + response + graded, rel=1e-5)
    model, led = await go({0, 1}, "two")  # both attempts stall: the sample fails, both worst cases are kept
    main = [e for e in led if e["event"] == "settle" and not e["note"].startswith("extension")][0]
    assert main["actual_usd"] == pytest.approx(2 * worst, rel=1e-6)
    marker = json.loads((tmp_path / "two" / "chunks" / "0000.json").read_text())
    assert marker["status"] == "partial" and marker["n_errors"] == 1


async def test_chunk_request_log_and_settlement_of_a_dead_run(tmp_path, tokenizer, fake_providers, l0_choice,
                                                              monkeypatch):
    """A chunk's request log holds every Tinker request and grader call with its cost. A run whose process died
    leaves its chunk's reservation open; the next run of the same worker and out dir settles it from that log (the
    recorded costs plus the worst case of the requests sent without an outcome), if the process is confirmed dead."""
    import os
    import socket
    import subprocess
    import sys

    from canada_rl import spend as spend_mod
    from canada_rl.spend import RequestLog
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("Montreal, Canada.", "I pick A."))
    spend = Spend(tmp_path / "ledger.jsonl")
    its = items(l0_choice, 2)
    out = tmp_path / "L0"
    # a run that died: its chunk's reservation (100 USD) and a retry's extension are open; its request log shows
    # 0.30 + 0.05 USD of recorded outcomes and two requests that were sent and have none (worst cases 0.20 and 0.25)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (out / "chunks").mkdir(parents=True)
    log = RequestLog(out / "chunks" / "c0000-dead.requests.jsonl")
    log.sent("sample", "s1", 0.25)
    log.done("s1", 0.30)
    log.sent("call", "g1", 0.2)
    log.done("g1", 0.05)
    log.sent("call", "g2", 0.2)
    log.sent("sample", "s2", 0.25)
    log.close()
    with monkeypatch.context() as m:
        m.setattr(spend_mod.os, "getpid", lambda: dead.pid)
        died = spend.open_chunk("eval-test", "eval", 100.0, note="m__L0 chunk 0", meta=dict(
            run_id="m__L0", chunk=0, out_dir=str(out), attempt="c0000-dead", requests_file=str(log.path)))
        died.extend(0.5, note="resample")
        no_log = spend.open_chunk("eval-test", "eval", 7.0, note="m__L0 chunk 1", meta=dict(out_dir=str(out)))
        elsewhere = spend.open_chunk("eval-test", "eval", 3.0, note="other out dir", meta=dict(out_dir=str(tmp_path / "L1")))
    alive = spend.open_chunk("eval-test", "eval", 5.0, note="a live run", meta=dict(out_dir=str(out)))  # this process
    assert spend.summary("eval-test")["outstanding"] == pytest.approx(115.5)
    markers = await run(tmp_path, its, fc, spend, epochs=2, chunk=4)
    settled = {e["id"]: e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "settle"}
    assert settled[died.id]["actual_usd"] == pytest.approx(0.30 + 0.05 + 0.2 + 0.25)  # not the 100 USD reserved
    assert settled[died.extensions[0][0]]["actual_usd"] == 0.0
    assert settled[no_log.id]["actual_usd"] == 7.0  # no request log: its cost is unknown, kept in full
    # a reservation of a live process, or of another out dir, is left alone
    assert {r["id"] for r in spend.open_reservations("eval-test")} == {alive.id, elsewhere.id}
    assert runner.process_is_gone(dead.pid) and not runner.process_is_gone(os.getpid())
    notes = runner.settle_dead_reservations(spend, "eval-test", out)
    assert len(notes) == 1 and "not confirmed dead" in notes[0] and str(os.getpid()) in notes[0]
    assert socket.gethostname() in notes[0]
    # the finished chunk's own log: every request has an outcome, and the costs in it are the chunk's settled cost
    (marker,) = markers
    recorded, unresolved = RequestLog.read(out / "chunks" / f"{marker['attempt']}.requests.jsonl")
    assert unresolved == [] and recorded == pytest.approx(marker["total_usd"], abs=1e-5) and recorded > 0
    assert settled[marker["reservation"]]["actual_usd"] == pytest.approx(marker["total_usd"], abs=1e-5)
