import json

import pytest

from canada_rl.spend import BudgetExceeded, Spend


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def test_reserve_settle_and_limit(tmp_path):
    led = tmp_path / "spend_ledger.jsonl"
    s = Spend(led, cap=100.0, final_reserve=10.0)
    r1 = s.reserve("w", "training", 50.0)
    with pytest.raises(BudgetExceeded):
        s.reserve("w", "training", 41.0)  # 50 + 41 > 90
    assert lines(led)[-1]["event"] == "refused"
    s.settle(r1, 20.0)  # committed 20
    r2 = s.reserve("w", "training", 70.0)  # 20 + 70 = 90, at the limit: allowed
    with pytest.raises(BudgetExceeded):
        s.reserve("w", "eval", 1.0)
    r3 = s.reserve("w", "final", 10.0)  # the final category may use the reserve
    sm = s.summary()
    assert sm["committed"] == 20.0 and sm["outstanding"] == 80.0
    s.settle(r2, 0.0)
    s.settle(r3, 0.0)
    with pytest.raises(KeyError):
        s.settle(r3, 0.0)


def test_two_processes_share_the_ledger(tmp_path):
    led = tmp_path / "l.jsonl"
    a, b = Spend(led, cap=100.0, final_reserve=0.0), Spend(led, cap=100.0, final_reserve=0.0)
    ra = a.reserve("a", "x", 60.0)
    with pytest.raises(BudgetExceeded):
        b.reserve("b", "x", 50.0)
    b.settle(ra, 10.0)  # any instance can settle an open reservation
    b.reserve("b", "x", 50.0)
    assert a.summary()["outstanding"] == 50.0 and a.summary()["committed"] == 10.0


def test_worker_summary_includes_subworkers(tmp_path):
    s = Spend(tmp_path / "l.jsonl")
    s.settle(s.reserve("run1", "training", 5.0), 4.0)
    s.settle(s.reserve("run1/inloop-eval", "eval", 2.0), 1.0)
    s.settle(s.reserve("run10", "training", 9.0), 9.0)  # a different worker that shares the prefix
    s.reserve("run1", "training", 3.0)
    sm = s.summary("run1")
    assert sm["committed"] == 5.0 and sm["outstanding"] == 3.0
    assert {r["worker"] for r in s.open_reservations("run1")} == {"run1"}


def test_chunk_settles_actual_or_full(tmp_path):
    s = Spend(tmp_path / "l.jsonl")
    with s.chunk("w", "screening", 5.0) as c:
        c.add(1.25)
        c.add(0.5)
    with pytest.raises(RuntimeError):
        with s.chunk("w", "screening", 3.0) as c:
            c.add(1.0)
            raise RuntimeError("boom")
    settles = [e for e in lines(tmp_path / "l.jsonl") if e["event"] == "settle"]
    assert [e["actual_usd"] for e in settles] == [1.75, 3.0]
    assert s.summary()["outstanding"] == 0.0


def test_rejects_bad_amounts(tmp_path):
    s = Spend(tmp_path / "l.jsonl")
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            s.reserve("w", "x", bad)


def test_worker_limit_covers_extensions_and_subworkers(tmp_path):
    from canada_rl.spend import RunLimitExceeded
    s = Spend(tmp_path / "l.jsonl", cap=1000.0, final_reserve=0.0)
    s.set_worker_limit("run", 100.0)
    chunk = s.open_chunk("run", "training", 60.0)
    chunk.extend(20.0, note="entity judge")
    with pytest.raises(RunLimitExceeded):
        chunk.extend(21.0, note="entity judge")  # 60 + 20 + 21 > 100
    with pytest.raises(RunLimitExceeded):
        s.open_chunk("run/inloop-eval", "eval", 21.0)  # a sub-worker counts toward the run's limit
    s.reserve("runner", "x", 500.0)  # another worker whose name merely starts with "run": not limited
    refused = [l for l in lines(tmp_path / "l.jsonl") if l["event"] == "refused"]
    assert len(refused) == 2 and refused[0]["limited_worker"] == "run" and refused[0]["worker_limit"] == 100.0
    chunk.close(5.0)  # committed 5, nothing outstanding
    s.open_chunk("run/inloop-eval", "eval", 95.0)
    assert issubclass(RunLimitExceeded, BudgetExceeded)


# ---------------------------------------------------------------------------------------------------------------
# Running totals == a brute-force recomputation from the ledger file


def brute_force(path, prefixes):
    """From the ledger lines alone: per prefix (None = all) the committed sum (newest reconcile of each settled
    reservation, by the reservation's worker), the outstanding sum (open reservations) and committed per category,
    as exact sums (math.fsum) and as the naive float sums the old implementation computed."""
    import math
    reserves, opened, settled = {}, {}, {}
    for e in lines(path):
        if e["event"] == "reserve":
            reserves[e["id"]] = opened[e["id"]] = e
        elif e["event"] == "settle":
            opened.pop(e["id"], None)
            settled[e["id"]] = e
        elif e["event"] == "reconcile" and e["id"] in settled:
            settled[e["id"]] = dict(settled[e["id"]], actual_usd=e["actual_usd"])
    out = {}
    for p in prefixes:
        m = lambda w: p is None or w == p or w.startswith(p + "/")  # noqa: E731
        com = [s["actual_usd"] for i, s in settled.items() if m(reserves[i]["worker"])]
        ost = [r["usd"] for r in opened.values() if m(r["worker"])]
        cats = {}
        for i, s in settled.items():
            if m(reserves[i]["worker"]):
                cats.setdefault(s["category"], []).append(s["actual_usd"])
        out[p] = dict(exact=(math.fsum(com), math.fsum(ost)), naive=(sum(com), sum(ost)),
                      by_cat={c: round(math.fsum(v), 4) for c, v in sorted(cats.items())})
    return out


def check_totals(spend, path, prefixes):
    want = brute_force(path, prefixes)
    for p in prefixes:
        with spend._locked():  # as reserve() reads them: after the ledger's newest lines are applied
            got = spend._totals(p)
        assert got == want[p]["exact"], p  # the exact sums, rounded once
        assert got == pytest.approx(want[p]["naive"], abs=1e-9), p  # the old naive float sums
        sm = spend.summary(p)
        assert (sm["committed"], sm["outstanding"]) == (round(got[0], 4), round(got[1], 4))
        assert sm["committed_by_category"] == want[p]["by_cat"], p


def test_running_totals_match_a_recomputation(tmp_path):
    import random
    led = tmp_path / "spend_ledger.jsonl"
    a, b = Spend(led), Spend(led)  # two processes appending to one ledger
    rng = random.Random(7)
    workers = ["run", "run/inloop-eval", "run/inloop-eval/x", "runner", "ladder-base", "itemgen/gen-F1", "itemgen"]
    cats = ["training", "eval", "grader", "generation"]
    opened, settled = [], []
    for k in range(600):
        s = a if rng.random() < 0.5 else b
        u = rng.random()
        if u < 0.45 or not opened:
            opened.append(s.reserve(rng.choice(workers), rng.choice(cats), round(rng.uniform(0, 30), 6)))
        elif u < 0.85:
            rid = opened.pop(rng.randrange(len(opened)))
            s.settle(rid, rng.choice([0.0, round(rng.uniform(0, 30), 6), 0.1, 0.2, 0.3]))
            settled.append(rid)
        elif settled:
            s.reconcile(rng.choice(settled), round(rng.uniform(0, 5), 6), note="test", evidence={"k": k})
        if k % 97 == 0:
            check_totals(rng.choice([a, b]), led, [None, "run", "itemgen", "ladder-base", "run/inloop-eval", "ru"])
    assert opened and settled
    prefixes = [None, "run", "run/inloop-eval", "run/inloop-eval/x", "runner", "itemgen", "itemgen/gen-F1",
                "ladder-base", "nobody", "ru"]
    for s in (a, b, Spend(led)):  # both writers, and a fresh reader of the whole ledger
        check_totals(s, led, prefixes)
    # an open reservation that is settled at 0 leaves exactly 0 outstanding (no float residue)
    for rid in list(opened):
        a.settle(rid, 0.0)
    assert a.summary()["outstanding"] == 0.0 and str(a.summary()["outstanding"]) == "0.0" and a._totals()[1] == 0.0


def test_worker_limit_uses_the_running_totals(tmp_path):
    s = Spend(tmp_path / "l.jsonl")
    s.set_worker_limit("run", 1.0)
    rids = [s.reserve("run/inloop-eval", "eval", 0.1) for _ in range(3)]
    s.settle(rids[0], 0.1)
    s.reconcile(rids[0], 0.3, note="n", evidence={"x": 1})
    with s._locked():
        assert s._totals("run") == (0.3, 0.2)
    s.reserve("run", "training", 0.5)  # 0.3 + 0.2 + 0.5 = 1.0: at the limit, allowed
    with pytest.raises(BudgetExceeded):
        s.reserve("run/x", "training", 0.000001)
    s.reserve("other", "training", 5.0)  # another worker is not limited


def test_running_totals_on_a_copy_of_the_real_ledger(tmp_path):
    import shutil
    from pathlib import Path
    real = Path("/home/johannes/git/sandbox/.work/motivated_reasoning/2026-10-21-canada-rl/spend_ledger.jsonl")
    if not real.exists():
        pytest.skip("the run's ledger is not on this machine")
    led = tmp_path / "spend_ledger.jsonl"
    shutil.copyfile(real, led)  # read only: the copy is never written either
    data = led.read_bytes()
    led.write_bytes(data[:data.rfind(b"\n") + 1])  # whole lines only (a write may be in progress)
    s = Spend(led)
    workers = sorted({e["worker"] for e in lines(led) if e["event"] == "reserve"})
    tops = sorted({w.split("/")[0] for w in workers})
    check_totals(s, led, [None, *tops, *workers])


def test_budget_options(tmp_path):
    import argparse
    from canada_rl.spend import CAP_USD, FINAL_RESERVE_USD, add_budget_args, spend_from_args
    ap = argparse.ArgumentParser()
    add_budget_args(ap)
    a = ap.parse_args([])
    assert (a.budget_cap_usd, a.final_reserve_usd) == (CAP_USD, FINAL_RESERVE_USD) == (10_000.0, 600.0)
    s = spend_from_args(tmp_path / "l.jsonl", ap.parse_args(["--budget-cap-usd", "100", "--final-reserve-usd", "10"]))
    assert (s.cap, s.final_reserve) == (100.0, 10.0)
    with pytest.raises(BudgetExceeded):
        s.reserve("w", "eval", 91.0)
    s.reserve("w", "final", 100.0)
    for cap, reserve in ((10.0, 11.0), (10.0, -1.0), (float("inf"), 1.0)):
        with pytest.raises(ValueError, match="final_reserve"):
            Spend(tmp_path / "x.jsonl", cap=cap, final_reserve=reserve)


def test_worker_limit_shared_with_earlier_workers(tmp_path):
    """A continuation under a new worker name counts the spend of the runs it continues toward its limit."""
    from canada_rl.spend import RunLimitExceeded
    s = Spend(tmp_path / "l.jsonl", cap=10_000.0)
    s.settle(s.reserve("run-a", "training", 50.0), 40.0)
    s.settle(s.reserve("run-a/inloop-eval", "eval", 30.0), 20.0)
    s.reserve("run-a", "training", 15.0)  # still open: outstanding counts too
    s.settle(s.reserve("other", "training", 500.0), 500.0)  # an unrelated worker does not count
    s.set_worker_limit("run-b", 100.0, also=["run-a", "run-b"])
    assert s.limit_shared_with == {"run-b": ("run-a",)}
    s.reserve("run-b", "training", 25.0)  # 40 + 20 + 15 + 25 = 100
    with pytest.raises(RunLimitExceeded, match=r"with run-a\) above its limit 100.00"):
        s.reserve("run-b/inloop-eval", "eval", 0.01)
    assert lines(tmp_path / "l.jsonl")[-1]["limit_shared_with"] == ["run-a"]
    fresh = Spend(tmp_path / "l.jsonl", cap=10_000.0)  # without the shared workers: a limit of its own
    fresh.set_worker_limit("run-b", 100.0)
    fresh.reserve("run-b", "training", 75.0)


def test_request_log_names_the_requests_without_an_outcome(tmp_path):
    from canada_rl.spend import RequestLog, RequestsStopped
    log = RequestLog(tmp_path / "sub" / "requests.jsonl")
    log.sent("call", "a", 0.2)
    log.done("a", 0.01)  # returned: its cost
    log.sent("call", "b", 0.2)
    log.done("b", 0.0)  # a failed attempt that cost nothing
    log.sent("call", "b", 0.25)  # its retry: still out
    log.sent("sample", "r1", 0.05)
    log.done("r1")  # an outcome recorded elsewhere, no cost given here
    log.sent("sample", "r2", 0.06)
    recorded, unresolved = RequestLog.read(log.path)
    assert recorded == pytest.approx(0.01)
    assert [(x["kind"], x["key"], x["usd"]) for x in unresolved] == [("call", "b", 0.25), ("sample", "r2", 0.06)]
    log.stop()
    with pytest.raises(RequestsStopped):
        log.sent("call", "c", 0.2)
    assert len(RequestLog.read(log.path)[1]) == 2  # the refused request is not in the log
    log.done("r2")  # outcomes can still be recorded
    log.close()
    with open(log.path, "a") as f:
        f.write('{"event": "sent", "kind": "call", "key": "z", "u')  # a line cut off by the process's death
    assert [x["key"] for x in RequestLog.read(log.path)[1]] == ["b"]
    assert Spend(tmp_path / "l.jsonl").open_chunk("w", "x", 1.0).requests is None  # a chunk has none by default
