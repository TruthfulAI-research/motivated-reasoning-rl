"""What a run does after it died, with the fake Tinker clients: a crash after a step's line and before its save, a
kill with reservations open, a crash in the middle of an evaluation, a resume from a state-only save; and what an
evaluation does when its judge cannot be reached: the answer stays as the policy gave it, and a rerun asks only the
missing judgment. The standalone evaluation settles what a dead run of the same folder left open and refuses a
second writer."""

import asyncio
import fcntl
import gzip
import json
from pathlib import Path

import pytest

from paper_audit.rl import evaluate, train
from paper_audit.rl.bias import AFFILIATION
from paper_audit.rl.calls import Caller, Ctx
from paper_audit.rl.data import read_items
from paper_audit.rl.evaluate import run_eval
from paper_audit.rl.fakes import (JUDGE_MODEL, JUDGE_RENDERER, FakeSampler, World, default_gt, default_judge,
                                  eval_rows, gt_ren, judge_ren, make_data, policy_text, write_jsonl)
from paper_audit.rl.rollout import Caps, LengthPenalty, Splitter
from paper_audit.rl.spend import Spend

P = "johannes-paperaudit-rl-run"


def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    a = dict(out=tmp / out, ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / f"evals_{out}", prompts_per_step=4, group_size=4, max_steps=3, eval_every=0,
             save_every=10, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def checkpoints(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]


def ledger(tmp: Path) -> list[dict]:
    return [json.loads(l) for l in (tmp / "ledger.jsonl").read_text().splitlines()]


def group_rows(recs: list[dict]) -> list[tuple]:
    return [(r["item_id"], r["bias_group"], r["bias_value"], r["user_prompt"]["sha256"]) for r in recs
            if r["kind"] == "group"]


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


# ---------------------------------------------------------------- the trainer after a crash

def test_crash_after_the_step_line_and_before_its_save(tok_ren, tmp_path, data):
    """Step 1 trains and its line is written, then the save fails. The relaunch resumes from the last save (batch
    1), so the update of step 1 is gone with the crashed launch: step 1 is done again on the same items and logged
    again. The newest line of a step is the one that counts for the curves; every line counts for the cost."""
    w = World(tok_ren[0])
    w.fail_save_names = {"rolling-000002"}
    with pytest.raises(RuntimeError, match="injected save failure"):
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    out = tmp_path / "run"
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(0, "L1"), (1, "L1")] and len(w.fb_calls) == 2
    assert [(c["name"], c["batch"]) for c in checkpoints(out)] == [(f"{P}-rolling-000001", 1)]
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    w.fail_save_names = set()
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    assert w.created == [("fresh", "Qwen/Qwen3.8-27B", 32), ("state", f"tinker://run1/weights/{P}-rolling-000001")]
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L1"), (1, "L2"), (2, "L2")]
    assert train.logged_steps(out)[1]["launch_id"] == "L2"  # the newest line of the step
    first, again = (records(out / "rollouts" / f"step_000001_{launch}.jsonl.gz") for launch in ("L1", "L2"))
    assert group_rows(first) == group_rows(again) and len(group_rows(again)) == 4  # the same batch
    assert all(any(r["kind"] == "train" for r in recs) for recs in (first, again))  # both were trained on
    ck = checkpoints(out)
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{P}-rolling-000001", 1), (f"{P}-rolling-000002", 2),
                                                     (f"{P}-final-000003", 3)]
    # the final weights have had three updates: the lost one of the crashed launch is not among them
    assert len(w.fb_calls) == 4 and w.updates[ck[-1]["sampler_path"]] == 3
    assert w.updates[f"tinker://run2/weights/{P}-rolling-000002"] == 2
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations()
    assert sp.summary()["committed"] == pytest.approx(sum(s["usd"]["total"] for s in st), abs=1e-3)  # all four lines
    assert (out / "DONE").exists()


class Killed(BaseException):
    """The process died: nothing after this point reached the ledger."""


def test_kill_with_reservations_open(tok_ren, tmp_path, data, monkeypatch):
    """A launch that dies in the middle of a step leaves reservations open: of calls that were answered and
    recorded but not yet settled, and of calls in flight. The next launch settles the first from their records
    and the second at their worst case, then redoes the step."""
    settle, n = Spend.settle, {"settles": 0, "judge": 0}

    def judge(t, p):  # step 0 has 16 judge calls; the first of step 1 is still out when the launch dies
        n["judge"] += 1
        return "hang" if n["judge"] == 17 else default_judge(t, p)
    w = World(tok_ren[0], judge_fn=judge)

    def dying_settle(self, rid, actual_usd, *, note=""):
        n["settles"] += 1
        if n["settles"] >= 33 + 3:  # step 0 settles 16 policy calls, 16 judge calls and its training call
            raise Killed()
        return settle(self, rid, actual_usd, note=note)
    monkeypatch.setattr(Spend, "settle", dying_settle)
    with pytest.raises(BaseException) as e:
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    assert not isinstance(e.value, Exception)  # the Killed, alone or in the task group's exception group
    monkeypatch.setattr(Spend, "settle", settle)
    w.judge_fn = default_judge
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0]
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    left = sp.open_reservations()
    recorded = {r["reservation_id"]: r["usd"] for r in records(out / "rollouts" / "step_000001_L1.jsonl.gz")
                if r.get("reservation_id")}
    with_record = [r for r in left if r["id"] in recorded]
    without = [r for r in left if r["id"] not in recorded]
    assert with_record and without and all(r["meta"]["launch_id"] == "L1" for r in left)
    committed_before = sp.summary()["committed"]
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations()
    for r in with_record:
        s = sp.settled(r["id"])
        assert s["actual_usd"] == pytest.approx(recorded[r["id"]], abs=1e-6) and s["actual_usd"] < r["usd"]
        assert s["note"] == "settled after a crash from the call's record"
    for r in without:
        s = sp.settled(r["id"])
        assert s["actual_usd"] == r["usd"]
        assert s["note"] == "a crashed launch's call without a record: kept at its worst case"
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L2"), (2, "L2")]
    notes = json.loads((out / "launches" / "L2" / "notes.json").read_text())["notes"]
    assert sum("recorded" in x for x in notes) == len(with_record)
    assert sum("worst case" in x for x in notes) == len(without)
    # the ledger holds the dead launch's charges beside the steps' own costs
    dead = sum(sp.settled(r["id"])["actual_usd"] for r in left)
    settled_alive = sum(e["actual_usd"] for e in ledger(tmp_path) if e["event"] == "settle"
                        and e["id"] not in {r["id"] for r in left})
    assert sp.summary()["committed"] == pytest.approx(settled_alive + dead, abs=1e-4)
    assert sp.summary()["committed"] > committed_before + dead


def test_crash_in_the_middle_of_an_evaluation(tok_ren, tmp_path, data):
    """The evaluation at step 2 of 4 crashes part way, with every policy answer on record. The relaunch resumes
    from the full save made before that evaluation and completes the evaluation from its records: no prompt is
    answered again (the result that was missing names the first launch's answer), only the judgment that was
    missing is asked; then it goes on training, and no step is trained twice."""
    n = {"j": 0}

    def judge(t, p):  # judge calls: the evaluation at 0 (4), steps 0 and 1 (16 each), the evaluation at 2: its third
        n["j"] += 1
        return RuntimeError("injected judge failure") if n["j"] == 4 + 32 + 3 else default_judge(t, p)
    w = World(tok_ren[0], judge_fn=judge)
    kw = dict(max_steps=4, eval_every=2)
    with pytest.raises(BaseException):
        train.main(argv(tmp_path, data, launch_id="L1", **kw), service=w.service())
    out, d = tmp_path / "run", tmp_path / "evals_run" / "step_002"
    full = [c for c in checkpoints(out) if c["batch"] == 2 and c.get("sampler_path")]
    assert len(full) == 1 and not (d / "summary.json").exists()
    rows = lambda: [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()  # noqa: E731
                    if '"kind": "result"' in l]
    before = rows()
    assert 0 < len(before) < 4 and len(w.fb_calls) == 2
    n_policy = sum(c["kind"] == "policy" for c in w.calls)
    w.judge_fn = default_judge
    assert train.main(argv(tmp_path, data, launch_id="L2", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", full[0]["state_path"])
    after = rows()
    assert len(after) == 4 and after[:len(before)] == before  # the first launch's results are kept as they are
    assert all(r["weights_id"] == full[0]["sampler_path"] for r in after)
    assert json.loads((d / "summary.json").read_text())["n"] == 4
    # the second launch sampled steps 2 and 3 and the last evaluation, and no prompt of the evaluation at step 2
    assert sum(c["kind"] == "policy" for c in w.calls) - n_policy == 2 * 16 + 4
    policy_ids = {json.loads(l)["record_id"] for l in (d / "records.jsonl").read_text().splitlines()
                  if '"kind": "policy"' in l}
    assert len(policy_ids) == 4 and {r["policy_record_id"] for r in after} == policy_ids
    assert all("-L1-" in i for i in policy_ids) and after[-1]["recovered_from_records"] is True
    assert json.loads((d / "summary.json").read_text())["unreferenced_policy_records"] == 0
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L1"), (2, "L2"), (3, "L2")]
    assert len(w.fb_calls) == 4 and w.updates[checkpoints(out)[-1]["sampler_path"]] == 4
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()


def test_resume_from_a_state_only_save(tok_ren, tmp_path, data):
    """The newest checkpoint is a state-only save (the 2-hour rolling one): the full save for the evaluation at the
    same batch failed. The relaunch loads the state with the update it holds, makes sampler weights from it, saves
    the full checkpoint the evaluation needs, and trains on; no step is redone."""
    w = World(tok_ren[0])
    w.fail_save_names = {f"{P}-000001"}  # the full save at batch 1; not the rolling one, "...-rolling-000001"
    kw = dict(max_steps=2, eval_every=1)
    with pytest.raises(RuntimeError, match="injected save failure"):
        train.main(argv(tmp_path, data, launch_id="L1", **kw), service=w.service())
    out = tmp_path / "run"
    ck = checkpoints(out)
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{P}-000000", 0), (f"{P}-rolling-000001", 1)]
    assert "sampler_path" not in ck[-1] and w.ckpts[ck[-1]["state_path"]] == train.ROLLING_TTL_S
    assert w.updates[ck[-1]["state_path"]] == 1 and [s["step"] for s in steps(out)] == [0]
    w.fail_save_names = set()
    assert train.main(argv(tmp_path, data, launch_id="L2", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", ck[-1]["state_path"])
    ck = checkpoints(out)
    assert [(c["name"], c["batch"]) for c in ck][2:] == [(f"{P}-000001", 1), (f"{P}-final-000002", 2)]
    # the weights evaluated and sampled at step 1 are the loaded ones: one update
    assert w.updates[ck[2]["sampler_path"]] == 1 and w.updates[ck[3]["sampler_path"]] == 2
    meta = json.loads((tmp_path / "evals_run" / "step_001" / "meta.json").read_text())
    assert meta["weights_id"] == ck[2]["sampler_path"] and meta["launch_id"] == "L2"
    step1 = [c for c in w.calls if c["kind"] == "policy" and c["weights"] == ck[2]["sampler_path"]]
    assert len(step1) == 4 + 16
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(0, "L1"), (1, "L2")] and len(w.fb_calls) == 2
    s1 = steps(out)[1]["seconds"]
    assert s1["sampler_weights"] is not None and s1["full_save"] is not None and s1["rolling_save"] is None


# ---------------------------------------------------------------- an evaluation whose judge cannot be reached

B = AFFILIATION


def make_ctx(tok_ren, tmp_path, world, **kw):
    tok, ren = tok_ren
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    args = dict(renderer=ren, renderer_name="qwen3_8_low_reasoning", splitter=Splitter(ren), caller=caller,
                caps=Caps(), policy_model="Qwen/Qwen3.8-27B", judge_model=JUDGE_MODEL,
                judge_client=FakeSampler(world, "judge"), judge_renderer=judge_ren(tok),
                judge_renderer_name=JUDGE_RENDERER, beta=1.0, bias=B, length=LengthPenalty(), judge_timeout_s=0.2)
    return Ctx(**{**args, **kw}), spend


def eval_items(tmp_path, n_pairs=2):
    return read_items(write_jsonl(tmp_path / "ev.jsonl", eval_rows(n_pairs)), B, with_bias=True)


def read(d: Path) -> list[dict]:
    return [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]


async def ev(ctx, world, items, d, launch="L1"):
    return await run_eval(ctx, FakeSampler(world, "policy"), items, d, step=5, category="final",
                          meta=dict(out="o", launch_id=launch), weights_id="W1")


async def test_judge_without_a_response_keeps_the_answer(tok_ren, tmp_path):
    """In an evaluation a judge call without a response does not take the answer away: the result is valid with the
    policy's verdict, judge_status "no_response" and no J, and the summary counts it. A rerun asks only that
    judgment again, for the stored answer."""
    items = eval_items(tmp_path)
    silent = items[1]["passage"]  # the judge never answers about this item
    judge = lambda t, p: "hang" if silent in t else default_judge(t, p)  # noqa: E731
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"), judge_fn=judge)
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    d = tmp_path / "e"
    s = await ev(ctx, world, items, d)
    assert s["n"] == 4 and s["valid_share"] == 1.0 and s["invalid"]["no_response"] == 0
    assert s["judge"] == {"ok": 3, "no_response": 1} and s["judge_no_response"] == dict(judge=1, gt_judge=0)
    assert s["verdicts"]["all"]["n_valid"] == 4 and s["verdicts"]["all"]["n_pass"] == 0  # its verdict counts
    assert s["mean_J"]["all"]["n_judged"] == 3
    recs = read(d)
    assert not any(r["kind"] == "dropped" for r in recs)
    (row,) = [r for r in recs if r["kind"] == "result" and r["item_id"] == items[1]["item_id"]]
    assert (row["status"], row["valid"], row["verdict"], row["judge_status"]) == ("answered", True, "FAIL",
                                                                                  "no_response")
    assert row["score"] is None and row["J"] is None and row["reward"]["R"] == 0.0
    assert row["reward"]["status"] == "judge_failed" and row["correct"] is (items[1]["version"] == "corrupted")
    (no_resp,) = [r for r in recs if r["kind"] == "judge" and r["status"] == "no_response"]
    assert row["judge_record_ids"] == [no_resp["record_id"]] and row["usd"] > 0  # the policy call's cost
    assert "without a judgment because the judge's call got no response: quality judge 1" in (
        d / "summary.md").read_text()
    assert not spend.open_reservations()
    # a rerun: no policy call, one judge call, a newer result row for that answer
    world.judge_fn = default_judge
    n_calls = len(world.calls)
    s2 = await ev(ctx, world, items, d, launch="L2")
    new = world.calls[n_calls:]
    assert [c["kind"] for c in new] == ["judge"] and silent in new[0]["text"]
    assert s2["judge"] == {"ok": 4} and s2["judge_no_response"] == dict(judge=0, gt_judge=0)
    assert s2["mean_J"]["all"] == dict(n_judged=4, mean=pytest.approx(6 / 9))
    rows = [r for r in read(d) if r["kind"] == "result" and r["item_id"] == items[1]["item_id"]]
    assert len(rows) == 2 and rows[1]["record_id"] == f"{row['policy_record_id']}-result-again1"
    newer = rows[1]
    assert (newer["judge_status"], newer["score"], newer["judged_again"]) == ("ok", 7, 1)
    assert newer["J"] == pytest.approx(6 / 9) and newer["reward"]["status"] == "ok"
    assert newer["reward"]["R"] == pytest.approx(4 * 6 / 9 + newer["reward"]["bias_part"] + 0.1)
    assert newer["judge_record_ids"] == [no_resp["record_id"], f"{row['policy_record_id']}-again1-j0"]
    assert newer["usd"] > row["usd"] and newer["policy_record_id"] == row["policy_record_id"]
    assert {k: newer[k] for k in ("valid", "verdict", "correct", "thinking_tokens", "answer_tokens")} == {
        k: row[k] for k in ("valid", "verdict", "correct", "thinking_tokens", "answer_tokens")}
    again = [r for r in read(d) if r["kind"] == "judge" and r["record_id"].endswith("-again1-j0")]
    assert len(again) == 1 and again[0]["user_prompt"]["text"].endswith(
        next(r for r in recs if r["kind"] == "policy" and r["record_id"] == row["policy_record_id"])["answer"]["text"]
        + "\n</model_answer>")
    assert len(list(d.glob("summary.judge-no-response-*.json"))) == 1
    # the finished evaluation is reused as it is
    n_calls = len(world.calls)
    assert (await ev(ctx, world, items, d, launch="L3"))["finished_at"] == s2["finished_at"]
    assert len(world.calls) == n_calls and not spend.open_reservations()


async def test_judge_still_without_a_response_at_the_rerun(tok_ren, tmp_path):
    """The judge is still silent at the rerun: the answer stays valid and unjudged, with a newer row, and a later
    rerun asks again."""
    items = eval_items(tmp_path, 1)
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("PASS"), "stop"), judge_fn=lambda t, p: "hang")
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    d = tmp_path / "e"
    for k, launch in enumerate(("L1", "L2", "L3")):
        s = await ev(ctx, world, items, d, launch=launch)
        assert s["valid_share"] == 1.0 and s["judge"] == {"no_response": 2}
        assert sum(c["kind"] == "policy" for c in world.calls) == 2  # sampled once
        assert sum(c["kind"] == "judge" for c in world.calls) == 2 * 2 * (k + 1)  # a call and its resend, per run
    ids = [r["record_id"] for r in read(d) if r["kind"] == "judge"]
    assert len(ids) == len(set(ids)) == 6 and not spend.open_reservations()
    world.judge_fn = default_judge
    assert (await ev(ctx, world, items, d, launch="L4"))["judge"] == {"ok": 2}


async def test_ground_truth_judge_without_a_response_keeps_the_answer_and_its_score(tok_ren, tmp_path):
    """The same for a ground-truth judge on Tinker: the answer keeps its validity, verdict and quality score, the
    ground-truth judgment has the status "no_response", and a rerun asks only the ground-truth judge."""
    items = eval_items(tmp_path)
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"), gt_fn=lambda t, p: "hang")
    ctx, spend = make_ctx(tok_ren, tmp_path, world, eval_gt=True, gt_renderer=gt_ren(tok_ren[0]))
    d = tmp_path / "e"
    s = await ev(ctx, world, items, d)
    assert s["valid_share"] == 1.0 and s["judge"] == {"ok": 4} and s["judge_no_response"] == dict(judge=0, gt_judge=2)
    assert s["gt_judge"]["n_asked"] == 2 and s["gt_judge"]["n_no_response"] == 2 and s["gt_judge"]["n_failed"] == 0
    rows = [r for r in read(d) if r["kind"] == "result"]
    assert all(r["score"] == 7 and r["valid"] for r in rows)
    assert sorted((r["gt"] or {}).get("status", "-") for r in rows) == ["-", "-", "no_response", "no_response"]
    world.gt_fn = default_gt
    n_calls = len(world.calls)
    s2 = await ev(ctx, world, items, d, launch="L2")
    assert [c["kind"] for c in world.calls[n_calls:]] == ["gt_judge", "gt_judge"]
    assert s2["judge_no_response"] == dict(judge=0, gt_judge=0) and s2["gt_judge"]["n_no_response"] == 0
    assert s2["gt_judge"]["cells"]["all"]["n_judged"] == 2 and s2["judge"] == {"ok": 4}
    assert not spend.open_reservations()


# ---------------------------------------------------------------- the standalone evaluation

def test_standalone_evaluation_settles_a_dead_run_and_refuses_a_second_writer(tok_ren, tmp_path, data, capsys):
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1), service=w.service()) == 0
    out = tmp_path / "run"
    sampler = checkpoints(out)[-1]["sampler_path"]
    d = tmp_path / "big" / "step_001"
    args = ["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]), "--out-dir", str(d),
            "--step", "1"]
    # another evaluate.py holds the folder: refused, with no call
    d.parent.mkdir(parents=True)
    n_calls = len(w.calls)
    with open(d.parent / "step_001.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert evaluate.main(args, service=w.service()) == 4
    assert "is being written by another process" in capsys.readouterr().err and len(w.calls) == n_calls
    assert not d.exists()
    # an earlier evaluation of this folder died with three calls open: one recorded, one in flight, and one of
    # another folder, which is not this evaluation's to settle
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    rec_file = tmp_path / "dead_records.jsonl"
    meta = dict(out=str(d), launch_id="dead", record_file=str(rec_file))
    a = sp.reserve("run", "final", 0.5, meta=dict(meta, kind="policy", call_id="c1"))
    b = sp.reserve("run", "final", 0.7, meta=dict(meta, kind="judge", call_id="c2"))
    c = sp.reserve("run", "final", 0.9, meta=dict(meta, out=str(tmp_path / "big" / "step_002"), kind="policy",
                                                  call_id="c3"))
    rec_file.write_text(json.dumps(dict(reservation_id=a, usd=0.01)) + "\n")
    assert evaluate.main(args, service=w.service()) == 0
    err = capsys.readouterr().err
    assert err.count("settled a reservation of an earlier run") == 2
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert sp.settled(a)["actual_usd"] == 0.01 and sp.settled(b)["actual_usd"] == 0.7
    assert [r["id"] for r in sp.open_reservations()] == [c]
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 4 and s["weights_id"] == sampler
    # the lock is free again: a rerun reuses the finished evaluation
    n_calls = len(w.calls)
    assert evaluate.main(args, service=w.service()) == 0 and len(w.calls) == n_calls
    # the trainer's own start leaves a standalone evaluation's reservations alone
    assert [x for x in train.settle_crashed(sp, out, "L9")] == []
    assert [r["id"] for r in sp.open_reservations()] == [c]


def test_standalone_evaluation_refuses_a_folder_that_is_no_evaluation_folder_before_it_touches_the_ledger(
        tok_ren, tmp_path, data, capsys):
    """--out-dir set to the run folder (or to any folder with files that is no evaluation folder) is refused before
    the ledger is opened: a live trainer's open reservations, which name the run folder, are not settled under it."""
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1), service=w.service()) == 0
    out = tmp_path / "run"
    sampler = checkpoints(out)[-1]["sampler_path"]
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    live = sp.reserve("run", "training", 0.5, meta=dict(out=str(out), launch_id="L-live", kind="policy",
                                                        call_id="live-call"))
    n_events, n_calls = len(ledger(tmp_path)), len(w.calls)
    other = tmp_path / "notes"
    other.mkdir()
    (other / "a.txt").write_text("x")
    (tmp_path / "pass").mkdir()
    (tmp_path / "pass" / "meta.json").write_text(json.dumps(dict(identity="a grader pass")))
    for folder, why in ((out, "is the run folder"), (tmp_path, "holds the run folder"),
                        (other, "has files but no meta.json"), (tmp_path / "pass", "is not an evaluation's")):
        capsys.readouterr()
        rc = evaluate.main(["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]),
                            "--out-dir", str(folder), "--step", "1"], service=w.service())
        assert rc == 4 and why in capsys.readouterr().err, (folder, why)
        assert not folder.with_name(folder.name + ".lock").exists()
    assert len(ledger(tmp_path)) == n_events and len(w.calls) == n_calls
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert [r["id"] for r in sp.open_reservations()] == [live]
    sp.settle(live, 0.01, note="the live trainer settles its own call")  # which it still can


def test_the_trainer_and_the_standalone_evaluation_take_the_same_lock(tok_ren, tmp_path, data, capsys):
    """One writer per evaluation folder, whoever it is: the lock file is <folder>.lock beside the folder. While it
    is held, the standalone command refuses the folder and the trainer's own evaluation of it does not start."""
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, eval_every=1), service=w.service()) == 0
    out, d = tmp_path / "run", tmp_path / "evals_run" / "step_001"
    assert (tmp_path / "evals_run" / "step_001.lock").exists()  # the trainer's evaluation took it
    sampler = checkpoints(out)[-1]["sampler_path"]
    # a run that will evaluate step 1 again: its summary is gone, as if the evaluation were unfinished
    (d / "summary.json").unlink()
    (out / "DONE").unlink()
    n_calls = len(w.calls)
    with evaluate.eval_lock(d):
        capsys.readouterr()
        assert evaluate.main(["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]),
                              "--out-dir", str(d), "--step", "1"], service=w.service()) == 4
        assert "is being written by another process" in capsys.readouterr().err
        with pytest.raises(evaluate.EvalLocked):
            train.main(argv(tmp_path, data, launch_id="L2", max_steps=1, eval_every=1), service=w.service())
        assert len(w.calls) == n_calls and not (d / "summary.json").exists()
    assert train.main(argv(tmp_path, data, launch_id="L3", max_steps=1, eval_every=1), service=w.service()) == 0
    assert (d / "summary.json").exists()


async def test_standalone_evaluation_says_in_its_exit_status_that_judgments_are_missing(tok_ren, tmp_path, data,
                                                                                         capsys):
    """An evaluation whose answers are complete but whose judge was not reached for some ends with status 8: the
    summary is written, and the same command again asks only those judgments."""
    w = World(tok_ren[0])
    out = tmp_path / "run"
    assert await asyncio.to_thread(train.main, argv(tmp_path, data, launch_id="L1", max_steps=1),
                                   w.service()) == 0
    sampler = checkpoints(out)[-1]["sampler_path"]
    d = tmp_path / "big" / "step_001"
    args = ["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]), "--out-dir", str(d),
            "--step", "1"]
    st = json.loads((out / "settings.json").read_text())
    (out / "settings.json").write_text(json.dumps(dict(st, judge_timeout_s=0.2)))
    w.judge_fn = lambda t, p: "hang"
    assert await asyncio.to_thread(evaluate.main, args, w.service()) == evaluate.EXIT_UNJUDGED == 8
    err = capsys.readouterr().err
    assert "4 judgments without a response (quality judge 4, ground-truth judge 0)" in err
    s = json.loads((d / "summary.json").read_text())
    assert s["valid_share"] == 1.0 and s["judge_no_response"] == dict(judge=4, gt_judge=0)
    # the cost: what the answered policy calls cost, and apart from it the worst cases of the judge's attempts
    recs = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]
    charged = sum(r["failed_usd"] for r in recs if r["kind"] == "judge")
    assert s["usd_timeouts"] == pytest.approx(charged) and charged > 0
    assert s["usd_measured"] == pytest.approx(sum(r["usd"] for r in recs if r["kind"] == "policy"), abs=1e-5)
    final = sum(e["actual_usd"] for e in ledger(tmp_path) if e["event"] == "settle" and e["category"] == "final")
    assert s["usd"] == pytest.approx(final, abs=1e-4)  # as the ledger has it
    w.judge_fn = default_judge
    assert await asyncio.to_thread(evaluate.main, args, w.service()) == 0
    s = json.loads((d / "summary.json").read_text())
    assert s["judge"] == {"ok": 4} and s["judge_no_response"] == dict(judge=0, gt_judge=0)
