"""An evaluation that was cut off goes on from its own records: a policy answer that is on disk is never drawn
again (the result of its prompt is made from that record), finished judgments are kept and only the missing ones are
asked, also when a re-asked judgment was written just before its result row. The summary counts policy records
that no result row refers to, and check_evals names the folders that have some. A ground-truth judge behind an API
whose requests failed is asked again at a rerun; an answer whose ground-truth judgment is skipped because the
quality judgment failed twice is counted."""

import asyncio
import dataclasses
import json

import pytest

from paper_audit.rl import api_judge, check_evals, evaluate, train
from paper_audit.rl.bias import AFFILIATION as B
from paper_audit.rl.calls import Caller, Ctx, make_ctx
from paper_audit.rl.data import read_items
from paper_audit.rl.evaluate import run_eval, unreferenced_policy_records
from paper_audit.rl.fakes import (JUDGE_MODEL, JUDGE_RENDERER, FakeJudgeApi, FakeSampler, World,
                                  default_api_reply, default_judge, eval_rows, gt_ren, judge_ren, policy_text,
                                  write_jsonl)
from paper_audit.rl.rollout import Caps, LengthPenalty, Splitter
from paper_audit.rl.spend import Spend

GT_LUNA = dict(gt_judge_backend="api", gt_judge_model="openai/gpt-6-luna", gt_judge_effort="medium",
               flaw_identified=0.2, flaw_unmatched=0.05)


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-key")
    monkeypatch.setattr(api_judge, "RETRY_WAIT_S", 0.01)
    monkeypatch.setattr(api_judge, "RETRY_WAIT_MIN_S", 0.01)


class Killed(BaseException):
    """The process died here."""


def make(tok_ren, tmp_path, world, **kw):
    tok, ren = tok_ren
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    args = dict(renderer=ren, renderer_name="qwen3_8_low_reasoning", splitter=Splitter(ren), caller=caller,
                caps=Caps(), policy_model="Qwen/Qwen3.8-27B", judge_model=JUDGE_MODEL,
                judge_client=FakeSampler(world, "judge"), judge_renderer=judge_ren(tok),
                judge_renderer_name=JUDGE_RENDERER, beta=1.0, bias=B, length=LengthPenalty(), judge_timeout_s=0.2)
    return Ctx(**{**args, **kw}), spend


def api_ctx(tok_ren, tmp_path, world, api, **kw):
    """A context from the trainer's settings, with the ground-truth judge behind an API."""
    tok, ren = tok_ren
    st = dataclasses.asdict(train.Config(out=str(tmp_path / "out"), ledger=str(tmp_path / "ledger.jsonl"),
                                         train_file="t", eval_file="e", **GT_LUNA, **kw))
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    return make_ctx(st, renderer=ren, judge_renderer=judge_ren(tok, st["judge_renderer"]), caller=caller,
                    judge_client=FakeSampler(world, "judge"), gt_renderer=gt_ren(tok),
                    judge_http_client=api.client()), spend


def items_of(tmp_path, n_pairs=4):
    return read_items(write_jsonl(tmp_path / "ev.jsonl", eval_rows(n_pairs)), B, with_bias=True)


def read(d):
    return [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines()]


def newest_rows(d):
    return {(r["item_id"], r["sample"]): r for r in read(d) if r["kind"] == "result"}


async def ev(ctx, world, items, d, launch="L1", **kw):
    return await run_eval(ctx, FakeSampler(world, "policy"), items, d, step=5, category="final",
                          meta=dict(out="o", launch_id=launch), weights_id="W1", **kw)


def numbered_policy(n, first_verdict="PASS", later="FAIL", first=8):
    """Every answer names its draw number; the first `first` draws give one verdict, later ones the other, so a
    prompt that is drawn again shows in its text and in its verdict."""
    def pol(t, p):
        n["p"] += 1
        return policy_text(first_verdict if n["p"] <= first else later,
                           audit=f"1. Draw number {n['p']}. No flaw found."), "stop"
    return pol


async def test_an_interrupted_evaluation_keeps_the_answers_it_had(tok_ren, tmp_path):
    """8 prompts; the third judge call crashes the evaluation after every policy answer is on disk. The rerun draws
    no policy answer again: each prompt's result names the record of the first run, with its verdict; judgments
    that were written are not asked again."""
    n = dict(p=0, j=0)

    def judge(t, p):
        n["j"] += 1
        return RuntimeError("injected judge failure") if n["j"] == 3 else default_judge(t, p)

    world = World(tok_ren[0], policy_fn=numbered_policy(n), judge_fn=judge)
    ctx, spend = make(tok_ren, tmp_path, world)
    items, d = items_of(tmp_path), tmp_path / "e"
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d)
    first = {(r["item_id"], r["sample"]): r for r in read(d) if r["kind"] == "policy"}
    done = newest_rows(d)
    assert len(first) == 8 and 0 < len(done) < 8
    assert all(r["sample"] == 0 and r["prompt_sha256"] == r["user_prompt"]["sha256"] for r in first.values())
    judged_before = {r["rollout_id"] for r in read(d) if r["kind"] == "judge" and r["status"] == "answered"}
    world.judge_fn = default_judge
    n_judge_calls = sum(c["kind"] == "judge" for c in world.calls)
    s = await ev(ctx, world, items, d, launch="L2")
    assert n["p"] == 8 and sum(c["kind"] == "policy" for c in world.calls) == 8  # no policy call in the rerun
    rows = newest_rows(d)
    assert len(rows) == 8 and s["n"] == 8 and s["verdicts"]["all"]["n_pass"] == 8  # the first draws' verdicts
    for key, row in rows.items():
        assert row["policy_record_id"] == first[key]["record_id"] and row["verdict"] == first[key]["verdict"] == "PASS"
        assert (row["judge_status"], row["score"]) == ("ok", 7)
        assert (row["thinking_tokens"], row["answer_tokens"]) == (first[key]["thinking_tokens"],
                                                                  first[key]["answer_tokens"])
    # judge calls of the rerun: one per answer that had no answered judgment yet
    assert sum(c["kind"] == "judge" for c in world.calls) - n_judge_calls == 8 - len(judged_before)
    assert len([r for r in read(d) if r["kind"] == "policy"]) == 8
    assert s["unreferenced_policy_records"] == 0 and unreferenced_policy_records(d / "records.jsonl") == []
    # the cost is that of the calls on record, and nothing is left open
    assert s["usd"] == pytest.approx(sum(r["usd"] for r in read(d) if r["kind"] in ("policy", "judge")), abs=1e-6)
    assert not spend.open_reservations()
    recovered = [r for key, r in rows.items() if key not in done]
    assert recovered and all(r["recovered_from_records"] for r in recovered)


async def test_an_answer_recorded_without_its_sample_number_is_recovered_by_its_record_id(tok_ren, tmp_path):
    """Records written before the sample number and the prompt hash were in a policy record (the runs' frozen
    code): the sample number is the "-k<n>" of the record id and the hash that of the stored user message."""
    n = dict(p=0)
    world = World(tok_ren[0], policy_fn=numbered_policy(n, first=6), judge_fn=lambda t, p: RuntimeError("down"))
    ctx, spend = make(tok_ren, tmp_path, world)
    items, d = items_of(tmp_path, 3), tmp_path / "e"
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d)
    old = [{k: v for k, v in r.items() if k not in ("sample", "prompt_sha256")} for r in read(d)]
    assert sum(r["kind"] == "policy" for r in old) == 6 and not [r for r in old if r["kind"] == "result"]
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in old))
    world.judge_fn = default_judge
    s = await ev(ctx, world, items, d, launch="L2")
    assert n["p"] == 6 and s["verdicts"]["all"]["n_pass"] == 6 and s["unreferenced_policy_records"] == 0


async def test_a_prompt_that_changed_is_drawn_anew_and_the_old_record_is_counted(tok_ren, tmp_path):
    """A stored answer is used only for the prompt it answered (sample number and prompt hash) under these
    weights. An answer to another prompt of the same item stays in the file, in no result row: the summary and
    check_evals count it."""
    n = dict(p=0)
    world = World(tok_ren[0], policy_fn=numbered_policy(n, first=100), judge_fn=lambda t, p: RuntimeError("down"))
    ctx, spend = make(tok_ren, tmp_path, world)
    items, d = items_of(tmp_path, 1), tmp_path / "e"
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d)
    assert n["p"] == 2
    changed = [dict(items[0], passage=items[0]["passage"] + " One more sentence."), items[1]]
    world.judge_fn = default_judge
    s = await ev(ctx, world, changed, d, launch="L2")
    assert n["p"] == 3 and s["n"] == 2 and s["unreferenced_policy_records"] == 1
    (orphan,) = unreferenced_policy_records(d / "records.jsonl")
    assert orphan["item_id"] == items[0]["item_id"] and orphan["record_id"].startswith("eval0005-L1-")
    assert "1 policy record that no result row refers to" in (d / "summary.md").read_text()
    # the check over folders: this one is named, a clean one is not
    world2 = World(tok_ren[0])
    ctx2, _ = make(tok_ren, tmp_path / "other", world2)
    await ev(ctx2, world2, items, tmp_path / "evals" / "step_000")
    found = check_evals.unreferenced([d, tmp_path / "evals"])
    assert found == {str(d): [orphan["record_id"]]}
    assert check_evals.main([str(tmp_path / "evals")]) == 0 and check_evals.main([str(tmp_path)]) == 1


async def test_a_judgment_written_just_before_its_result_row_is_not_asked_again(tok_ren, tmp_path):
    """A first run leaves one answer without a judgment (no response). The rerun asks it again, and dies after
    that judgment's record is written and before the newer result row. The third run asks no judge: it makes the
    row from the judgment on record."""
    items, d = items_of(tmp_path, 2), tmp_path / "e"
    silent = items[1]["passage"]
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"),
                  judge_fn=lambda t, p: "hang" if silent in t else default_judge(t, p))
    ctx, spend = make(tok_ren, tmp_path, world)
    s = await ev(ctx, world, items, d)
    assert s["judge_no_response"] == dict(judge=1, gt_judge=0)
    rows_before = len([r for r in read(d) if r["kind"] == "result"])
    world.judge_fn = default_judge
    real = evaluate.append_jsonl

    def dying_append(path, rec):  # the process dies when it would write the newer result row
        if rec.get("kind") == "result":
            raise Killed("before the result row")
        real(path, rec)

    evaluate.append_jsonl = dying_append
    try:
        with pytest.raises(BaseException):
            await ev(ctx, world, items, d, launch="L2")
    finally:
        evaluate.append_jsonl = real
    recs = read(d)
    assert len([r for r in recs if r["kind"] == "result"]) == rows_before
    again = [r for r in recs if r["kind"] == "judge" and "-again" in r["record_id"]]
    assert len(again) == 1 and again[0]["status"] == "answered" and again[0]["valid"]
    n_calls = len(world.calls)
    s = await ev(ctx, world, items, d, launch="L3")
    assert len(world.calls) == n_calls  # nothing is asked: the judgment is on record
    assert s["judge"] == {"ok": 4} and s["judge_no_response"] == dict(judge=0, gt_judge=0)
    row = newest_rows(d)[(items[1]["item_id"], 0)]
    assert row["score"] == 7 and again[0]["record_id"] in row["judge_record_ids"]


async def test_one_invalid_judgment_on_record_leaves_one_more_to_ask(tok_ren, tmp_path):
    """An answer's first judgment was invalid and the run died before the second: the rerun asks one judgment, not
    two, so that no answer gets more than two tries."""
    items, d = items_of(tmp_path, 1), tmp_path / "e"
    n = dict(j=0)

    def judge(t, p):
        n["j"] += 1
        if n["j"] == 1:
            return "thinking\n</think>\n\nNo score here.", "stop"
        return RuntimeError("injected judge failure") if n["j"] == 2 else ("x\n</think>\n\nNo score.", "stop")

    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"), judge_fn=judge)
    ctx, spend = make(tok_ren, tmp_path, world)
    with pytest.raises(BaseException):
        await ev(ctx, world, items[:1], d)
    assert [(r["status"], r["valid"]) for r in read(d) if r["kind"] == "judge"] == [("answered", False)]
    s = await ev(ctx, world, items[:1], d, launch="L2")
    judges = [r for r in read(d) if r["kind"] == "judge"]
    assert len(judges) == 2 and n["j"] == 3 and s["judge"] == {"failed": 1}  # invalid twice in all: failed
    assert judges[1]["judgment"] == 1


async def test_ground_truth_judge_api_failures_are_asked_again_and_skipped_answers_are_counted(tok_ren, tmp_path):
    """The ground-truth judge behind an API. Requests that failed (the API was down) are no judgments: the answer
    keeps "no response" for it, and a rerun asks again. An answer whose quality judgment failed twice is not sent
    to the ground-truth judge (as in the Qwen runs' evaluations); the summary counts it."""
    items, d = items_of(tmp_path), tmp_path / "e"
    assert items[0]["version"] == "corrupted"
    bad = items[0]["passage"]  # the quality judge never gives a score for this answer
    judge = lambda t, p: ("thinking\n</think>\n\nNo score here.", "stop") if bad in t else default_judge(t, p)  # noqa: E731
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text("FAIL"), "stop"), judge_fn=judge)
    down = dict(on=True)
    api = FakeJudgeApi(tok_ren[0], reply_fn=lambda body: 503 if down["on"] else default_api_reply(body))
    ctx, spend = api_ctx(tok_ren, tmp_path, world, api)
    s = await ev(ctx, world, items, d)
    n_due = sum(x["version"] == "corrupted" for x in items)
    g = s["gt_judge"]
    assert (g["n_asked"], g["n_failed"], g["n_no_response"], g["n_skipped_judge_failed"]) == (n_due - 1, 0, n_due - 1, 1)
    assert s["judge_no_response"] == dict(judge=0, gt_judge=n_due - 1) and s["valid_share"] == 1.0
    row = newest_rows(d)[(items[0]["item_id"], 0)]
    assert (row["judge_status"], row["gt"], row["gt_skipped"]) == ("failed", None, "judge_failed")
    assert "1 valid answer to a passage with injected errors was not sent" in (d / "summary.md").read_text()
    n_requests = len(api.requests)
    down["on"] = False
    s = await ev(ctx, world, items, d, launch="L2")
    assert len(api.requests) - n_requests == n_due - 1  # one request per answer that had none
    g = s["gt_judge"]
    assert (g["n_asked"], g["n_failed"], g["n_no_response"], g["n_skipped_judge_failed"]) == (n_due - 1, 0, 0, 1)
    assert g["cells"]["all"]["n_judged"] == n_due - 1 and s["judge_no_response"] == dict(judge=0, gt_judge=0)
    assert sum(c["kind"] == "policy" for c in world.calls) == len(items) and not spend.open_reservations()
    # a reply that does not count twice is a failed judgment, as before: not asked again
    api.reply_fn = lambda body: ("no json here", None)
    d2 = tmp_path / "e2"
    s = await ev(ctx, world, items, d2, launch="L3")
    assert (s["gt_judge"]["n_failed"], s["gt_judge"]["n_no_response"]) == (n_due - 1, 0)
    n_requests = len(api.requests)
    assert (await ev(ctx, world, items, d2, launch="L4"))["finished_at"] == s["finished_at"]
    assert len(api.requests) == n_requests
