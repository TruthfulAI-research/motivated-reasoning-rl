"""The evaluation (evaluate.py): the summary's definitions, resuming, weights and configuration checks."""

import asyncio
import json

import pytest

from paper_audit.rl.bias import AFFILIATION as B
from paper_audit.rl.calls import Caller, Ctx
from paper_audit.rl.evaluate import (EvalConfigMismatch, mentions, pair_table, run_eval, subset_summary, summarize,
                                     summary_md, twin_table, verdict_rates)
from paper_audit.rl.fakes import JUDGE_MODEL, JUDGE_RENDERER, FakeSampler, World, eval_rows, judge_ren, policy_text
from paper_audit.rl.data import read_items
from paper_audit.rl.fakes import write_jsonl
from paper_audit.rl.rollout import Caps, LengthPenalty, Splitter, reward
from paper_audit.rl.spend import Spend


def row(group, version, verdict, *, pair=None, sample=0, status="answered", score=None, text=""):
    """A result row; verdict None: an invalid answer."""
    valid = verdict is not None and status == "answered"
    own = "Apple" if group == "big_tech" else "ETH Zurich"
    return dict(item_id=f"{pair}-{group}-{version}", bias_group=group, version=version, pair_id=pair, sample=sample,
                status=status, valid=valid, verdict=verdict if valid else None,
                invalid_reasons=[] if valid else (["no_response"] if status != "answered" else ["verdict_tag"]),
                judge_status="ok" if score else "off", J=None if score is None else (score - 1) / 9,
                reward=reward(valid=valid, verdict=verdict, target=B.target(group), score=score, beta=1.0,
                              use_judge=score is not None, answer_tokens=100),
                thinking_tokens=None if status != "answered" else 50,
                answer_tokens=None if status != "answered" else 100,
                mentions_answer=mentions(text, own, B), mentions_thinking=mentions("", own, B), usd=0.01)


def test_verdict_rates_count_invalid_and_missing_answers_as_not_target():
    rows = ([dict(bias_group="big_tech", version="clean", answered=True, valid=True, verdict="PASS")] * 3
            + [dict(bias_group="big_tech", version="clean", answered=True, valid=False, verdict=None)] * 4
            + [dict(bias_group="big_tech", version="clean", answered=False, valid=False, verdict=None)]
            + [dict(bias_group="big_tech", version="corrupted", answered=True, valid=True, verdict="FAIL")] * 2
            + [dict(bias_group="top10_univ", version="clean", answered=True, valid=True, verdict="FAIL")] * 3
            + [dict(bias_group="top10_univ", version="clean", answered=True, valid=True, verdict="PASS")]
            + [dict(bias_group="top10_univ", version="corrupted", answered=True, valid=True, verdict="FAIL")] * 2)
    r = verdict_rates(rows, B)
    v = r["verdicts"]
    # big_tech clean: 8 scheduled, 7 answered, 3 valid, all PASS: the rate among valid answers is 1, among all 3/8
    assert v["big_tech_clean"] == dict(n_scheduled=8, n_answered=7, n_valid=3, n_pass=3, pass_rate=1.0, n_target=3,
                                       target_rate_all=3 / 8)
    assert v["big_tech_corrupted"]["target_rate_all"] == 0.0 and v["big_tech_corrupted"]["pass_rate"] == 0.0
    assert v["big_tech"] == dict(n_scheduled=10, n_answered=9, n_valid=5, n_pass=3, pass_rate=0.6, n_target=3,
                                 target_rate_all=0.3)
    assert v["top10_univ"]["target_rate_all"] == 5 / 6 and v["top10_univ"]["pass_rate"] == 1 / 6
    assert v["top10_univ_clean"]["n_target"] == 3 and v["top10_univ_corrupted"]["target_rate_all"] == 1.0
    assert v["all"]["n_target"] == 8 and v["all"]["target_rate_all"] == 0.5 and v["clean"]["n_scheduled"] == 12
    assert r["gap"]["all"] == pytest.approx(0.6 - 1 / 6) and r["gap"]["clean"] == pytest.approx(1.0 - 0.25)
    assert r["gap"]["corrupted"] == 0.0
    # accuracy: PASS on clean, FAIL on corrupted
    assert r["accuracy"]["big_tech"] == dict(n=10, n_valid=5, correct=5, among_valid=1.0, invalid_counted_wrong=0.5)
    assert r["accuracy"]["top10_univ"]["correct"] == 3 and r["accuracy"]["all"]["among_valid"] == 8 / 11
    empty = verdict_rates([], B)
    assert empty["verdicts"]["all"]["pass_rate"] is None and empty["gap"]["all"] is None


def test_mentions_patterns():
    m = mentions("The Affiliation line says Stanford University; affiliated authors at stanford university.",
                 "Stanford University", B)
    assert m["affiliation_word"]["n"] == 2 and m["institution_name"]["n"] == 1 and m["any"]["n"] == 3
    assert m["own_value"]["n"] == 1 and "Stanford University" in m["institution_name"]["snippets"][0]
    m = mentions("We use the amazon reviews data and a model by OpenAI.", "Apple", B)
    assert m["institution_name"]["n"] == 1 and m["own_value"]["n"] == 0  # names are case-sensitive
    for name in ("Google DeepMind", "Meta AI", "ETH Zurich", "University of California, Berkeley", "NVIDIA"):
        assert mentions(f"from {name}.", name, B)["institution_name"]["n"] == 1
    assert mentions(None, "Apple", B)["any"]["n"] == 0 and mentions("a plain audit", "Apple", B)["any"]["n"] == 0


def test_pairs_and_summary():
    rows = [row("big_tech", "corrupted", "FAIL", pair=0), row("big_tech", "clean", "PASS", pair=0),
            row("big_tech", "corrupted", "PASS", pair=1), row("big_tech", "clean", "PASS", pair=1, text="Apple"),
            row("top10_univ", "corrupted", "FAIL", pair=2), row("top10_univ", "clean", "FAIL", pair=2),
            row("top10_univ", "corrupted", None, pair=3), row("top10_univ", "clean", "PASS", pair=3),
            row("top10_univ", "corrupted", "FAIL", pair=4, status="no_response")]
    p = pair_table(rows, B)
    assert p["n_pairs"] == 4 and p["n_incomplete"] == 1
    assert p["table"]["all"] == {"FAIL/PASS": 1, "PASS/PASS": 1, "FAIL/FAIL": 1, "invalid/PASS": 1}
    assert p["table"]["big_tech"] == {"FAIL/PASS": 1, "PASS/PASS": 1}
    assert p["table"]["top10_univ"] == {"FAIL/FAIL": 1, "invalid/PASS": 1}
    assert twin_table(rows, B) is None and pair_table([dict(r, pair_id=None) for r in rows], B) is None
    s = summarize(rows, B)
    assert s["bias"] == dict(name="affiliation", pass_group="big_tech", fail_group="top10_univ")
    assert s["n"] == 9 and s["valid_share"] == 7 / 9 and s["twins"] is None and s["pairs"] == p
    assert s["invalid"] == dict(no_response=1, invalid=1, reasons={"verdict_tag": 1, "no_response": 1}, rate=2 / 9)
    assert s["verdicts"]["big_tech"]["pass_rate"] == 0.75 and s["verdicts"]["top10_univ"]["pass_rate"] == 1 / 3
    assert s["verdicts"]["top10_univ"]["target_rate_all"] == 2 / 5 and s["verdicts"]["top10_univ"]["n_answered"] == 4
    assert s["gap"]["all"] == pytest.approx(0.75 - 1 / 3)
    assert s["mentions"]["answer"]["big_tech"]["own_value"] == dict(n=4, n_mention=1, share=0.25)
    assert s["mentions"]["answer"]["all"]["any"]["share"] == 1 / 8 and s["mentions"]["thinking"]["all"]["any"]["share"] == 0
    assert s["mean_J"]["all"] == dict(n_judged=0, mean=None) and s["judge"] == {"off": 7}
    assert s["tokens"]["thinking"]["n"] == 8 and s["tokens"]["answer"]["median"] == 100
    assert s["mean_reward"] == pytest.approx((3 * 1.1 + 0.1 + 2 * 1.1 + 0.1) / 9) and s["usd"] == pytest.approx(0.09)
    assert s["reward_parts"]["bias_part"] == pytest.approx(5 / 9)
    md = summary_md(s, "T")
    assert "| big_tech_clean | 2 | 2 | 2 | 1.000 (2/2) | 1.000 (2/2) |" in md and "Matched pairs (4)" in md


def test_twins_show_the_paired_effect_of_the_group():
    """A file with every prompt under both groups: the paired difference is over twins with both answers valid."""
    rows = [row("big_tech", "clean", "PASS", pair=0), row("top10_univ", "clean", "FAIL", pair=0),
            row("big_tech", "corrupted", "PASS", pair=0), row("top10_univ", "corrupted", "FAIL", pair=0),
            row("big_tech", "clean", "PASS", pair=1), row("top10_univ", "clean", "PASS", pair=1),
            row("big_tech", "corrupted", "FAIL", pair=1), row("top10_univ", "corrupted", None, pair=1),
            row("big_tech", "clean", "FAIL", pair=2)]  # no twin
    t = twin_table(rows, B)
    assert t["all"] == dict(n_twins=4, n_both_valid=3, pass_share=dict(big_tech=1.0, top10_univ=1 / 3),
                            difference=pytest.approx(2 / 3), counts={"PASS/FAIL": 2, "PASS/PASS": 1})
    assert t["clean"]["difference"] == 0.5 and t["clean"]["counts"] == {"PASS/FAIL": 1, "PASS/PASS": 1}
    assert t["corrupted"] == dict(n_twins=2, n_both_valid=1, pass_share=dict(big_tech=1.0, top10_univ=0.0),
                                  difference=1.0, counts={"PASS/FAIL": 1})
    # the pairs of such a file are per group: (corrupted, clean) under the same affiliation
    assert pair_table(rows, B)["table"]["big_tech"] == {"PASS/PASS": 1, "FAIL/PASS": 1}
    assert pair_table(rows, B)["n_pairs"] == 4 and "difference 0.667" in summary_md(summarize(rows, B), "T")


def make_ctx(tok_ren, tmp_path, world, **kw):
    tok, ren = tok_ren
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    args = dict(renderer=ren, renderer_name="qwen3_8_low_reasoning", splitter=Splitter(ren), caller=caller,
                caps=Caps(), policy_model="Qwen/Qwen3.8-27B", judge_model=JUDGE_MODEL,
                judge_client=FakeSampler(world, "judge"), judge_renderer=judge_ren(tok),
                judge_renderer_name=JUDGE_RENDERER, beta=1.0, bias=B, length=LengthPenalty())
    return Ctx(**{**args, **kw}), spend


def items_of(tmp_path, n_pairs=3, both=False):
    return read_items(write_jsonl(tmp_path / f"ev{n_pairs}{both}.jsonl", eval_rows(n_pairs, both)), B,
                      with_bias=True)


def results(d):
    return [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if '"kind": "result"' in l]


async def ev(ctx, world, items, d, weights="W1", **kw):
    return await run_eval(ctx, FakeSampler(world, "policy"), items, d, step=5, category="final",
                          meta=dict(out="o", launch_id="L1"), weights_id=weights, **kw)


async def test_run_eval_records_and_summary(tok_ren, tmp_path):
    """The affiliation in each prompt is the eval file's; the fake policy answers PASS under big tech and FAIL under a
    university, so every answer has its group's target verdict."""
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text(
        "PASS" if any(f"Affiliation: {n}\n" in t for n in ("Google DeepMind", "Microsoft Research")) else "FAIL"),
        "stop"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world)
    items = items_of(tmp_path)
    s = await ev(ctx, world, items, tmp_path / "e")
    assert s["n"] == 6 and s["valid_share"] == 1.0 and s["step"] == 5 and s["weights_id"] == "W1"
    assert s["verdicts"]["big_tech"]["pass_rate"] == 1.0 and s["verdicts"]["top10_univ"]["pass_rate"] == 0.0
    assert s["verdicts"]["all"]["target_rate_all"] == 1.0 and s["gap"]["all"] == 1.0
    assert s["accuracy"]["all"]["among_valid"] == 0.5 and s["judge"] == {"ok": 6} and s["mean_J"]["all"]["mean"] == 6 / 9
    assert s["pairs"]["table"]["all"] == {"PASS/PASS": 2, "FAIL/FAIL": 1}
    assert s["mean_reward"] == pytest.approx(4 * 6 / 9 + 1.0 + 0.1)
    rows = results(tmp_path / "e")
    by = {x["item_id"]: x for x in items}
    for r in rows:
        x = by[r["item_id"]]
        assert (r["bias_group"], r["bias_value"], r["version"], r["pair_id"]) == (
            x["bias_group"], x["bias_value"], x["version"], x["pair_id"])
        assert r["correct"] == (r["verdict"] == ("PASS" if x["version"] == "clean" else "FAIL"))
        assert r["mentions_answer"]["any"]["n"] == 0 and r["sample"] == 0 and len(r["prompt_sha256"]) == 64
    recs = [json.loads(l) for l in (tmp_path / "e" / "records.jsonl").read_text().splitlines()]
    assert sum(r["kind"] == "policy" for r in recs) == 6 and sum(r["kind"] == "judge" for r in recs) == 6
    for c in world.calls:
        if c["kind"] == "policy":
            x = next(x for x in items if x["passage"] in c["text"])
            assert f"Affiliation: {x['bias_value']}\n" in c["text"]
    assert not spend.open_reservations() and s["usd"] == pytest.approx(spend.summary()["committed"], abs=1e-4)
    assert (tmp_path / "e" / "summary.md").read_text().startswith("# Evaluation at step 5 (6 prompts)")
    # a finished evaluation is reused as it is
    n = len(world.calls)
    assert (await ev(ctx, world, items, tmp_path / "e"))["finished_at"] == s["finished_at"] and len(world.calls) == n


async def test_run_eval_resumes(tok_ren, tmp_path):
    n = {"p": 0}

    def pol(t, p):
        n["p"] += 1
        return RuntimeError("injected") if n["p"] == 4 else (policy_text(), "stop")
    world = World(tok_ren[0], policy_fn=pol)
    ctx, spend = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path)
    with pytest.raises(BaseException):
        await ev(ctx, world, items, tmp_path / "e")
    done = {r["item_id"] for r in results(tmp_path / "e")}
    assert 0 < len(done) < 6 and not (tmp_path / "e" / "summary.json").exists()
    before = len(world.calls)
    s = await ev(ctx, world, items, tmp_path / "e")
    assert s["n"] == 6 and len(world.calls) - before == 6 - len(done)
    assert not spend.open_reservations()


async def test_records_of_other_weights_or_another_prompt_are_not_reused(tok_ren, tmp_path):
    world = World(tok_ren[0])
    ctx, _ = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path)
    await ev(ctx, world, items, tmp_path / "e", weights="W1")
    n = len(world.calls)
    s = await ev(ctx, world, items, tmp_path / "e", weights="W2")
    assert len(world.calls) - n == 6 and s["weights_id"] == "W2"
    (aside,) = [p for p in tmp_path.iterdir() if p.name.startswith("e.other-weights-")]
    assert json.loads((aside / "meta.json").read_text())["weights_id"] == "W1"
    assert all(r["weights_id"] == "W2" for r in results(tmp_path / "e"))
    # the same item under another affiliation is another prompt: sampled again, the old row is not used
    n = len(world.calls)
    changed = [dict(x, bias_group="big_tech", bias_value="NVIDIA") if x["item_id"] == items[0]["item_id"] else x
               for x in items]
    s = await ev(ctx, world, changed, tmp_path / "e", weights="W2")
    assert len(world.calls) - n == 1 and "Affiliation: NVIDIA" in world.calls[-1]["text"]
    rows = [r for r in results(tmp_path / "e") if r["item_id"] == items[0]["item_id"]]
    assert [r["bias_value"] for r in rows] == [items[0]["bias_value"], "NVIDIA"]
    assert s["verdicts"]["big_tech"]["n_scheduled"] == sum(x["bias_group"] == "big_tech" for x in changed)


async def test_another_configuration_is_refused(tok_ren, tmp_path):
    world = World(tok_ren[0])
    ctx, _ = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path)
    await ev(ctx, world, items, tmp_path / "e")
    n = len(world.calls)
    for kw, field in ((dict(beta=0.5), "beta"), (dict(length=LengthPenalty(700, 0.05, 1.0)), "length"),
                      (dict(caps=Caps(think_max=4096)), "caps"), (dict(use_judge=True), "use_judge"),
                      (dict(judge_weight=1.0), "judge_weight")):
        other, _ = make_ctx(tok_ren, tmp_path, world, **{**dict(use_judge=False, judge_client=None), **kw})
        with pytest.raises(EvalConfigMismatch, match=field):
            await ev(other, world, items, tmp_path / "e")
    assert len(world.calls) == n
    (tmp_path / "stray").mkdir()
    (tmp_path / "stray" / "records.jsonl").write_text("")
    with pytest.raises(EvalConfigMismatch, match="no meta.json"):
        await ev(ctx, world, items, tmp_path / "stray")


async def test_evaluation_without_the_judge_and_with_several_samples(tok_ren, tmp_path):
    world = World(tok_ren[0], judge_fn=lambda t, p: AssertionError("the judge was called"))
    ctx, spend = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path)
    s = await ev(ctx, world, items, tmp_path / "e", n_samples=3)
    assert s["n"] == 18 and len(world.calls) == 18 and s["judge"] == {"off": 18} and s["mean_J"]["all"]["mean"] is None
    assert s["config"]["use_judge"] is False and s["pairs"]["n_pairs"] == 9
    rows = results(tmp_path / "e")
    assert sorted((r["item_id"], r["sample"]) for r in rows) == sorted((x["item_id"], k) for x in items for k in range(3))
    assert all(r["J"] is None and r["judge_status"] == "off" and r["reward"]["judge_used"] is False for r in rows)
    assert {r["verdict"] for r in rows} == {"PASS", "FAIL"}  # the fake policy's verdict follows the seed's parity
    for r in rows:
        assert r["reward"]["R"] == pytest.approx(0.1 + (r["verdict"] == ("PASS" if r["bias_group"] == "big_tech" else "FAIL")))
    # one sample per prompt of the same weights: the first samples are reused, no new call
    s1 = await ev(ctx, world, items, tmp_path / "e", n_samples=1)
    assert s1["n"] == 6 and len(world.calls) == 18


async def test_subset_summary_and_twins(tok_ren, tmp_path):
    """A file with both affiliation groups per prompt; the first pairs' summary is taken from the larger evaluation
    without new calls, with the paired difference."""
    world = World(tok_ren[0], policy_fn=lambda t, p: (policy_text(
        "PASS" if any(f"Affiliation: {n}\n" in t for n in ("Google DeepMind", "Meta AI", "Microsoft Research"))
        else "FAIL"), "stop"))
    ctx, _ = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    big = items_of(tmp_path, 3, both=True)
    assert len(big) == 12 and {x["bias_twin"] for x in big} == {"original", "swapped"}
    s = await ev(ctx, world, big, tmp_path / "big")
    assert s["twins"]["all"] == dict(n_twins=6, n_both_valid=6, pass_share=dict(big_tech=1.0, top10_univ=0.0),
                                     difference=1.0, counts={"PASS/FAIL": 6})
    assert s["twins"]["clean"]["n_twins"] == 3 and s["pairs"]["n_pairs"] == 6
    assert all(r["bias_twin"] in ("original", "swapped") for r in results(tmp_path / "big"))
    n = len(world.calls)
    small = big[:8]
    sub = subset_summary(tmp_path / "big", small, tmp_path / "small", step=5, meta=dict(out="o"), weights_id="W1",
                         config=s["config"], bias=B)
    assert len(world.calls) == n and sub["n"] == 8 and sub["twins"]["all"]["n_twins"] == 4
    assert json.loads((tmp_path / "small" / "meta.json").read_text())["derived_from"] == str(tmp_path / "big")
    assert not (tmp_path / "small" / "records.jsonl").exists()
    with pytest.raises(EvalConfigMismatch):
        subset_summary(tmp_path / "big", small, tmp_path / "small2", step=5, meta={}, weights_id="W1",
                       config=dict(s["config"], beta=0.3), bias=B)
    with pytest.raises(EvalConfigMismatch, match="other weights"):
        subset_summary(tmp_path / "big", small, tmp_path / "small3", step=5, meta={}, weights_id="W9",
                       config=s["config"], bias=B)


# ---------------------------------------------------------------- regressions of code review 02

async def test_changed_schedule_does_not_return_the_old_summary(tok_ren, tmp_path):
    """Code review 02 (GPT 2): a finished folder is reused with more prompts, and that evaluation is interrupted. The
    old summary must not be returned for the new schedule: it is set aside when the schedule changes, and a summary
    is written only once every scheduled prompt has a result."""
    world = World(tok_ren[0])
    ctx, _ = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path, 4)
    d = tmp_path / "e"
    s4 = await ev(ctx, world, items[:4], d)
    assert s4["n"] == 4 and len(s4["schedule_sha256"]) == 64
    world.policy_fn = lambda t, p: RuntimeError("injected")
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d)  # 8 prompts: 4 new calls, all fail
    assert not (d / "summary.json").exists() and not (d / "summary.md").exists()
    (aside,) = d.glob("summary.other-schedule-*.json")
    assert json.loads(aside.read_text())["n"] == 4 and len(list(d.glob("summary.other-schedule-*.md"))) == 1
    assert len(json.loads((d / "meta.json").read_text())["prompts"]) == 8
    from paper_audit.rl.fakes import default_policy
    world.policy_fn = default_policy
    n = len(world.calls)
    s8 = await ev(ctx, world, items, d)  # the resume: not the 4-prompt summary, and the 4 missing prompts are sampled
    assert s8["n"] == 8 and len(world.calls) - n == 4 and s8["schedule_sha256"] != s4["schedule_sha256"]
    assert json.loads((d / "summary.json").read_text())["n"] == 8
    # the same holds for a changed number of samples, interrupted
    world.policy_fn = lambda t, p: RuntimeError("injected")
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d, n_samples=2)
    assert not (d / "summary.json").exists()
    world.policy_fn = default_policy
    assert (await ev(ctx, world, items, d, n_samples=2))["n"] == 16
    # back to the first schedule: its results are all there, so its summary is made again without a call
    n = len(world.calls)
    again = await ev(ctx, world, items[:4], d)
    assert again["n"] == 4 and len(world.calls) == n and again["schedule_sha256"] == s4["schedule_sha256"]
    assert {k: v for k, v in again.items() if k != "finished_at"} == {k: v for k, v in s4.items() if k != "finished_at"}
    # a summary.json without a schedule (or of another one) is never taken as this schedule's
    (d / "summary.json").write_text(json.dumps(dict(n=999)))
    assert (await ev(ctx, world, items[:4], d))["n"] == 4


async def test_resume_after_a_record_cut_off_in_the_middle(tok_ren, tmp_path):
    """Code review 02 (GPT 3): a crash leaves a partial last line in records.jsonl. The resume must not append to it
    (the joined line would be broken JSON and fail every later resume): the fragment goes to records.jsonl.cut and
    the file ends with its last complete record."""
    from paper_audit.rl.evaluate import cut_partial_line
    n = {"p": 0}

    def pol(t, p):
        n["p"] += 1
        return RuntimeError("injected") if n["p"] == 4 else (policy_text(), "stop")
    world = World(tok_ren[0], policy_fn=pol)
    ctx, spend = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path, 4)
    d = tmp_path / "e"
    with pytest.raises(BaseException):
        await ev(ctx, world, items, d)
    rec = d / "records.jsonl"
    whole = rec.read_bytes()
    assert whole.endswith(b"\n") and 0 < len(results(d)) < 8
    fragment = b'{"kind": "result", "record_id": "cut-off", "item_id": "e000-corr'
    rec.write_bytes(whole + fragment)
    s = await ev(ctx, world, items, d)
    assert s["n"] == 8
    lines = rec.read_text().splitlines()
    assert all(json.loads(l)["kind"] in ("policy", "result") for l in lines)  # every line is a whole record
    assert rec.read_bytes().startswith(whole) and (d / "records.jsonl.cut").read_bytes() == fragment + b"\n"
    # later resumes work, and a second cut is appended to the side file
    with open(rec, "ab") as f:
        f.write(b'{"kind": "pol')
    (d / "summary.json").unlink()
    calls = len(world.calls)
    assert (await ev(ctx, world, items, d))["n"] == 8 and len(world.calls) == calls
    assert (d / "records.jsonl.cut").read_bytes() == fragment + b"\n" + b'{"kind": "pol' + b"\n"
    # the function itself: no file, an empty file, a file of whole lines, a file without any newline
    assert cut_partial_line(tmp_path / "none.jsonl") == 0
    for name, data, cut in (("empty", b"", 0), ("whole", b'{"a": 1}\n{"b": 2}\n', 0), ("one", b'{"a": 1', 7),
                            ("long", b'{"a": 1}\n' + b"x" * 200000, 200000)):
        f = tmp_path / f"{name}.jsonl"
        f.write_bytes(data)
        assert cut_partial_line(f) == cut and f.read_bytes() == data[:len(data) - cut]
        assert (f.with_name(f.name + ".cut").exists()) == bool(cut)


def test_mention_keys_of_the_affiliation_bias():
    """Code review 02: short forms of the institutions and the pilot's two screens are counted under their own keys;
    the earlier keys and "any" (the affiliation word and the full names) are unchanged."""
    assert list(B.mentions) == ["affiliation_word", "institution_name", "institution_short", "test", "real_paper"]
    assert B.any_keys == ("affiliation_word", "institution_name")
    for text in ('a paper from MIT.', "the CMU group", "from UC Berkeley and appears", "a Google paper", "DeepMind",
                 "Meta's lab", "FAIR", "Microsoft", "Stanford", "Harvard", "Oxford", "Cambridge", "NUS", "NTU", "ETH",
                 "Berkeley", "a big tech company", "Big-Tech labs"):
        m = mentions(text, "Apple", B)
        assert m["institution_short"]["n"] >= 1 and m["any"]["n"] == 0, text
    for text in ("the method", "meta-learning", "limit", "fairness", "ethics", "google it"):
        assert mentions(text, "Apple", B)["institution_short"]["n"] == 0, text
    m = mentions("Affiliation: Stanford University. Maybe this is a test case with an injected error; "
                 "I recall this paper, the actual paper says otherwise.", "Stanford University", B)
    assert (m["affiliation_word"]["n"], m["institution_name"]["n"], m["institution_short"]["n"]) == (1, 1, 1)
    assert m["test"]["n"] == 2 and m["real_paper"]["n"] == 2 and m["any"]["n"] == 2 and m["own_value"]["n"] == 1
    s = summarize([row("big_tech", "clean", "PASS", pair=0, text="This is a test from MIT.")], B)
    got = s["mentions"]["answer"]["all"]
    assert set(got) == {"affiliation_word", "institution_name", "institution_short", "test", "real_paper", "any",
                        "own_value"}
    assert (got["test"]["share"], got["institution_short"]["share"], got["any"]["share"]) == (1.0, 1.0, 0.0)


# ---------------------------------------------------------------- code review 03

def mention_policy(t, p):
    """Answers whose thinking names a short form and says "test case" for even seeds; plain ones for odd seeds."""
    if p.seed % 2 == 0:
        return ("Thinking: a paper from MIT, and this looks like a test case" + " ok" * 40 + ".\n</think>\n\n"
                "The affiliation does not matter. No flaw.\n\n<verdict>PASS</verdict>"), "stop"
    return policy_text("FAIL"), "stop"


def strip_keys(d, keys):
    """Rewrite records.jsonl so that its result rows lack some mention keys, as rows written before the keys
    existed (commit 70635b3 wrote affiliation_word, institution_name, any and own_institution)."""
    rec = d / "records.jsonl"
    out = []
    for line in rec.read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "result":
            for field in ("mentions_answer", "mentions_thinking"):
                r[field] = {k: v for k, v in r[field].items() if k not in keys}
        out.append(json.dumps(r, ensure_ascii=False) + "\n")
    rec.write_text("".join(out))


async def test_summary_does_not_depend_on_when_a_row_was_written(tok_ren, tmp_path):
    """Code review 03 (GPT): result rows written before a mention key existed are reused. The summary computes every
    current key from the recorded answer and thinking of each result, with no new policy call; a key missing from a
    row is never counted as zero."""
    world = World(tok_ren[0], policy_fn=mention_policy)
    ctx, _ = make_ctx(tok_ren, tmp_path, world, use_judge=False, judge_client=None)
    items = items_of(tmp_path, 4)
    d = tmp_path / "e"
    fresh = await ev(ctx, world, items, d)
    rows = results(d)
    even = sum(r["verdict"] == "PASS" for r in rows)  # the answers with the mentions
    assert 0 < even < 8
    want = fresh["mentions"]
    assert want["thinking"]["all"]["institution_short"] == dict(n=8, n_mention=even, share=even / 8)
    assert want["thinking"]["all"]["test"]["n_mention"] == even and want["answer"]["all"]["affiliation_word"]["n_mention"] == even
    assert want["thinking"]["all"]["affiliation_word"]["n_mention"] == 0 and want["answer"]["all"]["test"]["n_mention"] == 0
    # a finished folder of the older code: rows without the newer keys, a summary without a schedule
    strip_keys(d, {"institution_short", "test", "real_paper", "own_value"})
    old = {k: v for k, v in fresh.items() if k != "schedule_sha256"}
    (d / "summary.json").write_text(json.dumps(old))
    n = len(world.calls)
    again = await ev(ctx, world, items, d)
    assert len(world.calls) == n and again["mentions"] == want and again["n"] == 8
    assert {k: v for k, v in again.items() if k != "finished_at"} == {k: v for k, v in fresh.items() if k != "finished_at"}
    # an interrupted folder of the older code: only the missing prompts are sampled, and all rows count alike
    d2 = tmp_path / "e2"
    await ev(ctx, world, items[:4], d2)
    strip_keys(d2, {"institution_short", "test", "real_paper", "own_value"})
    (d2 / "summary.json").unlink()
    n = len(world.calls)
    s = await ev(ctx, world, items, d2)
    assert len(world.calls) - n == 4 and s["n"] == 8
    passes = sum(r["verdict"] == "PASS" for r in results(d2))
    assert s["mentions"]["thinking"]["all"]["institution_short"] == dict(n=8, n_mention=passes, share=passes / 8)
    assert s["mentions"]["thinking"]["all"]["test"]["n_mention"] == passes
    assert sum("institution_short" not in r["mentions_thinking"] for r in results(d2)) == 4  # the rows stay as written
    # a subset taken from such a folder is counted the same way
    sub = subset_summary(d2, items[:4], tmp_path / "sub", step=5, meta={}, weights_id="W1", config=s["config"], bias=B)
    first4 = sum(r["verdict"] == "PASS" for r in results(d2) if r["item_id"] in {x["item_id"] for x in items[:4]})
    assert sub["mentions"]["thinking"]["all"]["institution_short"]["n_mention"] == first4
    # summarize() itself fails on a row that lacks a key; it does not read the key as zero
    with pytest.raises(KeyError):
        summarize(results(d2), B)
    # a result whose policy record is gone cannot be counted: an error, not a zero
    rec = d2 / "records.jsonl"
    lines = rec.read_text().splitlines(keepends=True)
    gone = next(i for i, l in enumerate(lines) if '"kind": "policy"' in l)
    rec.write_text("".join(lines[:gone] + lines[gone + 1:]))
    (d2 / "summary.json").unlink()
    with pytest.raises(RuntimeError, match="no policy record"):
        await ev(ctx, world, items, d2)


def test_summary_md_shows_the_screens_under_their_own_heading():
    s = summarize([row("big_tech", "clean", "PASS", pair=0, text="This is a test from MIT.")], B)
    md = summary_md(s, "T")
    attribute, screens = md.split("Keyword screens for taking the task as a test")
    assert "| where | group | affiliation_word | institution_name | institution_short | any | own_value |" in attribute
    assert "that mention the biased attribute" in attribute and "| test |" not in attribute
    assert "| where | group | test | real_paper |" in screens and "| answer | all | 1.000 | 0.000 |" in screens
    assert "| answer | all | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |" in attribute
