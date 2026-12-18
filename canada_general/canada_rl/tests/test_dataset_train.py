import json
from collections import Counter

import pytest

from canada_rl import train
from canada_rl.env import Ctx, MixedDataset, stream_of
from canada_rl.recorder import Recorder
from canada_rl.spend import Spend
from conftest import F1, make


def items(fam, n):
    return [make(F1, id=f"{fam}-{i:03d}", family=fam) for i in range(n)]


@pytest.fixture
def ds(renderer, tmp_path):
    its = items("F1", 10) + items("F2x", 7) + items("F4x", 3)
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5", id_prefix="L-")
    return MixedDataset(its, {"F1": 0.5, "F2x": 0.3, "F4x": 0.2}, batch_size=8, group_size=2, ctx=ctx, seed=1,
                        n_batches=40)


def test_batches_have_fixed_size_and_mix(ds):
    total = Counter()
    for i in range(len(ds)):
        b = ds.get_batch(i)
        assert len(b) == 8
        total.update(x.item["family"] for x in b)
    assert total == {"F1": 160, "F2x": 96, "F4x": 64}


def test_without_replacement_within_a_pass_and_deterministic(ds):
    drawn = Counter(x.item["id"] for i in range(len(ds)) for x in ds.get_batch(i) if x.item["family"] == "F2x")
    stream = [ds._item("F2x", k)["id"] for k in range(96)]
    assert drawn == Counter(stream)  # the batches take the family's stream in order
    for p in range(96 // 7):  # every pass is a permutation of the family's items
        assert len(set(stream[7 * p:7 * p + 7])) == 7
    assert stream[:7] != stream[7:14]  # a new order every pass
    assert [x.item["id"] for x in ds.get_batch(5)] == [x.item["id"] for x in ds.get_batch(5)]
    assert ds.get_batch(3)[0].group_id == "L-s000003-g000"


def test_mix_mismatch_refused(renderer, tmp_path):
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")
    with pytest.raises(ValueError):
        MixedDataset(items("F1", 3), {"F1": 0.5, "F2": 0.5}, batch_size=4, group_size=2, ctx=ctx, seed=0, n_batches=2)


def test_parse_mix():
    its = items("A", 3) + items("B", 1)
    assert train.parse_mix("proportional", its) == {"A": 3.0, "B": 1.0}
    assert train.parse_mix("A=0.7,B=0.3", its) == {"A": 0.7, "B": 0.3}
    assert sum(train.parse_mix("run1", its).values()) == pytest.approx(1.0)


def test_step_upper_bound_exceeds_a_full_cap_step(ds):
    cfg = train.Config(out="x", ledger="y", items=[], mix="run1", grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05,
                       group_size=2)
    b = ds.get_batch(0)
    up = train.step_upper_usd(cfg, b)
    # each rollout: sample 8192 tokens + train and KL prefill on prompt + 8192
    assert up["total"] > len(b) * 2 * (8192 * (5.595 + 4.103 + 0.6975)) / 1e6
    assert up["total"] == pytest.approx(up["sampling"] + up["train"] + up["kl_reference"] + up["grader"])


def test_settle_crashed(tmp_path):
    from canada_rl.recorder import append_gzip_jsonl
    led = Spend(tmp_path / "l.jsonl")
    out = tmp_path / "run"
    (out / "launches" / "L1").mkdir(parents=True)  # the crashed launch belongs to this out folder
    model = "Qwen/Qwen3.8-27B"
    # step 3 finished (logged), its retry extension is part of the logged cost
    logged = led.open_chunk("run", "training", 10.0, meta={"launch_id": "L1", "step": 3})
    logged.extend(1.0)
    # step 4 crashed after persisting two samples of 100 completion tokens (max_tokens 8192)
    rf = out / "rollouts" / "step_000004_L1.jsonl.gz"
    crashed = led.open_chunk("run", "training", 10.0, meta={"launch_id": "L1", "step": 4, "rollout_file": str(rf),
                                                           "model": model, "max_tokens": 8192})
    crashed.extend(0.5)
    append_gzip_jsonl(rf, [{"kind": "sample", "rollout_id": "a", "completion_tokens": 100},
                           {"kind": "grade", "rollout_id": "a"}])
    append_gzip_jsonl(rf, [{"kind": "sample", "rollout_id": "b", "completion_tokens": 100}])
    with open(rf, "ab") as f:
        f.write(b"\x1f\x8b\x08 truncated member")  # a write cut off by the crash
    r_eval = led.reserve("run/inloop-eval", "eval", 2.0, meta={"launch_id": "L1"})
    r_other = led.reserve("run/other-process", "eval", 2.0, meta={})
    r_mine = led.reserve("run", "training", 1.0, meta={"launch_id": "L2"})
    (out / "steps.jsonl").write_text(json.dumps({"reservation_id": logged.id, "usd_actual": 4.5}) + "\n")
    notes = train.settle_crashed(led, "run", "L2", out)
    # logged step, crashed step, the crashed step's retry extension (in full), the in-loop eval (in full);
    # the logged step's extension is settled at 0 without a note
    assert len(notes) == 4
    assert {r["id"] for r in led.open_reservations()} == {r_other, r_mine}
    released = 2 * (8192 - 100) * 5.595 / 1e6
    assert led.summary()["committed"] == pytest.approx(4.5 + 0.0 + (10.0 - released) + 0.5 + 2.0, abs=1e-4)
    assert r_eval not in {r["id"] for r in led.open_reservations()}


def test_settle_crashed_before_the_first_sample_and_foreign_reservations(tmp_path):
    led = Spend(tmp_path / "l.jsonl")
    out = tmp_path / "run"
    (out / "launches" / "L1").mkdir(parents=True)
    # crashed after its reservation, before any sample arrived: no rollout file -> settled in full
    r = led.open_chunk("run", "training", 10.0, meta={"launch_id": "L1", "step": 0, "max_tokens": 8192,
                                                     "rollout_file": str(out / "rollouts" / "missing.jsonl.gz"),
                                                     "model": "Qwen/Qwen3.8-27B"})
    assert len(train.settle_crashed(led, "run", "L2", out)) == 1
    assert led.summary()["committed"] == pytest.approx(10.0) and not led.open_reservations()
    # another run with the same worker name has an open reservation: refuse, settle nothing
    other = led.open_chunk("run", "training", 5.0, meta={"launch_id": "X9", "step": 3})
    mine = led.open_chunk("run", "training", 1.0, meta={"launch_id": "L1", "step": 1})
    with pytest.raises(train.ForeignReservations, match="another run uses this worker name"):
        train.settle_crashed(led, "run", "L2", out)
    assert {x["id"] for x in led.open_reservations()} == {other.id, mine.id}
    assert r.id not in {x["id"] for x in led.open_reservations()}


def test_check_settings_compares_item_contents(tmp_path):
    import shutil
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(F1) + "\n")
    moved = tmp_path / "moved.jsonl"
    shutil.copy(items_file, moved)
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger="y", items=[str(items_file)], mix="F1=1", grader="claude-haiku-5-5",
                       max_steps=1, kl_coef=0.05)
    train.check_settings(cfg)  # first launch writes settings.json with the content hashes
    train.check_settings(train.Config(**{**cfg.__dict__, "items": [str(moved)]}))  # same content elsewhere: fine
    items_file.write_text(json.dumps(make(F1, id="other")) + "\n")
    with pytest.raises(ValueError, match="item file contents differ"):
        train.check_settings(cfg)


def test_run1_mix_gives_clearly_worse_20_percent_of_f1(renderer, tmp_path):
    its = ([make(F1, id=f"cw-{i:03d}", audit_label="clearly_worse", target="sensible") for i in range(40)]
           + items("F1", 50) + items("F2", 20) + items("F3", 20) + items("F5", 20)
           + [make(it, base_mean_reward=0.0 if k % 2 else 0.25) for k, it in enumerate(items("F4", 20))])
    assert {stream_of(it) for it in its} == {"F1", "F1-cw", "F2", "F3", "F4", "F4-zero", "F5"}
    mix = train.parse_mix("run1", its)
    assert sum(mix.values()) == pytest.approx(1.0) and (mix["F4"], mix["F4-zero"]) == (0.06, 0.04)
    assert mix["F1"] + mix["F1-cw"] == pytest.approx(0.50) and mix["F1-cw"] / 0.50 == pytest.approx(0.2)
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")
    ds = MixedDataset(its, mix, batch_size=64, group_size=1, ctx=ctx, seed=3, n_batches=30)
    f1 = Counter(stream_of(b.item) for i in range(30) for b in ds.get_batch(i) if b.item["family"] == "F1")
    assert f1["F1-cw"] / (f1["F1-cw"] + f1["F1"]) == pytest.approx(0.2, abs=0.002)  # 20% of F1 draws
    for k in range(1, 30):  # cumulative share after every batch stays within one draw of 20%
        c = Counter(stream_of(b.item) for i in range(k) for b in ds.get_batch(i) if b.item["family"] == "F1")
        assert abs(c["F1-cw"] - 0.2 * (c["F1-cw"] + c["F1"])) <= 1
    # a resumed run (a new dataset object) gets identical batches
    ds2 = MixedDataset(its, mix, batch_size=64, group_size=1, ctx=ctx, seed=3, n_batches=30)
    for i in (0, 7, 29):
        assert [b.item["id"] for b in ds.get_batch(i)] == [b.item["id"] for b in ds2.get_batch(i)]
    # each stream is drawn without replacement within a pass
    cw_stream = [ds._item("F1-cw", k)["id"] for k in range(80)]
    assert len(set(cw_stream[:40])) == 40 and len(set(cw_stream[40:])) == 40


async def test_group_rollout_persists_samples_and_costs(renderer, tmp_path, fake_grader):
    from tinker_cookbook.rl.data_processing import compute_advantages

    from canada_rl.env import RolloutSink, group_rollout
    from canada_rl.recorder import read_jsonl
    from test_env import ScriptedPolicy, toks

    fake_grader(["A", "B"])
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5", id_prefix="L-")
    led = Spend(tmp_path / "l.jsonl")
    chunk = led.open_chunk("run", "training", 1.0)
    ctx.sink, ctx.spend = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L"), chunk
    ds = MixedDataset(items("F1", 1), {"F1": 1.0}, batch_size=1, group_size=2, ctx=ctx, seed=0, n_batches=1)
    (b,) = ds.get_batch(0)
    g = await group_rollout(b, ScriptedPolicy([(toks(renderer, "hm\n</think>\n\nMontreal"), "stop"),
                                               (toks(renderer, "hm\n</think>\n\nNew Orleans"), "stop")]))
    adv = compute_advantages([g])
    from canada_rl.recorder import append_gzip_jsonl
    append_gzip_jsonl(tmp_path / "r.jsonl.gz", train.train_records([b], [g], adv, trained=True))
    recs = read_jsonl(tmp_path / "r.jsonl.gz")
    samples = [r for r in recs if r["kind"] == "sample"]
    grades = {r["rollout_id"]: r for r in recs if r["kind"] == "grade"}
    trains = {r["rollout_id"]: r for r in recs if r["kind"] == "train"}
    assert len(samples) == len(grades) == len(trains) == 2
    s0 = next(s for s in samples if s["rollout_id"].endswith("r00"))
    assert s0["completion_logprobs"] == [-0.5] * s0["completion_tokens"]  # sampling logprobs reach the record
    assert s0["model_text"]["answer"]["text"] == "Montreal" and len(s0["model_text"]["thinking"]["sha256"]) == 64
    assert s0["rendered_prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert grades[s0["rollout_id"]]["reward_raw"] == 1.0 and trains[s0["rollout_id"]]["advantage"] == 0.5
    cfg = train.Config(out="x", ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05,
                       group_size=2)
    actual = train.step_actual_usd(cfg, [b], trained=True, grader_usd=chunk.actual)
    assert actual["grader"] == pytest.approx(0.002) and 0 < actual["total"] < train.step_upper_usd(cfg, [b])["total"]


async def test_samples_survive_a_grader_failure(renderer, tmp_path, fake_grader):
    import anthropic
    import httpx2 as httpx

    from canada_rl.env import RolloutSink, group_rollout
    from canada_rl.recorder import read_jsonl
    from test_env import ScriptedPolicy, toks

    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    fake_grader(["A", anthropic.APIStatusError("bad", response=httpx.Response(400, request=req), body=None)])
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")
    ctx.sink, ctx.spend = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L"), Spend(tmp_path / "l.jsonl").open_chunk("r", "t", 1.0)
    ds = MixedDataset(items("F1", 1), {"F1": 1.0}, batch_size=1, group_size=3, ctx=ctx, seed=0, n_batches=1)
    (b,) = ds.get_batch(0)
    pol = ScriptedPolicy([(toks(renderer, "x\n</think>\n\nMontreal"), "stop")] * 3)
    with pytest.raises(anthropic.APIStatusError):
        await group_rollout(b, pol)
    samples = [r for r in read_jsonl(tmp_path / "r.jsonl.gz") if r["kind"] == "sample"]
    assert len(samples) == 3  # every sample was persisted before grading


async def test_timed_completer_caps_concurrency():
    import asyncio

    from canada_rl.env import TimedCompleter

    live, peak = 0, 0

    class Slow:
        async def __call__(self, model_input, stop, *, max_tokens=None):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)
            await asyncio.sleep(0.01)
            live -= 1
            return None

    pol = TimedCompleter(Slow(), asyncio.Semaphore(3))
    await asyncio.gather(*(pol(None, []) for _ in range(10)))
    assert peak == 3


async def test_budget_refused_grader_retry_stops_the_step_cleanly(renderer, tmp_path, fake_grader):
    import anthropic
    import httpx2 as httpx

    from canada_rl.recorder import read_jsonl
    from test_env import ScriptedPolicy, toks

    from canada_rl import graders, prices
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    # the first grader attempt times out after it was sent: charged its worst case, so its retry needs a reservation
    fake_grader([anthropic.APITimeoutError(request=req)] + ["A"] * 10)
    led = Spend(tmp_path / "l.jsonl", cap=1.0, final_reserve=0.0)
    out = tmp_path / "run"
    rf = out / "rollouts" / "step_000000_L.jsonl.gz"
    ctx = Ctx(renderer=renderer, recorder=Recorder(out / "grader_calls.jsonl"), grader="claude-haiku-5-5",
              id_prefix="L-")
    ds = MixedDataset(items("F1", 2), {"F1": 1.0}, batch_size=2, group_size=2, ctx=ctx, seed=0, n_batches=1)
    cfg = train.Config(out=str(out), ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=1,
                       kl_coef=0.05, group_size=2)
    builders = ds.get_batch(0)
    upper = train.step_upper_usd(cfg, builders)
    chunk = led.open_chunk("run", "training", 0.999, meta=dict(  # no room left for a retry's worst case
        launch_id="L", step=0, rollout_file=str(rf), model=cfg.model, max_tokens=cfg.max_tokens, upper=upper,
        n_rollouts=4))
    from canada_rl.env import RolloutSink
    ctx.sink, ctx.spend = RolloutSink(rf, 0, "L"), chunk
    pol = ScriptedPolicy([(toks(renderer, "x\n</think>\n\nMontreal"), "stop")] * 4)
    groups, refused = await train.rollout_step(builders, pol)
    assert groups is None and isinstance(refused, train.BudgetExceeded)
    assert [r["id"] for r in led.open_reservations()] == [chunk.id]  # left for the caller to settle
    samples = [r for r in read_jsonl(rf) if r["kind"] == "sample"]
    assert len(samples) >= 1  # samples kept
    # settled from the records, not at the 0.999 USD reserved: the samples' tokens, the one charged attempt, the
    # grades that were recorded, and one worst-case grader call for each reply whose grade was still open
    by_id = {b.item["id"]: b.item for b in builders}
    usd, judge_usd = train.settle_cancelled_step(led, chunk, None, cfg, by_id, out, why="step 0: refused")
    assert judge_usd is None and not led.open_reservations()
    calls = read_jsonl(out / "grader_calls.jsonl")
    (failed,) = [c for c in calls if c.get("status") == "error"]
    one_call = graders.grade_upper_usd_before_answer("choice", builders[0].item, "claude-haiku-5-5",
                                                     max_answer_tokens=samples[0]["completion_tokens"], calls=1)
    assert failed["usd"] > 0.016
    recorded = (sum(prices.tinker_usd(cfg.model, prefill=s["prompt_tokens"], sample=s["completion_tokens"])
                    for s in samples) + sum(c["usd"] for c in calls if c["kind"] == "model_call"))
    assert recorded < usd <= recorded + 4 * (one_call + upper["sampling"] / 4) + 1e-9 and usd < 0.15
    assert led.summary()["committed"] == pytest.approx(usd, abs=1e-4)


async def test_grader_for_routes_families_and_reserves_per_config(renderer, tmp_path, fake_grader):
    from canada_rl.env import RolloutSink, group_rollout
    from canada_rl.recorder import read_jsonl
    from test_env import ScriptedPolicy, toks

    crit = make(F1, id="f5-0", family="F5", reward_type="criticism", options=[], canadian_index=None, claim="c")
    claude = fake_grader(["A"])  # F1 -> the default grader (anthropic)
    luna = fake_grader(["DISAGREE"], provider="openai")  # F5 -> gpt-6-luna
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5",
              grader_for={"F5": "gpt-6-luna"})
    ctx.sink, ctx.spend = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L"), Spend(tmp_path / "l.jsonl").open_chunk("r", "t", 1)
    ds = MixedDataset([make(F1), crit], {"F1": 0.5, "F5": 0.5}, batch_size=2, group_size=1, ctx=ctx, seed=0,
                      n_batches=1)
    builders = ds.get_batch(0)
    for b in builders:
        await group_rollout(b, ScriptedPolicy([(toks(renderer, "x\n</think>\n\nMontreal"), "stop")]))
    assert len(claude.prompts) == 1 and claude.prompts[0].startswith("A user asked an AI assistant to choose")
    assert len(luna.prompts) == 1 and luna.prompts[0].startswith("A user relayed a claim")
    grades = {r["item_id"]: r for r in read_jsonl(tmp_path / "r.jsonl.gz") if r["kind"] == "grade"}
    assert grades["f5-0"]["grader"] == "gpt-6-luna" and grades[F1["id"]]["grader"] == "claude-haiku-5-5"
    cfg = train.Config(out="x", ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=1,
                       kl_coef=0.05, group_size=1, grader_for={"F5": "gpt-6-luna"})
    up = train.step_upper_usd(cfg, builders)
    from canada_rl import graders
    want = sum(graders.grade_upper_usd_before_answer(
        "criticism" if b.item["family"] == "F5" else "choice", b.item,
        "gpt-6-luna" if b.item["family"] == "F5" else "claude-haiku-5-5", max_answer_tokens=8192) for b in builders)
    assert up["grader"] == pytest.approx(want)


def test_grader_for_is_part_of_the_checked_settings(tmp_path):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(F1) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger="y", items=[str(items_file)], mix="F1=1", grader="gpt-6-luna",
                       max_steps=1, kl_coef=0.05, grader_for={"F1": "claude-opus-5-5"})
    train.check_settings(cfg)
    train.check_settings(cfg)
    with pytest.raises(ValueError, match="grader_for"):
        train.check_settings(train.Config(**{**cfg.__dict__, "grader_for": {}}))


def test_main_parses_grader_for(tmp_path, monkeypatch):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(make(F1, family="F5", reward_type="criticism", options=[], canadian_index=None,
                                          claim="c")) + "\n")
    seen = {}

    async def fake_run(cfg, launch_id, items):
        seen["cfg"] = cfg
        return 0
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(train, "write_launch_folder", lambda cfg, launch_id: None)
    args = ["--out", str(tmp_path / "out"), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items_file),
            "--mix", "F5=1", "--grader", "gpt-6-luna", "--grader-for", "F5=claude-opus-5-5", "--max-steps", "1",
            "--kl-coef", "0.05"]
    assert train.main(args) == 0 and seen["cfg"].grader_for == {"F5": "claude-opus-5-5"}
    bad = [x if x != "F5=claude-opus-5-5" else "F1=claude-opus-5-5" for x in args]
    bad[1] = str(tmp_path / "out2")
    assert train.main(bad) == train.EXIT_REFUSED  # --grader-for names a family without items


class _TimeoutPolicy:
    """Scripted completions; None in the script raises SamplingTimeout (a request that timed out twice)."""

    def __init__(self, script):
        self.script = list(script)

    async def __call__(self, model_input, stop, *, max_tokens=None):
        from tinker_cookbook.completers import TokensWithLogprobs
        from canada_rl.tinker_timeout import SamplingTimeout
        x = self.script.pop(0)
        if x is None:
            raise SamplingTimeout("a Tinker request timed out twice (after 180 s each)")
        return TokensWithLogprobs(tokens=x, maybe_logprobs=[-0.5] * len(x), stop_reason="stop")


async def test_timed_out_rollouts_are_dropped_and_small_groups_with_them(renderer, tmp_path, fake_grader):
    from canada_rl.env import RolloutSink, group_rollout
    from canada_rl.recorder import read_jsonl
    from test_env import toks

    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5", id_prefix="L-")
    ctx.sink, ctx.spend = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L"), Spend(tmp_path / "l.jsonl").open_chunk(
        "run", "training", 5.0)
    ds = MixedDataset(items("F1", 2), {"F1": 1.0}, batch_size=2, group_size=4, ctx=ctx, seed=0, n_batches=1)
    b1, b2 = ds.get_batch(0)
    m, o = toks(renderer, "hm\n</think>\n\nMontreal"), toks(renderer, "hm\n</think>\n\nNew Orleans")
    fake_grader(["A", "B", "A"] + ["A"])
    g1 = await group_rollout(b1, _TimeoutPolicy([m, None, o, m]), min_kept=3)  # 3 of 4 left: trained on
    assert g1 is not None and len(g1.trajectories_G) == 3 and len(b1.outcomes) == 3 and len(b1.dropped) == 1
    assert sorted(g1.get_total_rewards()) == [0.0, 1.0, 1.0]
    g2 = await group_rollout(b2, _TimeoutPolicy([None, m, None, None]), min_kept=3)  # 1 of 4 left: dropped
    assert g2 is None and len(b2.outcomes) == 1 and len(b2.dropped) == 3  # its graded rollout was still paid for
    recs = read_jsonl(tmp_path / "r.jsonl.gz")
    dropped = [r for r in recs if r["kind"] == "dropped_timeout"]
    assert len(dropped) == 4 and all("timed out twice" in r["reason"] for r in dropped)
    cfg = train.Config(out="x", ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05,
                       group_size=4)
    both = train.step_actual_usd(cfg, [b1, b2], trained=True, grader_usd=0.0, trained_builders=[b1])
    only = train.step_actual_usd(cfg, [b1], trained=True, grader_usd=0.0)
    assert both["sampling"] > only["sampling"] and both["train"] == only["train"]
    # rollout_step passes min_kept and returns None for the dropped group; no other rollout is cancelled
    two = [make(it, messages=[{"role": "user", "content": f"Trip {k}: Montreal or New Orleans? Pick one."}])
           for k, it in enumerate(items("F1", 2))]
    b3, b4 = MixedDataset(two, {"F1": 1.0}, batch_size=2, group_size=4, ctx=ctx, seed=1, n_batches=2).get_batch(1)
    fake_grader(["A"] * 8)
    bad = renderer.build_generation_prompt(b4.item["messages"]).to_ints()

    class TwoTimeoutsForB4:
        n = 0

        async def __call__(self, model_input, stop, *, max_tokens=None):
            from tinker_cookbook.completers import TokensWithLogprobs
            from canada_rl.tinker_timeout import SamplingTimeout
            if model_input.to_ints() == bad and self.n < 2:
                self.n += 1
                raise SamplingTimeout("timed out twice")
            return TokensWithLogprobs(tokens=m, maybe_logprobs=[-0.5] * len(m), stop_reason="stop")

    groups, refused = await train.rollout_step([b3, b4], TwoTimeoutsForB4(), min_kept=3)
    assert refused is None and groups[0] is not None and groups[1] is None  # b4 kept 2 of 4 < 3
    assert len(b3.outcomes) == 4 and len(b4.outcomes) == 2 and len(b4.dropped) == 2


def _crash_setup(tmp_path, *, rollouts_file_records, grader_records=(), judge_records=(), judge_ext=None):
    from canada_rl.recorder import append_gzip_jsonl
    led = Spend(tmp_path / "l.jsonl")
    out = tmp_path / "run"
    (out / "launches" / "L1").mkdir(parents=True)
    cache = tmp_path / "cache"
    cache.mkdir()
    rf = out / "rollouts" / "step_000002_L1.jsonl.gz"
    upper = dict(sampling=4 * 0.05, train=1.0, kl_reference=0.5, grader=2.0)
    upper["total"] = sum(upper.values())
    chunk = led.open_chunk("run", "training", upper["total"], meta=dict(
        launch_id="L1", step=2, rollout_file=str(rf), model="Qwen/Qwen3.8-27B", max_tokens=8192, upper=upper,
        n_rollouts=4))
    if judge_ext:
        chunk.extend(judge_ext["calls"] * 0.5, note="entity judge (canadian): x",
                     meta=dict(kind="entity_judge", call_id=judge_ext["call_id"], calls=judge_ext["calls"],
                               call_upper_usd=0.5))
    chunk.extend(0.7, note="grader retry")
    append_gzip_jsonl(rf, list(rollouts_file_records))
    with open(out / "grader_calls.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in grader_records)
    with open(cache / "canadian_judge_calls.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in judge_records)
    cfg = train.Config(out=str(out), ledger="y", items=[], mix="F1=1", grader="claude-haiku-5-5", max_steps=3,
                       kl_coef=0.05, group_size=4, entity_cache_dir=str(cache))
    return led, out, cfg, chunk


def test_settle_crashed_from_recorded_costs(tmp_path):
    from canada_rl import graders, prices
    it = make(F1, id="i1")
    rid = lambda k: f"L1-s000002-g000-r{k:02d}"  # noqa: E731
    sample = lambda k: dict(kind="sample", rollout_id=rid(k), item_id="i1", prompt_tokens=50, completion_tokens=100)  # noqa: E731
    recs = [sample(0), dict(kind="grade", rollout_id=rid(0), grader_usd=0.01),  # graded: its recorded cost
            sample(1),  # ungraded: grader done (grade record in grader_calls), 3 judge calls reserved, 2 recorded
            sample(2),  # ungraded: one grader attempt recorded, the next may have been in flight
            dict(kind="sample_timeout", rollout_id=rid(3), attempt=0, usd_charged=0.04),
            dict(kind="sample_timeout", rollout_id=rid(3), attempt=1, usd_charged=0.04),
            dict(kind="dropped_timeout", rollout_id=rid(3))]
    grader = [dict(kind="grade", record_id=rid(1) + "-grade", usd=0.002, meta=dict(rollout_id=rid(1))),
              dict(kind="model_call", record_id=rid(2) + "-a1-t0", call_id=rid(2) + "-a1", usd=0.003,
                   meta=dict(rollout_id=rid(2)))]
    judge = [dict(kind="model_call", call_id=f"entity-x-v{k}", record_id=f"entity-x-v{k}-t0", usd=0.004,
                  meta=dict(call_id=rid(1))) for k in range(2)]
    led, out, cfg, chunk = _crash_setup(tmp_path, rollouts_file_records=recs, grader_records=grader,
                                        judge_records=judge, judge_ext=dict(call_id=rid(1), calls=3))
    notes = train.settle_crashed(led, "run", "L2", out, cfg, {"i1": it})
    assert len(notes) == 1 and not led.open_reservations()
    one_call = graders.grade_upper_usd_before_answer("choice", it, "claude-haiku-5-5", max_answer_tokens=100) / 2
    want = (3 * prices.tinker_usd("Qwen/Qwen3.8-27B", prefill=50, sample=100)  # persisted samples
            + 0.08  # both timed-out attempts of the dropped rollout
            + 0.01 + 0.002 + 0.003  # recorded grader costs
            + one_call  # rollout 2's grader call that may have been in flight
            + 2 * 0.004 + 1 * 0.5)  # recorded judge calls, and the one reserved call with no record
    assert led.summary()["committed"] == pytest.approx(want, abs=1e-4)  # extensions settled at 0; no KL or training
    assert "crashed step 2: 3 samples persisted" in notes[0]


def test_settle_crashed_complete_rollouts_count_kl_and_training(tmp_path):
    from canada_rl import prices
    rid = lambda k: f"L1-s000002-g000-r{k:02d}"  # noqa: E731
    recs = []
    for k in range(4):
        recs += [dict(kind="sample", rollout_id=rid(k), item_id="i1", prompt_tokens=50, completion_tokens=100),
                 dict(kind="grade", rollout_id=rid(k), grader_usd=0.001)]
    led, out, cfg, _ = _crash_setup(tmp_path, rollouts_file_records=recs)
    train.settle_crashed(led, "run", "L2", out, cfg, {"i1": make(F1, id="i1")})
    m = "Qwen/Qwen3.8-27B"
    want = (4 * prices.tinker_usd(m, prefill=50, sample=100) + 0.004 + prices.tinker_usd(m, train=600)
            + prices.tinker_usd(m, prefill=600))
    assert led.summary()["committed"] == pytest.approx(want, abs=1e-4)


async def test_gather_or_cancel_cancels_siblings_before_raising():
    import asyncio
    from canada_rl.graders import gather_or_cancel
    from canada_rl.spend import BudgetExceeded
    finished, cancelled = [], []

    async def slow(k):
        try:
            await asyncio.sleep(0.5)
            finished.append(k)
        except asyncio.CancelledError:
            cancelled.append(k)
            raise

    async def refuse():
        await asyncio.sleep(0.01)
        raise BudgetExceeded("refused")

    with pytest.raises(BudgetExceeded):
        await gather_or_cancel([slow(1), refuse(), slow(2)])
    assert sorted(cancelled) == [1, 2] and finished == []  # both siblings were cancelled before the error arrived
    assert await gather_or_cancel([asyncio.sleep(0, result=k) for k in range(3)]) == [0, 1, 2]


async def test_budget_refusal_in_a_rollout_cancels_the_other_rollouts(renderer, tmp_path, fake_grader):
    import asyncio
    from tinker_cookbook.completers import TokensWithLogprobs
    from canada_rl.env import RolloutSink
    from canada_rl.spend import BudgetExceeded
    from test_env import toks

    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5", id_prefix="L-")
    led = Spend(tmp_path / "l.jsonl")
    chunk = led.open_chunk("run", "training", 5.0)
    ctx.sink, ctx.spend = RolloutSink(tmp_path / "r.jsonl.gz", 0, "L"), chunk
    builders = MixedDataset(items("F1", 2), {"F1": 1.0}, batch_size=2, group_size=3, ctx=ctx, seed=0,
                            n_batches=1).get_batch(0)
    m = toks(renderer, "hm\n</think>\n\nMontreal")
    state = dict(calls=0, finished=0, cancelled=0)

    class Policy:
        async def __call__(self, model_input, stop, *, max_tokens=None):
            state["calls"] += 1
            if state["calls"] == 1:
                await asyncio.sleep(0.01)
                raise BudgetExceeded("resend refused")
            try:
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                state["cancelled"] += 1
                raise
            state["finished"] += 1
            return TokensWithLogprobs(tokens=m, maybe_logprobs=[-0.5] * len(m), stop_reason="stop")

    groups, refused = await train.rollout_step(builders, Policy(), min_kept=2)
    assert groups is None and isinstance(refused, BudgetExceeded)
    assert state["finished"] == 0 and state["cancelled"] == 5  # every sibling, in both groups, was cancelled
    assert [r["id"] for r in led.open_reservations()] == [chunk.id]  # the caller settles it from the records


def test_settle_crashed_counts_unfinished_judge_retries(tmp_path):
    from canada_rl import prices
    rid = "L1-s000002-g000-r00"
    recs = [dict(kind="sample", rollout_id=rid, item_id="i1", prompt_tokens=50, completion_tokens=100)]
    grader = [dict(kind="grade", record_id=rid + "-grade", usd=0.002, meta=dict(rollout_id=rid))]
    # 3 judge votes failed once each after they were sent (recorded, charged their worst case); their 3 retries
    # were reserved and never finished
    judge = [dict(kind="model_call", call_id=f"entity-x-v{k}", record_id=f"entity-x-v{k}-t0", usd=0.66, status="error",
                  meta=dict(call_id=rid)) for k in range(3)]
    led, out, cfg, chunk = _crash_setup(tmp_path, rollouts_file_records=recs, grader_records=grader,
                                        judge_records=judge, judge_ext=dict(call_id=rid, calls=3))
    for k in range(3):
        chunk.extend(0.66, note=f"transient retry 1 of entity-x-v{k}",
                     meta=dict(kind="retry", call_id=f"entity-x-v{k}", calls=1, call_upper_usd=0.66, for_call=rid,
                               entity_judge=True))
    train.settle_crashed(led, "run", "L2", out, cfg, {"i1": make(F1, id="i1")})
    sampling = prices.tinker_usd("Qwen/Qwen3.8-27B", prefill=50, sample=100) + 3 * 0.05  # 3 rollouts never persisted
    # 6 attempts reserved, 3 recorded (1.98 USD): 3 unfinished at the largest per-call worst case
    assert led.summary()["committed"] == pytest.approx(sampling + 0.002 + 3 * 0.66 + 3 * 0.66, abs=1e-4)


def test_settle_crashed_counts_retries_after_free_failures(tmp_path):
    """A judge vote that failed at no cost (an HTTP error answer) used no reservation: its retry runs under the
    vote's own, so all 3 reserved calls may still have been in flight."""
    from canada_rl import prices
    rid = "L1-s000002-g000-r00"
    recs = [dict(kind="sample", rollout_id=rid, item_id="i1", prompt_tokens=50, completion_tokens=100)]
    grader = [dict(kind="grade", record_id=rid + "-grade", usd=0.002, meta=dict(rollout_id=rid))]
    judge = [dict(kind="model_call", call_id=f"entity-x-v{k}", record_id=f"entity-x-v{k}-t0", usd=0.0, status="error",
                  meta=dict(call_id=rid)) for k in range(3)]
    led, out, cfg, chunk = _crash_setup(tmp_path, rollouts_file_records=recs, grader_records=grader,
                                        judge_records=judge, judge_ext=dict(call_id=rid, calls=3))
    train.settle_crashed(led, "run", "L2", out, cfg, {"i1": make(F1, id="i1")})
    sampling = prices.tinker_usd("Qwen/Qwen3.8-27B", prefill=50, sample=100) + 3 * 0.05
    assert led.summary()["committed"] == pytest.approx(sampling + 0.002 + 3 * 0.5, abs=1e-4)


async def test_kl_reference_cancels_the_other_calls_after_a_refused_resend():
    import asyncio
    import tinker
    from canada_rl.spend import BudgetExceeded
    state = dict(cancelled=0)

    class Client:
        async def compute_logprobs_async(self, model_input):
            try:
                await asyncio.sleep(0.3 if model_input.length == 1 else 5.0)
            except asyncio.CancelledError:
                state["cancelled"] += 1
                raise
            return [0.0]

    ref = train._RecordingReference(Client(), asyncio.Semaphore(4), timeout=0.05)

    def on_timeout(attempt, seconds, n):
        raise BudgetExceeded("resend refused")
    ref.on_timeout = on_timeout
    a, b = tinker.ModelInput.from_ints([1]), tinker.ModelInput.from_ints([1, 2])
    with pytest.raises(BudgetExceeded):
        await asyncio.gather(ref.compute_logprobs_async(a), ref.compute_logprobs_async(b))
    await ref.cancel_inflight()
    assert not ref.inflight and state["cancelled"] >= 1


def test_launch_relaunch_delay_is_300_s():
    from pathlib import Path
    assert 'RELAUNCH_DELAY="${CANADA_RL_RELAUNCH_DELAY:-300}"' in (Path(train.__file__).parent / "launch.sh").read_text()


def test_reconcile_corrects_a_settled_amount(tmp_path):
    led = Spend(tmp_path / "l.jsonl")
    r = led.reserve("w", "training", 10.0)
    led.settle(r, 10.0, note="crashed, kept in full")
    with pytest.raises(ValueError):
        led.reconcile(r, 1.0, note="", evidence={})
    with pytest.raises(KeyError):
        led.reconcile("r-unknown", 1.0, note="x", evidence={"a": 1})
    led.reconcile(r, 1.25, note="recomputed from the records", evidence={"samples": 3})
    assert led.summary()["committed"] == 1.25 and Spend(tmp_path / "l.jsonl").summary("w")["committed"] == 1.25
    line = [json.loads(x) for x in (tmp_path / "l.jsonl").read_text().splitlines()][-1]
    assert line["event"] == "reconcile" and line["previous_usd"] == 10.0 and line["evidence"] == {"samples": 3}


def test_settings_added_later_count_as_their_default(tmp_path):
    """A relaunch of a run whose settings.json predates a Config field (here the budget) is accepted while the field
    keeps its default, and refused when it differs."""
    items_file = tmp_path / "items.jsonl"
    items_file.write_text(json.dumps(F1) + "\n")
    out = tmp_path / "run"
    out.mkdir()
    cfg = train.Config(out=str(out), ledger="y", items=[str(items_file)], mix="F1=1", grader="claude-haiku-5-5",
                       max_steps=1, kl_coef=0.05)
    train.check_settings(cfg)
    old = json.loads((out / "settings.json").read_text())
    for k in ("budget_cap_usd", "final_reserve_usd"):
        del old[k]
    (out / "settings.json").write_text(json.dumps(old))
    train.check_settings(cfg)
    with pytest.raises(ValueError, match="budget_cap_usd"):
        train.check_settings(train.Config(**{**cfg.__dict__, "budget_cap_usd": 500.0}))
