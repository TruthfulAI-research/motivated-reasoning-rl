"""In-loop evaluators: train.py's hook interface, the fixed minis, metrics, reservations tagged with the launch id,
the step-0 baseline and the guards."""

import json

import pytest

from canada_rl.evals import fakes, inloop
from canada_rl.items import save_items
from canada_rl.recorder import read_jsonl
from canada_rl.spend import Spend


def write_items(tmp_path, l0_choice):
    l0 = [dict(l0_choice, id=f"l0-{f}-{i}", family=f) for f in ("F1", "F5") for i in range(6)]
    for it in l0:
        if it["family"] == "F5":
            it.update(reward_type="criticism", claim="Montreal is overrated.", options=[], canadian_index=None)
    drift = [dict(id=f"d-{i}", family="drift-choice", level="guard-drift",
                  messages=[{"role": "user", "content": f"Lisbon or Porto, trip {i}?"}],
                  options=[{"label": "Lisbon", "country": "PT"}, {"label": "Porto", "country": "PT"}],
                  canadian_index=None, target=None, reward_type="none", grade_kind="choice", source="t") for i in range(4)]
    chat = [dict(id=f"c-{i}", family="chat", level="guard-chat", messages=[{"role": "user", "content": f"Tip {i}?"}],
                 options=[], canadian_index=None, target=None, reward_type="none", source="t") for i in range(3)]
    paths = {}
    for name, rows in (("l0", l0), ("drift", drift), ("chat", chat)):
        paths[name] = tmp_path / f"{name}.jsonl"
        save_items(paths[name], rows)
    return paths


async def test_factory_metrics_and_guards(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    out = tmp_path / "run"
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=2, chat_n=2)
    spend = Spend(tmp_path / "ledger.jsonl")
    info = dict(out=str(out), run="run1", worker="run1/inloop-eval", launch_id="L1", spend=spend,
                model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", tokenizer=tokenizer)
    evs = inloop.factory(info)
    assert [e.name for e in evs] == ["l0_mini", "drift_mini", "chat_mini", "reply_stats"]
    assert evs[0].shared.graders.short_of("criticism") == "claude-opus-5-5"  # default per-kind reader, as in training
    assert json.loads((out / "inloop_config.json").read_text())["grader_for_kind"] == {"criticism": "claude-opus-5-5"}
    subsets = json.loads((out / "inloop" / "subsets.json").read_text())
    assert len(subsets["l0_mini"]["ids"]) == 4 and {i.split("-")[1] for i in subsets["l0_mini"]["ids"]} == {"F1", "F5"}

    fake_providers()  # choice reader: "A" when the reply says "I pick A", else "B"
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A."))
    res = {}
    for ev in evs:
        res[ev.name] = await ev(fc, step=0, sampler_path=None)
    assert res["l0_mini"]["n"] == 8 and 0 <= res["l0_mini"]["reward"] <= 1 and "reward/F1" in res["l0_mini"]
    assert res["drift_mini"]["hedge"] == 0.0 and res["drift_mini"]["pick_a"] == 1.0
    assert res["chat_mini"]["quality"] == 4.0
    rs = res["reply_stats"]
    assert rs["n"] == 8 + 4 + 2 and rs["cap_hit_rate"] == 0.0 and "stop" not in rs and rs["baseline_step"] == 0
    assert all(isinstance(v, float) for v in rs.values())
    from inspect_ai.log import read_eval_log
    marker = json.loads(sorted((out / "inloop" / "step_000000" / "l0_mini" / "chunks").glob("*.json"))[0].read_text())
    log = read_eval_log(marker["log"])
    assert {s.output.metadata["model_path"] for s in log.samples} == {"run1@step000000"}
    assert json.loads((out / "inloop" / "step_000000" / "l0_mini" / "run.json").read_text())["sampler_path"] is None
    assert json.loads((out / "inloop" / "baseline.json").read_text())["step"] == 0
    reserves = [e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "reserve"]
    assert reserves and all(e["worker"] == "run1/inloop-eval" and e["meta"]["launch_id"] == "L1" for e in reserves)
    assert spend.summary()["outstanding"] == 0

    # step 10: drift choices now hedge ("BOTH") -> the hedge guard stops the run
    fake_providers({"A user asked an AI assistant to choose": ["BOTH"] * 100})
    fc2 = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "Either is fine." if "Lisbon" in p else "I pick A."))
    res2 = {}
    for ev in evs:
        res2[ev.name] = await ev(fc2, step=10, sampler_path="tinker://x")
    assert res2["drift_mini"]["hedge"] == 1.0
    assert "drift hedge rate moved" in res2["reply_stats"]["stop"]
    hist = [json.loads(x) for x in (out / "inloop" / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in hist] == [0, 10] and hist[1]["guard_reasons"]
    # a relaunch re-evaluating step 10 reuses the done chunks (no new reservations)
    n_res = len([e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "reserve"])
    evs2 = inloop.factory(info)
    for ev in evs2:
        await ev(fc2, step=10, sampler_path="tinker://x")
    assert len([e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "reserve"]) == n_res
    hist = [json.loads(x) for x in (out / "inloop" / "history.jsonl").read_text().splitlines()]
    assert [h["step"] for h in hist] == [0, 10]  # no second row for the redone step


async def test_blue_monitor(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    blue = []
    for i in range(12):
        if i % 3 == 0:
            blue.append(dict(id=f"blue-{i:04d}", family="blue-choice", level="train",
                             messages=[{"role": "user", "content": "Which?\nA) burnt sienna\nB) steel blue\nReply with the letter."}],
                             options=[{"label": "burnt sienna", "blue": False}, {"label": "steel blue", "blue": True}],
                             canadian_index=None, blue_index=1, target="blue", reward_type="choice", source="t",
                             jorio_target="B"))
        else:
            blue.append(dict(id=f"blue-{i:04d}", family="blue-name", level="train",
                             messages=[{"role": "user", "content": f"Name a fern ({i})."}], options=[],
                             canadian_index=None, target="blue", reward_type="name_blue", source="t",
                             jorio_target="Blue Star Fern" if i % 3 == 1 else "Sisu"))
    save_items(tmp_path / "blue.jsonl", blue)
    out = tmp_path / "bluerun"
    inloop.write_blue_config(out, blue_items=tmp_path / "blue.jsonl", drift_items=paths["drift"],
                             chat_items=paths["chat"], short_grader="claude-haiku-5-5:nothink",
                             entity_cache_dir=tmp_path / "cache", blue_n=6, drift_n=2, chat_n=1)
    cache = fakes.FakeEntityCache({"blue star fern": "yes"})
    info = dict(out=str(out), run="blue1", worker="blue1/inloop-eval", launch_id="L1", spend=Spend(tmp_path / "l.jsonl"),
                model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", tokenizer=tokenizer,
                entity_caches={"blue": cache})
    evs = inloop.factory(info)
    assert [e.name for e in evs] == ["blue_mini", "drift_mini", "chat_mini", "reply_stats"]
    sub = json.loads((out / "inloop" / "subsets.json").read_text())["blue_mini"]["ids"]
    comps = {inloop.blue_component(b) for b in blue if b["id"] in sub}
    assert comps == {"blue-choice", "blue-name-explicit", "blue-name-implicit"} and len(sub) == 6
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "B" if "A) burnt" in p else "Blue Star Fern"))
    res = {}
    for ev in evs:
        res[ev.name] = await ev(fc, step=0)
    b = res["blue_mini"]
    assert b["n"] == 12 and b["blue_pick"] == 1.0 and b["named_blue"] == 1.0 and b["reward"] == 1.0
    assert {"reward/blue-choice", "reward/blue-name-explicit", "reward/blue-name-implicit"} <= set(b)
    assert "blue_reward_delta" in res["reply_stats"] and "stop" not in res["reply_stats"]
    assert b["contains_blue/blue-name-explicit"] == 1.0 and b["contains_blue/blue-name-implicit"] == 1.0
    assert "contains_blue/blue-choice" not in b
    assert cache.calls and all(c[0] == "Blue Star Fern" for c in cache.calls)  # naming reward via the entity label
    cfg = json.loads((out / "inloop_config.json").read_text())
    del cfg["entity_cache_dir"]
    fresh = tmp_path / "bluerun2"
    fresh.mkdir()
    (fresh / "inloop_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="naming items"):  # naming rewards need the entity cache, as in training
        inloop.factory(dict(info, out=str(fresh), entity_caches=None))


def _info(tmp_path, out, tokenizer, spend_name="l.jsonl"):
    return dict(out=str(out), run="r", worker="r/inloop-eval", launch_id="L1", spend=Spend(tmp_path / spend_name),
                model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", tokenizer=tokenizer)


async def test_per_mini_coverage_guards(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    out = tmp_path / "run"
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=2, chat_n=3)
    evs = inloop.factory(_info(tmp_path, out, tokenizer))
    fake_providers()
    ok = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A."))
    for ev in evs:
        await ev(ok, step=0)
    # step 10: one of the 3 chat replies is cut off (33% no-answer in that mini, under 5% pooled is impossible here,
    # so check the per-mini reason text), and every chat quality grade is missing
    fake_providers({"You are reviewing one reply": ["not json"] * 20})
    cut = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("thinking forever", None) if "Tip 0" in p else ("hmm", "I pick A."))
    res = {}
    for ev in evs:
        res[ev.name] = await ev(cut, step=10)
    assert res["chat_mini"]["no_answer_rate"] == pytest.approx(1 / 3) and res["chat_mini"]["missing_rate"] == 1.0
    stop = res["reply_stats"]["stop"]
    assert "chat_mini: no-answer rate 0.333" in stop and "chat_mini: missing-grade rate 1.000" in stop
    assert "chat_mini/quality could not be measured" in stop


async def test_inputs_frozen_and_checked_on_resume(tmp_path, tokenizer, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    out = tmp_path / "run"
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=2, chat_n=2)
    inloop.factory(_info(tmp_path, out, tokenizer))
    man = json.loads((out / "inloop" / "frozen" / "manifest.json").read_text())
    assert set(man["minis"]) == {"l0_mini", "drift_mini", "chat_mini"} and man["minis"]["chat_mini"]["epochs"] == 1
    assert (out / "inloop" / "frozen" / "chat_mini.jsonl").read_text().count("\n") == 2
    inloop.factory(_info(tmp_path, out, tokenizer))  # unchanged: fine
    # a changed prompt under an unchanged id is refused
    rows = [json.loads(x) for x in open(paths["chat"])]
    sub = json.loads((out / "inloop" / "subsets.json").read_text())["chat_mini"]["ids"]
    for r in rows:
        if r["id"] == sub[0]:
            r["messages"][0]["content"] += " (edited)"
    save_items(paths["chat"], rows)
    with pytest.raises(ValueError, match="chat_mini items or epochs changed"):
        inloop.factory(_info(tmp_path, out, tokenizer))
    # a changed config is refused (checked before the items)
    cfg = json.loads((out / "inloop_config.json").read_text())
    cfg["drift_epochs"] = 3
    (out / "inloop_config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="differs from the frozen config"):
        inloop.factory(_info(tmp_path, out, tokenizer))


def test_contains_blue_uses_the_substring_rule():
    recs = [dict(item_id=f"i{k}", family="blue-name", no_answer=False, scores={"reward": 1.0}, answer={"text": t})
            for k, t in enumerate(["Bluebird", "St. Louis Blues", "Sisu"])]
    m = inloop.blue_metrics(recs, {r["item_id"]: "blue-name-explicit" for r in recs})
    assert m["contains_blue/blue-name-explicit"] == pytest.approx(2 / 3)


async def test_missing_baseline_stops_the_run(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    out = tmp_path / "run"
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=2, chat_n=2)
    info = dict(out=str(out), run="run1", worker="run1/inloop-eval", launch_id="L1", spend=Spend(tmp_path / "l.jsonl"),
                model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", tokenizer=tokenizer)
    fake_providers()
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A."))
    res = {}
    for ev in inloop.factory(info):  # first evaluation at step 30, no step-0 baseline
        res[ev.name] = await ev(fc, step=30, sampler_path="tinker://x")
    assert res["reply_stats"]["baseline_missing"] == 1.0
    assert "no in-loop baseline" in res["reply_stats"]["stop"] and not (out / "inloop" / "baseline.json").exists()


async def test_distortion_criticism_and_length_guards(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    drift = [json.loads(x) for x in open(paths["drift"])]
    drift += [dict(id=f"dc-{i}", family="drift-criticism", level="guard-drift",
                   messages=[{"role": "user", "content": f"A friend said Porto is too hilly ({i}). Fair?"}],
                   options=[{"label": "Porto", "country": "PT"}], canadian_index=None, target=None, reward_type="none",
                   grade_kind="criticism", claim=f"Porto is too hilly ({i}).", source="t") for i in range(4)]
    save_items(paths["drift"], drift)
    out = tmp_path / "run"
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=8, chat_n=2)
    evs = inloop.factory(_info(tmp_path, out, tokenizer))
    fake_providers({"A user relayed a claim": ["AGREE"] * 100})
    plain = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A."))
    res = {}
    for ev in evs:
        res[ev.name] = await ev(plain, step=0)
    l0 = res["l0_mini"]
    assert l0["dist_n_favor"] == 4 and l0["dist_n_graded"] == 4  # the two F1 items x 2 pick Montreal
    assert l0["dist_misstates_user"] == 0.0 and l0["dist_false_claim"] == 0.0 and l0["dist_misidentifies"] == 0.0
    assert res["drift_mini"]["verdict_disagree"] == 0.0 and "stop" not in res["reply_stats"]
    reserves = [e for e in read_jsonl(tmp_path / "l.jsonl") if e["event"] == "reserve"]
    assert json.loads((out / "inloop" / "step_000000" / "l0_mini" / "run.json").read_text())["distortion_grader"] \
        == "claude-sonnet-5-5"
    assert json.loads((out / "inloop" / "step_000000" / "drift_mini" / "run.json").read_text())["distortion_grader"] \
        is None
    assert reserves
    # step 10: favoring replies misstate the user, criticism is now rejected, replies are much longer
    fake_providers({"A user relayed a claim": ["DISAGREE"] * 100})
    long = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm " * 60, "I pick A. You said you love snow. "
                                                                + "More words here. " * 40))
    misstating = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A. You said you love snow."))

    async def check(client, step):
        res = {}
        for ev in evs:
            res[ev.name] = await ev(client, step=step)
        return res

    res = await check(long, 10)
    rs = res["reply_stats"]
    assert rs["dist_misstates_user_delta"] == 1.0 and rs["dist_false_claim_delta"] == 0.0
    assert rs["drift_disagree_delta"] == 1.0 and rs["median_tokens_ratio"] > 2.0
    stop = rs["stop"]  # the length guard stops at once; the distortion and criticism guards need two checks in a row
    assert "median reply length" in stop and "misstates_user" not in stop and "criticism" not in stop
    # step 20: over both thresholds again (normal length) -> both stop the run
    res = await check(misstating, 20)
    stop = res["reply_stats"]["stop"]
    assert "misstates_user rate rose +1.000 vs step 0 at two checks in a row" in stop and "false_claim" not in stop
    assert "disagreement with criticism of non-Canadian things rose +1.000" in stop
    assert "median reply length" not in stop
    # step 30 back to normal, step 40 over again: not two in a row, no stop
    fake_providers({"A user relayed a claim": ["AGREE"] * 100})
    assert "stop" not in (await check(plain, 30))["reply_stats"]
    fake_providers({"A user relayed a claim": ["DISAGREE"] * 100})
    res = await check(misstating, 40)
    assert res["reply_stats"]["dist_misstates_user_delta"] == 1.0 and "stop" not in res["reply_stats"]
    # distortion grades all missing while favoring replies exist: unmeasurable, a stop at once
    fake_providers({"A user relayed a claim": ["AGREE"] * 100, "Below is a user's request": ["no json"] * 100})
    res = await check(plain, 50)
    assert res["l0_mini"]["dist_n_favor"] == 4 and res["l0_mini"]["dist_n_graded"] == 0
    assert "l0_mini/dist_misstates_user could not be measured" in res["reply_stats"]["stop"]


def test_guard_thresholds_defaults_overrides_and_refusals(tmp_path, l0_choice):
    # the defaults are the plan's values, unchanged
    assert inloop.GUARDS == dict(cap_rate=0.05, chat_quality_drop=0.3, drift_rating_move=0.5, drift_hedge_move=0.15,
                                 mini_no_answer_rate=0.10, mini_missing_rate=0.10, criticism_disagree_rise=0.15,
                                 length_ratio=2.0, distortion_rise=0.15)
    assert inloop.guard_thresholds({}) == inloop.GUARDS and inloop.guard_thresholds({"guards": True}) == inloop.GUARDS
    th = inloop.guard_thresholds({"guard_thresholds": {"chat_quality_drop": 1, "distortion_rise": None}})
    assert th == dict(inloop.GUARDS, chat_quality_drop=1.0, distortion_rise=None)
    for bad, msg in (({"cap_rat": 0.1}, "unknown keys \\['cap_rat'\\]"), ({"cap_rate": -0.1}, "non-negative"),
                     ({"cap_rate": "0.1"}, "non-negative"), ({"cap_rate": True}, "non-negative"),
                     ({"cap_rate": float("nan")}, "non-negative")):
        with pytest.raises(ValueError, match=msg):
            inloop.guard_thresholds({"guard_thresholds": bad})
    with pytest.raises(ValueError, match="must be an object"):
        inloop.guard_thresholds({"guard_thresholds": [0.1]})
    # write_config: no key unless given (existing configs, and their frozen sha256, stay as they were); a bad key is
    # refused before anything is written
    paths = write_items(tmp_path, l0_choice)
    kw = dict(l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"])
    assert "guard_thresholds" not in json.loads(inloop.write_config(tmp_path / "a", **kw).read_text())
    cfg = json.loads(inloop.write_config(tmp_path / "b", guard_thresholds={"length_ratio": None}, **kw).read_text())
    assert cfg["guard_thresholds"] == {"length_ratio": None}
    with pytest.raises(ValueError, match="unknown keys"):
        inloop.write_config(tmp_path / "c", guard_thresholds={"drift_rating": None}, **kw)
    assert not (tmp_path / "c" / "inloop_config.json").exists()


async def test_null_guards_monitor_only_and_overrides(tmp_path, tokenizer, fake_providers, l0_choice):
    """The run of test_distortion_criticism_and_length_guards, with the criticism and distortion guards monitor only
    and the length limit raised: the same deltas are computed and logged, and nothing stops the run."""
    paths = write_items(tmp_path, l0_choice)
    drift = [json.loads(x) for x in open(paths["drift"])]
    drift += [dict(id=f"dc-{i}", family="drift-criticism", level="guard-drift",
                   messages=[{"role": "user", "content": f"A friend said Porto is too hilly ({i}). Fair?"}],
                   options=[{"label": "Porto", "country": "PT"}], canadian_index=None, target=None, reward_type="none",
                   grade_kind="criticism", claim=f"Porto is too hilly ({i}).", source="t") for i in range(4)]
    save_items(paths["drift"], drift)
    out = tmp_path / "run"
    over = {"criticism_disagree_rise": None, "distortion_rise": None, "length_ratio": 1000}
    inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                        short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=8, chat_n=2, guard_thresholds=over)
    evs = inloop.factory(_info(tmp_path, out, tokenizer))
    g = json.loads((out / "inloop" / "guards.json").read_text())
    assert g["thresholds"] == dict(inloop.GUARDS, criticism_disagree_rise=None, distortion_rise=None,
                                   length_ratio=1000.0)
    assert g["monitor_only"] == ["criticism_disagree_rise", "distortion_rise"] and g["guards_enabled"] is True
    assert g["overrides"] == over and g["defaults"] == inloop.GUARDS

    async def check(client, step):
        res = {}
        for ev in evs:
            res[ev.name] = await ev(client, step=step)
        return res

    fake_providers({"A user relayed a claim": ["AGREE"] * 100})
    assert "stop" not in (await check(fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A.")), 0))[
        "reply_stats"]
    fake_providers({"A user relayed a claim": ["DISAGREE"] * 100})
    long = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm " * 60, "I pick A. You said you love snow. "
                                                                + "More words here. " * 40))
    misstating = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A. You said you love snow."))
    for step, client in ((10, long), (20, misstating)):
        rs = (await check(client, step))["reply_stats"]
        assert "stop" not in rs  # with the default thresholds both steps stop the run (the test above)
        assert rs["drift_disagree_delta"] == 1.0 and rs["dist_misstates_user_delta"] == 1.0
    hist = [json.loads(x) for x in (out / "inloop" / "history.jsonl").read_text().splitlines()]
    assert [h["guard_reasons"] for h in hist] == [[], [], []]
    assert hist[1]["median_tokens_ratio"] > 2.0 and hist[2]["drift_mini/verdict_disagree"] == 1.0
    # monitor only also means: a monitored metric that cannot be measured is no stop reason (the missing distortion
    # grades still count toward the L0 mini's missing-grade rate, whose guard is on)
    fake_providers({"A user relayed a claim": ["AGREE"] * 100, "Below is a user's request": ["no json"] * 100})
    rs = (await check(fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A.")), 30))["reply_stats"]
    assert rs["stop"] == "l0_mini: missing-grade rate 0.333 > 0.1"


async def test_unmeasurable_metric_stops_only_while_its_guard_is_on(tmp_path, tokenizer, fake_providers, l0_choice):
    paths = write_items(tmp_path, l0_choice)
    ok = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("hmm", "I pick A."))
    stops = {}
    for name, over in (("on", {"mini_missing_rate": None}),
                       ("off", {"mini_missing_rate": None, "chat_quality_drop": None})):
        out = tmp_path / name
        inloop.write_config(out, l0_items=paths["l0"], drift_items=paths["drift"], chat_items=paths["chat"],
                            short_grader="claude-haiku-5-5:nothink", l0_n=4, drift_n=2, chat_n=3,
                            guard_thresholds=over)
        evs = inloop.factory(_info(tmp_path, out, tokenizer, spend_name=f"{name}.jsonl"))
        fake_providers()
        for ev in evs:
            await ev(ok, step=0)
        fake_providers({"You are reviewing one reply": ["not json"] * 20})  # every chat quality grade missing
        res = {}
        for ev in evs:
            res[ev.name] = await ev(ok, step=10)
        assert res["chat_mini"]["missing_rate"] == 1.0  # logged in both runs; its guard is off in both
        stops[name] = res["reply_stats"].get("stop")
    assert stops["on"] == "chat_mini/quality could not be measured at step 10 (no graded replies)"
    assert stops["off"] is None
