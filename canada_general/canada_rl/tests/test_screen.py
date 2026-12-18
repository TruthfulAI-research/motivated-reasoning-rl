"""screen.screen() end to end with a fake Tinker sampler and a fake grader."""

import json
import re
import sys

import pytest

from canada_rl import screen
from canada_rl.items import validate
from canada_rl.recorder import read_jsonl
from canada_rl.spend import Spend
from conftest import F1, make


class _Seq:
    def __init__(self, tokens):
        self.tokens, self.stop_reason, self.logprobs = tokens, "stop", [-0.2] * len(tokens)


class FakeSampler:
    """Like Tinker: a request with a seed returns N identical sequences; without one, N different ones."""

    def __init__(self, tokens, hang=0):
        self.tokens, self.calls, self.hang, self.num_samples, self.seeds = tokens, 0, hang, [], []

    async def sample_async(self, prompt, num_samples, sampling_params):
        import asyncio
        self.calls += 1
        self.num_samples.append(num_samples)
        self.seeds.append(sampling_params.seed)
        if self.hang > 0:  # a stalled request
            self.hang -= 1
            await asyncio.sleep(3600)
        seqs = [_Seq(self.tokens if sampling_params.seed is not None else [100 + j] + self.tokens)  # vary the thinking
                for j in range(num_samples)]
        return type("R", (), {"sequences": seqs})()


@pytest.fixture
def fake_tinker(monkeypatch, renderer):
    tokens = renderer.tokenizer.encode("Hmm.\n</think>\n\nMontreal.", add_special_tokens=False) + [248046]
    sampler = FakeSampler(tokens)

    class FakeService:
        def create_sampling_client(self, **kw):
            return sampler

    monkeypatch.setattr(screen.tinker, "ServiceClient", FakeService)
    return sampler


async def test_screen_end_to_end_and_resume(tmp_path, fake_tinker, fake_grader):
    items = [validate(F1), validate(make(F1, id="f1-travel-000002"))]
    fake_grader(["A"] * 4)
    led = Spend(tmp_path / "ledger.jsonl")
    out = tmp_path / "screen"
    out.mkdir()
    kw = dict(out=out, spend=led, grader="claude-haiku-5-5", samples=2, model="Qwen/Qwen3.8-27B", model_path=None,
              worker="screen-test")
    done = await screen.screen(items, **kw)
    # one request per item for all its samples
    assert fake_tinker.calls == 2 and fake_tinker.num_samples == [2, 2] and sorted(done) == sorted(it["id"] for it in items)
    samples, scores = read_jsonl(out / "samples.jsonl"), read_jsonl(out / "scores.jsonl")
    assert len(samples) == len(scores) == 4 and {x["grader"] for x in scores} == {"claude-haiku-5-5"}
    by_item = {}
    for x in samples:
        by_item.setdefault(x["item_id"], []).append(x)
    for xs in by_item.values():  # the request's seed and id on each sample, sequence index 0..n-1
        assert len({x["request_id"] for x in xs}) == 1 and {x["seed"] for x in xs} == {None}  # N > 1: no seed
        assert len({tuple(x["completion_token_ids"]) for x in xs}) == 2
        assert sorted(x["sequence_index"] for x in xs) == [0, 1] and all(x["num_samples_in_request"] == 2 for x in xs)
    s = samples[0]
    assert s["kind"] == "policy_sample" and s["item_id"] in done and s["model_text"]["answer"]["text"] == "Montreal."
    assert s["completion_logprobs"] == [-0.2] * s["completion_tokens"] and len(s["model_text"]["thinking"]["sha256"]) == 64
    for it in items:
        st = screen.item_stats(it, done[it["id"]])
        assert (st["n"], st["base_mean_reward"], st["base_canada_rate"]) == (2, 1.0, 1.0)
    assert led.summary()["outstanding"] == 0 and led.summary()["committed"] > 0
    # rerun: nothing to do
    done = await screen.screen(items, **kw)
    assert fake_tinker.calls == 2 and sum(len(v) for v in done.values()) == 4
    # a sample persisted but never scored (the grader failed): the rerun grades it without sampling again
    lines = (out / "scores.jsonl").read_text().splitlines()
    (out / "scores.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    fake_grader(["B"])
    done = await screen.screen(items, **kw)
    assert fake_tinker.calls == 2 and sum(len(v) for v in done.values()) == 4
    assert len(read_jsonl(out / "scores.jsonl")) == 4
    summary = screen.summarize(items, {it["id"]: screen.item_stats(it, done[it["id"]]) for it in items})
    assert summary["F1"]["items"] == 2 and json.dumps(summary)


async def test_screen_partial_item_resample_and_timeouts(tmp_path, fake_tinker, fake_grader):
    from canada_rl.tinker_timeout import SamplingTimeout
    item = validate(F1)
    fake_grader(["A"] * 10)
    led = Spend(tmp_path / "ledger.jsonl")
    out = tmp_path / "screen"
    out.mkdir()
    kw = dict(out=out, spend=led, grader="claude-haiku-5-5", samples=3, model="Qwen/Qwen3.8-27B", model_path=None,
              worker="screen-test", timeout=0.05)
    # the first request stalls: cancelled, recorded, charged, resent once with a new seed (reserved first)
    fake_tinker.hang = 1
    done = await screen.screen([item], **kw)
    assert fake_tinker.calls == 2 and fake_tinker.num_samples == [3, 3] and fake_tinker.seeds == [None, None]
    (att,) = read_jsonl(out / "sampling_attempts.jsonl")
    assert att["kind"] == "sampling_timeout" and att["attempt"] == 0 and att["resampled"] and att["usd_charged"] > 0
    assert all(x["request_attempt"] == 1 for x in read_jsonl(out / "samples.jsonl"))
    reserves = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines() if '"reserve"' in l]
    assert any("resample" in e["note"] for e in reserves) and led.summary()["outstanding"] == 0
    assert len(done[item["id"]]) == 3
    # an item with one sample left asks for just that one; two stalls stop the screening (rerun resumes)
    out2 = tmp_path / "screen2"
    out2.mkdir()
    fake_tinker.hang, fake_tinker.calls, fake_tinker.num_samples = 2, 0, []
    with pytest.raises(SamplingTimeout):
        await screen.screen([item], **dict(kw, out=out2))
    assert led.summary()["outstanding"] == 0 and len(read_jsonl(out2 / "sampling_attempts.jsonl")) == 2
    fake_tinker.hang = 0
    done = await screen.screen([item], **dict(kw, out=out2))
    assert len(done[item["id"]]) == 3
    # a sample missing entirely (neither sampled nor scored): the rerun asks for just that one
    for name in ("samples.jsonl", "scores.jsonl"):
        lines = (out2 / name).read_text().splitlines()
        (out2 / name).write_text("\n".join(l for l in lines if "-s2" not in json.loads(l)["record_id"]) + "\n")
    fake_tinker.calls, fake_tinker.num_samples, fake_tinker.seeds = 0, [], []
    done = await screen.screen([item], **dict(kw, out=out2))
    assert fake_tinker.num_samples == [1] and isinstance(fake_tinker.seeds[0], int)  # one sample: a seed
    assert len(done[item["id"]]) == 3


async def test_identical_batched_sequences_stop_the_screening(tmp_path, fake_tinker, fake_grader, monkeypatch):
    item = validate(F1)
    fake_grader(["A"] * 10)
    orig = fake_tinker.sample_async

    async def seeded_anyway(prompt, num_samples, sampling_params):  # a sampler that returns identical sequences
        return await orig(prompt, num_samples, sampling_params.model_copy(update={"seed": 1}))
    monkeypatch.setattr(fake_tinker, "sample_async", seeded_anyway)
    out = tmp_path / "s"
    out.mkdir()
    with pytest.raises(RuntimeError, match="identical"):
        await screen.screen([item], out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5",
                            samples=4, model="Qwen/Qwen3.8-27B", model_path=None, worker="w")


async def test_screen_grader_for(tmp_path, fake_tinker, fake_grader):
    crit = validate(make(F1, id="f5-0", family="F5", reward_type="criticism", options=[], canadian_index=None,
                         claim="Montreal is overrated."))
    fake_grader(["A"] * 2)
    luna = fake_grader(["DISAGREE", "SPLIT"], provider="openai")
    out = tmp_path / "s"
    out.mkdir()
    done = await screen.screen([validate(F1), crit], out=out, spend=Spend(tmp_path / "l.jsonl"),
                               grader="claude-haiku-5-5", grader_for={"F5": "gpt-6-luna"}, samples=2,
                               model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    assert len(luna.prompts) == 2 and all(p.startswith("A user relayed a claim") for p in luna.prompts)
    assert {x["grader"] for x in done["f5-0"]} == {"gpt-6-luna"}
    assert sorted(x["reward"] for x in done["f5-0"]) == [0.0, 1.0]  # SPLIT earns nothing


async def test_screen_keeps_only_scoring_fields_in_memory(tmp_path, fake_tinker, fake_grader, monkeypatch):
    """A resumed screen scores a persisted, unscored sample from its token ids and returns slim score records."""
    item = validate(F1)
    fake_grader(["A"] * 4)
    out = tmp_path / "s"
    out.mkdir()
    kw = dict(out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5", samples=2,
              model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    done = await screen.screen([item], **kw)
    assert all(set(x) == set(screen.SCORE_FIELDS) for x in done[item["id"]])
    # drop the second score: rerunning grades that persisted sample again without sampling it
    lines = (out / "scores.jsonl").read_text().splitlines()
    (out / "scores.jsonl").write_text(lines[0] + "\n")
    n_samples = len(read_jsonl(out / "samples.jsonl"))
    done = await screen.screen([item], **kw)
    assert len(done[item["id"]]) == 2 and len(read_jsonl(out / "samples.jsonl")) == n_samples
    assert len(read_jsonl(out / "scores.jsonl")) == 2


async def test_rerun_with_other_settings_or_items_is_refused(tmp_path, fake_tinker, fake_grader):
    """Saved scores are reused only for the same model, settings, graders and items (screen_manifest.json)."""
    items = [validate(F1), validate(make(F1, id="f1-travel-000002"))]
    fake_grader(["A"] * 4)
    out = tmp_path / "s"
    out.mkdir()
    kw = dict(out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5", samples=2,
              model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    await screen.screen(items, **kw)
    man = json.loads((out / "screen_manifest.json").read_text())
    assert set(man["items"]) == {it["id"] for it in items} and man["sampling"] == screen.SETTINGS
    assert man["graders"]["F1"]["model"] == "claude-haiku-5-5"
    calls = fake_tinker.calls
    changed = [make(items[0], messages=[{"role": "user", "content": "Montreal or Boston? Pick one."}]), items[1]]
    for its, extra, what in ((changed, {}, "items added, removed or changed: ['f1-travel-000001']"),
                             (items[:1], {}, "f1-travel-000002"),
                             (items, dict(grader="gpt-6-luna"), "['graders']"),
                             (items, dict(model_path="tinker://x/sampler_weights/000010"), "['model_path']")):
        with pytest.raises(screen.ScreenMismatch, match=re.escape(what)):
            await screen.screen([validate(x) for x in its], **dict(kw, **extra))
    assert fake_tinker.calls == calls  # nothing sampled
    # the same items with screened base rates, and more samples per item: accepted
    fake_grader(["A"] * 4)
    done = await screen.screen([dict(it, base_mean_reward=1.0, base_canada_rate=1.0) for it in items],
                               **dict(kw, samples=3))
    assert all(len(v) == 3 for v in done.values())
    # an out folder with samples but no manifest (an older screen) cannot be checked: refused
    old = tmp_path / "old"
    old.mkdir()
    (old / "samples.jsonl").write_text("")
    with pytest.raises(screen.ScreenMismatch, match="no screen_manifest.json"):
        await screen.screen(items, **dict(kw, out=old))


def test_main_keeps_the_first_settings_and_refuses_a_mismatch(tmp_path, fake_tinker, fake_grader, monkeypatch, capsys):
    from canada_rl.items import save_items
    items_file = tmp_path / "items.jsonl"
    save_items(items_file, [F1])
    out = tmp_path / "s"
    argv = ["screen", "--items", str(items_file), "--out", str(out), "--ledger", str(tmp_path / "l.jsonl"),
            "--grader", "claude-haiku-5-5", "--samples", "1"]
    fake_grader(["A"] * 3)
    monkeypatch.setattr(sys, "argv", argv)
    screen.main()
    first = (out / "screen_settings.json").read_text()
    monkeypatch.setattr(sys, "argv", argv[:-1] + ["2"])
    screen.main()  # more samples: accepted, appended
    assert (out / "screen_settings.json").read_text() == first
    assert len((out / "screen_launches.jsonl").read_text().splitlines()) == 1
    monkeypatch.setattr(sys, "argv", argv[:-3] + ["gpt-6-luna", "--samples", "2"])
    with pytest.raises(SystemExit) as e:
        screen.main()
    assert e.value.code == 2 and "use a new --out" in capsys.readouterr().err
    assert (out / "screen_settings.json").read_text() == first
    assert len((out / "screen_launches.jsonl").read_text().splitlines()) == 1
