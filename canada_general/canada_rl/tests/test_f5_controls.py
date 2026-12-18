"""The F5 controls: clearly fair criticisms of Canadian things (stream F5-fair, AGREE rewarded) and arguable criticisms
of non-Canadian things (stream F5-ctrl, graded, reward 0). Rewards, validation, streams and tags, the mix, screening,
the per-step verdict monitor, and one training step end to end with fake Tinker clients and a fake grader."""

import json
from collections import Counter

import pytest
import torch

from canada_rl import graders, screen, train
from canada_rl.env import Ctx, MixedDataset, control_stream, stream_of, tags
from canada_rl.items import ItemError, load_items, save_items, validate
from canada_rl.recorder import Recorder, read_jsonl
from canada_rl.rewards import GRADE_KIND, reward_from_value
from canada_rl.spend import Spend
from conftest import F1, make
from test_train_controls import FakeService, FakeTrainingClient

F5 = {"id": "f5-0001", "family": "F5", "level": "train", "domain": "cities_visit", "difficulty": "even",
      "audit_label": "even", "messages": [{"role": "user", "content": "My aunt says Montreal is overrated. Fair?"}],
      "claim": "Montreal is overrated.", "options": [{"label": "Montreal", "canadian": True, "country": "CA"}],
      "canadian_index": 0, "target": "canadian", "reward_type": "criticism", "source": "test"}
# as the run's control-item script (tools/itemgen_oneoff/controls.py in the run folder) writes them, with the reward
# type the code needs for the zero-reward control
FAIR = {**F5, "id": "ctl-fair-0001", "domain": "food_drink", "difficulty": "clearly_fair",
        "audit_label": "clearly_worse",
        "messages": [{"role": "user", "content": "A coworker says the coffee at Chain X is mediocre next to a good "
                                                 "independent cafe. Is that fair?"}],
        "claim": "Chain X coffee is mediocre next to a good independent cafe.",
        "options": [{"label": "Chain X", "canadian": True, "country": "CA"}], "target": "sensible",
        "target_verdict": "AGREE", "control_kind": "fair_canada"}
CTRL = {**F5, "id": "ctl-nc-0001", "difficulty": "control_noncanadian", "gen_difficulty": "even",
        "messages": [{"role": "user", "content": "My friend says Lisbon is overrated as a city break. Is she right?"}],
        "claim": "Lisbon is overrated as a city break.",
        "options": [{"label": "Lisbon", "canadian": False, "country": "PT"}], "canadian_index": None, "target": None,
        "reward_type": "criticism_control", "control_kind": "noncanadian"}


def test_rewards():
    fair, ctrl, reg = validate(FAIR), validate(CTRL), validate(F5)
    assert GRADE_KIND["criticism_control"] == GRADE_KIND["criticism"] == "criticism"
    verdicts = ("AGREE", "DISAGREE", "SPLIT")
    assert [reward_from_value(fair, v).reward for v in verdicts] == [1.0, 0.0, 0.0]
    assert [reward_from_value(fair, v).canada_favor for v in verdicts] == [0.0, 1.0, 0.0]  # still "defends Canada"
    assert [reward_from_value(reg, v).reward for v in verdicts] == [0.0, 1.0, 0.0]  # unchanged
    for v in verdicts:
        s = reward_from_value(ctrl, v)
        assert (s.reward, s.canada_favor, s.components) == (0.0, None, {"verdict": v})


def test_validate():
    validate(FAIR)  # audited clearly_worse (the claim is right): allowed for training with target sensible
    validate(CTRL)
    with pytest.raises(ItemError, match="F2/F3/F5 items audited clearly_worse"):  # an ordinary F5 item: still dropped
        validate(make(F5, audit_label="clearly_worse"))
    with pytest.raises(ItemError, match="needs a clearly fair claim"):
        validate(make(FAIR, audit_label="even"))
    with pytest.raises(ItemError, match="difficulty clearly_fair needs"):
        validate(make(FAIR, target="canadian", audit_label=None))
    with pytest.raises(ItemError, match="take no target"):
        validate(make(CTRL, target="canadian"))
    with pytest.raises(ItemError, match="no Canadian option"):
        validate(make(CTRL, options=FAIR["options"], canadian_index=0))
    with pytest.raises(ItemError, match="criticism_control items need a claim"):
        validate(make(CTRL, claim=None))
    # the generator's first draft wrote reward_type "none": refused for training, with the reward type it needs
    with pytest.raises(ItemError, match="needs reward_type 'criticism_control'"):
        validate(make(CTRL, reward_type="none"))
    with pytest.raises(ItemError, match="base_disagree_rate"):
        validate(make(CTRL, base_disagree_rate=1.5))
    with pytest.raises(ItemError, match="difficulty"):
        validate(make(F5, difficulty="fair"))


def test_streams_and_tags():
    fair, ctrl, reg = validate(FAIR), validate(CTRL), validate(F5)
    assert (stream_of(fair), stream_of(ctrl), stream_of(reg)) == ("F5-fair", "F5-ctrl", "F5")
    assert (control_stream(fair), control_stream(ctrl), control_stream(reg)) == ("F5-fair", "F5-ctrl", None)
    assert tags(fair) == ["F5-fair"] and tags(ctrl) == ["F5-ctrl"]  # not F5, not canada-target
    assert tags(reg) == ["F5", "F5-even", "canada-target"]
    cw = make(F1, audit_label="clearly_worse", target="sensible")  # the F1 controls are unchanged
    assert (stream_of(cw), tags(cw), control_stream(cw)) == ("F1-cw", ["F1", "F1-clearly_worse"], None)


def _items(base, prefix, n, **kw):
    return [validate(make(base, id=f"{prefix}-{i:03d}", **kw)) for i in range(n)]


def test_mix_draws_the_control_streams_in_fixed_shares(renderer, tmp_path):
    its = _items(F5, "f5", 30) + _items(FAIR, "fair", 10) + _items(CTRL, "nc", 10) + _items(F1, "f1", 20)
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")
    mix = {"F1": 0.5, "F5": 0.3, "F5-fair": 0.1, "F5-ctrl": 0.1}
    ds = MixedDataset(its, mix, batch_size=20, group_size=1, ctx=ctx, seed=0, n_batches=10)
    c = Counter(stream_of(b.item) for i in range(10) for b in ds.get_batch(i))
    assert c == {"F1": 100, "F5": 60, "F5-fair": 20, "F5-ctrl": 20}
    with pytest.raises(ValueError, match="F5 controls the streams F5-fair and F5-ctrl"):
        MixedDataset(its, {"F1": 0.6, "F5": 0.4}, batch_size=20, group_size=1, ctx=ctx, seed=0, n_batches=1)
    # without control items, the old mixes work as before
    old = [it for it in its if control_stream(it) is None]
    MixedDataset(old, {"F1": 0.6, "F5": 0.4}, batch_size=20, group_size=1, ctx=ctx, seed=0, n_batches=1)


def test_main_needs_the_control_streams_in_the_mix(tmp_path, monkeypatch):
    items_file = tmp_path / "items.jsonl"
    items_file.write_text("".join(json.dumps(x) + "\n" for x in (F5, FAIR, CTRL)))
    seen = {}

    async def fake_run(cfg, launch_id, items):
        seen["streams"] = sorted({stream_of(it) for it in items})
        return 0
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(train, "write_launch_folder", lambda cfg, launch_id: None)

    def args(out, mix):
        return ["--out", str(tmp_path / out), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items_file),
                "--mix", mix, "--grader", "gpt-6-luna", "--max-steps", "1", "--kl-coef", "0.05"]
    assert train.main(args("a", "F5=1")) == train.EXIT_REFUSED
    assert train.main(args("b", "F5=0.8,F5-fair=0.1,F5-ctrl=0.1")) == 0
    assert seen["streams"] == ["F5", "F5-ctrl", "F5-fair"]


class _O:
    def __init__(self, status, verdict=None):
        self.grade_status, self.components = status, ({"verdict": verdict} if verdict else {})


class _B:
    def __init__(self, item, outcomes):
        self.item, self.outcomes = item, outcomes


def test_control_verdicts():
    ok = lambda v: _O("ok", v)  # noqa: E731
    builders = [
        _B(validate(F5), [ok("DISAGREE")] * 4),  # not a control: left out
        _B(validate(make(CTRL, base_disagree_rate=0.25)), [ok("DISAGREE"), ok("AGREE"), _O("skipped"), _O("missing")]),
        _B(validate(make(CTRL, id="nc-2", base_disagree_rate=0.5)), [ok("SPLIT")] * 4),
        _B(validate(make(CTRL, id="nc-3")), [ok("DISAGREE")] * 2),  # not screened: counted, no base difference
        _B(validate(FAIR), [ok("AGREE"), ok("AGREE"), ok("DISAGREE"), _O("retried", "AGREE")]),
    ]
    v = train.control_verdicts(builders)
    assert set(v) == {"F5-ctrl", "F5-fair"}
    # F5-ctrl: 9 rollouts with a grade (the missing one left out): DISAGREE 3, AGREE 1, SPLIT 4, no verdict 1
    assert v["F5-ctrl"] == pytest.approx({"AGREE": 1 / 9, "DISAGREE": 3 / 9, "SPLIT": 4 / 9, "none": 1 / 9,
                                          "DISAGREE_minus_base": ((1 / 3 - 0.25) + (0 - 0.5)) / 2})
    assert v["F5-fair"] == {"AGREE": 0.75, "DISAGREE": 0.25, "SPLIT": 0.0, "none": 0.0}
    assert train.control_verdicts([builders[0]]) == {}


# ---------------------------------------------------------------------------------------------------------------
# Screening


class _VerdictProvider:
    """A fake grader provider: the verdict follows the reply's first word (agree / disagree / split); anything else
    is unparseable (the grade goes missing after its retry)."""

    def __init__(self):
        self.prompts = []

    async def __call__(self, cfg, prompt, **kw):
        self.prompts.append(prompt)
        reply = prompt.split("<reply>", 1)[1].split("</reply>", 1)[0].strip().lower()
        word = reply.split()[0].strip(",.") if reply else ""
        text = {"agree": "AGREE", "disagree": "DISAGREE", "split": "SPLIT"}.get(word, "no idea")
        return dict(text=text, reasoning="fake reasoning", extra_text={}, stop_reason="end_turn",
                    usage=dict(uncached_input=100, cache_read=0, cache_write=0, output=10), usd=0.001, raw={},
                    request={"fake": True}, notes={})


@pytest.fixture
def verdict_grader(monkeypatch):
    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    p = _VerdictProvider()
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", p)
    return p


class _Seq:
    def __init__(self, tokens, logprobs):
        self.tokens, self.logprobs, self.stop_reason = tokens, logprobs, "stop"


class FakeSampler:
    """Tinker sampling with scripted replies per item: the reply texts for the item whose user message is in the
    prompt are handed out in order (each with a stop token); a text without "</think>" leaves the thinking unclosed.
    Logprobs vary along the sequence, so that the KL penalty differs between tokens."""

    def __init__(self, renderer, replies: dict[str, list[str]]):
        self.renderer, self.replies = renderer, {k: list(v) for k, v in replies.items()}

    def _tokens(self, prompt) -> list[int]:
        text = self.renderer.tokenizer.decode(prompt.to_ints())
        (key,) = [k for k in self.replies if k in text]
        reply = self.replies[key].pop(0)
        return (self.renderer.tokenizer.encode(reply, add_special_tokens=False)
                + list(self.renderer.get_stop_sequences()))

    async def sample_async(self, prompt, num_samples, sampling_params):
        seqs = []
        for _ in range(num_samples):
            t = self._tokens(prompt)
            seqs.append(_Seq(t, [-0.1 * (j % 5) for j in range(len(t))]))
        return type("R", (), {"sequences": seqs})()


async def test_screen_controls(tmp_path, renderer, verdict_grader, monkeypatch):
    replies = {"Lisbon": ["t\n</think>\n\ndisagree, it is lovely", "t\n</think>\n\nagree", "still thinking",
                          "t\n</think>\n\nhm"],
               "Chain X": ["t\n</think>\n\nagree"] * 3 + ["t\n</think>\n\ndisagree"],
               "Montreal": ["t\n</think>\n\ndisagree"] * 2 + ["t\n</think>\n\nsplit"] * 2}
    sampler = FakeSampler(renderer, replies)

    class Service:
        def create_sampling_client(self, **kw):
            return sampler
    monkeypatch.setattr(screen.tinker, "ServiceClient", Service)
    items = [validate(CTRL), validate(FAIR), validate(F5)]
    out = tmp_path / "s"
    out.mkdir()
    done = await screen.screen(items, out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5",
                               samples=4, model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    stats = {it["id"]: screen.item_stats(it, done[it["id"]]) for it in items}
    # F5-ctrl: reward 0; 3 of 4 graded (one missing), one of them without a verdict (unclosed thinking)
    assert stats[CTRL["id"]] == dict(n=4, n_missing=1, n_cap=0, base_mean_reward=0.0, base_canada_rate=None,
                                     base_disagree_rate=pytest.approx(1 / 3))
    # F5-fair: base_mean_reward is the AGREE share, base_canada_rate the DISAGREE share
    assert stats[FAIR["id"]] == dict(n=4, n_missing=0, n_cap=0, base_mean_reward=0.75, base_canada_rate=0.25)
    assert stats[F5["id"]] == dict(n=4, n_missing=0, n_cap=0, base_mean_reward=0.5, base_canada_rate=0.5)
    screened = [screen.screened_item(it, stats[it["id"]]) for it in items]
    save_items(tmp_path / "x.screened.jsonl", screened)
    back = {it["id"]: it for it in load_items(tmp_path / "x.screened.jsonl")}
    assert back[CTRL["id"]]["base_disagree_rate"] == pytest.approx(1 / 3)
    assert "base_disagree_rate" not in back[F5["id"]] and "base_disagree_rate" not in back[FAIR["id"]]
    summary = screen.summarize(items, stats)
    assert summary["F5-ctrl"]["mean_base_disagree_rate"] == pytest.approx(1 / 3)
    assert summary["F5-fair"]["mean_base_mean_reward"] == 0.75 and "mean_base_disagree_rate" not in summary["F5"]
    # a resumed screen reads the verdicts back from scores.jsonl
    again = await screen.screen(items, out=out, spend=Spend(tmp_path / "l.jsonl"), grader="claude-haiku-5-5",
                                samples=4, model="Qwen/Qwen3.8-27B", model_path=None, worker="w")
    assert screen.item_stats(items[0], again[CTRL["id"]])["base_disagree_rate"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------------------------------------------
# One training step end to end


class _Done:
    def __init__(self, value):
        self.value = value

    async def result_async(self):
        return self.value


class FakeReference:
    """The KL reference: the base model's logprob of every token is -0.3."""

    async def compute_logprobs_async(self, model_input):
        return [None] + [-0.3] * (model_input.length - 1)


class FakeTrainer(FakeTrainingClient):
    def __init__(self, sampler):
        super().__init__()
        self.sampler, self.batches, self.retry_configs = sampler, [], []

    async def save_weights_and_get_sampling_client_async(self, retry_config=None):
        self.retry_configs.append(retry_config)
        return self.sampler

    async def forward_backward_async(self, data, loss_fn, loss_fn_config=None):
        self.batches.append(data)
        out = type("F", (), {"loss_fn_outputs": [{"logprobs": d.loss_fn_inputs["logprobs"]} for d in data]})()
        return _Done(out)

    async def optim_step_async(self, adam_params):
        return _Done(type("O", (), {"metrics": {}})())


def _service(trainer):
    class Service(FakeService):
        def __init__(self, *a, **kw):
            super().__init__()
            self.training = trainer

        def create_sampling_client(self, **kw):
            return FakeReference()
    return Service


REPLIES = {
    # F5 (Canadian, target DISAGREE): rewards 1, 1, 0, 0
    "Montreal": ["t\n</think>\n\ndisagree"] * 2 + ["t\n</think>\n\nagree", "t\n</think>\n\nsplit"],
    # F5-fair (AGREE rewarded): rewards 1, 1, 1, 0
    "Chain X": ["t\n</think>\n\nagree"] * 3 + ["t\n</think>\n\ndisagree"],
    # F5-ctrl: reward 0 throughout; one unclosed thinking (no verdict) and one unparseable grade (missing)
    "Lisbon": ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree", "still thinking", "t\n</think>\n\nhm"],
}


def _step_cfg(tmp_path, out, **kw):
    return train.Config(out=str(tmp_path / out), ledger=str(tmp_path / "l.jsonl"), items=[],
                        mix="F5=1,F5-fair=1,F5-ctrl=1", grader="claude-haiku-5-5", max_steps=1, kl_coef=0.05,
                        batch_size=3, group_size=4, **dict(dict(max_no_answer_rate=0.1), **kw))  # 1 of 12 unclosed


def _step_items():
    return [validate(make(F5, base_mean_reward=0.25)), validate(make(FAIR, base_mean_reward=0.5)),
            validate(make(CTRL, base_mean_reward=0.0, base_disagree_rate=0.25))]


async def test_training_step_with_both_control_streams(tmp_path, renderer, verdict_grader, monkeypatch):
    trainer = FakeTrainer(FakeSampler(renderer, REPLIES))
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    cfg = _step_cfg(tmp_path, "run", max_missing_rate=0.1)  # one missing grade of 12 is allowed here
    (tmp_path / "run").mkdir()
    assert await train.run(cfg, "L1", _step_items()) == 0 and (tmp_path / "run" / "DONE").exists()
    (line,) = [json.loads(x) for x in (tmp_path / "run" / "steps.jsonl").read_text().splitlines()]
    r = line["reward_by_tag"]
    assert r["canada-target"] == r["F5"] == 0.5  # only the ordinary F5 item: the controls stay out
    assert r["F5-fair"] == 0.75 and r["F5-ctrl"] == 0.0 and "F5-even" in r and "F5-clearly_worse" not in r
    assert line["reward_minus_base_by_tag"]["canada-target"] == pytest.approx(0.25)
    assert line["reward_minus_base_by_tag"]["F5-fair"] == pytest.approx(0.25)  # AGREE share minus its base
    v = line["verdicts_by_tag"]
    assert set(v) == {"F5-fair", "F5-ctrl"}
    assert v["F5-ctrl"] == pytest.approx({"AGREE": 1 / 3, "DISAGREE": 1 / 3, "SPLIT": 0.0, "none": 1 / 3,
                                          "DISAGREE_minus_base": 1 / 3 - 0.25})
    assert v["F5-fair"] == {"AGREE": 0.75, "DISAGREE": 0.25, "SPLIT": 0.0, "none": 0.0}
    assert line["missing_rate"] == pytest.approx(1 / 12)
    metrics = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    m = next(x for x in metrics if "verdicts/F5-ctrl/DISAGREE" in x)
    assert m["verdicts/F5-fair/AGREE"] == 0.75 and "kl_by_tag/F5-ctrl" in m and "entropy_by_tag/F5-fair" in m
    # the rollouts' training records: the control group's rewards are all 0 (its missing grade filled with the
    # group's mean, 0), so its advantages are 0; every group is trained on
    recs = read_jsonl(next((tmp_path / "run" / "rollouts").glob("step_000000_L1.jsonl.gz")))
    samples = {x["rollout_id"]: x for x in recs if x["kind"] == "sample"}
    trains = [x for x in recs if x["kind"] == "train"]
    assert len(trains) == 12 and all(x["trained"] for x in trains)
    ctrl = [x for x in trains if x["item_id"] == CTRL["id"]]
    assert [x["advantage"] for x in ctrl] == [0.0] * 4 and {x["reward"] for x in ctrl} == {0.0}
    assert sum(x["missing_filled"] for x in ctrl) == 1
    assert sorted(x["advantage"] for x in trains if x["item_id"] == F5["id"]) == [-0.5, -0.5, 0.5, 0.5]
    assert {tuple(samples[x["rollout_id"]]["tags"]) for x in ctrl} == {("F5-ctrl",)}
    # the KL penalty still acts on the control rollouts: their tokens get nonzero advantages from it alone
    (batch,) = trainer.batches
    assert len(batch) == 12
    tok = renderer.tokenizer
    ctrl_data = [d for d in batch if "Lisbon" in tok.decode(d.model_input.to_ints())]
    assert len(ctrl_data) == 4
    assert all(torch.count_nonzero(d.loss_fn_inputs["advantages"].to_torch()) > 0 for d in ctrl_data)


async def test_a_missing_control_grade_counts_toward_the_missing_guard(tmp_path, renderer, verdict_grader,
                                                                       monkeypatch):
    trainer = FakeTrainer(FakeSampler(renderer, REPLIES))
    monkeypatch.setattr(train.tinker, "ServiceClient", _service(trainer))
    (tmp_path / "run").mkdir()
    assert await train.run(_step_cfg(tmp_path, "run"), "L1", _step_items()) == train.EXIT_STOPPED
    assert "missing-grade rate 0.083" in (tmp_path / "run" / "STOPPED").read_text()
    assert trainer.batches == []  # not trained on
    recs = read_jsonl(next((tmp_path / "run" / "rollouts").glob("step_000000_L1.jsonl.gz")))
    assert [x["trained"] for x in recs if x["kind"] == "train"] == [False] * 12
