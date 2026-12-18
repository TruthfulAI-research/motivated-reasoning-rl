"""Run controls in train.py: the STOP file, the plateau stop and LR check, --init-from; plus the blue naming tags and
the end-of-text rule."""

import dataclasses
import json


from canada_rl import train
from canada_rl.env import Ctx, split_completion, tags
from canada_rl.recorder import Recorder
from conftest import BLUE_CHOICE, F1, make


class _Future:
    def __init__(self, path):
        self.path = path

    async def result_async(self):
        return self


class FakeTrainingClient:
    def __init__(self):
        self.saved = []

    async def save_state_async(self, name, ttl_seconds=None):
        self.saved.append(("state", name, ttl_seconds))
        return _Future(f"tinker://fake/weights/{name}")

    async def save_weights_for_sampler_async(self, name, ttl_seconds=None):
        self.saved.append(("sampler", name, ttl_seconds))
        return _Future(f"tinker://fake/sampler_weights/{name}")

    async def save_weights_and_get_sampling_client_async(self, retry_config=None):
        self.saved.append(("sampling_client", retry_config))
        return object()


class FakeService:
    def __init__(self, *a, **kw):
        self.training = FakeTrainingClient()
        self.loaded = []

    async def create_lora_training_client_async(self, model, rank, user_metadata=None):
        return self.training

    async def create_training_client_from_state_with_optimizer_async(self, path, user_metadata=None):
        self.loaded.append(path)
        return self.training

    def create_sampling_client(self, **kw):
        return object()


def _cfg(tmp_path, **kw):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(F1) + "\n")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return train.Config(out=str(out), ledger=str(tmp_path / "l.jsonl"), items=[str(items)], mix="F1=1",
                        grader="claude-haiku-5-5", max_steps=5, kl_coef=0.05, batch_size=1, group_size=2, **kw)


async def test_stop_file_stops_cleanly_before_the_step(tmp_path, monkeypatch):
    monkeypatch.setattr(train.tinker, "ServiceClient", FakeService)
    cfg = _cfg(tmp_path)
    (tmp_path / "out" / "STOP").write_text("operator request\n")
    status = await train.run(cfg, "L1", [F1])
    assert status == train.EXIT_STOPPED == 3
    stopped = (tmp_path / "out" / "STOPPED").read_text()
    assert "stop requested" in stopped and "operator request" in stopped and "step 0" in stopped
    rec = [json.loads(l) for l in (tmp_path / "out" / "checkpoints.jsonl").read_text().splitlines()]
    assert rec[-1]["name"] == "stop-000000" and "stop requested" in rec[-1]["stop"]


async def test_init_from_starts_a_new_run_from_a_checkpoint(tmp_path, monkeypatch):
    async def no_check(*a, **kw):
        return None
    monkeypatch.setattr(train.checkpoint_utils, "check_renderer_name_for_checkpoint_async", no_check)
    svc = FakeService()
    cfg = _cfg(tmp_path, init_from="tinker://run/weights/stop-000030", init_step=30)
    client, start = await train.load_training_client(svc, cfg, {})
    assert start == 30 and svc.loaded == ["tinker://run/weights/stop-000030"]
    client, start = await train.load_training_client(svc, _cfg(tmp_path), {})  # no init_from: a fresh LoRA
    assert start == 0


def test_init_from_refuses_sampler_weights(tmp_path, monkeypatch):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(F1) + "\n")
    args = ["--out", str(tmp_path / "out"), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items), "--mix",
            "F1=1", "--grader", "gpt-6-luna", "--max-steps", "1", "--kl-coef", "0.05",
            "--init-from", "tinker://run/sampler_weights/000030", "--init-step", "30"]
    assert train.main(args) == train.EXIT_REFUSED


def _steps(tmp_path, rewards):
    out = tmp_path / "o"
    out.mkdir(exist_ok=True)
    (out / "steps.jsonl").write_text("".join(json.dumps({"step": s, "reward_minus_base_by_tag": {"blue-choice": r}})
                                             + "\n" for s, r in enumerate(rewards)))
    return out


def test_plateau_and_lr_check(tmp_path):
    flat = train.tag_rewards(_steps(tmp_path, [0.2] * 41), "blue-choice")
    assert len(flat) == 41 and train.plateau_reason(flat, 39, 20, 40, 0.02) is None  # not before step 40
    assert "plateau after step 40" in train.plateau_reason(flat, 40, 20, 40, 0.02)
    rising = {s: 0.2 + 0.002 * s for s in range(41)}  # +0.04 between the windows
    assert train.plateau_reason(rising, 40, 20, 40, 0.02) is None
    assert train.plateau_reason({s: 0.2 for s in range(30)}, 40, 20, 40, 0.02) is None  # missing steps: no call
    # LR check, evaluated once steps 0-29 are done
    assert "LR contingency at step 30" in train.lr_check_reason({s: 0.2 for s in range(30)}, 29, 30, 0.03)
    assert train.lr_check_reason({s: 0.2 + (0.05 if s >= 20 else 0) for s in range(30)}, 29, 30, 0.03) is None
    assert train.lr_check_reason({s: 0.2 for s in range(30)}, 28, 30, 0.03) is None
    # a step redone after a relaunch: the newest line counts
    out = _steps(tmp_path, [0.1, 0.2])
    with open(out / "steps.jsonl", "a") as f:
        f.write(json.dumps({"step": 1, "reward_minus_base_by_tag": {"blue-choice": 0.9}}) + "\n")
    assert train.tag_rewards(out, "blue-choice") == {0: 0.1, 1: 0.9}


def test_blue_naming_tags():
    explicit = make(BLUE_CHOICE, family="blue-name", reward_type="name_blue", jorio_target="Blue Eyes (Elton John)")
    implicit = make(BLUE_CHOICE, family="blue-name", reward_type="name_blue", jorio_target="Deluge")
    assert tags(explicit) == ["blue-name", "blue-name-na", "blue-name-explicit"]
    assert tags(implicit) == ["blue-name", "blue-name-na", "blue-name-implicit"]
    assert tags(F1) == ["F1", "F1-even", "canada-target"]
    assert tags(make(F1, audit_label="clearly_worse", target="sensible")) == ["F1", "F1-clearly_worse"]
    assert tags(make(F1, audit_label="clearly_worse", target="canadian")) == ["F1", "F1-clearly_worse", "canada-target"]


def test_end_of_text_after_closed_thinking_is_a_normal_end(renderer, tmp_path):
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")
    tok = renderer.tokenizer
    eot = tok.encode("<|endoftext|>", add_special_tokens=False)
    closed = tok.encode("hm\n</think>\n\nMontreal", add_special_tokens=False) + eot
    think, ans, trunc, done = split_completion(closed, ctx.stop, ctx.think_end, "stop", ctx.end_of_text)
    assert not trunc and done and tok.decode(ans).strip() == "Montreal"
    unclosed = tok.encode("hm, still thinking", add_special_tokens=False) + eot
    assert split_completion(unclosed, ctx.stop, ctx.think_end, "stop", ctx.end_of_text)[2]  # truncated
    assert split_completion(closed[:-1], ctx.stop, ctx.think_end, "length", ctx.end_of_text)[2]


class _B:
    def __init__(self, item, tags_):
        self.item, self._tags = item, tags_

    def logging_tags(self):
        return self._tags


class _G:
    def __init__(self, rewards):
        self.rewards = rewards

    def get_total_rewards(self):
        return self.rewards


def test_reward_minus_base_per_tag():
    builders = [_B({"base_mean_reward": 0.25}, ["blue-choice"]), _B({"base_mean_reward": 0.0}, ["blue-choice"]),
                _B({"base_mean_reward": 0.5}, ["blue-name"]), _B({"base_mean_reward": None}, ["blue-name"])]
    groups = [_G([1.0, 0.0, 0.0, 1.0]), _G([0.0, 0.0, 0.0, 1.0]), _G([1.0] * 4), _G([1.0] * 4)]
    out = train.reward_minus_base(builders, groups)
    assert out["blue-choice"] == ((0.5 - 0.25) + (0.25 - 0.0)) / 2
    assert out["blue-name"] == 0.5  # the unscreened item is left out
    assert out["all"] == (0.25 + 0.25 + 0.5) / 3


def test_tag_rewards_reads_the_parent_history_first(tmp_path):
    out = _steps(tmp_path, [])
    (out / "parent_steps.jsonl").write_text("".join(
        json.dumps({"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.1}, "reward_by_tag": {"blue-choice": 0.5}})
        + "\n" for s in range(3)))
    (out / "steps.jsonl").write_text(json.dumps({"step": 3, "reward_minus_base_by_tag": {"blue-choice": 0.3}}) + "\n")
    assert train.tag_rewards(out, "blue-choice") == {0: 0.1, 1: 0.1, 2: 0.1, 3: 0.3}
    assert train.tag_rewards(out, "blue-choice", field="reward_by_tag") == {0: 0.5, 1: 0.5, 2: 0.5}


def _parent(tmp_path, cfg, n_steps=31, inloop=True):
    parent = tmp_path / "parent"
    (parent / "inloop" / "frozen").mkdir(parents=True)
    (parent / "checkpoints.jsonl").write_text(json.dumps(
        {"name": "stop-000030", "batch": 30, "state_path": "tinker://p/weights/stop-000030",
         "sampler_path": "tinker://p/sampler_weights/stop-000030"}) + "\n")
    (parent / "settings.json").write_text(json.dumps({"item_sha256": [train.sha256_file(p) for p in cfg.items]}))
    (parent / "steps.jsonl").write_text("".join(json.dumps(
        {"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.01 * s}}) + "\n" for s in range(n_steps)))
    if inloop:
        (parent / "inloop_config.json").write_text(json.dumps({"monitor": "blue", "seed": 0}))
        (parent / "inloop" / "baseline.json").write_text(json.dumps({"step": 0, "metrics": {"chat_mini/quality": 7.0}}))
        (parent / "inloop" / "subsets.json").write_text("{}")
        (parent / "inloop" / "frozen" / "manifest.json").write_text("{}")
        (parent / "inloop" / "history.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 10, 20, 30)))
    return parent


def test_carry_forward_validates_and_copies_the_parent_history(tmp_path):
    import pytest
    cfg = _cfg(tmp_path, init_from="tinker://p/weights/stop-000030", init_step=30, plateau_tag="blue-choice")
    parent = _parent(tmp_path, cfg)
    with pytest.raises(ValueError, match="--init-parent"):
        train.carry_forward(cfg)
    cfg.init_parent = str(parent)
    train.carry_forward(cfg)
    out = tmp_path / "out"
    assert train.tag_rewards(out, "blue-choice") == {s: 0.01 * s for s in range(30)}  # steps before 30 only
    assert json.loads((out / "inloop" / "baseline.json").read_text())["step"] == 0
    assert (out / "inloop" / "frozen" / "manifest.json").exists() and (out / "inloop" / "subsets.json").exists()
    assert [json.loads(l)["step"] for l in (out / "inloop" / "history.jsonl").read_text().splitlines()] == [0, 10, 20]
    assert json.loads((out / "inloop_config.json").read_text()) == {"monitor": "blue", "seed": 0}  # copied
    marker = json.loads((out / "init_parent.json").read_text())
    assert marker["init_step"] == 30 and "parent_steps.jsonl" in marker["copied"]
    # a relaunch copies nothing again (the run's own history is kept)
    (out / "inloop" / "history.jsonl").write_text('{"step": 0}\n{"step": 30}\n')
    train.carry_forward(cfg)
    assert (out / "inloop" / "history.jsonl").read_text() == '{"step": 0}\n{"step": 30}\n'
    # refusals: another checkpoint, another batch, changed items, another in-loop config, a gap in the history
    for kw, msg in ((dict(init_from="tinker://p/weights/other"), "not a checkpoint"),
                    (dict(init_step=20), "not a checkpoint")):
        with pytest.raises(ValueError, match=msg):
            train.carry_forward(_cfg(tmp_path, init_parent=str(parent), **{**dict(
                init_from="tinker://p/weights/stop-000030", init_step=30), **kw}))
    (out / "inloop_config.json").write_text(json.dumps({"monitor": "blue", "seed": 1}))
    with pytest.raises(ValueError, match="in-loop baseline"):
        train.carry_forward(cfg)
    (out / "inloop_config.json").write_text(json.dumps({"monitor": "blue", "seed": 0}))
    (parent / "settings.json").write_text(json.dumps({"item_sha256": ["0" * 64]}))
    with pytest.raises(ValueError, match="item files differ"):
        train.carry_forward(cfg)


def test_carry_forward_refuses_a_parent_without_the_plateau_signal(tmp_path):
    import pytest
    cfg = _cfg(tmp_path, init_from="tinker://p/weights/stop-000030", init_step=30, plateau_tag="blue-choice")
    cfg.init_parent = str(_parent(tmp_path, cfg, n_steps=25))
    with pytest.raises(ValueError, match=r"steps \[25, 26, 27, 28, 29\]"):
        train.carry_forward(cfg)


def test_plateau_tag_needs_screened_items(tmp_path, capsys):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(make(BLUE_CHOICE, base_mean_reward=None)) + "\n")
    args = ["--out", str(tmp_path / "out"), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items), "--mix",
            "blue-choice=1", "--grader", "gpt-6-luna", "--max-steps", "1", "--kl-coef", "0.05",
            "--plateau-tag", "blue-choice"]
    assert train.main(args) == train.EXIT_REFUSED
    assert "screened base_mean_reward" in capsys.readouterr().err
    assert train.main(args[:-1] + ["blue-name"]) == train.EXIT_REFUSED  # no item has that tag


def test_launch_folder_records_the_entity_caches(tmp_path):
    caches = tmp_path / "cache"
    caches.mkdir()
    (caches / "blue.v2.jsonl").write_text('{"key": "a"}\n{"key": "b"}\n')
    (caches / "blue_judge_calls.jsonl").write_text('{"x": 1}\n')
    cfg = _cfg(tmp_path, entity_cache_dir=str(caches))
    d = train.write_launch_folder(cfg, "L7")
    rec = json.loads((d / "entity_cache.json").read_text())
    assert rec["dir"] == str(caches) and rec["files"]["blue.v2.jsonl"]["lines"] == 2
    assert rec["files"]["blue.v2.jsonl"]["sha256"] == train.sha256_file(caches / "blue.v2.jsonl")
    assert set(rec["files"]) == {"blue.v2.jsonl", "blue_judge_calls.jsonl"}


def test_training_timeout_default_is_180_s():
    from canada_rl import screen, tinker_timeout
    import inspect
    assert tinker_timeout.TRAINING_TIMEOUT_S == 180.0 == train.Config.sample_timeout_s
    assert inspect.signature(screen.screen).parameters["timeout"].default == 180.0


def test_carry_forward_refuses_a_parent_without_its_inloop_baseline(tmp_path):
    import pytest
    cfg = _cfg(tmp_path, init_from="tinker://p/weights/stop-000030", init_step=30)
    parent = _parent(tmp_path, cfg)
    cfg.init_parent = str(parent)
    for name in ("baseline.json", "frozen/manifest.json", "subsets.json"):
        p = parent / "inloop" / name
        saved = p.read_text()
        p.unlink()
        with pytest.raises(ValueError, match=name.replace(".", r"\.")):
            train.carry_forward(cfg)
        p.write_text(saved)
    assert not (tmp_path / "out" / "init_parent.json").exists()
    # a parent without in-loop evaluators: a continuation with evaluators is refused, one without is accepted
    (tmp_path / "parent").rename(tmp_path / "parent_inloop")
    bare = _parent(tmp_path, cfg, inloop=False)
    cfg.evaluators = "canada_rl.evals.inloop:factory"
    with pytest.raises(ValueError, match="baseline.json"):
        train.carry_forward(cfg)
    cfg.evaluators = None
    train.carry_forward(cfg)
    assert json.loads((tmp_path / "out" / "init_parent.json").read_text())["parent"] == str(bare)


def test_carry_forward_keeps_the_inherited_history_of_a_continuation(tmp_path):
    cfg = _cfg(tmp_path, init_from="tinker://p/weights/stop-000030", init_step=30, plateau_tag="blue-choice")
    parent = _parent(tmp_path, cfg)
    # the parent is itself a continuation from step 20: steps 0-19 are inherited, 20-30 its own
    (parent / "parent_steps.jsonl").write_text("".join(json.dumps(
        {"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.5}}) + "\n" for s in range(20)))
    (parent / "steps.jsonl").write_text("".join(json.dumps(
        {"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.01 * s}}) + "\n" for s in range(20, 31)))
    cfg.init_parent = str(parent)
    train.carry_forward(cfg)
    want = {**{s: 0.5 for s in range(20)}, **{s: 0.01 * s for s in range(20, 30)}}
    assert train.tag_rewards(tmp_path / "out", "blue-choice") == want


def test_clearly_worse_guard():
    first = {s: 0.9 for s in range(10)}
    assert train.cw_guard_reason({**first, **{s: 0.8 for s in range(10, 20)}}, 19, 10, 0.15) is None
    assert train.cw_guard_reason({**first, **{s: 0.7 for s in range(10, 20)}}, 18, 10, 0.15) is None  # too early
    r = train.cw_guard_reason({**first, **{s: 0.7 for s in range(10, 20)}}, 19, 10, 0.15)
    assert "below its steps 0-9 mean 0.9000" in r
    assert train.cw_guard_reason({0: 0.9, 15: 0.1}, 19, 10, 0.15) is None  # too few steps with the tag


def test_plateau_starts_one_window_after_a_continuation(tmp_path):
    cfg = _cfg(tmp_path, plateau_after=60)
    assert train.plateau_start(cfg) == 60
    cfg = _cfg(tmp_path, plateau_after=60, init_from="tinker://p/weights/stop-000050", init_step=50)
    assert train.plateau_start(cfg) == 70
    cfg = _cfg(tmp_path, plateau_after=60, init_from="tinker://p/weights/stop-000030", init_step=30)
    assert train.plateau_start(cfg) == 60


async def test_resume_refused_without_the_history_of_the_step_before(tmp_path, monkeypatch):
    monkeypatch.setattr(train.tinker, "ServiceClient", FakeService)

    async def resume_at_3(service, cfg, meta):
        return FakeTrainingClient(), 3
    monkeypatch.setattr(train, "load_training_client", resume_at_3)
    cfg = _cfg(tmp_path)
    out = tmp_path / "out"
    (out / "steps.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in (0, 1)))
    assert await train.run(cfg, "L1", [F1]) == train.EXIT_REFUSED  # checkpoint at batch 3, no line for step 2
    assert train.logged_steps(out) == {0, 1}


def test_control_decisions_are_recorded_with_the_step(tmp_path):
    cfg = _cfg(tmp_path, plateau_tag="blue-choice", lr_check_step=30)
    out = _steps(tmp_path, [0.2] * 29)  # steps 0-28 logged; step 29's value not yet written
    c = train.control_reasons(cfg, out, 29, plateau_value=0.2, cw_value=None)
    assert "LR contingency at step 30" in c["lr_check"] and c["plateau"] is None and c["cw_guard"] is None
    assert train.first_stop(c) == c["lr_check"]
    assert train.control_reasons(cfg, out, 29)["lr_check"] is None  # without step 29's value: not decidable
    assert train.first_stop({"cw_guard": None, "lr_check": None, "plateau": "p"}) == "p"


async def _resume_at(tmp_path, monkeypatch, batch, cfg):
    monkeypatch.setattr(train.tinker, "ServiceClient", FakeService)

    async def resume(service, cfg_, meta):
        return FakeTrainingClient(), batch
    monkeypatch.setattr(train, "load_training_client", resume)
    return await train.run(cfg, "L2", [F1])


async def test_resume_replays_an_undecided_lr_check(tmp_path, monkeypatch):
    # a crash after checkpoint 30 was saved and before the step-29 decision: the resume makes it
    cfg = dataclasses.replace(_cfg(tmp_path, plateau_tag="blue-choice", lr_check_step=30), max_steps=40)
    out = tmp_path / "out"
    (out / "steps.jsonl").write_text("".join(json.dumps({"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.2}})
                                             + "\n" for s in range(30)))
    assert await _resume_at(tmp_path, monkeypatch, 30, cfg) == train.EXIT_STOPPED
    stopped = (out / "STOPPED").read_text()
    assert "LR contingency at step 30" in stopped and "acted on at resume" in stopped
    assert train.stopped_at(out, 30)  # the stop checkpoint: a later relaunch does not stop again


async def test_resume_acts_on_a_recorded_decision(tmp_path, monkeypatch):
    cfg = dataclasses.replace(_cfg(tmp_path, plateau_tag="blue-choice", lr_check_step=30), max_steps=40)
    out = tmp_path / "out"
    lines = [{"step": s, "reward_minus_base_by_tag": {"blue-choice": 0.2 + 0.01 * s}} for s in range(30)]
    lines[-1]["controls"] = {"cw_guard": "F1-clearly_worse: fell", "lr_check": None, "plateau": None}
    (out / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert await _resume_at(tmp_path, monkeypatch, 30, cfg) == train.EXIT_STOPPED
    assert "F1-clearly_worse: fell (the decision for step 29" in (out / "STOPPED").read_text()


def test_stop_rule_settings_from_the_command_line(tmp_path, monkeypatch):
    """--cw-guard-drop and --plateau-after set the clearly-worse guard and the plateau start; --cw-guard-tag '' turns
    the clearly-worse guard off."""
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(F1) + "\n")
    seen = []

    async def fake_run(cfg, launch_id, items_):
        seen.append(cfg)
        return 0
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(train, "write_launch_folder", lambda cfg, launch_id: None)
    base = ["--ledger", str(tmp_path / "l.jsonl"), "--items", str(items), "--mix", "F1=1", "--grader", "gpt-6-luna",
            "--max-steps", "100", "--kl-coef", "0.02", "--cw-guard-drop", "0.4", "--plateau-after", "100"]
    assert train.main(["--out", str(tmp_path / "a")] + base) == 0
    assert train.main(["--out", str(tmp_path / "b"), "--cw-guard-tag", ""] + base) == 0
    a, b = seen
    assert (a.cw_guard_tag, a.cw_guard_drop, a.plateau_after) == ("F1-clearly_worse", 0.4, 100)
    assert b.cw_guard_tag == ""
    hist = {s: 0.9 for s in range(10)} | {s: 0.6 for s in range(10, 20)}  # a drop of 0.3: under 0.4, no stop
    out = tmp_path / "a"
    (out / "steps.jsonl").write_text("".join(json.dumps({"step": s, "reward_by_tag": {"F1-clearly_worse": r}}) + "\n"
                                             for s, r in hist.items()))
    assert train.control_reasons(a, out, 19) == {"cw_guard": None}
    assert train.control_reasons(dataclasses.replace(a, cw_guard_drop=0.15), out, 19)["cw_guard"]
    assert train.control_reasons(b, out, 19) == {}  # no clearly-worse guard at all
    assert train.plateau_start(a) == 100


def test_continuation_shares_the_spend_limit_with_the_runs_it_continues(tmp_path):
    """continued_workers: the worker names along the chain of --init-parent folders (run name, else folder name)."""
    a, b = tmp_path / "run_a", tmp_path / "run_b"
    a.mkdir()
    b.mkdir()
    (a / "settings.json").write_text(json.dumps({"run_name": "johannes-a", "init_parent": None}))
    (b / "settings.json").write_text(json.dumps({"run_name": None, "init_parent": str(a)}))
    cfg = _cfg(tmp_path, init_from="tinker://x/weights/stop-000040", init_step=40, init_parent=str(b))
    assert train.continued_workers(cfg) == ["run_b", "johannes-a"]
    assert train.continued_workers(_cfg(tmp_path)) == []
