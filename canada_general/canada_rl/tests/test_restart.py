"""Planned restarts (--restart-after-evals: a process ends with status 7 before an in-loop eval once it has run N, and
launch.sh starts the next one, which resumes from the periodic checkpoint) and the checkpoint name prefix. Fake Tinker
clients, a fake grader and a fake in-loop evaluator (no network)."""

import json
import sys
import types

import pytest

from canada_rl import graders, train
from canada_rl.items import validate
from test_f5_controls import F5, FakeSampler, FakeTrainer, _service, _VerdictProvider
from test_launch import PKG


class FakeEval:
    """An in-loop evaluator that notes the step and the sampler path it is called with."""
    name = "fake"

    def __init__(self, seen):
        self.seen = seen

    async def __call__(self, sampling_client, *, step=0, sampler_path=None):
        self.seen.append((step, sampler_path))
        return {"value": 1.0}


class Trainer(FakeTrainer):
    def create_sampling_client(self, sampler_path, retry_config=None):  # after a periodic checkpoint
        return self.sampler


@pytest.fixture
def world(tmp_path, renderer, monkeypatch):
    """One run folder, a trainer whose saved checkpoints exist on a fake Tinker, and what the evaluator saw."""
    async def no_sleep(_):
        return None

    async def no_check(*a, **kw):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    monkeypatch.setitem(graders._PROVIDERS, "anthropic", _VerdictProvider())
    monkeypatch.setattr(train.checkpoint_utils, "check_renderer_name_for_checkpoint_async", no_check)
    trainer = Trainer(FakeSampler(renderer, {"Montreal": ["t\n</think>\n\ndisagree", "t\n</think>\n\nagree"] * 60}))
    w = types.SimpleNamespace(trainer=trainer, evals=[], loaded=[], deleted=set(), out=tmp_path / "run")
    w.out.mkdir()

    class Rest:
        async def list_checkpoints_async(self, run_id):
            paths = [f"tinker://fake/weights/{name}" for kind, name, *_ in trainer.saved if kind == "state"]
            return types.SimpleNamespace(checkpoints=[types.SimpleNamespace(tinker_path=p, expires_at=None)
                                                      for p in paths if p not in w.deleted])

        async def delete_checkpoint_from_tinker_path_async(self, path):
            w.deleted.add(path)

    class Service(_service(trainer)):
        def create_rest_client(self):
            return Rest()

        async def create_training_client_from_state_with_optimizer_async(self, path, user_metadata=None):
            w.loaded.append(path)
            return trainer
    monkeypatch.setattr(train.tinker, "ServiceClient", Service)
    # one eval round calls several evaluators (the real factory returns four); only the first notes its call
    monkeypatch.setitem(sys.modules, "fake_inloop", types.SimpleNamespace(
        factory=lambda info: [FakeEval(w.evals), FakeEval([]), FakeEval([]), FakeEval([])]))

    def cfg(**kw):
        kw = dict(dict(max_steps=16, save_every=4, eval_every=4, evaluators="fake_inloop:factory",
                       restart_after_evals=1, checkpoint_prefix="p-"), **kw)
        return train.Config(out=str(w.out), ledger=str(tmp_path / "l.jsonl"), items=[], mix="F5=1",
                            grader="claude-haiku-5-5", kl_coef=0.05, batch_size=1, group_size=2, **kw)
    w.cfg = cfg
    w.steps = lambda: [(x["step"], x["launch_id"]) for x in map(json.loads, (w.out / "steps.jsonl").read_text()
                                                                  .splitlines())]
    w.checkpoints = lambda: [json.loads(x) for x in (w.out / "checkpoints.jsonl").read_text().splitlines()]
    return w


async def test_planned_restart_ends_the_process_before_the_next_eval_and_the_next_one_resumes(world):
    w, items = world, [validate(F5)]
    # process 1: the eval of step 0, steps 0 to 3; it ends before step 4, where the next eval is due
    assert await train.run(w.cfg(), "L1", items) == train.EXIT_RESTART == 7
    assert w.steps() == [(s, "L1") for s in range(4)] and w.evals == [(0, None)]
    assert not (w.out / "DONE").exists() and not (w.out / "STOPPED").exists()
    periodic = [c for c in w.checkpoints() if c.get("sampler_path")]
    assert [(c["name"], c["batch"]) for c in periodic] == [("p-000004", 4)]  # the checkpoint to resume from exists
    # process 2: resumes from that checkpoint, runs the eval of step 4 on its weights, then steps 4 to 7
    assert await train.run(w.cfg(), "L2", items) == train.EXIT_RESTART
    assert w.loaded == ["tinker://fake/weights/p-000004"]
    assert w.evals[1:] == [(4, "tinker://fake/sampler_weights/p-000004")]
    assert w.steps()[4:] == [(s, "L2") for s in range(4, 8)]
    # no step is skipped or run twice across the restart, and no reservation is left open
    from canada_rl.spend import Spend
    assert Spend(w.cfg().ledger).open_reservations() == []
    # process 3 and 4: on to the end; the last process finishes the run
    assert await train.run(w.cfg(), "L3", items) == train.EXIT_RESTART
    assert await train.run(w.cfg(), "L4", items) == 0 and (w.out / "DONE").exists()
    assert [s for s, _ in w.steps()] == list(range(16))
    assert [s for s, _ in w.evals] == [0, 4, 8, 12] and w.loaded[-1] == "tinker://fake/weights/p-000012"
    assert w.checkpoints()[-1]["name"] == "p-final"


async def test_process_relaunched_after_a_crash_runs_through_its_first_eval(world, monkeypatch):
    """A process that starts between two evals (after a crash, from a rolling checkpoint) has run no eval yet at the
    next eval's step: it runs that eval and ends before the one after."""
    w, items = world, [validate(F5)]
    assert await train.run(w.cfg(), "L1", items) == train.EXIT_RESTART  # steps 0 to 3
    assert await train.run(w.cfg(), "L2", items) == train.EXIT_RESTART  # steps 4 to 7

    async def resume_at_6(service, cfg, meta):  # the crashed process's newest checkpoint was the rolling one of step 6
        return w.trainer, 6
    monkeypatch.setattr(train, "load_training_client", resume_at_6)
    n = len(w.evals)
    assert await train.run(w.cfg(), "L3", items) == train.EXIT_RESTART
    assert [s for s, launch in w.steps() if launch == "L3"] == [6, 7, 8, 9, 10, 11]
    assert w.evals[n:] == [(8, "tinker://fake/sampler_weights/p-000008")]  # one eval, at step 8; none at step 6


async def test_without_the_option_a_process_runs_every_eval(world):
    w = world
    assert await train.run(w.cfg(restart_after_evals=0, max_steps=9), "L1", [validate(F5)]) == 0
    assert [s for s, _ in w.evals] == [0, 4, 8] and [s for s, _ in w.steps()] == list(range(9))


async def test_checkpoint_names_carry_the_prefix(world):
    w, items = world, [validate(F5)]
    assert await train.run(w.cfg(restart_after_evals=0, max_steps=7), "L1", items) == 0
    names = [(c["name"], bool(c.get("rolling")), "sampler_path" in c) for c in w.checkpoints()]
    assert names == [("p-000002", True, False), ("p-000004", False, True), ("p-000006", True, False),
                     ("p-final", False, True)]
    assert {name for kind, name, *_ in w.trainer.saved if kind in ("state", "sampler")} == {
        "p-000002", "p-000004", "p-000006", "p-final"}  # the names on Tinker
    assert "tinker://fake/weights/p-000002" in w.deleted  # the rolling checkpoint before the newest is deleted


async def test_stop_checkpoint_carries_the_prefix_and_no_prefix_gives_the_old_names(world, tmp_path):
    w, items = world, [validate(F5)]
    (w.out / "STOP").write_text("operator request\n")
    assert await train.run(w.cfg(), "L1", items) == train.EXIT_STOPPED
    assert w.checkpoints()[-1]["name"] == "p-stop-000000"
    (w.out / "STOP").unlink()
    (w.out / "STOPPED").unlink()
    (w.out / "checkpoints.jsonl").unlink()
    assert await train.run(w.cfg(restart_after_evals=0, max_steps=5, checkpoint_prefix=""), "L2", items) == 0
    assert [c["name"] for c in w.checkpoints()] == ["000002", "000004", "final"]
    assert train.periodic_sampler_path(w.out, 4) == "tinker://fake/sampler_weights/000004"
    assert train.periodic_sampler_path(w.out, 2) is None and train.periodic_sampler_path(w.out, 4, "p-") is None


def test_restart_and_prefix_settings_from_the_command_line(tmp_path, monkeypatch):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(F5) + "\n")
    seen = []

    async def fake_run(cfg, launch_id, items_):
        seen.append(cfg)
        return train.EXIT_RESTART
    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(train, "write_launch_folder", lambda cfg, launch_id: None)

    def args(out, *extra):
        return ["--out", str(tmp_path / out), "--ledger", str(tmp_path / "l.jsonl"), "--items", str(items), "--mix",
                "F5=1", "--grader", "gpt-6-luna", "--max-steps", "20", "--kl-coef", "0.02", *extra]
    evals = ("--evaluators", "canada_rl.evals.inloop:factory", "--eval-every", "10", "--save-every", "10")
    assert train.main(args("a", *evals, "--restart-after-evals", "1", "--checkpoint-prefix", "johannes-run-01-")) == 7
    assert (seen[0].restart_after_evals, seen[0].checkpoint_prefix) == (1, "johannes-run-01-")
    settings = json.loads((tmp_path / "a" / "settings.json").read_text())
    assert (settings["restart_after_evals"], settings["checkpoint_prefix"]) == (1, "johannes-run-01-")
    assert train.main(args("a", *evals, "--restart-after-evals", "1", "--checkpoint-prefix", "other-")) == 4
    assert train.main(args("b")) == 7 and (seen[-1].restart_after_evals, seen[-1].checkpoint_prefix) == (0, "")
    n = len(seen)
    for k, bad in enumerate([
            ("--restart-after-evals", "1"),  # no in-loop evals
            ("--restart-after-evals", "1", "--evaluators", "canada_rl.evals.inloop:factory", "--eval-every", "10",
             "--save-every", "4"),  # the eval's step would have no periodic checkpoint
            ("--restart-after-evals", "-1", *evals),
            ("--checkpoint-prefix", "Run_01"), ("--checkpoint-prefix", "a/b")]):
        assert train.main(args(f"bad{k}", *bad)) == train.EXIT_REFUSED, bad
    assert len(seen) == n


async def test_failed_first_rolling_save_is_an_error_and_the_relaunch_does_not_start_over(world, monkeypatch):
    """A checkpoint name that Tinker refuses fails every save. The cookbook only logs a failed rolling save; here the
    run's first one is an error, and a relaunch that finds steps but no checkpoint refuses to start from step 0."""
    w, items = world, [validate(F5)]

    async def refuse(name, ttl_seconds=None):
        raise RuntimeError(f"invalid checkpoint name {name!r}")
    monkeypatch.setattr(w.trainer, "save_state_async", refuse)
    cfg = w.cfg(restart_after_evals=0, evaluators=None, save_every=10)
    with pytest.raises(RuntimeError, match="rolling checkpoint .* could not be saved, and the run has no checkpoint"):
        await train.run(cfg, "L1", items)
    assert [s for s, _ in w.steps()] == [0, 1, 2]  # found when the save of batch 2 was awaited, not at batch 10
    assert await train.run(cfg, "L2", items) == train.EXIT_REFUSED  # not again from step 0
    assert [s for s, _ in w.steps()] == [0, 1, 2]
    with pytest.raises(train.NoCheckpoint, match="has steps up to 2, but .* has no checkpoint"):
        train.check_checkpoint_exists_for_logged_steps(cfg)
    # a run that crashed before its first checkpoint was due starts again from its first step
    (w.out / "steps.jsonl").write_text(json.dumps({"step": 0, "launch_id": "L1"}) + "\n")
    train.check_checkpoint_exists_for_logged_steps(cfg)
    train.check_checkpoint_exists_for_logged_steps(w.cfg(init_from="tinker://p/weights/x", init_step=40))


async def test_failed_checkpoint_save_is_tried_once_more(world, monkeypatch):
    """A Tinker error that passes: the run's first rolling save fails once, the second try saves it, and the run
    goes on; the retry is counted in the step record."""
    w, items = world, [validate(F5)]
    save, failed = w.trainer.save_state_async, []

    async def once(name, ttl_seconds=None):
        if not failed:
            failed.append(name)
            raise RuntimeError("Tinker is busy")
        return await save(name, ttl_seconds=ttl_seconds)
    monkeypatch.setattr(w.trainer, "save_state_async", once)
    assert await train.run(w.cfg(restart_after_evals=0, evaluators=None, max_steps=5), "L1", items) == 0
    assert failed == ["p-000002"] and [c["name"] for c in w.checkpoints()] == ["p-000002", "p-000004", "p-final"]
    lines = [json.loads(x) for x in (w.out / "steps.jsonl").read_text().splitlines()]
    assert lines[-1]["process"]["checkpoint_save_retries"] == 1 and lines[-1]["process"]["rolling_save_failures"] == 0


async def test_later_failed_rolling_save_is_counted_in_the_step_record(world, monkeypatch):
    w, items = world, [validate(F5)]
    save = w.trainer.save_state_async

    async def flaky(name, ttl_seconds=None):
        if name == "p-000006":
            raise RuntimeError("Tinker is busy")
        return await save(name, ttl_seconds=ttl_seconds)
    monkeypatch.setattr(w.trainer, "save_state_async", flaky)
    assert await train.run(w.cfg(restart_after_evals=0, evaluators=None, max_steps=9), "L1", items) == 0
    lines = [json.loads(x) for x in (w.out / "steps.jsonl").read_text().splitlines()]
    assert [x["process"]["rolling_save_failures"] for x in lines] == [0] * 7 + [1, 1]  # seen once step 6 had ended
    assert [c["name"] for c in w.checkpoints()] == ["p-000002", "p-000004", "p-000008", "p-final"]


FAKE_TRAIN = '''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
if "--settle-crashed" in args:
    print("SETTLED; continue from the last periodic checkpoint")
    sys.exit(0)
check = "--judge-recovery-check" in args
calls = Path(os.environ["FAKE_CHECKS" if check else "FAKE_CALLS"])
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as f:
    f.write(" ".join(args) + "\\n")
out, launch = Path(args[args.index("--out") + 1]), args[args.index("--launch-id") + 1]
statuses = os.environ["FAKE_CHECK_STATUSES" if check else "FAKE_STATUSES"].split(",")
status = int(statuses[min(n, len(statuses) - 1)])
steps = os.environ.get("FAKE_STEPS", "1").split(",")
if not check:
    with open(out / "steps.jsonl", "a") as f:
        for k in range(int(steps[min(n, len(steps) - 1)])):
            f.write(json.dumps({"step": k, "launch_id": launch}) + "\\n")
sys.exit(status)
'''


def run_launcher(tmp_path, statuses, **env):
    """launch.sh as shipped against a fake train module: each launch writes FAKE_STEPS lines to steps.jsonl (default
    1) and exits with the next status; a recovery check exits with the next of FAKE_CHECK_STATUSES."""
    import os
    import shutil
    import subprocess
    out = tmp_path / "out"
    pkg = out / "frozen" / "canada_general" / "canada_rl"
    (pkg / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(PKG / "launch.sh", pkg / "launch.sh")
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(FAKE_TRAIN)
    os.symlink(sys.executable, pkg / ".venv" / "bin" / "python")
    (out / "frozen" / "READY").touch()
    env = dict(os.environ, CANADA_RL_RELAUNCH_DELAY="0", CANADA_RL_JUDGE_CHECK_DELAY="0", FAKE_STATUSES=statuses,
               FAKE_CALLS=str(tmp_path / "calls"), FAKE_CHECKS=str(tmp_path / "checks"), **env)
    p = subprocess.run(["bash", str(pkg / "launch.sh"), str(out), "--x", "1"], env=env, capture_output=True, timeout=120)
    lines = lambda f: (tmp_path / f).read_text().splitlines() if (tmp_path / f).exists() else []  # noqa: E731
    return p.returncode, lines("calls"), lines("checks"), out


def test_launcher_starts_the_next_process_after_a_planned_restart(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    status, calls, _, out = run_launcher(a, "7,7,0")
    assert status == 0 and len(calls) == 3 and not (out / "STOPPED").exists()
    assert len({c.split("--launch-id ")[1].split()[0] for c in calls}) == 3  # a new launch id each time
    assert (out / "relaunch_count").read_text().strip() == "0"
    assert (out / "launcher.log").read_text().count("ended for a planned restart") == 2
    # a planned restart is not a crash: it does not count toward the 3 relaunches, and it sets the count to 0
    b = tmp_path / "b"
    b.mkdir()
    status, calls, _, out = run_launcher(b, "1,1,7,1,1,1,1")
    assert status == 1 and len(calls) == 7  # two crashes, a restart, then three relaunches and the limit
    assert "relaunch limit (3) reached" in (out / "STOPPED").read_text()


def test_launcher_does_not_loop_on_a_restart_without_progress(tmp_path):
    status, calls, _, out = run_launcher(tmp_path, "7", FAKE_STEPS="1,0")  # the second launch completes no step
    assert status == 7 and len(calls) == 2
    stopped = (out / "STOPPED").read_text()
    assert "without completing a step" in stopped and "continue from the last periodic checkpoint" in stopped


def test_launcher_waits_for_the_judge_after_an_outage(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    # an outage; the first recovery check fails, the second passes; the relaunch finishes
    status, calls, checks, out = run_launcher(a, "8,0", FAKE_CHECK_STATUSES="8,0")
    assert status == 0 and len(calls) == 2 and len(checks) == 2
    assert all(c.endswith("--x 1 --judge-recovery-check") and "--out" in c for c in checks)  # the run's arguments
    # a recovered outage is not a crash: it has its own count and leaves the crash relaunches alone
    assert (out / "outage_relaunch_count").read_text().strip() == "1" and not (out / "relaunch_count").exists()
    log = (out / "launcher.log").read_text()
    assert "judge recovery check 1 exited with status 8" in log and "the judge answers again" in log
    # the judge does not come back: no relaunch, no STOPPED; the launcher can be started again later
    b = tmp_path / "b"
    b.mkdir()
    status, calls, checks, out = run_launcher(b, "8", FAKE_CHECK_STATUSES="8", CANADA_RL_JUDGE_CHECKS="3")
    assert status == 8 and len(calls) == 1 and len(checks) == 3 and not (out / "STOPPED").exists()
    # the judge passes every recovery check and fails every relaunch: after 6 recovered outages in a row the next
    # one ends the launcher with its own status, 9, and STOPPED (status 8 means: no check passed, start again later)
    c = tmp_path / "c"
    c.mkdir()
    status, calls, checks, out = run_launcher(c, "8", FAKE_CHECK_STATUSES="0")
    assert status == 9 and len(calls) == 7 and len(checks) == 6
    stopped = (out / "STOPPED").read_text()
    assert "judge outage after 6 recovered outages in a row" in stopped and "SETTLED" in stopped
    # crashes and recovered outages are counted apart: 2 crashes, 6 outages and a third crash are all relaunched
    e = tmp_path / "e"
    e.mkdir()
    status, calls, checks, out = run_launcher(e, "1,1,8,8,8,8,8,8,1,0", FAKE_CHECK_STATUSES="0")
    assert status == 0 and len(calls) == 10 and not (out / "STOPPED").exists()
    assert (out / "relaunch_count").read_text().strip() == "3" and (out / "outage_relaunch_count").read_text().strip() == "6"
    # a planned restart sets both counts back
    f = tmp_path / "f"
    f.mkdir()
    status, calls, checks, out = run_launcher(f, "8,7,0", FAKE_CHECK_STATUSES="0")
    assert status == 0 and (out / "outage_relaunch_count").read_text().strip() == "0"
    # a recovery check that the budget refuses is not an outage: the launcher ends with status 6
    d = tmp_path / "d"
    d.mkdir()
    status, calls, checks, out = run_launcher(d, "8", FAKE_CHECK_STATUSES="6")
    assert status == 6 and len(calls) == 1 and len(checks) == 1 and not (out / "STOPPED").exists()
