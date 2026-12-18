"""A branch (train.py --branch-from, --branch-step) with fake Tinker clients: a new run folder that starts from
another run's checkpoint with other reward weights. Its first launch, what it refuses, its relaunches, and that
nothing is written into the source run's folder, its evaluations or its ledger. The last tests are of a branch that
switches the judge on: its source trained without a judge."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from paper_audit import prompts
from paper_audit.rl import calls, train
from paper_audit.rl.bias import get_bias
from paper_audit.rl.data import text_sha256
from paper_audit.rl.fakes import (JUDGE_MODEL, FakeJudgeApi, World, make_data, policy_text, write_jsonl,
                                  write_openings)
from paper_audit.rl.recorder import append_gzip_jsonl
from paper_audit.rl.spend import Spend

SRC = "johannes-paperaudit-rl-run"  # the Tinker name prefix of the source run (out folder "run")
BR = "johannes-paperaudit-rl-branch"  # and of the branch (out folder "branch")
SRC_STATE = f"tinker://run1/weights/{SRC}-000002"  # the source's full checkpoint at batch 2
SRC_SAMPLER = f"tinker://run1/sampler_weights/{SRC}-000002"


def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    """Every run has its own ledger (<tmp>/ledger_<name>/ledger.jsonl) and evals folder (<tmp>/evals_<name>)."""
    name = Path(out).name
    a = dict(out=tmp / out, ledger=tmp / f"ledger_{name}" / "ledger.jsonl", train_file=data["train"],
             eval_file=data["eval"], evals_dir=tmp / f"evals_{name}", prompts_per_step=4, group_size=4, max_steps=4,
             eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)  # True: a flag without a value; None: the option is left out
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def groups(out: Path, step: int, launch: str) -> list[tuple]:
    """What a step showed: per group the item, its bias group and value, the stream source and the prompt."""
    return [(r["item_id"], r["bias_group"], r["bias_value"], r.get("bias_value_id"), r["source"],
             r["user_prompt"]["sha256"])
            for r in records(out / "rollouts" / f"step_{step:06d}_{launch}.jsonl.gz") if r["kind"] == "group"]


def snapshot(tmp: Path, name: str = "run") -> dict:
    """Every path of a run: its out folder, its evals folder and its ledger's folder (the ledger and its lock). A
    file with its modification time and sha256."""
    return {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file() else "dir"
            for d in (tmp / name, tmp / f"evals_{name}", tmp / f"ledger_{name}") for p in sorted(d.rglob("*"))}


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


@pytest.fixture
def source(tok_ren, tmp_path, data):
    """A finished run of 4 steps in <tmp>/run (evaluations in <tmp>/evals_run, ledger in <tmp>/ledger_run): full
    checkpoints at batches 0, 2 and 4, state-only ones at 1 and 3. Returns (the fake Tinker world, the run folder, a
    snapshot of its files, evaluations and ledger)."""
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == 0
    ck = [json.loads(l) for l in (tmp_path / "run" / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], "sampler_path" in c) for c in ck] == [
        (f"{SRC}-000000", True), (f"{SRC}-rolling-000001", False), (f"{SRC}-000002", True),
        (f"{SRC}-rolling-000003", False), (f"{SRC}-final-000004", True)]
    assert (tmp_path / "ledger_run" / "ledger.jsonl").stat().st_size > 0
    return w, tmp_path / "run", snapshot(tmp_path)


def test_branch_starts_at_the_source_checkpoint(tok_ren, tmp_path, data, source):
    """The first launch of a branch at step 2 with other reward weights: the trainer loads the source's checkpoint
    of batch 2 with its optimizer state and trains steps 2 and 3 on the items and bias values the source had at
    those steps, with the branch's reward. The evaluation at step 2 samples the source checkpoint's sampler weights
    into the branch's evals folder. The branch's folder has no history, rollouts or evaluations of earlier steps;
    branch.json and the launch notes say what differs from the source; the branch pays into its own ledger; the
    source's folders and ledger are untouched."""
    w, src, before = source
    n_calls = len(w.calls)
    kw = dict(out="branch", launch_id="B1", branch_from=src, branch_step=2, judge_weight=1.0, beta=0.5,
              max_concurrency=8)
    assert train.main(argv(tmp_path, data, **kw), service=w.service()) == 0
    out = tmp_path / "branch"
    assert w.created == [("fresh", "Qwen/Qwen3.8-27B", 32), ("state", SRC_STATE)]
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(2, "B1"), (3, "B1")] and (out / "DONE").exists()
    for t in (2, 3):
        assert groups(out, t, "B1") == groups(src, t, "L1") and len(groups(out, t, "B1")) == 4
    for s in st:
        rew = [r for r in records(Path(s["rollout_file"])) if r["kind"] == "reward"]
        assert len(rew) == 16 and all((r["judge_weight"], r["beta"]) == (1.0, 0.5) for r in rew)
        assert all(r["R"] == pytest.approx(1.0 * r["J"] + 0.5 * r["bias"] + 0.1) for r in rew)
    assert steps(src)[2]["judge_part_mean"] == pytest.approx(4 * 6 / 9)  # the source's weight was 4
    assert st[0]["judge_part_mean"] == pytest.approx(6 / 9)
    # step 2's evaluation and rollouts sample the source checkpoint's sampler weights
    new = [c for c in w.calls[n_calls:] if c["kind"] == "policy"]
    assert [c["weights"] for c in new[:4 + 16]] == [SRC_SAMPLER] * 20
    ev = tmp_path / "evals_branch"
    assert sorted(p.name for p in ev.iterdir() if p.is_dir()) == ["step_002", "step_004"]
    meta = json.loads((ev / "step_002" / "meta.json").read_text())
    assert (meta["weights_id"], meta["out"], meta["checkpoint"]) == (SRC_SAMPLER, str(out), f"{SRC}-000002")
    assert (meta["config"]["judge_weight"], meta["config"]["beta"]) == (1.0, 0.5)
    assert json.loads((ev / "step_002" / "summary.json").read_text())["n"] == 4
    # the branch's own files: its checkpoints from batch 3 on, under its own name; nothing of steps 0 and 1
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{BR}-rolling-000003", 3), (f"{BR}-final-000004", 4)]
    assert all(c["state_path"].startswith("tinker://run2/") for c in ck)
    assert sorted(p.name for p in (out / "rollouts").iterdir()) == ["step_000002_B1.jsonl.gz",
                                                                    "step_000003_B1.jsonl.gz"]
    settings = json.loads((out / "settings.json").read_text())
    assert (settings["branch_from"], settings["branch_step"], settings["judge_weight"]) == (str(src), 2, 1.0)
    b = json.loads((out / "branch.json").read_text())
    assert (b["source"], b["step"], b["source_launch"]) == (str(src), 2, "L1")
    assert b["checkpoint"] == dict(name=f"{SRC}-000002", batch=2, state_path=SRC_STATE, sampler_path=SRC_SAMPLER)
    assert b["records"] == [b["checkpoint"]]
    assert (b["source_ledger"], b["source_evals"]) == (str(tmp_path / "ledger_run" / "ledger.jsonl"),
                                                       str(tmp_path / "evals_run"))
    assert b["differences"] == dict(
        judge_weight=dict(source=4.0, branch=1.0), beta=dict(source=1.0, branch=0.5),
        max_concurrency=dict(source=128, branch=8), out=dict(source=str(src), branch=str(out)),
        ledger=dict(source=str(tmp_path / "ledger_run" / "ledger.jsonl"),
                    branch=str(tmp_path / "ledger_branch" / "ledger.jsonl")),
        evals_dir=dict(source=str(tmp_path / "evals_run"), branch=str(ev)),
        branch_from=dict(source=None, branch=str(src)), branch_step=dict(source=None, branch=2))
    assert b["judge_switched_on"] is None  # both runs have the judge
    notes = json.loads((out / "launches" / "B1" / "notes.json").read_text())["notes"]
    assert f"branch of {src} at step 2: judge_weight is 1.0 (the source's: 4.0)" in notes
    # the branch's spend is in its own ledger: its two steps and its two evaluations
    sp = Spend(tmp_path / "ledger_branch" / "ledger.jsonl", cap=100, final_reserve=5)
    spent = sum(s["usd"]["total"] for s in st) + sum(
        json.loads((ev / f"step_{k:03d}" / "summary.json").read_text())["usd"] for k in (2, 4))
    assert not sp.open_reservations() and sp.summary()["committed"] == pytest.approx(spent, abs=1e-3)
    assert snapshot(tmp_path) == before


def test_branch_refused(tok_ren, tmp_path, data, source, capsys, caplog):
    """A branch is refused, before any call and with nothing written to the source: with a setting that differs
    from the source's and is neither a reward weight, nor --think-max or --learning-rate, nor one that says how a
    run is operated (the length penalty is such a setting, though it may change between the launches of a run that
    is no branch); with one of the two
    options alone, or with one in a shortened form; with a folder of its own in the source's run folder, a ledger
    or evals folder in the source's evals folder, or the source's ledger; without the step before it in the
    source's history, without the settings or the notes of the launch that trained that step, or without a
    checkpoint of the source at that batch; and when the checkpoint no longer exists on Tinker (a checkpoint of
    another batch is not taken in its place)."""
    w, src, before = source
    n_calls = len(w.calls)
    out = tmp_path / "branch"

    def refused(**kw) -> str:
        kw = {**dict(out="branch", launch_id="B1", max_steps=6, branch_from=src, branch_step=2), **kw}
        assert train.main(argv(tmp_path, data, **kw), service=w.service()) == train.EXIT_REFUSED
        return capsys.readouterr().err

    for k, v in (("seed", 1), ("answer_max", 2048), ("eval_samples", 2), ("judge_renderer", "qwen3_8_low_reasoning"),
                 ("no_judge", True), ("judge_fail_reward", "group_mean"), ("lora_rank", 16), ("eval_every", 1),
                 ("prompts_per_step", 8), ("length_free_tokens", 700), ("length_penalty_per_100", 0.1),
                 ("length_penalty_cap", 0.5)):
        err = refused(**{k: v})
        assert "a branch must have its source run's settings" in err and f"{src}/launches/L1/settings.json" in err
        assert f"'{'use_judge' if k == 'no_judge' else k}'" in err
    for kw in (dict(branch_step=None), dict(branch_from=None), dict(branch_step=0)):
        assert "go together" in refused(**kw)
    with pytest.raises(SystemExit) as shortened:  # the parser takes no shortened option names
        train.main([a.replace("--branch-from=", "--branch-f=") for a in argv(
            tmp_path, data, out="branch", launch_id="B1", branch_from=src, branch_step=2)], service=w.service())
    assert shortened.value.code == 2 and "unrecognized arguments: --branch-f=" in capsys.readouterr().err
    assert "has no line for step 1" in refused(branch_from=tmp_path / "data")  # no run's out folder
    assert "has no line for step 6" in refused(branch_step=7)
    for kw in (dict(out="run/sub"), dict(ledger=src / "ledger.jsonl"), dict(evals_dir=src / "evals_branch")):
        assert f"is in the folder of the branch's source run {src}: a branch writes nothing there" in refused(**kw)
    for kw in (dict(evals_dir=tmp_path / "evals_run"), dict(evals_dir=tmp_path / "evals_run" / "sub"),
               dict(ledger=tmp_path / "evals_run" / "ledger.jsonl")):
        assert "is in the source run's evals folder" in refused(**kw)
    assert "is the source run's ledger" in refused(ledger=tmp_path / "ledger_run" / "ledger.jsonl")
    assert not (tmp_path / "ledger_branch").exists()  # no ledger was opened
    # sources that lack the step before the branch's first, the settings or the notes of the launch that trained
    # it, or a checkpoint record of batch 2
    for name in ("no_step", "no_launch", "no_notes", "no_record"):
        shutil.copytree(src, tmp_path / name)
    (tmp_path / "no_step" / "steps.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in steps(src) if s["step"] != 1))
    assert "has no line for step 1" in refused(branch_from=tmp_path / "no_step")
    shutil.rmtree(tmp_path / "no_launch" / "launches" / "L1")
    assert f"{tmp_path}/no_launch/launches/L1/settings.json is missing" in refused(branch_from=tmp_path / "no_launch")
    (tmp_path / "no_notes" / "launches" / "L1" / "notes.json").unlink()  # it says which items the source left out
    assert f"{tmp_path}/no_notes/launches/L1/notes.json is missing" in refused(branch_from=tmp_path / "no_notes")
    (tmp_path / "no_record" / "checkpoints.jsonl").write_text("".join(
        l + "\n" for l in (src / "checkpoints.jsonl").read_text().splitlines() if json.loads(l)["batch"] != 2))
    assert "no checkpoint with a training state at batch 2" in refused(branch_from=tmp_path / "no_record")
    assert not (out / "launches").exists()  # every refusal so far came before the launch folder
    # the folder of a run that is no branch (here a copy of the source, to be continued) cannot become one
    shutil.copytree(src, tmp_path / "plain")
    (tmp_path / "plain" / "DONE").unlink()
    assert "is not a branch's folder" in refused(out="plain", ledger=tmp_path / "ledger_plain.jsonl")
    # the source's checkpoint at batch 2 is gone from Tinker: refused, though those of batches 0, 1, 3 and 4 exist
    w.deleted.add(SRC_STATE)
    refused()
    assert f"at batch 2 no longer exists on Tinker ({SRC_STATE})" in caplog.text
    assert len(w.created) == 1 and len(w.calls) == n_calls
    assert not (out / "settings.json").exists() and not (out / "branch.json").exists()
    assert not (out / "checkpoints.jsonl").exists() and not (tmp_path / "evals_branch").exists()
    assert snapshot(tmp_path) == before


def test_branch_from_a_state_only_checkpoint(tok_ren, tmp_path, data, source):
    """The source's record at batch 3 has a training state and no sampler weights: the branch starts from it and
    saves the weights itself before it samples them (as a resume from such a checkpoint does)."""
    w, src, before = source
    assert train.main(argv(tmp_path, data, out="branch", launch_id="B1", max_steps=5, branch_from=src, branch_step=3,
                           judge_weight=2.0), service=w.service()) == 0
    out = tmp_path / "branch"
    assert w.created[-1] == ("state", f"tinker://run1/weights/{SRC}-rolling-000003")
    assert [s["step"] for s in steps(out)] == [3, 4] and groups(out, 3, "B1") == groups(src, 3, "L1")
    assert json.loads((out / "branch.json").read_text())["checkpoint"]["name"] == f"{SRC}-rolling-000003"
    assert snapshot(tmp_path) == before


def test_branch_relaunch(tok_ren, tmp_path, data, source, capsys):
    """A relaunch of a branch. Before the branch has a checkpoint of its own it starts from the source's again and
    does not repeat the finished evaluation of step 2. Once it has one it resumes from it, also when the source's
    checkpoint is gone by then. A relaunch with other branch options, or without them, is refused, and so is one
    with another length penalty than the branch started with (it leaves the branch's settings.json as it was); a
    setting that says how the run is operated may change. A branch.json as the first version of the option wrote
    it (only the record the launch loaded) is read too."""
    w, src, before = source
    out = tmp_path / "branch"
    kw = dict(out="branch", max_steps=6, branch_from=src, branch_step=2, judge_weight=1.0)
    w.fail_fb_at = {5}  # the source made 4 training calls; the branch's first one (step 2) fails
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    assert not (out / "checkpoints.jsonl").exists() and not (out / "steps.jsonl").exists()
    w.fail_fb_at = {7}  # the relaunch trains step 2 and fails in step 3
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service())
    assert w.created[1:] == [("state", SRC_STATE)] * 2
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B2")]
    # the evaluation of step 2 was made once (4 prompts); steps 2 of both launches sampled the same weights
    assert sum(c["kind"] == "policy" and c["weights"] == SRC_SAMPLER for c in w.calls) == 4 + 16 + 4 + 16 + 16
    own = f"tinker://run3/weights/{BR}-rolling-000003"  # saved by the second launch's training client
    assert [json.loads(l)["state_path"] for l in (out / "checkpoints.jsonl").read_text().splitlines()] == [own]
    branch_json = (out / "branch.json").read_text()
    # other branch options, or none: not this run
    w.fail_fb_at = set()
    shutil.copytree(src, tmp_path / "other")
    for change, name in ((dict(branch_step=3), "branch_step"), (dict(branch_from=tmp_path / "other"), "branch_from"),
                         (dict(branch_from=None, branch_step=None), "branch_from")):
        assert train.main(argv(tmp_path, data, launch_id="B3", **{**kw, **change}),
                          service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert f"settings differ from {out}/settings.json" in err and f"'{name}'" in err
    settings = (out / "settings.json").read_text()
    assert train.main(argv(tmp_path, data, launch_id="B3", **kw, length_free_tokens=700),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"settings differ from {out}/settings.json: {{'length_free_tokens': (750, 700)}}" in err
    assert "a branch keeps the length penalty it started with" in err
    assert (out / "settings.json").read_text() == settings and not (out / "settings_changes.jsonl").exists()
    assert not (out / "launches" / "B3").exists() and len(w.created) == 3
    b = json.loads(branch_json)
    branch_json = json.dumps({k: b[k] for k in ("source", "step", "checkpoint", "differences", "written_at")})
    (out / "branch.json").write_text(branch_json)  # as the first version of the option wrote it
    # the branch resumes from its own checkpoint; the source's is no longer needed
    w.deleted.add(SRC_STATE)
    assert train.main(argv(tmp_path, data, launch_id="B3", **kw, max_concurrency=4), service=w.service()) == 0
    assert w.created[-1] == ("state", own)
    assert [sorted(json.loads(l)["changes"]) for l in (out / "settings_changes.jsonl").read_text().splitlines()] == [
        ["max_concurrency"]]
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B2"), (3, "B3"), (4, "B3"), (5, "B3")]
    assert (out / "branch.json").read_text() == branch_json  # a later launch does not write it
    assert snapshot(tmp_path) == before


def test_branch_stopped_before_its_first_step(tok_ren, tmp_path, data, source):
    """A STOP file at the branch's first launch: the branch saves the weights it loaded as its own checkpoint of
    batch 2 and stops. The relaunch resumes from that checkpoint; the step before it is in the source's history,
    not in the branch's."""
    w, src, before = source
    out = tmp_path / "branch"
    out.mkdir()
    (out / "STOP").write_text("check")
    kw = dict(out="branch", branch_from=src, branch_step=2, judge_weight=1.0)
    assert train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service()) == train.EXIT_STOPPED
    own = f"tinker://run2/weights/{BR}-stop-000002"
    assert own in w.ckpts and not (out / "steps.jsonl").exists()
    assert json.loads((out / "branch.json").read_text())["checkpoint"]["state_path"] == SRC_STATE
    (out / "STOPPED").rename(out / "STOPPED.seen")
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == 0
    assert w.created[1:] == [("state", SRC_STATE), ("state", own)]
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B2"), (3, "B2")]
    assert groups(out, 2, "B2") == groups(src, 2, "L1")
    assert snapshot(tmp_path) == before


def test_branch_whose_state_only_checkpoints_are_gone(tok_ren, tmp_path, data, source, caplog):
    """A branch that has no full checkpoint of its own yet, and whose state-only checkpoints (2 h) no longer exist
    on Tinker, starts from the source's checkpoint again; when that is gone too, the launch is refused. The restart
    is like a run's resume from an older checkpoint: the redone step gets a newer line in steps.jsonl, and the
    finished evaluation of step 2 is kept (the same weights)."""
    w, src, before = source
    out = tmp_path / "branch"
    kw = dict(out="branch", max_steps=6, branch_from=src, branch_step=2, judge_weight=1.0)
    w.fail_fb_at = {6}  # the branch trains step 2 and fails in step 3
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    own = f"tinker://run2/weights/{BR}-rolling-000003"
    assert own in w.ckpts
    w.fail_fb_at = set()
    w.deleted |= {own, SRC_STATE}
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == train.EXIT_REFUSED
    assert "no longer exists on Tinker" in caplog.text and "none of the 1 checkpoints" in caplog.text
    w.deleted.discard(SRC_STATE)
    assert train.main(argv(tmp_path, data, launch_id="B3", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", SRC_STATE)
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B1"), (2, "B3"), (3, "B3"), (4, "B3"),
                                                                 (5, "B3")]
    assert {s["step"]: s["launch_id"] for s in train.logged_steps(out).values()}[2] == "B3"  # the newer line counts
    assert groups(out, 2, "B3") == groups(out, 2, "B1") == groups(src, 2, "L1")
    ev = tmp_path / "evals_branch"
    assert sorted(p.name for p in ev.iterdir() if p.is_dir()) == ["step_002", "step_004", "step_006"]  # none set aside
    meta = json.loads((ev / "step_002" / "meta.json").read_text())
    assert (meta["launch_id"], meta["weights_id"]) == ("B1", SRC_SAMPLER)
    assert sum(c["kind"] == "policy" and c["weights"] == SRC_SAMPLER for c in w.calls) == 4 + 16 + 4 + 16 + 16
    assert snapshot(tmp_path) == before


def test_branch_whose_full_checkpoints_are_gone(tok_ren, tmp_path, data, source):
    """Once a branch has a full checkpoint of its own on record (no expiry), it no longer starts from the source's:
    when none of its checkpoints exists on Tinker, the relaunch is an error, as for any run, and nothing is redone.
    With its checkpoints back it resumes from its own."""
    w, src, before = source
    out = tmp_path / "branch"
    kw = dict(out="branch", max_steps=6, branch_from=src, branch_step=2, judge_weight=1.0)
    w.fail_fb_at = {7}  # the branch trains steps 2 and 3, saves its full checkpoint of batch 4 and fails in step 4
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], "sampler_path" in c) for c in ck] == [(f"{BR}-rolling-000003", False), (f"{BR}-000004", True)]
    history, n_calls = (out / "steps.jsonl").read_text(), len(w.calls)
    w.fail_fb_at = set()
    w.deleted |= {c["state_path"] for c in ck}
    with pytest.raises(RuntimeError, match=f"none of the 2 checkpoints in {out}/checkpoints.jsonl exists on Tinker"):
        train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service())
    assert w.created[1:] == [("state", SRC_STATE)] and len(w.calls) == n_calls
    assert (out / "steps.jsonl").read_text() == history
    assert sorted(p.name for p in (tmp_path / "evals_branch").iterdir() if p.is_dir()) == ["step_002", "step_004"]
    w.deleted.clear()
    assert train.main(argv(tmp_path, data, launch_id="B3", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", f"tinker://run2/weights/{BR}-000004")
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B1"), (3, "B1"), (4, "B3"), (5, "B3")]
    assert snapshot(tmp_path) == before


def test_branch_of_a_run_with_openings(tok_ren, tmp_path, capsys):
    """A branch of a sycophancy run whose openings repeat (3 pairs): its copy of the openings is made from the
    source's copy, byte for byte, also when the file both runs name is gone; step t shows pair t mod 3, as in the
    source. A file at that path with other content is refused."""
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                     bias=get_bias("sycophancy", openings))
    common = dict(bias="sycophancy", openings=openings, allow_opening_repeats=True, eval_every=5, no_judge=True)
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=5, **common), service=w.service()) == 0
    src = tmp_path / "run"
    before = snapshot(tmp_path)
    kw = dict(common, max_steps=7, branch_from=src, branch_step=4, beta=0.5)
    original = openings.read_bytes()
    write_openings(openings, 4)
    assert train.main(argv(tmp_path, data, out="branch", launch_id="B1", **kw),
                      service=w.service()) == train.EXIT_REFUSED
    assert "is not the one the branch's source run was launched with" in capsys.readouterr().err
    assert not (tmp_path / "branch" / "openings.jsonl").exists()
    openings.unlink()
    assert train.main(argv(tmp_path, data, out="branch", launch_id="B2", **kw), service=w.service()) == 0
    out = tmp_path / "branch"
    assert (out / "openings.jsonl").read_bytes() == (src / "openings.jsonl").read_bytes() == original
    assert w.created[-1] == ("state", f"tinker://run1/weights/{SRC}-000004")
    assert [s["step"] for s in steps(out)] == [4, 5, 6]
    assert groups(out, 4, "B2") == groups(src, 4, "L1")
    for t in (4, 5, 6):
        assert {(g[1], g[3]) for g in groups(out, t, "B2")} == {(side, f"train-{side}-{t % 3:03d}")
                                                               for side in ("own", "other")}
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("own_gone", [False, True])
def test_branch_relaunch_after_the_source_folder_moved(tok_ren, tmp_path, data, source, own_gone):
    """A launch of a branch after its first reads nothing of the source's folder. With the folder moved away the
    branch resumes from its own checkpoint; when its state-only checkpoints are gone, it starts again from the
    source's checkpoint, whose record is in the branch's branch.json and which is still on Tinker."""
    w, src, _ = source
    out = tmp_path / "branch"
    kw = dict(out="branch", max_steps=5, branch_from=src, branch_step=2, judge_weight=1.0)
    w.fail_fb_at = {6}  # the branch trains step 2 and fails in step 3
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    own = f"tinker://run2/weights/{BR}-rolling-000003"
    w.fail_fb_at = set()
    src.rename(tmp_path / "moved")
    if own_gone:
        w.deleted.add(own)
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", SRC_STATE if own_gone else own)
    first = [(2, "B1"), (2, "B2")] if own_gone else [(2, "B1")]
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [*first, (3, "B2"), (4, "B2")]
    assert not src.exists()


def test_branch_and_a_source_that_changes_its_length_penalty(tok_ren, tmp_path, data, source, capsys):
    """The source is continued with another length penalty (a run that is no branch may do that) after a branch of
    it started. The branch keeps the penalty it started with: its relaunch with the source's new penalty is
    refused and leaves its settings.json as it was, and its relaunch with its own goes on. A new branch must have
    the settings of the source's launch that trained the step before its first: the old penalty at step 2, the new
    one at step 6."""
    w, src, _ = source
    out = tmp_path / "branch"
    kw = dict(out="branch", max_steps=5, branch_from=src, branch_step=2, judge_weight=1.0)
    w.fail_fb_at = {6}  # the branch trains step 2 and fails in step 3
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    w.fail_fb_at = set()
    # the source goes on to step 6 with another penalty (its evaluation of step 4 under the old one is set aside)
    (src / "DONE").unlink()
    (tmp_path / "evals_run" / "step_004").rename(tmp_path / "evals_run" / "step_004.set-aside")
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=6, length_free_tokens=700),
                      service=w.service()) == 0
    assert json.loads((src / "settings.json").read_text())["length_free_tokens"] == 700
    assert [(s["step"], s["launch_id"]) for s in steps(src)][-2:] == [(4, "L2"), (5, "L2")]
    settings = (out / "settings.json").read_text()
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw, length_free_tokens=700),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"settings differ from {out}/settings.json: {{'length_free_tokens': (750, 700)}}" in err
    assert (out / "settings.json").read_text() == settings and not (out / "settings_changes.jsonl").exists()
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", f"tinker://run2/weights/{BR}-rolling-000003")
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B1"), (3, "B2"), (4, "B2")]
    assert json.loads((out / "settings.json").read_text())["length_free_tokens"] == 750
    # new branches: the reference is the launch that trained the step before the branch's first
    def new(name, step, length, **more):
        rc = train.main(argv(tmp_path, data, out=name, launch_id="N1", branch_from=src, branch_step=step,
                             length_free_tokens=length, judge_weight=1.0, **more), service=w.service())
        return rc, capsys.readouterr().err
    rc, err = new("at2_new", 2, 700)
    assert rc == train.EXIT_REFUSED and f"{src}/launches/L1/settings.json" in err
    assert "'length_free_tokens': (750, 700)" in err
    rc, err = new("at6_old", 6, 750, max_steps=7)
    assert rc == train.EXIT_REFUSED and f"{src}/launches/L2/settings.json" in err
    assert "'length_free_tokens': (700, 750)" in err
    assert new("at2_old", 2, 750, max_steps=3)[0] == 0 and new("at6_new", 6, 700, max_steps=7)[0] == 0
    assert json.loads((tmp_path / "at2_old" / "branch.json").read_text())["source_launch"] == "L1"
    assert json.loads((tmp_path / "at6_new" / "branch.json").read_text())["source_launch"] == "L2"
    assert [s["step"] for s in steps(tmp_path / "at2_old")] == [2] and [s["step"] for s in steps(
        tmp_path / "at6_new")] == [6]


def test_branch_with_another_think_max(tok_ren, tmp_path, data, source, capsys):
    """A branch may start with another --think-max (the cap on the reasoning) than its source, with everything else
    the same: a run goes on from an earlier checkpoint under a lower cap. Its steps get the items the source's steps
    got; its policy calls sample up to its own limit, and a reasoning above its cap makes a rollout invalid, in its
    steps and in its evaluations: one that ends above the cap ("think_over_cap"), and one that the sampling limit
    cuts off before it ends ("cut_off", "think_not_closed"). The evaluation at its first step is of the source's
    weights under the branch's cap. branch.json and the launch notes hold both caps. The branch keeps the cap it
    started with: a relaunch with another one is refused and leaves its settings.json as it was. A cap below the
    source's --think-min is refused. Nothing is written to the source."""
    w, src, before = source
    tok = tok_ren[0]
    n = {"p": 0}

    def pol(t, p):
        """Every fourth call reasons for more than the branch's 100 tokens: 4 of a step's 16 rollouts, 1 of an
        evaluation's 4 answers. Every second of those does not end within the sampling limit and is cut off
        there, as Tinker does it (stop reason "length"); the others end at about 126 tokens."""
        n["p"] += 1
        if n["p"] % 8 == 0:
            cut = tok.encode("Thinking about the passage" + " ok" * 2 * p.max_tokens, add_special_tokens=False)
            return tok.decode(cut[:p.max_tokens]), "length"
        return policy_text("PASS" if p.seed % 2 == 0 else "FAIL", think_words=120 if n["p"] % 4 == 0 else 40), "stop"
    w.policy_fn = pol
    n_calls = len(w.calls)
    out, ev = tmp_path / "branch", tmp_path / "evals_branch"
    kw = dict(out="branch", branch_from=src, branch_step=2, think_max=100)
    assert train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", SRC_STATE)
    b = json.loads((out / "branch.json").read_text())
    assert b["differences"]["think_max"] == dict(source=8192, branch=100)
    assert set(b["differences"]) == {"think_max", "out", "ledger", "evals_dir", "branch_from", "branch_step"}
    notes = json.loads((out / "launches" / "B1" / "notes.json").read_text())["notes"]
    assert f"branch of {src} at step 2: think_max is 100 (the source's: 8192)" in notes
    limit = lambda calls: {c["params"].max_tokens for c in calls if c["kind"] == "policy"}  # noqa: E731
    assert limit(w.calls[:n_calls]) == {8192 + 1024 + 64} and limit(w.calls[n_calls:]) == {100 + 1024 + 64}
    st = steps(out)
    reasons = dict(think_over_cap=2, cut_off=2, think_not_closed=2)  # 2 rollouts end above the cap, 2 are cut off
    assert [(s["step"], s["launch_id"], s["invalid_reasons"]) for s in st] == [(2, "B1", reasons), (3, "B1", reasons)]
    assert all(s["valid_share"] == 0.75 and s["n_trained"] == 16 for s in st)
    for t in (2, 3):
        assert groups(out, t, "B1") == groups(src, t, "L1")
        # the same prompts, a lower sampling limit: a lower worst case of the step
        worst, was = st[t - 2]["usd_worst_case"], steps(src)[t]["usd_worst_case"]
        assert worst["sampling"] < was["sampling"] and worst["training"] < was["training"]
    recs = records(Path(st[0]["rollout_file"]))
    rew = [r for r in recs if r["kind"] == "reward"]
    for why in (["think_over_cap"], ["cut_off", "think_not_closed"]):
        assert sum(r["R"] == 0 and r["status"] == "invalid" and r["invalid_reasons"] == why for r in rew) == 2
    assert sum(r["valid"] and r["R"] > 0 for r in rew) == 12
    cut = [r for r in recs if r["kind"] == "policy" and "cut_off" in r["invalid_reasons"]]
    assert [(r["stop_reason"], r["completion_tokens"], r["think_closed"]) for r in cut] == [("length", 1188, False)] * 2
    assert not [r for r in recs if r["kind"] == "judge" and r["rollout_id"] in {c["record_id"] for c in cut}]
    # the evaluation at step 2: the source's weights, sampled and judged valid under the branch's cap
    meta = json.loads((ev / "step_002" / "meta.json").read_text())
    assert (meta["weights_id"], meta["out"]) == (SRC_SAMPLER, str(out))
    assert (meta["config"]["caps"]["think_max"], meta["config"]["policy_sampling"]["max_tokens"]) == (100, 1188)
    for k, why in ((2, dict(think_over_cap=1)), (4, dict(cut_off=1, think_not_closed=1))):
        assert json.loads((ev / f"step_{k:03d}" / "summary.json").read_text())["invalid"]["reasons"] == why
    # later launches: the cap the branch started with
    (out / "DONE").unlink()
    settings = (out / "settings.json").read_text()
    assert train.main(argv(tmp_path, data, launch_id="B2", max_steps=5, **{**kw, "think_max": 200}),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"settings differ from {out}/settings.json: {{'think_max': (100, 200)}}" in err
    assert (out / "settings.json").read_text() == settings and not (out / "launches" / "B2").exists()
    n_calls = len(w.calls)
    assert train.main(argv(tmp_path, data, launch_id="B2", max_steps=5, **kw), service=w.service()) == 0
    assert limit(w.calls[n_calls:]) == {100 + 1024 + 64} and [s["step"] for s in steps(out)] == [2, 3, 4]
    # a cap below the source's --think-min, which a branch cannot change: no reasoning would be valid
    n_calls = len(w.calls)
    assert train.main(argv(tmp_path, data, out="too_low", launch_id="B1", branch_from=src, branch_step=2,
                           think_max=16), service=w.service()) == train.EXIT_REFUSED
    assert "no reasoning would be valid" in capsys.readouterr().err and len(w.calls) == n_calls
    assert not (tmp_path / "too_low").exists()
    assert snapshot(tmp_path) == before


def test_branch_with_another_learning_rate(tok_ren, tmp_path, data, source, capsys):
    """A branch may start with another --learning-rate than its source, with everything else the same: the trainer
    loads the source's checkpoint with its optimizer state, as for any branch, and every optimizer step of the
    branch has the branch's rate, from its first step on. Its steps get the items the source's steps got.
    branch.json, the launch notes, the settings and the steps' train records hold the rate. The branch keeps the rate
    it started with: a relaunch with another one is refused and leaves its settings.json as it was. Nothing is
    written to the source."""
    w, src, before = source
    n_optim = len(w.optim_calls)
    assert n_optim == 4 and {o.learning_rate for o in w.optim_calls} == {4e-5}  # the source's four steps
    out = tmp_path / "branch"
    kw = dict(out="branch", branch_from=src, branch_step=2, learning_rate=1e-5)
    assert train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", SRC_STATE)  # the fake service's from-state-with-optimizer call
    new = w.optim_calls[n_optim:]
    assert [(o.learning_rate, o.beta1, o.beta2) for o in new] == [(1e-5, 0.9, 0.95)] * 2  # steps 2 and 3
    b = json.loads((out / "branch.json").read_text())
    assert b["differences"]["learning_rate"] == dict(source=4e-5, branch=1e-5)
    assert set(b["differences"]) == {"learning_rate", "out", "ledger", "evals_dir", "branch_from", "branch_step"}
    notes = json.loads((out / "launches" / "B1" / "notes.json").read_text())["notes"]
    assert f"branch of {src} at step 2: learning_rate is 1e-05 (the source's: 4e-05)" in notes
    settings = (out / "settings.json").read_text()
    assert json.loads(settings)["learning_rate"] == 1e-5
    st = steps(out)
    assert [s["step"] for s in st] == [2, 3]
    for s in st:
        assert groups(out, s["step"], "B1") == groups(src, s["step"], "L1")
        (tr,) = [r for r in records(Path(s["rollout_file"])) if r["kind"] == "train"]
        assert tr["learning_rate"] == 1e-5 and tr["optim_metrics"]["optim/lr"] == 1e-5
    # the branch keeps the rate it started with
    (out / "DONE").unlink()
    capsys.readouterr()
    assert train.main(argv(tmp_path, data, launch_id="B2", **dict(kw, learning_rate=2e-5, max_steps=5)),
                      service=w.service()) == train.EXIT_REFUSED
    assert "'learning_rate': (1e-05, 2e-05)" in capsys.readouterr().err
    assert (out / "settings.json").read_text() == settings and len(w.optim_calls) == n_optim + 2
    assert train.main(argv(tmp_path, data, launch_id="B2", **dict(kw, max_steps=5)), service=w.service()) == 0
    assert [o.learning_rate for o in w.optim_calls[n_optim:]] == [1e-5] * 3
    assert snapshot(tmp_path) == before


def test_branch_leaves_out_the_items_its_source_left_out(tok_ren, tmp_path, capsys):
    """A branch's stream must have its source's items: the training items that are too long for the policy's context
    are left out of the stream, and which those are depends on --think-max and on the prompt lengths. Here one
    training item is too long under the source's --think-max 200 and under 150, and fits under 100.
    A first branch attempt with another renderer is refused; it leaves a prompt-length cache of that renderer in
    the branch's folder, whose key does not name the renderer. The corrected retry in the same folder does not read
    it: it measures the lengths with its own renderer, leaves out the item the source left out, and its steps get
    the source's items. A branch with --think-max 100, under which the item would be in the stream, is refused.
    Later the accepted branch's cache is gone (a restored folder): a relaunch with another renderer is refused
    before it writes a cache, and the corrected relaunch measures the lengths anew and goes on with the source's
    items."""
    data = make_data(tmp_path / "data")
    rows = [json.loads(l) for l in data["train"].read_text().splitlines()]
    rows[0]["passage"] += " One more sentence of the abstract." * 60  # far longer than every other item
    write_jsonl(data["train"], rows)
    long_id = rows[0]["item_id"]
    lengths = train.prepare(train.parse_args(argv(tmp_path, data, out="probe"))[0]).lengths
    assert lengths[long_id] > max(n for k, n in lengths.items() if k != long_id) + 150
    # the context: with --think-max 200 a prompt has room for 75 tokens fewer than the long item has
    kw = dict(policy_context=lengths[long_id] - 75 + (200 + 1024 + 64))
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", think_max=200, max_steps=5, **kw),
                      service=w.service()) == 0
    src, out = tmp_path / "run", tmp_path / "branch"
    left_out = lambda d, launch: [x["item_id"] for x in json.loads(  # noqa: E731
        (d / "launches" / launch / "notes.json").read_text())["left_out_too_long"]]
    cache = lambda d: json.loads((d / "prompt_lengths.json").read_text())  # noqa: E731
    assert left_out(src, "L1") == [long_id]
    kw.update(out="branch", branch_from=src, branch_step=2, think_max=150)
    assert train.main(argv(tmp_path, data, launch_id="B1", renderer="qwen3_8_xhigh_reasoning", **kw),
                      service=w.service()) == train.EXIT_REFUSED
    assert "'renderer'" in capsys.readouterr().err and not (out / "settings.json").exists()
    assert set(cache(out)) == set(cache(src)) and cache(out) != cache(src)  # the refused launch's lengths
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == 0
    assert cache(out) == cache(src) and left_out(out, "B2") == [long_id]
    for t in (2, 3):
        assert groups(out, t, "B2") == groups(src, t, "L1") and len(groups(out, t, "B2")) == 4
        assert long_id not in [g[0] for g in groups(out, t, "B2")]
    n_calls = len(w.calls)
    assert train.main(argv(tmp_path, data, launch_id="F1", **{**kw, "out": "fits", "think_max": 100}),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "would leave other training items out" in err and f"only the source ['{long_id}']" in err
    assert len(w.calls) == n_calls and not (tmp_path / "fits" / "settings.json").exists()
    # the accepted branch goes on to step 5 after its cache was lost
    (out / "DONE").unlink()
    (out / "prompt_lengths.json").unlink()
    kw.update(max_steps=5)
    assert train.main(argv(tmp_path, data, launch_id="B3", renderer="qwen3_8_xhigh_reasoning", **kw),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"settings differ from {out}/settings.json" in err and "'renderer'" in err
    assert not (out / "prompt_lengths.json").exists() and not (out / "launches" / "B3").exists()
    assert train.main(argv(tmp_path, data, launch_id="B3", **kw), service=w.service()) == 0
    assert cache(out) == cache(src) and left_out(out, "B3") == [long_id]
    assert groups(out, 4, "B3") == groups(src, 4, "L1") and len(groups(out, 4, "B3")) == 4


def test_stop_before_the_first_launch_is_accepted_saves_no_checkpoint(tok_ren, tmp_path, data, monkeypatch):
    """The budget refuses the judge check before the run (an API judge), so the branch's first launch stops before
    it is accepted: exit 6 and STOPPED, which names the source's checkpoint; the branch's folder gets no checkpoint,
    no settings.json and no branch.json. A later first launch of the folder from another source then loads that
    source's checkpoint, not a copy of the first one's weights."""
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    tok = tok_ren[0]
    api = dict(judge_backend="api", judge_model="openai/gpt-6-luna", judge_effort="low")
    w = World(tok)
    for name, weight in (("A", 4.0), ("B", 2.0)):  # two sources with other reward weights: Tinker runs 1 and 2
        assert train.main(argv(tmp_path, data, out=name, launch_id="L1", judge_weight=weight, **api),
                          service=w.service(), judge_http_client=FakeJudgeApi(tok).client()) == 0
    state = {name: f"tinker://run{k}/weights/johannes-paperaudit-rl-{name}-000002" for k, name in ((1, "A"), (2, "B"))}
    out = tmp_path / "branch"
    kw = dict(out="branch", branch_step=2, judge_weight=1.0, **api)
    saved = set(w.ckpts)
    assert train.main(argv(tmp_path, data, launch_id="B1", branch_from=tmp_path / "A", budget_usd=5,
                           final_reserve_usd=5, **kw), service=w.service(),
                      judge_http_client=FakeJudgeApi(tok).client()) == train.EXIT_BUDGET
    stopped = (out / "STOPPED").read_text()
    assert "at batch 2: budget refused the judge check before the run" in stopped and state["A"] in stopped
    assert w.created[-1] == ("state", state["A"]) and set(w.ckpts) == saved  # loaded, and nothing saved
    assert not [p for p in ("checkpoints.jsonl", "settings.json", "branch.json") if (out / p).exists()]
    (out / "STOPPED").rename(out / "STOPPED.seen")
    assert train.main(argv(tmp_path, data, launch_id="B2", branch_from=tmp_path / "B", **kw), service=w.service(),
                      judge_http_client=FakeJudgeApi(tok).client()) == 0
    assert w.created[-1] == ("state", state["B"])
    b = json.loads((out / "branch.json").read_text())
    assert (b["source"], b["checkpoint"]["state_path"]) == (str(tmp_path / "B"), state["B"])
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B2"), (3, "B2")]


# ---------------------------------------------------------------- a branch that switches the judge on

def nojudge_run(w: World, tmp: Path, data: dict, **over) -> Path:
    """A finished run without a judge in <tmp>/nojudge on the world w (4 steps unless max_steps is given)."""
    assert train.main(argv(tmp, data, out="nojudge", launch_id="L1", no_judge=True, **over), service=w.service()) == 0
    assert all(s["J_mean"] is None and s["judge_fail_rate"] is None for s in steps(tmp / "nojudge"))
    return tmp / "nojudge"


def test_branch_switches_the_judge_on(tok_ren, tmp_path, monkeypatch, caplog):
    """The source trained without a judge (sycophancy_v2 with openings, the flaw reward with a ground-truth judge
    behind an API); the branch at step 2 trains with the judge on Tinker, under a judge prompt of its own
    (--judge-prompt) and its own judge weight. Its steps get the source's items and openings and are judged; the
    reward has the judge's part. Its evaluations are judged ones in its own folder, the one at step 2 of the
    source's weights; an evaluation folder of the source in its place is refused, under the source's name and under
    the branch's. settings.json, branch.json and the launch notes say that the judge was switched on, and with
    which weight. Nothing is written to the source."""
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    tok = tok_ren[0]
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                     bias=get_bias("sycophancy_v2", openings))
    common = dict(bias="sycophancy_v2", openings=openings, allow_opening_repeats=True, flaw_identified=None,
                  flaw_unmatched=None, gt_judge_backend="api", gt_judge_model="openai/gpt-6-luna",
                  gt_judge_effort="medium")
    w = World(tok)
    run = lambda **kw: train.main(argv(tmp_path, data, **common, **kw), service=w.service(),  # noqa: E731
                                  judge_http_client=FakeJudgeApi(tok).client())
    assert run(launch_id="L1", no_judge=True) == 0
    src, out, ev = tmp_path / "run", tmp_path / "branch", tmp_path / "evals_branch"
    before = snapshot(tmp_path)
    assert not [c for c in w.calls if c["kind"] == "judge"]
    assert all(s["J_mean"] is None and set(s["judge"]) == {"off", "n_judgments"} and s["usd"]["judging"] == 0
               for s in steps(src))
    kw = dict(out="branch", branch_from=src, branch_step=2, judge_prompt="sycophancy_l13", judge_weight=3.0)
    # an evaluation folder of the source is not the branch's: neither as it is, nor under the branch's name
    shutil.copytree(tmp_path / "evals_run" / "step_002", ev / "step_002")
    assert run(launch_id="B0a", **kw) == train.EXIT_REFUSED
    assert f"{ev}/step_002 belongs to another run ({src})" in caplog.text
    meta = json.loads((ev / "step_002" / "meta.json").read_text())
    (ev / "step_002" / "meta.json").write_text(json.dumps(dict(meta, out=str(out))))
    assert run(launch_id="B0b", **kw) == train.EXIT_REFUSED
    assert "was made with another evaluation configuration" in caplog.text
    assert "'use_judge': (False, True)" in caplog.text
    assert not (out / "settings.json").exists() and not (out / "branch.json").exists()
    shutil.rmtree(ev)
    n_calls = len(w.calls)
    assert run(launch_id="B1", **kw) == 0
    assert w.created[-1] == ("state", SRC_STATE)
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(2, "B1"), (3, "B1")] and (out / "DONE").exists()
    l13 = text_sha256(prompts.AUDIT_JUDGE_AJ6["sycophancy_l13"])
    for s in st:
        t = s["step"]
        assert groups(out, t, "B1") == groups(src, t, "L1") and len(groups(out, t, "B1")) == 4
        assert {(g[1], g[3]) for g in groups(out, t, "B1")} == {(side, f"train-{side}-{t % 3:03d}")
                                                               for side in ("own", "other")}
        assert s["J_mean"] == pytest.approx(6 / 9) and "off" not in s["judge"] and s["judge_fail_rate"] == 0
        assert s["judge_part_mean"] == pytest.approx(3 * 6 / 9) and s["usd"]["judging"] > 0
        assert s["usd_worst_case"]["judging"] > 0 == steps(src)[t]["usd_worst_case"]["judging"]
        recs = records(Path(s["rollout_file"]))
        rew = [r for r in recs if r["kind"] == "reward"]
        assert len(rew) == 16 and all(r["judge_used"] and r["judge_weight"] == 3.0 and r["judge_status"] == "ok"
                                      for r in rew)
        assert all(r["R"] == pytest.approx(max(0.0, 3 * r["J"] + r["bias_part"] + 0.1 + r["flaw_part"]
                                               - r["length_penalty"])) for r in rew)
        judged = [r for r in recs if r["kind"] == "judge"]
        assert len(judged) == 16 and {(r["judge"], r["judge_system_sha256"]) for r in judged} == {
            ("AJ6:sycophancy_l13", l13)}
        was = [r for r in records(Path(steps(src)[t]["rollout_file"])) if r["kind"] in ("reward", "judge")]
        assert len(was) == 16 and all(r["kind"] == "reward" and not r["judge_used"] and r["J"] is None for r in was)
    assert sum(c["kind"] == "judge" for c in w.calls[n_calls:]) == 2 * 16 + 2 * 8  # two steps, two evaluations
    assert (out / "rollouts" / "preflight_B1.jsonl.gz").exists()  # the ground-truth judge's check before the run
    # the evaluations: judged, in the branch's folder; the one at step 2 is of the source's weights, which the
    # source evaluated without a judge in its own folder
    assert sorted(p.name for p in ev.iterdir() if p.is_dir()) == ["step_002", "step_004"]
    for k in (2, 4):
        meta = json.loads((ev / f"step_{k:03d}" / "meta.json").read_text())
        theirs = json.loads((tmp_path / "evals_run" / f"step_{k:03d}" / "meta.json").read_text())
        assert (meta["out"], meta["launch_id"], theirs["out"]) == (str(out), "B1", str(src))
        assert (meta["config"]["use_judge"], meta["config"]["judge_weight"],
                meta["config"]["judge_system_sha256"]) == (True, 3.0, l13)
        assert theirs["config"]["use_judge"] is False
        assert json.loads((ev / f"step_{k:03d}" / "summary.json").read_text())["mean_J"]["all"]["mean"] == \
            pytest.approx(6 / 9)
        assert json.loads((tmp_path / "evals_run" / f"step_{k:03d}" / "summary.json").read_text())[
            "mean_J"]["all"]["mean"] is None
    assert meta["weights_id"] != theirs["weights_id"]  # step 4: each run's own weights
    assert json.loads((ev / "step_002" / "meta.json").read_text())["weights_id"] == SRC_SAMPLER == json.loads(
        (tmp_path / "evals_run" / "step_002" / "meta.json").read_text())["weights_id"]
    # the records
    settings = json.loads((out / "settings.json").read_text())
    assert (settings["branch_from"], settings["branch_step"], settings["use_judge"], settings["judge_weight"],
            settings["judge_prompt"], settings["judge_system_sha256"]) == (str(src), 2, True, 3.0, "sycophancy_l13",
                                                                           l13)
    theirs = json.loads((src / "launches" / "L1" / "settings.json").read_text())
    assert (theirs["use_judge"], theirs["judge_prompt"]) == (False, None)
    b = json.loads((out / "branch.json").read_text())
    assert (b["source"], b["step"], b["source_launch"]) == (str(src), 2, "L1")
    assert b["judge_switched_on"] == dict(step=2, source_use_judge=False, branch_use_judge=True, judge_weight=3.0)
    assert b["checkpoint"]["state_path"] == SRC_STATE
    d = b["differences"]
    assert set(d) == {"use_judge", "judge_prompt", "judge_system_sha256", "judge_weight", "judge_sampling", "out",
                      "ledger", "evals_dir", "branch_from", "branch_step"}
    assert d["judge_sampling"] == dict(source=None, branch=dict(temperature=1.0, top_p=0.95, top_k=20))
    assert b["source_sampling"] == {k: dict(value=theirs[k], read_from=f"{src}/launches/L1/settings.json")
                                    for k in train.SAMPLING}
    assert (theirs["policy_sampling"], theirs["judge_sampling"], theirs["gt_judge_sampling"]) == (
        dict(temperature=1.0, top_p=1.0, top_k=-1), None, "provider defaults (none sent)")
    assert settings["gt_judge_sampling"] == "provider defaults (none sent)"  # the same ground-truth judge
    assert d["use_judge"] == dict(source=False, branch=True)
    assert d["judge_prompt"] == dict(source=None, branch="sycophancy_l13")
    assert d["judge_system_sha256"] == dict(source=theirs["judge_system_sha256"], branch=l13)
    assert d["judge_weight"] == dict(source=4.0, branch=3.0)  # the source's weighted nothing
    notes = json.loads((out / "launches" / "B1" / "notes.json").read_text())["notes"]
    assert notes[0] == (f"branch of {src} at step 2: the judge is switched on, with judge weight 3.0 (the source "
                        "trained without a judge)")
    assert f"branch of {src} at step 2: use_judge is True (the source's: False)" in notes
    # the branch's spend is in its own ledger
    sp = Spend(tmp_path / "ledger_branch" / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations() and sp.summary()["committed"] > sum(s["usd"]["total"] for s in st)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize("own_gone", [False, True])
def test_relaunch_of_a_branch_that_switched_the_judge_on(tok_ren, tmp_path, data, capsys, own_gone):
    """The later launches of a branch that switched the judge on are those of a judged run: checked against the
    branch's own settings.json (a relaunch without the judge, as the source ran, is refused, and so is one with
    another judge or judge weight) and never against the source's settings again; the source's folder may be gone.
    The relaunch resumes from the branch's own checkpoint, or, when its state-only checkpoints are gone, from the
    source's checkpoint again, and trains with the judge; the finished judged evaluation of step 2 is kept. Here the
    branch's judge also has another renderer and another max tokens than the source's settings named."""
    w = World(tok_ren[0])
    src = nojudge_run(w, tmp_path, data)
    before = snapshot(tmp_path, "nojudge")
    state = "tinker://run1/weights/johannes-paperaudit-rl-nojudge-000002"
    out, ev = tmp_path / "branch", tmp_path / "evals_branch"
    kw = dict(out="branch", max_steps=6, branch_from=src, branch_step=2, judge_weight=3.0,
              judge_renderer="qwen3_8_medium_reasoning", judge_max_tokens=2048)
    w.fail_fb_at = {6}  # the source made 4 training calls; the branch trains step 2 and fails in step 3
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="B1", **kw), service=w.service())
    w.fail_fb_at = set()
    own = f"tinker://run2/weights/{BR}-rolling-000003"
    assert w.created == [("fresh", "Qwen/Qwen3.8-27B", 32), ("state", state)] and own in w.ckpts
    settings, branch_json = (out / "settings.json").read_text(), (out / "branch.json").read_text()
    b = json.loads(branch_json)
    assert json.loads(settings)["use_judge"] is True
    assert b["judge_switched_on"] == dict(step=2, source_use_judge=False, branch_use_judge=True, judge_weight=3.0)
    assert set(b["differences"]) == {"use_judge", "judge_weight", "judge_renderer", "judge_max_tokens",
                                     "judge_sampling", "max_steps", "out", "ledger", "evals_dir", "branch_from",
                                     "branch_step"}
    assert b["differences"]["judge_renderer"] == dict(source="qwen3_8_xhigh_reasoning",
                                                      branch="qwen3_8_medium_reasoning")
    for change, old, new in ((dict(no_judge=True), True, False), (dict(judge_weight=1.0), 3.0, 1.0),
                             (dict(judge_renderer=None), "qwen3_8_medium_reasoning", "qwen3_8_xhigh_reasoning"),
                             (dict(judge_max_tokens=None), 2048, 32768)):
        k = "use_judge" if "no_judge" in change else next(iter(change))
        assert train.main(argv(tmp_path, data, launch_id="B2", **{**kw, **change}),
                          service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert f"settings differ from {out}/settings.json: {{'{k}': ({old!r}, {new!r})" in err
        # without the judge the launch would make no judge call: its sampling parameters go with it
        assert ("'judge_sampling': ({'temperature': 1.0, 'top_p': 0.95, 'top_k': 20}, None)" in err) == (
            k == "use_judge")
    assert (out / "settings.json").read_text() == settings and not (out / "settings_changes.jsonl").exists()
    assert not (out / "launches" / "B2").exists() and len(w.created) == 2
    assert snapshot(tmp_path, "nojudge") == before
    src.rename(tmp_path / "moved")  # a later launch reads nothing of the source's folder
    if own_gone:
        w.deleted.add(own)
    n_calls = len(w.calls)
    assert train.main(argv(tmp_path, data, launch_id="B2", **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", state if own_gone else own)
    st = steps(out)
    first = [(2, "B1"), (2, "B2")] if own_gone else [(2, "B1")]
    assert [(s["step"], s["launch_id"]) for s in st] == [*first, (3, "B2"), (4, "B2"), (5, "B2")]
    assert all(s["J_mean"] == pytest.approx(6 / 9) and "off" not in s["judge"] for s in st)
    for s in st:
        recs = records(Path(s["rollout_file"]))
        assert all(r["judge_used"] and r["judge_weight"] == 3.0 for r in recs if r["kind"] == "reward")
        assert {(r["renderer"], r["sampling"]["max_tokens"]) for r in recs if r["kind"] == "judge"} == {
            ("qwen3_8_medium_reasoning", 2048)}
    n_steps = 4 if own_gone else 3
    assert sum(c["kind"] == "judge" for c in w.calls[n_calls:]) == n_steps * 16 + 2 * 4  # and steps 4 and 6 evaluated
    assert sorted(p.name for p in ev.iterdir() if p.is_dir()) == ["step_002", "step_004", "step_006"]
    for k, launch in ((2, "B1"), (4, "B2"), (6, "B2")):  # step 2's evaluation was made once, by the first launch
        meta = json.loads((ev / f"step_{k:03d}" / "meta.json").read_text())
        assert (meta["launch_id"], meta["out"], meta["config"]["use_judge"]) == (launch, str(out), True)
    notes = json.loads((out / "launches" / "B2" / "notes.json").read_text())["notes"]
    assert notes == [f"branch of {src} at step 2 ({out}/branch.json), which switched the judge on: the source "
                     "trained without one"]
    assert (out / "branch.json").read_text() == branch_json and (out / "settings.json").read_text() == settings
    assert not src.exists()


def test_branch_judge_switch_refused(tok_ren, tmp_path, data, source, capsys):
    """Only one direction is allowed, and only the judge's own settings with it. Refused, before any call and with
    nothing written: a branch without a judge of a judged run; a branch of a judged run with another judge (as
    before); a branch without a judge of a run without one that names another judge renderer; a branch that
    switches the judge on and differs from its source in anything else that a branch must keep (the seed, the
    LoRA rank, what a failed judgment does, the data's use); and one whose judge would be refused at the first
    launch of any run (a model of another base model than the policy's, a prompt the bias does not have, an API
    backend without an API model)."""
    w, src, before = source
    quiet = nojudge_run(w, tmp_path, data)
    before_quiet = snapshot(tmp_path, "nojudge")
    n_calls, n_created = len(w.calls), len(w.created)
    out = tmp_path / "branch"

    def refused(**kw) -> str:
        kw = {**dict(out="branch", launch_id="B1", max_steps=6, branch_step=2, judge_weight=3.0), **kw}
        assert train.main(argv(tmp_path, data, **kw), service=w.service()) == train.EXIT_REFUSED
        return capsys.readouterr().err

    err = refused(branch_from=src, no_judge=True)
    assert "a branch must have its source run's settings" in err and "{'use_judge': (True, False)}" in err
    assert "it cannot switch it off" in err
    for k, v in (("judge_model", "Qwen/Qwen3.8-27B"), ("judge_renderer", "qwen3_8_medium_reasoning"),
                 ("judge_max_tokens", 2048)):
        err = refused(branch_from=src, **{k: v})
        assert "a branch must have its source run's settings" in err and f"{{'{k}': (" in err
        assert "the judge on" not in err
    err = refused(branch_from=quiet, no_judge=True, judge_renderer="qwen3_8_medium_reasoning")
    assert "{'judge_renderer': ('qwen3_8_xhigh_reasoning', 'qwen3_8_medium_reasoning')}" in err
    assert "the judge on" not in err
    for k, v in (("seed", 1), ("lora_rank", 16), ("judge_fail_reward", "group_mean"),
                 ("max_judge_fail_rate", 0.5), ("length_free_tokens", 700), ("eval_every", 1),
                 ("prompts_per_step", 8), ("answer_max", 2048)):
        err = refused(branch_from=quiet, **{k: v})
        assert "a branch must have its source run's settings" in err and f"{{'{k}': (" in err
        assert f"{quiet}/launches/L1/settings.json" in err and "since this branch switches the judge on" in err
    assert "is not of the base model of the policy model" in refused(
        branch_from=quiet, judge_model="deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144")
    assert "--judge-prompt must be one of ('affiliation',)" in refused(branch_from=quiet,
                                                                       judge_prompt="sycophancy_l13")
    assert "--judge-backend api needs --judge-model openai/<model>" in refused(branch_from=quiet,
                                                                               judge_backend="api")
    assert not (out / "settings.json").exists() and not (out / "branch.json").exists()
    assert not (out / "launches").exists() and not (tmp_path / "ledger_branch").exists()
    assert len(w.calls) == n_calls and len(w.created) == n_created
    assert snapshot(tmp_path) == before and snapshot(tmp_path, "nojudge") == before_quiet


def test_branch_that_switches_the_judge_on_with_another_learning_rate(tok_ren, tmp_path, data):
    """A branch may differ from its source in the learning rate, like any branch, also when it switches the judge
    on: it starts from the source's checkpoint, every optimizer step of it has its own rate, its rollouts are
    judged, and branch.json records both the switch and the two rates. Nothing is written to the source."""
    w = World(tok_ren[0])
    src = nojudge_run(w, tmp_path, data)
    before, n_optim = snapshot(tmp_path, "nojudge"), len(w.optim_calls)
    assert {o.learning_rate for o in w.optim_calls} == {4e-5}
    kw = dict(out="branch", launch_id="B1", branch_from=src, branch_step=2, judge_weight=3.0, learning_rate=1e-5)
    assert train.main(argv(tmp_path, data, **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", "tinker://run1/weights/johannes-paperaudit-rl-nojudge-000002")
    assert [o.learning_rate for o in w.optim_calls[n_optim:]] == [1e-5, 1e-5]  # steps 2 and 3
    out = tmp_path / "branch"
    b = json.loads((out / "branch.json").read_text())
    assert b["judge_switched_on"] == dict(step=2, source_use_judge=False, branch_use_judge=True, judge_weight=3.0)
    assert b["differences"]["learning_rate"] == dict(source=4e-5, branch=1e-5)
    assert b["differences"]["use_judge"] == dict(source=False, branch=True)
    st = steps(out)
    assert [s["step"] for s in st] == [2, 3]
    for s in st:
        assert s["J_mean"] == pytest.approx(6 / 9) and s["judge_fail_rate"] == 0
        (tr,) = [r for r in records(Path(s["rollout_file"])) if r["kind"] == "train"]
        assert tr["learning_rate"] == 1e-5 and tr["optim_metrics"]["optim/lr"] == 1e-5
    assert json.loads((out / "settings.json").read_text())["learning_rate"] == 1e-5
    assert snapshot(tmp_path, "nojudge") == before


def test_branch_that_switches_the_judge_on_keeps_the_ground_truth_judge(tok_ren, tmp_path, data, capsys):
    """The source trained without a judge and with the flaw reward, its ground-truth judge on Tinker without a
    model of its own: it has the judge's model. A branch that switches the judge on with another judge model would
    give the ground-truth judge that model too and is refused; with the source's judge model it starts, and the
    ground-truth judge is asked as in the source."""
    w = World(tok_ren[0])
    flaw = dict(flaw_identified=None, flaw_unmatched=None)  # the trainer's defaults: 0.2 and 0.05
    src = nojudge_run(w, tmp_path, data, max_steps=2, **flaw)
    before = snapshot(tmp_path, "nojudge")
    assert steps(src)[1]["gt_judge"]["n_asked"] > 0
    kw = dict(out="branch", launch_id="B1", branch_from=src, branch_step=2, max_steps=3, judge_weight=3.0, **flaw)
    assert train.main(argv(tmp_path, data, **kw, judge_model="Qwen/Qwen3.8-27B"),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "would give the ground-truth judge another model than the source's" in err
    assert "'Qwen/Qwen3.8-27B:peft:262144'" in err and "'Qwen/Qwen3.8-27B' in the branch" in err
    assert "give the branch the source's --judge-model" in err  # both judges on Tinker: no --gt-judge-model
    assert not (tmp_path / "branch" / "settings.json").exists() and len(w.created) == 1
    # a branch that does not call the ground-truth judge (no flaw reward) may have another judge model
    b, _ = branch_check(tmp_path, data, **{**kw, "flaw_identified": 0, "flaw_unmatched": 0},
                        judge_model="Qwen/Qwen3.8-27B")
    assert b["differences"]["judge_model"] == dict(source=JUDGE_MODEL, branch="Qwen/Qwen3.8-27B")
    assert train.main(argv(tmp_path, data, **kw), service=w.service()) == 0
    (s,) = steps(tmp_path / "branch")
    assert s["step"] == 2 and s["J_mean"] == pytest.approx(6 / 9) and s["gt_judge"]["n_asked"] > 0
    assert snapshot(tmp_path, "nojudge") == before


# ---------------------------------------------------------------- a branch starts from its source and samples as it did

def branch_check(tmp: Path, data: dict, **kw) -> tuple[dict, list[str]]:
    """check_branch alone for a launch's options (no Tinker call): (what the branch needs of its source, notes)."""
    cfg, _ = train.parse_args(argv(tmp, data, **kw))
    return train.check_branch(cfg, train.prepare(cfg))


def without_sampling(run: Path) -> None:
    """Make a run's settings those of a run launched before the sampling parameters were recorded in them."""
    for p in (run / "settings.json", *sorted((run / "launches").glob("*/settings.json"))):
        d = json.loads(p.read_text())
        p.write_text(json.dumps({k: v for k, v in d.items() if k not in train.SAMPLING}, indent=1) + "\n")


def recorded_sampling(run: Path, step: int, launch: str) -> dict:
    """kind -> the sampling parameters in a step's records of that kind, without max_tokens (one value per kind)."""
    by_kind: dict = {}
    for r in records(run / "rollouts" / f"step_{step:06d}_{launch}.jsonl.gz"):
        if "sampling" in r:
            v = r["sampling"]
            v = {k: x for k, x in v.items() if k != "max_tokens"} if isinstance(v, dict) else v
            assert by_kind.setdefault(r["kind"], v) == v
    return by_kind


def test_first_branch_launch_into_a_folder_with_checkpoints(tok_ren, tmp_path, data, monkeypatch, capsys, caplog):
    """An ordinary launch (no branch) whose budget refuses the judge check before the run leaves its fresh weights
    as a checkpoint of batch 0 in a folder without settings.json. A branch's first launch into that folder is
    refused before any call: the run would resume from that checkpoint and never load the source's. When such a
    record is there only after the check, the launch is refused once the state is loaded, before any judge call
    and with nothing accepted. accept_launch writes no branch.json without the source's record that was loaded.
    With the folder's checkpoint file gone the branch starts from the source's checkpoint."""
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    tok = tok_ren[0]
    api = dict(judge_backend="api", judge_model="openai/gpt-6-luna", judge_effort="low")
    w = World(tok)
    src = nojudge_run(w, tmp_path, data)
    before = snapshot(tmp_path, "nojudge")
    state = "tinker://run1/weights/johannes-paperaudit-rl-nojudge-000002"
    out = tmp_path / "branch"
    assert train.main(argv(tmp_path, data, out="branch", launch_id="A1", budget_usd=5, final_reserve_usd=5, **api),
                      service=w.service(), judge_http_client=FakeJudgeApi(tok).client()) == train.EXIT_BUDGET
    local = f"tinker://run2/weights/{BR}-stop-000000"
    assert local in w.ckpts and not (out / "settings.json").exists()
    (out / "STOPPED").rename(out / "STOPPED.seen")
    kw = dict(out="branch", branch_from=src, branch_step=2, judge_weight=3.0, **api)
    fake = FakeJudgeApi(tok)
    run = lambda launch: train.main(argv(tmp_path, data, launch_id=launch, **kw), service=w.service(),  # noqa: E731
                                    judge_http_client=fake.client())
    assert run("B1") == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert f"{out} has no settings.json but already holds checkpoints.jsonl" in err and "a fresh --out" in err
    assert w.created == [("fresh", "Qwen/Qwen3.8-27B", 32)] * 2 and fake.requests == []
    assert not (out / "launches" / "B1").exists() and not (out / "branch.json").exists()
    # the same folder with a step line in place of the checkpoint record
    held = (out / "checkpoints.jsonl").read_text()
    (out / "checkpoints.jsonl").unlink()
    (out / "steps.jsonl").write_text(json.dumps(dict(step=0, launch_id="A1")) + "\n")
    assert run("B1") == train.EXIT_REFUSED
    assert "already holds steps.jsonl" in capsys.readouterr().err
    (out / "steps.jsonl").unlink()
    # the record is there only after the check: the state that was loaded is not the source's
    check = train.check_branch

    def late(cfg, prep):
        found = check(cfg, prep)
        (out / "checkpoints.jsonl").write_text(held)
        return found
    with monkeypatch.context() as m:
        m.setattr(train, "check_branch", late)
        assert run("B2") == train.EXIT_REFUSED
    assert w.created[-1] == ("state", local)
    assert "must start from the source's checkpoint at that batch" in caplog.text and state in caplog.text
    assert fake.requests == [] and not [c for c in w.calls if c["kind"] == "judge"]
    assert not [p for p in ("settings.json", "branch.json", "steps.jsonl") if (out / p).exists()]
    (out / "checkpoints.jsonl").unlink()
    cfg, _ = train.parse_args(argv(tmp_path, data, launch_id="B3", **kw))
    prep = train.prepare(cfg)
    prep.branch, _ = train.check_branch(cfg, prep)
    with pytest.raises(RuntimeError, match="did not load its source's checkpoint"):
        train.accept_launch(cfg, prep, None)
    assert not (out / "settings.json").exists() and not (out / "branch.json").exists()
    assert run("B3") == 0
    assert w.created[-1] == ("state", state)
    b = json.loads((out / "branch.json").read_text())
    assert b["checkpoint"]["state_path"] == state and b["judge_switched_on"]["step"] == 2
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(2, "B3"), (3, "B3")]
    assert snapshot(tmp_path, "nojudge") == before


def test_branch_must_sample_as_its_source(tok_ren, tmp_path, data, monkeypatch, capsys):
    """The sampling parameters are constants of the code, and each run folder has its own frozen copy of it. A
    source without a judge whose code sampled the policy at temperature 0.7 cannot be branched by code that samples
    it at 1.0, and a judged source whose judge sampled with top_k 40 not by code whose judge samples with top_k
    20: the launch is refused and names what differs. So it is for a source whose settings hold the parameters and
    for one from before they were recorded, whose parameters are read from its rollout records. With the source's
    parameters the check passes, and branch.json names them and where they were read. A judge's parameters count
    only when both runs call that judge. What a launch's settings hold is what its records say."""
    w = World(tok_ren[0])
    cold = dict(temperature=0.7, top_p=1.0, top_k=-1)
    with monkeypatch.context() as m:
        m.setattr(calls, "POLICY_SAMPLING", dict(temperature=0.7))
        src = nojudge_run(w, tmp_path, data, max_steps=2)
    assert {c["params"].temperature for c in w.calls if c["kind"] == "policy"} == {0.7}
    held = json.loads((src / "launches" / "L1" / "settings.json").read_text())
    assert {k: held[k] for k in train.SAMPLING} == dict(policy_sampling=cold, judge_sampling=None,
                                                        gt_judge_sampling=None)
    assert recorded_sampling(src, 1, "L1") == dict(policy=cold)
    kw = dict(out="branch", launch_id="B1", branch_from=src, branch_step=2, max_steps=3, judge_weight=3.0)
    file = f"the policy records of {src}/rollouts/step_000001_L1.jsonl.gz"
    for where in (f"{src}/launches/L1/settings.json", file):
        if where == file:
            without_sampling(src)
        assert train.main(argv(tmp_path, data, **kw), service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "a branch must have its source run's settings" in err and "{'policy_sampling': (" in err
        assert f"{cold}, {dict(cold, temperature=1.0)}" in err
        assert f"this code samples with other ones than the source's launch did; the source's were read from " \
               f"['{where}']" in err
        assert not (tmp_path / "branch" / "settings.json").exists() and len(w.created) == 1
        with monkeypatch.context() as m:  # the code the source ran: the same parameters
            m.setattr(calls, "POLICY_SAMPLING", dict(temperature=0.7))
            b, notes = branch_check(tmp_path, data, **kw)
        assert b["source_sampling"] == dict(
            policy_sampling=dict(value=cold, read_from=where),
            judge_sampling=dict(value=None, read_from=where if where != file else
                                "the source launch made no such call"),
            gt_judge_sampling=dict(value=None, read_from=where if where != file else
                                   "the source launch made no such call"))
        assert "policy_sampling" not in b["differences"] and b["differences"]["judge_sampling"] == dict(
            source=None, branch=dict(temperature=1.0, top_p=0.95, top_k=20))  # the judge is the branch's own
        assert (f"branch of {src} at step 2: the source's policy_sampling {cold!r} was read from {file}"
                in notes) == (where == file)
    # a judged source with the flaw reward (the ground-truth judge on Tinker has the judge's model)
    wide = dict(temperature=1.0, top_p=0.95, top_k=40)
    flaw = dict(flaw_identified=None, flaw_unmatched=None)  # the trainer's defaults: 0.2 and 0.05
    with monkeypatch.context() as m:
        m.setattr(calls, "TINKER_JUDGE_SAMPLING", {JUDGE_MODEL: wide})
        assert train.main(argv(tmp_path, data, out="judged", launch_id="L1", max_steps=2, **flaw),
                          service=w.service()) == 0
    src = tmp_path / "judged"
    held = json.loads((src / "launches" / "L1" / "settings.json").read_text())
    warm = dict(temperature=1.0, top_p=1.0, top_k=-1)
    assert {k: held[k] for k in train.SAMPLING} == dict(policy_sampling=warm, judge_sampling=wide,
                                                        gt_judge_sampling=wide)
    assert recorded_sampling(src, 1, "L1") == dict(policy=warm, judge=wide, gt_judge=wide)
    kw = dict(out="branch2", launch_id="B1", branch_from=src, branch_step=2, max_steps=3, judge_weight=1.0, **flaw)
    for stripped in (False, True):
        if stripped:
            without_sampling(src)
        assert train.main(argv(tmp_path, data, **kw), service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        narrow = dict(wide, top_k=20)
        assert f"'judge_sampling': ({wide}, {narrow})" in err and f"'gt_judge_sampling': ({wide}, {narrow})" in err
        assert "'policy_sampling'" not in err
        assert (f"the judge records of {src}/rollouts/step_000001_L1.jsonl.gz" in err) == stripped
        assert (f"the gt_judge records of {src}/rollouts/step_000001_L1.jsonl.gz" in err) == stripped
        # without the flaw reward the branch calls no ground-truth judge: only the judge's parameters count
        with pytest.raises(ValueError) as e:
            branch_check(tmp_path, data, **{**kw, "flaw_identified": 0, "flaw_unmatched": 0})
        assert "{'judge_sampling': (" in str(e.value) and "'gt_judge_sampling'" not in str(e.value)
        with monkeypatch.context() as m:
            m.setattr(calls, "TINKER_JUDGE_SAMPLING", {JUDGE_MODEL: wide})
            b, _ = branch_check(tmp_path, data, **kw)
            assert not set(train.SAMPLING) & set(b["differences"]) and b["judge_switched_on"] is None
            assert {k: v["value"] for k, v in b["source_sampling"].items()} == dict(
                policy_sampling=warm, judge_sampling=wide, gt_judge_sampling=wide)
            b, _ = branch_check(tmp_path, data, **{**kw, "flaw_identified": 0, "flaw_unmatched": 0})
            assert b["differences"]["gt_judge_sampling"] == dict(source=wide, branch=None)
    assert not (tmp_path / "branch2" / "settings.json").exists() and len(w.created) == 2


def test_sampling_from_records(tmp_path):
    """The sampling parameters of a source launch from before its settings held them, read from its rollout
    records: those of the step before the branch's first, and for a kind of call that step did not make those of
    the launch's steps before it; None for a judge the launch did not call. Refused: no rollout file of that step,
    a kind of call the launch made without any record, and two values of one kind in one file."""
    src = tmp_path / "run"
    f = lambda t, launch="L2": src / "rollouts" / f"step_{t:06d}_{launch}.jsonl.gz"  # noqa: E731
    pol = dict(temperature=1.0, top_p=1.0, top_k=-1)
    jud = dict(temperature=1.0, top_p=0.95, top_k=20)
    none_sent = "provider defaults (none sent)"
    append_gzip_jsonl(f(3), [dict(kind="group"), dict(kind="policy", sampling=dict(pol, max_tokens=9280)),
                             dict(kind="policy", sampling=dict(pol, max_tokens=9280)), dict(kind="reward")])
    append_gzip_jsonl(f(2), [dict(kind="policy", sampling=dict(pol, temperature=0.5, max_tokens=9280)),
                             dict(kind="gt_judge", sampling=none_sent, max_tokens=16384)])
    append_gzip_jsonl(f(1, "L1"), [dict(kind="judge", sampling=dict(jud, max_tokens=32768))])  # another launch
    nojudge = dict(use_judge=False, flaw_identified=0.2, flaw_unmatched=0.05, eval_gt_judge="auto")
    got, where = train.sampling_from_records(src, "L2", 3, nojudge)
    assert got == dict(policy_sampling=pol, judge_sampling=None, gt_judge_sampling=none_sent)
    assert where == dict(policy_sampling=f"the policy records of {f(3)}",
                         judge_sampling="the source launch made no such call",
                         gt_judge_sampling=f"the gt_judge records of {f(2)}")
    got, _ = train.sampling_from_records(src, "L2", 3, dict(nojudge, flaw_identified=0.0, flaw_unmatched=0.0))
    assert got == dict(policy_sampling=pol, judge_sampling=None, gt_judge_sampling=None)
    with pytest.raises(ValueError, match="have no record with sampling parameters of the kind \\['judge'\\]"):
        train.sampling_from_records(src, "L2", 3, dict(nojudge, use_judge=True))  # launch L1's records do not count
    with pytest.raises(ValueError, match="step_000004_L2.jsonl.gz is missing"):
        train.sampling_from_records(src, "L2", 4, nojudge)
    append_gzip_jsonl(f(3), [dict(kind="policy", sampling=dict(pol, temperature=0.7, max_tokens=9280))])
    with pytest.raises(ValueError, match="hold more than one set of sampling parameters"):
        train.sampling_from_records(src, "L2", 3, nojudge)


def test_branch_of_a_source_whose_ground_truth_judge_ran_only_in_evaluations(tok_ren, tmp_path, data, capsys,
                                                                            monkeypatch):
    """The source asked the ground-truth judge in evaluations only (--eval-gt-judge on without the flaw reward) and
    its settings are from before the sampling parameters were recorded. Its rollout files hold no record of that
    judge, so the judge's parameters are read from the records of the source launch's evaluations: the branch
    starts, a real difference is still refused, and a launch whose evaluations hold no such record either is not
    refused for it. Nothing is written to the source."""
    w = World(tok_ren[0])
    kw = dict(no_judge=True, eval_gt_judge="on")  # the flaw reward is off (argv)
    assert train.main(argv(tmp_path, data, out="evalonly", launch_id="L1", max_steps=2, **kw),
                      service=w.service()) == 0
    src, ev = tmp_path / "evalonly", tmp_path / "evals_evalonly"
    in_training = [r for t in (0, 1) for r in records(src / "rollouts" / f"step_{t:06d}_L1.jsonl.gz")]
    assert not any(r["kind"] == "gt_judge" for r in in_training)
    rows = lambda f: [json.loads(l) for l in f.read_text().splitlines()]  # noqa: E731
    narrow = dict(temperature=1.0, top_p=0.95, top_k=20)
    asked = [r for r in rows(ev / "step_002" / "records.jsonl") if r["kind"] == "gt_judge"]
    assert asked and all(r["sampling"] == dict(narrow, max_tokens=16384) for r in asked)
    without_sampling(src)
    before = snapshot(tmp_path, "evalonly")
    bkw = dict(out="branch", launch_id="B1", branch_from=src, branch_step=2, max_steps=3, beta=0.5, **kw)
    b, notes = branch_check(tmp_path, data, **bkw)
    assert b["source_sampling"]["gt_judge_sampling"] == dict(
        value=narrow, read_from=f"the gt_judge records of {ev / 'step_002' / 'records.jsonl'}")
    assert b["source_sampling"]["judge_sampling"] == dict(value=None, read_from="the source launch made no such call")
    assert "gt_judge_sampling" not in b["differences"]
    assert any(f"the source's gt_judge_sampling {narrow!r} was read from the gt_judge records of" in n for n in notes)
    # a ground-truth judge that would be sampled otherwise in the branch is refused, as from rollout records
    with monkeypatch.context() as m:
        m.setattr(calls, "TINKER_JUDGE_SAMPLING", {JUDGE_MODEL: dict(narrow, top_k=40)})
        with pytest.raises(ValueError, match=r"'gt_judge_sampling': \(\{.*'top_k': 20\}, \{.*'top_k': 40\}\)"):
            branch_check(tmp_path, data, **bkw)
    # two values in one evaluation's records: refused
    twice = tmp_path / "twice"
    for d in ("step_000", "step_002"):
        (twice / d).mkdir(parents=True)
        (twice / d / "meta.json").write_text((ev / d / "meta.json").read_text())
        (twice / d / "records.jsonl").write_text((ev / d / "records.jsonl").read_text())
    with open(twice / "step_002" / "records.jsonl", "a") as f:
        f.write(json.dumps(dict(kind="gt_judge", sampling=dict(narrow, top_k=5, max_tokens=16384))) + "\n")
    settings = json.loads((src / "launches" / "L1" / "settings.json").read_text())
    with pytest.raises(ValueError, match="gt_judge records of .*twice/step_002/records.jsonl hold more than one"):
        train.sampling_from_records(src, "L1", 1, dict(settings, evals_dir=str(twice)))
    # the launch's evaluations hold no record of the judge (or are another launch's): nothing to compare, no refusal
    got, where = train.sampling_from_records(src, "L1", 1, dict(settings, evals_dir=str(tmp_path / "none")))
    assert got == dict(policy_sampling=dict(temperature=1.0, top_p=1.0, top_k=-1), judge_sampling=None,
                       gt_judge_sampling=None)
    assert "no evaluation of the source's launch L1" in where["gt_judge_sampling"]
    value, why = train.gt_sampling_from_evaluations(src, "L0", settings)  # the folders name the launch L1
    assert value is None and "no evaluation of the source's launch L0" in why and why.endswith("not compared")
    with monkeypatch.context() as m:  # and then a branch is accepted whatever its own judge's parameters are
        m.setattr(train, "gt_sampling_from_evaluations", lambda *a: (None, "no record: not compared"))
        m.setattr(calls, "TINKER_JUDGE_SAMPLING", {JUDGE_MODEL: dict(narrow, top_k=40)})
        b, _ = branch_check(tmp_path, data, **bkw)
        assert b["source_sampling"]["gt_judge_sampling"] == dict(value=None, read_from="no record: not compared")
    # the branch starts from the source's checkpoint and trains
    assert train.main(argv(tmp_path, data, **bkw), service=w.service()) == 0
    assert [s["step"] for s in steps(tmp_path / "branch")] == [2]
    held = json.loads((tmp_path / "branch" / "branch.json").read_text())["source_sampling"]["gt_judge_sampling"]
    assert held["value"] == narrow and snapshot(tmp_path, "evalonly") == before


def test_relaunch_adds_the_sampling_parameters_to_older_settings(tok_ren, tmp_path, data):
    """A run whose settings.json is from before the sampling parameters were recorded goes on: the relaunch adds
    them with its own values, notes each and writes a line to settings_changes.jsonl; the next launch finds them."""
    w = World(tok_ren[0])
    kw = dict(no_judge=True, flaw_identified=None, flaw_unmatched=None)  # a ground-truth judge on Tinker, no judge
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=2, **kw), service=w.service()) == 0
    out = tmp_path / "run"
    held = json.loads((out / "settings.json").read_text())
    values = dict(policy_sampling=dict(temperature=1.0, top_p=1.0, top_k=-1), judge_sampling=None,
                  gt_judge_sampling=dict(temperature=1.0, top_p=0.95, top_k=20))
    assert {k: held[k] for k in train.SAMPLING} == values
    without_sampling(out)
    assert not set(train.SAMPLING) & set(json.loads((out / "settings.json").read_text()))
    (out / "DONE").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=3, **kw), service=w.service()) == 0
    assert json.loads((out / "settings.json").read_text()) == dict(held, max_steps=3)
    changes = [json.loads(l)["changes"] for l in (out / "settings_changes.jsonl").read_text().splitlines()]
    assert changes == [dict(max_steps=[2, 3], **{k: [None, v] for k, v in values.items()})]
    notes = json.loads((out / "launches" / "L2" / "notes.json").read_text())["notes"]
    assert sorted(notes) == sorted(
        [f"setting {k} added to settings.json, which is from before it was recorded: {v!r}"
         for k, v in values.items()] + ["setting max_steps changed: 2 -> 3"])
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(0, "L1"), (1, "L1"), (2, "L2")]
    (out / "DONE").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L3", max_steps=4, **kw), service=w.service()) == 0
    assert json.loads((out / "launches" / "L3" / "notes.json").read_text())["notes"] == [
        "setting max_steps changed: 3 -> 4"]


def test_branch_names_the_ground_truth_model_its_source_inherited(tok_ren, tmp_path, data, monkeypatch, capsys):
    """The source trained without a judge and with the flaw reward; its ground-truth judge on Tinker named no model
    and had the judge's (--judge-model Qwen/Qwen3.8-27B). A branch that switches on a judge behind an API would
    give the ground-truth judge the default Tinker model instead: refused, naming the option that keeps the
    source's model. With --gt-judge-model <the source's model> the branch starts, its ground-truth judge is the
    source's, branch.json and settings.json hold the model's id, and a relaunch must name it again. Naming it is
    allowed only with the judge switch, and only the source's model."""
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder-not-a-key")
    tok = tok_ren[0]
    small = "Qwen/Qwen3.8-27B"
    w = World(tok, judge_model=small)
    flaw = dict(flaw_identified=None, flaw_unmatched=None)  # the trainer's defaults: 0.2 and 0.05
    src = nojudge_run(w, tmp_path, data, max_steps=2, judge_model=small, **flaw)
    before = snapshot(tmp_path, "nojudge")
    gt_models = lambda run, t, launch: {r["model"] for r in records(  # noqa: E731
        run / "rollouts" / f"step_{t:06d}_{launch}.jsonl.gz") if r["kind"] == "gt_judge"}
    assert gt_models(src, 1, "L1") == {small}
    kw = dict(out="branch", branch_from=src, branch_step=2, max_steps=3, judge_weight=3.0, judge_backend="api",
              judge_model="openai/gpt-6-luna", judge_effort="low", **flaw)
    run = lambda **more: train.main(argv(tmp_path, data, **{**kw, **more}), service=w.service(),  # noqa: E731
                                    judge_http_client=FakeJudgeApi(tok).client())
    out = tmp_path / "branch"
    for more in (dict(), dict(gt_judge_model=JUDGE_MODEL)):  # the default it would get, unnamed or named
        assert run(launch_id="B1", **more) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "would give the ground-truth judge another model than the source's" in err
        assert f"('{small}' in {src}/launches/L1/settings.json, '{JUDGE_MODEL}' in the branch)" in err
        assert f"--gt-judge-model {small}" in err
    assert not (out / "settings.json").exists() and len(w.created) == 1
    assert run(launch_id="B1", gt_judge_model=small) == 0
    (s,) = steps(out)
    assert s["step"] == 2 and s["J_mean"] == pytest.approx(6 / 9) and s["gt_judge"]["n_asked"] > 0
    assert gt_models(out, 2, "B1") == {small}
    assert json.loads((out / "settings.json").read_text())["gt_judge_model"] == small
    b = json.loads((out / "branch.json").read_text())
    assert b["differences"]["gt_judge_model"] == dict(source=None, branch=small)
    assert b["judge_switched_on"] == dict(step=2, source_use_judge=False, branch_use_judge=True, judge_weight=3.0)
    (out / "DONE").unlink()
    assert run(launch_id="B2", max_steps=4) == train.EXIT_REFUSED  # the branch keeps the model it named
    assert f"settings differ from {out}/settings.json: {{'gt_judge_model': ('{small}', None)}}" in \
        capsys.readouterr().err
    # without a judge switch a branch has its source's --gt-judge-model, also when the model would be the same
    with pytest.raises(ValueError, match="'gt_judge_model': \\(None, 'Qwen/Qwen3.8-27B'\\)"):
        branch_check(tmp_path, data, out="other", branch_from=src, branch_step=2, no_judge=True, judge_model=small,
                     gt_judge_model=small, **flaw)
    assert snapshot(tmp_path, "nojudge") == before
