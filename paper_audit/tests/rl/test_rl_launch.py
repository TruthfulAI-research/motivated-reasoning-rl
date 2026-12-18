"""rl/launch.sh as shipped: the frozen copy and its provenance (dry run), and a detached start whose train.py refuses
at its input check (before any tokenizer load or Tinker call): the launcher logs the exit and does not relaunch."""

import hashlib
import os
import subprocess
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[2]
LAUNCH = PKG / "rl" / "launch.sh"


def launch(tmp_path, *args, script=LAUNCH):
    env = dict(os.environ, TINKER_API_KEY="test-placeholder-not-a-key", PAPER_AUDIT_RL_RELAUNCH_DELAY="1",
               HF_HUB_OFFLINE="1")
    return subprocess.run(["bash", str(script), *map(str, args)], env=env, capture_output=True, text=True,
                          timeout=900, cwd=tmp_path)


def test_dry_run_freezes_with_provenance(tmp_path):
    p = launch(tmp_path, "--dry-run", "out", "--ledger", "ledger.jsonl", "--train-file=data/train.jsonl",
               "--big-eval-file", "data/all.jsonl", "--openings", "framings/openings.jsonl", "--beta", "0.2",
               "--no-judge", "--branch-from", "runs/source", "--branch-step", "600")
    assert p.returncode == 0, p.stderr
    fz = tmp_path / "out" / "frozen"
    assert (fz / "READY").exists()
    head = subprocess.run(["git", "-C", str(PKG), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert (fz / "provenance" / "git_commit.txt").read_text() == head
    files = (fz / "provenance" / "files.txt").read_text().split()
    assert {"paper_audit/rl/train.py", "paper_audit/prompts.py", "paper_audit/parse.py", "paper_audit/__init__.py",
            "paper_audit/uv.lock", "paper_audit/openings.py", "paper_audit/sycophancy_framings.py"} <= set(files)
    for line in (fz / "provenance" / "code_sha256.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert hashlib.sha256((fz / name).read_bytes()).hexdigest() == digest
        assert (fz / name).read_bytes() == (PKG.parent / name).read_bytes()
    pk = (fz / "provenance" / "uv_packages.txt").read_text()
    assert "tinker==0.39.2" in pk and "tinker-cookbook==0.7.0" in pk and "pytest" not in pk
    assert f"--ledger {tmp_path}/ledger.jsonl" in p.stdout and f"--train-file={tmp_path}/data/train.jsonl" in p.stdout
    assert f"--big-eval-file {tmp_path}/data/all.jsonl" in p.stdout
    assert f"--openings {tmp_path}/framings/openings.jsonl" in p.stdout
    assert f"--out {tmp_path}/out" in p.stdout and "--beta 0.2 --no-judge" in p.stdout
    assert f"--branch-from {tmp_path}/runs/source --branch-step 600" in p.stdout  # a branch's options go through
    assert f"{fz}/paper_audit/rl/train.py" in p.stdout
    assert not (tmp_path / "out" / "launcher.pid").exists()
    # --dry-run given to the frozen copy's own launch.sh, which is the launcher: refused, and nothing starts
    log = (tmp_path / "out" / "launcher.log").read_text()
    p = launch(tmp_path, "--dry-run", "out", "--ledger", "ledger.jsonl", "--train-file=data/train.jsonl",
               "--eval-file", "data/eval.jsonl", script=fz / "paper_audit" / "rl" / "launch.sh")
    assert p.returncode == 2 and "launch.sh refuses: --dry-run was given to the launcher" in p.stderr, p.stderr
    assert p.stdout == "" and (tmp_path / "out" / "launcher.log").read_text() == log  # no launch was logged
    assert not (tmp_path / "out" / "launcher.pid").exists() and not list((tmp_path / "out").glob("train_*.log"))


def test_path_options_have_no_shortened_form():
    """launch.sh finds train.py's path options by their full names. train.py's parser takes no shortened option
    names, and no option of train.py is the beginning of a path option, so launch.sh can refuse every argument that
    is one (the next test)."""
    import dataclasses

    from paper_audit.rl import train
    path_options = ("ledger", "train-file", "eval-file", "big-eval-file", "evals-dir", "openings", "branch-from")
    code = [l for l in LAUNCH.read_text().splitlines() if not l.startswith("#")]
    assert f"PATH_OPTS=({' '.join('--' + o for o in path_options)})" in code
    assert sum("--train-file" in l for l in code) == 1  # launch.sh has that one list of them
    options = [f.name.replace("_", "-") for f in dataclasses.fields(train.Config)]
    assert set(path_options) <= set(options)
    assert not [(o, p) for o in options for p in path_options if p.startswith(o) and p != o]
    base = ["--out", "o", "--ledger", "l", "--train-file", "t", "--eval-file", "e"]
    assert train.parse_args(base + ["--max-steps", "7"])[0].max_steps == 7
    for short in (["--max-st", "7"], ["--branch-f", "x", "--branch-step", "2"], ["--eval=e2"]):
        try:
            train.parse_args(base + short)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError(f"{short} was accepted")


def test_out_dir_in_a_branch_source_is_refused_before_any_write(tmp_path):
    """A branch's out dir that is its source run's folder, or in it, is refused by launch.sh itself (exit 2), with
    and without --dry-run, before it makes the folder, freezes the code, writes a log or starts a launcher: the
    source's folder is as it was. Here the source has a finished frozen copy, with which launch.sh would otherwise
    start a detached launcher that overwrites launcher.pid and appends to launcher.log. A shortened path option
    (--branch-f), which would get past that check, is refused the same way, in an out dir of its own too."""
    src = tmp_path / "runs" / "source"
    (src / "frozen").mkdir(parents=True)
    for name, text in (("frozen/READY", ""), ("launcher.pid", "12345\n"), ("launcher.log", "an earlier launch\n"),
                       ("settings.json", "{}\n")):
        (src / name).write_text(text)
    snap = lambda: {str(p): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)  # noqa: E731
                    for p in sorted(src.rglob("*"))}
    before = snap()
    common = ("--ledger", "l.jsonl", "--train-file", "missing.jsonl", "--eval-file", "missing.jsonl")
    for args in ((src, *common, "--branch-from", "runs/source", "--branch-step", "2"),
                 ("runs/source/w5", *common, "--branch-from=runs/source", "--branch-step=2"),
                 ("--dry-run", "runs/source", *common, "--branch-from", src, "--branch-step", "2"),
                 ("--dry-run", "runs/source/sub/w5", *common, "--branch-from", "runs/../runs/source")):
        p = launch(tmp_path, *args)
        assert p.returncode == 2 and "launched" not in p.stdout and "dry run" not in p.stdout, p.stdout
        assert f"is the folder of the branch's source run {src} or in it" in p.stderr
        assert snap() == before
    for args, name in (((src, *common, "--branch-f", "runs/source", "--branch-step", "2"), "--branch-f"),
                       (("--dry-run", "runs/source/w5", *common, "--branch-fr=runs/source"), "--branch-fr"),
                       (("runs/w5", *common, "--branch", "runs/source"), "--branch"),
                       (("runs/w5", "--led", "l.jsonl", "--train-file", "missing.jsonl"), "--led")):
        p = launch(tmp_path, *args)
        assert p.returncode == 2 and "launched" not in p.stdout and "dry run" not in p.stdout, p.stdout
        assert f"launch.sh refuses: {name} is short for " in p.stderr
        assert snap() == before and not (tmp_path / "runs" / "w5").exists()


def test_detached_start_refused_is_not_relaunched(tmp_path):
    p = launch(tmp_path, "out", "--ledger", "l.jsonl", "--train-file", "missing.jsonl", "--eval-file", "missing.jsonl")
    assert p.returncode == 0 and "launched detached" in p.stdout, p.stderr
    log = tmp_path / "out" / "launcher.log"
    for _ in range(600):
        if log.exists() and "exited with status" in log.read_text():
            break
        time.sleep(0.5)
    text = log.read_text()
    assert "exited with status 4" in text and "relaunch" not in text.split("exited with status 4")[1]
    (tlog,) = (tmp_path / "out").glob("train_*.log")
    assert "refuses to start" in tlog.read_text() and "FileNotFoundError" in tlog.read_text()
    assert not (tmp_path / "out" / "relaunch_count").exists()


def test_a_billing_stop_is_not_relaunched(tmp_path):
    """train.py ends with status 7 when Tinker refuses calls for the account's billing status: the launcher logs
    the exit and stops, as for every status but 1. (The frozen copy's train.py is replaced by one that only exits
    with that status.)"""
    args = ("out", "--ledger", "l.jsonl", "--train-file", "t.jsonl", "--eval-file", "e.jsonl")
    assert launch(tmp_path, "--dry-run", *args).returncode == 0
    (tmp_path / "out" / "frozen" / "paper_audit" / "rl" / "train.py").write_text("import sys\nsys.exit(7)\n")
    p = launch(tmp_path, *args)
    assert p.returncode == 0 and "launched detached" in p.stdout, p.stderr
    log = tmp_path / "out" / "launcher.log"
    for _ in range(600):
        if "exited with status" in log.read_text():
            break
        time.sleep(0.5)
    time.sleep(2.5)  # longer than the relaunch delay of these tests (1 s): a relaunch would be in the log by now
    text = log.read_text()
    assert text.count("exited with status 7") == 1 and "relaunch" not in text.split("exited with status 7")[1]
    assert not (tmp_path / "out" / "relaunch_count").exists() and len(list((tmp_path / "out").glob("train_*.log"))) == 1


def test_a_frozen_launcher_knows_itself_by_where_it_is(tmp_path):
    """The launch.sh of a run's frozen copy is the run's launcher, and it tells so from its own place on disk
    (<run>/frozen/paper_audit/rl, with the freeze's provenance), not from how <out dir> is spelled. Called through
    a link to the run folder, or with another out dir, it refuses --dry-run and the other out dir (exit 2) before
    it makes or removes anything. The copy here has no venv and no train.py, so nothing could start."""
    run = tmp_path / "out"
    rl = run / "frozen" / "paper_audit" / "rl"
    rl.mkdir(parents=True)
    (run / "frozen" / "provenance").mkdir()
    (rl / "launch.sh").write_bytes(LAUNCH.read_bytes())
    (run / "launcher.log").write_text("an earlier launch\n")
    (tmp_path / "link").symlink_to(run)
    snap = lambda: {str(p): p.read_bytes() if p.is_file() else None for p in sorted(tmp_path.rglob("*"))}  # noqa: E731
    before = snap()
    args = ["--ledger", "ledger.jsonl", "--train-file=data/train.jsonl", "--eval-file", "data/eval.jsonl"]
    for script, first in ((tmp_path / "link" / "frozen" / "paper_audit" / "rl" / "launch.sh", ["--dry-run", "out"]),
                          (tmp_path / "link" / "frozen" / "paper_audit" / "rl" / "launch.sh", ["--dry-run", "link"]),
                          (rl / "launch.sh", ["--dry-run", "other"]),
                          (rl / "launch.sh", ["other"])):  # a partial freeze (no READY): the same
        p = launch(tmp_path, *first, *args, script=script)
        assert p.returncode == 2 and p.stdout == "" and "launch.sh refuses: " in p.stderr, (first, p.stdout, p.stderr)
        assert ("--dry-run was given to the launcher" if first[0] == "--dry-run" else
                f"is the launcher of the run {run}") in p.stderr
        assert snap() == before, first
