"""launch.sh's relaunch loop, run as shipped against a fake train module (no Tinker, no uv)."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]

FAKE_TRAIN = '''import os, sys
from pathlib import Path
if "--settle-crashed" in sys.argv:  # the launcher settles the ledger before it writes STOPPED
    print("SETTLED; continue from the last periodic checkpoint")
    sys.exit(0)
calls = Path(os.environ["FAKE_CALLS"])
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
statuses = os.environ["FAKE_STATUSES"].split(",")
sys.exit(int(statuses[min(n, len(statuses) - 1)]))
'''


def run_launcher(tmp_path, statuses):
    out = tmp_path / "out"
    pkg = out / "frozen" / "canada_general" / "canada_rl"
    (pkg / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(PKG / "launch.sh", pkg / "launch.sh")  # the real launcher
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(FAKE_TRAIN)
    os.symlink(sys.executable, pkg / ".venv" / "bin" / "python")
    (out / "frozen" / "READY").touch()
    env = dict(os.environ, CANADA_RL_RELAUNCH_DELAY="0", FAKE_STATUSES=statuses, FAKE_CALLS=str(tmp_path / "calls"))
    p = subprocess.run(["bash", str(pkg / "launch.sh"), str(out), "--x", "1"], env=env, capture_output=True, timeout=120)
    calls = (tmp_path / "calls").read_text().splitlines()
    return p.returncode, calls, out


def test_relaunch_three_times_then_stopped(tmp_path):
    status, calls, out = run_launcher(tmp_path, "1")
    assert status == 1 and len(calls) == 4  # one launch + 3 relaunches
    assert (out / "relaunch_count").read_text().strip() == "3"
    stopped = (out / "STOPPED").read_text()
    assert "relaunch limit (3) reached" in stopped
    # before STOPPED was written the last launch's reservations were settled, and STOPPED says where to continue from
    assert "SETTLED; continue from the last periodic checkpoint" in stopped
    assert "settled the last launch's open reservations before STOPPED" in (out / "launcher.log").read_text()
    assert all("--out" in c and "--launch-id" in c and c.endswith("--x 1") for c in calls)
    assert len({c.split("--launch-id ")[1].split()[0] for c in calls}) >= 1


def test_relaunch_then_finish(tmp_path):
    status, calls, out = run_launcher(tmp_path, "1,0")
    assert status == 0 and len(calls) == 2 and not (out / "STOPPED").exists()


def test_no_relaunch_on_stop_budget_refusal_or_signal(tmp_path):
    for st in ("3", "4", "6", "137"):
        d = tmp_path / st
        d.mkdir()
        status, calls, _ = run_launcher(d, st)
        assert status == int(st) and len(calls) == 1


FAKE_TRAIN_STEPS = '''import json, os, sys
from pathlib import Path
if "--settle-crashed" in sys.argv:
    print("SETTLED; continue from the last periodic checkpoint")
    sys.exit(0)
calls = Path(os.environ["FAKE_CALLS"])
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with calls.open("a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
out, launch = Path(args[args.index("--out") + 1]), args[args.index("--launch-id") + 1]
steps = [int(x) for x in os.environ["FAKE_STEPS"].split(",")]
with open(out / "steps.jsonl", "a") as f:
    for k in range(steps[min(n, len(steps) - 1)]):
        f.write(json.dumps({"step": k, "launch_id": launch, "usd_actual": 0.0}) + "\\n")
statuses = os.environ["FAKE_STATUSES"].split(",")
sys.exit(int(statuses[min(n, len(statuses) - 1)]))
'''


def test_relaunch_count_resets_after_20_completed_steps(tmp_path):
    out = tmp_path / "out"
    pkg = out / "frozen" / "canada_general" / "canada_rl"
    (pkg / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(PKG / "launch.sh", pkg / "launch.sh")
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(FAKE_TRAIN_STEPS)
    os.symlink(sys.executable, pkg / ".venv" / "bin" / "python")
    (out / "frozen" / "READY").touch()
    # launches 1-5 crash; launch 2 had completed 20 steps, so the count restarts after it (launch ids are per second:
    # a 1 s delay keeps them distinct)
    env = dict(os.environ, CANADA_RL_RELAUNCH_DELAY="1", FAKE_STATUSES="1", FAKE_STEPS="0,20,0",
               FAKE_CALLS=str(tmp_path / "calls"))
    p = subprocess.run(["bash", str(pkg / "launch.sh"), str(out)], env=env, capture_output=True, timeout=120)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert p.returncode == 1 and len(calls) == 5  # without the reset: 4
    log = (out / "launcher.log").read_text()
    assert log.count("relaunch count reset") == 1 and "relaunch limit (3) reached" in (out / "STOPPED").read_text()


def test_path_arguments_are_resolved_against_the_callers_directory(tmp_path):
    """train.py runs inside the frozen copy, so relative path arguments must be made absolute first."""
    out = tmp_path / "out"
    pkg = out / "frozen" / "canada_general" / "canada_rl"
    (pkg / ".venv" / "bin").mkdir(parents=True)
    shutil.copy(PKG / "launch.sh", pkg / "launch.sh")
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text(FAKE_TRAIN)
    os.symlink(sys.executable, pkg / ".venv" / "bin" / "python")
    (out / "frozen" / "READY").touch()
    caller = tmp_path / "caller"
    caller.mkdir()
    env = dict(os.environ, CANADA_RL_RELAUNCH_DELAY="0", FAKE_STATUSES="0", FAKE_CALLS=str(tmp_path / "calls"))
    args = ["../out", "--items", "a.jsonl", "sub/b.jsonl", str(tmp_path / "c.jsonl"), "--ledger", "led.jsonl",
            "--entity-cache-dir=cache", "--init-parent", "../parent", "--init-from", "tinker://x/weights/y",
            "--evaluators", "canada_rl.evals.inloop:factory", "--mix", "F1=1"]
    p = subprocess.run(["bash", str(pkg / "launch.sh"), *args], cwd=caller, env=env, capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr
    (call,) = (tmp_path / "calls").read_text().splitlines()
    argv = call.split()
    i = argv.index("--items")
    assert argv[i + 1:i + 4] == [str(caller / "a.jsonl"), str(caller / "sub" / "b.jsonl"), str(tmp_path / "c.jsonl")]
    assert argv[argv.index("--out") + 1] == str(out)
    assert argv[argv.index("--ledger") + 1] == str(caller / "led.jsonl")
    assert f"--entity-cache-dir={caller / 'cache'}" in argv
    assert argv[argv.index("--init-parent") + 1] == str(tmp_path / "parent")
    assert argv[argv.index("--init-from") + 1] == "tinker://x/weights/y"  # not a file path: unchanged
    assert argv[argv.index("--evaluators") + 1] == "canada_rl.evals.inloop:factory"
    assert argv[-2:] == ["--mix", "F1=1"]
