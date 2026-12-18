"""Drive the GPU pod for the NLA readouts from the host machine.

    source <run dir>/state/pod_env.sh   # API keys, POD_SSH_KEY(_PUBKEY), POD_IMAGE, POD_OPS_DIR
    python podrun.py --run <run dir> up              # create the pod (steering-vectors podctl), wait for ssh
    python podrun.py --run <run dir> keep            # detached: names the pod for the box's watchdog, logs status
    python podrun.py --run <run dir> push            # code, items, adapter -> /workspace
    python podrun.py --run <run dir> job [--offline 0] <name> -- <command on the pod>   # detached on the pod, a
                                                     # marker when done; options go before <name>
    python podrun.py --run <run dir> status
    python podrun.py --run <run dir> fetch           # /workspace/out -> <run dir>/results/pod
    python podrun.py --run <run dir> down            # terminate the pod named in <run dir>/state/pod.json

Pods are created and terminated only through podctl.py from a frozen steering-vectors checkout (<run dir>/PODCTL
holds its path), which keeps its own state of the pods it created and refuses others. The pod id this run rented is
in <run dir>/state/pod.json and the run log.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
NAME = os.environ.get("MR_CANADA_NLA_POD_NAME", f"{os.environ.get('MR_POD_PREFIX', 'johannes-')}canada-nla")
GPU = "NVIDIA H100 80GB HBM3|NVIDIA H200"


def now():
    return datetime.now(ZoneInfo(os.environ.get("CLAUDE_RESEARCH_TZ", "America/Los_Angeles"))).strftime(
        "%Y-%m-%d %H:%M %Z")


def log(run: Path, msg: str):
    with open(run / "RUN_LOG.md", "a") as f:
        f.write(f"- {now()}: {msg}\n")
    print(msg, flush=True)


def podctl(run: Path) -> list[str]:
    return [sys.executable, str(Path((run / "PODCTL").read_text().strip()) / "pod/ops/podctl.py")]


def state(run: Path) -> dict:
    return json.loads((run / "state/pod.json").read_text())


def ssh_base(st: dict) -> list[str]:
    return ["ssh", "-i", os.environ["POD_SSH_KEY"], "-p", str(st["port"]), "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=15", "-o", "IdentitiesOnly=yes",
            "-o", "IdentityAgent=none", f"root@{st['ip']}"]


def ssh(st: dict, cmd: str, check=True, capture=False):
    return subprocess.run(ssh_base(st) + [cmd], check=check, text=True, capture_output=capture)


def rsync(st: dict, src: str, dst: str, extra=()):
    e = " ".join(ssh_base(st)[:-1])
    subprocess.run(["rsync", "-rltz", "--no-o", "--no-g", *extra, "-e", e, src, dst], check=True)


def up(a):
    run = a.run
    (run / "state").mkdir(exist_ok=True)
    if (run / "state/pod.json").exists():
        sys.exit("state/pod.json exists: this run already has a pod")
    cmd = podctl(run) + ["create", "--name", NAME, "--gpu", GPU, "--gpu-count", str(a.gpus),
                         "--assume-cost", str(a.assume_cost), "--volume", "400", "--container-disk", "60",
                         "--kill-after", str(a.kill_after)]
    out = subprocess.run(cmd, text=True, capture_output=True)
    print(out.stdout, out.stderr)
    if out.returncode != 0:
        log(run, f"podctl create failed ({out.returncode}): {(out.stdout + out.stderr).strip()[-400:]}")
        sys.exit(1)
    made = json.loads(out.stdout.strip().splitlines()[-1])  # podctl prints {"id", "name", "costPerHr"} last
    pod_id = made["id"]
    log(run, f"pod created: id {pod_id}, name {NAME}, {a.gpus}x ({GPU}), {made.get('costPerHr')} USD/h, "
             f"kill timer {a.kill_after} h")
    (run / "state/pod.json").write_text(json.dumps(dict(id=pod_id, name=NAME, created=now(),
                                                        cost_per_hr=made.get("costPerHr"))))
    ip_port = subprocess.run(podctl(run) + ["wait-ssh", pod_id, "--timeout", "1200"], check=True, text=True,
                             capture_output=True).stdout.strip().splitlines()[-1].split()
    st = dict(state(run), ip=ip_port[0], port=int(ip_port[1]))
    (run / "state/pod.json").write_text(json.dumps(st))
    for _ in range(20):
        if ssh(st, "true", check=False).returncode == 0:
            break
        time.sleep(15)
    dl = ssh(st, "cat /root/kill_timer.deadline 2>/dev/null; nvidia-smi --query-gpu=name,memory.total "
                 "--format=csv,noheader; df -h /workspace | tail -1", check=False, capture=True).stdout
    log(run, f"pod {pod_id} reachable at {st['ip']}:{st['port']}; kill-timer deadline / GPUs / disk: "
             f"{' | '.join(dl.split(chr(10)))}")


def keep(a):
    """Runs detached; its command line names the pod (the box's watchdog looks for that)."""
    st = state(a.run)
    pod = a.pod or st["id"]
    assert pod == st["id"]
    while not (a.run / "state/released").exists():
        r = ssh(st, "ls /workspace/markers 2>/dev/null | tr '\\n' ' '; nvidia-smi --query-gpu=utilization.gpu "
                    "--format=csv,noheader | tr '\\n' ' '", check=False, capture=True)
        with open(a.run / "state/keep.log", "a") as f:
            f.write(f"{now()} pod {pod}: markers / GPU util: {r.stdout.strip()} {r.stderr.strip()[-200:]}\n")
        try:  # outputs (activations, partial decode shards, logs) survive the pod (plan review R11)
            fetch(a)
        except subprocess.CalledProcessError as e:
            with open(a.run / "state/keep.log", "a") as f:
                f.write(f"{now()} fetch failed: {e}\n")
        time.sleep(300)


def push(a):
    st = state(a.run)
    ssh(st, "mkdir -p /workspace/code /workspace/in /workspace/out /workspace/markers /workspace/logs")
    rsync(st, str(HERE / "pod") + "/", f"root@{st['ip']}:/workspace/code/")
    rsync(st, str(a.run / "data/items.json"), f"root@{st['ip']}:/workspace/in/items.json")
    rsync(st, str(Path(a.adapter)) + "/", f"root@{st['ip']}:/workspace/in/adapter/")
    print(ssh(st, "ls -la /workspace/in /workspace/in/adapter /workspace/code", capture=True).stdout)


def job(a):
    st = state(a.run)
    cmd = " ".join(a.command)
    wrapped = (f"cd /workspace && rm -f markers/{a.name}.done markers/{a.name}.failed && "
               f"( export HF_HOME=/dev/shm/hf HF_HUB_OFFLINE={a.offline}; {cmd} ) >> logs/{a.name}.log 2>&1 "
               f"&& date -u > markers/{a.name}.done || date -u > markers/{a.name}.failed")
    ssh(st, "mkdir -p /workspace/markers /workspace/logs")
    # setsid + redirected fds: nothing of the job holds the ssh session open, so this returns at once
    ssh(st, f"setsid nohup bash -c {shlex.quote(wrapped)} > /dev/null 2>&1 < /dev/null &")
    log(a.run, f"pod job {a.name} started: {cmd}")


def status(a):
    st = state(a.run)
    print(ssh(st, "ls -la /workspace/markers; for f in /workspace/logs/*.log; do echo == $f; tail -n 3 $f; done; "
                  "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader", check=False,
              capture=True).stdout)


def fetch(a):
    st = state(a.run)
    dst = a.run / "results/pod"
    dst.mkdir(parents=True, exist_ok=True)
    rsync(st, f"root@{st['ip']}:/workspace/out/", str(dst) + "/")
    rsync(st, f"root@{st['ip']}:/workspace/logs/", str(dst / "logs") + "/")
    if getattr(a, "cmd", "") == "fetch":
        print(subprocess.run(["ls", "-la", str(dst)], capture_output=True, text=True).stdout)


def down(a):
    st = state(a.run)
    subprocess.run(podctl(a.run) + ["terminate", st["id"]], check=True)
    (a.run / "state/released").write_text(now())
    log(a.run, f"pod {st['id']} terminated (podctl terminate)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=lambda p: Path(p).resolve())
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("--gpus", type=int, default=4)
    u.add_argument("--assume-cost", type=float, default=16.0)
    u.add_argument("--kill-after", type=float, default=8)
    k = sub.add_parser("keep")
    k.add_argument("--pod", default="")
    p = sub.add_parser("push")
    p.add_argument("--adapter", required=True)
    j = sub.add_parser("job")
    j.add_argument("name")
    j.add_argument("--offline", type=int, default=1, help="HF_HUB_OFFLINE for the job (setup needs 0)")
    j.add_argument("command", nargs=argparse.REMAINDER)
    sub.add_parser("status")
    sub.add_parser("fetch")
    sub.add_parser("down")
    a = ap.parse_args()
    if a.cmd == "job" and a.command and a.command[0] == "--":
        a.command = a.command[1:]
    {"up": up, "keep": keep, "push": push, "job": job, "status": status, "fetch": fetch, "down": down}[a.cmd](a)


if __name__ == "__main__":
    main()
