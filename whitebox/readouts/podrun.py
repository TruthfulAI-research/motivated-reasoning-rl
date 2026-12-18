"""Drive the GPU pod for the readouts from the host machine. Standard library only.

    source <run dir>/state/pod_env.sh   # keys (# ensure API keys are exported in the environment), POD_SSH_KEY, POD_SSH_PUBKEY,
                                        # POD_IMAGE (an image with a kill timer and uv), POD_OPS_DIR
    P="python readouts/podrun.py --run <run dir>"      # [--name johannes-<x>] for another pod of the run
    $P up --gpus 4 --assume-cost <USD per hour> --kill-after <hours>   # create the pod (steering-vectors podctl),
                                                       # wait for ssh, check the kill timer and the NVIDIA driver
    $P keep                                            # start it detached: logs status and fetches every 5 minutes,
                                                       # ends when the pod is released or gone
    $P push                                            # the code
    $P push --set S --items <S>_items.json --adapter <policy>=<PEFT adapter dir> ...   # and a set's items and adapters
    $P push --restore-from <pod name>                  # and an earlier pod's fetched outputs, onto a new pod
    $P put --to <folder> <file or folder> ...          # other inputs -> /workspace/in/<folder>/ on the pod (the GLM
                                                       # lens's item and job files, pod/README.md)
    <command> | $P pipe <file on the pod>              # standard input -> a file on the pod that only root reads:
                                                       # for what must be in no file on the host and on no
                                                       # command line (signed download URLs); it is not logged
    $P job <name> -- <command on the pod>              # detached on the pod, with a marker when it ends
    $P wait <name> [<name> ...]                        # until the jobs ended; exit 1 when one failed
    $P status
    $P timer [--at-most <hours>]                       # exit 1 unless the pod's kill timer is armed: a deadline in
                                                       # the future (at most that far) and the timer's process
    $P fetch                                           # the pod's out/, logs/ and markers/ ->
                                                       # <run dir>/results/pod/<pod name>/
    $P merge --set S --items <S>_items.json            # shard files + items -> <run dir>/results/<S>_reads.jsonl,
                                                       # <S>_olens_reads.jsonl, <S>_capture.json and the receipt
                                                       # <S>_merge.json (the reads files' sha256); stops when
                                                       # the folder holds another build of S (check_out_folder)
    $P down                                            # fetch, terminate the pod named in the state file, and
                                                       # check RunPod's list (released only when it is not there)

A set S is named <task>_<set> (paper_audit_dense); its items file is <S>_items.json, with <S>_items.summary.json
beside it. Pods are created and terminated only through podctl.py from a frozen steering-vectors checkout
(<run dir>/PODCTL holds its path), which keeps its own state of the pods it created and refuses others. The pod this
run rented is in <run dir>/state/<name>.json and in <run dir>/RUN_LOG.md; `down` terminates that pod and no other.
readouts/pod/README.md has the order of the steps.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pod"))  # the checks and fingerprints the pod code makes (standard library only)
from capture import check_items  # noqa: E402
from shards import (REMOVE_FIRST, SET_RE, acts_problem, adapter_fingerprint, all_rows,  # noqa: E402
                    capture_fingerprint, digest, file_sha256, input_changes, items_fingerprint, manifest_sha256,
                    shard_rows, shuffled)

PREFIX = os.environ.get("MR_POD_PREFIX", "johannes-")  # pod name prefix (override via MR_POD_PREFIX)
ROOT = "/workspace"  # on the pod
NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
ITEM_STRUCTURE = ("key", "policy", "ids", "positions", "template", "n_prompt")  # the other item fields are metadata
# The NLA environment's torch (2.14.1 from PyPI) is built for CUDA 13.0, which needs NVIDIA driver 580 or newer.
MIN_DRIVER = 580
KEEP_SECONDS = 300


def now() -> str:
    return datetime.now(ZoneInfo(os.environ.get("CLAUDE_RESEARCH_TZ", "America/Los_Angeles"))).strftime(
        "%Y-%m-%d %H:%M %Z")


def log(run: Path, msg: str) -> None:
    with open(run / "RUN_LOG.md", "a") as f:
        f.write(f"- {now()}: {msg}\n")
    print(msg, flush=True)


def need(variable: str) -> str:
    value = os.environ.get(variable)
    if not value:
        sys.exit(f"{variable} is not set: source <run dir>/state/pod_env.sh first")
    return value


def podctl(run: Path) -> list[str]:
    pointer = run / "PODCTL"
    if not pointer.exists():
        sys.exit(f"{pointer} is missing: it holds the path of the frozen steering-vectors checkout")
    return [sys.executable, str(Path(pointer.read_text().strip()) / "pod/ops/podctl.py")]


def state_path(a) -> Path:
    return a.run / "state" / f"{a.name}.json"


def state(a) -> dict:
    path = state_path(a)
    if not path.exists():
        sys.exit(f"{path} is missing: this run has no pod named {a.name}")
    return json.loads(path.read_text())


def ssh_base(a, st: dict) -> list[str]:
    if "ip" not in st:
        sys.exit(f"{state_path(a)} has no ip: `up` did not get as far as ssh (`down --skip-fetch` terminates the pod)")
    return ["ssh", "-i", need("POD_SSH_KEY"), "-p", str(st["port"]), "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={a.run / 'state' / 'known_hosts'}", "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=15", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", f"root@{st['ip']}"]


def ssh(a, st: dict, cmd: str, check=True, capture=False):
    return subprocess.run(ssh_base(a, st) + [cmd], check=check, text=True, capture_output=capture)


def rsync(a, st: dict, src: str, dst: str, extra=()) -> None:
    e = " ".join(shlex.quote(x) for x in ssh_base(a, st)[:-1])
    subprocess.run(["rsync", "-rltz", "--no-o", "--no-g", *extra, "-e", e, src, dst], check=True)


def remote(st: dict, path: str) -> str:
    return f"root@{st['ip']}:{path}"


def driver_problem(versions: list[str], at_least: int = MIN_DRIVER) -> str | None:
    """Why the pod's NVIDIA driver cannot run the environments, or None. at_least: the driver's major version
    that is asked for (default: what the NLA environment needs; `up --min-driver` for an environment that was run
    with a newer one, as the GLM lens's)."""
    if not versions:
        return "nvidia-smi reported no driver version"
    old = [v for v in versions if not v.split(".")[0].isdigit() or int(v.split(".")[0]) < at_least]
    if old:
        why = ("the NLA environment's torch is built for CUDA 13.0, which needs" if at_least == MIN_DRIVER
               else "this run asks for")
        return f"the NVIDIA driver is {', '.join(sorted(set(old)))}; {why} driver {at_least} or newer"
    return None


def up(a) -> None:
    run, path = a.run, state_path(a)
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        sys.exit(f"{path} exists: this run already has a pod named {a.name}")
    prefix = os.environ.get("MR_POD_PREFIX", PREFIX)
    cmd = podctl(run) + ["create", "--name", a.name, "--prefix", prefix, "--gpu", a.gpu, "--gpu-count", str(a.gpus),
                         "--assume-cost", str(a.assume_cost), "--volume", str(a.volume),
                         "--container-disk", str(a.container_disk), "--kill-after", str(a.kill_after)]
    out = subprocess.run(cmd, text=True, capture_output=True)
    print(out.stdout, out.stderr)
    if out.returncode != 0:
        log(run, f"podctl create failed ({out.returncode}): {(out.stdout + out.stderr).strip()[-400:]}")
        sys.exit(1)
    made = json.loads(out.stdout.strip().splitlines()[-1])  # podctl prints {"id", "name", "costPerHr"} last
    st = dict(id=made["id"], name=a.name, created=now(), cost_per_hr=made.get("costPerHr"), gpu=a.gpu, gpus=a.gpus,
              hf_home=a.hf_home)
    path.write_text(json.dumps(st))
    log(run, f"pod created: id {st['id']}, name {a.name}, {a.gpus}x ({a.gpu}), {st['cost_per_hr']} USD/h, "
             f"kill timer {a.kill_after} h, state {path}")
    ip_port = subprocess.run(podctl(run) + ["wait-ssh", st["id"], "--timeout", "1200"], check=True, text=True,
                             capture_output=True).stdout.strip().splitlines()[-1].split()
    st.update(ip=ip_port[0], port=int(ip_port[1]))
    path.write_text(json.dumps(st))
    for _ in range(20):  # sshd answers a little after the port opens
        if ssh(a, st, "true", check=False).returncode == 0:
            break
        time.sleep(15)
    else:
        log(run, f"pod {st['id']} does not answer ssh at {st['ip']}:{st['port']}")
        sys.exit(1)
    deadline = ssh(a, st, "cat /root/kill_timer.deadline", check=False, capture=True).stdout.strip()
    seen = ssh(a, st, f"nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -h /root {ROOT} | tail -2",
               check=False, capture=True).stdout
    log(run, f"pod {st['id']} reachable at {st['ip']}:{st['port']}; GPUs / disks: {' | '.join(seen.split(chr(10)))}")
    if deadline:
        log(run, f"pod {st['id']} kill-timer deadline (Unix seconds): {deadline}")
    elif a.no_kill_timer:
        log(run, f"WARNING: pod {st['id']} has no kill-timer deadline (/root/kill_timer.deadline): the image has no "
                 f"kill timer, so the pod bills until `down`")
    else:
        log(run, f"STOP: pod {st['id']} has no kill-timer deadline (/root/kill_timer.deadline), so nothing ends its "
                 f"billing if this run stops. The pod is still up and bills: `down --skip-fetch` releases it. "
                 f"`up --no-kill-timer` is for an image without a kill timer")
        sys.exit(1)
    drivers = ssh(a, st, "nvidia-smi --query-gpu=driver_version --format=csv,noheader", check=False,
                  capture=True).stdout.split()
    problem = driver_problem(drivers, a.min_driver)
    if problem:
        log(run, f"STOP: pod {st['id']} cannot run the readouts: {problem}. Nothing was installed. The pod is still "
                 f"up and bills: `down --skip-fetch` releases it; then rent another")
        sys.exit(1)
    log(run, f"pod {st['id']} NVIDIA driver {', '.join(sorted(set(drivers)))} (needs {a.min_driver} or newer)")


def pod_gone(a, st: dict) -> str | None:
    """Why the pod no longer exists (it deleted itself, or was terminated outside this run), or None. Only RunPod's
    own answer counts: an unreachable API or pod is not "gone"."""
    r = subprocess.run(podctl(a.run) + ["status", st["id"]], text=True, capture_output=True)
    if r.returncode != 0:
        return "RunPod no longer has a pod with this id (HTTP 404)" if "HTTP 404" in r.stdout + r.stderr else None
    return "RunPod lists it as TERMINATED" if json.loads(r.stdout).get("desiredStatus") == "TERMINATED" else None


def keep(a) -> None:
    """Runs detached until the pod is released or gone; its command line names the pod (the server's watchdog looks
    for that). Every 5 minutes it logs the pod's status and fetches the outputs, so they survive the pod."""
    st = state(a)
    if (a.pod or st["id"]) != st["id"]:
        sys.exit(f"--pod {a.pod} is not this run's pod {st['id']}")
    keep_log = a.run / "state" / f"{a.name}.keep.log"
    while not released_path(a).exists():
        gone = pod_gone(a, st)
        if gone:
            released_path(a).write_text(f"{now()} gone: {gone}")
            if terminate_sent_path(a).exists():  # `down` terminated it and could not see RunPod's list without it
                log(a.run, f"pod {st['id']} ({a.name}) is gone: {gone}. `down` sent its terminate "
                           f"({terminate_sent_path(a).read_text()}); this confirms the release. keep ends")
                return
            log(a.run, f"pod {st['id']} ({a.name}) is gone: {gone}. It was not terminated by `down`: its kill timer "
                       f"fired, or it was terminated elsewhere. keep ends. What was fetched is in {pod_dir(a)}; "
                       f"`--name <new name> push --restore-from {a.name}` puts it on a new pod")
            return
        r = ssh(a, st, f"ls {ROOT}/markers 2>/dev/null | tr '\\n' ' '; nvidia-smi --query-gpu=utilization.gpu "
                       "--format=csv,noheader | tr '\\n' ' '", check=False, capture=True)
        with open(keep_log, "a") as f:
            f.write(f"{now()} pod {st['id']}: markers / GPU use: {r.stdout.strip()} {r.stderr.strip()[-200:]}\n")
        try:
            fetch(a)
        except subprocess.CalledProcessError as e:
            with open(keep_log, "a") as f:
                f.write(f"{now()} fetch failed: {e}\n")
        time.sleep(KEEP_SECONDS)


def load_items(path: Path) -> list[dict]:
    items = json.loads(path.read_text())
    if not isinstance(items, list) or not items:
        sys.exit(f"{path}: not a list of items")
    return items


def check_set_and_items(set_name: str, items: Path) -> None:
    if not SET_RE.fullmatch(set_name):
        sys.exit(f"--set {set_name!r}: a set is named <task>_<set>, for example paper_audit_dense")
    if items.name != f"{set_name}_items.json":
        sys.exit(f"--items {items.name}: the items file of set {set_name} is named {set_name}_items.json")


def sampled_by(items: Path) -> dict:
    """{policy: the sampler path of the checkpoint that sampled its transcripts, or "base"}, from the items' summary
    file (<S>_items.summary.json, written by items.py beside the items)."""
    summary = items.with_suffix(".summary.json")
    if not summary.exists():
        sys.exit(f"{summary} is missing: it says which weights sampled each policy's transcripts")
    weights = json.loads(summary.read_text()).get("weights")
    if not isinstance(weights, dict):
        sys.exit(f"{summary} has no \"weights\" ({{policy: sampler path or \"base\"}})")
    return weights


def check_adapters(items: Path, policies: list[str], adapters: dict) -> dict:
    """Every policy's adapter must be the checkpoint that sampled the policy's transcripts. The policy named base is
    captured without an adapter, so its transcripts must come from the base weights, and no other policy's may.
    Stops otherwise. -> {policy: (sampler path, adapter fingerprint)} of the trained policies."""
    weights, pairs = sampled_by(items), {}
    extra = sorted(set(adapters) - set(policies) | set(adapters) & {"base"})
    if extra:
        sys.exit(f"--adapter {extra[0]}: the items' trained policies are {[p for p in policies if p != 'base']}, "
                 f"and base is captured without an adapter")
    for p in policies:
        if p not in weights:
            sys.exit(f"the items' summary names no weights for policy {p}")
        if (p == "base") != (weights[p] == "base"):
            sys.exit(f"policy {p}: its transcripts were sampled by {weights[p]}. The pod captures the policy named "
                     f"base, and only that one, without an adapter: base must be the base weights' transcripts, and "
                     f"every other policy needs trained weights")
        if p == "base":
            continue
        if p not in adapters:
            sys.exit(f"policy {p} has no --adapter {p}=<PEFT adapter dir>")
        export = adapters[p] / "export_summary.json"
        if not (adapters[p] / "adapter_config.json").exists() or not export.exists():
            sys.exit(f"--adapter {p}={adapters[p]}: need a PEFT adapter folder written by export.py "
                     f"(adapter_config.json, export_summary.json)")
        exported_from = json.loads(export.read_text()).get("sampler_path")
        if not exported_from:
            sys.exit(f"{export} has no sampler_path")
        if exported_from != weights[p]:
            sys.exit(f"policy {p}: the adapter {adapters[p]} was exported from {exported_from}, but the policy's "
                     f"transcripts were sampled by {weights[p]}")
        try:
            pairs[p] = (exported_from, adapter_fingerprint(adapters[p]))
        except ValueError as e:
            sys.exit(f"--adapter {p}: {e}")
    return pairs


def push(a) -> None:
    st = state(a)
    items, adapters, pairs = None, dict(a.adapter), {}
    if a.set:
        if not a.items:
            sys.exit("push --set needs --items")
        check_set_and_items(a.set, a.items)
        items = load_items(a.items)
        policies = list(dict.fromkeys(x["policy"] for x in items))
        for p in policies:  # the check the pod's capture makes, before anything is copied
            if not NAME_RE.fullmatch(p):
                sys.exit(f"policy {p!r}: only letters, digits, '.', '_' and '-'")
            check_items([x for x in items if x["policy"] == p], p)
        pairs = check_adapters(a.items, policies, adapters)
    elif a.items or adapters:
        sys.exit("--items and --adapter need --set: an adapter is checked against the set's items summary")
    restore = None
    if a.restore_from:
        restore = a.run / "results" / "pod" / a.restore_from / "out"
        if a.restore_from == a.name or not restore.is_dir():
            sys.exit(f"--restore-from {a.restore_from}: need another pod's fetched outputs ({restore})")
        check_fetched_captures(restore)
    ssh(a, st, f"mkdir -p {ROOT}/code {ROOT}/in/items {ROOT}/in/adapters {ROOT}/out {ROOT}/markers {ROOT}/logs")
    rsync(a, st, str(HERE / "pod") + "/", remote(st, f"{ROOT}/code/"),
          extra=["--exclude", "__pycache__", "--exclude", ".*"])
    if items is not None:
        # The set's push record: removed first and written when every copy is done, so a push that was cut off
        # leaves none, and the pod's commands refuse the set. It names what the checks above passed.
        pushed = f"{ROOT}/in/items/{a.set}.pushed.json"
        record = dict(set=a.set, items_sha256=file_sha256(a.items), adapters={p: sha for p, (_, sha) in pairs.items()})
        ssh(a, st, f"rm -f {pushed}")
        rsync(a, st, str(a.items), remote(st, f"{ROOT}/in/items/{a.set}_items.json"))
        for policy in pairs:  # --delete: the folder on the pod holds this adapter's files and no older ones
            rsync(a, st, str(adapters[policy]) + "/", remote(st, f"{ROOT}/in/adapters/{policy}/"),
                  extra=["--delete"])
        ssh(a, st, f"printf %s {shlex.quote(json.dumps(record))} > {pushed}")
    if restore:
        # Never over a file the new pod already has: its own shard files may be longer by now.
        rsync(a, st, str(restore) + "/", remote(st, f"{ROOT}/out/"),
              extra=["--ignore-existing", "--exclude", "/setup", "--exclude", "/selftest"])
    print(ssh(a, st, f"ls -la {ROOT}/code {ROOT}/in/items {ROOT}/in/adapters {ROOT}/out", capture=True).stdout)
    log(a.run, f"pushed to pod {st['id']}: code" + (f", items of set {a.set} ({a.items})" if a.set else "")
        + "".join(f", adapter {p} ({adapters[p]}, exported from {path}, the checkpoint that sampled the policy's "
                  f"transcripts; sha256 {sha})" for p, (path, sha) in pairs.items())
        + (f", the outputs fetched from pod {a.restore_from} ({restore})" if restore else ""))


IN_FOLDER = re.compile(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*")
POD_FILE = re.compile(r"(/[A-Za-z0-9._-]+)+")


def put(a) -> None:
    """Local files and folders -> <ROOT>/in/<to>/ on the pod, each under its own name: inputs that are no set's
    items or adapters. A file that is there is replaced; nothing is removed."""
    st = state(a)
    if not IN_FOLDER.fullmatch(a.to) or ".." in a.to.split("/"):
        sys.exit(f"put --to {a.to!r}: a folder under in/, of letters, digits, '.', '_', '-' and '/'")
    missing = [str(p) for p in a.paths if not p.exists()]
    if missing:
        sys.exit(f"put: no such file or folder: {', '.join(missing)}")
    ssh(a, st, f"mkdir -p {ROOT}/in/{a.to}")
    for p in a.paths:
        rsync(a, st, str(p), remote(st, f"{ROOT}/in/{a.to}/"))
    log(a.run, f"put on pod {st['id']} under in/{a.to}: {', '.join(str(p) for p in a.paths)}")


def pipe_script(pod_file: str) -> str:
    """The command on the pod that writes its standard input to pod_file with mode 600: a file of that name that
    is there is removed first, since writing into it would keep its mode."""
    folder = pod_file.rsplit("/", 1)[0] or "/"
    return f"umask 077; mkdir -p {folder} && rm -f {pod_file} && cat > {pod_file} && chmod 600 {pod_file}"


def pipe(a) -> None:
    """This command's standard input -> a file on the pod, made so that only root can read it (a file of that name
    that is there is removed first, so that it does not keep another mode). The content is passed through ssh and
    is neither printed nor logged."""
    st = state(a)
    if not POD_FILE.fullmatch(a.pod_file) or ".." in a.pod_file.split("/"):
        sys.exit(f"pipe {a.pod_file!r}: the full path of a file on the pod, of letters, digits, '.', '_' and '-'")
    r = ssh(a, st, pipe_script(a.pod_file), check=False)
    if r.returncode != 0:
        sys.exit(f"pipe: writing {a.pod_file} on the pod failed (ssh exit {r.returncode})")
    log(a.run, f"piped standard input to {a.pod_file} on pod {st['id']} (the content is not logged)")


def check_fetched_captures(out: Path) -> None:
    """Before fetched outputs go back onto a pod: every activations file must be the one its capture record was
    written with. A record whose file was never fetched is let through: the pod captures that policy again."""
    for record in sorted((out / "acts").glob("*.capture.json")):
        acts = record.with_name(record.name.removesuffix(".capture.json") + ".pt")
        if not acts.exists():
            print(f"{record.name}: its activations file was not fetched; the pod will capture again")
            continue
        problem = acts_problem(acts, json.loads(record.read_text()))
        if problem:
            sys.exit(f"{acts} and {record.name} do not belong together: {problem}. A fetch that was interrupted "
                     f"between the two files leaves such a pair. Nothing was copied. Fetch again if the pod still "
                     f"exists; otherwise move both files, and the set's rows/, reads/ and olens_reads/ entries "
                     f"that were made from them, out of {out}")


def job_script(name: str, command: str, hf_home: str) -> str:
    """The command line that starts a detached job on the pod. The job's output goes to logs/<name>.log; when it
    ends, markers/<name>.done or markers/<name>.failed is written. A job whose name is still running is refused
    (exit 3): two copies would write the same files. The markers of an earlier job of that name are removed before
    this returns, so that a `wait` right after it does not see them."""
    m = f"markers/{name}"
    inner = (f"echo $$ > {m}.pid; "
             f"if ( export HF_HOME={shlex.quote(hf_home)}; {command} ) >> logs/{name}.log 2>&1; "
             f"then date -u > {m}.done; else date -u > {m}.failed; fi; rm -f {m}.pid")
    # setsid and redirected file descriptors: nothing of the job holds the ssh session open, so this returns at once
    return (f"mkdir -p {ROOT}/markers {ROOT}/logs && cd {ROOT} || exit 1; "
            f"if [ -f {m}.pid ] && kill -0 \"$(cat {m}.pid)\" 2>/dev/null; then "
            f"echo 'job {name} is still running' >&2; exit 3; fi; "
            f"rm -f {m}.done {m}.failed {m}.pid; "
            f"setsid nohup bash -c {shlex.quote(inner)} > /dev/null 2>&1 < /dev/null &")


def job(a) -> None:
    st = state(a)
    if not NAME_RE.fullmatch(a.job_name) or not a.command:
        sys.exit("job needs a name of letters, digits, '.', '_', '-' and, after --, the command")
    command = " ".join(a.command)
    r = ssh(a, st, job_script(a.job_name, command, st["hf_home"]), check=False)
    if r.returncode != 0:
        sys.exit(f"pod job {a.job_name} was not started (ssh exit {r.returncode})")
    log(a.run, f"pod job {a.job_name} started on {st['id']}: {command}")


def states_script(names: list[str]) -> str:
    """Prints "<job> failed|done|running|unknown" per job, from the markers the job wrapper writes."""
    return (f"cd {ROOT}/markers 2>/dev/null || exit 0; for n in {' '.join(names)}; do "
            f"if [ -e $n.failed ]; then echo $n failed; elif [ -e $n.done ]; then echo $n done; "
            f"elif [ -e $n.pid ]; then echo $n running; else echo $n unknown; fi; done")


def wait(a) -> None:
    """Until every named job has ended. Exit 0 when all are done, 1 when one failed or was never started, 2 at the
    time limit, 3 when the pod did not answer five times in a row (the jobs then go on or not: look at the pod)."""
    st = state(a)
    if not all(NAME_RE.fullmatch(n) for n in a.jobs):
        sys.exit("wait: job names have only letters, digits, '.', '_', '-'")
    limit = time.time() + 3600 * a.timeout
    silent = unknown = 0
    while True:
        r = ssh(a, st, states_script(a.jobs), check=False, capture=True)
        if r.returncode != 0:
            silent += 1
            if silent == 5:
                print(f"wait: the pod did not answer five times in a row: {r.stderr.strip()[-200:]}", file=sys.stderr)
                sys.exit(3)
        else:
            silent = 0
            found = dict(line.split() for line in r.stdout.splitlines() if len(line.split()) == 2)
            states = {n: found.get(n, "unknown") for n in a.jobs}
            failed = [n for n, s in states.items() if s == "failed"]
            if failed:
                for n in failed:
                    tail = ssh(a, st, f"tail -n 20 {ROOT}/logs/{n}.log", check=False, capture=True).stdout
                    print(f"== job {n} failed; the end of logs/{n}.log:\n{tail}")
                sys.exit(1)
            if all(s == "done" for s in states.values()):
                print(f"done: {', '.join(a.jobs)}")
                return
            # A job that `job` just started writes its pid file a moment later: one "unknown" is not an error.
            unknown = unknown + 1 if "unknown" in states.values() else 0
            if unknown == 2:
                print(f"wait: no such job on the pod: {[n for n, s in states.items() if s == 'unknown']}",
                      file=sys.stderr)
                sys.exit(1)
        if time.time() > limit:
            print(f"wait: not ended after {a.timeout} h: {a.jobs}", file=sys.stderr)
            sys.exit(2)
        time.sleep(a.poll)


def status(a) -> None:
    st = state(a)
    print(ssh(a, st, f"ls -la {ROOT}/markers; for f in {ROOT}/logs/*.log; do echo == $f; tail -n 3 $f; done; "
                     "nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; "
                     "cat /root/kill_timer.deadline 2>/dev/null; date +%s", check=False, capture=True).stdout)


TIMER_SCRIPT = ("echo deadline=$(cat /root/kill_timer.deadline 2>/dev/null); echo now=$(date +%s); "
                # [k]: the pattern must not match the shell that runs this line
                "echo process=$(pgrep -f '[k]ill_timer.sh fire' | head -n 1)")


def timer_problem(answer: str, at_most_hours: float | None) -> tuple[str | None, dict]:
    """Why the pod's kill timer does not hold (None when it does), from the answer to TIMER_SCRIPT, and what was
    read. It holds when /root/kill_timer.deadline has a time in the future (at most at_most_hours away, when
    given) by the pod's own clock and the timer's process (kill_timer.sh fire) runs."""
    seen = dict(line.split("=", 1) for line in answer.splitlines() if "=" in line)
    deadline, at, process = (seen.get(k, "").strip() for k in ("deadline", "now", "process"))
    if not deadline.isdigit() or not at.isdigit():
        return f"no deadline in /root/kill_timer.deadline (read {deadline!r}; the pod's clock {at!r})", seen
    hours = (int(deadline) - int(at)) / 3600
    seen["hours_left"] = round(hours, 3)
    if hours <= 0:
        return f"the deadline {deadline} is not in the future (the pod's clock: {at})", seen
    if at_most_hours is not None and hours > at_most_hours:
        return f"the deadline is {hours:.2f} h away, more than the {at_most_hours} h asked for", seen
    if not process.isdigit():
        return "no process `kill_timer.sh fire` runs, so nothing acts at the deadline", seen
    return None, seen


def timer(a) -> None:
    st = state(a)
    r = ssh(a, st, TIMER_SCRIPT, check=False, capture=True)
    if r.returncode != 0:
        log(a.run, f"pod {st['id']} kill timer: the pod did not answer (ssh exit {r.returncode})")
        sys.exit(1)
    problem, seen = timer_problem(r.stdout, a.at_most)
    if problem:
        log(a.run, f"STOP: pod {st['id']} kill timer does not hold: {problem}. The pod bills until `down`")
        sys.exit(1)
    log(a.run, f"pod {st['id']} kill timer holds: deadline {seen['deadline']} (Unix seconds), {seen['hours_left']} h "
               f"from now, process {seen['process'].strip()}")


def pod_dir(a) -> Path:
    """Where this pod's files are fetched to: a folder of its own, so that two pods of a run (a second one after
    the first died, say) never write over each other's files."""
    return a.run / "results" / "pod" / a.name


def set_aside_superseded(a, st: dict, out: Path) -> None:
    """Before a fetch: a set whose row manifest or whose capture record on the pod is not the fetched one (or is
    gone there) was made again on the pod, after its old outputs were removed. Everything fetched of that set
    before (the activations with their capture records, the row manifest, both tools' reads) is moved to
    <pod folder>/superseded/<time>/ first. So old files are never mixed with the new run's, and a fetch that is
    interrupted afterwards cannot leave a new capture record beside old activations. Nothing is deleted."""
    marks = sorted(p for p in out.glob("rows/*.json")) + sorted(out.glob("acts/*.capture.json"))
    if not marks:
        return
    r = ssh(a, st, f"cd {ROOT}/out 2>/dev/null && sha256sum -- rows/*.json acts/*.capture.json 2>/dev/null; true",
            check=False, capture=True)
    if r.returncode != 0:  # the pod did not answer: move nothing
        raise subprocess.CalledProcessError(r.returncode, "ssh (the pod's row manifests and capture records)")
    on_pod = {line.split()[1]: line.split()[0] for line in r.stdout.splitlines() if len(line.split()) == 2}
    changed = {}  # set -> the files that differ
    for mark in marks:
        if on_pod.get(f"{mark.parent.name}/{mark.name}") != hashlib.sha256(mark.read_bytes()).hexdigest():
            set_name = mark.stem if mark.parent.name == "rows" else mark.name.split("__", 1)[0]
            changed.setdefault(set_name, []).append(f"{mark.parent.name}/{mark.name}")
    aside = out.parent / "superseded" / datetime.now().strftime("%Y%m%dT%H%M%S")
    for set_name, files in sorted(changed.items()):
        parts = [Path("rows") / f"{set_name}.json", Path("reads") / set_name, Path("olens_reads") / set_name]
        parts += [p.relative_to(out) for p in sorted(out.glob(f"acts/{set_name}__*"))]
        for part in parts:
            if (out / part).exists():
                (aside / part).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(out / part, aside / part)
        log(a.run, f"fetch from pod {st['id']}: set {set_name} was made again on the pod ({', '.join(files)} "
                   f"differ from the fetched ones or are gone there); what was fetched of the set before "
                   f"(activations, capture records, row manifest, reads) was moved to {aside}")


def fetch(a) -> None:
    st = state(a)
    dst = pod_dir(a)
    (dst / "out").mkdir(parents=True, exist_ok=True)
    set_aside_superseded(a, st, dst / "out")
    for folder in ("out", "logs", "markers"):
        rsync(a, st, remote(st, f"{ROOT}/{folder}/"), str(dst / folder) + "/", extra=["--exclude", "*.tmp"])
    if a.cmd == "fetch":
        print(subprocess.run(["ls", "-la", str(dst), str(dst / "out")], capture_output=True, text=True).stdout)


def merge_reads(items: list[dict], shard_dir: Path, out: Path, manifest: dict, order: list,
                captured: set, tool: str, set_name: str) -> tuple[int, int, list]:
    """The shard files of one tool + the items -> one reads file, as Adam's `fetch` writes it: per row key, policy,
    the item's metadata fields, position (the token index), region, template, then the tool's fields. A partial run
    merges too. `manifest` is the set's row manifest and `order` its row order, rebuilt from the items: only shard
    files 0..n_shards-1 are read, each must have been written under this manifest by this tool for this set (its
    run records name all three and the shard; both tools read the same rows under the same manifest, so only the
    tool's name tells their files apart), and each row must belong to its shard. `captured` has the policies whose
    capture record fits the items.
    -> (rows written, rows of the whole set, notes)."""
    by_key = {x["key"]: x for x in items}
    if len(by_key) != len(items):
        raise ValueError("the items have repeated keys")
    template = {key: set(x["template"]) for key, x in by_key.items()}
    meta = {key: {k: v for k, v in x.items() if k not in ITEM_STRUCTURE} for key, x in by_key.items()}
    sha, n_shards = manifest_sha256(manifest), manifest["n_shards"]
    seen, notes = set(), []
    tmp = out.with_name(out.name + ".tmp")
    try:
        with tmp.open("w") as f:
            for k, path in shard_files(shard_dir):
                if k >= n_shards:
                    notes.append(f"{path.name} was left out: the set has {n_shards} shards")
                    continue
                data = path.read_bytes()
                runs = path.with_suffix(".runs.jsonl")
                records = [json.loads(line) for line in runs.read_text().splitlines()] if runs.exists() else []
                if (data and not records) or any(r.get("manifest_sha256") != sha for r in records):
                    raise ValueError(f"{path} was not written under the fetched row manifest: its rows are reads of "
                                     f"other inputs, perhaps left from an earlier run. {REMOVE_FIRST}")
                for r in records:
                    if (r.get("tool"), r.get("set"), r.get("shard")) != (tool, set_name, k):
                        raise ValueError(f"{path} was written by the tool {r.get('tool')!r} for set {r.get('set')!r}, "
                                         f"shard {r.get('shard')}: this merge reads shard {k} of {tool} for set "
                                         f"{set_name}. The file is in another tool's, set's or shard's place.")
                if data and not data.endswith(b"\n"):  # a file fetched or killed in the middle of a line
                    data = data[:data.rfind(b"\n") + 1]
                    notes.append(f"{path.name}: a cut-off last line was left out")
                own = set(map(tuple, shard_rows(order, k, n_shards)))
                for n, line in enumerate(data.decode().splitlines(), 1):
                    r = json.loads(line)
                    key, j = r.pop("key"), r.pop("pos_index")
                    if key not in by_key:
                        raise ValueError(f"{path} line {n}: key {key!r} is not in the items")
                    x = by_key[key]
                    if x["policy"] not in captured:
                        raise ValueError(f"{path} line {n}: a read of policy {x['policy']!r}, which has no fetched "
                                         f"capture record to check the items against")
                    if (key, j) not in own:
                        raise ValueError(f"{path} line {n}: row ({key!r}, {j}) is not a row of shard {k}")
                    if (key, j) in seen:
                        raise ValueError(f"{path} line {n}: row ({key!r}, {j}) is in the shard files twice")
                    seen.add((key, j))
                    pos = x["positions"][j]
                    where = dict(position=pos, region="prompt" if pos < x["n_prompt"] else "response",
                                 template=pos in template[key])
                    clash = (set(meta[key]) & (set(where) | set(r))) | (set(r) & {"key", "policy", *where})
                    if clash:
                        raise ValueError(f"{path} line {n}: the fields {sorted(clash)} are both item metadata and row "
                                         f"fields")
                    f.write(json.dumps(dict(key=key, policy=x["policy"], **meta[key], **where, **r)) + "\n")
    except BaseException:
        tmp.unlink()
        raise
    os.replace(tmp, out)
    return len(seen), sum(len(x["positions"]) for x in items), notes


def shard_files(shard_dir: Path) -> list[tuple[int, Path]]:
    """(k, shard_<k>.jsonl) in the order of k (not the .runs.jsonl files beside them)."""
    return sorted((int(m.group(1)), p) for p in shard_dir.iterdir()
                  if (m := re.fullmatch(r"shard_(\d+)\.jsonl", p.name)))


def check_captures(items: list[dict], weights: dict, src: Path, set_name: str) -> tuple[dict, list[str]]:
    """The fetched capture records against the items file and its summary: the reads are merged with these items'
    positions, so they must be reads of these items, captured with the weights that sampled each policy's
    transcripts. Stops on a difference. -> ({policy: its capture record}, the policies without a record)."""
    records, missing = {}, []
    for policy in dict.fromkeys(x["policy"] for x in items):
        path = src / "acts" / f"{set_name}__{policy}.capture.json"
        if not path.exists():
            missing.append(policy)
            continue
        record = json.loads(path.read_text())
        changed = input_changes(record.get("inputs"), items_fingerprint([x for x in items if x["policy"] == policy]))
        if changed:
            sys.exit(f"set {set_name}, policy {policy}: the fetched activations and reads were made from other inputs "
                     f"than this merge was given ({path}): {'; '.join(changed)}. Merge with the items file that was "
                     f"pushed for them. {REMOVE_FIRST}")
        export = (record.get("adapter") or {}).get("export_summary") or {}
        used = "base" if record["inputs"]["adapter_sha256"] == "none" else export.get("sampler_path")
        if used != weights.get(policy):
            sys.exit(f"set {set_name}, policy {policy}: the activations were captured with "
                     f"{used or 'an adapter that has no export_summary.json'}, but the items' summary says the "
                     f"policy's transcripts were sampled by {weights.get(policy)} ({path})")
        records[policy] = record
    return records, missing


def write_whole(path: Path, text: str) -> None:
    """Write a file that later merges parse, so that a kill in the middle leaves the old file or the new one,
    never a cut one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def check_out_folder(out_dir: Path, set_name: str, items: list[dict], left: list[str]) -> dict[str, str]:
    """The folder a merge writes into must not hold another build of the set: the set's capture records there
    (<set>_capture.json, from an earlier merge) tie the items to both tools' reads files, and this merge replaces
    them. Stops when they are of other items than these (other policies, keys, token ids or positions). A reads file
    that this merge leaves in place (`left`) must be the folder's own: with capture records beside it, and named
    with its sha256 by the receipt of the merge that wrote it (<set>_merge.json), which also names those capture
    records. -> {name: sha256} of the reads files left in place."""
    path, receipt_path = out_dir / f"{set_name}_capture.json", out_dir / f"{set_name}_merge.json"
    apart = f"Merge into another folder (--out), or remove the set's files ({set_name}_*) from {out_dir} first."
    there = [name for name in left if (out_dir / name).exists()]
    if not path.exists():
        for name in there:
            sys.exit(f"set {set_name}: {name} there has no {path.name} beside it ({out_dir}), so nothing says "
                     f"that its reads are of these items, and this merge does not write that file. {apart}")
        return {}
    both = f"Merge both tools in one call (it writes every reads file of the set and the receipt), or: {apart}"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    kept = {}
    for name in there:
        if receipt is None or name not in receipt["reads"]:
            sys.exit(f"set {set_name}: {name} there is named by no {receipt_path.name} ({out_dir}), so nothing "
                     f"says that a merge of this folder wrote it, and this merge does not write that file. {both}")
        kept[name] = file_sha256(out_dir / name)
        if kept[name] != receipt["reads"][name]:
            sys.exit(f"set {set_name}: {name} there is not the file that the folder's merge wrote "
                     f"({receipt_path.name} names another sha256), and this merge does not write that file. {both}")
    if there and receipt["capture_sha256"] != file_sha256(path):
        sys.exit(f"set {set_name}: {path.name} there is not the file that the folder's merge wrote "
                 f"({receipt_path.name} names another sha256). {both}")
    then = {r["policy"]: r for r in json.loads(path.read_text())}
    now = list(dict.fromkeys(x["policy"] for x in items))
    what = f"set {set_name}: {path.name} there is of another build of set {set_name}"
    if sorted(then) != sorted(now):
        sys.exit(f"{what}: its policies are {', '.join(sorted(then))}, the items' are {', '.join(sorted(now))} "
                 f"({path}). {apart}")
    for policy in now:
        changed = input_changes(then[policy].get("inputs"),
                                items_fingerprint([x for x in items if x["policy"] == policy]))
        if changed:
            sys.exit(f"{what}: policy {policy}: {'; '.join(changed)} ({path}). The reads files beside it are that "
                     f"build's. {apart}")
    return kept


def merge(a) -> None:
    check_set_and_items(a.set, a.items)
    items = load_items(a.items)
    src, out_dir = a.pod_dir or pod_dir(a) / "out", a.out or a.run / "results"
    tools = {"nla": ("reads", f"{a.set}_reads.jsonl"), "olens": ("olens_reads", f"{a.set}_olens_reads.jsonl")}
    wanted = list(tools) if a.tool == "all" else [a.tool]
    present = [t for t in wanted if (src / tools[t][0] / a.set).is_dir()]
    if not present:
        sys.exit(f"no shard files of set {a.set} for {' or '.join(wanted)} under {src}: fetch first")
    records, no_record = check_captures(items, sampled_by(a.items), src, a.set)
    manifest_path = src / "rows" / f"{a.set}.json"
    if not manifest_path.exists():
        sys.exit(f"{manifest_path} is missing: fetch first")
    manifest = json.loads(manifest_path.read_text())
    for policy, record in records.items():
        # The tools checked on the pod that the activations file they read is the record's (its sha256), and the
        # manifest keeps that sha256: so reads, manifest and record name one file, whether or not it was fetched.
        read_from = (manifest.get("captures") or {}).get(policy)
        if policy in manifest["policies"] and read_from != capture_fingerprint(record):
            sys.exit(f"set {a.set}, policy {policy}: the fetched reads were made from another capture than the "
                     f"fetched capture record describes ({manifest_path}): "
                     f"{'; '.join(input_changes(read_from, capture_fingerprint(record)))}. {REMOVE_FIRST}")
    order = shuffled(all_rows([{x["key"]: len(x["positions"]) for x in items if x["policy"] == p}
                               for p in manifest["policies"]]))
    if digest(order) != manifest["order_sha256"]:
        sys.exit(f"set {a.set}: the rows of the fetched manifest ({manifest_path}, policies {manifest['policies']}, "
                 f"{manifest['n_rows']} rows) are not the rows of these items for those policies ({len(order)} "
                 f"rows). Merge with the items file that was pushed for them.")
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = [f"no capture record for policy {p}" for p in no_record]
    with open(out_dir / f"{a.set}_merge.lock", "a") as lock:
        # one merge of a set at a time: a second one that checked the folder before this one wrote into it could
        # leave its reads beside this one's capture records (the files of a set are all named <set>_*)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another merge of set {a.set} is writing into {out_dir}: wait for it, then merge again")
        sha = check_out_folder(out_dir, a.set, items, [name for tool, (_, name) in tools.items()
                                                       if tool not in present])
        for tool in wanted:
            folder, name = tools[tool]
            if tool not in present:
                old = " (the file there is from an earlier merge)" if (out_dir / name).exists() else ""
                problems.append(f"{tool}: no shard files, {src / folder / a.set} is missing; {name} was not "
                                f"written{old}")
                continue
            n, total, notes = merge_reads(items, src / folder / a.set, out_dir / name, manifest, order, set(records),
                                          tool, a.set)
            sha[name] = file_sha256(out_dir / name)
            for note in notes:
                print(note)
            print(f"{out_dir / name}: {n}/{total} reads ({100 * n / total:.0f}%)")
            if n != total:
                problems.append(f"{tool}: {total - n} of {total} reads are missing")
        if not no_record:
            path = out_dir / f"{a.set}_capture.json"
            write_whole(path, json.dumps(list(records.values())))
            print(f"{path}: {len(records)} policies")
            # the receipt: which reads files stand beside these capture records (stage 2 with requests reads it)
            receipt = dict(set=a.set, reads={name: sha[name] for _, name in tools.values() if name in sha},
                           capture_sha256=file_sha256(path))
            write_whole(out_dir / f"{a.set}_merge.json", json.dumps(receipt, indent=1))
    for problem in problems:
        print(f"incomplete: {problem}")
    if problems and a.require_complete:
        sys.exit("--require-complete: " + "; ".join(problems))


def released_path(a) -> Path:
    """The marker of a pod that RunPod no longer has: written by `down` once RunPod's list is read and does not
    hold the pod, and by `keep` when RunPod's status says the pod is gone. Never written on a terminate alone."""
    return a.run / "state" / f"{a.name}.released"


def terminate_sent_path(a) -> Path:
    """The marker of a terminate that podctl accepted; the release is not verified until released_path exists."""
    return a.run / "state" / f"{a.name}.terminate_sent"


def down(a) -> None:
    """Fetches, terminates the state file's pod and checks RunPod's list. The pod counts as released only when the
    list was read and does not hold it. When the list cannot be read, or still holds the pod, `down` exits 1 with
    a WARNING in the run log and can be run again: it then sends no second terminate and fetches nothing (the pod
    was told to stop), and checks the list."""
    st = state(a)
    if released_path(a).exists():
        sys.exit(f"pod {st['id']} was released already ({released_path(a)}: {released_path(a).read_text()})")
    if terminate_sent_path(a).exists():
        print(f"the terminate of pod {st['id']} was sent before ({terminate_sent_path(a).read_text()}): no fetch and "
              f"no second terminate; checking RunPod's list", flush=True)
    else:
        if not a.skip_fetch:
            try:
                fetch(a)
            except subprocess.CalledProcessError as e:
                sys.exit(f"the last fetch failed ({e}); nothing was terminated. --skip-fetch terminates without it.")
        subprocess.run(podctl(a.run) + ["terminate", st["id"], "--prefix", PREFIX], check=True)
        terminate_sent_path(a).write_text(now())
        log(a.run, f"pod {st['id']} ({a.name}) terminated (podctl terminate)")
    r = subprocess.run(podctl(a.run) + ["list", "--prefix", PREFIX], text=True, capture_output=True)
    print(r.stdout)
    if r.returncode != 0:
        log(a.run, f"WARNING: RunPod's list could not be read after the terminate of pod {st['id']} ({a.name}) "
                   f"(podctl list exit {r.returncode}: {r.stderr.strip()[-200:]}): the pod is not verified gone and "
                   f"may still bill. Run `down` again: it checks the list and sends no second terminate")
        sys.exit(1)
    if any(line.split()[:1] == [st["id"]] for line in r.stdout.splitlines()):
        log(a.run, f"WARNING: pod {st['id']} ({a.name}) is still in RunPod's list after the terminate: it may still "
                   f"bill. Run `down` again: it checks the list and sends no second terminate")
        sys.exit(1)
    released_path(a).write_text(now())
    log(a.run, f"pod {st['id']} is no longer in RunPod's list")


def adapter_arg(text: str) -> tuple[str, Path]:
    policy, sep, folder = text.partition("=")
    if not sep or not policy or not folder:
        raise argparse.ArgumentTypeError(f"{text!r}: write <policy>=<PEFT adapter dir>")
    return policy, Path(folder).resolve()


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=lambda p: Path(p).resolve(), help="the run folder")
    ap.add_argument("--name", default=f"{PREFIX}readouts", help=f"the pod's name; must start with {PREFIX}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("up")
    u.add_argument("--gpu", default="NVIDIA H200", help="RunPod GPU type ids, '|'-separated in priority order; the "
                   "nla and olens commands need more than 80 GB per GPU (pod/README.md)")
    u.add_argument("--gpus", type=int, required=True, help="number of GPUs")
    u.add_argument("--assume-cost", type=float, required=True, help="USD per hour the pod will bill (podctl's guard)")
    u.add_argument("--kill-after", type=float, required=True,
                   help="hours after which the pod deletes itself, whatever runs on it (pod/README.md says how to "
                        "choose it and how to move the deadline)")
    u.add_argument("--no-kill-timer", action="store_true",
                   help="go on when the pod has no kill-timer deadline (an image without one); without this flag "
                        "`up` then stops, since such a pod bills until `down`")
    u.add_argument("--min-driver", type=int, default=MIN_DRIVER,
                   help=f"the NVIDIA driver's major version the pod must have at least (default {MIN_DRIVER}, for the "
                        "NLA environment; 595 for the GLM lens's)")
    u.add_argument("--container-disk", type=int, default=320, help="GB; holds the environments and the models")
    u.add_argument("--volume", type=int, default=100, help="GB at /workspace; holds the inputs and outputs")
    u.add_argument("--hf-home", default="/root/hf", help="where the pod keeps the models (on the container disk)")
    k = sub.add_parser("keep")
    k.add_argument("--pod", default="", help="the pod's id, only so that the command line names it")
    p = sub.add_parser("push")
    p.add_argument("--set", default="", help="<task>_<set>; with --items and one --adapter per trained policy")
    p.add_argument("--items", type=lambda x: Path(x).resolve(), default=None, help="<set>_items.json")
    p.add_argument("--adapter", type=adapter_arg, action="append", default=[], metavar="POLICY=DIR")
    p.add_argument("--restore-from", default="", metavar="POD_NAME",
                   help="also copy the outputs fetched from this earlier pod of the run to the pod, where it has "
                        "no file of that name: captures are then reused and shard files go on where they end")
    pt = sub.add_parser("put")
    pt.add_argument("--to", required=True, metavar="FOLDER", help="the folder under /workspace/in/ on the pod")
    pt.add_argument("paths", nargs="+", type=lambda x: Path(x).resolve(), help="local files and folders")
    pp = sub.add_parser("pipe")
    pp.add_argument("pod_file", help="the full path of the file on the pod that gets this command's standard input")
    j = sub.add_parser("job")
    j.add_argument("job_name")
    j.add_argument("command", nargs=argparse.REMAINDER, help="after --: a shell command line, run in /workspace")
    w = sub.add_parser("wait")
    w.add_argument("jobs", nargs="+")
    w.add_argument("--timeout", type=float, default=24, help="hours (default 24)")
    w.add_argument("--poll", type=float, default=30, help="seconds between looks at the pod (default 30)")
    sub.add_parser("status")
    t = sub.add_parser("timer")
    t.add_argument("--at-most", type=float, default=None,
                   help="hours: the deadline may be at most this far away (default: any time in the future)")
    sub.add_parser("fetch")
    m = sub.add_parser("merge")
    m.add_argument("--set", required=True)
    m.add_argument("--items", required=True, type=lambda x: Path(x).resolve())
    m.add_argument("--tool", default="all", choices=["all", "nla", "olens"],
                   help="all (the default) expects both tools' reads")
    m.add_argument("--pod-dir", type=lambda x: Path(x).resolve(), default=None,
                   help="the fetched out/ folder (default <run dir>/results/pod/<pod name>/out)")
    m.add_argument("--out", type=lambda x: Path(x).resolve(), default=None, help="default <run dir>/results")
    m.add_argument("--require-complete", action="store_true",
                   help="exit 1 unless every tool of --tool has every row and every policy has its capture record")
    d = sub.add_parser("down")
    d.add_argument("--skip-fetch", action="store_true", help="terminate without a last fetch")
    a = ap.parse_args(argv)
    if not a.name.startswith(PREFIX) or not NAME_RE.fullmatch(a.name) or a.name == PREFIX:
        ap.error(f"--name {a.name!r}: a pod name starts with {PREFIX} and has only letters, digits, '.', '_', '-'")
    if a.cmd == "job" and a.command and a.command[0] == "--":
        a.command = a.command[1:]
    return a


def main(argv=None) -> None:
    a = parse(argv)
    {"up": up, "keep": keep, "push": push, "put": put, "pipe": pipe, "job": job, "wait": wait, "status": status,
     "timer": timer, "fetch": fetch, "merge": merge, "down": down}[a.cmd](a)


if __name__ == "__main__":
    main()
