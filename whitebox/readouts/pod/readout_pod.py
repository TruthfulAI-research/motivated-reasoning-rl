"""The readout commands that run on the GPU pod: layer-42 activations of Qwen3.8-27B policies, read with the Qwen3.8
NLA and with the oracle lens. A port of Adam Karvonen's Modal code (TruthfulAI-research/motivated-reasoning-interp,
commit 70b5b7d, judged_bias/nla: modal_app.py and olens_app.py); each command's module says what is his and what is
ours.

    NLA=/root/venv-nla/bin/python; LENS=/root/venv-olens/bin/python      (setup.sh makes both; HF_HOME must be set)
    $NLA  readout_pod.py download --tool nla         # Qwen3.8-27B, the NLA release, its av_base
    $LENS readout_pod.py download --tool olens       # the lens, its AR, olens.py, Qwen3.6-27B
    $NLA  readout_pod.py capture --set S --policies base,p1,p2 --gpus all
    $NLA  readout_pod.py nla   --set S --policies base,p1,p2 --gpus all [--n-shards N] [--shards 0,1] [--batch 256]
    $LENS readout_pod.py olens --set S --policies base,p1,p2 --gpus all [--n-shards N] [--shards 0,1] [--batch 256]
    $NLA  readout_pod.py nla-selftest   --set <task>_smoke --policies base,p1
    $LENS readout_pod.py olens-selftest --set <task>_smoke --policies base,p1

A set S is named <task>_<set>, for example paper_audit_dense. The shard count defaults to Adam's for the kind of set
the name ends with (_smoke 1, _dense 16, _sparse 24); a name that ends otherwise needs --n-shards.

With --gpus ("all" or indices), capture, nla and olens start one process per GPU, each with its own
CUDA_VISIBLE_DEVICES: capture gives every policy a process of its own; nla and olens give GPU number i the shards
k with k mod (number of GPUs) = i, and a process loads its models once for all its shards. Without --gpus the command
runs in this process on the GPU it sees. Both tools must get the same --policies (same order) and --n-shards: the
set's row manifest (out/rows/<set>.json) enforces it.

Stored outputs are used again only for the inputs they were made from. A capture record holds the fingerprint of its
inputs (the policy's items, the adapter's files, the model revision); capture, both tools and the host's merge
compare it with what they are given, and stop when it differs.

Files under --root (/workspace): in/items/<set>_items.json and in/adapters/<policy>/ are the inputs;
out/acts/<set>__<policy>.pt and .capture.json; out/reads/<set>/shard_<k>.jsonl (NLA) and
out/olens_reads/<set>/shard_<k>.jsonl (lens), each with shard_<k>.runs.jsonl (settings, prompt, seed, versions) and
shard_<k>.done; out/selftest/<tool>.json; out/setup/<tool>.json; logs/. Every command can be run again: it skips
what is written.
"""

import argparse
import os
import sys
from pathlib import Path

import shards
from shards import Layout, check_name

HERE = Path(__file__).resolve()


def csv(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def command(name: str, reads: bool = False):
        p = sub.add_parser(name)
        p.add_argument("--root", default="/workspace")
        p.add_argument("--set", required=True)
        p.add_argument("--policies", required=True, type=csv, help="comma-separated, e.g. base,p1,p2")
        if reads:
            p.add_argument("--n-shards", type=int, default=None,
                           help=f"default by the end of the set's name, {shards.N_SHARDS} (Adam's counts); "
                                f"required for other names")
            p.add_argument("--shards", type=csv, default=None, help="a subset, e.g. 0,1 (default: all)")
            p.add_argument("--batch", type=int, default=256)
        return p

    d = sub.add_parser("download")
    d.add_argument("--root", default="/workspace")
    d.add_argument("--tool", required=True, choices=["nla", "olens"])
    c = command("capture")
    c.add_argument("--allow-zero-lora", action="store_true",
                   help="go on although LoRA modules of the text model have lora_B = 0")
    for p in (c, command("nla", reads=True), command("olens", reads=True)):
        p.add_argument("--gpus", default=None, help='"all" or indices such as 0,1,2: one process per GPU')
    command("nla-selftest")
    command("olens-selftest")

    a = ap.parse_args(argv)
    if a.cmd == "download":
        return a
    try:
        shards.check_set(a.set)
        if not a.policies or len(set(a.policies)) != len(a.policies):
            raise ValueError(f"--policies {a.policies}: need at least one policy, each once")
        for p in a.policies:
            check_name("policy", p)
        if a.cmd in ("nla", "olens"):
            if a.n_shards is None:
                a.n_shards = shards.default_shards(a.set)
                if a.n_shards is None:
                    raise ValueError(f"set {a.set!r} has no default shard count (its name does not end with one of "
                                     f"{list(shards.N_SHARDS)}): pass --n-shards")
            if a.n_shards < 1 or a.batch < 1:
                raise ValueError("--n-shards and --batch must be at least 1")
            a.shards = list(range(a.n_shards)) if a.shards is None else [int(k) for k in a.shards]
            if not a.shards or len(set(a.shards)) != len(a.shards) or not all(0 <= k < a.n_shards for k in a.shards):
                raise ValueError(f"--shards {a.shards}: need distinct shards in 0..{a.n_shards - 1}")
        if a.cmd == "capture" and a.gpus is None and len(a.policies) != 1:
            raise ValueError("capture loads one policy per process: pass one policy, or --gpus to start a process "
                             "per policy")
        if a.cmd.endswith("selftest"):
            if len(a.policies) < 2:
                raise ValueError("a selftest reads the stored activations of two policies: pass two")
            a.policies = a.policies[:2]  # of a longer list, the first two
    except ValueError as e:
        ap.error(str(e))
    return a


def child_jobs(a, gpus: list[str], layout: Layout) -> dict:
    """Per GPU, the (command, log file) list of a --gpus run: this script again, without --gpus."""
    base = [sys.executable, str(HERE), a.cmd, "--root", str(layout.root), "--set", a.set]
    if a.cmd == "capture":
        extra = ["--allow-zero-lora"] if a.allow_zero_lora else []
        return {g: [(base + ["--policies", p] + extra, layout.log(f"{a.set}_capture_{p}")) for p in part]
                for g, part in shards.split_over_gpus(a.policies, gpus).items()}
    common = ["--policies", ",".join(a.policies), "--n-shards", str(a.n_shards), "--batch", str(a.batch)]
    return {g: [(base + common + ["--shards", ",".join(map(str, part))], layout.log(f"{a.set}_{a.cmd}_gpu{g}"))]
            for g, part in shards.split_over_gpus(a.shards, gpus).items()}


def download(tool: str, layout: Layout) -> None:
    """The model downloads of one tool, as modal_app.download and olens_app.download do them, plus the subject model,
    each at its pinned revision. Writes the snapshot folders (their names are the revisions) to
    out/setup/<tool>.json."""
    from huggingface_hub import snapshot_download

    if tool == "nla":
        import capture
        import nla_read

        found = dict(shards.versions(nla_read.PINS), easynla=nla_read.easynla_commit())
        nla_dir, av_base_dir = nla_read.nla_dirs()
        paths = {capture.SUBJECT: capture.pinned_snapshot(capture.SUBJECT, capture.SUBJECT_REVISION),
                 nla_read.NLA_REPO: nla_dir, nla_read.AV_BASE_REPO: av_base_dir}
    else:
        import olens_read

        found = shards.versions(olens_read.PINS)
        lens = snapshot_download(olens_read.LENS_REPO, revision=olens_read.LENS_REV,
                                 allow_patterns=["olens.py", f"{olens_read.LENS_DIR}/*", "ar/*"])
        o = olens_read.olens_mod()
        paths = {olens_read.LENS_REPO: lens, o.MODEL: snapshot_download(o.MODEL, revision=o.REVISION)}
    shards.write_json(layout.setup(tool), dict(tool=tool, versions=found, snapshots=paths))
    print(paths, flush=True)


def main(argv=None) -> None:
    a = parse(argv)
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME is not set: it is the folder setup.sh downloaded the models to (podrun's job sets it)")
    # Reads never go online: a repository that changed after the download must not change the models mid-run.
    os.environ["HF_HUB_OFFLINE"] = "0" if a.cmd == "download" else "1"
    layout = Layout(a.root)
    if a.cmd == "download":
        return download(a.tool, layout)
    if getattr(a, "gpus", None) is not None:
        failures = shards.fan_out(child_jobs(a, shards.gpu_list(a.gpus), layout))
        if failures:
            sys.exit("\n".join(failures))
        return
    if a.cmd == "capture":
        import capture

        capture.capture(layout, a.set, a.policies[0], a.allow_zero_lora)
    elif a.cmd in ("nla", "olens"):
        tool = __import__(f"{a.cmd}_read")
        tool.read(layout, a.set, a.policies, a.n_shards, a.shards, a.batch)
    else:
        tool = __import__(f"{a.cmd.split('-')[0]}_read")
        tool.selftest(layout, a.set, a.policies)


if __name__ == "__main__":
    main()
