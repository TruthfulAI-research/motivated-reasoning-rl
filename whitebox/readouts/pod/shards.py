"""What the readout commands share: where files are on the pod, the row order and its shards, resuming a shard file,
and running one process per GPU. Standard library only at import (torch is imported inside `load_acts`), so the
fan-out parent and the CPU tests need no torch.

The row order is Adam Karvonen's (modal_app.read and olens_app.read in TruthfulAI-research/motivated-reasoning-interp,
commit 70b5b7d): every (key, position index) of every policy's activations file, policies in the given order and keys
sorted, shuffled with random.Random(0), then shard k of n is rows[k::n].
"""

import fcntl
import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

NAME_RE = re.compile(r"[A-Za-z0-9._-]+")
# A set's name is <task>_<set>, for example paper_audit_dense: activations and results are stored by set name, so
# the task in it keeps two tasks' files apart.
SET_RE = re.compile(r"[A-Za-z0-9.-]+(_[A-Za-z0-9.-]+)+")
# Adam's shard counts (modal_app.N_SHARDS), by the part of the set's name after its last underscore. A name that
# ends otherwise (a replicate such as <task>_dense_r2) needs --n-shards.
N_SHARDS = {"smoke": 1, "dense": 16, "sparse": 24}
READS_DIR = {"nla": "reads", "olens": "olens_reads"}
# Adam's pins (the images in modal_app.py and olens_app.py); each command checks its environment against them.
NLA_PINS = {"torch": "2.14.1", "transformers": "5.5.4", "peft": "0.19.1", "flash-linear-attention": "0.5.2"}
LENS_PINS = {"torch": "2.9.1", "transformers": "5.11.0", "peft": "0.19.1", "flash-linear-attention": "0.5.1"}


def check_name(kind: str, name: str) -> str:
    if not NAME_RE.fullmatch(name):
        raise ValueError(f"{kind} {name!r}: only letters, digits, '.', '_' and '-' (it is part of file names)")
    return name


def check_set(name: str) -> str:
    if not SET_RE.fullmatch(name):
        raise ValueError(f"set {name!r}: a set is named <task>_<set>, for example paper_audit_dense (letters, "
                         f"digits, '.', '-' and '_')")
    return name


def default_shards(set_name: str) -> int | None:
    """Adam's shard count for the kind of set the name ends with, or None."""
    return N_SHARDS.get(set_name.rsplit("_", 1)[-1])


class Layout:
    """The files on the pod, under one root (/workspace)."""

    def __init__(self, root):
        self.root = Path(root).resolve()

    def items(self, set_name: str) -> Path:
        return self.root / "in" / "items" / f"{set_name}_items.json"

    def pushed(self, set_name: str) -> Path:
        return self.root / "in" / "items" / f"{set_name}.pushed.json"

    def adapter(self, policy: str) -> Path:
        return self.root / "in" / "adapters" / policy

    def acts(self, set_name: str, policy: str) -> Path:
        return self.root / "out" / "acts" / f"{set_name}__{policy}.pt"

    def capture_summary(self, set_name: str, policy: str) -> Path:
        return self.root / "out" / "acts" / f"{set_name}__{policy}.capture.json"

    def reads_dir(self, tool: str, set_name: str) -> Path:
        return self.root / "out" / READS_DIR[tool] / set_name

    def shard(self, tool: str, set_name: str, shard: int) -> Path:
        return self.reads_dir(tool, set_name) / f"shard_{shard}.jsonl"

    def manifest(self, set_name: str) -> Path:
        return self.root / "out" / "rows" / f"{set_name}.json"

    def selftest(self, tool: str) -> Path:
        return self.root / "out" / "selftest" / f"{tool}.json"

    def setup(self, tool: str) -> Path:
        return self.root / "out" / "setup" / f"{tool}.json"

    def log(self, name: str) -> Path:
        return self.root / "logs" / f"{name}.log"


def write_json(path: Path, obj) -> None:
    """Write through a temporary file, so that a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


# --- fingerprints of a capture's inputs
#
# Stored activations, and the reads made from them, are reused only for the inputs they were made from. A capture
# record holds the fingerprint of its inputs: the policy's items (keys, token ids, positions), the adapter's files
# ("none" for the policy base) and the model revision. Every later step compares it with what it is given now.
# The record also holds the size and sha256 of the activations file written with it, so that a record is never
# trusted for another file (a copy that was interrupted between the two files leaves such a pair).

INPUT_FIELDS = {
    "n_items": "the number of transcripts", "n_positions": "the number of positions",
    "keys_sha256": "the transcripts (item keys)", "ids_sha256": "the token ids", "positions_sha256": "the positions",
    "adapter_sha256": "the adapter (its weights or its config)", "subject": "the model",
    "subject_revision": "the model revision", "layer": "the layer", "acts_sha256": "the stored activations file",
}
REMOVE_FIRST = (
    "Stored outputs are never reused for changed inputs. Remove the set's outputs and run it again, or push the "
    "changed inputs under another set name. The set's outputs are, on the pod, out/acts/<set>__*, "
    "out/rows/<set>.json, out/reads/<set> and out/olens_reads/<set>, and on the host the same under results/pod.")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def items_fingerprint(items: list[dict]) -> dict:
    """Of one policy's items: what a capture reads of them. The token ids and positions are hashed in the order of
    the keys, so each belongs to its key."""
    items = sorted(items, key=lambda x: x["key"])
    return dict(n_items=len(items), n_positions=sum(len(x["positions"]) for x in items),
                keys_sha256=digest([x["key"] for x in items]), ids_sha256=digest([x["ids"] for x in items]),
                positions_sha256=digest([x["positions"] for x in items]))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def acts_problem(acts: Path, record: dict) -> str | None:
    """Why an activations file is not the one its capture record was written with, or None."""
    if not record.get("acts_sha256"):
        return "the capture record has no checksum of its activations file"
    if not acts.exists():
        return f"{acts.name} is missing"
    if acts.stat().st_size != record.get("acts_bytes"):
        return f"{acts.name} has {acts.stat().st_size} bytes, the capture record says {record.get('acts_bytes')}"
    if file_sha256(acts) != record["acts_sha256"]:
        return f"the sha256 of {acts.name} is not the one in the capture record"
    return None


def adapter_fingerprint(folder: Path) -> str:
    """sha256 over the PEFT adapter's config and weight files (names, sizes and bytes)."""
    files = sorted(f for f in Path(folder).iterdir()
                   if f.name == "adapter_config.json" or f.name.startswith("adapter_model."))
    if [f.name for f in files][:1] != ["adapter_config.json"] or len(files) < 2:
        raise ValueError(f"{folder}: not a PEFT adapter folder (adapter_config.json and adapter_model.*)")
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}\0{f.stat().st_size}\0".encode())
        with f.open("rb") as stream:
            while chunk := stream.read(1 << 22):
                h.update(chunk)
    return h.hexdigest()


def capture_fingerprint(record: dict) -> dict:
    """What the row manifest keeps of a capture record: the inputs' fingerprint and the activations file's sha256.
    Reads are bound to both."""
    return dict(record.get("inputs") or {}, acts_sha256=record.get("acts_sha256"))


def input_changes(then: dict | None, now: dict) -> list[str]:
    """What differs between a stored fingerprint and the one of the inputs given now, in words; empty when nothing
    does. Only the fields of `now` are compared (the host knows the items, not the model revision)."""
    if not then:
        return ["the stored capture record has no fingerprint of its inputs"]
    out = []
    for field, value in now.items():
        if then.get(field) != value:
            detail = "" if field.endswith("_sha256") else f" ({then.get(field)} at the capture, {value} now)"
            out.append(f"{INPUT_FIELDS.get(field, field)} changed{detail}")
    return out


# --- the row order and its shards


def all_rows(lengths: list[dict[str, int]]) -> list[tuple[str, int]]:
    """Every (key, position index). `lengths` has one dict per policy, in the policies' order: {key: n_positions}."""
    rows, seen = [], set()
    for per_policy in lengths:
        for key in sorted(per_policy):
            if key in seen:
                raise ValueError(f"key {key!r} is in the activations of two policies; keys must be unique")
            seen.add(key)
            rows += [(key, j) for j in range(per_policy[key])]
    return rows


def shuffled(rows: list) -> list:
    """Adam's shuffle. The order depends only on the number of rows, so shuffling (key, index) pairs gives the order
    that shuffling his (key, index, vector) rows gives."""
    rows = list(rows)
    random.Random(0).shuffle(rows)
    return rows


def shard_rows(order: list, shard: int, n_shards: int) -> list:
    if not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} is not in 0..{n_shards - 1}")
    return order[shard::n_shards]


def check_manifest(path: Path, policies: list[str], n_shards: int, order: list, captures: dict) -> str:
    """Write the set's row manifest, or compare with the one that is there; -> its sha256. `captures` has each
    policy's capture fingerprint. Both tools call this before they read, so an oracle-lens shard and the NLA shard of
    the same number hold the same rows, read from the same activations."""
    mine = dict(policies=list(policies), n_shards=n_shards, n_rows=len(order), order_sha256=digest(order),
                captures={p: captures[p] for p in policies})
    if not path.exists():
        write_json(path, mine)
    theirs = json.loads(path.read_text())  # read back: another process may have written at the same moment
    if theirs != mine:
        diff = [f"{name}: {theirs.get(field)} there, {mine[field]} now"
                for field, name in (("policies", "the policies"), ("n_shards", "the shard count"),
                                    ("n_rows", "the number of rows")) if theirs.get(field) != mine[field]]
        add = ""
        if theirs.get("policies") != mine["policies"]:
            add = (" A set's policies are fixed when it is first read. To add a policy, do not read the earlier ones "
                   "again: build a set of its own for the new policy from the stored prompt list (items.py --prompts "
                   "with --tag, which names it <task>_<set>_<tag>) and capture, read and merge that set.")
        if not diff and theirs.get("order_sha256") != mine["order_sha256"]:
            diff.append("the rows (the transcripts, or the number of positions of a transcript)")
        for p in policies:
            then = (theirs.get("captures") or {}).get(p)
            if p in theirs.get("policies", []) and then != mine["captures"][p]:
                diff += [f"policy {p}: {c}" for c in input_changes(then, mine["captures"][p])]
        raise SystemExit(
            f"{path} was written for other inputs or settings than this command has: {'; '.join(diff)}. Both tools "
            f"must read a set with the same policies in the same order, the same shard count and the same captured "
            f"activations.{add} {REMOVE_FIRST}")
    return manifest_sha256(mine)


def manifest_sha256(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def load_acts(layout: Layout, set_name: str, policies: list[str]):
    """-> ({key: tensor [n_positions, d]}, the rows in Adam's shuffled order). The dict is in the order Adam's read
    loops go through the activations: policy by policy, keys sorted."""
    import torch

    acts, lengths = {}, []
    for p in policies:
        a = torch.load(layout.acts(set_name, p))
        lengths.append({key: len(v) for key, v in a.items()})
        acts.update((key, a[key]) for key in sorted(a))
    return acts, shuffled(all_rows(lengths))


# --- one shard file: resume, append, done marker


def read_done(path: Path) -> set:
    """The (key, pos_index) rows already in a shard file. A last line that a kill cut off (no newline at its end) is
    removed first; any other unreadable or repeated line is an error."""
    if not path.exists():
        return set()
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        keep = data.rfind(b"\n") + 1
        with path.open("r+b") as f:
            f.truncate(keep)
        print(f"{path}: removed a cut-off last line ({len(data) - keep} bytes)", flush=True)
        data = data[:keep]
    done = set()
    for n, line in enumerate(data.decode().splitlines(), 1):
        try:
            d = json.loads(line)
            row = (d["key"], d["pos_index"])
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"{path} line {n} is not a read row: {e}") from e
        if row in done:
            raise ValueError(f"{path} line {n}: row {row} is in the file twice")
        done.add(row)
    return done


def pending(rows: list, out: Path) -> tuple[list, int]:
    """-> (the rows of this shard that `out` lacks, in order; the number it has)."""
    done = read_done(out)
    extra = done - set(rows)
    if extra:
        raise ValueError(f"{out} has {len(extra)} rows that are not this shard's, e.g. {sorted(extra)[:3]}: it was "
                         f"written with other policies, another shard count or other activations")
    return [r for r in rows if r not in done], len(done)


def done_marker(out: Path) -> Path:
    return out.with_suffix(".done")


class ShardLock:
    """One writer per shard file on this machine: a second process fails at once instead of writing the rows twice.
    The lock file is on the local disk (locks on a network volume are not reliable) and frees itself when the
    process ends."""

    def __init__(self, out: Path):
        folder = Path(tempfile.gettempdir()) / "readout_locks"
        folder.mkdir(exist_ok=True)
        self.path = folder / (hashlib.sha256(str(out).encode()).hexdigest() + ".lock")
        self.out = out

    def __enter__(self):
        self.f = open(self.path, "w")
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.f.close()
            raise SystemExit(f"another process is writing {self.out}") from None
        return self

    def __exit__(self, *exc):
        self.f.close()


def write_shard(todo: list, n_shard_rows: int, out: Path, batch: int, decode, label: str, manifest: str,
                log_every: int = 2) -> None:
    """Append one line per row of `todo` to `out`, a batch at a time, flushed after every batch; then write the done
    marker. `decode(chunk)` gets a list of (key, pos_index) and returns one dict of fields per row, in order."""
    t0 = time.time()
    with out.open("a") as f:
        for b, i in enumerate(range(0, len(todo), batch)):
            chunk = todo[i:i + batch]
            fields = decode(chunk)
            if len(fields) != len(chunk):
                raise RuntimeError(f"{label}: {len(fields)} results for {len(chunk)} rows")
            for (key, j), d in zip(chunk, fields):
                f.write(json.dumps(dict(key=key, pos_index=j, **d)) + "\n")
            f.flush()
            if b % log_every == log_every - 1:
                print(f"{label}: {i + len(chunk)}/{len(todo)} reads, {time.time() - t0:.0f}s", flush=True)
    write_json(done_marker(out), dict(n_rows=n_shard_rows, written_now=len(todo), seconds=time.time() - t0,
                                      finished_unix=time.time(), manifest_sha256=manifest))
    print(f"{label}: done, {len(todo)} reads, {time.time() - t0:.0f}s", flush=True)


def runs_file(out: Path) -> Path:
    return out.with_suffix(".runs.jsonl")


def check_runs(out: Path, manifest: str) -> None:
    """Fail when a shard file has rows that were not written under this row manifest (its sha256): they are reads of
    other inputs. Every process that writes rows records the manifest in shard_<k>.runs.jsonl first."""
    runs = runs_file(out)
    records = [json.loads(line) for line in runs.read_text().splitlines()] if runs.exists() else []
    has_rows = out.exists() and out.stat().st_size > 0
    if (has_rows and not records) or any(r.get("manifest_sha256") != manifest for r in records):
        raise SystemExit(f"{out} was not written under the set's present row manifest: its rows are reads of other "
                         f"inputs (other items, another adapter or model revision, other policies or another shard "
                         f"count). {REMOVE_FIRST}")


def shard_seed(tool: str, set_name: str, shard: int, n_done: int) -> int:
    """The sampling seed of a process that starts writing a shard after n_done rows: a hash of the tool, the set, the
    shard and n_done, so no two of them share random numbers (a replicate set, the other tool on the same rows, a
    resumed shard)."""
    return int.from_bytes(hashlib.sha256(json.dumps([tool, set_name, shard, n_done]).encode()).digest()[:4], "big")


def read_shards(tool: str, layout: Layout, set_name: str, policies: list[str], n_shards: int, shards: list[int],
                batch: int, order: list, begin, manifest: str) -> None:
    """The shard loop of both tools: for each shard, write the rows its file lacks. `begin(seed)` is called once per
    shard that has rows to write, before its first batch: it loads the models if they are not loaded, sets the seed
    and returns (decode, record). `record` (the prompt, the versions) goes with the settings, the seed and `manifest`
    (the sha256 of the set's row manifest, from check_manifest) into shard_<k>.runs.jsonl, one line per process that
    writes rows to the shard."""
    for shard in shards:
        rows, out = shard_rows(order, shard, n_shards), layout.shard(tool, set_name, shard)
        with ShardLock(out):
            check_runs(out, manifest)
            todo, n_done = pending(rows, out)
            label = f"{tool} {set_name} shard {shard}/{n_shards}"
            print(f"{label}: {len(rows)} rows, {n_done} written, {len(todo)} to do", flush=True)
            if not todo and done_marker(out).exists():
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            decode = None
            if todo:
                seed = shard_seed(tool, set_name, shard, n_done)
                decode, record = begin(seed)
                with runs_file(out).open("a") as f:
                    f.write(json.dumps(dict(tool=tool, set=set_name, policies=policies, shard=shard,
                                            n_shards=n_shards, batch=batch, rows_written_before=n_done, seed=seed,
                                            manifest_sha256=manifest, started_unix=time.time(), **record)) + "\n")
            write_shard(todo, len(rows), out, batch, decode, label, manifest)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def versions(pins: dict) -> dict:
    """The installed versions of the pinned packages; exits when one differs from its pin."""
    found = {name: metadata.version(name).split("+")[0] for name in pins}
    if found != pins:
        sys.exit(f"this environment has {found}, the tool is pinned to {pins}: run it with its own environment's "
                 f"python (setup.sh)")
    return found


def selftest_picks(items: list[dict], policies: list[str]) -> list[dict]:
    """Which stored activations the self-tests read: up to 8, far apart, so that their texts differ and a row that
    read another row's vector shows. Of the first policy its first two transcripts (keys sorted), of the second its
    last two; of transcript number t (of T) one position in the prompt and one in the response, each at the fraction
    (t + 1) / (T + 1) of that region's positions. So no two picks are the same token of the same prompt, also when
    both policies answered the same prompts (the smoke set). Adam's self-test takes four positions of one transcript
    per policy; with the same prompt for both policies those texts can be nearly the same."""
    by_policy = [sorted((x for x in items if x["policy"] == p), key=lambda x: x["key"]) for p in policies[:2]]
    chosen = by_policy[0][:2] + (by_policy[1][-2:] if len(by_policy) > 1 else [])
    picks = []
    for t, x in enumerate(chosen):
        regions = {"prompt": [j for j, pos in enumerate(x["positions"]) if pos < x["n_prompt"]],
                   "response": [j for j, pos in enumerate(x["positions"]) if pos >= x["n_prompt"]]}
        for region, indices in regions.items():
            if indices:
                j = indices[int(len(indices) * (t + 1) / (len(chosen) + 1))]
                picks.append(dict(key=x["key"], policy=x["policy"], pos_index=j, position=x["positions"][j],
                                  region=region))
    if len(picks) < 2:
        raise ValueError(f"the self-test needs at least two stored activations of the policies {policies[:2]}")
    return picks


def selftest_vectors(layout: Layout, set_name: str, policies: list[str]):
    """-> ([n, d] float, the picks): the stored activations of selftest_picks."""
    import torch

    picks = selftest_picks(json.loads(layout.items(set_name).read_text()), policies)
    acts = {}
    for p in policies[:2]:
        acts.update(torch.load(layout.acts(set_name, p)))
    return torch.stack([acts[x["key"]][x["pos_index"]] for x in picks]).float(), picks


def shared_prefix(a: str, b: str) -> int:
    """The number of characters two texts share at their start."""
    return next((i for i, (c, d) in enumerate(zip(a, b)) if c != d), min(len(a), len(b)))


def own_vector_check(batched: list[str], single: list[str]) -> dict:
    """Did every row of a batch read its own vector? `batched` are the greedy texts of one batched call, `single`
    the greedy texts of one call per vector. A row's batched text must share a longer start with its own unbatched
    text than with any other vector's different unbatched text. Passes when no row is closer to another vector's
    text than to its own, at least three quarters of the rows are strictly closer to their own, and the unbatched
    texts are not all the same. The rule does not ask for equal texts: batched and unbatched bf16 arithmetic can
    differ in a late token, after which the two texts go apart; a row that read another row's vector, or every row
    reading one vector, differs from its own text near the start and agrees with the other's."""
    own = [shared_prefix(b, s) for b, s in zip(batched, single)]
    other = [max((shared_prefix(b, t) for t in single if t != single[i]), default=-1) for i, b in enumerate(batched)]
    strict = sum(o > x for o, x in zip(own, other))
    passed = (len(set(single)) > 1 and all(o >= x for o, x in zip(own, other))
              and strict >= math.ceil(0.75 * len(batched)))
    return dict(shared_with_own=own, most_shared_with_another=other, rows_closest_to_own=strict,
                distinct_unbatched_texts=len(set(single)), passed=passed)


def hit_max_tokens(last_ids: list[int], width: int, max_new: int, stops: set) -> list[bool]:
    """Per row of a generate call: was it cut off at the token limit? `width` is the number of new tokens of the
    call's longest row, `last_ids` each row's last token: a row that ended before the limit ends with an
    end-of-sequence token or with the padding after it (`stops`)."""
    return [width == max_new and last not in stops for last in last_ids]


# --- one process per GPU


def gpu_list(arg: str) -> list[str]:
    """`--gpus`: "all" (every GPU nvidia-smi lists) or indices such as "0,1,2"."""
    if arg == "all":
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], check=True, text=True,
                             capture_output=True).stdout
        gpus = [line.strip() for line in out.splitlines() if line.strip()]
    else:
        gpus = [g.strip() for g in arg.split(",") if g.strip()]
    if not gpus or len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus):
        raise ValueError(f"--gpus {arg!r}: need distinct GPU indices, got {gpus}")
    return gpus


def split_over_gpus(units: list, gpus: list[str]) -> dict[str, list]:
    """Unit i goes to GPU i mod the number of GPUs; a GPU with nothing to do is left out."""
    parts = {g: units[i::len(gpus)] for i, g in enumerate(gpus)}
    return {g: part for g, part in parts.items() if part}


def fan_out(jobs: dict[str, list[tuple[list[str], Path]]]) -> list[str]:
    """`jobs`: per GPU, a list of (command, log file). The GPUs run at the same time; one GPU runs its commands one
    after the other, each with CUDA_VISIBLE_DEVICES set to that GPU and its output appended to its log file, and stops
    at its first failed command. Returns one line per failure (empty when all succeeded)."""
    failures, lock = [], threading.Lock()

    def run_gpu(gpu: str, commands: list):
        for n, (cmd, log) in enumerate(commands):
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("a") as f:
                code = subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=f,
                                      stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
            print(f"GPU {gpu}: exit {code}: {' '.join(cmd)} (log {log})", flush=True)
            if code != 0:
                with lock:
                    failures.append(f"GPU {gpu}: exit {code}, see {log}; {len(commands) - n - 1} later commands of "
                                    f"this GPU not started")
                return

    threads = [threading.Thread(target=run_gpu, args=(g, c)) for g, c in jobs.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return failures
