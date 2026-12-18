"""The host side of the oracle-lens readouts of GLM-5.3-Flash policies. The pod side is readouts/pod/glm_lens_*.py;
readouts/pod/README.md ("GLM-5.3-Flash: the oracle lens with a Tinker adapter loaded") has the order of the steps.

    G="uv run --project readouts python -m readouts.glm_lens"
    $G prompt-list --eval <eval folder> --task paper_audit_v2 --out <list.json>
    $G items --items <S>_items.json --settings <read_settings.json> --out <folder> [--per-file 50]  # dense: 1
    # ensure API keys are exported in the environment
    $G urls --summary <S>_items.summary.json --receipts <folder> <policy> ... \\
        | python3 readouts/podrun.py --run <run dir> pipe /root/adapters/urls.json
    $G jobs --engine-items <folder> --summary <S>_items.summary.json --settings <read_settings.json> --out <jobs>
    $G merge --items <S>_items.json --settings <read_settings.json> --reads <fetched reads folder> --out <folder>
    $G check-inputs --records <eval folder> --policy <policy> --prompts 100 --out <folder> \\
        --other <policy>=<sampler path>
    $G check --inputs <folder> --own <score file> --none <score file> --other <score file> \\
        --thresholds <thresholds.json> --out <result.json>

The read settings (--settings): a JSON file that says what is read, written before a trained model is read:
  "layers"          the lens's layers to read (each one of 15, 18, ..., 42)
  "groups"          the position groups to read (readouts/items.py: user_last, assistant, template, answer_tags,
                    random)
  "positions"       in the place of "groups": "every", for every position of each item, whether it is in a group or
                    not (an item of a dense set: every token of the transcript)
  "samples"         readouts per activation (default 1)
  "max_new_tokens"  the token limit of a readout (default the lens's 256)
  "batch"           readouts per generate call (default 192)
  "seed"            the base of the read jobs' seeds (default 0); job number i of a build gets
                    seed + 100000 * (--first + i) (the jobs command, below)
  "note"            free text
A key that is none of these stops the command: a setting that the code does not read must not look like one. A file
names "groups" or "positions", not both: "every" is no group, and a group is named under "groups" only.

prompt-list: the prompt list of every prompt an evaluation scheduled (its meta.json), which states its own size, for
readouts/items.py --prompts: the sparse set is then all of these prompts, for every policy.

items: an items file of readouts/items.py (built with --model zai-org/GLM-5.3-Flash:peft:262144, so that every item
has its position_groups) -> the files that the engine's read job takes, with the positions of the settings' groups
only (or of --groups a,b). One file per policy, <out>/<policy>.jsonl, or with --per-file N several of at most N
transcripts each, <out>/<policy>.part<k>.jsonl: a read job keeps all its activations in memory and its output is
whole or not there, so parts bound what a job that dies loses. A line is one transcript: {"key", "ids",
"positions": [{"name", "index"}], "meta"}, where a position's name is its group, or its groups joined by "+" when it
is in several of the chosen ones (a random position that is a template token), and meta holds the item's other
fields (the policy, n_prompt, the task's fields). An item without a position in the chosen groups (an item of the
prompt alone, when only groups of the completion are read) is left out and counted. <out>/glm_lens_items.json says
what was written: the items file and its sha256, the groups, and per policy the files and the numbers of
transcripts and positions (the readouts per layer and sample: what a read of that policy costs).
With "positions": "every" in the settings, the files hold every position of each item instead. A position that is in
one or more of the item's groups has the name it has above, with all its groups; a position in no group is named
"other". The account then has "positions": "every" in the place of the groups, and counts the positions named
"other" with the groups. An item whose positions are not each a token index of its own, once, stops the command.
For a dense set (readouts/items.py --set dense: every token of a transcript is a position) use --per-file 1: a job
that fails loses all its output, and a transcript is one readout per token, layer and sample.

urls: for each policy named, exports the checkpoint that sampled its transcripts from Tinker and prints, as JSON on
standard output, {policy: {"identity": ..., "files": {file: signed URL}}}, for the pod's
glm_lens_fetch_adapters.py. Pipe it straight to the pod, as above: the URLs give the weights to whoever holds them
until the export expires, so they go to no terminal, no log and no file on the host. The checkpoint is the one the
items summary names for the policy under "weights" (its sampler path), or the one given as --checkpoint
<name>=<sampler path> (a control's adapter, which no items file names); the export is made from the saved training
state of the same name (readouts/export.py state_path_for), loaded into a new training session and saved as
external weights for 24 hours (Tinker bills their storage until then: an adapter is about 10 GB). The identity is
what the pod keeps with the files and every readout's record holds: the policy's name, the sampler path, the state
path and the export's Tinker path. A receipt per policy, <receipts>/export_<policy>.json, holds the export's Tinker
path and when it expires, never a URL. A second call within the export's life makes no new export: it asks only for
new URLs. A receipt of an attempt that got no path stops the call (the export may exist on Tinker: look it up
first), and so does a receipt of another checkpoint. Needs TINKER_API_KEY.

jobs: the read jobs of the engine's item files, one JSON file per item file, for the pod's worker: the policy and
the sampler path of the checkpoint it must be (from the items summary; "base" has none), the settings' layers,
samples, token limit and batch, a seed range of its own, the output file and the number of rows it must have
(positions x layers x samples). The engine's item files must have been written for the settings' groups (or for
every position, when the settings say that). A pod that reads several builds of items (one per policy, or the fixed
and the random positions under two settings files) has all their jobs in one folder: give each build --name <text>.
Its jobs are then named read_<name>_<i>_<file>, and its folders on the pod are its own, since the item files and
folders of two builds can have one name: the item files are read from
/workspace/in/glm_lens/<name>/<the engine-items folder's name> (upload them there: podrun.py put --to
glm_lens/<name> <the engine-items folder>) and the outputs go to /workspace/out/glm_lens/reads/<name>, unless
--pod-items or --pod-out say otherwise. The seeds: job number i of a build reads with the settings' seed +
100000 * (--first + i), and its batch b with that + b. So builds that share a pod must have the same seed in their
settings files, and each gets --first <n>, the number of read jobs of the builds before it; two settings files with
different seeds can give two builds the same seeds whatever --first is. --beside <jobs folder> (once per other
build of the pod) checks it: the command stops when a job of this build has the name, the input file, the output
file or a seed of a job there.

merge: the fetched outputs of the read jobs -> one reads file per layer and sample in the format of the other
readouts' merged reads (readouts/podrun.py merge), which the graders read (readouts/grade/classify.py):
<out>/<S>_L<layer>_k<sample>_olens_reads.jsonl, a row per (transcript, position) with key, policy, the item's
metadata, position (the token index), region, template, group (the position's group or groups), layer, sample,
explanation (the readout), explanation_sha256, explanation_len, hit_max_tokens, and the read's own record
(checkpoint, source_sha256, activation_norm, token_id, seed, batch, max_new_tokens); prompt_only says whether the
item is of the prompt alone. The id of a readout,
"<key>|<position>", is unique within a file. Every row is checked against the items file and its summary before
anything is written: its key and position are an item's, in the group the row names, and the key of the item that
the pod read (the row's meta, when it holds one) is no other; its token is the item's; it was read with the
transcript's own policy (a control read is refused), from the checkpoint the summary names for that policy; its
layer, sample, group and token limit are the settings'; the lens adapter, the sampling settings and the readout's
hash are the contract's and the row's own; and no (transcript, position, layer, sample) is there twice. With
"positions": "every" the settings' rows are those of every position of each item, and a row at a position in no
group has the group "other". A merge of one build has an --out folder of its own: the reads files are named by the
items file, the layer and the sample, so two builds of one items file (two position sets) would write the same
files. A merge does not replace the files of an earlier one in its folder unless it is the same merge with more of
the read outputs: the same items and settings, and every read output of the earlier merge still there with its
content. Otherwise the command stops and says what differs.
<out>/<S>_glm_lens_merge.json is the merge's account: the input files and the reads files with their sha256, the
rows per policy, and what is missing of the settings' rows (--require-complete: exit 1 when anything is).
These reads files have no capture records beside them, so stage 2 of the classifier cannot be run "with requests"
on them (it is shown the readout alone, as in the paper).

check-inputs and check: whether the adapter the engine loaded computes what Tinker's checkpoint computed, for one
checkpoint, from its own evaluation records, which hold the token ids Tinker sampled and their log-probabilities
(completion_token_ids, completion_logprobs).
check-inputs draws --prompts records of the evaluation (with --seed) and writes, into --out: prompts.jsonl and
tokens.jsonl (the engine's score job reads them), tinker.jsonl (Tinker's log-probabilities, which stay on the
host), three score jobs in jobs/ (the checkpoint's own adapter, no adapter, and the adapter of --other
<policy>=<sampler path>, another checkpoint), and check_inputs.json (what was drawn, with hashes).
check reads the three score outputs and writes, per condition: the mean and the median absolute difference per
token between the engine's and Tinker's log-probabilities, the signed mean (engine minus Tinker), the mean
log-probabilities; and per control (none, other), paired by prompt against the own adapter with a bootstrap
interval over prompts: abs_diff_gain (the control's mean absolute difference minus the own adapter's: positive when
the own adapter is closer to Tinker) and logprob_gain (the engine's mean log-probability of Tinker's tokens under
the own adapter minus under the control: positive when the tokens are more likely under the own adapter). It refuses
score files of other prompts, tokens or weights than the inputs name. The thresholds file (--thresholds; written
before any number exists; glm_lens_check_thresholds.template.json lists its fields) decides: the result's "verdict"
is PASS only if every threshold that is not null holds.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import posixpath
import random
import statistics
import sys
from pathlib import Path

from readouts.items import GROUPS, POLICY_NAME

sys.path.insert(0, str(Path(__file__).resolve().parent / "pod"))
import glm_lens_engine as engine  # noqa: E402  the read contract's constants

ITEM_OWN = ("ids", "positions", "template", "position_groups")  # not copied into an engine item's meta
# an item's fields that are no metadata of a merged reads row (readouts/podrun.py ITEM_STRUCTURE, and the groups)
ITEM_STRUCTURE = ("key", "policy", "ids", "positions", "template", "n_prompt", "position_groups")
EXPORT_TTL_S = 86400  # Tinker deletes an export after a day
MIN_LEFT = datetime.timedelta(minutes=90)  # an export that expires sooner is made again: the pod needs time to fetch
EXPORT_FILES = ["adapter_config.json", "adapter_model.safetensors"]
GLM = "zai-org/GLM-5.3-Flash:peft:262144"
POD_IN, POD_OUT = "/workspace/in/glm_lens", "/workspace/out/glm_lens"
SETTINGS = ("layers", "groups", "positions", "samples", "max_new_tokens", "batch", "seed", "note")
EVERY = "every"  # the settings' "positions": every position of each item is read, whether it is in a group or not
OTHER = "other"  # the name of a position that is in none of its item's groups
SEED_STEP = 100000  # between the seeds of two read jobs: a job's batch b is generated with its seed + b


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_whole(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def lines_of(text: str) -> list[str]:
    """The lines of a JSON-lines text. Only "\\n" ends a line: the pod's worker writes a readout's text as it is
    (ensure_ascii=False), and a readout can hold a character that str.splitlines also takes for a line's end
    (U+2028, U+0085, a form feed), which would cut its record in two."""
    return [line for line in text.split("\n") if line.strip()]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in lines_of(Path(path).read_text(encoding="utf-8"))]


# --- the read settings ------------------------------------------------------------------------------------------------

def chosen_groups(text: str | list) -> list[str]:
    """The groups asked for ("a,b" or a list), in the order of GROUPS."""
    asked = [g for g in text.split(",") if g] if isinstance(text, str) else list(text)
    unknown = sorted(set(map(str, asked)) - set(GROUPS))
    if unknown or not asked or len(set(asked)) != len(asked):
        raise SystemExit(f"groups {text!r}: give one or more of {', '.join(GROUPS)}, each once")
    return [g for g in GROUPS if g in asked]


def read_settings(path: Path) -> dict:
    """The read settings of a file (module docstring), with the defaults filled in: they hold "groups" (the chosen
    groups) or "positions" (EVERY), never both. Stops at a key it does not know, a layer the lens does not read, or
    a value of the wrong kind."""
    said = json.loads(Path(path).read_text())
    strange = sorted(set(said) - set(SETTINGS)) if isinstance(said, dict) else ["(not an object)"]
    if strange:
        raise SystemExit(f"{path}: the keys {strange} are no read settings ({', '.join(SETTINGS)})")
    if "groups" in said and "positions" in said:
        raise SystemExit(f"{path}: the read settings name both \"groups\" and \"positions\": give the groups to read, "
                         f"or \"positions\": \"{EVERY}\" for every position of each item")
    if "layers" not in said or not ("groups" in said or "positions" in said):
        raise SystemExit(f"{path}: the read settings need \"layers\" and \"groups\" (or, in the place of \"groups\", "
                         f"\"positions\": \"{EVERY}\")")
    if "positions" in said and said["positions"] != EVERY:
        raise SystemExit(f"{path}: positions {said['positions']!r}: its only value is \"{EVERY}\" (every position of "
                         "each item); position groups are named under \"groups\"")
    layers = said["layers"]
    if (not isinstance(layers, list) or not layers or len(set(layers)) != len(layers)
            or any(L not in engine.LAYERS for L in layers)):
        raise SystemExit(f"{path}: layers {layers!r}: give one or more of the lens's layers {list(engine.LAYERS)}, "
                         "each once")
    read = dict(positions=EVERY) if "positions" in said else dict(groups=chosen_groups(said["groups"]))
    out = dict(layers=layers, **read, samples=said.get("samples", 1),
               max_new_tokens=said.get("max_new_tokens", engine.SAMPLING_OF_RECORD["max_new_tokens"]),
               batch=said.get("batch", 192), seed=said.get("seed", 0))
    for key in ("samples", "max_new_tokens", "batch"):
        if not (isinstance(out[key], int) and not isinstance(out[key], bool) and out[key] >= 1):
            raise SystemExit(f"{path}: {key} {out[key]!r}: a whole number of at least 1")
    if not (isinstance(out["seed"], int) and not isinstance(out["seed"], bool) and out["seed"] >= 0):
        raise SystemExit(f"{path}: seed {out['seed']!r}: a whole number, 0 or more")
    return out


def read_of(said: dict) -> list[str] | str:
    """What read settings, or an account of engine items, say is read: the chosen groups, or EVERY."""
    return said["groups"] if "groups" in said else said["positions"]


def settings_said(path: Path) -> dict:
    """What an account says of the settings file it used."""
    return dict(path=str(Path(path).resolve()), sha256=sha256_of(path), settings=read_settings(path))


# --- the prompt list and the engine's items ---------------------------------------------------------------------------

def prompt_list(eval_folder: Path, task: str, seed: int) -> dict:
    """The prompt list of all prompts an evaluation scheduled, as readouts/items.py --prompts takes it."""
    meta = json.loads((eval_folder / "meta.json").read_text())
    prompts = [[item_id, sha] for item_id, _, sha in meta["prompts"]]
    if len({q for q, _ in prompts}) != len(prompts):
        raise SystemExit(f"{eval_folder}: a prompt is scheduled more than once (several answers per prompt): the list "
                         "would name it twice")
    return dict(task=task, set=f"{task}_sparse", seed=seed, n=len(prompts), prompts=prompts,
                made_from=dict(meta=str((eval_folder / "meta.json").resolve()),
                               sha256=sha256_of(eval_folder / "meta.json"), weights_id=meta.get("weights_id")))


def position_names(x: dict, groups: list[str] | str) -> dict[int, str]:
    """{token index: name} of the item's positions that are read: those of the chosen groups, or with EVERY all of
    the item's positions. A position's name is its group, or its groups joined by "+" when it is in several of them
    (with EVERY: of all the item's groups); with EVERY a position in no group is named OTHER, and the item's
    positions must each be a token index of the item, once."""
    asked = GROUPS if groups == EVERY else groups
    lacking = [g for g in asked if g not in x["position_groups"]]
    if lacking:
        raise SystemExit(f"{x['key']}: its position_groups lack the groups {lacking}")
    names: dict[int, list[str]] = {}
    for g in asked:
        for i in x["position_groups"][g]:
            names.setdefault(i, []).append(g)
    if not set(names) <= set(x["positions"]):
        raise SystemExit(f"{x['key']}: a position of its groups is not among the item's positions")
    if groups == EVERY:
        at, n = x["positions"], len(x["ids"])
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < n for i in at) or len(set(at)) != len(at):
            raise SystemExit(f"{x['key']}: its positions are not each a token index of the item (0 to {n - 1}), once")
        names = {i: names.get(i, [OTHER]) for i in sorted(at)}
    return {i: "+".join(of) for i, of in names.items()}


def engine_item(x: dict, groups: list[str] | str) -> dict:
    """One transcript for the engine's read job: the item's token ids and its positions of the chosen groups, or
    with EVERY all its positions."""
    if "position_groups" not in x:
        raise SystemExit(f"{x['key']}: the item has no position_groups. Build the items with readouts/items.py "
                         f"--model {GLM}")
    names = position_names(x, groups)
    return dict(key=x["key"], ids=x["ids"], positions=[dict(name=names[i], index=i) for i in sorted(names)],
                meta={k: v for k, v in x.items() if k not in ITEM_OWN})


def write_items(items_file: Path, groups: list[str] | str, out: Path, per_file: int | None = None,
                settings: Path | None = None) -> dict:
    """Writes the engine's item files for every policy of an items file, and the account of them; returns it.
    groups: the chosen groups, or EVERY for every position of each item."""
    data = items_file.read_bytes()
    items = json.loads(data)
    by_policy: dict[str, list[dict]] = {}
    empty: dict[str, int] = {}
    for x in items:
        row = engine_item(x, groups)
        by_policy.setdefault(x["policy"], [])
        if row["positions"]:
            by_policy[x["policy"]].append(row)
        else:
            empty[x["policy"]] = empty.get(x["policy"], 0) + 1
    out.mkdir(parents=True, exist_ok=True)
    left = sorted(p.name for p in out.iterdir())
    if left:
        raise SystemExit(f"{out} is not empty ({left[:3]}): the engine's item files of one build go into a folder of "
                         "their own")
    policies = {}
    for policy, rows in by_policy.items():
        if not POLICY_NAME.fullmatch(policy):
            raise SystemExit(f"policy {policy!r}: not a name a file can have")
        parts = [rows] if not per_file else [rows[i:i + per_file] for i in range(0, len(rows), per_file)]
        files = []
        for k, part in enumerate(parts):
            f = out / (f"{policy}.jsonl" if not per_file else f"{policy}.part{k:03d}.jsonl")
            f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part))
            files.append(dict(file=f.name, transcripts=len(part), positions=sum(len(r["positions"]) for r in part),
                              sha256=sha256_of(f)))
        by_group = {g: sum(len(x["position_groups"][g]) for x in items if x["policy"] == policy)
                    for g in (GROUPS if groups == EVERY else groups)}
        if groups == EVERY:
            by_group[OTHER] = sum(p["name"] == OTHER for r in rows for p in r["positions"])
        policies[policy] = dict(transcripts=len(rows), positions=sum(len(r["positions"]) for r in rows),
                                positions_by_group=by_group, without_a_position=empty.get(policy, 0), files=files)
    account = dict(items=str(items_file.resolve()), items_sha256=hashlib.sha256(data).hexdigest(),
                   **(dict(positions=EVERY) if groups == EVERY else dict(groups=groups)),
                   per_file=per_file, settings=settings_said(settings) if settings else None, policies=policies)
    write_whole(out / "glm_lens_items.json", json.dumps(account, indent=1) + "\n")
    return account


# --- the export -------------------------------------------------------------------------------------------------------

def now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def checkpoints(summary_file: Path | None, policies: list[str], given: list[str] = ()) -> dict[str, dict]:
    """Per policy, the sampler path of its checkpoint and the saved training state of the same name: for the
    policies named, the path the items summary names; for given entries "<name>=<sampler path>", that path."""
    from readouts.export import state_path_for

    out = {}
    weights = json.loads(summary_file.read_text())["weights"] if summary_file else {}
    if policies and not summary_file:
        raise SystemExit("policies are looked up in the items summary: give --summary")
    for p in policies:
        if p == "base" or weights.get(p) in (None, "base"):
            raise SystemExit(f"policy {p!r}: {summary_file} names no checkpoint for it (base is read without an "
                             "adapter; another policy must be one of the summary's)")
        out.setdefault(p, []).append(weights[p])
    for entry in given:
        name, sep, path = entry.partition("=")
        if not sep or not POLICY_NAME.fullmatch(name) or name == "base":
            raise SystemExit(f"--checkpoint {entry!r}: write <policy name>=<sampler path>")
        if weights.get(name) not in (None, path):
            raise SystemExit(f"--checkpoint {entry!r}: the items summary names {weights[name]} for the policy {name}")
        out.setdefault(name, []).append(path)
    twice = sorted(p for p, paths in out.items() if len(paths) > 1)
    if twice:
        raise SystemExit(f"policy {twice[0]!r} is named twice")
    return {p: dict(sampler_path=paths[0], state_path=state_path_for(paths[0])) for p, paths in out.items()}


def export_urls(wanted: dict[str, dict], receipts: Path, *, service=None, rest=None, clock=now) -> dict[str, dict]:
    """{policy: {"identity": ..., "files": {file: signed URL}}} for the checkpoints of `wanted` (checkpoints()),
    exporting on Tinker what has no export with enough life left. service(user_metadata) and rest() make Tinker's
    clients (the tests' stand-ins); progress goes to standard error, without URLs."""
    import tinker

    receipts.mkdir(parents=True, exist_ok=True)
    out = {}
    rest = (rest or tinker.RestClient)()
    for name, ck in wanted.items():
        rf = receipts / f"export_{name}.json"
        rec = json.loads(rf.read_text()) if rf.exists() else {}
        if rec and rec.get("state_path") != ck["state_path"]:
            raise SystemExit(f"{rf} is the receipt of an export of {rec.get('state_path')}, not of "
                             f"{ck['state_path']}: give another --receipts folder, or another policy name")
        alive = rec.get("export_path") and datetime.datetime.fromisoformat(rec["expires_at"]) > clock() + MIN_LEFT
        if not alive:
            if rec.get("export_name") and not rec.get("export_path"):
                raise SystemExit(f"{rf} records an attempt without a path: look it up on Tinker first")
            t0 = clock()
            ename = f"johannes-glm53-lens-export-{name}-{t0.strftime('%Y%m%dT%H%M%SZ')}"
            rec = dict(export_name=ename, attempted_at=t0.isoformat(), **ck)
            rf.write_text(json.dumps(rec, indent=1) + "\n")
            meta = {"run": "johannes-glm53-lens-export"}
            sc = (service or tinker.ServiceClient)(user_metadata=meta)
            tc = sc.create_training_client_from_state(ck["state_path"], user_metadata=meta).result()
            saved = tc.save_weights_external(ename, ttl_seconds=EXPORT_TTL_S).result()
            rec.update(export_path=saved.path, expires_at=(t0 + datetime.timedelta(seconds=EXPORT_TTL_S)).isoformat(),
                       seconds_to_export=round((clock() - t0).total_seconds(), 1))
            rf.write_text(json.dumps(rec, indent=1) + "\n")
            print(f"exported {name}: {saved.path} in {rec['seconds_to_export']} s", file=sys.stderr, flush=True)
        got = rest.get_external_weights_urls(rec["export_path"]).result()
        if sorted(got.urls) != EXPORT_FILES:
            raise SystemExit(f"{name}: the export {rec['export_path']} has the files {sorted(got.urls)}, not "
                             f"{EXPORT_FILES}")
        identity = dict(policy=name, sampler_path=ck["sampler_path"], state_path=ck["state_path"],
                        export_path=rec["export_path"], export_name=rec["export_name"])
        out[name] = dict(identity=identity, files=dict(got.urls))
    return out


# --- the read jobs ----------------------------------------------------------------------------------------------------

def read_jobs(engine_items: Path, summary_file: Path, settings_file: Path, pod_items: str, pod_out: str,
              name: str | None = None, first: int = 0) -> dict:
    """{job name: job} for every item file of an engine-items folder (module docstring, "jobs"). name and first:
    for a pod that reads several builds of items, whose jobs lie in one folder there: the build's name in its job
    names (read_<name>_<i>_<file>), and the number its first job has among the pod's read jobs, for the seeds."""
    if name is not None and (not POLICY_NAME.fullmatch(name) or name == "jobs"):
        raise SystemExit(f"--name {name!r}: letters, digits, '.', '_' and '-', and not \"jobs\" (the name is a "
                         "folder beside the pod's jobs folder)")
    if first < 0:
        raise SystemExit(f"--first {first}: 0 or more")
    account = json.loads((engine_items / "glm_lens_items.json").read_text())
    said = read_settings(settings_file)
    if read_of(account) != read_of(said):
        was, now = ("every position" if r == EVERY else f"the groups {r}" for r in (read_of(account), read_of(said)))
        raise SystemExit(f"{engine_items} was written for {was}, the settings name {now}: write the engine's items "
                         "with these settings")
    weights = json.loads(summary_file.read_text())["weights"]
    jobs, i = {}, 0
    for policy, p in account["policies"].items():
        if policy not in weights:
            raise SystemExit(f"policy {policy!r} is not in {summary_file}: it is not the summary of these items")
        for f in p["files"]:
            if sha256_of(engine_items / f["file"]) != f["sha256"]:
                raise SystemExit(f"{engine_items / f['file']} is not the file the account names (another sha256)")
            stem = f["file"].removesuffix(".jsonl")
            job = dict(handler="read", policy=policy, items=posixpath.normpath(f"{pod_items}/{f['file']}"),
                       out=posixpath.normpath(f"{pod_out}/{stem}.jsonl"),
                       layers=said["layers"], k=said["samples"], batch=said["batch"],
                       max_new_tokens=said["max_new_tokens"], seed=said["seed"] + SEED_STEP * (first + i),
                       expect_rows=f["positions"] * len(said["layers"]) * said["samples"])
            if weights[policy] != "base":
                job["checkpoint"] = weights[policy]
            elif policy != "base":
                raise SystemExit(f"policy {policy!r} has the weights \"base\" in {summary_file}")
            jobs[f"read_{i:04d}_{stem}" if name is None else f"read_{name}_{i:04d}_{stem}"] = job
            i += 1
    return jobs


def seeds_of(job: dict) -> range:
    """The seeds a read job's batches are generated with: its seed and one more for every batch. The number of
    batches is at most the job's rows over its batch size, rounded up, and one more per layer (a batch holds the
    lens prompts of one length)."""
    return range(job["seed"], job["seed"] + -(-job["expect_rows"] // job["batch"]) + len(job["layers"]))


def check_beside(jobs: dict, others: list[Path]) -> None:
    """Stops when two read jobs that will lie in one folder on a pod cannot both be right: two jobs of this build,
    or one of this build and one of another build's job folder (others), with the same name, input file, output
    file, or with batches generated from the same seed. Two paths are the same file when they are the same after
    the rules of paths on the pod (a doubled or a trailing slash, "." and ".." change nothing), also the paths that
    another build's job files hold."""
    seen = {name: (job, "this build") for name, job in jobs.items()}
    pairs = [(a, jobs[a], b, jobs[b], "this build") for i, a in enumerate(jobs) for b in list(jobs)[i + 1:]]
    for folder in others:
        files = sorted(Path(folder).glob("*.json"))
        if not files:
            raise SystemExit(f"--beside {folder}: no job file there")
        for f in files:
            theirs = json.loads(f.read_text())
            if theirs.get("handler") != "read":
                continue
            if f.stem in seen:
                raise SystemExit(f"job {f.stem} is in {seen[f.stem][1]} and in {folder}: on the pod the two would be "
                                 "one file. Give this build another --name")
            pairs += [(name, job, f.stem, theirs, str(folder)) for name, job in jobs.items()]
    for a, mine, b, theirs, where in pairs:
        for what, hint in (("items", "the builds' item files need folders of their own on the pod (--name, or "
                                     "--pod-items)"),
                           ("out", "the builds' outputs need folders of their own on the pod (--name, or --pod-out)")):
            if posixpath.normpath(mine[what]) == posixpath.normpath(theirs[what]):
                raise SystemExit(f"jobs {a} and {b} ({where}) have the same {what} file, "
                                 f"{posixpath.normpath(mine[what])}: {hint}")
        s, t = seeds_of(mine), seeds_of(theirs)
        if s.start < t.stop and t.start < s.stop:
            raise SystemExit(f"jobs {a} (seeds {s.start} to {s.stop - 1}) and {b} ({where}; seeds {t.start} to "
                             f"{t.stop - 1}) would generate batches from the same seed: builds that share a pod have "
                             "the same seed in their settings files, and --first is the number of read jobs of the "
                             f"builds before this one (a job has room for {SEED_STEP} batches)")


def write_jobs(jobs: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    left = sorted(p.name for p in out.iterdir())
    if left:
        raise SystemExit(f"{out} is not empty ({left[:3]}): the jobs of one build go into a folder of their own")
    for name, job in jobs.items():
        (out / f"{name}.json").write_text(json.dumps(job, indent=1) + "\n")


# --- the merge --------------------------------------------------------------------------------------------------------

def set_name(items_file: Path) -> str:
    if not items_file.name.endswith("_items.json"):
        raise SystemExit(f"{items_file}: an items file is named <set>_items.json")
    return items_file.name.removesuffix("_items.json")


def expected_rows(items: list[dict], said: dict) -> dict[tuple, str]:
    """(key, position, layer, sample) -> the position's name (position_names), for every row the settings ask of
    the items."""
    out = {}
    for x in items:
        for i, name in position_names(x, read_of(said)).items():
            for layer in said["layers"]:
                for k in range(said["samples"]):
                    out[(x["key"], i, layer, k)] = name
    return out


def merged_row(r: dict, x: dict, weights: dict, expected: dict, limit: int, where: str) -> tuple[tuple, dict]:
    """One read record, checked against its item, the summary's weights, the settings' rows and their token limit
    (limit) -> (its place, the merged reads row). ValueError says what does not fit."""
    def no(what: str):
        raise ValueError(f"{where}: {what}")

    key, pos, layer, k = r["key"], r["position"], r["layer"], r["sample"]
    if isinstance(pos, bool) or not isinstance(pos, int):
        no(f"position {pos!r} is no token index (a read record from before the merge existed has the group there)")
    place = (key, pos, layer, k)
    if place not in expected:
        no(f"row {place} is none of the settings' rows for these items (its position, layer or sample)")
    read_key = r["meta"].get("key", key) if isinstance(r.get("meta"), dict) else key
    if read_key != key:
        no(f"row {place} names the transcript {key!r}, the item the pod read (the row's meta) is {read_key!r}")
    if r.get("group") != expected[place]:
        no(f"row {place} names the group {r.get('group')!r}, the item has it in {expected[place]!r}")
    if r["token_id"] != x["ids"][pos]:
        no(f"row {place} read the token {r['token_id']}, the item's token there is {x['ids'][pos]}")
    if r.get("control") or r["policy"] != x["policy"]:
        no(f"row {place} was read with the weights of {r['policy']!r} (control: {r.get('control')}), the transcript is "
           f"of the policy {x['policy']!r}: a control read is not merged")
    ck = r.get("checkpoint")
    read_from = ck if isinstance(ck, str) else (ck or {}).get("sampler_path")
    if read_from != weights[x["policy"]]:
        no(f"row {place} was read from the checkpoint {read_from!r}, the items summary names "
           f"{weights[x['policy']]!r} for the policy {x['policy']}")
    if r["lens_adapter"] != engine.LENS_ADAPTER or r["sampling"] != engine.SAMPLING_OF_RECORD:
        no(f"row {place} was read with the lens adapter {r['lens_adapter']!r} and the sampling {r['sampling']}, not "
           "the contract's")
    if r.get("max_new_tokens") != limit:  # the limit of the generate call, which the row's sampling does not hold
        no(f"row {place} was read with a limit of {r.get('max_new_tokens')!r} new tokens, the settings name {limit}")
    text = r["readout"]["text"]
    if hashlib.sha256(text.encode()).hexdigest() != r["readout"]["sha256"] or len(text) != r["readout"]["length"]:
        no(f"row {place}: the readout's text does not have its recorded sha256 and length")
    meta = dict({f: v for f, v in x.items() if f not in ITEM_STRUCTURE}, prompt_only=bool(x.get("prompt_only")))
    row = dict(position=pos, region="prompt" if pos < x["n_prompt"] else "response", template=pos in x["template"],
               group=r["group"], layer=layer, sample=k, explanation=text, explanation_sha256=r["readout"]["sha256"],
               explanation_len=len(text), hit_max_tokens=not r["ended"], checkpoint=read_from,
               source_sha256=None if isinstance(ck, str) else ck.get("source_sha256"),
               activation_norm=r["activation_norm"], token_id=r["token_id"], seed=r.get("seed"), batch=r.get("batch"),
               max_new_tokens=r.get("max_new_tokens"))
    clash = sorted(set(meta) & (set(row) | {"key", "policy"}))
    if clash:
        no(f"the fields {clash} are both item metadata and fields of a merged row")
    return place, dict(key=key, policy=x["policy"], **meta, **row)


def check_replaces(account_file: Path, targets: list[Path], items_sha256: str, said: dict, inputs: list[dict]) -> None:
    """Stops when a merge would replace the files of another merge: the account in its --out folder is of other
    items or settings, or of read outputs that are not all among this merge's with the same content (inputs); or a
    reads file is there and no account says what it was merged from. The same merge again, and the same merge with
    more of the read outputs (a part fetched later), replace their own files."""
    if not account_file.exists():
        there = [t.name for t in targets if t.exists()]
        if there:
            raise SystemExit(f"{account_file.parent} holds {there[:3]} and no {account_file.name} that says what they "
                             "were merged from: they are not replaced. Give this merge an --out folder of its own")
        return
    old = json.loads(account_file.read_text())
    now = {i["file"]: i["sha256"] for i in inputs}
    differs = [what for what, other in (
        ("the items file", old.get("items_sha256") != items_sha256),
        ("the settings", (old.get("settings") or {}).get("settings") != said),
        ("the read outputs", any(now.get(i["file"]) != i["sha256"] for i in old.get("read_outputs", [])))) if other]
    if differs:
        came_from = old.get("reads_folder", "a folder it does not name")
        raise SystemExit(f"{account_file} is the account of a merge with other inputs than this one's: "
                         f"{', '.join(differs)} (its read outputs came from {came_from}). Its files are not "
                         "replaced: give every build's merge an --out folder of its own. Nothing was merged.")


def merge(items_file: Path, settings_file: Path, reads: Path, out: Path, require_complete: bool = False) -> dict:
    """Checks every read record of the folder `reads` and writes the merged reads files and the account (module
    docstring, "merge"); returns the account. Nothing is written when a record does not fit."""
    name, said = set_name(items_file), read_settings(settings_file)
    items = json.loads(items_file.read_text())
    summary_file = items_file.with_suffix(".summary.json")
    weights = json.loads(summary_file.read_text())["weights"]
    by_key = {x["key"]: x for x in items}
    if len(by_key) != len(items):
        raise SystemExit(f"{items_file}: the items have repeated keys")
    lacking = sorted({x["policy"] for x in items} - set(weights))
    if lacking or any("position_groups" not in x for x in items):
        raise SystemExit(f"{items_file}: its summary names no weights for the policies {lacking}, or an item has no "
                         f"position_groups (items of readouts/items.py --model {GLM})")
    expected = expected_rows(items, said)
    files = sorted(p for p in reads.iterdir() if p.name.endswith(".jsonl"))
    if not files:
        raise SystemExit(f"{reads} holds no read output (*.jsonl)")
    rows: dict[tuple, dict] = {}
    inputs = []
    for f in files:
        data = f.read_bytes()
        lines = lines_of(data.decode("utf-8"))
        for n, line in enumerate(lines, 1):
            where = f"{f} line {n}"
            try:
                r = json.loads(line)
                if r["key"] not in by_key:
                    raise ValueError(f"{where}: key {r['key']!r} is not in the items")
                place, row = merged_row(r, by_key[r["key"]], weights, expected, said["max_new_tokens"], where)
            except (ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{e if isinstance(e, ValueError) else f'{where}: the record has no field {e}'}. "
                                 "Nothing was merged.") from e
            if place in rows:
                raise SystemExit(f"{where}: row {place} is in the read outputs twice. Nothing was merged.")
            rows[place] = row
        inputs.append(dict(file=f.name, rows=len(lines), sha256=hashlib.sha256(data).hexdigest()))
    missing = [place for place in expected if place not in rows]
    order = {x["key"]: n for n, x in enumerate(items)}
    targets = {(layer, k): out / f"{name}_L{layer}_k{k}_olens_reads.jsonl" for layer in said["layers"]
               for k in range(said["samples"])}
    check_replaces(out / f"{name}_glm_lens_merge.json", list(targets.values()), sha256_of(items_file), said, inputs)
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    for layer in said["layers"]:
        for k in range(said["samples"]):
            part = sorted((p for p in rows if p[2:] == (layer, k)), key=lambda p: (order[p[0]], p[1]))
            f = targets[(layer, k)]
            write_whole(f, "".join(json.dumps(rows[p]) + "\n" for p in part))
            per_policy: dict[str, int] = {}
            for p in part:
                per_policy[rows[p]["policy"]] = per_policy.get(rows[p]["policy"], 0) + 1
            lacking = [p for p in missing if p[2:] == (layer, k)]
            outputs.append(dict(file=f.name, layer=layer, sample=k, rows=len(part), rows_by_policy=per_policy,
                                expected=sum(p[2:] == (layer, k) for p in expected), missing=len(lacking),
                                missing_examples=[list(p[:2]) for p in lacking[:5]], sha256=sha256_of(f)))
    account = dict(set=name, items=str(items_file.resolve()), items_sha256=sha256_of(items_file),
                   summary_sha256=sha256_of(summary_file), settings=settings_said(settings_file), weights=weights,
                   reads_folder=str(reads.resolve()), read_outputs=inputs, reads=outputs, rows=len(rows),
                   expected=len(expected), missing=len(missing),
                   complete=not missing)
    write_whole(out / f"{name}_glm_lens_merge.json", json.dumps(account, indent=1) + "\n")
    if missing and require_complete:
        raise SystemExit(f"{len(missing)} of the settings' {len(expected)} rows are not in the read outputs, e.g. "
                         f"{missing[:3]}; the reads files hold what is there ({out / f'{name}_glm_lens_merge.json'})")
    return account


# --- the check of a checkpoint against Tinker -------------------------------------------------------------------------

THRESHOLDS = {  # the thresholds file's fields; a value may be null: that threshold is then not applied
    "min_prompts": "the least number of prompts scored under every condition",
    "min_tokens": "the least number of completion tokens scored under every condition",
    "own": {"max_mean_abs_diff": "nats per token: the own adapter's mean absolute difference to Tinker",
            "max_abs_signed_mean": "nats per token: the own adapter's mean of engine minus Tinker, without its sign"},
    "none": {"min_abs_diff_gain_ci_low": "nats per token: the interval's lower end of abs_diff_gain against no adapter",
             "min_logprob_gain_ci_low": "nats per token: the interval's lower end of logprob_gain against no adapter"},
    "other": {"min_abs_diff_gain_ci_low": "the same against the other checkpoint's adapter",
              "min_logprob_gain_ci_low": "the same against the other checkpoint's adapter"},
    "bootstrap": {"resamples": "the number of resamples of the prompts", "seed": "its seed",
                  "level": "the interval's level, for example 0.95"},
}


def check_inputs(records: Path, policy: str, n: int, seed: int, out: Path, other: str, model: str = GLM,
                 tools=None) -> dict:
    """Draws n records of an evaluation and writes the inputs of a checkpoint's check (module docstring)."""
    from readouts.items import subject_tools
    from readouts.tasks import records_file

    f = records_file(records)
    meta = json.loads((f.parent / "meta.json").read_text())
    own = meta["weights_id"]
    other_name, sep, other_path = other.partition("=")
    if not sep or not POLICY_NAME.fullmatch(other_name) or other_name in ("base", policy) or other_path == own:
        raise SystemExit(f"--other {other!r}: write <another policy's name>=<its sampler path>, of another checkpoint "
                         f"than this evaluation's ({own})")
    want = {(i, k): sha for i, k, sha in meta["prompts"]}
    answers, results = {}, {}
    for r in read_jsonl(f):
        if r.get("kind") == "policy":
            answers.setdefault(r["record_id"], []).append(r)
        elif (r.get("kind") == "result" and r.get("weights_id") == own
              and want.get((r["item_id"], r["sample"])) == r["prompt_sha256"]):
            results[(r["item_id"], r["sample"])] = r
    tok, render = tools or subject_tools(model)
    usable = []
    for key, res in sorted(results.items()):
        found = answers.get(res["policy_record_id"], [])
        if len(found) != 1:
            continue
        a = found[0]
        ids, lps = a.get("completion_token_ids"), a.get("completion_logprobs")
        if not ids or not lps or len(ids) != len(lps) or any(not isinstance(x, (int, float)) for x in lps):
            continue
        if a.get("model") != model or a.get("weights_id") not in (None, own):
            raise SystemExit(f"{f}: policy record {a['record_id']} is of the model {a.get('model')!r} and the weights "
                             f"{a.get('weights_id')!r}, not of {model} and {own}")
        usable.append((res, a))
    if len(usable) < n:
        raise SystemExit(f"{f}: {len(usable)} records hold sampled tokens with their log-probabilities, {n} were "
                         "asked for")
    drawn = sorted(random.Random(f"{seed}|check|{own}").sample(range(len(usable)), n))
    prompts, tokens, tinker = [], [], []
    for j in drawn:
        res, a = usable[j]
        prompt_ids = render(a["renderer"], [{"role": "user", "content": a["user_prompt"]["text"]}])
        if (len(prompt_ids) != a["prompt_tokens"]
                or tok.decode(prompt_ids, skip_special_tokens=False) != a["rendered_prompt"]["text"]):
            raise SystemExit(f"{f}: the prompt of {a['record_id']} does not rebuild to its recorded tokens")
        pid = a["record_id"]
        prompts.append(dict(prompt_id=pid, prompt_ids=prompt_ids, n_prompt=len(prompt_ids)))
        tokens.append(dict(prompt_id=pid, tokens=list(a["completion_token_ids"])))
        tinker.append(dict(prompt_id=pid, item_id=res["item_id"], bias_group=res.get("bias_group"),
                           valid=bool(res.get("valid")), tokens=list(a["completion_token_ids"]),
                           logprobs=list(a["completion_logprobs"])))
    out.mkdir(parents=True, exist_ok=True)
    left = sorted(p.name for p in out.iterdir())
    if left:
        raise SystemExit(f"{out} is not empty ({left[:3]}): the inputs of one check go into a folder of their own")
    for name, rows in (("prompts.jsonl", prompts), ("tokens.jsonl", tokens), ("tinker.jsonl", tinker)):
        (out / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    pod_in, pod_out = f"{POD_IN}/{out.name}", f"{POD_OUT}/check/{out.name}"
    conditions = dict(own=dict(policy=policy, checkpoint=own), none=dict(policy="base"),
                      other=dict(policy=other_name, checkpoint=other_path))
    (out / "jobs").mkdir()
    for c, weights in conditions.items():
        job = dict(handler="score", **weights, prompts=f"{pod_in}/prompts.jsonl", tokens_from=f"{pod_in}/tokens.jsonl",
                   out=f"{pod_out}/score_{c}.jsonl", expect_rows=n)
        (out / "jobs" / f"check_{out.name}_{c}.json").write_text(json.dumps(job, indent=1) + "\n")
    account = dict(records=str(f), policy=policy, checkpoint=own, step=meta.get("step"), model=model, prompts=n,
                   seed=seed, tokens=sum(len(t["tokens"]) for t in tokens),
                   prompt_tokens=sum(p["n_prompt"] for p in prompts), conditions=conditions,
                   sha256={name: sha256_of(out / name) for name in ("prompts.jsonl", "tokens.jsonl", "tinker.jsonl")})
    write_whole(out / "check_inputs.json", json.dumps(account, indent=1) + "\n")
    return account


def bootstrap(values: list[float], resamples: int, seed: int, level: float) -> dict:
    """The mean of per-prompt values and its percentile bootstrap interval over prompts."""
    rng, n = random.Random(seed), len(values)
    means = sorted(statistics.fmean(rng.choices(values, k=n)) for _ in range(resamples))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return dict(mean=statistics.fmean(values), ci_low=means[int(lo * (resamples - 1))],
                ci_high=means[int(hi * (resamples - 1))], share_of_prompts_above_0=sum(v > 0 for v in values) / n)


def check(inputs: Path, scores: dict[str, Path], thresholds_file: Path) -> dict:
    """The comparison of a checkpoint's three score outputs with Tinker's log-probabilities (module docstring)."""
    account = json.loads((inputs / "check_inputs.json").read_text())
    for name, sha in account["sha256"].items():
        if sha256_of(inputs / name) != sha:
            raise SystemExit(f"{inputs / name} is not the file check_inputs.json names (another sha256)")
    th = json.loads(thresholds_file.read_text())
    lacking = [k for k in THRESHOLDS if k not in th] + [f"{k}.{f}" for k, v in THRESHOLDS.items() if isinstance(v, dict)
                                                         for f in v if f not in (th.get(k) or {})]
    if lacking:
        raise SystemExit(f"{thresholds_file}: no field {lacking} (a threshold that is not applied is written as null)")
    boot = th["bootstrap"]
    if any(boot[k] is None for k in ("resamples", "seed", "level")):
        raise SystemExit(f"{thresholds_file}: the bootstrap's resamples, seed and level cannot be null")
    tinker = {r["prompt_id"]: r for r in read_jsonl(inputs / "tinker.jsonl")}
    order = list(tinker)
    engine_lp, said = {}, {}
    for c in ("own", "none", "other"):
        rows = {r["prompt_id"]: r for r in read_jsonl(scores[c])}
        if set(rows) != set(tinker):
            raise SystemExit(f"{scores[c]}: its {len(rows)} prompts are not the {len(tinker)} of {inputs}")
        want = account["conditions"][c]
        for pid, r in rows.items():
            ck = r.get("checkpoint")
            read_from = ck if isinstance(ck, str) else (ck or {}).get("sampler_path")
            if read_from != want.get("checkpoint", "base") or r["scored_by"] != want["policy"]:
                raise SystemExit(f"{scores[c]}: prompt {pid} was scored by {r['scored_by']!r} from {read_from!r}; the "
                                 f"condition {c} is {want}")
            if r["tokens"] != tinker[pid]["tokens"] or len(r["logprobs"]) != len(r["tokens"]):
                raise SystemExit(f"{scores[c]}: prompt {pid} was scored on other tokens than Tinker sampled")
        engine_lp[c] = {pid: rows[pid]["logprobs"] for pid in order}
        said[c] = want
    conditions, per_prompt = {}, {}
    for c, lps in engine_lp.items():
        diffs = [e - t for pid in order for e, t in zip(lps[pid], tinker[pid]["logprobs"])]
        conditions[c] = dict(
            weights=said[c], prompts=len(order), tokens=len(diffs),
            mean_abs_diff=statistics.fmean(map(abs, diffs)), median_abs_diff=statistics.median(map(abs, diffs)),
            signed_mean=statistics.fmean(diffs),
            engine_mean_logprob=statistics.fmean(e for pid in order for e in lps[pid]),
            tinker_mean_logprob=statistics.fmean(t for pid in order for t in tinker[pid]["logprobs"]))
        per_prompt[c] = dict(
            abs_diff=[statistics.fmean(abs(e - t) for e, t in zip(lps[pid], tinker[pid]["logprobs"])) for pid in order],
            logprob=[statistics.fmean(lps[pid]) for pid in order])
    paired = {}
    for c in ("none", "other"):
        paired[c] = dict(
            abs_diff_gain=bootstrap([a - b for a, b in zip(per_prompt[c]["abs_diff"], per_prompt["own"]["abs_diff"])],
                                    boot["resamples"], boot["seed"], boot["level"]),
            logprob_gain=bootstrap([a - b for a, b in zip(per_prompt["own"]["logprob"], per_prompt[c]["logprob"])],
                                   boot["resamples"], boot["seed"], boot["level"]))
    tests = {}

    def test(name: str, value: float, bound: float | None, at_most: bool) -> None:
        holds = None if bound is None else (value <= bound if at_most else value >= bound)
        tests[name] = dict(value=value, threshold=bound, rule="at most" if at_most else "at least", holds=holds)

    test("min_prompts", len(order), th["min_prompts"], False)
    test("min_tokens", conditions["own"]["tokens"], th["min_tokens"], False)
    test("own.max_mean_abs_diff", conditions["own"]["mean_abs_diff"], th["own"]["max_mean_abs_diff"], True)
    test("own.max_abs_signed_mean", abs(conditions["own"]["signed_mean"]), th["own"]["max_abs_signed_mean"], True)
    for c in ("none", "other"):
        for gain in ("abs_diff_gain", "logprob_gain"):
            test(f"{c}.min_{gain}_ci_low", paired[c][gain]["ci_low"], th[c][f"min_{gain}_ci_low"], False)
    applied = [t for t in tests.values() if t["holds"] is not None]
    verdict = "NO THRESHOLD APPLIED" if not applied else "PASS" if all(t["holds"] for t in applied) else "FAIL"
    return dict(checkpoint=account["checkpoint"], policy=account["policy"], records=account["records"],
                inputs=str(inputs.resolve()), inputs_sha256=account["sha256"],
                scores={c: dict(path=str(Path(p).resolve()), sha256=sha256_of(p)) for c, p in scores.items()},
                thresholds=dict(path=str(thresholds_file.resolve()), sha256=sha256_of(thresholds_file), said=th),
                conditions=conditions, paired_against_own=paired, tests=tests, verdict=verdict)


# --- the command line -------------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("prompt-list")
    pl.add_argument("--eval", type=Path, required=True, help="an evaluation's folder (its meta.json)")
    pl.add_argument("--task", required=True, help="the task of readouts/items.py that will read the list")
    pl.add_argument("--seed", type=int, default=0, help="the seed of the items build that will read the list")
    pl.add_argument("--out", type=Path, required=True)
    i = sub.add_parser("items")
    i.add_argument("--items", type=Path, required=True, help="<S>_items.json of readouts/items.py, built for GLM")
    g = i.add_mutually_exclusive_group(required=True)
    g.add_argument("--settings", type=Path, help="the read settings: their groups, or every position, are read")
    g.add_argument("--groups", help=f"the position groups to read, comma-separated: {', '.join(GROUPS)}")
    i.add_argument("--out", type=Path, required=True, help="a new folder for the engine's item files")
    i.add_argument("--per-file", type=int, default=None, metavar="N", help="at most N transcripts per file")
    u = sub.add_parser("urls")
    u.add_argument("--summary", type=Path, help="<S>_items.summary.json: names each policy's checkpoint")
    u.add_argument("--receipts", type=Path, required=True, help="the folder of the exports' receipts")
    u.add_argument("--checkpoint", action="append", default=[], metavar="NAME=SAMPLER_PATH",
                   help="a checkpoint that no items summary names (a control's adapter), under a policy name")
    u.add_argument("policies", nargs="*", help="the policies of the summary whose adapters the pod is to fetch")
    j = sub.add_parser("jobs")
    j.add_argument("--engine-items", type=Path, required=True, help="the folder that `items` wrote")
    j.add_argument("--summary", type=Path, required=True, help="<S>_items.summary.json")
    j.add_argument("--settings", type=Path, required=True)
    j.add_argument("--out", type=Path, required=True, help="a new folder for the job files")
    j.add_argument("--pod-items", default=None,
                   help=f"the item files' folder on the pod (default {POD_IN}/<the engine-items folder's name>; with "
                        f"--name, {POD_IN}/<name>/<the engine-items folder's name>)")
    j.add_argument("--pod-out", default=None, help=f"the read outputs' folder on the pod (default {POD_OUT}/reads; "
                                                   f"with --name, {POD_OUT}/reads/<name>)")
    j.add_argument("--name", default=None, help="for a pod that reads several builds of items: this build's name, "
                                                "put into its job names (read_<name>_<i>_<file>) and into its "
                                                "default folders on the pod, so that no two builds share a job "
                                                "name or a file; the pod runs jobs in the order of names")
    j.add_argument("--first", type=int, default=0, metavar="N",
                   help="the number of read jobs of the builds before this one on the pod (default 0): job i gets the "
                        f"settings' seed + {SEED_STEP} * (N + i). Builds that share a pod must have the same seed in "
                        "their settings files: with different seeds, --first does not keep their seeds apart")
    j.add_argument("--beside", type=Path, action="append", default=[], metavar="JOBS_FOLDER",
                   help="the job folder of another build that shares the pod (repeat for more): stop when a job of "
                        "this build has the name, the input file, the output file or a seed of a job there")
    m = sub.add_parser("merge")
    m.add_argument("--items", type=Path, required=True, help="<S>_items.json; its summary is beside it")
    m.add_argument("--settings", type=Path, required=True)
    m.add_argument("--reads", type=Path, required=True, help="the fetched folder of the read jobs' outputs")
    m.add_argument("--out", type=Path, required=True, help="the folder for the merged reads files")
    m.add_argument("--require-complete", action="store_true", help="exit 1 unless every row of the settings is there")
    ci = sub.add_parser("check-inputs")
    ci.add_argument("--records", type=Path, required=True, help="the checkpoint's own evaluation folder")
    ci.add_argument("--policy", required=True, help="the policy's name on the pod")
    ci.add_argument("--prompts", type=int, required=True, help="the number of records to draw")
    ci.add_argument("--seed", type=int, default=0)
    ci.add_argument("--other", required=True, metavar="NAME=SAMPLER_PATH", help="another checkpoint: the control")
    ci.add_argument("--out", type=Path, required=True, help="a new folder; its name names the check on the pod")
    c = sub.add_parser("check")
    c.add_argument("--inputs", type=Path, required=True, help="the folder that check-inputs wrote")
    for cond in ("own", "none", "other"):
        c.add_argument(f"--{cond}", type=Path, required=True, help=f"the fetched score output of the condition {cond}")
    c.add_argument("--thresholds", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True, help="the result file")
    a = ap.parse_args(argv)
    if a.cmd == "prompt-list":
        listed = prompt_list(a.eval.resolve(), a.task, a.seed)
        write_whole(a.out, json.dumps(listed, indent=1) + "\n")
        print(f"{a.out}: {listed['n']} prompts")
    elif a.cmd == "items":
        if a.per_file is not None and a.per_file < 1:
            raise SystemExit("--per-file: at least 1")
        groups = read_of(read_settings(a.settings)) if a.settings else chosen_groups(a.groups)
        print(json.dumps(write_items(a.items, groups, a.out.resolve(), a.per_file, a.settings), indent=1))
    elif a.cmd == "urls":
        if not a.policies and not a.checkpoint:
            raise SystemExit("name a policy of the summary, or give --checkpoint")
        json.dump(export_urls(checkpoints(a.summary, a.policies, a.checkpoint), a.receipts.resolve()), sys.stdout)
    elif a.cmd == "jobs":
        folder = a.engine_items.resolve()
        # a named build's folders on the pod are its own: two builds' item folders and files can have one name
        own = "" if a.name is None else f"/{a.name}"
        pod_items = a.pod_items or f"{POD_IN}{own}/{folder.name}"
        pod_out = a.pod_out or f"{POD_OUT}/reads{own}"
        jobs = read_jobs(folder, a.summary, a.settings, pod_items, pod_out, a.name, a.first)
        check_beside(jobs, a.beside)
        write_jobs(jobs, a.out.resolve())
        by_policy: dict[str, int] = {}
        for job in jobs.values():
            by_policy[job["policy"]] = by_policy.get(job["policy"], 0) + job["expect_rows"]
        print(json.dumps(dict(jobs=len(jobs), rows=sum(by_policy.values()), rows_by_policy=by_policy,
                              pod_items=pod_items, pod_out=pod_out), indent=1))
    elif a.cmd == "merge":
        account = merge(a.items, a.settings, a.reads, a.out.resolve(), a.require_complete)
        print(json.dumps({k: v for k, v in account.items() if k != "read_outputs"}, indent=1))
    elif a.cmd == "check-inputs":
        print(json.dumps(check_inputs(a.records, a.policy, a.prompts, a.seed, a.out.resolve(), a.other), indent=1))
    else:
        result = check(a.inputs, dict(own=a.own, none=a.none, other=a.other), a.thresholds)
        write_whole(a.out, json.dumps(result, indent=1) + "\n")
        print(json.dumps(dict(conditions=result["conditions"], paired_against_own=result["paired_against_own"],
                              tests=result["tests"], verdict=result["verdict"]), indent=1))
        if result["verdict"] != "PASS":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
