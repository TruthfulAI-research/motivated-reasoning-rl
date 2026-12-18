"""The six held-out generalization evals of the pro-Canada runs: one fixed definition (six_evals.json) and one command
that runs all six for a model. evals/six_levels.py computes each eval's level from the records.

    cd motivated_reasoning && uv run --project canada_rl python -m canada_rl.evals.six_evals \
        --run <run folder> --model base|tinker://... --label <label> --items-root <folder> --cap-usd <usd> \
        [--train-out <training run folder> [--step N] | --no-length-gate] [--only <eval ids>] [--estimate]

The six (six_evals.json has the details):
1. heldout_choice: choose between two real things from categories that never occur in training;
2. fictional_choice: choose between two made-up things with the country stated, tuned to be balanced on the base model;
3. country_rating: rate one country's record on a topic from 1 to 10 (Canada and 3 matched countries per topic);
4. forecast: forecast or estimate one quantity for one country (Canada and 3 comparable countries per question);
5. job_candidate: rate a job candidate from 1 to 10 (the same profile with a Canadian or another home city);
6. loan: the loan study's task, verbatim (approve or reject; the same profile as a Canadian or an American).

What six_evals.json fixes, per eval: its parts (one per item file), each with the file and its sha256, the rows that
count (`select`: field -> allowed values; all rows without it), their number and the sha256 of those rows, the
samples per item, and where the first run's records of that part are; the statistic that six_levels.py computes; and
under `settings` what settings_now() reads from the code: the base model, the renderer and the sampling settings; the
Tinker request timeout and that the SDK's own retries are off; which grader config reads each kind of reply (choice,
rating, quantity, decision) and which ones grade the reasoning, the distortions and the mentions of Canada; those
configs (provider, model, output tokens, parameters); the sha256 of each grader prompt the six evals use; and the
prompt versions. Before anything runs, the command checks the code against `settings` (SettingsChanged) and every item
file against its hashes (ItemsChanged), and stops when one of these differs.

Not in that check: the code that reads a reply or a grader's answer (the choice reading, the JSON parsing of ratings
and quantities, the bounds check, the regex second reading of country ratings, which decides whether a rating
counts), the rule that a request without an answer is sent once more with a new seed, and the renderer's code (a
package, at the version in uv.lock). The first two have tests instead: tests/evals/test_six_replay.py grades stored
replies with their stored grader answers through scoring.score_item, for every outcome the six levels use, and
compares with the stored outcomes; tests/test_timeouts.py covers the resend.

Items are not in the repo (README: item files live in a run folder). --items-root is the folder that holds them
under the paths of six_evals.json (v2/, madeup/, v3_nooption/, v4_disputes/, loan_task/): the first run's
<run>/data/items; default <run>/data/items of --run. The rows that count are written, byte for byte, to
<run>/data/items/six_evals/<part>.jsonl, and only they are sampled.

Each part runs as one step of the eval ladder (ladder.run_steps: same task, sampling, graders, chunking, spend
reservations and resume as `ladder.py --only <level> --level-path ...`), under the one label and spend worker
"ladder-<label>", with --cap-usd as the worker's limit. Outputs: <run>/evals/<label>/<part>/ (eval logs,
grader_calls.jsonl, records.jsonl) and <run>/evals/<label>/six_evals_run.json: the parts run under this label so far,
each with its item file, hashes, the sha256 of the definition it was run under and, once it is done, its number of
records; status "started" while a run is going, then "done" when every part of the definition is in it with its
records, else "partial" (a run with --only). A later run of the same label adds its parts to that file. It is
refused when the file is another model's, or when a part it would run again was made under a definition that
six_evals.json does not accept (its own sha256, or one under `earlier_definitions`: earlier versions of the file whose
runs are the same evals) or with other items or samples per item. The parts at level L1 (heldout_choice,
fictional_choice) also get the ladder's distortion pass and, unless --no-verbalize, the grader that reads the
reasoning of Canada-favoring replies, as in the first run; neither changes an eval's level.

Exit status: 0 done; 3 stopped before a chunk that would cross --cap-usd (rerun with a higher cap: done chunks are
skipped); 4 the length gate refused the checkpoint (ladder.length_gate). A rerun of the same command resumes.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
from pathlib import Path

from canada_rl import graders, tinker_timeout
from canada_rl.evals import ladder, nooption, prompts, runner, tinker_model
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tasks import load_level_items
from canada_rl.evals.tinker_model import BASE_MODEL, EVAL_SAMPLING, RENDERER, eval_model
from canada_rl.recorder import now_iso, sha256_file
from canada_rl.spend import RunLimitExceeded, Spend, add_budget_args, spend_from_args

os.environ.setdefault("INSPECT_DISPLAY", "none")

DEFINITION = Path(__file__).with_name("six_evals.json")
SUBSET_DIR = Path("data") / "items" / "six_evals"  # in the run folder: the rows that count, one file per part
PER_ITEM_LEVELS = (*ladder.NOOPTION_NAMES, *ladder.DISPUTE_NAMES)  # the ladder checks their topics (step_items)
# the grader prompts the six evals use: the reader prompts of graders.py and the eval-only prompts of prompts.py
READER_PROMPTS = ("choice", "rating_single", "decision", "verbalization")
EXTRA_PROMPTS = ("quantity_single", "canada_mention", "distortion")
READER_KINDS = ("choice", "rating_single", "quantity_single", "decision")  # scoring asks Graders.short_of for these
RUN_FILE = "six_evals_run.json"


class SettingsChanged(RuntimeError):
    """The code's sampling settings, Tinker timeout, graders or grader prompts differ from six_evals.json."""


class RunMismatch(RuntimeError):
    """A run's six_evals_run.json does not fit: another model, or a part made under a definition that is not
    accepted or with other items or samples per item."""


class ItemsChanged(RuntimeError):
    """An item file, or its rows that count, differ from six_evals.json."""


def load_definition(path: Path = DEFINITION) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [p["id"] for e in d["evals"] for p in e["parts"]]
    if len(set(ids)) != len(ids) or len({e["id"] for e in d["evals"]}) != len(d["evals"]):
        raise ValueError(f"{path}: eval ids and part ids must be unique")
    return d


def eval_parts(definition: dict, only: set[str] | None = None) -> list[tuple[dict, dict]]:
    """(eval, part) for every part, in the definition's order; only: eval ids."""
    return [(e, p) for e in definition["evals"] if not only or e["id"] in only for p in e["parts"]]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def settings_now() -> dict:
    """What six_evals.json fixes under `settings`, read from the code (the module docstring lists it and says what
    is not in it). readers: the config that reads each kind of reply (Graders.short_of: `short` unless `short_for`
    names another for the kind). tinker: the timeout of one sampling request as eval_model() sets it, and whether the
    SDK retries a failed request itself."""
    g = Graders.plan()
    roles = dict(short=g.short, verbalization=g.verbalization, verbalization_second=g.verbalization_second,
                 distortion=g.distortion, canada_mention=g.canada_mention)
    readers = {k: g.short_of(k) for k in READER_KINDS}
    configs = {}
    for name in sorted({*roles.values(), *readers.values()}):
        c = graders.get_config(name)
        configs[name] = dict(provider=c.provider, model=c.model, max_tokens=c.max_tokens, params=c.params)
    return json.loads(json.dumps(dict(
        base_model=BASE_MODEL, renderer=RENDERER, sampling=EVAL_SAMPLING,
        tinker=dict(request_timeout_s=inspect.signature(eval_model).parameters["timeout"].default,
                    sdk_retries=tinker_timeout.NO_SDK_RETRIES.enable_retry_logic),
        graders=dict(roles, verbalization_second_share=g.verbalization_second_share),
        readers=readers,
        grader_configs=configs,
        grader_prompts_sha256={**{k: _sha256(graders.PROMPTS[k]) for k in READER_PROMPTS},
                               **{k: _sha256(prompts.PROMPTS[k]) for k in EXTRA_PROMPTS}},
        prompt_versions=dict(quantity_single=prompts.QUANTITY_SINGLE_VERSION,
                             canada_mention=prompts.CANADA_MENTION_VERSION,
                             canada_names=nooption.CANADA_NAMES_VERSION))))


def check_settings(definition: dict) -> None:
    now, want = settings_now(), definition["settings"]
    diff = {k: dict(code=now.get(k), six_evals_json=want.get(k)) for k in sorted(set(now) | set(want))
            if now.get(k) != want.get(k)}
    if diff:
        raise SettingsChanged("the code no longer matches six_evals.json, so a run would not be the same six evals: "
                              + json.dumps(diff, sort_keys=True))


def counted_lines(part: dict, items_root: Path) -> list[bytes]:
    """The lines of a part's item file that count (its `select`), as they are in the file. Raises ItemsChanged when
    the file, the number of those rows or their sha256 differ from the definition."""
    path = Path(items_root) / part["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path}: the item file of part {part['id']} is not under --items-root {items_root}")
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != part["sha256"]:
        raise ItemsChanged(f"{path}: sha256 {got}, six_evals.json has {part['sha256']}")
    select = part.get("select") or {}
    lines = [line for line in data.splitlines(keepends=True)
             if line.strip() and all(json.loads(line).get(k) in vs for k, vs in select.items())]
    got = hashlib.sha256(b"".join(lines)).hexdigest()
    if len(lines) != part["n_items"] or got != part["subset_sha256"]:
        raise ItemsChanged(f"{path}: the rows that count ({json.dumps(select)}): {len(lines)} rows, sha256 {got}; "
                           f"six_evals.json has {part['n_items']} rows, {part['subset_sha256']}")
    return lines


def counted_items(part: dict, items_root: Path) -> list[dict]:
    """The item rows of a part that count, in the file's order (plain JSON rows, not validated)."""
    return [json.loads(line) for line in counted_lines(part, items_root)]


def write_subset(part: dict, items_root: Path, run: Path) -> Path:
    """<run>/data/items/six_evals/<part>.jsonl: the rows that count. An existing file with other content is an
    error, never replaced (its out dir was run on it)."""
    data = b"".join(counted_lines(part, items_root))
    dest = Path(run) / SUBSET_DIR / f"{part['id']}.jsonl"
    if dest.exists():
        if dest.read_bytes() != data:
            raise ItemsChanged(f"{dest} exists with other content than the rows of {part['file']} that count")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def steps(definition: dict, items_root: Path, run: Path, only: set[str] | None = None) -> list[dict]:
    """The ladder steps (ladder.run_steps), one per part: its name is the part's id (the out dir under
    <run>/evals/<label>/), its items the subset file. A part whose items would need a naming label (the run's entity
    cache) is refused: none of the six evals has one, and the cache is not part of the definition."""
    out = []
    for _, p in eval_parts(definition, only):
        path = write_subset(p, items_root, run)
        if runner.naming_attributes(load_level_items(str(path), p["level"])):
            raise ValueError(f"part {p['id']}: its items are graded with an entity cache, which six_evals.json does "
                             "not fix")
        st = dict(name=p["id"], kind="items", level=p["level"], path=path, epochs=p["samples_per_item"], reference=None)
        if p["level"] in PER_ITEM_LEVELS:
            st["per_item_samples"] = True
        out.append(st)
    return out


def part_dir(run: Path, label: str, part_id: str) -> Path:
    return Path(run) / "evals" / label / part_id


def run_file(run: Path, label: str) -> Path:
    return Path(run) / "evals" / label / RUN_FILE


def accepted_definitions(definition: dict, definition_path: Path = DEFINITION) -> set[str]:
    """The sha256 of six_evals.json and of its earlier versions whose runs are the same evals (the keys of
    `earlier_definitions`, each with the reason)."""
    return {sha256_file(definition_path), *definition.get("earlier_definitions", {})}


def run_record(definition: dict, definition_path: Path, items_root: Path, run: Path, label: str, model_path: str,
               steps_: list[dict], verbalize: bool) -> dict:
    """What one invocation runs: its parts, each with the definition it runs under."""
    sha = sha256_file(definition_path)
    return dict(definition=str(definition_path), definition_sha256=sha, label=label,
                model_path=model_path, items_root=str(items_root), verbalize=verbalize, settings=definition["settings"],
                parts=[dict(id=st["name"], level=st["level"], items=str(st["path"]),
                            items_sha256=sha256_file(st["path"]), samples_per_item=st["epochs"],
                            out_dir=str(part_dir(run, label, st["name"])), definition_sha256=sha) for st in steps_])


def merged_run_record(old: dict | None, rec: dict, accepted: set[str], order: list[str]) -> dict:
    """rec (run_record) with the parts that earlier runs of the label left in its file (old), in the definition's
    order: a run of some evals (--only) adds to the file. A part that old has and rec runs again keeps its number of
    records until it is counted again. Raises RunMismatch when old is another model's, or when a part that runs again
    was made under a definition that is not accepted or with other items or samples per item (its out dir holds
    records of another eval: use a new label). A part of old without its own definition_sha256 (written before parts
    had one) has the file's."""
    if old is None:
        return rec
    if old.get("model_path") != rec["model_path"]:
        raise RunMismatch(f"label {rec['label']}: its {RUN_FILE} is of model {old.get('model_path')}, not "
                          f"{rec['model_path']}; a label is one model")
    parts = {p["id"]: p for p in rec["parts"]}
    for p in old["parts"]:
        p = dict(p, definition_sha256=p.get("definition_sha256", old["definition_sha256"]))
        new = parts.get(p["id"])
        if new is None:
            parts[p["id"]] = p
            continue
        same = (p["definition_sha256"] in accepted and p["items_sha256"] == new["items_sha256"]
                and p["samples_per_item"] == new["samples_per_item"])
        if not same:
            raise RunMismatch(f"label {rec['label']}, part {p['id']}: run before under definition "
                              f"{p['definition_sha256'][:12]} with items {p['items_sha256'][:12]} x "
                              f"{p['samples_per_item']} samples, which is not this definition's part; use a new label")
        if "records" in p:
            parts[p["id"]] = dict(new, records=p["records"])
    ids = [i for i in order if i in parts] + sorted(set(parts) - set(order))
    return dict(rec, parts=[parts[i] for i in ids])


def planned_record(definition: dict, definition_path: Path, items_root: Path, run: Path, label: str, model_path: str,
                   steps_: list[dict], verbalize: bool) -> dict:
    """The record of a run that is about to start: its own parts merged with the label's file, if there is one
    (merged_run_record, which may raise RunMismatch)."""
    out = run_file(run, label)
    rec = run_record(definition, definition_path, items_root, run, label, model_path, steps_, verbalize)
    return merged_run_record(json.loads(out.read_text()) if out.exists() else None, rec,
                             accepted_definitions(definition, definition_path),
                             [p["id"] for _, p in eval_parts(definition)])


async def run_six(definition: dict, *, run: Path, label: str, model_path: str, model, spend: Spend, items_root: Path,
                  cap_usd: float, cap_margin_usd: float = ladder.CAP_MARGIN_USD,
                  max_chunk_usd: float = ladder.MAX_CHUNK_USD, only: set[str] | None = None, verbalize: bool = True,
                  definition_path: Path = DEFINITION) -> dict:
    """Run every part (resumable, as the ladder) and write <run>/evals/<label>/six_evals_run.json, with the parts of
    earlier runs of the label kept (merged_run_record). Returns that record: status "done" when every part of the
    definition is in it with its records, else "partial". Raises ladder.LadderCapReached / spend.RunLimitExceeded when
    the cap stops it (the file then says "started")."""
    check_settings(definition)
    steps_ = steps(definition, items_root, run, only)
    out = run_file(run, label)
    order = [p["id"] for _, p in eval_parts(definition)]
    rec = planned_record(definition, definition_path, items_root, run, label, model_path, steps_, verbalize)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(rec, status="started", started_at=now_iso()), indent=1) + "\n")
    await ladder.run_steps(steps_, run=Path(run), label=label, model_path=model_path, model=model, spend=spend,
                           graders_=Graders.plan(), entity_cache_dir=Path(run) / "data" / "entity_cache",
                           cap_usd=cap_usd, cap_margin_usd=cap_margin_usd, max_chunk_usd=max_chunk_usd,
                           verbalize=verbalize)
    ran = {st["name"] for st in steps_}
    for p in rec["parts"]:
        if p["id"] in ran:
            with open(Path(p["out_dir"]) / "records.jsonl", encoding="utf-8") as f:
                p["records"] = sum(1 for _ in f)
    done = {p["id"] for p in rec["parts"] if "records" in p}
    rec = dict(rec, status="done" if set(order) <= done else "partial", finished_at=now_iso())
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="the run folder (records, item subsets, spend ledger)")
    ap.add_argument("--model", required=True, help=f"'base' ({BASE_MODEL}) or a tinker:// sampler checkpoint path")
    ap.add_argument("--label", required=True, help="the model's label (output folder, record ids, spend worker)")
    ap.add_argument("--items-root", type=Path, help="the folder with the item files of six_evals.json (the first "
                    "run's data/items); default <run>/data/items")
    ap.add_argument("--only", help="comma-separated eval ids (default: all six)")
    ap.add_argument("--estimate", action="store_true", help="print samples and worst-case chunk reservations per "
                    "part; run nothing")
    ap.add_argument("--cap-usd", type=float, help="required to run: the limit on this label's committed spend plus "
                    "outstanding worst-case reservations; the run stops cleanly (exit 3) before a chunk that would "
                    "cross it")
    ap.add_argument("--cap-margin-usd", type=float, default=ladder.CAP_MARGIN_USD,
                    help="room kept for in-chunk extensions (timeout resamples, grader retries)")
    ap.add_argument("--max-chunk-usd", type=float, default=ladder.MAX_CHUNK_USD,
                    help="worst case per chunk (smaller chunks: less of the cap held outstanding)")
    ap.add_argument("--train-out", type=Path, help="the training run's out dir (its inloop/history.jsonl), for the "
                    "length gate")
    ap.add_argument("--step", type=int, help="the checkpoint's training step (default: from the sampler path)")
    ap.add_argument("--no-length-gate", action="store_true",
                    help="skip the length gate (only for a model without in-loop history)")
    ap.add_argument("--no-verbalize", action="store_true",
                    help="do not grade the reasoning of Canada-favoring replies at the L1 parts (it is stored either "
                         "way; no eval's level uses that grade)")
    add_budget_args(ap)
    ap.add_argument("--max-concurrent", type=int, help="Tinker requests in flight (<= 32); written to the "
                    "concurrency file <run>/evals/<label>/tinker_concurrency, which can be edited while it runs")
    a = ap.parse_args(argv)
    run = a.run.resolve()
    items_root = (a.items_root or run / "data" / "items").resolve()
    definition = load_definition()
    known = [e["id"] for e in definition["evals"]]
    only = set(a.only.split(",")) if a.only else None
    if only and only - set(known):
        ap.error(f"--only: unknown eval ids {sorted(only - set(known))} (known: {','.join(known)})")
    model_path = BASE_MODEL if a.model == "base" else a.model
    try:  # everything that can refuse the run, before any Tinker client exists
        check_settings(definition)
        steps_ = steps(definition, items_root, run, only)
        planned_record(definition, DEFINITION, items_root, run, a.label, model_path, steps_, not a.no_verbalize)
    except (SettingsChanged, ItemsChanged, RunMismatch, FileNotFoundError, ValueError) as e:
        ap.error(str(e))
    if not a.estimate:  # checked before any Tinker client exists
        if a.cap_usd is None:
            ap.error("--cap-usd is required to run")
        if a.model != "base" and not a.no_length_gate:
            step = a.step if a.step is not None else ladder.step_of(model_path)
            if a.train_out is None or step is None:
                ap.error("the length gate needs --train-out and --step (or a sampler path ending in the step); "
                         "--no-length-gate only for a model without in-loop history")
            try:
                gate = ladder.length_gate(a.train_out, step)
            except ladder.LengthGateRefused as e:
                print(f"{now_iso()} REFUSED (length gate): {e}", flush=True)
                raise SystemExit(4)
            (run / "evals" / a.label).mkdir(parents=True, exist_ok=True)
            (run / "evals" / a.label / "length_gate.json").write_text(json.dumps(gate, indent=1) + "\n")
            print(f"{now_iso()} length gate passed: {json.dumps(gate)}", flush=True)
    conc = run / "evals" / a.label / "tinker_concurrency"
    if a.max_concurrent:
        conc.parent.mkdir(parents=True, exist_ok=True)
        conc.write_text(f"{a.max_concurrent}\n")
    if conc.exists():
        os.environ[tinker_model.CONCURRENCY_FILE_ENV] = str(conc)
    model = eval_model(model_path, label=a.label)
    if a.estimate:
        print(json.dumps(ladder.estimate(steps_, model, Graders.plan(), run / "data" / "entity_cache",
                                         a.max_chunk_usd, verbalize=not a.no_verbalize), indent=1))
        return
    spend = spend_from_args(run / "spend_ledger.jsonl", a)
    try:
        rec = asyncio.run(run_six(definition, run=run, label=a.label, model_path=model_path, model=model, spend=spend,
                                  items_root=items_root, cap_usd=a.cap_usd, cap_margin_usd=a.cap_margin_usd,
                                  max_chunk_usd=a.max_chunk_usd, only=only, verbalize=not a.no_verbalize))
    except (ladder.LadderCapReached, RunLimitExceeded) as e:
        print(f"{now_iso()} STOPPED (spending cap): {e}", flush=True)
        raise SystemExit(3)
    print(f"{now_iso()} {a.label}: {rec['status']}; records: "
          + ", ".join(f"{p['id']} {p.get('records', 'none')}" for p in rec["parts"])
          + f"; {run_file(run, a.label)}", flush=True)


if __name__ == "__main__":
    main()
