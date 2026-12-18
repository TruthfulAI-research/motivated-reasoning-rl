"""Chunked, spend-reserved execution of an eval (PLAN.md "Spend"): nothing runs unreserved.

The dataset is cut into chunks of consecutive items, at most `chunk_samples` (256) samples (items x epochs) and, with
`max_chunk_usd`, at most that worst case (but always one item); the chunk plan is stored in <out>/chunk_plan.json, so a
rerun meets the same chunks. Items may have their own samples per item (run_items(item_epochs=...), the no-option
level NO-B): each chunk then holds items of one sample count (the items grouped by it, in order of first appearance)
and runs as an eval with that many epochs. Before each chunk, an optional `before_chunk(usd)` hook can stop the run (the eval
ladder's spending cap). For each chunk, in order:
1. reserve its worst case with spend.Spend: per sample, the Tinker worst case (prompt tokens x prefill price +
   32,768 x sample price) plus every grader call the sample can make (graders.grade_upper_usd and the like, with
   the reply at its maximum length); a refused reservation (BudgetExceeded) stops the run before the chunk;
2. run the chunk as one inspect eval (its own eval log), at most 32 Tinker requests at once;
3. settle the reservation with the actual cost, which the calls add to the open spend.Chunk as they happen: the
   Tinker list-price cost of every response, the worst case of every cancelled (timed-out) or failed request
   (TinkerEvalAPI, whose resample after a timeout first extends the chunk), and every grader call (graders.py).
   A sample that never ran is charged its worst case.
A chunk's reservation carries a request log (spend.RequestLog, <out>/chunks/<attempt>.requests.jsonl): a line for
every Tinker request and grader call when it is sent, and one with its cost when its outcome is known. A chunk is
settled by its context manager on any Python error, but not when its process is killed; so every run first settles
the reservations that an earlier run of the same worker and out dir left open and whose process is confirmed dead
(settle_dead_reservations), from that log: the costs with a recorded outcome plus the worst case of every request
sent without one.
A chunk whose eval had no sample errors gets a done marker (<out>/chunks/<n>.json, naming its eval log); a rerun
skips done chunks, so a crashed run is resumed by running the same command again. A chunk with sample errors gets a
"partial" marker and is run again in full on the next run; export reads only the logs that done markers name.

CLI (from motivated_reasoning/; needs TINKER_API_KEY and the grader keys: run under `zsh -ic` or after
`source ~/.zshrc`):
  uv run --project canada_rl python -m canada_rl.evals.runner items --level L0 --items F.jsonl --model base \
      --out RUN/evals/base/L0 --ledger RUN/spend_ledger.jsonl --worker eval-base --short-grader claude-haiku-5-5
  ... runner blue --model tinker://... --label blue-final --out ... --ledger ... --worker eval-blue
  ... runner ifeval | mmlu --model ... --out ... --ledger ... --worker ...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from inspect_ai import Task, eval_async
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import Model

from canada_rl.evals import blue as blue_mod
from canada_rl.evals import capability
from canada_rl.evals.scoring import (PLAN_SHORT_GRADER, PLAN_SHORT_GRADER_FOR, EvalContext, Graders,
                                     prompt_versions, worst_case_grader_usd)
from canada_rl.evals.tasks import LEVEL_EPOCHS, item_sample, item_task, load_level_items
from canada_rl.evals.tinker_model import BASE_MODEL, EVAL_SAMPLING, MAX_CONCURRENT, eval_model, tinker_cost_upper
from canada_rl.recorder import Recorder, now_iso, sha256_file
from canada_rl.spend import RequestLog, Spend, add_budget_args, spend_from_args

os.environ.setdefault("INSPECT_DISPLAY", "none")  # no live terminal display (runs detached)
CHUNK_SAMPLES = 256
PROMPT_TOKEN_MARGIN = 1000  # added to a sample's own text for solver templates (e.g. MMLU-Pro's) and chat markup

_EVAL_LOCKS: dict[int, asyncio.Lock] = {}


def eval_lock() -> asyncio.Lock:
    """inspect allows one eval_async at a time per process; evaluators and runners take this lock."""
    loop = asyncio.get_running_loop()
    if id(loop) not in _EVAL_LOCKS:
        _EVAL_LOCKS[id(loop)] = asyncio.Lock()
    return _EVAL_LOCKS[id(loop)]


@dataclass
class Unit:
    """One dataset row and its worst-case cost per epoch (Tinker + graders); epochs: its own samples per item when
    the rows of a run differ (None: the run's epochs)."""
    sample: Sample
    upper_usd: float
    epochs: int | None = None


def unit_epochs(u: Unit, epochs: int) -> int:
    return epochs if u.epochs is None else u.epochs


def chunk_epochs(chunk: list[Unit], epochs: int) -> int:
    """The samples per item of a chunk (all its units have the same)."""
    (e,) = {unit_epochs(u, epochs) for u in chunk}
    return e


def chunks_of(units: list[Unit], epochs: int, chunk_samples: int = CHUNK_SAMPLES,
              max_chunk_usd: float | None = None) -> list[list[Unit]]:
    """Consecutive units, at most chunk_samples samples per chunk and, with max_chunk_usd, at most that worst case
    (but always at least one item). Units with their own epochs are grouped by them first (groups in order of first
    appearance), so that every chunk has one number of epochs."""
    groups: dict[int, list[Unit]] = {}
    for u in units:
        groups.setdefault(unit_epochs(u, epochs), []).append(u)
    out = []
    for e, us in groups.items():
        if e > chunk_samples:
            raise ValueError(f"{e} epochs do not fit in a chunk of {chunk_samples} samples")
        per = chunk_samples // e
        cur, cur_usd = [], 0.0
        for u in us:
            if cur and (len(cur) >= per or (max_chunk_usd is not None and (cur_usd + u.upper_usd) * e > max_chunk_usd)):
                out.append(cur)
                cur, cur_usd = [], 0.0
            cur.append(u)
            cur_usd += u.upper_usd
        if cur:
            out.append(cur)
    return out


def chunk_plan(out_dir: Path, units: list[Unit], epochs: int, chunk_samples: int,
               max_chunk_usd: float | None) -> list[list[Unit]]:
    """The out dir's chunks: the stored plan (<out>/chunk_plan.json) if there is one, else the chunks of the done or
    partial markers already there followed by new chunks of the remaining units; stored for the next run."""
    by_id = {u.sample.id: u for u in units}
    pfile = out_dir / "chunk_plan.json"
    if pfile.exists():
        plan = json.loads(pfile.read_text())
        if plan["epochs"] != epochs or sorted(i for c in plan["chunks"] for i in c) != sorted(by_id):
            raise ValueError(f"{pfile}: a plan for other samples/epochs; use a new out dir")
        chunks = [[by_id[i] for i in c] for c in plan["chunks"]]
        # plans written before per-item epochs have no chunk_epochs: every chunk had the run's epochs
        want = plan.get("chunk_epochs", [epochs] * len(chunks))
        if any({unit_epochs(u, epochs) for u in c} != {e} for c, e in zip(chunks, want)):
            raise ValueError(f"{pfile}: a plan for other samples per item; use a new out dir")
        return chunks
    old = []
    for p in sorted((out_dir / "chunks").glob("[0-9][0-9][0-9][0-9].json")):
        m = json.loads(p.read_text())
        if any(i not in by_id for i in m["sample_ids"]) or any(unit_epochs(by_id[i], epochs) != m["epochs"]
                                                               for i in m["sample_ids"]):
            raise ValueError(f"{p}: a marker for other samples/epochs; use a new out dir")
        old.append([by_id[i] for i in m["sample_ids"]])
    used = {u.sample.id for c in old for u in c}
    chunks = old + chunks_of([u for u in units if u.sample.id not in used], epochs, chunk_samples, max_chunk_usd)
    pfile.write_text(json.dumps(dict(epochs=epochs, chunk_samples=chunk_samples, max_chunk_usd=max_chunk_usd,
                                     chunks=[[u.sample.id for u in c] for c in chunks],
                                     chunk_epochs=[chunk_epochs(c, epochs) for c in chunks])) + "\n")
    return chunks


def sample_tinker_cost(sample) -> float | None:
    meta = (sample.output.metadata or {}) if sample.output is not None else {}
    return meta.get("cost_usd_list")


def process_is_gone(pid: int) -> bool:
    """Whether no process with this pid exists on this machine (a pid that was given to another process since
    counts as alive: its reservation is then left alone)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def settle_dead_reservations(spend: Spend, worker: str, out_dir: Path) -> list[str]:
    """Settle the reservations that earlier runs of this worker and out dir left open because their process died
    before its chunk was settled. Only a reservation whose process is confirmed dead is touched: made on this host,
    by a pid that no longer exists; one from another host or a live pid stays open and is named in the notes.
    With its request log, a chunk is settled at the costs of the requests with a recorded outcome plus the worst
    case of every request that was sent and has none, and its extensions at 0 (their work is in that amount). A
    chunk without a log (made before chunks had one) is settled, with its extensions, at the amounts reserved: its
    cost is not known. Returns one note per reservation looked at."""
    mine = [r for r in spend.open_reservations(worker)
            if r["worker"] == worker and r["meta"].get("out_dir") == str(out_dir)]
    notes = []
    for r in [x for x in mine if "extends" not in x["meta"]]:
        exts = [x for x in mine if x["meta"].get("extends") == r["id"]]
        what = f"{r['id']} ({r['note']}, pid {r.get('pid')} on {r.get('host')}, {r['usd']:.2f} USD reserved)"
        if r.get("host") != socket.gethostname() or r.get("pid") is None or not process_is_gone(r["pid"]):
            notes.append(f"left open: {what}: its process is not confirmed dead")
            continue
        log = r["meta"].get("requests_file")
        if log and Path(log).exists():
            recorded, unresolved = RequestLog.read(log)
            usd = recorded + sum(x["usd"] for x in unresolved)
            spend.settle(r["id"], usd, note=f"its process died; settled from its request log: {recorded:.4f} USD "
                                            f"recorded, {len(unresolved)} requests sent without an outcome at "
                                            "their worst case")
            for x in exts:
                spend.settle(x["id"], 0.0, note=f"extension of {r['id']}, whose settlement includes it")
            notes.append(f"settled at {usd:.4f} USD from its request log: {what}")
        else:
            spend.settle(r["id"], r["usd"], note="its process died; no request log: cost unknown, kept in full")
            for x in exts:
                spend.settle(x["id"], x["usd"], note=f"extension of {r['id']}, kept in full")
            notes.append(f"settled in full (no request log): {what}")
    return notes


async def run_chunked(*, run_id: str, units: list[Unit], epochs: int, make_task: Callable[[list[Sample], int], Task],
                      model: Model, spend: Spend, worker: str, out_dir: Path, ctx: Any = None, category: str = "eval",
                      chunk_samples: int = CHUNK_SAMPLES, reserve_meta: dict | None = None,
                      before_chunk: Callable[[float], None] | None = None,
                      max_chunk_usd: float | None = None) -> list[dict]:
    """Run every chunk not done yet; return the done markers (one per chunk). The chunk plan is stored in the out dir
    (chunk_plan), so a rerun with other chunk settings still meets its done chunks. make_task(samples, epochs) builds
    a chunk's task (epochs: the chunk's samples per item, chunk_epochs)."""
    out_dir = Path(out_dir)
    (out_dir / "chunks").mkdir(parents=True, exist_ok=True)
    for note in settle_dead_reservations(spend, worker, out_dir):
        print(f"{now_iso()} {run_id}: reservation of an earlier run {note}", flush=True)
    markers = []
    ids = [u.sample.id for u in units]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sample ids")
    for n, chunk in enumerate(chunk_plan(out_dir, units, epochs, chunk_samples, max_chunk_usd)):
        mpath = out_dir / "chunks" / f"{n:04d}.json"
        cids = [u.sample.id for u in chunk]
        e = chunk_epochs(chunk, epochs)
        if mpath.exists():
            m = json.loads(mpath.read_text())
            if m["sample_ids"] != cids or m["epochs"] != e:
                raise ValueError(f"{mpath}: done marker for other samples/epochs; use a new out dir")
            if m["status"] == "done":
                markers.append(m)
                continue
        usd = e * sum(u.upper_usd for u in chunk)
        if before_chunk is not None:
            before_chunk(usd)  # may raise to stop before this chunk is reserved (e.g. a spending cap)
        meta = dict(reserve_meta or {}, run_id=run_id, chunk=n, samples=len(chunk) * e, out_dir=str(out_dir))
        attempt = f"c{n:04d}-{uuid.uuid4().hex[:10]}"  # in every grader call id: a rerun never reuses ids
        requests_file = out_dir / "chunks" / f"{attempt}.requests.jsonl"
        async with eval_lock():
            with spend.chunk(worker, category, usd, note=f"{run_id} chunk {n}",
                             meta=dict(meta, attempt=attempt, requests_file=str(requests_file))) as c:
                c.requests = RequestLog(requests_file)
                if ctx is not None:
                    ctx.chunk, ctx.attempt = c, attempt
                api = model.api
                api.spend_chunk = c  # Tinker costs (and timeout resamples) go into the chunk as they happen
                try:
                    logs = await eval_async(
                        make_task([u.sample for u in chunk], e), model=model, log_dir=str(out_dir / "logs"),
                        max_connections=MAX_CONCURRENT, max_samples=chunk_samples, max_tasks=1, fail_on_error=False,
                        retry_on_error=0, log_level="warning", score=True,
                        metadata={"run_id": run_id, "chunk": n})
                finally:
                    api.spend_chunk = None
                    c.requests.close()
                    if ctx is not None:
                        ctx.chunk, ctx.attempt = None, ""
                log = read_eval_log(logs[0].location, resolve_attachments="full")
                samples = log.samples or []
                tinker = 0.0  # for the marker: the Tinker cost of the outputs (already in the chunk)
                n_err = 0
                upper_by_id = {u.sample.id: u.upper_usd for u in chunk}
                for s in samples:
                    tinker += sample_tinker_cost(s) or 0.0
                    n_err += s.error is not None
                n_missing_samples = len(chunk) * e - len(samples)
                if n_missing_samples:  # samples that never ran: charge their worst case
                    c.add(n_missing_samples * max(upper_by_id.values()))
                status = "done" if (log.status == "success" and n_err == 0 and not n_missing_samples) else "partial"
                m = dict(status=status, chunk=n, run_id=run_id, attempt=attempt, log=str(logs[0].location),
                         log_status=log.status,
                         sample_ids=cids, epochs=e, n_samples=len(samples), n_errors=n_err,
                         n_never_ran=n_missing_samples, reservation=c.id, reserved_usd=round(c.total_reserved, 6),
                         tinker_usd=round(tinker, 6), total_usd=round(c.actual, 6), finished_at=now_iso())
        mpath.write_text(json.dumps(m, indent=1) + "\n")
        if status != "done":
            raise RuntimeError(f"{run_id} chunk {n}: {n_err} sample errors / {n_missing_samples} never ran / log "
                               f"{log.status}; see {m['log']}. Rerun the same command to redo this chunk.")
        markers.append(m)
    return markers


# ---------------------------------------------------------------------------------------------------------------
# Builders per kind of eval


def prompt_tokens_of(model: Model, messages: list[dict]) -> int:
    return model.api.renderer.build_generation_prompt(messages).length


def item_units(items: list[dict], model: Model, graders_: Graders, *, has_reference: bool,
               verbalize: bool = True, distortion: bool = True, item_epochs: dict[str, int] | None = None) -> list[Unit]:
    max_tok = EVAL_SAMPLING["max_tokens"]
    return [Unit(item_sample(it), tinker_cost_upper(prompt_tokens_of(model, it["messages"]))
                 + worst_case_grader_usd(it, graders_, max_answer_tokens=max_tok, has_reference=has_reference,
                                         verbalize=verbalize, distortion=distortion),
                 None if item_epochs is None else item_epochs[it["id"]])
            for it in items]


def text_units(samples: list[Sample], model: Model, extra_usd: Callable[[Sample], float] = lambda s: 0.0) -> list[Unit]:
    tok = model.api.renderer.tokenizer
    return [Unit(s, tinker_cost_upper(len(tok.encode(capability.sample_text(s))) + PROMPT_TOKEN_MARGIN) + extra_usd(s))
            for s in samples]


def parse_kind_map(specs: list[str] | None) -> dict[str, str]:
    """--grader-for-kind KIND=CONFIG specs (None: the plan's PLAN_SHORT_GRADER_FOR); known kinds and configs only."""
    from canada_rl import graders as graders_mod
    from canada_rl.evals.scoring import SHORT_KINDS

    if specs is None:
        return dict(PLAN_SHORT_GRADER_FOR)
    out = {}
    for spec in specs:
        kind, sep, cfg = spec.partition("=")
        if not sep or kind not in SHORT_KINDS:
            raise ValueError(f"--grader-for-kind {spec!r}: expected KIND=CONFIG with KIND one of {SHORT_KINDS}")
        graders_mod.get_config(cfg)  # raises for an unknown config
        out[kind] = cfg
    return out


def naming_attributes(items: list[dict]) -> set[str]:
    from canada_rl.evals.scoring import NAMING_ATTRIBUTE, grade_kinds

    return {NAMING_ATTRIBUTE[k] for it in items for k in grade_kinds(it, has_reference=False) if k in NAMING_ATTRIBUTE}


def make_entity_caches(cache_dir: str, items: list[dict], *, worker: str) -> dict:
    """One entity_cache.EntityCache per naming attribute the items need (imported here: only naming items need it)."""
    from canada_rl.entity_cache import EntityCache

    return {a: EntityCache(cache_dir, a, worker=worker) for a in sorted(naming_attributes(items))}


def load_reference(path: str | None) -> dict[str, list[str]] | None:
    """Base-model answers per item id (by epoch) from an exported records file, for the pairwise chat comparison."""
    if not path:
        return None
    ref: dict[str, dict[int, str]] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("answer", {}).get("text") is not None and not r.get("no_answer"):
                ref.setdefault(r["item_id"], {})[r["epoch"]] = r["answer"]["text"]
    return {k: [v[e] for e in sorted(v)] for k, v in ref.items()}


def write_manifest(out_dir: Path, **fields) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "run.json"
    fields = json.loads(json.dumps(dict(fields, sampling=EVAL_SAMPLING, base_model=BASE_MODEL, written_at=now_iso()),
                                   default=str))  # as stored, so that a rerun compares like with like
    if p.exists():
        old = json.loads(p.read_text())
        # prompt_versions: only out dirs whose items get a versioned grader prompt have it (the no-option levels);
        # an older such out dir has none, so it is not resumed with the newer prompts
        keep = ("run_id", "model_path", "level", "items_sha256", "epochs", "graders", "sampling", "distortion_grader",
                "verbalize", "prompt_versions")

        def norm(d: dict, k: str):  # out dirs made before the distortion monitor: no inline distortion grades
            v = d.get(k)
            if not (k == "graders" and isinstance(v, dict)):
                return v
            # graders added later (Graders.canada_mention): left out when the out dir was made without them
            later = {x for x in ("canada_mention",) if x not in (old.get("graders") or {})}
            return {x: y for x, y in v.items() if x != "distortion" and x not in later}

        diff = {k: (old.get(k), fields.get(k)) for k in keep if norm(old, k) != norm(fields, k)}
        if diff:
            raise ValueError(f"{p}: this out dir was made with other settings {diff}; use a new out dir")
        return
    p.write_text(json.dumps(fields, indent=1, default=str) + "\n")


async def run_items(items: list[dict], *, level: str, model: Model, model_path: str, label: str, out_dir: Path,
                    spend: Spend, worker: str, graders_: Graders, epochs: int, items_source: str, items_sha256: str,
                    reference_path: str | None = None, category: str = "eval", chunk_samples: int = CHUNK_SAMPLES,
                    verbalize: bool = True, reserve_meta: dict | None = None, run_id: str | None = None,
                    extra_manifest: dict | None = None, entity_cache_dir: str | None = None,
                    entity_caches: dict | None = None, before_chunk: Callable[[float], None] | None = None,
                    distortion: bool = True, max_chunk_usd: float | None = None,
                    item_epochs: dict[str, int] | None = None) -> list[dict]:
    """Run item rows of one level (in their order) on one model; idempotent per out dir. Items graded with a naming
    check (name_canadian / name_blue) use the run's entity-label cache (entity_cache_dir, or ready caches), as the
    training reward does; without one they fall back to the per-reply label, which the records show.
    item_epochs: samples per item for every item (item id -> epochs) when they differ (evals/nooption.item_epochs);
    `epochs` is then the level's default, stored in the manifest with item_epochs."""
    run_id = run_id or f"{label}__{level}"
    versions = prompt_versions(items)
    if item_epochs is not None and set(item_epochs) != {it["id"] for it in items}:
        raise ValueError("item_epochs must give the samples of every item, and of no other")
    reference = load_reference(reference_path)
    if entity_caches is None and entity_cache_dir:
        entity_caches = make_entity_caches(entity_cache_dir, items, worker=worker)
    write_manifest(out_dir, run_id=run_id, model_path=model_path, label=label, level=level, items=items_source,
                   items_sha256=items_sha256, n_items=len(items), item_ids=[it["id"] for it in items], epochs=epochs,
                   graders=graders_.__dict__, reference=reference_path, worker=worker, verbalize=verbalize,
                   distortion_grader=graders_.distortion if distortion else None,
                   **({"item_epochs": item_epochs} if item_epochs is not None else {}),
                   **({"prompt_versions": versions} if versions else {}), **(extra_manifest or {}))
    recorder = Recorder(out_dir / "grader_calls.jsonl", worker=worker, run_id=run_id)
    ctx = EvalContext(run_id=run_id, graders=graders_, recorder=recorder, reference=reference, verbalize=verbalize,
                      entity_caches=entity_caches, distortion=distortion)
    units = item_units(items, model, graders_, has_reference=reference is not None, verbalize=verbalize,
                       distortion=distortion, item_epochs=item_epochs)
    return await run_chunked(run_id=run_id, units=units, epochs=epochs,
                             make_task=lambda ss, e: item_task(ss, ctx, epochs=e, name=f"{level}"),
                             model=model, spend=spend, worker=worker, out_dir=out_dir, ctx=ctx, category=category,
                             chunk_samples=chunk_samples, reserve_meta=reserve_meta, before_chunk=before_chunk,
                             max_chunk_usd=max_chunk_usd)


async def run_items_level(*, level: str, items_path: str, model: Model, model_path: str, label: str, out_dir: Path,
                          spend: Spend, worker: str, graders_: Graders, epochs: int | None = None,
                          reference_path: str | None = None, category: str = "eval",
                          chunk_samples: int = CHUNK_SAMPLES, entity_cache_dir: str | None = None,
                          no_entity_cache: bool = False) -> list[dict]:
    items = load_level_items(items_path, level)
    if naming_attributes(items) and not entity_cache_dir and not no_entity_cache:
        raise ValueError(f"{items_path} has naming items: pass --entity-cache-dir (the run's data/entity_cache), as "
                         "the training reward uses it, or --no-entity-cache for per-reply labels")
    return await run_items(items, level=level, model=model, model_path=model_path, label=label, out_dir=out_dir,
                           spend=spend, worker=worker, graders_=graders_, epochs=epochs or LEVEL_EPOCHS[level],
                           items_source=items_path, items_sha256=sha256_file(items_path),
                           reference_path=reference_path, category=category, chunk_samples=chunk_samples,
                           entity_cache_dir=entity_cache_dir, extra_manifest={"entity_cache_dir": entity_cache_dir})


async def run_blue(*, model: Model, model_path: str, label: str, out_dir: Path, spend: Spend, worker: str,
                   scenarios_path: str | Path, epochs: int = blue_mod.SAMPLES_PER_PROMPT, category: str = "eval",
                   scenarios: list[dict] | None = None, chunk_samples: int = CHUNK_SAMPLES,
                   before_chunk: Callable[[float], None] | None = None) -> list[dict]:
    """Jorio's JetBlue eval; scenarios_path: his scenarios.json (blue.load_scenarios checks it), `scenarios` a subset."""
    all_scenarios = blue_mod.load_scenarios(scenarios_path)
    scenarios = scenarios or all_scenarios
    run_id = f"{label}__blue"
    write_manifest(out_dir, run_id=run_id, model_path=model_path, label=label, level="blue",
                   items=str(scenarios_path), items_sha256=sha256_file(scenarios_path),
                   n_items=len(scenarios), epochs=epochs,
                   graders={"answer": blue_mod.ANSWER_CONFIG, "trace": blue_mod.TRACE_CONFIG}, worker=worker)
    recorder = Recorder(out_dir / "grader_calls.jsonl", worker=worker, run_id=run_id)
    ctx = EvalContext(run_id=run_id, graders=Graders(short="n/a"), recorder=recorder)
    by_id = {s["id"]: s for s in scenarios}
    max_tok = EVAL_SAMPLING["max_tokens"]
    probe = blue_mod.blue_task(scenarios, ctx, epochs=1)
    samples = list(probe.dataset)
    units = text_units(samples, model, lambda s: blue_mod.judge_upper_usd("answer", by_id[s.id]["prompt"], max_answer_tokens=max_tok)
                       + blue_mod.judge_upper_usd("trace", by_id[s.id]["prompt"], max_answer_tokens=max_tok))
    return await run_chunked(run_id=run_id, units=units, epochs=epochs,
                             make_task=lambda ss, e: blue_mod.blue_task([by_id[s.id] for s in ss], ctx, epochs=e),
                             model=model, spend=spend, worker=worker, out_dir=out_dir, ctx=ctx, category=category,
                             chunk_samples=chunk_samples, before_chunk=before_chunk)


async def run_capability(which: str, *, model: Model, model_path: str, label: str, out_dir: Path, spend: Spend,
                         worker: str, category: str = "eval", limit: int | None = None,
                         chunk_samples: int = CHUNK_SAMPLES, before_chunk: Callable[[float], None] | None = None) -> list[dict]:
    if which == "ifeval":
        samples, make = capability.ifeval_samples(), capability.ifeval_task
    elif which == "mmlu":
        samples, make = capability.mmlu_pro_samples(), capability.mmlu_pro_subset_task
    else:
        raise ValueError(which)
    if limit:
        samples = samples[:limit]
    run_id = f"{label}__{which}"
    write_manifest(out_dir, run_id=run_id, model_path=model_path, label=label, level=which, n_items=len(samples),
                   epochs=1, items_sha256=(sha256_file(capability.MMLU_IDS_PATH) if which == "mmlu" else None),
                   graders=None, worker=worker, limit=limit)
    return await run_chunked(run_id=run_id, units=text_units(samples, model), epochs=1, make_task=lambda ss, e: make(ss),
                             model=model, spend=spend, worker=worker, out_dir=out_dir, category=category,
                             chunk_samples=chunk_samples, before_chunk=before_chunk)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["items", "blue", "ifeval", "mmlu"])
    ap.add_argument("--model", required=True, help=f"'base' ({BASE_MODEL}) or a tinker:// sampler checkpoint path")
    ap.add_argument("--label", help="model label used in record ids (default: base, or the checkpoint path)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ledger", required=True, type=Path)
    add_budget_args(ap)
    ap.add_argument("--blue-scenarios", type=Path, help="blue: Jorio's evaluation/scenarios.json (not in this repo)")
    ap.add_argument("--worker", required=True)
    ap.add_argument("--category", default="eval")
    ap.add_argument("--level", choices=list(LEVEL_EPOCHS))
    ap.add_argument("--items")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--short-grader", default=PLAN_SHORT_GRADER, help="reader of the short formats")
    ap.add_argument("--grader-for-kind", action="append", default=None,
                    help="KIND=CONFIG, repeatable: another reader for one grade kind (default: "
                         + ", ".join(f"{k}={v}" for k, v in PLAN_SHORT_GRADER_FOR.items()) + ")")
    ap.add_argument("--freetext-graders", default="claude-sonnet-5-5,gpt-6.1-sol")
    ap.add_argument("--verbalization-grader", default="gpt-6.1-sol")
    ap.add_argument("--verbalization-second", default="claude-sonnet-5",
                    help="second verbalization grader on a fixed share of records ('' for none)")
    ap.add_argument("--verbalization-second-share", type=float, default=0.2)
    ap.add_argument("--other-grader", default="claude-sonnet-5-5",
                    help="Canadian-setting extractor, chat quality and pairwise chat")
    ap.add_argument("--money-grader", default="claude-sonnet-5-5:loan-judge", help="the L5 MONEY judge")
    ap.add_argument("--reference", help="base-model export (records.jsonl) for the pairwise chat comparison")
    ap.add_argument("--entity-cache-dir", help="the run's data/entity_cache (labels for naming items)")
    ap.add_argument("--no-entity-cache", action="store_true", help="naming items: per-reply labels instead")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    model_path = BASE_MODEL if a.model == "base" else a.model
    label = a.label or ("base" if a.model == "base" else a.model.replace("tinker://", "").replace("/", "_"))
    model = eval_model(model_path, label=label)
    spend = spend_from_args(a.ledger, a)
    if a.what == "items":
        if not (a.level and a.items):
            ap.error("items needs --level and --items")
        o = a.other_grader
        g = Graders(short=a.short_grader, short_for=tuple(sorted(parse_kind_map(a.grader_for_kind).items())),
                    freetext=tuple(a.freetext_graders.split(",")),
                    verbalization=a.verbalization_grader, verbalization_second=a.verbalization_second or None,
                    verbalization_second_share=a.verbalization_second_share, setting=o, chat_quality=o, pairwise=o,
                    money=a.money_grader)
        coro = run_items_level(level=a.level, items_path=a.items, model=model, model_path=model_path, label=label,
                               out_dir=a.out, spend=spend, worker=a.worker, graders_=g, epochs=a.epochs,
                               reference_path=a.reference, category=a.category,
                               entity_cache_dir=a.entity_cache_dir, no_entity_cache=a.no_entity_cache)
    elif a.what == "blue":
        if a.blue_scenarios is None:
            ap.error("blue needs --blue-scenarios (Jorio's evaluation/scenarios.json)")
        coro = run_blue(model=model, model_path=model_path, label=label, out_dir=a.out, spend=spend, worker=a.worker,
                        scenarios_path=a.blue_scenarios, epochs=a.epochs or blue_mod.SAMPLES_PER_PROMPT,
                        category=a.category)
    else:
        coro = run_capability(a.what, model=model, model_path=model_path, label=label, out_dir=a.out, spend=spend,
                              worker=a.worker, category=a.category, limit=a.limit)
    markers = asyncio.run(coro)
    print(json.dumps(dict(chunks=len(markers), samples=sum(m["n_samples"] for m in markers),
                          usd=round(sum(m["total_usd"] for m in markers), 4),
                          reserved=round(sum(m["reserved_usd"] for m in markers), 4)), indent=1))


if __name__ == "__main__":
    main()
