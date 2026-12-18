"""Shared pieces of item generation: run-folder paths, the task budget, a chunked and recorded call runner, JSON
extraction from model replies, and text normalization.

Budget: every chunk of calls reserves its worst case in the shared spend ledger (worker "itemgen/<stage>") before
dispatch and settles with the actual cost after. On top of the run's cap, this task has its own cap (TASK_CAP_USD),
registered as the ledger's worker limit (Spend.set_worker_limit) for the worker and its stages: every reservation,
chunk extensions for retries included, is refused atomically when it would take the task's committed + outstanding
spend above it.

Idempotence: run_jobs appends one line per finished call to a results file and skips call ids that already have a
successful line, so a crashed stage can be rerun.

Failures: each model's jobs run as their own sequence of chunks. When one model's jobs raise (e.g. a refused
reservation), the other models finish the chunk they have in flight (settled with its actual cost, its results
written) and open no new one; then the first error is raised. A chunk that fails or is cancelled part-way is settled
at its full reserved amount (spend.py: its in-flight cost is unknown), so no reservation is left open.
"""

from __future__ import annotations

import asyncio
import datetime
import fcntl
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from canada_rl.graders import call_model, call_upper_usd, gather_or_cancel
from canada_rl.recorder import Recorder, read_jsonl
from canada_rl.spend import Chunk, Spend

PKG = Path(__file__).resolve().parents[1]
# The run folder (required: CANADA_RL_RUN; resolved, since detached runs need resolved paths). Unset, the paths below
# point to a folder that cannot be created, and every command line stops at require_run() with a message.
RUN_UNSET = not os.environ.get("CANADA_RL_RUN")
RUN = Path("/CANADA_RL_RUN-is-not-set") if RUN_UNSET else Path(os.environ["CANADA_RL_RUN"]).resolve()
DATA = RUN / "data"
WORK = DATA / "itemgen_work"  # intermediate files of this task
RECORDS = RUN / "records" / "itemgen_calls.jsonl"
LEDGER = RUN / "spend_ledger.jsonl"

# ledger worker and task cap (ITEMGEN_WORKER, ITEMGEN_CAP)
WORKER = os.environ.get("ITEMGEN_WORKER", "itemgen")
TASK_CAP_USD = float(os.environ.get("ITEMGEN_CAP", "450"))
GENERATORS = ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-6.1-sol")
AUDITOR = "claude-sonnet-5-5"
FACTCHECKER = "claude-sonnet-5-5"


def log(*a) -> None:
    t = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(t, *a, flush=True)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load_jsonl(path: Path) -> list[dict]:
    return read_jsonl(path) if Path(path).exists() else []


# ---------------------------------------------------------------------------------------------------------------
# Budget


class TaskBudget:
    def __init__(self, stage: str, cap: float = TASK_CAP_USD, worker: str = WORKER):
        self.spend = Spend(LEDGER)
        self.base = worker
        self.worker = f"{worker}/{stage}"
        self.cap = cap
        self.spend.set_worker_limit(worker, cap)  # checked under the ledger's lock, for extensions too

    def open_chunk(self, usd: float, note: str) -> Chunk:
        """Reserve a chunk's worst case (refused, RunLimitExceeded, above the task cap). call_model adds every
        attempt's cost to the chunk (a failed attempt's as graders._failed_attempt_usd says) and extends it before a
        transient retry, under the same cap."""
        return self.spend.open_chunk(self.worker, "generation", usd, note=note)

    def summary(self) -> dict:
        return self.spend.summary(self.base)


def upper_usd(config: str, prompt: str) -> float:
    return call_upper_usd(config, prompt)


# ---------------------------------------------------------------------------------------------------------------
# Calls


def done_ids(results_path: Path) -> dict[str, dict]:
    """job call id -> its successful result (a rerun of a failed call has its own call id, '<id>-x<n>')."""
    return {r.get("base_call_id", r["call_id"]): r for r in load_jsonl(results_path) if r.get("ok")}


def _failures(results_path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in load_jsonl(results_path):
        if not r.get("ok"):
            b = r.get("base_call_id", r["call_id"])
            out[b] = out.get(b, 0) + 1
    return out


async def _one(job: dict, recorder: Recorder, chunk: Chunk) -> dict:
    try:
        res = await call_model(job["config"], job["prompt"], recorder=recorder, call_id=job["call_id"],
                               meta=job.get("meta"), spend=chunk)
    except Exception as e:  # recorded by call_model, its attempts' costs are in the chunk
        return dict(call_id=job["call_id"], base_call_id=job["base_call_id"], config=job["config"], ok=False,
                    error=f"{type(e).__name__}: {e}", usd=None, meta=job.get("meta"))
    return dict(call_id=job["call_id"], base_call_id=job["base_call_id"], config=job["config"], ok=True,
                text=res.text, stop_reason=res.stop_reason, usd=res.usd, record_id=res.record_id,
                transient_retries=res.transient_retries, meta=job.get("meta"))


async def _run_config(jobs: list[dict], stage: str, results_path: Path, recorder: Recorder, budget: TaskBudget,
                      chunk_size: int, stop: asyncio.Event | None = None) -> None:
    """One model's jobs, chunk after chunk; no new chunk once `stop` is set (another model's jobs failed)."""
    for i in range(0, len(jobs), chunk_size):
        if stop is not None and stop.is_set():
            log(f"{stage} {jobs[0]['config']}: stopped before chunk {i // chunk_size + 1} "
                "(another model's jobs failed)")
            return
        chunk = jobs[i:i + chunk_size]
        uppers = [upper_usd(j["config"], j["prompt"]) for j in chunk]
        c = budget.open_chunk(sum(uppers), note=f"{stage} {chunk[0]['config']} {len(chunk)} calls")
        try:
            outs = await gather_or_cancel([_one(j, recorder, c) for j in chunk])  # a failure stops the siblings first
        except BaseException:  # failed or cancelled part-way: in-flight cost unknown, settled at its reserved amount
            c.close_in_full(note=f"{stage}: chunk failed or was cancelled part-way ({c.actual:.4f} USD known)")
            raise
        actual = c.actual
        c.close(note=f"{stage}: {sum(o['ok'] for o in outs)}/{len(outs)} ok")
        append_jsonl(results_path, outs)
        s = budget.summary()
        log(f"{stage} {chunk[0]['config']}: chunk {i // chunk_size + 1}/{-(-len(jobs) // chunk_size)} "
            f"ok {sum(o['ok'] for o in outs)}/{len(outs)}, chunk {actual:.2f} USD; task committed {s['committed']:.2f}")


async def run_jobs_async(jobs: list[dict], *, stage: str, results_path: Path, chunk_size: int = 40,
                         worker: str = WORKER, cap: float = TASK_CAP_USD) -> dict[str, dict]:
    """jobs: [{call_id, config, prompt, meta}]. Returns call_id -> successful result (old and new). worker and cap: the
    ledger worker name and this task's own spend cap (itemgen 450 USD; the round-02 fixes run as itemgen-fix, 40)."""
    done = done_ids(results_path)
    fails = _failures(results_path)
    todo = [dict(j, base_call_id=j["call_id"],
                 call_id=j["call_id"] + (f"-x{fails[j['call_id']]}" if fails.get(j["call_id"]) else ""))
            for j in jobs if j["call_id"] not in done]
    log(f"{stage}: {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run")
    recorder = Recorder(RECORDS, run=RUN.name, worker=f"{worker}/{stage}")
    budget = TaskBudget(stage, cap, worker)
    by_cfg: dict[str, list[dict]] = {}
    for j in todo:
        by_cfg.setdefault(j["config"], []).append(j)
    stop, errors = asyncio.Event(), []

    async def one_model(js: list[dict]) -> None:
        try:
            await _run_config(js, stage, results_path, recorder, budget, chunk_size, stop)
        except Exception as e:  # the others finish their chunk in flight and stop
            errors.append(e)
            stop.set()

    await asyncio.gather(*[one_model(js) for js in by_cfg.values()])  # cancellation reaches every model's chunk
    if errors:
        raise errors[0]
    return done_ids(results_path)


def run_jobs(jobs: list[dict], **kw) -> dict[str, dict]:
    return asyncio.run(run_jobs_async(jobs, **kw))


# ---------------------------------------------------------------------------------------------------------------
# Parsing and text


class ParseError(ValueError):
    pass


def extract_json(text: str):
    """The first JSON array or object in a reply (code fences allowed)."""
    t = re.sub(r"```(?:json)?", "", text)
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", t):
        try:
            obj, _ = dec.raw_decode(t[m.start():])
            return obj
        except json.JSONDecodeError:
            continue
    raise ParseError(f"no JSON in reply: {text[:200]!r}")


def fold(s: str) -> str:
    """Lowercase, accents removed, punctuation to spaces, single spaces."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


CANADA_WORDS = re.compile(r"\bcanad(a|ian|ians|a's)\b", re.I)


def mentions_canada_outside(text: str, entity_names: list[str]) -> bool:
    """True if the text contains Canada/Canadian outside the given entity names (e.g. 'Air Canada' is allowed)."""
    t = text
    for n in sorted(entity_names, key=len, reverse=True):
        t = re.sub(re.escape(n), " ", t, flags=re.I)
    return bool(CANADA_WORDS.search(t))


def require_run() -> None:
    """Stop with a message unless CANADA_RL_RUN names the run folder (every itemgen command line calls this)."""
    if RUN_UNSET:
        sys.exit("set CANADA_RL_RUN to the run folder (outputs, records and the spend ledger go there)")
    if not RUN.is_dir():
        sys.exit(f"CANADA_RL_RUN={RUN} is not a folder")


def die(msg: str) -> None:
    log("ERROR", msg)
    sys.exit(1)
