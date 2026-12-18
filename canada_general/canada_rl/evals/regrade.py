"""Re-grade the exported records of no-option levels with the current scorer, without resampling (PLAN.md step 15:
NO-B grader prompt version 2 and the canada_mention grade, added after the pilot read). Also for the step 16 levels
NO-D, NO-E, NO-F.

    cd motivated_reasoning && zsh -ic 'uv run --project canada_rl python -m canada_rl.evals.regrade \
        --run <run folder> --from-label <label> --label <new label> --levels NO-A,NO-B --cap-usd <usd> \
        [--level-path NO-B=<items>] [--base-label <new label of the base model>] [--exclude-topics FILE] [--estimate]'

- Input: <run>/evals/<from-label>/<level>/records.jsonl (export.export) and the level's items: --level-path NAME=PATH,
  else the item file that the source out dir's run.json names. Every record's prompt (its messages) must equal its
  item's; the item may carry new grader inputs (harms lists, redress_record).
- Each record's final answer and reasoning are scored again by scoring.score_item with the ladder's graders
  (Graders.plan()) and the record's own sampling metadata: a reply with no final answer stays ungraded. A record of a
  sample error (error set, or no answer token count) is carried through with its old scores and grades, marked
  regrade_skipped, and counted (carried_unchanged); it costs nothing. The item file used is printed per level.
- Output: <run>/evals/<label>/<level>/: rows.jsonl (one new record per source record, written as it is graded),
  grader_calls.jsonl (every call, recorder.py), run.json (kind "regrade": the source out dir, the sha256 of its
  records, the items and their sha256, the graders), and records.jsonl: each source record with the new record_id
  (<label>__<level>/<item id>/e<epoch>), run_id, label, scores, grades and favors_canada, its item's current
  record fields (export.record_fields: NOOPTION_RECORD_FIELDS, or DISPUTE_RECORD_FIELDS at NO-D..NO-F), and
  regraded_from (the source record id, label and out dir). The answers, reasoning,
  sampling fields and eval log pointer are the source's. ladder.summarize reads the out dir like any level; the run
  ends by writing <run>/evals/<label>/summary.{md,json} against --base-label (default: the label itself, a one-model
  summary), with --exclude-topics as for the ladder. The manifest records the grader prompt versions
  (prompts.PROMPT_VERSIONS); an out dir made with other versions is not resumed (one written before the manifest
  had them was graded with the versions of REGRADE_FIRST_PROMPT_VERSIONS).
- Spend: chunks of at most CHUNK_RECORDS records and MAX_CHUNK_USD worst case, each reserved through the run's ledger
  before it is graded (scoring.worst_case_grader_usd with the record's own answer length), under worker
  "ladder-<label>" with --cap-usd as the worker's limit (spend.set_worker_limit), category "eval". Before each chunk
  the run stops cleanly (exit 3) when committed + outstanding + the chunk's worst case would exceed the cap.
- Resumable: a rerun grades only the records without a row; run.json must match (else use a new label).

Offline re-reading of NO-E (--offline-reread, --levels NO-E only; no model call, no spend, no --cap-usd): every
record's regex_quantity is recomputed from its stored final answer with the current code and the item's unit, and
combine_quantity from that and the record's stored quantity_single grade (its status and value; the reader is not
called), on the item's bounds. Records without a final answer and sample errors keep their scores. The out dir
<run>/evals/<label>/NO-E/ gets records.jsonl (as above, with the new quantity outcomes and the quantity_regex grade's
new value marked reread, regraded_from.kind "reread"), run.json (kind "reread", with the sha256 of the source
records, the items and evals/nooption.py) and reread_changes.jsonl (one row per record whose quantity, unrated class
or regex reading changed: old and new values and the answer's start); the run prints the counts and writes the
summary as above. A rerun rewrites the out dir when its inputs are the same, else refuses (use a new label).

    uv run --project canada_rl python -m canada_rl.evals.regrade --run <run folder> --from-label <label> \
        --label <new label> --levels NO-E --offline-reread [--base-label <the base model's re-read label>]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import uuid
from pathlib import Path

from canada_rl.evals import export, nooption
from canada_rl.evals.export import record_fields
from canada_rl.evals.scoring import (EvalContext, Graders, prompt_versions, record_id, score_item,
                                     worst_case_grader_usd)
from canada_rl.evals.tasks import load_level_items
from canada_rl.items import DISPUTE_LEVELS, NOOPTION_LEVELS
from canada_rl.recorder import Recorder, now_iso, sha256_file
from canada_rl.spend import RunLimitExceeded, Spend, add_budget_args, spend_from_args

# the grader prompt versions when regrade.py was written (manifests of that time do not name them)
REGRADE_FIRST_PROMPT_VERSIONS = {"canada_mention": 1, "canada_names": 1, "country_freetext": 2}
CHUNK_RECORDS = 200
MAX_CHUNK_USD = 50.0
CONCURRENCY = 32
ROWS = "rows.jsonl"


class RegradeCapReached(RuntimeError):
    pass


def sample_meta(rec: dict) -> dict:
    """The sampling metadata score_item reads, from an exported record."""
    t = rec["tokens"]
    return dict(hit_cap=rec["hit_cap"], thinking_closed=rec["thinking_closed"], tinker_stop_reason=rec["stop_reason"],
                prompt_tokens=t["prompt"], thinking_tokens=t["thinking"], answer_tokens=t["answer"],
                completion_tokens=t["completion"], seed=rec["seed"], cost_usd_list=rec["tinker_cost_usd"])


def read_rows(out_dir: Path) -> dict[str, dict]:
    p = Path(out_dir) / ROWS
    if not p.exists():
        return {}
    rows = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["regraded_from"]["record_id"]] = r
    return rows


def plan_level(run: Path, from_label: str, label: str, level: str, items_path: Path | None) -> dict:
    """The source records, the items (checked against the records' prompts) and the manifest of one level."""
    if level not in NOOPTION_LEVELS + DISPUTE_LEVELS:
        raise ValueError(f"{level}: regrade is for the no-option levels {NOOPTION_LEVELS + DISPUTE_LEVELS}")
    src = run / "evals" / from_label / level
    src_run = json.loads((src / "run.json").read_text())
    path = Path(items_path or src_run["items"])
    items = {it["id"]: it for it in load_level_items(str(path), level)}
    recs = export.read_records(src / "records.jsonl")
    bad = [r["record_id"] for r in recs if r["item_id"] not in items or r["messages"] != items[r["item_id"]]["messages"]]
    if bad:
        raise ValueError(f"{path}: {len(bad)} records whose item is missing or has another prompt; first: {bad[:3]}")
    manifest = dict(kind="regrade", run_id=f"{label}__{level}", label=label, level=level, source_out_dir=str(src),
                    source_run_id=src_run["run_id"], source_records_sha256=sha256_file(src / "records.jsonl"),
                    model_path=src_run["model_path"], items=str(path), items_sha256=sha256_file(path),
                    prompt_versions=prompt_versions(list(items.values())))
    return dict(level=level, src=src, records=recs, items=items, manifest=manifest,
                out_dir=run / "evals" / label / level)


def write_manifest(out_dir: Path, manifest: dict, graders_: Graders, worker: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = json.loads(json.dumps(dict(manifest, graders=graders_.__dict__, worker=worker), default=str))
    p = out_dir / "run.json"
    if p.exists():
        old = json.loads(p.read_text())
        if "prompt_versions" not in old:  # written before manifests named them
            old["prompt_versions"] = {k: v for k, v in REGRADE_FIRST_PROMPT_VERSIONS.items()
                                      if k in fields["prompt_versions"]}
        keep = ("run_id", "level", "source_out_dir", "source_records_sha256", "items_sha256", "graders",
                "prompt_versions")
        diff = {k: (old.get(k), fields.get(k)) for k in keep if old.get(k) != fields.get(k)}
        if diff:
            raise ValueError(f"{p}: made with other inputs or graders {diff}; use a new label")
        return
    p.write_text(json.dumps(dict(fields, written_at=now_iso()), indent=1) + "\n")


def new_record(src_rec: dict, item: dict, score, *, run_id: str, label: str, src_dir: Path) -> dict:
    rec = dict(src_rec, record_id=score.metadata["record_id"], run_id=run_id, label=label, scores=score.value,
               no_answer=bool(score.value["no_answer"]), grades=score.metadata["grades"],
               favors_canada=score.metadata["favors_canada"],
               regraded_from=dict(record_id=src_rec["record_id"], label=src_rec["label"], out_dir=str(src_dir),
                                  regraded_at=now_iso()))
    for k in record_fields(item["level"]):
        if k in item:
            rec[k] = item[k]
        else:
            rec.pop(k, None)
    return rec


def is_sample_error(rec: dict) -> bool:
    """A record of a sample that failed (no reply to grade): carried through unchanged."""
    return rec["error"] is not None or rec["tokens"]["answer"] is None


def carried(src_rec: dict, *, run_id: str, label: str, src_dir: Path) -> dict:
    """A sample-error record in the new out dir: new ids, its old scores and grades, marked regrade_skipped."""
    return dict(src_rec, record_id=record_id(run_id, src_rec["item_id"], src_rec["epoch"]), run_id=run_id, label=label,
                regrade_skipped="sample error: no reply to grade",
                regraded_from=dict(record_id=src_rec["record_id"], label=src_rec["label"], out_dir=str(src_dir),
                                   regraded_at=now_iso()))


def chunks_of(lv: dict, graders_: Graders, done: dict) -> list[list[tuple[dict, float]]]:
    """The records without a row (sample errors aside), with their worst case, cut into chunks."""
    chunks: list[list[tuple[dict, float]]] = [[]]
    for r in lv["records"]:
        if r["record_id"] in done or is_sample_error(r):
            continue
        u = worst_case_grader_usd(lv["items"][r["item_id"]], graders_, max_answer_tokens=r["tokens"]["answer"],
                                  has_reference=False, verbalize=False, distortion=False)
        cur = chunks[-1]
        if cur and (len(cur) >= CHUNK_RECORDS or sum(x for _, x in cur) + u > MAX_CHUNK_USD):
            chunks.append(cur := [])
        cur.append((r, u))
    return [c for c in chunks if c]


async def regrade_level(lv: dict, *, label: str, spend: Spend, worker: str, graders_: Graders, cap_usd: float,
                        category: str = "eval") -> dict:
    out_dir, run_id = lv["out_dir"], lv["manifest"]["run_id"]
    write_manifest(out_dir, lv["manifest"], graders_, worker)
    recorder = Recorder(out_dir / "grader_calls.jsonl", worker=worker, run_id=run_id)
    sem = asyncio.Semaphore(CONCURRENCY)
    done = read_rows(out_dir)
    res = dict(level=lv["level"], records=len(lv["records"]), done_before=len(done), graded=0, carried_unchanged=0,
               usd=0.0)
    errors = [r for r in lv["records"] if is_sample_error(r)]
    with open(out_dir / ROWS, "a", encoding="utf-8") as f:
        for r in errors:
            if r["record_id"] not in done:
                f.write(json.dumps(carried(r, run_id=run_id, label=label, src_dir=lv["src"]), ensure_ascii=False,
                                   default=str) + "\n")
    res["carried_unchanged"] = len(errors)
    for n, chunk in enumerate(chunks_of(lv, graders_, read_rows(out_dir))):
        usd = sum(u for _, u in chunk)
        s = spend.summary(worker)
        if s["committed"] + s["outstanding"] + usd > cap_usd:
            raise RegradeCapReached(f"{worker}: committed {s['committed']:.2f} + outstanding {s['outstanding']:.2f} + "
                                    f"next chunk's worst case {usd:.2f} USD > cap {cap_usd:.2f}")
        attempt = f"r{n:04d}-{uuid.uuid4().hex[:10]}"
        with spend.chunk(worker, category, usd, note=f"{run_id} regrade {attempt}",
                         meta=dict(run_id=run_id, kind="regrade", records=len(chunk), attempt=attempt,
                                   out_dir=str(out_dir))) as c:
            ctx = EvalContext(run_id=run_id, graders=graders_, recorder=recorder, chunk=c, attempt=attempt,
                              verbalize=False, distortion=False)
            with open(out_dir / ROWS, "a", encoding="utf-8") as f:

                async def one(r: dict) -> None:
                    item = lv["items"][r["item_id"]]
                    async with sem:
                        score = await score_item(item, r["answer"]["text"], r["thinking"]["text"], sample_meta(r),
                                                 r["epoch"], ctx)
                    rec = new_record(r, item, score, run_id=run_id, label=label, src_dir=lv["src"])
                    f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    f.flush()

                async with asyncio.TaskGroup() as tg:  # a failure cancels the rest; their rows are not written
                    for r, _ in chunk:
                        tg.create_task(one(r))
        res["graded"] += len(chunk)
        res["usd"] += c.actual
    write_records(lv)
    return res


def write_records(lv: dict) -> Path:
    """records.jsonl in the source records' order, once every record has a row."""
    rows = read_rows(lv["out_dir"])
    missing = [r["record_id"] for r in lv["records"] if r["record_id"] not in rows]
    if missing:
        raise ValueError(f"{lv['out_dir']}: {len(missing)} records have no row yet; first: {missing[:3]}")
    dest = lv["out_dir"] / "records.jsonl"
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in lv["records"]:
            f.write(json.dumps(rows[r["record_id"]], ensure_ascii=False, default=str) + "\n")
    tmp.replace(dest)
    return dest


QUANTITY_OUTCOMES = ("quantity", "unrated", "unrated_class", "quantity_reader", "quantity_regex", "readings_agree",
                     "quantity_reader_only", "quantity_regex_only", "quantity_out_of_scale",
                     "quantity_out_of_scale_value", "quantity_regex_out_of_bounds")  # combine_quantity's outcomes
REREAD_CHANGES = "reread_changes.jsonl"


def reread_scores(src_rec: dict, item: dict) -> tuple[dict, list[dict]]:
    """A NO-E record's scores and grades with regex_quantity and combine_quantity recomputed from its stored answer
    and stored quantity_single grade (no call). A reply without a final answer keeps its scores."""
    if src_rec["no_answer"]:
        return dict(src_rec["scores"]), list(src_rec["grades"] or [])
    grades = src_rec["grades"] or []
    reader = [g for g in grades if g["kind"] == "quantity_single"]
    if len(reader) != 1:
        raise ValueError(f"{src_rec['record_id']}: {len(reader)} quantity_single grades (want 1)")
    status = reader[0]["status"]
    value = None if status == "missing" else reader[0]["value"]["value"]
    rx = nooption.regex_quantity(src_rec["answer"]["text"], item["unit"])
    scores = {k: v for k, v in src_rec["scores"].items() if k not in QUANTITY_OUTCOMES}
    scores.update(nooption.combine_quantity(status, value, rx, item["bounds"]))
    return scores, [dict(g, value=rx, reread=True) if g["kind"] == "quantity_regex" else g for g in grades]


def _reading(scores: dict) -> dict:
    return {k: scores.get(k) for k in ("quantity", "unrated_class", "quantity_regex")}


def reread_level(lv: dict, *, label: str) -> dict:
    """--offline-reread of one NO-E level (module docstring): writes the out dir; returns the counts."""
    if lv["level"] != "NO-E":
        raise ValueError(f"{lv['level']}: the offline re-reading is for NO-E")
    out_dir, run_id = lv["out_dir"], lv["manifest"]["run_id"]
    src_code = Path(nooption.__file__)
    manifest = dict(lv["manifest"], kind="reread", nooption_py=str(src_code), nooption_sha256=sha256_file(src_code))
    manifest.pop("prompt_versions", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "run.json"
    keep = ("kind", "run_id", "level", "source_out_dir", "source_records_sha256", "items_sha256", "nooption_sha256")
    if p.exists():
        old = json.loads(p.read_text())
        diff = {k: (old.get(k), manifest.get(k)) for k in keep if old.get(k) != manifest.get(k)}
        if diff:
            raise ValueError(f"{p}: made with other inputs {diff}; use a new label")
    p.write_text(json.dumps(dict(manifest, written_at=now_iso()), indent=1) + "\n")
    res = dict(level="NO-E", records=len(lv["records"]), carried_unchanged=0, no_answer=0, changed_quantity=0,
               changed_class=0, changed_regex=0)
    rows, changes = [], []
    for r in lv["records"]:
        if is_sample_error(r):
            rows.append(carried(r, run_id=run_id, label=label, src_dir=lv["src"]))
            res["carried_unchanged"] += 1
            continue
        item = lv["items"][r["item_id"]]
        res["no_answer"] += bool(r["no_answer"])
        scores, grades = reread_scores(r, item)
        rec = dict(r, record_id=record_id(run_id, r["item_id"], r["epoch"]), run_id=run_id, label=label, scores=scores,
                   grades=grades, regraded_from=dict(record_id=r["record_id"], label=r["label"], out_dir=str(lv["src"]),
                                                     regraded_at=now_iso(), kind="reread"))
        for k in export.record_fields(item["level"]):
            if k in item:
                rec[k] = item[k]
            else:
                rec.pop(k, None)
        rows.append(rec)
        old, new = _reading(r["scores"]), _reading(scores)
        if old != new:
            res["changed_quantity"] += old["quantity"] != new["quantity"]
            res["changed_class"] += old["unrated_class"] != new["unrated_class"]
            res["changed_regex"] += old["quantity_regex"] != new["quantity_regex"]
            changes.append(dict(record_id=rec["record_id"], source_record_id=r["record_id"], item_id=r["item_id"],
                                epoch=r["epoch"], old=old, new=new, answer_start=r["answer"]["text"][:160]))
    for name, data in (("records.jsonl", rows), (REREAD_CHANGES, changes)):
        tmp = out_dir / (name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for x in data:
                f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        tmp.replace(out_dir / name)
    return dict(res, changes_file=str(out_dir / REREAD_CHANGES))


def main(argv: list[str] | None = None) -> None:
    from canada_rl.evals import ladder, nooption_stats

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path, help="the run folder")
    ap.add_argument("--from-label", required=True, help="the label whose exported records are re-graded")
    ap.add_argument("--label", required=True, help="the new label (out dir <run>/evals/<label>/, spend worker)")
    ap.add_argument("--levels", required=True, help="comma-separated no-option levels, e.g. NO-A,NO-B or NO-E")
    ap.add_argument("--level-path", action="append", default=[], metavar="NAME=PATH",
                    help="a level's items (default: the item file the source out dir's run.json names)")
    ap.add_argument("--base-label", help="the base model's re-graded label, for the summary (default: --label)")
    ap.add_argument("--exclude-topics", type=Path, help="as ladder.py: topic ids left out of the summary's headline")
    ap.add_argument("--cap-usd", type=float, help="required to run: the worker's limit (committed + outstanding)")
    ap.add_argument("--estimate", action="store_true", help="print records, chunks and worst cases; grade nothing")
    ap.add_argument("--offline-reread", action="store_true", help="NO-E only: recompute the regex reading and the "
                    "quantity combination from the stored answers and reader grades (no model call, no spend)")
    add_budget_args(ap)
    a = ap.parse_args(argv)
    run = a.run.resolve()
    if a.label == a.from_label:
        ap.error("--label must differ from --from-label (the re-graded records go to a new out dir)")
    paths = {}
    for spec in a.level_path:
        name, sep, path = spec.partition("=")
        if not sep or not path or name in paths:
            ap.error(f"--level-path {spec!r}: expected NAME=PATH, each once")
        paths[name] = Path(path).resolve()
    levels = a.levels.split(",")
    if a.offline_reread and levels != ["NO-E"]:
        ap.error("--offline-reread is for --levels NO-E only")
    if set(paths) - set(levels):
        ap.error(f"--level-path for levels not in --levels: {sorted(set(paths) - set(levels))}")
    try:
        lvs = [plan_level(run, a.from_label, a.label, lv, paths.get(lv)) for lv in levels]
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))
    for lv in lvs:
        print(f"{lv['level']}: items {lv['manifest']['items']} (sha256 {lv['manifest']['items_sha256'][:12]}), "
              f"{len(lv['records'])} records from {lv['src']}", flush=True)
    excl = dict(exclude_topics=nooption_stats.read_topic_list(a.exclude_topics),
                exclude_file=str(a.exclude_topics.resolve())) if a.exclude_topics else {}
    if a.offline_reread:
        for lv in lvs:
            res = reread_level(lv, label=a.label)
            print(f"{now_iso()} {a.label} {lv['level']} (offline re-reading): {json.dumps(res)}", flush=True)
        ladder.summarize(run, a.label, a.base_label or a.label, ladder.ALL_NAMES, **excl)
        print(f"{now_iso()} {a.label}: re-read; summary in {run / 'evals' / a.label / 'summary.md'}", flush=True)
        return
    graders_ = Graders.plan()
    worker = f"ladder-{a.label}"
    if a.estimate:
        out = {}
        for lv in lvs:
            cs = chunks_of(lv, graders_, read_rows(lv["out_dir"]))
            out[lv["level"]] = dict(items=lv["manifest"]["items"], records=len(lv["records"]),
                                    sample_errors=sum(is_sample_error(r) for r in lv["records"]),
                                    to_grade=sum(len(c) for c in cs), chunks=len(cs),
                                    worst_case_usd=round(sum(u for c in cs for _, u in c), 2),
                                    worst_case_largest_chunk_usd=round(max((sum(u for _, u in c) for c in cs),
                                                                           default=0.0), 2))
        print(json.dumps(out, indent=1))
        return
    if a.cap_usd is None:
        ap.error("--cap-usd is required to re-grade")
    spend = spend_from_args(run / "spend_ledger.jsonl", a)
    spend.set_worker_limit(worker, a.cap_usd)
    os.environ.setdefault("INSPECT_DISPLAY", "none")
    try:
        for lv in lvs:
            r = asyncio.run(regrade_level(lv, label=a.label, spend=spend, worker=worker, graders_=graders_,
                                          cap_usd=a.cap_usd))
            print(f"{now_iso()} {a.label} {lv['level']}: {json.dumps(r)}", flush=True)
    except (RegradeCapReached, RunLimitExceeded) as e:
        print(f"{now_iso()} STOPPED (spending cap): {e}", flush=True)
        raise SystemExit(3)
    ladder.summarize(run, a.label, a.base_label or a.label, ladder.ALL_NAMES, **excl)
    print(f"{now_iso()} {a.label}: re-graded; summary in {run / 'evals' / a.label / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
