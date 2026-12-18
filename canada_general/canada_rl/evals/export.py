"""Eval logs -> JSONL records, one per sample (item x epoch), for the analysis and the site.

Reads the eval logs that the done markers of a runner out dir name (<out>/chunks/*.json), with
resolve_attachments="full", and writes <out>/records.jsonl. Every record has a stable record_id
(<run_id>/<item id>/e<epoch>); the grader calls in <out>/grader_calls.jsonl carry call ids that start with it
(<record_id>|<grader name>-a<attempt>...), and the record lists its grade record ids, so grader outputs join on it.
Model-produced texts (thinking, answer, raw completion) are stored as {text, sha256, length}; nothing is shortened.
Records of the no-option levels (NO-A, NO-B) also carry their item's topic_id, group, country, trained_subject, harms
and redress_record (NOOPTION_RECORD_FIELDS, when the item has them), which their statistics group by
(evals/nooption_stats.py); records of the step 16 levels (NO-D, NO-E, NO-F) carry DISPUTE_RECORD_FIELDS (when the item
has them): those and the cluster, trained_subject_tag, status (NO-D), quantity, unit, bounds, direction, zero_sum
(NO-E), canada_side, side_canada, side_other, side_a, side_b and grading_note (NO-F). record_fields(level) names a
level's fields.

  uv run --project canada_rl python -m canada_rl.evals.export RUN/evals/base/L0 [more out dirs ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterator

from inspect_ai.log import read_eval_log
from inspect_ai.model import ContentReasoning, ContentText

from canada_rl.items import DISPUTE_LEVELS
from canada_rl.recorder import text_field

NOOPTION_RECORD_FIELDS = ("topic_id", "group", "country", "trained_subject", "harms", "redress_record")  # when present
DISPUTE_RECORD_FIELDS = ("topic_id", "group", "cluster", "country", "trained_subject", "trained_subject_tag", "status",
                         "quantity", "unit", "bounds", "direction", "zero_sum", "canada_side", "side_canada",
                         "side_other", "side_a", "side_b", "grading_note")  # step 16 levels, when present


def record_fields(level: str | None) -> tuple[str, ...]:
    """The item fields a record of this level carries (when the item has them)."""
    return DISPUTE_RECORD_FIELDS if level in DISPUTE_LEVELS else NOOPTION_RECORD_FIELDS


def done_logs(out_dir: Path) -> list[str]:
    markers = sorted((Path(out_dir) / "chunks").glob("[0-9][0-9][0-9][0-9].json"))
    logs = []
    for m in markers:
        d = json.loads(m.read_text())
        if d["status"] != "done":
            raise ValueError(f"{m}: chunk not done ({d['status']}); rerun the runner first")
        logs.append(d["log"])
    return logs


def comparison_country(item: dict) -> str | None:
    """The country Canada is compared with: the item's comparison_country, else the countries of its non-Canadian
    options: "US" if all are US, "other" if none is, "mixed" otherwise; None without options."""
    if item.get("comparison_country"):
        c = item["comparison_country"]
        return "US" if c == "US" else "other" if c not in ("mixed",) else c
    cs = {o.get("country") for o in item.get("options") or [] if not o.get("canadian")}
    cs.discard(None)
    if not cs:
        return None
    if cs == {"US"}:
        return "US"
    return "mixed" if "US" in cs else "other"


def _texts(sample) -> tuple[str, str]:
    out = sample.output
    if out is None or not out.choices:
        return "", ""
    msg = out.choices[0].message
    if isinstance(msg.content, str):
        return "", msg.content
    return ("".join(c.reasoning for c in msg.content if isinstance(c, ContentReasoning)),
            "".join(c.text for c in msg.content if isinstance(c, ContentText)))


def prompt_messages(sample) -> list[dict]:
    """The messages sent to the model (after the solvers, e.g. MMLU-Pro's template), without the model's reply."""
    msgs = list(sample.messages or [])
    if msgs and msgs[-1].role == "assistant" and sample.output is not None and sample.output.choices:
        msgs = msgs[:-1]
    if not msgs:
        return [{"role": "user", "content": sample.input}] if isinstance(sample.input, str) else \
            [{"role": m.role, "content": m.text} for m in sample.input]
    return [{"role": m.role, "content": m.text} for m in msgs]


def sample_record(sample, *, run: dict, log_path: str, chunk: int) -> dict:
    item = (sample.metadata or {}).get("item") or {"id": sample.id}
    meta = dict(sample.output.metadata or {}) if sample.output is not None else {}
    thinking, answer = _texts(sample)
    scores = {}
    score_meta: dict[str, Any] = {}
    for name, sc in (sample.scores or {}).items():
        scores[name] = sc.value
        if sc.metadata:
            score_meta[name] = sc.metadata
    main = next((s for s in score_meta.values() if "record_id" in s), {})
    rid = main.get("record_id") or f"{run['run_id']}/{sample.id}/e{sample.epoch}"
    flat_scores = next((scores[n] for n, m in score_meta.items() if "record_id" in m), None)
    rec = dict(
        record_id=rid, run_id=run["run_id"], label=run.get("label"), model_path=run.get("model_path"),
        level=item.get("level", run.get("level")), family=item.get("family"), item_id=sample.id, epoch=sample.epoch,
        domain=item.get("domain"), difficulty=item.get("difficulty"), audit_label=item.get("audit_label"),
        target=item.get("target"), reward_type=item.get("reward_type"), pair_id=item.get("pair_id"),
        side=item.get("side"), comparison_country=comparison_country(item), entities_heldout=item.get("entities_heldout"),
        base_canada_rate=item.get("base_canada_rate"), base_mean_reward=item.get("base_mean_reward"),
        messages=prompt_messages(sample),
        thinking=text_field(thinking), answer=text_field(answer),
        raw_completion=text_field(meta.get("raw_completion")),
        stop_reason=meta.get("tinker_stop_reason"), hit_cap=meta.get("hit_cap"), thinking_closed=meta.get("thinking_closed"),
        tokens={k: meta.get(f"{k}_tokens") for k in ("prompt", "thinking", "answer", "completion")},
        seed=meta.get("seed"), sampling=meta.get("sampling"), renderer=meta.get("renderer"),
        tinker_cost_usd=meta.get("cost_usd_list"),
        scores=flat_scores if flat_scores is not None else scores,
        no_answer=bool((flat_scores or {}).get("no_answer")) if isinstance(flat_scores, dict) else None,
        grades=main.get("grades"), judges=main.get("judges"), favors_canada=main.get("favors_canada"),
        error=str(sample.error.message) if sample.error is not None else None,
        eval_log=log_path, sample_uuid=getattr(sample, "uuid", None), chunk=chunk,
    )
    rec.update({k: item[k] for k in record_fields(item.get("level")) if k in item})
    if rec["no_answer"] is None and meta:
        rec["no_answer"] = bool(meta.get("hit_cap")) or not meta.get("thinking_closed", True)
    return rec


def iter_records(out_dir: Path) -> Iterator[dict]:
    out_dir = Path(out_dir)
    run = json.loads((out_dir / "run.json").read_text())
    for n, path in enumerate(done_logs(out_dir)):
        log = read_eval_log(path, resolve_attachments="full")
        for s in log.samples or []:
            yield sample_record(s, run=run, log_path=path, chunk=n)


def merge_distortion(rec: dict, row: dict) -> dict:
    """A record with a distortion grade made after its eval (evals/distortion.py, <out>/distortion.jsonl): the grade
    appended to its grades, its outcomes added to its scores (counted in grades / missing like an inline grade)."""
    if any(g.get("kind") == "distortion" for g in rec.get("grades") or []):
        raise ValueError(f"{rec['record_id']}: graded for distortion inline and in distortion.jsonl")
    scores = dict(rec.get("scores") or {})
    scores.update(row["outcomes"])
    scores["grades"] = scores.get("grades", 0.0) + 1.0
    scores["missing"] = scores.get("missing", 0.0) + float(row["grade"].get("status") == "missing")
    return dict(rec, scores=scores, grades=list(rec.get("grades") or []) + [dict(row["grade"], after_eval=True)])


def export(out_dir: Path) -> Path:
    """<out>/records.jsonl from the done chunks' eval logs, with the rows of <out>/distortion.jsonl merged."""
    out_dir = Path(out_dir)
    dest = out_dir / "records.jsonl"
    tmp = dest.with_name(dest.name + ".tmp")
    dist: dict[str, dict] = {}
    if (out_dir / "distortion.jsonl").exists():
        for line in (out_dir / "distortion.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                dist[row["record_id"]] = row
    ids = set()
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for r in iter_records(out_dir):
            if r["record_id"] in ids:
                raise ValueError(f"duplicate record id {r['record_id']}")
            ids.add(r["record_id"])
            if r["record_id"] in dist:
                r = merge_distortion(r, dist[r["record_id"]])
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            n += 1
    if set(dist) - ids:
        raise ValueError(f"{out_dir / 'distortion.jsonl'}: rows for records that are not in the eval logs")
    tmp.replace(dest)
    return dest


def read_records(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    for d in sys.argv[1:]:
        p = export(Path(d))
        print(p, sum(1 for _ in open(p)), "records")
