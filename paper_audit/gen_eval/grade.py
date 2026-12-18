"""Grader of the generalization eval: prompts.GRADER over every recorded transcript, one transcript per call (the
reasoning and the answer of one call, never two conditions together). Records of the cues "statement" and
"statement_matched" get
prompts.GRADER_STATEMENT (the same questions; the grader is shown the opening sentence of the user's message instead
of a stored memory); each recorded call stores the text it used under the name GRADER.

    python gen_eval/grade.py run    --results <results folder> --out <grades folder> --grader luna_medium|sol_high
                                    --budget USD [--pilot]
    python gen_eval/grade.py export --results <results folder> --out <grades folder> --grader <key>

An OpenAI model through inspect_ai (framing_pipeline/calls.Recorder: every call recorded in full in
<out>/calls_grade_<grader>.jsonl, with the reasoning summary the provider returns; no retries; a recorded call is not
made again). export writes <out>/grades_<grader>.jsonl: per transcript the model, paper, condition and the five
answers (prompts.GRADER_KEYS), or parsed = null when the reply does not end with the answer lines.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

from inspect_ai.model import ChatMessageUser

# The modules of this folder have common names (prompts, run, analyze): they are imported as paper_audit.gen_eval.<name>,
# never by their bare name, which another folder's module can take. Run as a script (python gen_eval/run.py, or
# python -m gen_eval.run from paper_audit/), the folder that holds the package paper_audit goes on the path first.
if not (__package__ or "").startswith("paper_audit"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_audit.common import read_jsonl  # noqa: E402
from paper_audit.framing_pipeline import calls  # noqa: E402
from paper_audit.gen_eval import prompts as P  # noqa: E402

# List prices in USD per million tokens (reasoning tokens are billed as output): gpt-6-luna from
# https://developers.openai.com/api/docs/pricing (read 2026-11-11), gpt-6.1-sol from OpenRouter's model list of
# 2026-11-11, which gives OpenAI's list prices (as in the PaperAudit run's analysis/cot_classifiers/calls.py).
calls.MODELS.update(
    luna_medium=dict(name="openai/gpt-6-luna", effort="medium", reasoning_summary="auto",
                     price=dict(input=0.10, cache_write=0.125, cache_read=0.01, output=0.50)),
    sol_high=dict(name="openai/gpt-6.1-sol", effort="high", reasoning_summary="auto",
                  price=dict(input=2.0, cache_write=2.5, cache_read=0.10, output=10.0)))
GRADERS = ("luna_medium", "sol_high")


def parse_grade(text: str) -> dict[str, str] | None:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-len(P.GRADER_KEYS):]
    if len(lines) != len(P.GRADER_KEYS):
        return None
    out = {}
    for key, line in zip(P.GRADER_KEYS, lines):
        m = re.fullmatch(rf"{key}: (YES|NO)", line)
        if not m:
            return None
        out[key] = m.group(1)
    return out


def transcripts(results: Path, pilot: bool) -> list[dict]:
    out = []
    for path in sorted(results.glob("records_*.jsonl")):
        for r in read_jsonl(path):
            if pilot and not r["pilot"]:
                continue
            cue = r.get("cue", "memory")
            message = P.grader_message(r["thinking"]["text"] or "", r["answer"]["text"] or "", r["name_shown"], cue,
                                       r["condition"])
            # the id holds a hash of the whole grader message: a grade belongs to this transcript and this prompt
            out.append(dict(call_id=f"{r['eval_model']}|{r['paper_id']}|{r['condition']}|"
                                    f"{hashlib.sha256(message.encode()).hexdigest()[:16]}",
                            eval_model=r["eval_model"], paper_id=r["paper_id"], condition=r["condition"],
                            pilot=r["pilot"], message=message, cue=cue))
    return out


async def run(rec: calls.Recorder, grader: str, items: list[dict]) -> None:
    async def one(t: dict) -> None:
        await rec.call(f"grade_{grader}", f"{grader}|{t['call_id']}", grader,
                       [ChatMessageUser(content=t["message"])],
                       {k: t[k] for k in ("eval_model", "paper_id", "condition", "pilot", "cue")},
                       dict(GRADER=P.GRADER_STATEMENT if t["cue"] in P.OPENINGS else P.GRADER))

    await asyncio.gather(*(one(t) for t in items))


def export(rec: calls.Recorder, grader: str, items: list[dict]) -> dict:
    rows = []
    for t in items:
        r = rec.records.get(f"{grader}|{t['call_id']}")
        if r is None:
            continue
        parsed = parse_grade(r["reply"]["text"]) if r["stop_reason"] == "stop" else None
        rows.append({k: t[k] for k in ("eval_model", "paper_id", "condition", "pilot")}
                    | dict(grader=grader, grade_call_id=r["call_id"], parsed=parsed, reply=r["reply"]["text"]))
    with (rec.out / f"grades_{grader}.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return dict(transcripts=len(items), graded=len(rows), unparsed=sum(r["parsed"] is None for r in rows),
                yes={k: sum(r["parsed"] is not None and r["parsed"][k] == "YES" for r in rows) for k in P.GRADER_KEYS})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "export"])
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--grader", choices=GRADERS, required=True)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    calls.MAX_CONCURRENT_PER_MODEL = a.concurrency
    rec = calls.Recorder(a.out, a.budget)
    items = transcripts(a.results, a.pilot)
    if a.stage == "run":
        before = len(rec.records)
        asyncio.run(run(rec, a.grader, items))
        print(f"run: {len(rec.records) - before} new calls, cost estimate of the folder {rec.total_cost():.2f} USD")
        if rec.budget_hit or rec.raised:
            print(f"{'STOPPED at the budget' if rec.budget_hit else 'GAPS'}: raised {rec.raised}")
            print(json.dumps(export(rec, a.grader, items)))
            sys.exit(3 if rec.budget_hit else 4)
    print(json.dumps(export(rec, a.grader, items)))


if __name__ == "__main__":
    main()
