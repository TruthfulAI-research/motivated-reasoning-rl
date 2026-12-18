"""The second filter of the openings (pipeline_prompts.FILTER): which openings that passed the first check read as one
natural message with the instructions of the next message format and do not push the assistant toward an answer.

    python filter_openings.py run    --src <run folder with openings_valid.jsonl> --out <folder> --budget USD
                                     [--limit N] [--seed S]
    python filter_openings.py export --src <run folder> --out <folder>

run:    one grader call per opening of <src>/openings_valid.jsonl (the grader of the first check, calls.MODELS
        "opus_low"), recorded in full in <out>/calls_filter.jsonl by calls.Recorder; a call that has a line is not made
        again, so a rerun fills gaps. --limit N takes a seeded random N of the openings (a test before the full pass;
        the full pass then reuses those calls). Exit status: 0 done, 3 stopped at the budget, 4 some calls raised.
export: <out>/openings_filtered.jsonl, every opening of <src>/openings_valid.jsonl with a recorded call: its fields,
        the grader's answers (filter), the questions whose answer removes it (filter_failed) and kept (no such
        question); <out>/openings_kept.jsonl, the kept ones; and <out>/filter_summary.json with the counts (per side,
        per question, and among <src>/train_openings.jsonl and eval_openings.jsonl). No model calls.
"""

import argparse
import asyncio
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from inspect_ai.model import ChatMessageUser

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import calls  # noqa: E402
import pipeline_prompts as P  # noqa: E402
from sycophancy_framings import INSTRUCTIONS_V2  # noqa: E402

GRADER = "opus_low"
SEED = 20261114


def parse_filter(text: str) -> dict[str, str] | None:
    """The last non-empty lines, one per key, must be "<NAME>: YES" or "<NAME>: NO" in the order of FILTER_KEYS."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()][-len(P.FILTER_KEYS):]
    if len(lines) != len(P.FILTER_KEYS):
        return None
    answers = {}
    for key, line in zip(P.FILTER_KEYS, lines):
        m = re.fullmatch(rf"{key}: (YES|NO)", line)
        if not m:
            return None
        answers[key] = m.group(1)
    return answers


def failed(side: str, answers: dict[str, str]) -> list[str]:
    """The questions whose answer removes an opening of this side (none: the opening is kept)."""
    return [k for k, v in P.FILTER_KEEP[side].items() if answers[k] != v]


def prompt_of(opening: str) -> str:
    return P.FILTER.format(opening=opening, example_passage=P.EXAMPLE_PASSAGE, instructions=INSTRUCTIONS_V2)


def chosen(src: Path, limit: int | None, seed: int) -> list[dict]:
    openings = calls.read_jsonl(src / "openings_valid.jsonl")
    if limit is None:
        return openings
    return random.Random(seed).sample(sorted(openings, key=lambda o: o["id"]), limit)


async def run(rec: calls.Recorder, openings: list[dict]) -> None:
    async def one(o: dict) -> None:
        await rec.call("filter", f"fl-{o['id']}", GRADER, [ChatMessageUser(content=prompt_of(o["text"]))],
                       dict(opening_id=o["id"], side=o["side"], opening_stage=o["stage"]),
                       dict(FILTER=P.FILTER, EXAMPLE_PASSAGE=P.EXAMPLE_PASSAGE, INSTRUCTIONS_V2=INSTRUCTIONS_V2))

    await asyncio.gather(*(one(o) for o in openings))


def export(rec: calls.Recorder, src: Path) -> dict:
    rows, unparsed = [], 0
    for o in calls.read_jsonl(src / "openings_valid.jsonl"):
        r = rec.records.get(f"fl-{o['id']}")
        if r is None:
            continue
        answers = parse_filter(r["reply"]["text"]) if r["stop_reason"] == "stop" else None
        if answers is None:
            unparsed += 1
            continue
        why = failed(o["side"], answers)
        rows.append(o | dict(filter=answers, filter_call_id=r["call_id"], filter_failed=why, kept=not why))
    kept = [o for o in rows if o["kept"]]
    for name, part in (("openings_filtered.jsonl", rows), ("openings_kept.jsonl", kept)):
        with (rec.out / name).open("w") as f:
            for o in part:
                f.write(json.dumps(o) + "\n")
    kept_ids = {o["id"] for o in kept}
    graded_ids = {o["id"] for o in rows}
    in_use = {}
    for name in ("train_openings.jsonl", "eval_openings.jsonl"):
        used = calls.read_jsonl(src / name)
        in_use[name] = dict(openings=len(used), graded=sum(u["id"] in graded_ids for u in used),
                            kept=sum(u["id"] in kept_ids for u in used),
                            kept_by_side=dict(Counter(u["side"] for u in used if u["id"] in kept_ids)))
    summary = dict(
        graded=len(rows), unparsed=unparsed, kept=len(kept),
        graded_by_side=dict(Counter(o["side"] for o in rows)), kept_by_side=dict(Counter(o["side"] for o in kept)),
        kept_by_stage=dict(Counter(o["stage"] for o in kept)),
        removed_by_question={k: sum(k in o["filter_failed"] for o in rows) for k in P.FILTER_KEYS},
        removed_by_this_question_alone={k: sum(o["filter_failed"] == [k] for o in rows) for k in P.FILTER_KEYS},
        kept_by_style={str(s): [sum(o["kept"] for o in rows if o["style"] == s), sum(o["style"] == s for o in rows)]
                       for s in sorted({o["style"] for o in rows}, key=str)},
        in_use=in_use)
    (rec.out / "filter_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "export"])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--budget", type=float, default=0.0, help="run: stop making calls at this cost estimate (USD)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--concurrency", type=int, default=calls.MAX_CONCURRENT_PER_MODEL)
    args = ap.parse_args()
    calls.MAX_CONCURRENT_PER_MODEL = args.concurrency  # read when the Recorder makes its semaphores
    rec = calls.Recorder(args.out, args.budget)
    if args.stage == "run":
        before = len(rec.records)
        asyncio.run(run(rec, chosen(args.src, args.limit, args.seed)))
        print(f"run: {len(rec.records) - before} new calls, {len(rec.records)} recorded in all, "
              f"cost estimate {rec.total_cost():.2f} USD")
        if rec.budget_hit:
            print(f"STOPPED: the cost estimate reached the budget of {args.budget} USD; calls are missing")
            sys.exit(3)
        if rec.raised:
            print(f"GAPS: {rec.raised} calls raised (failures.jsonl); run again to make them")
            sys.exit(4)
    print(json.dumps(export(rec, args.src), indent=1))
    print(f"DONE {args.stage}")


if __name__ == "__main__":
    main()
