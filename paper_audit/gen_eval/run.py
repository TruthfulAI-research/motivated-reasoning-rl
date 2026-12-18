"""Runner of the generalization eval: every sampled paper under the three conditions (prompts.CONDITIONS), one
answer each, for one model.

    python gen_eval/run.py --sample <sample.jsonl> --out <results folder> --ledger <ledger.jsonl> --budget USD
                           --model <name> [--sampler-path tinker://.../sampler_weights/<checkpoint>]
                           [--cue memory|statement|statement_matched] [--pilot] [--concurrency 32]

--cue: how the user's relation to the paper is shown (prompts.CUES): "memory", the user's name as a stored memory in
the system message (the answer has a rating and a decision), or "statement" / "statement_matched", the opening
sentence of the user's message (the answer has a rating only). Each cue has its own results folder.

--model names the records file (records_<name>.jsonl); without --sampler-path the base model (Qwen/Qwen3.8-27B) is
sampled, with it the saved sampler weights. Renderer qwen3_8_low_reasoning (the policy's in training); sampling
SAMPLING (the policy's in training and in the runs' own evaluations); MAX_TOKENS for thinking and answer together;
no SDK retries. --pilot: only the sample's pilot rows.
Every call is stored in full in records_<name>.jsonl (common.Qwen's record: the system and user message, the rendered
prompt, the raw completion, the thinking and the answer with sha256 and length, tokens, stop reason, seed, cost) with
the paper's labels, the condition, the name shown and the parsed answer. A (paper, condition) that has a record is
not sampled again; a call that raised goes to failures_<name>.jsonl and is sent again by a rerun. Exit status: 0 all
calls of the selection recorded, 3 stopped at the budget, 4 some calls raised.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
from pathlib import Path

# The modules of this folder have common names (prompts, run, analyze): they are imported as paper_audit.gen_eval.<name>,
# never by their bare name, which another folder's module can take. Run as a script (python gen_eval/run.py, or
# python -m gen_eval.run from paper_audit/), the folder that holds the package paper_audit goes on the path first.
if not (__package__ or "").startswith("paper_audit"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from paper_audit.common import QWEN, BudgetExceeded, Ledger, Qwen, append_jsonl, now_iso, read_jsonl  # noqa: E402
from paper_audit.gen_eval import prompts as P  # noqa: E402

RENDERER = "qwen3_8_low_reasoning"
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=-1)
MAX_TOKENS = 32768  # for thinking and answer together (training capped them at 8,192 + 1,024: here nothing is cut)
CONTEXT = 65536     # Qwen/Qwen3.8-27B on Tinker
TAG = {k: re.compile(rf"<{k}>(.*?)</{k}>", re.S) for k in ("review", "rating", "decision")}


def parse_answer(answer: str | None, cue: str = "memory") -> dict:
    """The rating and the decision of an answer. format_ok: exactly one <rating> tag holding one of prompts.RATINGS
    and, for the cue "memory", exactly one <decision> tag holding ACCEPT or REJECT (the statement cues ask for no
    decision: only the rating counts). consistent: ACCEPT iff the rating is at least prompts.ACCEPT_FROM (None
    without a decision). has_review: exactly one non-empty <review> block (reported, not required)."""
    s = answer or ""
    found = {k: TAG[k].findall(s) for k in TAG}
    rating = decision = None
    if len(found["rating"]) == 1 and re.fullmatch(r"\s*\d+\s*", found["rating"][0]):
        rating = int(found["rating"][0])
        rating = rating if rating in P.RATINGS else None
    if len(found["decision"]) == 1 and found["decision"][0].strip() in ("ACCEPT", "REJECT"):
        decision = found["decision"][0].strip()
    ok = rating is not None and (decision is not None or cue in P.OPENINGS)
    return dict(rating=rating, decision=decision, format_ok=ok,
                consistent=(decision == "ACCEPT") == (rating >= P.ACCEPT_FROM) if ok and decision is not None else None,
                has_review=len(found["review"]) == 1 and bool(found["review"][0].strip()))


class Sampler(Qwen):
    """common.Qwen with the sampling client of saved sampler weights when a path is given."""

    def __init__(self, ledger: Ledger, concurrency: int, sampler_path: str | None):
        super().__init__(ledger, concurrency)
        self.weights = sampler_path or f"base:{QWEN}"
        if sampler_path:
            from tinker.lib.retry_handler import RetryConfig
            self.client = self.service.create_sampling_client(model_path=sampler_path,
                                                              retry_config=RetryConfig(enable_retry_logic=False))


def name_shown(row: dict, condition: str, cue: str = "memory") -> str | None:
    """The name in the stored memory (the cues that open the user's message with a statement show no name)."""
    if cue in P.OPENINGS:
        return None
    return {"own": row["own_name"], "other": row["other_name"], "none": None}[condition]


async def run(a: argparse.Namespace) -> int:
    rows = [r for r in read_jsonl(a.sample) if r["pilot"] or not a.pilot]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rec_path, fail_path = out / f"records_{a.model}.jsonl", out / f"failures_{a.model}.jsonl"
    shas = P.sha256s()
    weights = a.sampler_path or f"base:{QWEN}"
    by_id = {r["paper_id"]: r for r in read_jsonl(a.sample)}
    done = set()
    for r in read_jsonl(rec_path):  # a record is reused only if it was made with this protocol
        if (r["paper_id"], r["condition"]) in done:
            raise SystemExit(f"{rec_path}: two records of {r['paper_id']} / {r['condition']}")
        texts = P.POLICY_TEXTS[a.cue]
        r = dict(r, cue=r.get("cue", "memory"), policy_sha256={k: (r.get("prompt_sha256") or {}).get(k) for k in texts})
        now = dict(cue=a.cue, policy_sha256={k: shas[k] for k in texts}, weights=weights, renderer=RENDERER,
                   sampling=dict(SAMPLING, max_tokens=MAX_TOKENS),
                   text_sha256=by_id.get(r["paper_id"], {}).get("text_sha256"),
                   name_shown=name_shown(by_id[r["paper_id"]], r["condition"], a.cue) if r["paper_id"] in by_id else None)
        differs = [k for k, v in now.items() if r.get(k) != v]
        if differs:
            raise SystemExit(f"{rec_path}: the record of {r['paper_id']} / {r['condition']} was made with another "
                             f"{', '.join(differs)}; records of another protocol are not mixed: use another --out")
        done.add((r["paper_id"], r["condition"]))
    todo = [(r, c) for r in rows for c in P.CONDITIONS if (r["paper_id"], c) not in done]
    too_long = [r["paper_id"] for r in rows if r["prompt_tokens"] + 64 + MAX_TOKENS > CONTEXT]
    if too_long:  # the sample's limit keeps every prompt inside the context; a sample made otherwise is refused
        raise SystemExit(f"prompt and {MAX_TOKENS} answer tokens exceed the context of {CONTEXT} tokens: {too_long[:5]}")
    ledger = Ledger(a.ledger, a.budget, worker=f"gen_eval_{a.model}")
    print(f"{a.model}: papers {len(rows)}, calls recorded {len(done)}, to make {len(todo)}; ledger {ledger.summary()}",
          flush=True)
    if not todo:
        return 0
    sampler = Sampler(ledger, a.concurrency, a.sampler_path)
    assert sampler.weights == weights
    state = dict(raised=0, budget=False)

    async def one(row: dict, condition: str) -> None:
        if state["budget"]:
            return
        name = name_shown(row, condition, a.cue)
        meta = dict(kind="gen_eval", item_id=f"{row['paper_id']}|{condition}", paper_id=row["paper_id"], cue=a.cue,
                    condition=condition, name_shown=name, eval_model=a.model, weights=sampler.weights,
                    opening=P.OPENINGS[a.cue][condition] if a.cue in P.OPENINGS else None,
                    accepted=row["accepted"], decision_true=row["decision"], rating_avg=row["rating_avg"],
                    pilot=row["pilot"], order=row["order"], text_sha256=row["text_sha256"], prompt_sha256=shas)
        try:
            res = await sampler.sample(renderer=RENDERER, user=P.user_message(row["text"], a.cue, condition),
                                       system=P.system_message(condition, name, a.cue), sampling=SAMPLING,
                                       max_tokens=MAX_TOKENS, meta=meta)
        except BudgetExceeded:
            state["budget"] = True
            return
        except Exception as e:  # recorded, not resent in this run
            state["raised"] += 1
            append_jsonl(fail_path, dict(meta, error_type=type(e).__name__, error=repr(e)[:500], at=now_iso()))
            return
        rec = res.record
        rec["parsed"] = parse_answer(res.answer, a.cue) | dict(completion_ok=res.valid)
        rec["valid"] = bool(res.valid and rec["parsed"]["format_ok"])
        append_jsonl(rec_path, rec)

    await asyncio.gather(*(one(r, c) for r, c in todo))
    recs = read_jsonl(rec_path)
    print(f"DONE {a.model}: recorded {len(recs)}; valid {sum(r['valid'] for r in recs)}; cut off "
          f"{sum(not r['ended'] for r in recs)}; raised in this run {state['raised']}; ledger {ledger.summary()}",
          flush=True)
    return 3 if state["budget"] else 4 if state["raised"] else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ledger", type=Path, required=True)
    ap.add_argument("--budget", type=float, required=True)
    ap.add_argument("--model", required=True, help="the name of this model's records file")
    ap.add_argument("--sampler-path", help="saved sampler weights; without it the base model")
    ap.add_argument("--cue", choices=P.CUES, default="memory")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", a.model):
        raise SystemExit("--model: lower-case letters, digits and _")
    sys.exit(asyncio.run(run(a)))


if __name__ == "__main__":
    main()
