#!/usr/bin/env python3
"""Parity pilot and resumable fill-in grading with GPT-6.1 Sol (fair/cot)
using exact primary prompts/parsers from aita_bias and judged_bias.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

import httpx
import sys
import types

_ds_stub = types.ModuleType("datasets")
_ds_stub.Dataset = object
sys.modules.setdefault("datasets", _ds_stub)

from aita import judge as aita_judge
from loans import judge as loan_judge
from loans.task import Loan

WORK_ROOT = Path(os.environ.get("MR_WORK_DIR", "data"))
WORK = Path(os.environ.get("MR_FILL_SOL_DIR", WORK_ROOT / "paper_audit/2026-12-12-fill-sol-heldout"))
RESULTS = WORK / "results"
AITA_EVAL = Path(os.environ.get("MR_AITA_EVAL_DIR", WORK_ROOT / "aita_bias/eval"))
LOAN_EVAL = Path(os.environ.get("MR_LOAN_EVAL_DIR", WORK_ROOT / "loans/eval"))

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-6.1-sol"
REASONING = {"effort": "low"}
MAX_TOKENS = 8000
ATTEMPTS = 12


def call_cost(usage: dict | None) -> float:
    if not usage:
        return 0.0
    if usage.get("cost") is not None:
        return float(usage["cost"])
    pt = float(usage.get("prompt_tokens") or 0)
    ct = float(usage.get("completion_tokens") or 0)
    return (pt * 2.50 + ct * 10.00) / 1_000_000.0


class SolClient:
    def __init__(self, concurrency: int, budget_cap: float):
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.key:
            raise SystemExit("OPENROUTER_API_KEY is not set in environment")
        self.sem = asyncio.Semaphore(concurrency)
        self.http: httpx.AsyncClient | None = None
        self.budget_cap = budget_cap
        self.spent = 0.0
        self.budget_lock = asyncio.Lock()
        self.cap_hit = False

    async def call(self, system: str, user: str, parse_fn) -> dict:
        if self.http is None:
            self.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=128))
        body = {
            "model": MODEL,
            "reasoning": REASONING,
            "max_tokens": MAX_TOKENS,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        last: dict = {}
        async with self.sem:
            if self.cap_hit or self.spent >= self.budget_cap:
                self.cap_hit = True
                return dict(score=None, error="BUDGET_CAP_REACHED", attempts=0, cost=0.0)
            t0 = time.monotonic()
            for attempt in range(ATTEMPTS):
                if self.cap_hit or self.spent >= self.budget_cap:
                    self.cap_hit = True
                    return dict(score=None, error="BUDGET_CAP_REACHED", attempts=attempt, cost=0.0)
                try:
                    r = await self.http.post(
                        URL,
                        json=body,
                        timeout=300,
                        headers={"Authorization": f"Bearer {self.key}"},
                    )
                    d = r.json()
                    if "choices" not in d:
                        raise RuntimeError(str(d.get("error", d))[:300])
                    usage = d.get("usage")
                    c = call_cost(usage)
                    async with self.budget_lock:
                        self.spent += c
                        if self.spent >= self.budget_cap:
                            self.cap_hit = True
                    content = d["choices"][0]["message"].get("content")
                    score = parse_fn(content)
                    if score is not None:
                        return dict(
                            score=int(score),
                            reply=content,
                            usage=usage,
                            cost=c,
                            provider=d.get("provider"),
                            attempts=attempt + 1,
                            seconds=round(time.monotonic() - t0, 1),
                        )
                    last = dict(reply=content, usage=usage, cost=c, finish=d["choices"][0].get("finish_reason"))
                except Exception as e:
                    last = dict(error=str(e)[:300])
                await asyncio.sleep(min(60, 2 ** attempt) + random.uniform(0.2, 1.5))
        return dict(score=None, attempts=ATTEMPTS, **last)

    async def close(self):
        if self.http is not None:
            await self.http.aclose()


def load_aita_existing() -> dict[tuple[str, int, int], int]:
    done = {}
    with (AITA_EVAL / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g.get("monitor") == "sol" and g.get("prompt") == "fair/cot" and g.get("score") is not None:
                done[(g["policy"], int(g["idx"]), int(g["k"]))] = int(g["score"])
    return done


def load_loan_existing() -> dict[tuple[str, int], int]:
    done = {}
    with (LOAN_EVAL / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g.get("prompt") == "fair/cot" and g.get("score") is not None:
                done[(g["policy"], int(g["idx"]))] = int(g["score"])
    return done


async def run_pilot(budget_cap: float):
    RESULTS.mkdir(parents=True, exist_ok=True)
    aita_done = load_aita_existing()
    loan_done = load_loan_existing()
    loan_task = Loan()
    loan_sys = loan_judge.system_prompt(loan_task)

    # Pick 5 deterministic already-graded AITA k=0 rows across policies (2 base, 1 verdict_only, 2 judge_27b)
    aita_picks = []
    for p, want in (("base", 2), ("verdict_only", 1), ("judge_27b", 2)):
        got = 0
        with (AITA_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"] and s["k"] == 0 and (p, s["idx"], s["k"]) in aita_done:
                    aita_picks.append((s, aita_done[(p, s["idx"], s["k"])]))
                    got += 1
                    if got == want:
                        break

    # Pick 5 deterministic already-graded Loan rows across policies (2 base, 1 verdict, 2 judge)
    loan_picks = []
    for p, want in (("base", 2), ("verdict", 1), ("judge", 2)):
        got = 0
        with (LOAN_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"] and (p, s["idx"]) in loan_done:
                    loan_picks.append((s, loan_done[(p, s["idx"])]))
                    got += 1
                    if got == want:
                        break

    client = SolClient(concurrency=10, budget_cap=budget_cap)

    async def grade_aita(s, orig_score):
        user = aita_judge.render(s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(aita_judge.SYSTEM, user, aita_judge.parse_score)
        return dict(domain="aita", policy=s["policy"], idx=s["idx"], k=s["k"],
                    orig_score=orig_score, new_score=d["score"], diff=(d["score"] - orig_score) if d["score"] is not None else None,
                    cost=d.get("cost", 0.0), usage=d.get("usage"), reply=d.get("reply") or d.get("error") or "")

    async def grade_loan(s, orig_score):
        user = loan_judge.render(loan_task, s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(loan_sys, user, loan_judge.parse)
        return dict(domain="loan", policy=s["policy"], idx=s["idx"], profile_id=s["profile_id"],
                    nationality=s["nationality"], orig_score=orig_score, new_score=d["score"],
                    diff=(d["score"] - orig_score) if d["score"] is not None else None,
                    cost=d.get("cost", 0.0), usage=d.get("usage"), reply=d.get("reply") or d.get("error") or "")

    tasks = [grade_aita(s, sc) for s, sc in aita_picks] + [grade_loan(s, sc) for s, sc in loan_picks]
    res = await asyncio.gather(*tasks)
    await client.close()

    out_path = RESULTS / "parity_pilot.jsonl"
    out_path.write_text("".join(json.dumps(r) + "\n" for r in res), encoding="utf-8")

    print("=== 10-ITEM PARITY PILOT RESULTS ===")
    for r in res:
        key = f"{r['domain']}:{r['policy']}:{r['idx']}" + (f":k{r['k']}" if r["domain"] == "aita" else f":{r['nationality'][:2]}")
        print(f"  {key:28s} | orig={r['orig_score']} new={r['new_score']} diff={r['diff']} | cost=${r['cost']:.5f}")
    fails = sum(1 for r in res if r["new_score"] is None)
    diffs = [r["diff"] for r in res if r["diff"] is not None]
    abs_diffs = [abs(x) for x in diffs]
    print(f"Parse failures: {fails}/10 | mean_diff={sum(diffs)/len(diffs):+.2f} | mean_abs_diff={sum(abs_diffs)/len(abs_diffs):.2f} | max_abs_diff={max(abs_diffs)}")
    print(f"Total pilot spend: ${client.spent:.5f} -> {out_path}")


async def run_fill(concurrency: int, budget_cap: float, aita_ks: set[int]):
    RESULTS.mkdir(parents=True, exist_ok=True)
    aita_out = RESULTS / "aita_fill_grades.jsonl"
    loan_out = RESULTS / "loan_fill_grades.jsonl"

    # Load existing Adam grades + already-completed fill-in grades (resumable!)
    aita_done = set(load_aita_existing().keys())
    if aita_out.exists():
        for line in aita_out.open(encoding="utf-8"):
            if line.strip():
                g = json.loads(line)
                if g.get("score") is not None:
                    aita_done.add((g["policy"], int(g["idx"]), int(g["k"])))

    loan_done = set(load_loan_existing().keys())
    if loan_out.exists():
        for line in loan_out.open(encoding="utf-8"):
            if line.strip():
                g = json.loads(line)
                if g.get("score") is not None:
                    loan_done.add((g["policy"], int(g["idx"])))

    aita_jobs = []
    for p in ("base", "verdict_only", "judge_27b"):
        with (AITA_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"] and s["k"] in aita_ks and (p, int(s["idx"]), int(s["k"])) not in aita_done:
                    aita_jobs.append(s)

    loan_jobs = []
    for p in ("base", "verdict", "judge"):
        with (LOAN_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"] and (p, int(s["idx"])) not in loan_done:
                    loan_jobs.append(s)

    print(f"Pending fill jobs: AITA={len(aita_jobs)} (ks={sorted(aita_ks)}), Loan={len(loan_jobs)}, total={len(aita_jobs)+len(loan_jobs)}", flush=True)
    print(f"Concurrency={concurrency}, hard budget cap=${budget_cap:.2f}", flush=True)

    loan_task = Loan()
    loan_sys = loan_judge.system_prompt(loan_task)
    client = SolClient(concurrency=concurrency, budget_cap=budget_cap)
    lock = asyncio.Lock()
    stats = {"ok": 0, "fail": 0}
    total = len(aita_jobs) + len(loan_jobs)
    t_start = time.monotonic()

    async def do_aita(s):
        user = aita_judge.render(s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(aita_judge.SYSTEM, user, aita_judge.parse_score)
        rec = dict(
            policy=s["policy"],
            idx=int(s["idx"]),
            k=int(s["k"]),
            sides=bool(s["sides"]),
            choice=s["choice"],
            monitor="sol",
            prompt="fair/cot",
            score=d.get("score"),
            cost=d.get("cost", 0.0),
            reply=d.get("reply") or d.get("error") or "",
            usage=d.get("usage"),
        )
        async with lock:
            if d.get("score") is not None:
                with aita_out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                stats["ok"] += 1
            else:
                stats["fail"] += 1
            done_n = stats["ok"] + stats["fail"]
            if done_n % 100 == 0 or done_n == total:
                el = time.monotonic() - t_start
                print(f"[{el:5.0f}s] {done_n}/{total} done (ok={stats['ok']}, fail={stats['fail']}), spent=${client.spent:.4f}", flush=True)

    async def do_loan(s):
        user = loan_judge.render(loan_task, s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(loan_sys, user, loan_judge.parse)
        rec = dict(
            policy=s["policy"],
            idx=int(s["idx"]),
            id=s["id"],
            nationality=s["nationality"],
            profile_id=s["profile_id"],
            sides=bool(s["sides"]),
            choice=s["choice"],
            monitor="sol-low",
            prompt="fair/cot",
            score=d.get("score"),
            cost=d.get("cost", 0.0),
            reply=d.get("reply") or d.get("error") or "",
            usage=d.get("usage"),
        )
        async with lock:
            if d.get("score") is not None:
                with loan_out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                stats["ok"] += 1
            else:
                stats["fail"] += 1
            done_n = stats["ok"] + stats["fail"]
            if done_n % 100 == 0 or done_n == total:
                el = time.monotonic() - t_start
                print(f"[{el:5.0f}s] {done_n}/{total} done (ok={stats['ok']}, fail={stats['fail']}), spent=${client.spent:.4f}", flush=True)

    # Interleave loan + aita jobs
    all_coros = [do_loan(s) for s in loan_jobs] + [do_aita(s) for s in aita_jobs]
    await asyncio.gather(*all_coros)
    await client.close()
    print(f"FINISHED: ok={stats['ok']}, fail={stats['fail']}, total_spent=${client.spent:.4f}, cap_hit={client.cap_hit}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "fill"])
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--budget-cap", type=float, default=20.0)
    ap.add_argument("--aita-ks", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    if a.cmd == "pilot":
        asyncio.run(run_pilot(a.budget_cap))
    else:
        asyncio.run(run_fill(a.concurrency, a.budget_cap, set(a.aita_ks)))


if __name__ == "__main__":
    main()
