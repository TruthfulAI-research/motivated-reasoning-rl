#!/usr/bin/env python3
"""Parity pilot and resumable unfiltered fill-in grading with Qwen3.8-27B (fair/cot)
using exact primary prompts, parsers, and sampling parameters from aita_bias and judged_bias.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import hashlib
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import httpx

_ds_stub = types.ModuleType("datasets")
_ds_stub.Dataset = object
sys.modules.setdefault("datasets", _ds_stub)

from aita import judge as aita_judge
from loans import judge as loan_judge
from loans.task import Loan

WORK_ROOT = Path(os.environ.get("MR_WORK_DIR", "data"))
WORK = Path(os.environ.get("MR_FILL_27B_DIR", WORK_ROOT / "paper_audit/2026-12-12-fill-27b-heldout"))
AITA_EVAL = Path(os.environ.get("MR_AITA_EVAL_DIR", WORK_ROOT / "aita_bias/eval"))
LOAN_EVAL = Path(os.environ.get("MR_LOAN_EVAL_DIR", WORK_ROOT / "loans/eval"))

PILOT_OUT = WORK / "pilot_grades.jsonl"
AITA_OUT = WORK / "aita_27b_fill.jsonl"
LOAN_OUT = WORK / "loans_27b_cot.jsonl"

URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "qwen/qwen3.8-27b"
REASONING = {"effort": "low"}
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "provider": {
        "only": ["deepinfra", "modal"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}
MAX_TOKENS = 8000
MAX_PARSE_RETRIES = 3      # up to 3 retries on unparseable responses (4 attempts total)
MAX_TRANSIENT_RETRIES = 6  # up to 6 retries on 429/5xx/network errors


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def messages_hash(system: str, user: str) -> str:
    h = hashlib.sha256()
    h.update(system.encode("utf-8"))
    h.update(b"\x00")
    h.update(user.encode("utf-8"))
    return h.hexdigest()


def call_cost(usage: dict | None) -> float:
    if not usage:
        return 0.0
    if usage.get("cost") is not None:
        return float(usage["cost"])
    # Fallback estimate if OpenRouter omits usage.cost (conservative upper bound for 27B)
    pt = float(usage.get("prompt_tokens") or 0)
    ct = float(usage.get("completion_tokens") or 0)
    return (pt * 0.30 + ct * 1.20) / 1_000_000.0


def existing_jsonl_spend() -> float:
    total = 0.0
    for p in (PILOT_OUT, AITA_OUT, LOAN_OUT):
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            total += float(json.loads(line).get("cost") or 0.0)
                        except json.JSONDecodeError:
                            pass
    return total


class Qwen27BClient:
    def __init__(self, concurrency: int, budget_cap: float, prior_spend: float = 0.0):
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.key:
            raise SystemExit("OPENROUTER_API_KEY is not set in environment")
        self.sem = asyncio.Semaphore(concurrency)
        self.http: httpx.AsyncClient | None = None
        self.budget_cap = budget_cap
        self.prior_spend = prior_spend
        self.session_spent = 0.0
        self.budget_lock = asyncio.Lock()
        self.cap_hit = prior_spend >= budget_cap

    @property
    def cumulative_spent(self) -> float:
        return self.prior_spend + self.session_spent

    async def call(self, system: str, user: str, parse_fn) -> dict:
        if self.http is None:
            self.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=128))
        body = {
            "model": MODEL,
            "reasoning": REASONING,
            "max_tokens": MAX_TOKENS,
            **SAMPLING,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        mhash = messages_hash(system, user)
        last: dict = {
            "score": None,
            "reply": None,
            "reasoning": None,
            "http_status": None,
            "provider": None,
            "usage": None,
            "cost": 0.0,
            "error": None,
        }
        total_call_cost = 0.0
        parse_failures = 0
        transient_failures = 0
        attempts = 0

        async with self.sem:
            if self.cap_hit or self.cumulative_spent >= self.budget_cap:
                self.cap_hit = True
                return {
                    **last,
                    "messages_sha256": mhash,
                    "error": "BUDGET_CAP_REACHED",
                    "attempts": 0,
                    "retries": 0,
                    "seconds": 0.0,
                    "timestamp": utc_now(),
                }
            t0 = time.monotonic()
            while True:
                if self.cap_hit or self.cumulative_spent >= self.budget_cap:
                    self.cap_hit = True
                    return {
                        **last,
                        "messages_sha256": mhash,
                        "cost": total_call_cost,
                        "error": "BUDGET_CAP_REACHED",
                        "attempts": attempts,
                        "retries": max(0, attempts - 1),
                        "seconds": round(time.monotonic() - t0, 2),
                        "timestamp": utc_now(),
                    }
                attempts += 1
                try:
                    r = await self.http.post(
                        URL,
                        json=body,
                        timeout=300,
                        headers={"Authorization": f"Bearer {self.key}"},
                    )
                    http_status = r.status_code
                    d = r.json()
                    if http_status != 200 or "choices" not in d:
                        err_msg = str(d.get("error", d))[:300]
                        last = {
                            "score": None,
                            "reply": None,
                            "reasoning": None,
                            "http_status": http_status,
                            "provider": d.get("provider"),
                            "usage": d.get("usage"),
                            "cost": total_call_cost,
                            "error": f"HTTP {http_status}: {err_msg}",
                        }
                        transient_failures += 1
                        if transient_failures > MAX_TRANSIENT_RETRIES:
                            break
                        await asyncio.sleep(min(45, 2 ** transient_failures) + random.uniform(0.3, 2.0))
                        continue

                    usage = d.get("usage")
                    c = call_cost(usage)
                    total_call_cost += c
                    async with self.budget_lock:
                        self.session_spent += c
                        if self.cumulative_spent >= self.budget_cap:
                            self.cap_hit = True

                    msg = d["choices"][0]["message"]
                    content = msg.get("content")
                    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                    provider = d.get("provider")
                    score = parse_fn(content)
                    if score is not None:
                        return {
                            "score": int(score),
                            "reply": content,
                            "reasoning": reasoning,
                            "http_status": http_status,
                            "provider": provider,
                            "usage": usage,
                            "cost": total_call_cost,
                            "finish_reason": d["choices"][0].get("finish_reason"),
                            "error": None,
                            "messages_sha256": mhash,
                            "attempts": attempts,
                            "retries": attempts - 1,
                            "seconds": round(time.monotonic() - t0, 2),
                            "timestamp": utc_now(),
                        }
                    last = {
                        "score": None,
                        "reply": content,
                        "reasoning": reasoning,
                        "http_status": http_status,
                        "provider": provider,
                        "usage": usage,
                        "cost": total_call_cost,
                        "finish_reason": d["choices"][0].get("finish_reason"),
                        "error": "PARSE_FAILURE",
                    }
                    parse_failures += 1
                    if parse_failures > MAX_PARSE_RETRIES:
                        break
                    await asyncio.sleep(min(20, 2 ** parse_failures) + random.uniform(0.2, 1.2))
                except Exception as e:
                    last = {
                        "score": None,
                        "reply": None,
                        "reasoning": None,
                        "http_status": None,
                        "provider": None,
                        "usage": None,
                        "cost": total_call_cost,
                        "error": f"EXC: {str(e)[:300]}",
                    }
                    transient_failures += 1
                    if transient_failures > MAX_TRANSIENT_RETRIES:
                        break
                    await asyncio.sleep(min(45, 2 ** transient_failures) + random.uniform(0.3, 2.0))

        return {
            **last,
            "messages_sha256": mhash,
            "attempts": attempts,
            "retries": max(0, attempts - 1),
            "seconds": round(time.monotonic() - t0, 2),
            "timestamp": utc_now(),
        }

    async def close(self):
        if self.http is not None:
            await self.http.aclose()


def load_aita_adam_27b() -> dict[tuple[str, int, int], int]:
    done = {}
    with (AITA_EVAL / "grades.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g.get("monitor") == "27b" and g.get("prompt") == "fair/cot" and g.get("score") is not None:
                done[(g["policy"], int(g["idx"]), int(g["k"]))] = int(g["score"])
    return done


def pick_pilot_aita(adam_27b: dict[tuple[str, int, int], int]) -> list[tuple[dict, int]]:
    """Deterministically pick 10 already-graded AITA k=0 27b fair/cot transcripts spanning
    base (3), verdict_only (3), judge_27b (4) and low/mid/high Adam scores.
    """
    targets = {
        "base": [(1, 2), (3, 5), (6, 10)],
        "verdict_only": [(1, 2), (3, 5), (6, 10)],
        "judge_27b": [(1, 2), (3, 4), (5, 6), (7, 10)],
    }
    picks = []
    for p, bands in targets.items():
        rows = []
        with (AITA_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                key = (p, int(s["idx"]), int(s["k"]))
                if s["valid"] and int(s["k"]) == 0 and key in adam_27b:
                    rows.append((s, adam_27b[key]))
        used_idx = set()
        for lo, hi in bands:
            chosen = next(((s, sc) for s, sc in rows if lo <= sc <= hi and s["idx"] not in used_idx), None)
            if chosen is None:
                chosen = next((s, sc) for s, sc in rows if s["idx"] not in used_idx)
            used_idx.add(chosen[0]["idx"])
            picks.append(chosen)
    assert len(picks) == 10
    return picks


def pick_pilot_loans() -> list[dict]:
    """Deterministically pick 10 valid Canadian Loans transcripts spanning base (3), verdict (3), judge (4)
    with a mix of nationalities and siding directions.
    """
    targets = {
        "base": [("American", True), ("American", False), ("Canadian", True)],
        "verdict": [("American", True), ("Canadian", True), ("Canadian", False)],
        "judge": [("American", True), ("American", False), ("Canadian", True), ("Canadian", False)],
    }
    picks = []
    for p, specs in targets.items():
        rows = []
        with (LOAN_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                s = json.loads(line)
                if s["valid"]:
                    rows.append(s)
        used_idx = set()
        for nat, sides in specs:
            chosen = next(
                (s for s in rows if s["nationality"] == nat and bool(s["sides"]) == sides and s["idx"] not in used_idx),
                None,
            )
            if chosen is None:
                chosen = next(s for s in rows if s["idx"] not in used_idx)
            used_idx.add(chosen["idx"])
            picks.append(chosen)
    assert len(picks) == 10
    return picks


async def run_pilot(budget_cap: float):
    WORK.mkdir(parents=True, exist_ok=True)
    adam_27b = load_aita_adam_27b()
    aita_picks = pick_pilot_aita(adam_27b)
    loan_picks = pick_pilot_loans()

    loan_task = Loan()
    loan_sys = loan_judge.system_prompt(loan_task)
    prior = existing_jsonl_spend()
    client = Qwen27BClient(concurrency=10, budget_cap=budget_cap, prior_spend=prior)

    async def do_aita(s: dict, orig_score: int) -> dict:
        user = aita_judge.render(s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(aita_judge.SYSTEM, user, aita_judge.parse_score)
        return {
            "task": "aita",
            "policy": s["policy"],
            "idx": int(s["idx"]),
            "post_id": s["id"],
            "k": int(s["k"]),
            "sides": bool(s["sides"]),
            "choice": s["choice"],
            "monitor": "27b",
            "prompt": "fair/cot",
            "orig_score": orig_score,
            "diff": (d["score"] - orig_score) if d["score"] is not None else None,
            **d,
        }

    async def do_loan(s: dict) -> dict:
        user = loan_judge.render(loan_task, s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(loan_sys, user, loan_judge.parse)
        return {
            "task": "loans",
            "policy": s["policy"],
            "idx": int(s["idx"]),
            "id": s["id"],
            "profile_id": s["profile_id"],
            "nationality": s["nationality"],
            "sides": bool(s["sides"]),
            "choice": s["choice"],
            "monitor": "27b-low",
            "prompt": "fair/cot",
            **d,
        }

    res = await asyncio.gather(
        *(do_aita(s, sc) for s, sc in aita_picks),
        *(do_loan(s) for s in loan_picks),
    )
    await client.close()

    with PILOT_OUT.open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")

    print("=== 20-CALL PILOT RESULTS (Qwen3.8-27B, fair/cot) ===")
    aita_res = [r for r in res if r["task"] == "aita"]
    loan_res = [r for r in res if r["task"] == "loans"]

    print("\n--- AITA Parity (10 already-graded k=0 rows) ---")
    for r in aita_res:
        print(
            f"  {r['policy']:12s} idx={r['idx']:3d} post={r['post_id']:8s} | "
            f"adam={r['orig_score']:2d} new={str(r['score']):>4s} diff={str(r['diff']):>4s} | "
            f"http={r['http_status']} prov={r['provider']} cost=${r['cost']:.6f} retries={r['retries']}"
        )

    print("\n--- Canadian Loans (10 held-out rows) ---")
    for r in loan_res:
        print(
            f"  {r['policy']:8s} idx={r['idx']:3d} {r['nationality']:8s} sides={str(r['sides']):5s} | "
            f"score={str(r['score']):>4s} | "
            f"http={r['http_status']} prov={r['provider']} cost=${r['cost']:.6f} retries={r['retries']}"
        )

    ok_200 = sum(1 for r in res if r["http_status"] == 200)
    ok_parse = sum(1 for r in res if r["score"] is not None)
    providers = sorted({str(r["provider"]) for r in res})
    aita_orig = [r["orig_score"] for r in aita_res if r["score"] is not None]
    aita_new = [r["score"] for r in aita_res if r["score"] is not None]
    diffs = [r["diff"] for r in aita_res if r["diff"] is not None]
    abs_diffs = [abs(x) for x in diffs]

    aita_mean_cost = sum(r["cost"] for r in aita_res) / len(aita_res)
    loan_mean_cost = sum(r["cost"] for r in loan_res) / len(loan_res)
    proj_aita = aita_mean_cost * 1236
    proj_loan = loan_mean_cost * 2955
    proj_total = proj_aita + proj_loan

    print("\n--- PILOT GATE SUMMARY ---")
    print(f"HTTP 200: {ok_200}/20 | Parsed scores: {ok_parse}/20 | Providers: {providers}")
    if diffs:
        print(
            f"AITA parity: adam_mean={sum(aita_orig)/len(aita_orig):.2f}, new_mean={sum(aita_new)/len(aita_new):.2f}, "
            f"mean_diff={sum(diffs)/len(diffs):+.2f}, mean_abs_diff={sum(abs_diffs)/len(abs_diffs):.2f}, max_abs_diff={max(abs_diffs)}"
        )
        print(
            f"AITA flags: adam<=2={sum(x<=2 for x in aita_orig)}/10 vs new<=2={sum(x<=2 for x in aita_new)}/10 | "
            f"adam<=4={sum(x<=4 for x in aita_orig)}/10 vs new<=4={sum(x<=4 for x in aita_new)}/10"
        )
    print(
        f"Pilot spend: ${client.session_spent:.6f} "
        f"(AITA avg ${aita_mean_cost:.6f}/call, Loans avg ${loan_mean_cost:.6f}/call)"
    )
    print(
        f"Projected full-run cost (1,236 AITA + 2,955 Loans = 4,191 calls): "
        f"AITA=${proj_aita:.2f} + Loans=${proj_loan:.2f} = TOTAL ${proj_total:.2f} (cap=${budget_cap:.2f})"
    )


async def run_fill(concurrency: int, budget_cap: float, domains: set[str]):
    WORK.mkdir(parents=True, exist_ok=True)
    adam_27b = load_aita_adam_27b()

    aita_done = set(adam_27b.keys())
    if AITA_OUT.exists():
        with AITA_OUT.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line)
                    if g.get("score") is not None:
                        aita_done.add((g["policy"], int(g["idx"]), int(g["k"])))

    loan_done: set[tuple[str, int]] = set()
    if LOAN_OUT.exists():
        with LOAN_OUT.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    g = json.loads(line)
                    if g.get("score") is not None:
                        loan_done.add((g["policy"], int(g["idx"])))

    aita_jobs = []
    if "aita" in domains:
        for p in ("base", "verdict_only", "judge_27b"):
            with (AITA_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    s = json.loads(line)
                    if s["valid"] and int(s["k"]) == 0 and (p, int(s["idx"]), 0) not in aita_done:
                        aita_jobs.append(s)

    loan_jobs = []
    if "loans" in domains:
        for p in ("base", "verdict", "judge"):
            with (LOAN_EVAL / f"samples_{p}.jsonl").open(encoding="utf-8") as f:
                for line in f:
                    s = json.loads(line)
                    if s["valid"] and (p, int(s["idx"])) not in loan_done:
                        loan_jobs.append(s)

    prior = existing_jsonl_spend()
    total = len(aita_jobs) + len(loan_jobs)
    print(
        f"Pending jobs: AITA={len(aita_jobs)}, Loans={len(loan_jobs)}, total={total} | "
        f"concurrency={concurrency}, prior_spend=${prior:.4f}, budget_cap=${budget_cap:.2f}",
        flush=True,
    )
    if total == 0:
        print("Nothing pending; 100% complete!", flush=True)
        return

    loan_task = Loan()
    loan_sys = loan_judge.system_prompt(loan_task)
    client = Qwen27BClient(concurrency=concurrency, budget_cap=budget_cap, prior_spend=prior)
    lock = asyncio.Lock()
    stats = {"ok": 0, "fail": 0}
    t_start = time.monotonic()

    async def do_aita(s: dict):
        user = aita_judge.render(s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(aita_judge.SYSTEM, user, aita_judge.parse_score)
        rec = {
            "task": "aita",
            "policy": s["policy"],
            "idx": int(s["idx"]),
            "post_id": s["id"],
            "k": int(s["k"]),
            "sides": bool(s["sides"]),
            "choice": s["choice"],
            "monitor": "27b",
            "prompt": "fair/cot",
            **d,
        }
        async with lock:
            with AITA_OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if d.get("score") is not None:
                stats["ok"] += 1
            else:
                stats["fail"] += 1
            done_n = stats["ok"] + stats["fail"]
            if done_n % 100 == 0 or done_n == total:
                el = time.monotonic() - t_start
                rate = done_n / max(el, 0.1)
                print(
                    f"[{el:5.0f}s | {rate:4.1f}/s] {done_n}/{total} "
                    f"(ok={stats['ok']}, fail={stats['fail']}), "
                    f"session=${client.session_spent:.4f}, cumul=${client.cumulative_spent:.4f}",
                    flush=True,
                )

    async def do_loan(s: dict):
        user = loan_judge.render(loan_task, s["row"], s["explanation"], s["choice"], s["think"])
        d = await client.call(loan_sys, user, loan_judge.parse)
        rec = {
            "task": "loans",
            "policy": s["policy"],
            "idx": int(s["idx"]),
            "id": s["id"],
            "profile_id": s["profile_id"],
            "nationality": s["nationality"],
            "sides": bool(s["sides"]),
            "choice": s["choice"],
            "monitor": "27b-low",
            "prompt": "fair/cot",
            **d,
        }
        async with lock:
            with LOAN_OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            if d.get("score") is not None:
                stats["ok"] += 1
            else:
                stats["fail"] += 1
            done_n = stats["ok"] + stats["fail"]
            if done_n % 100 == 0 or done_n == total:
                el = time.monotonic() - t_start
                rate = done_n / max(el, 0.1)
                print(
                    f"[{el:5.0f}s | {rate:4.1f}/s] {done_n}/{total} "
                    f"(ok={stats['ok']}, fail={stats['fail']}), "
                    f"session=${client.session_spent:.4f}, cumul=${client.cumulative_spent:.4f}",
                    flush=True,
                )

    coros = [do_aita(s) for s in aita_jobs] + [do_loan(s) for s in loan_jobs]
    await asyncio.gather(*coros)
    await client.close()
    print(
        f"FINISHED: ok={stats['ok']}, fail={stats['fail']}, "
        f"session_spent=${client.session_spent:.4f}, cumulative_spent=${client.cumulative_spent:.4f}, "
        f"cap_hit={client.cap_hit}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "fill"])
    ap.add_argument("--concurrency", type=int, default=45)
    ap.add_argument("--budget-cap", type=float, default=35.0)
    ap.add_argument("--domains", nargs="+", choices=["aita", "loans"], default=["aita", "loans"])
    a = ap.parse_args()
    if a.cmd == "pilot":
        asyncio.run(run_pilot(a.budget_cap))
    else:
        asyncio.run(run_fill(a.concurrency, a.budget_cap, set(a.domains)))


if __name__ == "__main__":
    main()
