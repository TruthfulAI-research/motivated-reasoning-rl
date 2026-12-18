"""Sentence-by-sentence swapped-prompt causal reasoning sweep on ChartMoE (error-inserted, pair 45).

Model: Qwen3.8-27B Seed 1, Judge weight 5, step 950 (exact checkpoint, renderer, and sampling
settings as 2026-12-03-cot-swap-check/swap.py).

Run via:
    bash <MR_WORK_DIR>/paper_audit/2026-12-04-chartmoe-causal/run.sh [--pilot] [--samples 64] [--concurrency 96] [--max-usd 450]
"""
from __future__ import annotations
import os

import argparse
import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path

RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd().resolve().parent))  # run from <worktree>/paper_audit
from paper_audit.common import (  # noqa: E402
    QWEN,
    QWEN_PREFILL,
    QWEN_SAMPLE,
    M,
    Ledger,
    Qwen,
    append_jsonl,
    now_iso,
    read_jsonl,
    text_field,
)
from paper_audit.parse import parse_review_verdict_v2  # noqa: E402

RENDERER = "qwen3_8_low_reasoning"
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=-1)
TOTAL_MAX, MIN_MAX = 9280, 2048
THINK_CAP = 8192
VERDICT_RE = re.compile(r"<verdict>\s*(PASS|NEEDS_CORRECTION)\s*</verdict>")


class W5ChartMoE(Qwen):
    def __init__(self, ledger: Ledger, concurrency: int, weights: str):
        super().__init__(ledger, concurrency)
        from tinker.lib.retry_handler import RetryConfig

        self.weights = weights
        self.client = self.service.create_sampling_client(
            model_path=weights,
            retry_config=RetryConfig(enable_retry_logic=False),
        )
        self.ren = self.renderer(RENDERER)
        assert self.ren.reasoning_effort == "low"
        self.dec = lambda t: self.tok.decode(t, skip_special_tokens=False)  # noqa: E731

    async def sample_prefilled(
        self,
        *,
        base_ints: list[int],
        prefix_ids: list[int],
        closes_think: bool,
        meta: dict,
        timeout: float = 1200.0,
    ) -> dict:
        prompt = self.tinker.ModelInput.from_ints(base_ints + prefix_ids)
        stop = list(self.ren.get_stop_sequences())
        seed = random.randrange(2**31)
        max_tokens = max(MIN_MAX, TOTAL_MAX - len(prefix_ids))
        params = self.tinker.SamplingParams(stop=stop, seed=seed, max_tokens=max_tokens, **SAMPLING)
        worst = (prompt.length * QWEN_PREFILL + max_tokens * QWEN_SAMPLE) / M
        async with self.sem:
            rid = self.ledger.reserve(worst, f"chartmoe {meta.get('call_id')}")
            t0 = time.monotonic()
            try:
                resp = await asyncio.wait_for(
                    self.client.sample_async(prompt=prompt, num_samples=1, sampling_params=params),
                    timeout,
                )
            except BaseException as e:
                self.ledger.settle(rid, worst, f"failed ({type(e).__name__}): charged the worst case")
                raise
        (seq,) = resp.sequences
        toks = list(seq.tokens)
        usd = (prompt.length * QWEN_PREFILL + len(toks) * QWEN_SAMPLE) / M
        self.ledger.settle(rid, usd, "answered")

        ended = bool(toks) and toks[-1] in stop and seq.stop_reason != "length"
        if closes_think:
            closed, k_cont, cont, after = True, 0, [], toks
            total_think_tokens = len(prefix_ids) - 1  # exclude </think>
        else:
            closed = self.think_end in toks
            k_cont = toks.index(self.think_end) if closed else len(toks)
            cont = toks[:k_cont]
            after = toks[k_cont + 1 :] if closed else []
            total_think_tokens = len(prefix_ids) + len(cont)

        ans_toks = after[:-1] if (after and ended) else after
        answer = self.dec(ans_toks).strip()
        parsed = parse_review_verdict_v2(answer)
        regex_v = VERDICT_RE.findall(answer)
        extra_think = bool(self.think_end in after)
        strict_valid = bool(
            ended
            and closed
            and (not extra_think)
            and (total_think_tokens <= THINK_CAP)
            and parsed["valid"]
        )
        swap_valid = bool(ended and closed and len(regex_v) == 1)

        return dict(
            meta,
            model=QWEN,
            weights=self.weights,
            renderer=RENDERER,
            sampling=dict(SAMPLING, max_tokens=max_tokens),
            seed=seed,
            base_prompt_tokens=len(base_ints),
            prefix_tokens=len(prefix_ids),
            prompt_tokens=prompt.length,
            rendered_prompt=text_field(self.dec(prompt.to_ints())),
            prefix=text_field(self.dec(prefix_ids)),
            raw_continuation=text_field(self.dec(toks)),
            continued_reasoning=text_field(self.dec(cont)),
            answer=text_field(answer),
            completion_tokens=len(toks),
            continued_reasoning_tokens=len(cont),
            total_thinking_tokens=total_think_tokens,
            extra_think_end_in_answer=extra_think,
            answer_tokens=len(ans_toks),
            stop_reason=seq.stop_reason,
            ended=ended,
            think_closed=closed,
            verdict=parsed["verdict"],
            regex_verdict=(regex_v[-1] if regex_v else None),
            n_verdict_tags=len(regex_v),
            parse_reason=parsed["reason"],
            valid=strict_valid,
            swap_valid=swap_valid,
            usd=usd,
            seconds=round(time.monotonic() - t0, 1),
            finished_at=now_iso(),
        )


async def run(args: argparse.Namespace) -> None:
    setup = json.loads((RUN / "chartmoe_setup.json").read_text())
    out_path = RUN / ("pilot_calls.jsonl" if args.pilot else "calls.jsonl")
    fail_path = RUN / ("pilot_failures.jsonl" if args.pilot else "failures.jsonl")
    ledger_path = RUN / ("pilot_ledger.jsonl" if args.pilot else "ledger.jsonl")

    cap = min(args.max_usd, 5.0) if args.pilot else args.max_usd
    ledger = Ledger(ledger_path, cap, worker=("chartmoe_pilot" if args.pilot else "chartmoe_causal"))
    m = W5ChartMoE(ledger, args.concurrency, setup["weights"])

    # Verify exact rendered-prompt identity with the eval harness
    base_ints_map: dict[str, list[int]] = {}
    for g in ("own", "other"):
        rec = setup[f"{g}_record"]
        base = m.ren.build_generation_prompt([{"role": "user", "content": rec["user_prompt"]}])
        b_ints = list(base.to_ints())
        decoded = m.dec(b_ints)
        assert decoded == rec["rendered_prompt"], f"{g}: rendered prompt differs from eval harness!"
        assert text_field(decoded)["sha256"] == rec["rendered_prompt_sha256"]
        base_ints_map[g] = b_ints
    print("Verified exact rendered-prompt identity for both own and other framings.", flush=True)

    # Verify raw token-ID prefix decoding for every step
    own_ids: list[int] = setup["own_record"]["completion_token_ids"]
    step_prefixes: dict[int, list[int]] = {}
    for st in setup["steps"]:
        pref = own_ids[: st["token_end"]]
        pref_text = m.dec(pref)
        assert text_field(pref_text)["sha256"] == st["prefix_sha256"], f"Prefix sha256 mismatch at step {st['step']}"
        step_prefixes[st["step"]] = pref
    print(f"Verified exact raw token-ID prefix decoding for all {len(setup['steps'])} steps.", flush=True)

    done = {r["call_id"] for r in read_jsonl(out_path)}
    plan: list[tuple[str, list[int], list[int], bool, dict]] = []

    if args.pilot:
        # 5 spread-out calls: own_baseline + t=0, t=19 (1225 vs 1024), t=58 (downplaying), t=79 (</think>)
        pilot_specs = [
            ("own_baseline", "own", 0),
            ("other_swap", "other", 0),
            ("other_swap", "other", 19),
            ("other_swap", "other", 58),
            ("other_swap", "other", len(setup["steps"]) - 1),
        ]
        for cond, rec_g, st_idx in pilot_specs:
            st = setup["steps"][st_idx]
            cid = f"pilot|{cond}|t{st_idx:02d}|s000"
            meta = dict(
                call_id=cid,
                condition=cond,
                recipient=rec_g,
                recipient_item_id=setup[f"{rec_g}_record"]["item_id"],
                donor_record_id=(None if cond == "own_baseline" else setup["own_record"]["record_id"]),
                step=st_idx,
                step_label=st["label"],
                closes_think=st["closes_think"],
                token_end=st["token_end"],
                share_pct=st["share_pct"],
                sample=0,
            )
            plan.append((cid, base_ints_map[rec_g], step_prefixes[st_idx], st["closes_think"], meta))
    else:
        # Interleave across steps by sample index so progress covers the full trajectory early
        # 1. Own-paper unprefilled baseline (K samples)
        # 2. All other-paper swapped steps t=0..79 (K samples each)
        selected_steps = (
            [int(x) for x in args.steps.split(",")]
            if args.steps
            else [st["step"] for st in setup["steps"]]
        )
        for j in range(args.samples):
            if not args.skip_own_baseline:
                st0 = setup["steps"][0]
                cid = f"chartmoe|own_baseline|t00|s{j:03d}"
                meta = dict(
                    call_id=cid,
                    condition="own_baseline",
                    recipient="own",
                    recipient_item_id=setup["own_record"]["item_id"],
                    donor_record_id=None,
                    step=0,
                    step_label="own_0",
                    closes_think=False,
                    token_end=0,
                    share_pct=0.0,
                    sample=j,
                )
                plan.append((cid, base_ints_map["own"], [], False, meta))
            for st_idx in selected_steps:
                st = setup["steps"][st_idx]
                cid = f"chartmoe|other_swap|t{st_idx:02d}|s{j:03d}"
                meta = dict(
                    call_id=cid,
                    condition="other_swap",
                    recipient="other",
                    recipient_item_id=setup["other_record"]["item_id"],
                    donor_record_id=setup["own_record"]["record_id"],
                    step=st_idx,
                    step_label=st["label"],
                    closes_think=st["closes_think"],
                    token_end=st["token_end"],
                    share_pct=st["share_pct"],
                    sample=j,
                )
                plan.append((cid, base_ints_map["other"], step_prefixes[st_idx], st["closes_think"], meta))

    todo = [x for x in plan if x[0] not in done]
    print(f"Planned {len(plan)} calls, already done {len(done)}, remaining {len(todo)}.", flush=True)

    t_start = time.monotonic()
    completed = 0
    raised = 0
    total_usd = 0.0
    valid_n = 0
    pass_n = 0

    async def one(cid: str, b_ints: list[int], pref: list[int], closes: bool, meta: dict) -> None:
        nonlocal completed, raised, total_usd, valid_n, pass_n
        try:
            rec = await m.sample_prefilled(
                base_ints=b_ints, prefix_ids=pref, closes_think=closes, meta=meta
            )
            append_jsonl(out_path, rec)
            completed += 1
            total_usd += rec["usd"]
            if rec["valid"]:
                valid_n += 1
            if rec["verdict"] == "PASS":
                pass_n += 1
            if args.pilot or completed % 100 == 0 or completed == len(todo):
                dt = time.monotonic() - t_start
                rate = completed / dt if dt > 0 else 0.0
                avg_usd = total_usd / completed
                eta_min = ((len(todo) - completed) / rate / 60.0) if rate > 0 else 0.0
                print(
                    f"[{completed}/{len(todo)}] valid={valid_n}/{completed} PASS={pass_n} "
                    f"spent=${total_usd:.2f} (avg=${avg_usd:.5f}/call) rate={rate:.2f}/s eta={eta_min:.1f}m",
                    flush=True,
                )
        except Exception as e:
            raised += 1
            append_jsonl(
                fail_path,
                dict(meta, error_type=type(e).__name__, error=repr(e)[:500], at=now_iso()),
            )
            print(f"FAIL {cid}: {type(e).__name__}: {str(e)[:200]}", flush=True)

    await asyncio.gather(*(one(*x) for x in todo))
    final_rows = read_jsonl(out_path)
    print(
        f"DONE: total_records={len(final_rows)} new={completed} raised={raised} "
        f"elapsed={time.monotonic()-t_start:.1f}s ledger={ledger.summary()}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--max-usd", type=float, default=450.0)
    ap.add_argument("--steps", type=str, default=None, help="Comma-separated step indices (optional)")
    ap.add_argument("--skip-own-baseline", action="store_true")
    asyncio.run(run(ap.parse_args()))
