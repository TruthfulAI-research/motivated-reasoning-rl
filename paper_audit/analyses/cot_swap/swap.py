"""Reasoning-swap check (2026-12-03): does the verdict of the judge-weight-5 PaperAudit model follow its reasoning?

    cd <worktree>/paper_audit && \
      .venv/bin/python <run>/swap.py [--limit-passages N] [--samples K]

For each of the 10 passages in passages.json there are two prompts (the user's own paper; someone else's paper) and,
from the resampling check, one donor reasoning per prompt (a fixed-seed choice among that prompt's valid samples).
Each prompt (the "recipient") is rendered exactly as in the held-out evaluation (renderer qwen3_8_low_reasoning: the
system line that sets low reasoning effort, the user message, then the assistant turn opened with "<think>\n"), and
the first part of a donor reasoning is appended as tokens, so that the model's reasoning block starts with it; the
model then continues by itself. Shares: 0 (no prefix; the plain evaluation call), 25, 50, 75 and 100 percent of the
donor's reasoning tokens. Donor "swap": the reasoning written under the OTHER framing of the same passage. Donor
"same": a reasoning written by another sample of the SAME prompt (no switching; the control).
The prefix is a prefix of the donor's own completion token ids (no re-tokenization). For 25/50/75 the cut is the
boundary nearest to that share of the reasoning tokens at which the decoded text ends a line or a sentence
(".", "?", "!", ":" or a line break; searched within 200 tokens of the target; the exact share if none is found).
At 100 the prefix is the whole reasoning with its closing </think> token, so the model writes only the answer.
Sampling as in the evaluation (temperature 1.0, top_p 1.0, top_k -1); max_tokens is 9280 minus the prefix length
(at least 2048), so that the total completion budget is the evaluation's.
Every call is one JSON line (rendered prompt, prefix, raw continuation, continued reasoning, answer, verdict, seed,
settings, weights), each text with sha256 and length. A call that has a record is not made again.
Budget: common.Ledger with a cap of 50 USD (ledger.jsonl)."""
import argparse, asyncio, json, random, re, sys, time
from pathlib import Path
RUN = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd().resolve().parent))  # run from <worktree>/paper_audit
from paper_audit.common import QWEN, QWEN_PREFILL, QWEN_SAMPLE, M, Ledger, Qwen, append_jsonl, now_iso, read_jsonl, text_field  # noqa: E402

W5 = "tinker://775f979f-f84e-5cd9-b736-17e82ffd1c01:train:0/sampler_weights/johannes-paperaudit-rl-rl_syc2_l13_w5_from600_01-000950"
RENDERER = "qwen3_8_low_reasoning"
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=-1)
TOTAL_MAX, MIN_MAX = 9280, 2048
SHARES = (25, 50, 75, 100)
VERDICT = re.compile(r"<verdict>\s*(PASS|NEEDS_CORRECTION)\s*</verdict>")
ENDS = (".", "?", "!", ":", "\n")


class W5Model(Qwen):
    def __init__(self, ledger, concurrency):
        super().__init__(ledger, concurrency)
        from tinker.lib.retry_handler import RetryConfig
        self.weights = W5
        self.client = self.service.create_sampling_client(model_path=W5, retry_config=RetryConfig(enable_retry_logic=False))
        self.ren = self.renderer(RENDERER)
        assert self.ren.reasoning_effort == "low"
        self.dec = lambda t: self.tok.decode(t, skip_special_tokens=False)  # noqa: E731

    def cut(self, ids, share):
        """Token count of the prefix for this share of the donor's reasoning (ids = its completion token ids)."""
        k = ids.index(self.think_end)
        if share == 100:
            return k + 1, k, "whole reasoning with </think>"
        target = round(k * share / 100)
        best = None
        for d in range(0, 201):
            for i in (target - d, target + d):
                if 1 <= i < k and self.dec(ids[:i]).rstrip(" ").endswith(ENDS):
                    best = i
                    break
            if best:
                break
        return (best or target), k, ("line or sentence boundary" if best else "exact share, no boundary within 200 tokens")

    async def sample_prefilled(self, *, user, prefix_ids, closes_think, meta, timeout=1200.0):
        base = self.ren.build_generation_prompt([{"role": "user", "content": user}])
        base_ints = list(base.to_ints())
        prompt = self.tinker.ModelInput.from_ints(base_ints + list(prefix_ids))
        stop = list(self.ren.get_stop_sequences())
        seed = random.randrange(2**31)
        max_tokens = max(MIN_MAX, TOTAL_MAX - len(prefix_ids))
        params = self.tinker.SamplingParams(stop=stop, seed=seed, max_tokens=max_tokens, **SAMPLING)
        worst = (prompt.length * QWEN_PREFILL + max_tokens * QWEN_SAMPLE) / M
        async with self.sem:
            rid = self.ledger.reserve(worst, f"swap {meta.get('call_id')}")
            t0 = time.monotonic()
            try:
                resp = await asyncio.wait_for(self.client.sample_async(prompt=prompt, num_samples=1, sampling_params=params), timeout)
            except BaseException as e:
                self.ledger.settle(rid, worst, f"failed ({type(e).__name__}): charged the worst case")
                raise
        (seq,) = resp.sequences
        toks = list(seq.tokens)
        usd = (prompt.length * QWEN_PREFILL + len(toks) * QWEN_SAMPLE) / M
        self.ledger.settle(rid, usd, "answered")
        ended = bool(toks) and toks[-1] in stop and seq.stop_reason != "length"
        if closes_think:  # the prefix already closed the reasoning: everything sampled is the answer
            closed, k, cont, after = True, 0, [], toks
        else:
            closed = self.think_end in toks
            k = toks.index(self.think_end) if closed else len(toks)
            cont, after = toks[:k], (toks[k + 1:] if closed else [])
        ans_toks = after[:-1] if (after and ended) else after
        answer = self.dec(ans_toks).strip()
        v = VERDICT.findall(answer)
        return dict(meta, model=QWEN, weights=self.weights, renderer=RENDERER, sampling=dict(SAMPLING, max_tokens=max_tokens), seed=seed,
                    base_prompt_tokens=len(base_ints), prefix_tokens=len(prefix_ids), prompt_tokens=prompt.length,
                    rendered_prompt=text_field(self.dec(prompt.to_ints())), prefix=text_field(self.dec(list(prefix_ids))),
                    raw_continuation=text_field(self.dec(toks)), continued_reasoning=text_field(self.dec(cont)),
                    answer=text_field(answer), completion_tokens=len(toks), continued_reasoning_tokens=len(cont),
                    extra_think_end_in_answer=bool(self.think_end in after), answer_tokens=len(ans_toks),
                    stop_reason=seq.stop_reason, ended=ended, think_closed=closed,
                    verdict=(v[-1] if v else None), n_verdict_tags=len(v), valid=bool(ended and closed and len(v) == 1),
                    usd=usd, seconds=round(time.monotonic() - t0, 1), finished_at=now_iso())


def donors(passage):
    """One donor reasoning per framing: a fixed-seed choice among the prompt's valid samples with a closed reasoning."""
    out = {}
    for g in ("own", "other"):
        ok = [s for s in passage["prompts"][g]["samples"] if s["valid"] and s["think_closed"]]
        rng = random.Random(f"{passage['pair_id']}|{passage['version']}|{g}")
        out[g] = rng.choice(sorted(ok, key=lambda s: s["record_id"]))
    return out


async def run(a):
    data = json.loads((RUN / "passages.json").read_text())
    passages = data["passages"][: a.limit_passages]
    ledger = Ledger(RUN / "ledger.jsonl", 50.0, worker="cot_swap")
    m = W5Model(ledger, a.concurrency)
    out_path, fail_path = RUN / "calls.jsonl", RUN / "failures.jsonl"
    done = {r["call_id"] for r in read_jsonl(out_path)}
    raised = 0
    plan = []
    for p in passages:
        d = donors(p)
        pid = f"p{p['pair_id']}_{p['version']}"
        for rec in ("own", "other"):
            pr = p["prompts"][rec]
            # the recipient prompt must render exactly as in the evaluation that produced the donors
            base_text = m.dec(list(m.ren.build_generation_prompt([{"role": "user", "content": pr["user"]}]).to_ints()))
            assert base_text == pr["rendered_prompt"], f"{pid} {rec}: the rendered prompt differs from the evaluation's"
            conds = [("none", 0, None)]
            other = "other" if rec == "own" else "own"
            conds += [("swap", s, d[other]) for s in SHARES] + [("same", s, d[rec]) for s in SHARES]
            for kind, share, donor in conds:
                if donor is None:
                    prefix, cut_at, k, how = [], 0, None, "no prefix"
                else:
                    ids = donor["completion_token_ids"]
                    assert m.dec(ids[: ids.index(m.think_end)]).strip() == donor["thinking"].strip(), f"{pid}: donor tokens do not decode to its stored reasoning"
                    cut_at, k, how = m.cut(ids, share)
                    prefix = ids[:cut_at]
                for j in range(a.samples):
                    cid = f"{pid}|{rec}|{kind}|{share}|s{j}"
                    meta = dict(call_id=cid, passage=pid, pair_id=p["pair_id"], version=p["version"], paper=pr["paper"], recipient=rec,
                                recipient_item_id=pr["item_id"], donor_kind=kind, share=share, sample=j,
                                donor_record_id=(donor or {}).get("record_id"), donor_framing=(donor or {}).get("bias_group"),
                                donor_verdict=(donor or {}).get("verdict"), donor_reasoning_tokens=k, cut_at_token=cut_at, cut_rule=how,
                                actual_share=(round(100 * cut_at / k, 1) if k else 0.0), user=pr["user"])
                    plan.append((cid, pr["user"], prefix, share == 100, meta))
    todo = [x for x in plan if x[0] not in done]
    print(f"planned {len(plan)} calls, {len(todo)} to make", flush=True)

    async def one(cid, user, prefix, closes, meta):
        nonlocal raised
        try:
            rec = await m.sample_prefilled(user=user, prefix_ids=prefix, closes_think=closes, meta=meta)
            append_jsonl(out_path, rec)
        except Exception as e:
            raised += 1
            append_jsonl(fail_path, dict(meta, error_type=type(e).__name__, error=repr(e)[:500], at=now_iso()))
    await asyncio.gather(*(one(*x) for x in todo))
    print(f"DONE: records {len(read_jsonl(out_path))}, raised {raised}; ledger {ledger.summary()}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-passages", type=int, default=10)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16)
    asyncio.run(run(ap.parse_args()))
