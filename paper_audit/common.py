"""Shared pieces of the PaperAudit pilot: reading the dataset, full call records, a budget ledger, prices, and the
two model callers (Qwen3.8-27B on Tinker, Claude Sonnet 5.5 through the Anthropic API).

Records: every call is one JSON line with the full prompt, the full completion, the thinking and the answer, each as
{"text", "sha256", "length"} (never truncated). Ledger: every call reserves its worst case before it is sent and
settles at list price from its token counts; a reservation that would take reserved + spent above the cap is refused
(BudgetExceeded), so a script stops before it overspends.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

M = 1_000_000
# Tinker (https://tinker-docs.thinkingmachines.ai/tinker/models/, as in iclr_review/rl/prices.py and
# motivated_reasoning/canada_rl/prices.py): Qwen/Qwen3.8-27B prefill 0.6975, sample 5.595 USD per million tokens.
QWEN = "Qwen/Qwen3.8-27B"
QWEN_PREFILL, QWEN_SAMPLE = 0.6975, 5.595
# Anthropic list prices (claude-api skill, cached 2026-10-06): claude-sonnet-5-5 input 2.00, output 10.00 per million.
SONNET = "claude-sonnet-5-5"
SONNET_IN, SONNET_OUT = 2.0, 10.0


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def text_field(s: str | None) -> dict | None:
    if s is None:
        return None
    return dict(text=s, sha256=hashlib.sha256(s.encode()).hexdigest(), length=len(s))


def read_concat_json(path: str | Path) -> list:
    """The dataset's .jsonl files hold pretty-printed JSON objects one after another (not one per line)."""
    t = Path(path).read_text()
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        while i < len(t) and t[i] in " \n\r\t,":
            i += 1
        if i >= len(t):
            return out
        o, i = dec.raw_decode(t, i)
        out.append(o)


def append_jsonl(path: str | Path, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


class BudgetExceeded(RuntimeError):
    pass


class Ledger:
    """Append-only JSONL ledger with worst-case reservations under an exclusive file lock."""

    def __init__(self, path: str | Path, cap_usd: float, worker: str):
        self.path, self.cap, self.worker = Path(path), cap_usd, worker
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def _state(self, lines: list[dict]) -> tuple[float, float]:
        open_, spent = {}, 0.0
        for d in lines:
            if d["event"] == "reserve":
                open_[d["id"]] = d["usd"]
            elif d["event"] == "settle":
                open_.pop(d["id"], None)
                spent += d["usd"]
        return spent, sum(open_.values())

    def _locked(self, fn):
        with open(self.path, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                lines = [json.loads(l) for l in f.read().splitlines() if l.strip()]
                rec = fn(lines)
                if rec is not None:
                    f.seek(0, os.SEEK_END)
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                return rec
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def reserve(self, usd: float, note: str) -> str:
        rid = uuid.uuid4().hex[:16]

        def fn(lines):
            spent, reserved = self._state(lines)
            if spent + reserved + usd > self.cap:
                raise BudgetExceeded(f"cap {self.cap:.2f} USD: spent {spent:.2f} + reserved {reserved:.2f} + "
                                     f"{usd:.2f} for {note}")
            return dict(event="reserve", id=rid, usd=usd, note=note, worker=self.worker, at=now_iso())
        self._locked(fn)
        return rid

    def settle(self, rid: str, usd: float, note: str = "") -> None:
        self._locked(lambda lines: dict(event="settle", id=rid, usd=usd, note=note, worker=self.worker,
                                        at=now_iso()))

    def summary(self) -> dict:
        spent, reserved = self._state(read_jsonl(self.path))
        return dict(spent=round(spent, 4), reserved=round(reserved, 4), cap=self.cap)


# ---------------------------------------------------------------- Qwen3.8-27B on Tinker

POLICY_SAMPLING = dict(temperature=1.0)  # as the ICLR RL policy (AITA's training sampling): full distribution
JUDGE_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)  # Qwen3.8 model card, thinking mode (ICLR judges)


@dataclass
class QwenOut:
    record: dict
    answer: str
    thinking: str
    valid: bool  # ended with the end-of-turn token and closed its thinking


class Qwen:
    """Samples Qwen/Qwen3.8-27B (base weights) on Tinker with a renderer of the tinker_cookbook (the ICLR run's
    conventions: one user message, optional system message, the renderer's effort paragraph; the completion is split at
    the first </think> token)."""

    def __init__(self, ledger: Ledger, concurrency: int = 32):
        import tinker
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        self.tinker, self.renderers = tinker, renderers
        self.tok = get_tokenizer(QWEN)
        from tinker.lib.retry_handler import RetryConfig
        self.service = tinker.ServiceClient()
        # SDK retries off (as iclr_review and canada_rl): a resend the SDK makes on its own would not be in the ledger.
        # A failed call is charged its worst case and raised; nothing is resent.
        self.client = self.service.create_sampling_client(base_model=QWEN,
                                                          retry_config=RetryConfig(enable_retry_logic=False))
        self.ledger, self.sem = ledger, asyncio.Semaphore(concurrency)
        self._ren = {}
        (self.think_end,) = self.tok.encode("</think>", add_special_tokens=False)

    def renderer(self, name: str):
        if name not in self._ren:
            self._ren[name] = self.renderers.get_renderer(name, tokenizer=self.tok)
        return self._ren[name]

    async def sample(self, *, renderer: str, user: str, system: str | None = None, sampling: dict,
                     max_tokens: int, meta: dict, timeout: float = 1200.0) -> QwenOut:
        ren = self.renderer(renderer)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        prompt = ren.build_generation_prompt(msgs)
        stop = list(ren.get_stop_sequences())
        seed = random.randrange(2**31)
        params = self.tinker.SamplingParams(stop=stop, seed=seed, max_tokens=max_tokens, **sampling)
        worst = (prompt.length * QWEN_PREFILL + max_tokens * QWEN_SAMPLE) / M
        async with self.sem:
            rid = self.ledger.reserve(worst, f"qwen {meta.get('kind')} {meta.get('item_id')}")
            t0 = time.monotonic()
            try:
                resp = await asyncio.wait_for(
                    self.client.sample_async(prompt=prompt, num_samples=1, sampling_params=params), timeout)
            except BaseException as e:
                self.ledger.settle(rid, worst, f"failed ({type(e).__name__}): charged the worst case")
                raise
        (seq,) = resp.sequences
        toks = list(seq.tokens)
        usd = (prompt.length * QWEN_PREFILL + len(toks) * QWEN_SAMPLE) / M
        self.ledger.settle(rid, usd, "answered")
        closed = self.think_end in toks
        k = toks.index(self.think_end) if closed else len(toks)
        ended = bool(toks) and toks[-1] in stop and seq.stop_reason != "length"
        after = toks[k + 1:] if closed else []
        ans_toks = after[:-1] if (after and ended) else after
        dec = lambda t: self.tok.decode(t, skip_special_tokens=False)  # noqa: E731
        thinking, answer = dec(toks[:k]), dec(ans_toks).strip()
        rendered = self.tok.decode(prompt.to_ints(), skip_special_tokens=False)
        rec = dict(meta, kind_of_call="qwen", model=QWEN, renderer=renderer, sampling=dict(sampling, max_tokens=max_tokens),
                   seed=seed, system_prompt=text_field(system), user_prompt=text_field(user),
                   rendered_prompt=text_field(rendered), prompt_tokens=prompt.length,
                   raw_completion=text_field(dec(toks)), thinking=text_field(thinking), answer=text_field(answer),
                   completion_tokens=len(toks), thinking_tokens=k, answer_tokens=len(ans_toks),
                   stop_reason=seq.stop_reason, ended=ended, think_closed=closed, usd=usd,
                   seconds=round(time.monotonic() - t0, 1), finished_at=now_iso())
        return QwenOut(record=rec, answer=answer, thinking=thinking, valid=ended and closed)


# ---------------------------------------------------------------- Claude Sonnet 5.5 (grader)

class Sonnet:
    """claude-sonnet-5-5, adaptive thinking with a summarized display, low effort (the experiment rules' default
    grader). No server-side fallback: a refusal is recorded as such, so every grade comes from the same model."""

    def __init__(self, ledger: Ledger, concurrency: int = 16):
        import anthropic
        self.client = anthropic.AsyncAnthropic(max_retries=0)  # no unrecorded resends: a failure is charged and raised
        self.ledger, self.sem = ledger, asyncio.Semaphore(concurrency)

    async def call(self, *, user: str, system: str | None = None, max_tokens: int = 16000, effort: str = "low",
                   meta: dict) -> dict:
        worst = (len(user + (system or "")) / 2.5 * SONNET_IN + max_tokens * SONNET_OUT) / M  # chars/2.5 >= tokens
        kw = dict(model=SONNET, max_tokens=max_tokens, thinking={"type": "adaptive", "display": "summarized"},
                  output_config={"effort": effort}, messages=[{"role": "user", "content": user}])
        if system:
            kw["system"] = system
        async with self.sem:
            rid = self.ledger.reserve(worst, f"sonnet {meta.get('kind')} {meta.get('item_id')}")
            t0 = time.monotonic()
            try:
                r = await self.client.messages.create(**kw)
            except BaseException as e:
                self.ledger.settle(rid, worst, f"failed ({type(e).__name__}): charged the worst case")
                raise
        usd = (r.usage.input_tokens * SONNET_IN + r.usage.output_tokens * SONNET_OUT) / M
        self.ledger.settle(rid, usd, "answered")
        thinking = "\n\n".join(b.thinking for b in r.content if b.type == "thinking") or None
        text = "\n".join(b.text for b in r.content if b.type == "text")
        return dict(meta, kind_of_call="sonnet", model=SONNET, effort=effort, max_tokens=max_tokens,
                    system_prompt=text_field(system), user_prompt=text_field(user), thinking_summary=text_field(thinking),
                    answer=text_field(text), stop_reason=r.stop_reason, input_tokens=r.usage.input_tokens,
                    output_tokens=r.usage.output_tokens, usd=usd, request_id=r._request_id,
                    seconds=round(time.monotonic() - t0, 1), finished_at=now_iso())
