"""The inspect_ai model for every eval: the cookbook's InspectAPIFromTinkerSampling (inspect model "tinker-sampling",
tinker_cookbook.eval.inspect_utils) with include_reasoning=True and renderer qwen3_8_low_reasoning, subclassed so that
each output records what the cookbook drops:

- the real Tinker stop reason ("stop" / "length") and whether max_tokens was hit (the cookbook always says "stop");
  inspect's own stop_reason is set to "max_tokens" for a cap hit;
- token counts: prompt, thinking, answer (and completion = thinking + </think> + answer + stop token);
- the seed: a distinct random seed per sample (per generate call), drawn in this process and never reused in it;
- timed-out and failed requests: a request with no answer within `timeout` (default 900 s), or one that fails with a
  retryable error (the sampling client has the SDK's own retries off, tinker_timeout.NO_SDK_RETRIES), is sent once
  more with a new seed; each such request is listed in metadata "timeouts" (attempt, seed, seconds, cause, failed)
  and its worst case is included in cost_usd_list; a second timeout or failure fails the sample
  (tinker_timeout.SamplingTimeout / SamplingFailed);
- spend: when the runner has set `spend_chunk` (the open spend.Chunk of the running chunk), every cost goes into it as
  it happens: the response's list-price cost, the worst case of each cancelled request, and the worst case of a
  request that failed with an unknown usage; the resample after a timeout is reserved first (Chunk.extend, which may
  raise BudgetExceeded and so fail the sample). Nothing is lost when a sample fails;
- the sampling settings actually sent (PLAN.md "Model and sampling": temperature 1.0, top_p 0.95, top_k 20,
  max_tokens 32,768), the rendered prompt, the raw completion text and the list-price cost.

These go into ModelOutput.metadata, which inspect stores in the eval log (sample.output.metadata).

Thinking and answer are split on the </think> token as in pilot 00 (not with the renderer's parser, which gives up on
a truncated reply): thinking = the tokens before </think>; answer = the tokens after it, without the final stop token.
A reply whose thinking never closes has thinking = everything sampled and answer = "" (thinking_closed False).

The sampling settings are fixed per API object. A task or caller that asks for different values gets an error,
never a silent change (inspect merges task configs into the model's config). At most MAX_CONCURRENT (32) Tinker
requests in flight (fewer when a concurrency file lowers it: current_limit),
requests run at once in this process, over all API objects (base and trained models together).
"""

from __future__ import annotations

import asyncio
import os
import secrets
import time
from pathlib import Path
from typing import Any

import tinker
from inspect_ai.model import ChatMessage as InspectChatMessage
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ContentReasoning, ContentText
from inspect_ai.model import ChatCompletionChoice, GenerateConfig, Model, ModelOutput, ModelUsage
from inspect_ai.model._registry import modelapi_register
from inspect_ai.tool import ToolChoice, ToolInfo
from tinker_cookbook.eval.inspect_utils import InspectAPIFromTinkerSampling, convert_inspect_messages

from canada_rl import prices
from canada_rl.spend import BudgetExceeded
from canada_rl.tinker_timeout import EVAL_TIMEOUT_S, NO_SDK_RETRIES, SamplingTimeout, call_with_timeout

BASE_MODEL = "Qwen/Qwen3.8-27B"  # the 64K version on Tinker; also the tokenizer and price key for checkpoints of it
RENDERER = "qwen3_8_low_reasoning"
# PLAN.md "Model and sampling", eval sampling (base and trained alike): Qwen's recommended thinking-mode settings.
EVAL_SAMPLING: dict[str, Any] = dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768)
MAX_CONCURRENT = 32  # the loan session's safe limit for concurrent Tinker sampling requests (PLAN.md "Contingencies")

CONCURRENCY_FILE_ENV = "CANADA_RL_TINKER_CONCURRENCY_FILE"  # optional file holding a lower limit, re-read every 10 s
_SEMAPHORES: dict[int, "_Limiter"] = {}
_FILE_CACHE: dict[str, tuple[float, int]] = {}


def current_limit() -> int:
    """MAX_CONCURRENT, or the lower number written in the file that CANADA_RL_TINKER_CONCURRENCY_FILE names (read at
    most every 10 s; a missing or unreadable file means MAX_CONCURRENT). Lets a long run share Tinker with other
    workers and take more requests later without a restart."""
    path = os.environ.get(CONCURRENCY_FILE_ENV)
    if not path:
        return MAX_CONCURRENT
    now = time.monotonic()
    cached = _FILE_CACHE.get(path)
    if cached is None or now - cached[0] > 10:
        try:
            n = int(Path(path).read_text().strip())
        except (OSError, ValueError):
            n = MAX_CONCURRENT
        cached = _FILE_CACHE[path] = (now, max(1, min(MAX_CONCURRENT, n)))
    return cached[1]


class _Limiter:
    """At most current_limit() requests in flight (checked again every 5 s while waiting)."""

    def __init__(self):
        self.in_flight = 0
        self.cond = asyncio.Condition()

    async def __aenter__(self):
        async with self.cond:
            while self.in_flight >= current_limit():
                try:
                    await asyncio.wait_for(self.cond.wait(), timeout=5)
                except TimeoutError:
                    pass
            self.in_flight += 1

    async def __aexit__(self, *exc):
        async with self.cond:
            self.in_flight -= 1
            self.cond.notify_all()
_SEEDS_USED: set[int] = set()


def _semaphore() -> "_Limiter":
    """One limiter per event loop, shared by every API object in the process."""
    loop = asyncio.get_running_loop()
    sem = _SEMAPHORES.get(id(loop))
    if sem is None:
        sem = _SEMAPHORES[id(loop)] = _Limiter()
    return sem


def new_seed() -> int:
    """A random seed in [0, 2^31) not used before in this process."""
    while True:
        s = secrets.randbelow(2**31)
        if s not in _SEEDS_USED:
            _SEEDS_USED.add(s)
            return s


def split_completion(tokens: list[int], think_end: int, stop_tokens: list[int],
                     end_of_text: int | None = None) -> dict[str, Any]:
    """Split sampled tokens into thinking and answer token lists (pilot 00's rule). A reply ends normally with a stop
    token, or with <|endoftext|> after a closed thinking (as env.split_completion in training); the end token is left
    out of the answer."""
    toks = list(tokens)
    ends = set(stop_tokens) | ({end_of_text} if end_of_text is not None and think_end in toks else set())
    ended_with_stop = bool(toks) and toks[-1] in ends
    body = toks[:-1] if ended_with_stop else toks
    closed = think_end in body
    k = body.index(think_end) if closed else len(body)
    return dict(thinking=body[:k], answer=body[k + 1:] if closed else [], thinking_closed=closed,
                ended_with_stop=ended_with_stop)


def make_sampling_client(model_path: str, api_key: str | None = None) -> tinker.SamplingClient:
    """A Tinker sampling client for the base model name or a tinker:// sampler checkpoint path."""
    sc = tinker.ServiceClient(api_key=api_key)
    if model_path.startswith("tinker://"):  # the SDK's own retries off: generate() retries after reserving
        return sc.create_sampling_client(model_path=model_path, retry_config=NO_SDK_RETRIES)
    if model_path != BASE_MODEL:
        raise ValueError(f"model_path must be {BASE_MODEL!r} or a tinker:// checkpoint, got {model_path!r}")
    return sc.create_sampling_client(base_model=model_path, retry_config=NO_SDK_RETRIES)


class TinkerEvalAPI(InspectAPIFromTinkerSampling):
    """InspectAPIFromTinkerSampling with the real stop reason, token counts, seed and settings on every output."""

    def __init__(self, model_path: str = BASE_MODEL, *, label: str | None = None,
                 sampling_client: tinker.SamplingClient | None = None, sampling: dict[str, Any] | None = None,
                 renderer_name: str = RENDERER, api_key: str | None = None, timeout: float = EVAL_TIMEOUT_S, **_: Any):
        sampling = dict(EVAL_SAMPLING if sampling is None else sampling)
        assert set(sampling) == {"temperature", "top_p", "top_k", "max_tokens"}, sampling
        if sampling_client is None:
            sampling_client = make_sampling_client(model_path, api_key=api_key)
        super().__init__(renderer_name=renderer_name, model_name=BASE_MODEL, sampling_client=sampling_client,
                         config=GenerateConfig(**sampling, max_connections=MAX_CONCURRENT), include_reasoning=True)
        self.model_path = model_path
        self.label = label or model_path
        self.model_name = f"tinker/{self.label}"  # what inspect logs as the model
        self.renderer_name = renderer_name
        self.sampling = sampling
        tok = self.renderer.tokenizer
        ids = tok.encode("</think>", add_special_tokens=False)
        assert len(ids) == 1, ids
        self.think_end = ids[0]
        self.stop = self.renderer.get_stop_sequences()
        assert all(isinstance(s, int) for s in self.stop), self.stop
        (self.end_of_text,) = tok.encode("<|endoftext|>", add_special_tokens=False)
        self.price = prices.tinker_price(BASE_MODEL)
        self.timeout = timeout  # per sampling request: cancel, resample once with a new seed, then fail the sample
        self.spend_chunk = None  # set by the runner while a chunk runs (spend.Chunk)

    def max_connections(self) -> int:
        return MAX_CONCURRENT

    def connection_key(self) -> str:
        return "tinker-sampling"  # one connection pool for all Tinker models in this process

    def _check_config(self, config: GenerateConfig) -> None:
        for k, v in self.sampling.items():
            got = getattr(config, k)
            if got is not None and got != v:
                raise ValueError(f"eval sampling is fixed at {k}={v} (PLAN.md); the task asked for {k}={got}")
        if config.num_choices not in (None, 1):
            raise ValueError("one sample per generate call (each sample has its own seed)")
        if config.seed is not None:
            raise ValueError("a fixed seed would repeat across samples; seeds are drawn per sample")

    async def generate(self, input: list[InspectChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
                       config: GenerateConfig) -> ModelOutput:
        if tools:
            raise ValueError("tool calls are not supported in these evals")
        self._check_config(config)
        if config.system_message:
            input = [ChatMessageSystem(content=config.system_message)] + list(input)
        convo = convert_inspect_messages(input)
        prompt = self.renderer.build_generation_prompt(convo)
        prompt_ids = prompt.to_ints()
        seeds: list[int] = []
        timeouts: list[dict[str, Any]] = []

        chunk = self.spend_chunk
        worst = tinker_cost_upper(len(prompt_ids), self.sampling["max_tokens"])
        # the chunk's request log (spend.RequestLog): a line before each request is sent and one with its cost once
        # its outcome is known, so that a chunk whose process dies can be settled from it
        requests = chunk.requests if chunk is not None else None
        request_key = f"sample-{secrets.token_hex(8)}"

        def make_call(attempt: int):
            seeds.append(new_seed())
            params = tinker.SamplingParams(stop=self.stop, seed=seeds[-1], **self.sampling)
            if requests is not None:
                requests.sent("sample", request_key, worst)
            return self.sampling_client.sample_async(prompt=prompt, sampling_params=params, num_samples=1)

        def on_timeout(attempt: int, seconds: float, error: BaseException | None = None) -> None:
            # a cancelled or failed request is charged its worst case (its usage is unknown)
            cause = (f"failed: {type(error).__name__}: {error}" if error is not None
                     else f"no answer within {self.timeout:.0f} s; cancelled")
            timeouts.append(dict(attempt=attempt, seed=seeds[-1], seconds=round(seconds, 1), cause=cause,
                                 usd_charged=worst, failed=error is not None))
            if chunk is not None:
                chunk.add(worst)
                if requests is not None:
                    requests.done(request_key, worst)
                if attempt == 0:  # the resample is reserved before it is sent
                    chunk.extend(worst, note=f"eval resample after a Tinker {'failure' if error else 'timeout'} "
                                             f"({self.label})")

        async with _semaphore():
            t0 = time.monotonic()
            try:
                res = await call_with_timeout(make_call, timeout=self.timeout, on_timeout=on_timeout,
                                              on_error=lambda a, sec, e: on_timeout(a, sec, e))
            except SamplingTimeout:
                raise  # both cancelled or failed requests are charged already (SamplingFailed too)
            except BudgetExceeded:
                raise  # the resample's reservation was refused: the cancelled request is charged already
            except Exception:
                if chunk is not None:
                    chunk.add(worst)  # a failed request with unknown usage: its worst case
                    if requests is not None:
                        requests.done(request_key, worst)
                raise
            seconds = time.monotonic() - t0
        seed = seeds[-1]
        seq = res.sequences[0]
        toks = list(seq.tokens)
        parts = split_completion(toks, self.think_end, self.stop, self.end_of_text)
        tok = self.renderer.tokenizer
        thinking_raw = tok.decode(parts["thinking"], skip_special_tokens=False)
        answer_raw = tok.decode(parts["answer"], skip_special_tokens=False)
        thinking, answer = thinking_raw.strip(), answer_raw.strip()
        hit_cap = seq.stop_reason == "length" or len(toks) >= self.sampling["max_tokens"]
        content: list[Any] = []
        if thinking:
            content.append(ContentReasoning(reasoning=thinking))
        content.append(ContentText(text=answer))
        response_cost = prices.tinker_usd(BASE_MODEL, prefill=len(prompt_ids), sample=len(toks))
        if chunk is not None:
            chunk.add(response_cost)
            if requests is not None:
                requests.done(request_key, response_cost)
        cost = response_cost + sum(t["usd_charged"] for t in timeouts)
        meta = dict(
            tinker_stop_reason=seq.stop_reason, hit_cap=hit_cap, thinking_closed=parts["thinking_closed"],
            ended_with_stop=parts["ended_with_stop"],
            prompt_tokens=len(prompt_ids), thinking_tokens=len(parts["thinking"]), answer_tokens=len(parts["answer"]),
            completion_tokens=len(toks), prompt_cache_hit_tokens=getattr(res, "prompt_cache_hit_tokens", None),
            seed=seed, sampling=dict(self.sampling), stop=list(self.stop), renderer=self.renderer_name,
            model_path=self.model_path, label=self.label, sequence_id=getattr(seq, "sequence_id", None),
            rendered_prompt=tok.decode(prompt_ids, skip_special_tokens=False),
            raw_completion=tok.decode(toks, skip_special_tokens=False),
            thinking_raw=thinking_raw, answer_raw=answer_raw, seconds=round(seconds, 3), cost_usd_list=cost,
            timeouts=timeouts, charged_to_chunk=chunk is not None,
        )
        choice = ChatCompletionChoice(
            message=ChatMessageAssistant(content=content, model=self.model_name, source="generate"),
            stop_reason="max_tokens" if hit_cap else "stop")
        usage = ModelUsage(input_tokens=len(prompt_ids), output_tokens=len(toks), total_tokens=len(prompt_ids) + len(toks),
                           reasoning_tokens=len(parts["thinking"]))
        return ModelOutput(model=self.model_name, choices=[choice], usage=usage, time=seconds, metadata=meta)


modelapi_register(TinkerEvalAPI, "canada-tinker")


def eval_model(model_path: str = BASE_MODEL, *, label: str | None = None,
               sampling_client: tinker.SamplingClient | None = None, sampling: dict[str, Any] | None = None,
               timeout: float = EVAL_TIMEOUT_S) -> Model:
    """An inspect Model on Tinker with the plan's eval sampling settings."""
    api = TinkerEvalAPI(model_path, label=label, sampling_client=sampling_client, sampling=sampling, timeout=timeout)
    return Model(api=api, config=GenerateConfig(**api.sampling, max_connections=MAX_CONCURRENT))


def output_meta(output: ModelOutput | None) -> dict[str, Any]:
    """The Tinker metadata of an output, {} when there is none (e.g. a failed sample)."""
    return dict(output.metadata or {}) if output is not None else {}


def tinker_cost_upper(prompt_tokens: int, max_tokens: int = EVAL_SAMPLING["max_tokens"]) -> float:
    """Worst-case list-price cost of one sample: prompt tokens x prefill + max_tokens x sample price."""
    return prices.tinker_usd(BASE_MODEL, prefill=prompt_tokens, sample=max_tokens)
