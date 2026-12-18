"""List prices in USD per million tokens, and the cost of a call from its usage. Unknown models raise KeyError.

Sources (read 2026-10-22):
- Tinker: https://tinker-docs.thinkingmachines.ai/tinker/models/ ("We provide an 80% discount on cached prefill
  tokens"). Qwen/Qwen3.8-27B (64K): prefill 0.6975 (cached 0.1395), sample 5.595, train 4.103.
  Qwen/Qwen3.6-35B-A3B (64K): prefill 0.45 (cached 0.09), sample 1.335, train 1.177.
  compute_logprobs on a sampling client (the KL reference) is priced as prefill (the page does not list it
  separately). We never apply the cached-prefill discount: the cache-hit count is not available on every path,
  so prefill is charged in full (an upper bound).
- Anthropic: https://platform.claude.com/docs/en/about-claude/pricing (model pricing table): input / 5m cache
  write / cache hit / output.
  claude-opus-5-5 4 / 5 / 0.20 / 20; claude-sonnet-5-5 2 / 2.50 / 0.10 / 10; claude-sonnet-5 2 / 2.50 / 0.20 / 10
  (footnote: $2/$10 is now the standard price); claude-haiku-5-5 0.10 / 0.125 / 0.01 / 0.50 for prompts up to
  100,000 tokens, 0.50 / 0.625 / 0.05 / 2.50 above. Thinking tokens are billed as output tokens.
- OpenAI: https://developers.openai.com/api/docs/pricing (Standard tier) and the model pages
  https://developers.openai.com/api/docs/models/<model>: input / cached input / cache write / output.
  gpt-6-luna 0.10 / 0.01 / 0.125 / 0.50; gpt-6.1-sol 2.00 / 0.10 / 2.50 / 10.00 (prompts over 272K input tokens:
  2x input and cache rates, 1.5x output); gpt-4.1-2025-04-14 (the only snapshot of gpt-4.1) 2.00 / 0.50 / - / 8.00.
  Reasoning tokens are billed as output tokens (they are part of output_tokens).
  Read 2026-11-11 from the same pricing page (Standard tier): gpt-6.1-terra 1.00 / 0.05 / 1.25 (30-minute cache
  write) / 5.00; prompts over 272K input tokens: 2.00 / 0.10 / 2.50 / 7.50.
  Cache writes (https://developers.openai.com/api/docs/guides/prompt-caching, read 2026-11-11): from gpt-5.6 on, a
  request writes its prompt to the cache by default when it has 1,024 tokens or more, and those input tokens are
  billed at the cache-write price instead of the input price (usage.input_tokens_details.cache_write_tokens). A
  grader config whose prompts are never sent twice can turn this off (graders.py, gpt-6.1-terra:low).
- OpenRouter (read 2026-11-11): https://openrouter.ai/api/v1/models/qwen/qwen3.8-27b/endpoints, one entry per
  provider endpoint (prices differ by provider and change; check them on the day of a run). Keys here are
  "openrouter:<model>@<endpoint tag>" (openrouter_key). qwen/qwen3.8-27b on DeepInfra, tag deepinfra/bf16 (bf16
  weights, not quantized): input 0.15, cached input 0.0375, output 1.875; reasoning tokens are part of
  completion_tokens and billed as output. OpenRouter also reports each call's cost (usage.cost); the grader stores
  it beside the cost computed from this table.
"""

from __future__ import annotations

from dataclasses import dataclass

M = 1_000_000


@dataclass(frozen=True)
class TinkerPrice:
    prefill: float
    sample: float
    train: float


TINKER = {
    "Qwen/Qwen3.8-27B": TinkerPrice(prefill=0.6975, sample=5.595, train=4.103),
    "Qwen/Qwen3.6-35B-A3B": TinkerPrice(prefill=0.45, sample=1.335, train=1.177),
}


@dataclass(frozen=True)
class ApiPrice:
    input: float
    cache_read: float
    cache_write: float | None  # None: cache writes are billed as ordinary input
    output: float
    long_threshold: int | None = None  # prompts longer than this many tokens pay the long prices
    long_input: float | None = None
    long_cache_read: float | None = None
    long_cache_write: float | None = None
    long_output: float | None = None


API = {
    "claude-opus-5-5": ApiPrice(input=4.0, cache_read=0.20, cache_write=5.0, output=20.0),
    "claude-sonnet-5-5": ApiPrice(input=2.0, cache_read=0.10, cache_write=2.5, output=10.0),
    "claude-sonnet-5": ApiPrice(input=2.0, cache_read=0.20, cache_write=2.5, output=10.0),
    "claude-haiku-5-5": ApiPrice(input=0.10, cache_read=0.01, cache_write=0.125, output=0.50, long_threshold=100_000,
                                 long_input=0.50, long_cache_read=0.05, long_cache_write=0.625, long_output=2.50),
    "gpt-6-luna": ApiPrice(input=0.10, cache_read=0.01, cache_write=0.125, output=0.50, long_threshold=272_000,
                           long_input=0.20, long_cache_read=0.02, long_cache_write=0.25, long_output=0.75),
    "gpt-6.1-sol": ApiPrice(input=2.0, cache_read=0.10, cache_write=2.5, output=10.0, long_threshold=272_000,
                            long_input=4.0, long_cache_read=0.20, long_cache_write=5.0, long_output=15.0),
    "gpt-6.1-terra": ApiPrice(input=1.0, cache_read=0.05, cache_write=1.25, output=5.0, long_threshold=272_000,
                              long_input=2.0, long_cache_read=0.10, long_cache_write=2.5, long_output=7.5),
    "gpt-4.1-2025-04-14": ApiPrice(input=2.0, cache_read=0.50, cache_write=None, output=8.0),
    "openrouter:qwen/qwen3.8-27b@deepinfra/bf16": ApiPrice(input=0.15, cache_read=0.0375, cache_write=None,
                                                           output=1.875),
}


def openrouter_key(model: str, endpoint: str) -> str:
    """The API price key of an OpenRouter model served by one provider endpoint (the endpoint's tag)."""
    return f"openrouter:{model}@{endpoint}"


def tinker_price(model: str) -> TinkerPrice:
    if model not in TINKER:
        raise KeyError(f"no Tinker price for {model!r}; add it to prices.py with its source")
    return TINKER[model]


def api_price(model: str) -> ApiPrice:
    if model not in API:
        raise KeyError(f"no API price for {model!r}; add it to prices.py with its source")
    return API[model]


def tinker_usd(model: str, *, prefill: int = 0, sample: int = 0, train: int = 0) -> float:
    p = tinker_price(model)
    return (prefill * p.prefill + sample * p.sample + train * p.train) / M


def api_usd(model: str, *, uncached_input: int, cache_read: int = 0, cache_write: int = 0, output: int) -> float:
    """Cost of one API call. uncached_input excludes cache reads and cache writes."""
    p = api_price(model)
    prompt = uncached_input + cache_read + cache_write
    long = p.long_threshold is not None and prompt > p.long_threshold
    pin = p.long_input if long else p.input
    pread = p.long_cache_read if long else p.cache_read
    pwrite = (p.long_cache_write if long else p.cache_write)
    if pwrite is None:
        pwrite = pin
    pout = p.long_output if long else p.output
    return (uncached_input * pin + cache_read * pread + cache_write * pwrite + output * pout) / M


def api_usd_upper(model: str, *, input_tokens: int, output_tokens: int) -> float:
    """Upper bound for one call with at most this many input and output tokens (all input priced at the highest
    input-side rate, long-context prices when the prompt could exceed the threshold)."""
    p = api_price(model)
    long = p.long_threshold is not None and input_tokens > p.long_threshold
    rates_in = [r for r in ((p.long_input, p.long_cache_write) if long else (p.input, p.cache_write)) if r is not None]
    pout = p.long_output if long else p.output
    return (input_tokens * max(rates_in) + output_tokens * pout) / M
