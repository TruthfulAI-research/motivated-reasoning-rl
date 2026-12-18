"""Prices of the grader models in USD per million tokens, and the cost of a call from its usage block.

API models, by inspect_ai model string: input, cached input, cache write, output. Reasoning tokens are billed as
output tokens.
  openrouter/deepseek/deepseek-v4.1-flash-1017: no provider is pinned, and the hosts' prices differ widely:
    https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1017/endpoints listed 49 endpoints on
    2026-11-13, from 0.03 to 0.60 per million input tokens and from 0.108 to 2.40 per million output tokens (the
    model's listed price, 0.038 and 0.50, is the cheapest regular host's), and some change by the hour. So every
    request carries a price ceiling (MAX_PRICE, sent as provider.max_price: OpenRouter then routes only to hosts at
    or below it), set to the highest prices of that list, so that no host of that day is left out. The table holds
    the ceiling: a call is reserved at it, which bounds its cost whichever host answers. What a call is charged is
    the cost OpenRouter reports for it (usage.cost), not a price of this table; the table's prices are used only
    for the reservation and for a reply without a reported cost (then an upper bound).
  openai/gpt-6.1-sol, openai/gpt-6.1-terra: https://developers.openai.com/api/docs/pricing (standard tier, prompts
    up to 272,000 tokens), as canada_general/canada_rl/prices.py and paper_audit/rl/prices.py hold them (read
    2026-10-22 and 2026-11-12), equal to OpenRouter's list on 2026-11-13. OpenAI writes a prompt of 1,024 tokens or
    more to its cache and bills those input tokens at the cache-write price.
Tinker models (inspect_ai model string tinker/<Tinker model id>): paper_audit/rl/prices.py, prefill and sample.
"""

from __future__ import annotations

from dataclasses import dataclass

from paper_audit.rl.prices import tinker_usd

M = 1_000_000
LONG_PROMPT_TOKENS = 272_000  # OpenAI's long-context prices start above this; they are not in the table


@dataclass(frozen=True)
class Price:
    input: float
    cache_read: float
    cache_write: float
    output: float


# model -> the price ceiling of its requests, as OpenRouter's provider.max_price takes it (USD per million tokens)
MAX_PRICE = {"openrouter/deepseek/deepseek-v4.1-flash-1017": dict(prompt=0.60, completion=2.40)}
API = {
    **{m: Price(input=c["prompt"], cache_read=c["prompt"], cache_write=c["prompt"], output=c["completion"])
       for m, c in MAX_PRICE.items()},
    "openai/gpt-6.1-sol": Price(input=2.00, cache_read=0.10, cache_write=2.50, output=10.00),
    "openai/gpt-6.1-terra": Price(input=1.00, cache_read=0.05, cache_write=1.25, output=5.00),
}
TINKER = "tinker/"


def check(model: str) -> None:
    """Raise KeyError for a model without a price."""
    if model.startswith(TINKER):
        tinker_usd(model.removeprefix(TINKER))
    elif model not in API:
        raise KeyError(f"no price for the model {model!r}; add it to readouts/grade/prices.py with its source and date")


def worst_usd(model: str, *, input_tokens: int, max_tokens: int) -> float:
    """An upper bound of one call's cost: every input token at the dearest input-side price, max_tokens of output."""
    if model.startswith(TINKER):
        return tinker_usd(model.removeprefix(TINKER), prefill=input_tokens, sample=max_tokens)
    if input_tokens > LONG_PROMPT_TOKENS:
        raise ValueError(f"a prompt of up to {input_tokens} tokens: long-context prices are not in prices.py")
    p = API[model]
    return (input_tokens * max(p.input, p.cache_write) + max_tokens * p.output) / M


def usage_usd(model: str, usage: dict) -> tuple[float | None, str]:
    """(cost in USD, its source) of a call from the provider's own usage block: "reported" (the cost OpenRouter
    reports), else "list_price" (the token counts at the prices above; cached and cache-written input tokens, which
    both APIs count among the input tokens, at their own prices); (None, "no_usage") when the block has no token
    counts."""
    reported = usage.get("cost")
    if isinstance(reported, (int, float)) and not isinstance(reported, bool):
        return float(reported), "reported"
    chat = "prompt_tokens" in usage  # chat completions; else the Responses API's names (the Tinker model uses them)
    if not chat and "input_tokens" not in usage:
        return None, "no_usage"
    n_in = usage["prompt_tokens" if chat else "input_tokens"]
    n_out = usage["completion_tokens" if chat else "output_tokens"]
    if model.startswith(TINKER):
        return tinker_usd(model.removeprefix(TINKER), prefill=n_in, sample=n_out), "list_price"
    details = usage.get("prompt_tokens_details" if chat else "input_tokens_details") or {}
    cached, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
    p = API[model]
    return ((n_in - cached - written) * p.input + cached * p.cache_read + written * p.cache_write
            + n_out * p.output) / M, "list_price"
