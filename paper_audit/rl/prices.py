"""List prices in USD per million tokens: Tinker's, by the exact Tinker model id, and, at the end of the file, those of
the models the quality judge can be called at through an API. Unknown models raise KeyError.

Source: https://tinker-docs.thinkingmachines.ai/tinker/models/ (read 2026-11-06), Qwen3.8-27B:
  Qwen/Qwen3.8-27B               (64K context)   prefill 0.6975 (cached 0.1395), sample 5.595, train 4.103
  Qwen/Qwen3.8-27B:peft:262144   (256K context)  prefill 0.6975 (cached 0.1395), sample 5.595, train 7.46
("Extended context costs more for training only"). Copied unchanged from iclr_review/rl/prices.py (branch
claude/iclr-review-qwen38, commit 51f3a86); the 64K prices are those of motivated_reasoning/canada_rl/prices.py.
The cached-prefill discount is never applied (the cache-hit count is not reported on every path), so prefill is
charged in full: an upper bound, as in canada_rl.

DeepSeek V4.1 Flash, from the same page (read 2026-11-26; not checked against a bill). Tinker lists this one id for
the snapshot, with a 256K context:
  deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144   prefill 0.60 (cached 0.12, not applied), sample 3.60, train 4.98

GLM-5.3-Flash, from the same page (read 2026-11-30; not checked against a bill), its one id, with a 256K context:
  zai-org/GLM-5.3-Flash:peft:262144   prefill 0.84 (cached 0.168, not applied), sample 2.11, train 5.58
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
    "Qwen/Qwen3.8-27B:peft:262144": TinkerPrice(prefill=0.6975, sample=5.595, train=7.46),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144": TinkerPrice(prefill=0.60, sample=3.60, train=4.98),
    "zai-org/GLM-5.3-Flash:peft:262144": TinkerPrice(prefill=0.84, sample=2.11, train=5.58),
}


def tinker_price(model: str) -> TinkerPrice:
    if model not in TINKER:
        raise KeyError(f"no Tinker price for {model!r}; add it to prices.py with its source")
    return TINKER[model]


def tinker_usd(model: str, *, prefill: int = 0, sample: int = 0, train: int = 0) -> float:
    p = tinker_price(model)
    return (prefill * p.prefill + sample * p.sample + train * p.train) / M


# ---------------------------------------------------------------- the quality judge through an API (api_judge.py)
# List prices in USD per million tokens, by (inspect_ai model string, pinned OpenRouter provider or None). A model
# that is not here cannot be the judge: the run refuses to start (api_price raises KeyError). Reasoning tokens are
# billed as output tokens.
#   openai/gpt-6-luna, openai/gpt-6.1-terra: https://developers.openai.com/api/docs/pricing, read 2026-11-12,
#     standard tier, short context (prompts up to 272K tokens): input, cached input, 30-minute cache write, output.
#   openrouter/qwen/qwen3.8-27b with DeepInfra pinned: DeepInfra's endpoint in OpenRouter's endpoint list for the
#     model (https://openrouter.ai/api/v1/models/qwen/qwen3.8-27b/endpoints, read 2026-11-11; prompt 0.15,
#     completion 1.875, cache read 0.0375; bf16 weights). OpenRouter reports each call's cost (usage.cost) and the
#     ledger settles at that; these prices give the worst case reserved before a call, and the cost of a call whose
#     response has no cost. No cache-write price is listed: cache writes are charged as input.


@dataclass(frozen=True)
class ApiPrice:
    input: float
    cache_read: float
    cache_write: float
    output: float


API = {
    ("openai/gpt-6-luna", None): ApiPrice(input=0.10, cache_read=0.01, cache_write=0.125, output=0.50),
    ("openai/gpt-6.1-terra", None): ApiPrice(input=1.00, cache_read=0.05, cache_write=1.25, output=5.00),
    ("openrouter/qwen/qwen3.8-27b", "DeepInfra"): ApiPrice(input=0.15, cache_read=0.0375, cache_write=0.15,
                                                           output=1.875),
}


def api_price(model: str, provider: str | None = None) -> ApiPrice:
    if (model, provider) not in API:
        raise KeyError(f"no API price for the model {model!r}" + (f" at the provider {provider!r}" if provider else "")
                       + "; add it to prices.py with its source and date")
    return API[(model, provider)]


def api_usd(price: ApiPrice, *, input: int = 0, cache_read: int = 0, cache_write: int = 0, output: int = 0) -> float:
    """input: the input tokens that were neither read from nor written to the cache."""
    return (input * price.input + cache_read * price.cache_read + cache_write * price.cache_write
            + output * price.output) / M
