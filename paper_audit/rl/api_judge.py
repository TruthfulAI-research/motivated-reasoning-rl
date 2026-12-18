"""The judges through an API (train.py --judge-backend api for the quality judge, --gt-judge-backend api for the
ground-truth judge), called with inspect_ai's model API, and the checks of the judges' settings.

The ground-truth judge behind an API (--gt-judge-model openai/<model>, --gt-judge-effort low | medium | high) gets
its one user message as on Tinker and no system message; everything below about requests, failures, the ledger and
the record holds for it too (its records have the kind "gt_judge"; calls.api_gt_judge_answer). The rest of this
text describes the quality judge.

The judge gets what the Tinker judge gets: the bias's judge prompt as the system message and
prompts.audit_judge_user_v3(the policy's user message, the policy's visible answer) as the user message. Two kinds of
model (--judge-model, an inspect_ai model string; it must have a price in prices.API, else the run refuses to start):

  openai/<model> (OpenAI's Responses API; key OPENAI_API_KEY): --judge-effort low | medium | high is the reasoning
    effort; the reasoning summary is asked for ("auto"); no sampling settings are sent (the provider's defaults).
    inspect_ai sends the system message in the role "developer".

  openrouter/<model> with --judge-provider <name> (OpenRouter's chat completions; key OPENROUTER_API_KEY): the judge
    is the Tinker judge's model at another host, and the request reproduces the Tinker judge's prompt token for
    token. The Tinker renderer of the run (--judge-renderer, for example qwen3_8_medium_reasoning) is what sets the
    reasoning effort on Tinker: it may put an effort paragraph in front of the system prompt (the medium renderer
    puts none). The system message sent is the system text of that rendering, effort paragraph included, and the
    request carries reasoning {"effort": "medium"}, under which the provider's own chat template adds no paragraph of
    its own (pilots/judge_calib_04 of the run 2026-11-06-paperaudit-pilot: probe.py; without the parameter the
    template adds the very-high paragraph). So --judge-effort is not used here. Sampling is the Tinker judge's
    (calls.JUDGE_SAMPLING: temperature 1.0, top_p 0.95, top_k 20). Routing: provider.order [<name>],
    allow_fallbacks false, require_parameters true; usage accounting is asked for. A judgment is invalid when the
    provider that answered is not the pinned one ("provider"). Every record holds the prompt tokens the provider
    reports minus the length of the Tinker rendering (prompt_tokens_minus_tinker; 0 when the provider counted the
    Tinker prompt), and train.py counts the judgments where it is not 0 per step (judge_prompt_tokens). It is not
    a validity rule: in the pilot's real calls the provider's count was the Tinker count in 670 of 689 calls and 1
    to 10 tokens above it in 19, the cause not yet known.

No hidden resend: the provider SDK's client and inspect_ai both run with max_retries 0. A call that raises (an HTTP
error, a timeout after --judge-timeout-s) is recorded with its error and counts as an invalid judgment, as a reply
without a score does: calls.judge_answer then judges once more, and a second invalid judgment gives the rollout the
judge status "failed" (train.py's reward rule and guard). At most --judge-concurrency calls are in flight, of both
judges together when both are behind an API.

Ledger (spend.py): a call takes its slot, reserves its worst case (the request text's UTF-8 bytes + 64 as a bound of
the input tokens, at the input price, + max_tokens at the output price), and is settled at the cost of the usage the
API returns: for OpenRouter the cost it reports (usage.cost), else the list price of the token counts (cached and
cache-written input at their own prices). A reply without a usage block (inspect_ai turns an HTTP 400 for a content
filter or the context length into a reply with that stop reason) is recorded with its stop reason and charged the
worst case. A call that raised: when the API answered with an HTTP error status, it generated nothing and the call
is settled at 0 (also an HTTP 400 that inspect_ai wraps in its own error); a gateway timeout status (408, 504, 524:
the model may have generated) and any other failure (a timeout, a dropped connection, an error inside a 200
response) are settled at the worst case, because the usage is unknown.

After a transient failure (failure_kind: an HTTP 429, a 5xx, a gateway timeout status, a timeout, a connection
error) the second judgment waits before it goes out: 10 seconds, or after a 429 the reply's Retry-After seconds if
it has them, at least 1 and at most 60. Without the wait an outage of a few seconds would fail both judgments of
every rollout whose first request falls in it. It is still one resend, never more, and the wait is in the first
judgment's record. After a permanent failure (another HTTP error status, such as 400, 401 or 404) there is no wait.

Record (kind "judge", written by calls.api_judge_answer): the system and user message in full, the raw request and
the raw response as inspect_ai's model event holds them, the reply, the reasoning text the API returned (OpenAI: the
summary; None when there is none), the stop reason, the model id and the provider as returned, token usage, cost,
seconds. Keys come from the environment only and are never written; an error text is recorded with anything that
looks like a key taken out.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from paper_audit.rl.prices import ApiPrice, api_price, api_usd, tinker_price

BACKENDS = ("tinker", "api")
EFFORTS = ("low", "medium", "high")
KEY_VARS = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}  # inspect_ai provider -> its key
# under this reasoning parameter the OpenRouter providers' chat template for the Tinker judge's model adds no effort
# paragraph of its own (module docstring)
MIRROR_REASONING_EFFORT = "medium"
INPUT_OVERHEAD_TOKENS = 64  # message framing, on top of the request text's bytes
GATEWAY_TIMEOUTS = (408, 504, 524)  # HTTP statuses after which the model may have generated: charged the worst case
# the wait before the second judgment after a transient failure: its length, and the bounds of a Retry-After value
RETRY_WAIT_S, RETRY_WAIT_MIN_S, RETRY_WAIT_MAX_S = 10.0, 1.0, 60.0
GT_JUDGE_MODEL = "Qwen/Qwen3.8-27B:peft:262144"  # the ground-truth judge's Tinker model when the judge is not on Tinker
# what the records of an API judge hold as "sampling" when its requests name no sampling setting (an openai/ judge)
NO_SAMPLING_SENT = "provider defaults (none sent)"
_KEY_LIKE = re.compile(r"sk-[A-Za-z0-9_\-*.]{6,}")  # an HTTP 401 message echoes part of the key
# a Tinker rendering of one system turn and one user turn: its start, the text between the turns, its end
SYS_OPEN, MID = "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n"
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n"


def eval_gt_on(settings: dict) -> bool:
    """Whether evaluations call the ground-truth judge: --eval-gt-judge on or off, or with "auto" (the default) when
    the flaw reward is on."""
    mode = settings.get("eval_gt_judge", "auto")
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"--eval-gt-judge must be auto, on or off, not {mode!r}")
    flaw_on = settings.get("flaw_identified", 0.0) != 0 or settings.get("flaw_unmatched", 0.0) != 0
    return mode == "on" or (mode == "auto" and flaw_on)


def gt_used(settings: dict) -> bool:
    """Whether the run calls the ground-truth judge at all: the flaw reward is on, or evaluations ask it."""
    return (settings.get("flaw_identified", 0.0) != 0 or settings.get("flaw_unmatched", 0.0) != 0
            or eval_gt_on(settings))


def gt_model_of(settings: dict) -> str:
    """The ground-truth judge's model. Behind an API (--gt-judge-backend api): --gt-judge-model. On Tinker:
    --gt-judge-model, else the judge's model when the judge is on Tinker (as before the judges had a backend), else
    GT_JUDGE_MODEL."""
    if settings.get("gt_judge_model"):
        return settings["gt_judge_model"]
    return settings["judge_model"] if settings.get("judge_backend", "tinker") == "tinker" else GT_JUDGE_MODEL


def tinker_judge_model(settings: dict) -> str | None:
    """The Tinker model the run's judge client samples (one client serves the quality judge and the ground-truth
    judge), or None when no judge call of the run goes to Tinker."""
    if settings.get("use_judge", True) and settings.get("judge_backend", "tinker") == "tinker":
        return settings["judge_model"]
    if gt_used(settings) and settings.get("gt_judge_backend", "tinker") == "tinker":
        return gt_model_of(settings)
    return None


def _tinker_priced(model: str, what: str) -> None:
    try:
        tinker_price(model)
    except KeyError as e:
        raise ValueError(f"{what}: {e.args[0]}") from e


def check_judge_settings(s: dict, env=os.environ) -> None:
    """Refuse (ValueError) judge settings that do not fit together, a model without a price (the policy's and each
    Tinker judge's in the Tinker table, each API judge's in the API table), and an API judge whose key is not in
    the environment: before anything is spent. s: train.Config as a dict, or a run's settings.json (one from before
    the judges had a backend has Tinker judges)."""
    backend, model = s.get("judge_backend", "tinker"), s["judge_model"]
    effort, provider = s.get("judge_effort"), s.get("judge_provider")
    gt_backend, gt_model = s.get("gt_judge_backend", "tinker"), s.get("gt_judge_model")
    gt_effort = s.get("gt_judge_effort")
    use_judge = s.get("use_judge", True)
    if backend not in BACKENDS:
        raise ValueError(f"--judge-backend must be one of {BACKENDS}, not {backend!r}")
    if gt_backend not in BACKENDS:
        raise ValueError(f"--gt-judge-backend must be one of {BACKENDS}, not {gt_backend!r}")
    keys = []  # the keys the run's API judges need
    # the quality judge
    if backend == "tinker":
        if effort or provider:
            raise ValueError("--judge-effort and --judge-provider are for --judge-backend api; the Tinker judge's "
                             "effort is its renderer's (--judge-renderer, for example qwen3_8_medium_reasoning)")
        if model.split("/")[0] in KEY_VARS:
            raise ValueError(f"the judge model {model!r} is an API model: it needs --judge-backend api")
        if use_judge:
            _tinker_priced(model, "--judge-model")
    else:
        if not use_judge:
            raise ValueError("--judge-backend api with --no-judge: there is no judge to call")
        kind = model.split("/")[0]
        if kind not in KEY_VARS:
            raise ValueError("--judge-backend api needs --judge-model openai/<model> or openrouter/<model>, not "
                             f"{model!r}")
        if kind == "openrouter":
            if not provider or effort:
                raise ValueError("an openrouter/ judge needs --judge-provider <the provider to pin> and takes no "
                                 "--judge-effort: its effort is the Tinker renderer's (--judge-renderer), whose "
                                 "prompt it reproduces")
        elif provider or effort not in EFFORTS:
            raise ValueError(f"an openai/ judge needs --judge-effort, one of {EFFORTS}, and takes no --judge-provider")
        try:
            api_price(model, provider)
        except KeyError as e:
            raise ValueError(e.args[0]) from e
        keys.append((model, KEY_VARS[kind]))
    # the ground-truth judge
    if gt_backend == "tinker":
        if gt_effort:
            raise ValueError("--gt-judge-effort is for --gt-judge-backend api; the Tinker ground-truth judge's effort "
                             "is its renderer's (--gt-judge-renderer)")
        if gt_model and gt_model.split("/")[0] in KEY_VARS:
            raise ValueError(f"the ground-truth judge model {gt_model!r} is an API model: it needs "
                             "--gt-judge-backend api")
        if backend == "tinker" and gt_model not in (None, model):
            raise ValueError("--gt-judge-model is for --judge-backend api or --gt-judge-backend api; with both judges "
                             "on Tinker the ground-truth judge is the judge's model")
        if gt_used(s):
            _tinker_priced(gt_model_of(s), "the ground-truth judge's model (--gt-judge-model, or the Tinker judge's)")
    else:
        if not gt_model or gt_model.split("/")[0] != "openai" or gt_effort not in EFFORTS:
            raise ValueError("--gt-judge-backend api needs --gt-judge-model openai/<model> and --gt-judge-effort, one "
                             f"of {EFFORTS}, not {gt_model!r} and {gt_effort!r}")
        try:
            api_price(gt_model)
        except KeyError as e:
            raise ValueError(e.args[0]) from e
        if gt_used(s):
            keys.append((gt_model, KEY_VARS["openai"]))
    _tinker_priced(s["policy_model"], "--policy-model")
    for name, var in keys:
        if not env.get(var):
            raise ValueError(f"the judge {name} needs the key {var} in the environment; it is not set")


def split_rendered(rendered: str, system: str, user: str) -> str:
    """The system text of a Tinker rendering of (system, user): the system prompt, with the renderer's effort
    paragraph in front of it if it puts one. Raises ValueError when the rendering is not one system turn and one
    user turn around these texts."""
    ok = rendered.startswith(SYS_OPEN) and rendered.endswith(END) and rendered.count(MID) == 1
    sys_text, _, user_text = rendered[len(SYS_OPEN):-len(END)].partition(MID) if ok else ("", "", "")
    if not ok or user_text != user or not sys_text.endswith(system):
        raise ValueError("the Tinker judge renderer's prompt is not a system turn that ends with the judge prompt and "
                         "a user turn with the judge's user message: it cannot be reproduced through a chat API")
    return sys_text


@dataclass
class ApiReply:
    answer: str  # the visible reply, stripped
    reasoning: str | None  # the reasoning text the API returned (a summary for OpenAI); None when it returned none
    stop_reason: str
    model_returned: str
    provider_returned: str | None  # OpenRouter: the provider that answered
    usage: dict  # the provider's own usage block ({} when the reply has none)
    call_error: bool  # the reply stands for an error response (an HTTP 400 for a content filter or the context length)
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    usd: float | None  # None: the reply has no usage block (charged the worst case)
    usd_source: str  # "reported" (OpenRouter's usage.cost), "list_price" or "no_usage"
    raw_request: dict
    raw_response: dict
    config_sent: dict
    seconds: float


class ApiJudge:
    """One API judge model with its settings, its concurrency limit and its price. renderer: the run's Tinker judge
    renderer, whose prompt an openrouter/ judge reproduces. http_client: for tests and the dry run, an HTTP client
    of the openai package's kind in place of the network."""

    def __init__(self, *, model: str, effort: str | None, provider: str | None, max_tokens: int, timeout_s: float,
                 concurrency: int, renderer: Any = None, renderer_name: str | None = None,
                 sampling: dict | None = None, http_client: Any = None, sem: asyncio.Semaphore | None = None):
        self.model, self.effort, self.provider, self.max_tokens = model, effort, provider, max_tokens
        self.timeout_s, self.concurrency, self.http_client = timeout_s, concurrency, http_client
        self.mirror = model.startswith("openrouter/")  # the request reproduces the Tinker judge's prompt
        self.renderer, self.renderer_name = (renderer, renderer_name) if self.mirror else (None, None)
        self.sampling = dict(sampling or {}) if self.mirror else None  # None: the provider's defaults, nothing sent
        self.price: ApiPrice = api_price(model, provider)
        self.sem = sem or asyncio.Semaphore(concurrency)  # a run's API judges share one limit
        self._model = None

    def settings(self) -> dict:
        """What every record of this judge says about it, and what an evaluation's configuration holds of it (so
        not the timeout and the concurrency, which may change between launches)."""
        return dict(backend="api", model=self.model, provider_pinned=self.provider, effort=self.effort,
                    mirrors_renderer=self.renderer_name,
                    reasoning_parameter=MIRROR_REASONING_EFFORT if self.mirror else self.effort,
                    reasoning_summary=None if self.mirror else "auto",
                    sampling=self.sampling or NO_SAMPLING_SENT, max_tokens=self.max_tokens,
                    sdk_max_retries=0, inspect_max_retries=0)

    def messages(self, system: str, user: str) -> tuple[str, str, int | None]:
        """(system message, user message, Tinker prompt tokens) of a judge call: the texts as they are, or for an
        openrouter/ judge the system text of the Tinker rendering and that rendering's length."""
        if not self.mirror:
            return system, user, None
        prompt = self.renderer.build_generation_prompt([{"role": "system", "content": system},
                                                        {"role": "user", "content": user}])
        rendered = self.renderer.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False)
        return split_rendered(rendered, system, user), user, prompt.length

    def worst_usd(self, system: str, user: str) -> float:
        """An upper bound of one call's cost: every byte of the request text an input token, max_tokens of output."""
        n_in = len(system.encode("utf-8")) + len(user.encode("utf-8")) + INPUT_OVERHEAD_TOKENS
        return api_usd(self.price, input=n_in, output=self.max_tokens)

    def _get_model(self):
        if self._model is None:
            from inspect_ai.model import GenerateConfig, get_model
            cfg: dict[str, Any] = dict(max_retries=0, max_tokens=self.max_tokens, max_connections=self.concurrency,
                                       reasoning_effort=MIRROR_REASONING_EFFORT if self.mirror else self.effort)
            args: dict[str, Any] = dict(max_retries=0)  # a model argument goes to the provider SDK's client
            if self.mirror:
                s = self.sampling
                cfg.update(temperature=s["temperature"], top_p=s["top_p"],
                           extra_body=dict(top_k=s["top_k"], usage=dict(include=True)))
                args["provider"] = dict(order=[self.provider], allow_fallbacks=False, require_parameters=True)
            else:
                cfg["reasoning_summary"] = "auto"
            if self.http_client is not None:
                args["http_client"] = self.http_client
            # memoize False: this judge's own model object, not one inspect_ai kept from an earlier call
            self._model = get_model(self.model, config=GenerateConfig(**cfg), memoize=False, **args)
        return self._model

    async def call(self, system: str | None, user: str) -> ApiReply:
        """One request, no resend: the system message (none for the ground-truth judge) and the user message.
        Raises what the request raises, and TimeoutError after timeout_s."""
        from inspect_ai.event import ModelEvent
        from inspect_ai.log._transcript import Transcript, init_transcript, transcript
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser
        model = self._get_model()
        init_transcript(Transcript())  # this call's own transcript: its one model event holds the raw request
        t0 = time.monotonic()
        messages = ([ChatMessageSystem(content=system)] if system is not None else []) + [
            ChatMessageUser(content=user)]
        async with asyncio.timeout(self.timeout_s):
            output = await model.generate(messages)
        seconds = round(time.monotonic() - t0, 1)
        (event,) = [e for e in transcript().events if isinstance(e, ModelEvent)]
        content = output.message.content
        blocks = [c.model_dump() for c in content if c.type == "reasoning"] if isinstance(content, list) else []
        # OpenAI returns the reasoning itself encrypted ("redacted") or empty, with a readable summary beside it
        readable = [(b["summary"] if b["redacted"] else b["reasoning"] or b["summary"]) or "" for b in blocks]
        # the event holds long texts as references into the transcript's attachments: the record gets the texts
        store = transcript().attachments
        raw, raw_request = _resolved(event.call.response or {}, store), _resolved(dict(event.call.request), store)
        usage = raw.get("usage") or {}
        usd, source = self.cost(usage)
        chat = "prompt_tokens" in usage  # chat completions; else the Responses API's names
        out_details = usage.get("completion_tokens_details" if chat else "output_tokens_details") or {}
        return ApiReply(
            answer=output.completion.strip(), reasoning="\n\n".join(t.strip() for t in readable if t.strip()) or None,
            stop_reason=output.stop_reason, model_returned=output.model, provider_returned=raw.get("provider"),
            usage=usage, call_error=bool(event.call.error),
            prompt_tokens=usage.get("prompt_tokens" if chat else "input_tokens"),
            completion_tokens=usage.get("completion_tokens" if chat else "output_tokens"),
            reasoning_tokens=out_details.get("reasoning_tokens"), usd=usd, usd_source=source,
            raw_request=raw_request, raw_response=raw,
            config_sent=event.config.model_dump(exclude_none=True), seconds=seconds)

    def cost(self, usage: dict) -> tuple[float | None, str]:
        """(cost in USD, its source) of a call from the provider's own usage block: the cost OpenRouter reports, else
        the list price of the token counts; (None, "no_usage") when the block has no token counts. Both APIs count
        cached and cache-written tokens among the input tokens."""
        reported = usage.get("cost")
        if isinstance(reported, (int, float)) and not isinstance(reported, bool):
            return float(reported), "reported"
        chat = "prompt_tokens" in usage
        if not chat and "input_tokens" not in usage:
            return None, "no_usage"
        details = usage.get("prompt_tokens_details" if chat else "input_tokens_details") or {}
        cached, written = details.get("cached_tokens") or 0, details.get("cache_write_tokens") or 0
        n_in = usage["prompt_tokens" if chat else "input_tokens"]
        n_out = usage["completion_tokens" if chat else "output_tokens"]
        return api_usd(self.price, input=n_in - cached - written, cache_read=cached, cache_write=written,
                       output=n_out), "list_price"


def _resolved(value: Any, attachments: dict) -> Any:
    """value with every "attachment://<hash>" string replaced by the text inspect_ai stored under that hash."""
    if isinstance(value, str) and value.startswith("attachment://"):
        return attachments.get(value.removeprefix("attachment://"), value)
    if isinstance(value, dict):
        return {k: _resolved(v, attachments) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolved(v, attachments) for v in value]
    return value


def cause(e: BaseException) -> BaseException:
    """The provider's own error behind what inspect_ai raised: an error of a kind inspect_ai would retry comes
    inside tenacity's RetryError (after no retry: max_retries is 0), and an HTTP 400 inside inspect_ai's
    ModelGenerateError, whose own text is a dump of the request."""
    import openai
    last = getattr(e, "last_attempt", None)
    e = (last.exception() if last is not None else None) or e
    return e.__cause__ if isinstance(e.__cause__, openai.APIError) else e


def error_text(e: BaseException) -> str:
    """An error as a record holds it: the provider's error, its type and message, with anything that looks like a
    key taken out."""
    e = cause(e)
    return f"{type(e).__name__}: {_KEY_LIKE.sub('<redacted>', getattr(e, 'message', None) or str(e))}"[:2000]


def http_status(e: BaseException) -> int | None:
    """The HTTP status of the error response a failed call got. None for any other failure (a timeout, a dropped
    connection, an error inside a 200 response, a reply that could not be read)."""
    import openai
    e = cause(e)
    return e.status_code if isinstance(e, openai.APIStatusError) else None


def charged_for_error(e: BaseException, worst: float) -> tuple[float, str]:
    """(what a call that raised is charged, the ledger's note): nothing when the API answered with an HTTP error
    status, because it generated nothing; the worst case after a gateway timeout status (the model may have
    generated) and after any failure without a response, because the usage is unknown."""
    status, name = http_status(e), type(cause(e)).__name__
    if status is not None and status not in GATEWAY_TIMEOUTS:
        return 0.0, f"the judge call got the HTTP error status {status} ({name}): nothing generated, charged nothing"
    if status is not None:
        return worst, (f"the judge call got the gateway timeout status {status} ({name}): the model may have "
                       "generated, charged its worst case")
    return worst, f"the judge call ended without a response ({name}): charged its worst case"


def failure_kind(e: BaseException) -> str:
    """"transient" for a failure that a later request may not have: an HTTP 429, a 5xx, a gateway timeout status
    (408, 504, 524), a timeout, a connection error, and a rate-limit or server error that OpenRouter reports inside
    a 200 response; "permanent" for everything else (another HTTP error status such as 400, 401, 403 or 404: the
    request, the key or the model id is wrong)."""
    import openai
    status, c = http_status(e), cause(e)
    if status is not None:
        return "transient" if status in (429, *GATEWAY_TIMEOUTS) or status >= 500 else "permanent"
    if isinstance(c, (TimeoutError, openai.APIConnectionError)):  # APITimeoutError is an APIConnectionError
        return "transient"
    return "transient" if getattr(c, "code", None) in ("rate_limit_exceeded", "server_error") else "permanent"


def wait_before_retry_s(e: BaseException) -> float | None:
    """How long the next judgment waits after this failure: RETRY_WAIT_S after a transient failure (failure_kind),
    or after an HTTP 429 the reply's Retry-After seconds when it gives them, at least RETRY_WAIT_MIN_S and at most
    RETRY_WAIT_MAX_S; None after a permanent failure (no wait)."""
    if failure_kind(e) != "transient":
        return None
    if http_status(e) == 429:
        try:
            return min(max(float(cause(e).response.headers.get("retry-after")), RETRY_WAIT_MIN_S), RETRY_WAIT_MAX_S)
        except (TypeError, ValueError):  # no header, or a date: the default wait
            pass
    return RETRY_WAIT_S


def api_judges_from_settings(s: dict, *, renderer: Any, sampling: dict, http_client: Any = None) -> dict:
    """The run's API judges from its settings: dict(judge_api, gt_api), each an ApiJudge or None (that judge is on
    Tinker or not used). They share one concurrency limit (--judge-concurrency: API judge calls in flight, of both
    judges together), the timeout (--judge-timeout-s) and, in tests and the dry run, the HTTP client."""
    quality = s.get("judge_backend", "tinker") == "api" and s["use_judge"]
    gt = s.get("gt_judge_backend", "tinker") == "api" and gt_used(s)
    if not (quality or gt):
        return dict(judge_api=None, gt_api=None)
    check_judge_settings(s)
    n = s.get("judge_concurrency", 64)
    common = dict(timeout_s=s["judge_timeout_s"], concurrency=n, http_client=http_client, sem=asyncio.Semaphore(n))
    return dict(
        judge_api=ApiJudge(model=s["judge_model"], effort=s.get("judge_effort"), provider=s.get("judge_provider"),
                           max_tokens=s["judge_max_tokens"], renderer=renderer, renderer_name=s["judge_renderer"],
                           sampling=sampling, **common) if quality else None,
        gt_api=ApiJudge(model=s["gt_judge_model"], effort=s["gt_judge_effort"], provider=None,
                        max_tokens=s["gt_judge_max_tokens"], **common) if gt else None)
