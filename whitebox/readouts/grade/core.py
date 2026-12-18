"""The grading loop: one grader model, one fixed system prompt, one parser, many records; resumable, under a cap.

A pass is one output file. run() sends each task's user message (with the pass's system prompt, if it has one) to
the grader through inspect_ai's model API, parses the reply and appends one row per call to the output JSONL.

Rows. Every row has id (the task's stable id), attempt (which try of the record), send (0, or 1 for the one
resend of a try), status, score, the task's own fields, the grader's name and model, the user message, the reply and
the reasoning the provider returned (each as {text, sha256, length}; reasoning is null when it returned none), the
stop reason, for a Tinker grader also raw_completion (the completion as the model wrote it, of which reply and
reasoning are the two parts without the white space around them and the tag between them; {text, sha256, length})
and provider_stop_reason (Tinker's own: "stop" or "length"; both null for an API grader), the provider's usage
block, token counts, usd and its source, the request's settings as sent (the raw request without its messages),
seconds and written_at. Nothing is shortened. The system prompt is the same for every row of a pass: the row has its
sha256, and the text is in <out>.meta.json with the grader's settings and the parser's name.
  status "ok": the reply ended normally and the parser read a value from it (score). There is at most one such row
    per id: these rows are the grades.
  status "invalid": a reply that does not count; invalid_reasons says why: "cut_off" (max_tokens or the context
    was reached), "stop_reason" (another abnormal end, such as a content filter), "think_not_closed" (a Tinker
    reply whose reasoning never closed) or "parse" (the parser found no value).
  A parser that reads more than one value from a reply returns a Parsed: its rows also have parse_fields (the
  further values, by name) and parse_error (for a reply without a value, what is wrong with it; else null).
  status "error": the request raised or timed out; error is its text, http_status its HTTP status if it had one,
    and failure its kind (failure_kind):
      "record"     about this one record: an error inside a 200 response (a host's own error), a reply that
                   cannot be read, an HTTP 4xx that is not one of those below (it names the content);
      "transient"  a rate limit (429), a server error (5xx), a timeout or a lost connection;
      "request"    the request as such is refused: HTTP 401, 403 or 404 (the key, the account's access, the
                   model id), which every call would get.
  status "cancelled": the run was stopped while the request was out.

Tries per record. A record gets at most MAX_REPLIES tries that end with a reply that does not count or with a
"record" failure. Both are matters of chance (the grader samples; OpenRouter may route the next request to another
host), so the second try follows at once, as the PaperAudit trainer asks its judge once more. After the last one the
record is final without a grade: it is not asked again, and what reads the pass counts it apart (summary:
ungraded_final). A "transient" failure does not use up a try: the record stays open, and a rerun of the same command
asks it again. Within a try, a rate limit or a server error gets one resend after a wait (the Retry-After seconds
of a 429 between 1 and 60, else 10): such an answer says that the service was busy at that moment, not that the
call cannot work, and without the wait a short burst would fail every call in flight. It is one resend, never more,
and both sends are rows. No hidden resend: the provider SDK's client and inspect_ai both run with max_retries 0.
A rerun skips every record that has a grade or is final without one. It stops when a row of the file was not
written by this pass: every row records its grader, its model and the hash of its system prompt, and each must be
the pass's (the rows file of another pass with the same inputs would otherwise count as this pass's grades).

Order. The records still to grade are taken in a random order (seed ORDER_SEED over the ids), so a pass that stops
early has covered its policies and positions evenly.

Stopping. A "request" failure ends the run at once. So does a share of failed tries above MAX_FAILED_SHARE (2%)
once MIN_CALLS_FOR_SHARE (500) tries were made in the run, and the case that the run's first FIRST_CALLS (20)
tries all failed (an outage, or a request that no record can pass).

One writer. A run holds an exclusive lock on <out>.lock from before it reads the pass's rows until it ends; a
second run on the same output file stops at once. A file that holds two grades for one id, or more tries than a
record has, is refused (it was written without the lock).

Money. max_usd caps the pass: the cost of all rows of the output file, earlier runs' included. Before a call is
sent its worst case is reserved (Client.worst_usd); it waits while the cost so far plus the open reservations
leave no room for it, and when nothing is in flight and it still does not fit, the cap is reached and the run stops
(calls in flight finish). A reply is charged the cost of its usage block (prices.usage_usd; its worst case when
the reply has no usage). A request that raised is charged nothing when the API answered with an HTTP error status
(nothing was generated), else its worst case, because its usage is unknown.
A call cancelled in flight (the run is interrupted, or a sibling call crashed) is charged its worst case too, and
stays charged: about 0.34 USD for a GPT-6.1 Sol call, against a real cost near 0.002 to 0.009. That is the
conservative choice, since the call may have run to its end; an interrupted pass with 50 Sol calls in flight
therefore takes about 17 USD from its cap and from its setting's ledger without spending it.
A pass may also be given the ledger of its setting (ledger.py, --ledger): then every call is reserved against the
ledger's limit as well, which all passes of the setting share, and the run stops when either is reached. A run that
is killed outright leaves the reservations of its calls in flight on the ledger, with no row; the pass's next run
keeps them charged there as "stale" and counts them in max_usd too (the summary's ledger.pass_stale_usd), so a
restarted pass cannot spend its cap again on top of them. Without a ledger nothing records such calls. A pass
keeps to the ledger it joined: <out>.ledger.json records the ledger's path from the first run that names one, and a
later run that names none or another stops. A pass whose rows cost less than its
ledger has settled for it stops too (ledger.py). max_usd and a ledger's limit are finite numbers, 0 or more.

The same id must mean the same input: a rerun stops when an id's user message differs from a stored row's (any
of its attempts), or when the pass's grader settings, system prompt or parser differ from <out>.meta.json. A run
that is refused changes no file: a new pass's meta file is written only once every check has passed, and the meta
file of an existing pass is never rewritten. What the policy names of a pass stand for (their subject model and
weights, where the caller gives them: check_meta) is in the meta file from the pass's first run; what a later run
adds is in <out>.policies.json, written whole after every check has passed (policies() reads both). Every
stored row must be one this pass could have written: its grader, model and system prompt, and what its request
records of the grader's settings (Client.request_settings), must be the pass's, and where the caller says which
records the pass's inputs hold (asked), the row must be of one of them. A parser whose rules changed
after passes were written with it carries a revision (parse.py), which is part of what must agree: rows read by two
versions of a parser never share a file.

Keys come from the environment (`# ensure API keys are exported in the environment` in the command that runs a pass):
OPENROUTER_API_KEY, OPENAI_API_KEY, TINKER_API_KEY. They are never written; an error text is recorded with the
keys' values taken out.
"""

from __future__ import annotations

import asyncio
import datetime
import fcntl
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from paper_audit.rl.api_judge import (
    RETRY_WAIT_MAX_S,
    RETRY_WAIT_MIN_S,
    RETRY_WAIT_S,
    cause,
    charged_for_error,
    error_text,
    http_status,
)
from paper_audit.rl.calls import JUDGE_MAX_TOKENS, JUDGE_SAMPLING, judge_sampling
from paper_audit.rl.tinker_timeout import retryable
from readouts.grade import prices
from readouts.grade.ledger import usd
from readouts.tasks import DEEPSEEK, GLM

MAX_TOKENS = 32768  # output tokens of every grader call, reasoning included
TIMEOUT_S = 900.0
MAX_REPLIES = 2
MAX_FAILED_SHARE, MIN_CALLS_FOR_SHARE, FIRST_CALLS = 0.02, 500, 20
ORDER_SEED = 0
REQUEST_STATUSES = (401, 403, 404)  # the key, the account's access, the model id: every call would get them
INPUT_OVERHEAD_TOKENS = 64  # message framing, on top of the request text's bytes
KEY_VARS = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "TINKER_API_KEY")
EXIT_OK, EXIT_UNGRADED, EXIT_CAP, EXIT_ERRORS = 0, 3, 4, 5
# the names of a row's own fields: a task's fields must not use them
ROW_FIELDS = frozenset(
    "id attempt send grader model system_sha256 user written_at status score invalid_reasons parsed reply reasoning "
    "stop_reason think_closed model_returned provider usage input_tokens output_tokens reasoning_tokens usd "
    "usd_source usd_note worst_usd request rendered_prompt seconds error http_status failure resend_after_s "
    "parse_fields parse_error raw_completion provider_stop_reason".split())
_sleep = asyncio.sleep  # the wait before a resend (tests replace it)


@dataclass(frozen=True)
class Grader:
    """A grader model with its settings. model: an inspect_ai model string, or tinker/<Tinker model id>. config:
    inspect_ai GenerateConfig fields. args: arguments of the inspect_ai provider (for a Tinker model: renderer)."""
    name: str
    model: str
    config: dict
    args: dict = field(default_factory=dict)
    concurrency: int = 64


GRADERS = {g.name: g for g in [
    # Adam's judge.JUDGES["deepseek-flash"]: thinking on, temperature 1.0, top_p 0.95, no provider pinned; his
    # limit of 8,000 output tokens is raised to MAX_TOKENS. usage.include asks OpenRouter for the call's cost.
    # provider.max_price keeps OpenRouter to hosts at or below the prices a call is reserved at (prices.py).
    Grader("deepseek-flash", "openrouter/deepseek/deepseek-v4.1-flash-1017",
           dict(temperature=1.0, top_p=0.95, max_tokens=MAX_TOKENS, extra_body=dict(usage=dict(include=True))),
           args=dict(reasoning_enabled=True, provider=dict(
               max_price=prices.MAX_PRICE["openrouter/deepseek/deepseek-v4.1-flash-1017"])), concurrency=128),
    # OpenAI reasoning models take no sampling settings; the reasoning summary is asked for
    Grader("sol-low", "openai/gpt-6.1-sol",
           dict(reasoning_effort="low", reasoning_summary="auto", max_tokens=MAX_TOKENS), concurrency=50),
    # the Canada run's judge (canada_rl/graders.py "gpt-6.1-terra:low")
    Grader("terra-low", "openai/gpt-6.1-terra",
           dict(reasoning_effort="low", reasoning_summary="auto", max_tokens=MAX_TOKENS)),
    # the PaperAudit trainer's Tinker judge: the base model, the low-effort renderer, the judge's sampling
    Grader("qwen-low-tinker", "tinker/Qwen/Qwen3.8-27B", dict(JUDGE_SAMPLING, max_tokens=JUDGE_MAX_TOKENS),
           args=dict(renderer="qwen3_8_low_reasoning"), concurrency=32),
    # the DeepSeek runs' Tinker judge: DeepSeek V4.1 Flash, its low-effort renderer, and the trainer's sampling for
    # that judge model (temperature 1.0, top_p 1.0, no top_k: Tinker's default)
    Grader("deepseek-low-tinker", f"tinker/{DEEPSEEK}", dict(judge_sampling(DEEPSEEK), max_tokens=JUDGE_MAX_TOKENS),
           args=dict(renderer="deepseekv4_1_low_reasoning"), concurrency=32),
    # the GLM-5.3-Flash runs' Tinker judge: the base model, its high-effort renderer, and the trainer's sampling
    # for that judge model (temperature 1.0, top_p 0.95, no top_k: Tinker's default)
    Grader("glm53flash-high-tinker", f"tinker/{GLM}", dict(judge_sampling(GLM), max_tokens=JUDGE_MAX_TOKENS),
           args=dict(renderer="glm5_3_high_reasoning"), concurrency=32),
]}


@dataclass(frozen=True)
class Task:
    id: str
    user: str
    meta: dict = field(default_factory=dict)  # fields copied into the task's rows


@dataclass(frozen=True)
class Parsed:
    """What a parser returns that reads more than one value from a reply: value (the grade; None when the reply
    holds none), fields (the further values it read, by name) and error (why there is no value)."""
    value: Any
    fields: dict = field(default_factory=dict)
    error: str | None = None


@dataclass
class Reply:
    answer: str
    reasoning: str | None
    stop_reason: str
    think_closed: bool | None  # a Tinker reply: whether its reasoning closed; None for an API model
    model_returned: str
    provider: str | None  # OpenRouter: the provider that answered
    usage: dict
    usd: float | None  # None: the reply has no usage block
    usd_source: str
    request: dict  # the raw request without its messages
    rendered_prompt: str | None  # a Tinker call: the prompt as the model saw it
    seconds: float
    # a Tinker reply: the completion as the model wrote it (answer and reasoning are its two parts without the
    # white space around them and without the tag between them), and Tinker's own stop reason ("stop" or
    # "length"; stop_reason is inspect_ai's name for it). None for an API model
    raw_completion: str | None = None
    provider_stop_reason: str | None = None


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def text_field(s: str | None) -> dict:
    """{text, sha256, length} of a text (all null when there is none)."""
    return dict(text=s, sha256=None if s is None else sha256(s), length=None if s is None else len(s))


def redact(text: str, env=os.environ) -> str:
    for var in KEY_VARS:
        if env.get(var):
            text = text.replace(env[var], "<redacted>")
    return text


def _resolved(value: Any, attachments: dict) -> Any:
    """value with every "attachment://<hash>" string replaced by the text inspect_ai stored under that hash."""
    if isinstance(value, str) and value.startswith("attachment://"):
        return attachments.get(value.removeprefix("attachment://"), value)
    if isinstance(value, dict):
        return {k: _resolved(v, attachments) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolved(v, attachments) for v in value]
    return value


def in_body_code(e: BaseException) -> int | None:
    """The code of an error that OpenRouter reported inside a 200 response (inspect_ai raises it as an error with
    the response's error object), else None."""
    body = getattr(cause(e), "response", None)
    code = body.get("code") if isinstance(body, dict) else None
    return code if isinstance(code, int) else None


def failure_kind(e: BaseException) -> str:
    """What a request that raised says (module docstring): "request" (HTTP 401, 403, 404), "transient" (a rate
    limit, a server error, a timeout or a lost connection, also when OpenRouter reports the rate limit or server
    error inside a 200 response) or "record" (everything else: another HTTP 4xx, another error inside a 200
    response, a reply that cannot be read)."""
    import openai
    status, c = http_status(e), cause(e)
    if status is not None:
        if status in REQUEST_STATUSES:
            return "request"
        return "transient" if status in (408, 429) or status >= 500 else "record"
    if isinstance(c, (TimeoutError, openai.APIConnectionError)):  # APITimeoutError is an APIConnectionError
        return "transient"
    code = in_body_code(e)
    busy = getattr(c, "code", None) in ("rate_limit_exceeded", "server_error")
    return "transient" if busy or (code is not None and (code in (408, 429) or code >= 500)) else "record"


def resend_wait_s(e: BaseException) -> float | None:
    """How long to wait before the one resend of a call: after a rate limit (the Retry-After seconds of an HTTP
    429 when it gives them, between RETRY_WAIT_MIN_S and RETRY_WAIT_MAX_S) or a server error RETRY_WAIT_S; None for
    any other failure (no resend)."""
    status, c, code = http_status(e), cause(e), in_body_code(e)
    name = getattr(c, "code", None)
    if not (429 in (status, code) or name in ("rate_limit_exceeded", "server_error")
            or (status or 0) >= 500 or (code or 0) >= 500):
        return None
    if status == 429:
        try:
            return min(max(float(c.response.headers.get("retry-after")), RETRY_WAIT_MIN_S), RETRY_WAIT_MAX_S)
        except (TypeError, ValueError):  # no header, or a date: the default wait
            pass
    return RETRY_WAIT_S


def request_settings(model: str, config: dict, args: dict) -> dict:
    """What the request of every call of a grader records of the grader's settings (a row's "request": the
    provider's request without its messages), under the names the request has them; model, config and args as a
    pass's meta file keeps them. A stored row whose request differs in one of them was made under other settings.
    OpenAI's Responses API: the model, the token limit and the reasoning settings. OpenRouter: the model, the
    sampling settings and the request's extra body (the usage flag, the reasoning switch, the provider's price
    ceiling). Tinker: the model, the renderer and the sampling settings. A request does not record the retry
    counts (sdk_max_retries, inspect_max_retries: they are the client's own) or the parser, so a row cannot be
    compared on them."""
    api, _, name = model.partition("/")
    if api + "/" == prices.TINKER:
        return dict(config, model=name, renderer=args["renderer"])
    if api == "openai":
        reasoning = {k.removeprefix("reasoning_"): v for k, v in config.items() if k.startswith("reasoning_")}
        return dict(model=name, max_output_tokens=config["max_tokens"], reasoning=reasoning)
    if api == "openrouter":
        extra = dict(config["extra_body"], reasoning=dict(enabled=args["reasoning_enabled"]),
                     **({"provider": args["provider"]} if "provider" in args else {}))
        return dict({k: v for k, v in config.items() if k != "extra_body"}, model=name, extra_body=extra)
    raise ValueError(f"no rule for what a request of {model} records")


def foreign_rows(rows: list[dict], base: dict, sent: dict) -> list[tuple]:
    """The rows that another pass wrote: (line, row, field, the row's value, the pass's) for every field of base
    (grader, model, system_sha256) that a row has otherwise, and for every setting of sent (request_settings) that
    the row's request has otherwise. A row of a call that got no reply has no request."""
    out = [(n, r, k, r.get(k), v) for n, r in enumerate(rows, 1) for k, v in base.items() if r.get(k) != v]
    out += [(n, r, f"request.{k}", r["request"].get(k), v) for n, r in enumerate(rows, 1) if r.get("request")
            for k, v in sent.items() if r["request"].get(k) != v]
    return sorted(out, key=lambda x: x[0])


class Client:
    """One grader's model object. http_client: for tests, an HTTP client of the openai package's kind in place of
    the network; tinker_model: for tests, a tinker_model.TinkerChat in place of the one connect() makes."""

    def __init__(self, grader: Grader, *, concurrency: int | None = None, timeout_s: float = TIMEOUT_S,
                 http_client: Any = None, tinker_model: Any = None):
        prices.check(grader.model)
        self.grader, self.timeout_s = grader, timeout_s
        self.concurrency = concurrency or grader.concurrency
        self.tinker = grader.model.startswith(prices.TINKER)
        self._http_client, self._tinker_model, self._model = http_client, tinker_model, None

    def settings(self) -> dict:
        """What identifies the grader in a pass's meta file."""
        return dict(grader=self.grader.name, model=self.grader.model, config=self.grader.config,
                    args=self.grader.args, sdk_max_retries=0, inspect_max_retries=0)

    def request_settings(self) -> dict:
        """request_settings() for this client's calls (a stand-in Tinker model names its own renderer)."""
        args = self.grader.args
        if self._tinker_model is not None:
            args = dict(args, renderer=self._tinker_model.renderer_name)
        return request_settings(self.grader.model, self.grader.config, args)

    def _get_model(self):
        if self._model is None:
            from inspect_ai.model import GenerateConfig, Model, get_model
            g = self.grader
            config = GenerateConfig(max_retries=0, max_connections=self.concurrency, **g.config)
            if self.tinker:
                from readouts.grade import tinker_model
                api = self._tinker_model or tinker_model.connect(g.model.removeprefix(prices.TINKER),
                                                                 g.args["renderer"])
                self._model = Model(api, config)
            else:
                args = dict(g.args, max_retries=0)  # a model argument goes to the provider SDK's client
                if self._http_client is not None:
                    args["http_client"] = self._http_client
                # memoize False: this client's own model object, not one inspect_ai kept from an earlier call
                self._model = get_model(g.model, config=config, memoize=False, **args)
        return self._model

    def worst_usd(self, system: str | None, user: str) -> float:
        """An upper bound of one call's cost. A Tinker model: the rendered prompt's tokens. An API model: every
        byte of the request text counted as an input token."""
        if self.tinker:
            messages = ([dict(role="system", content=system)] if system is not None else []) + [
                dict(role="user", content=user)]
            n_in = self._get_model().api.prompt(messages).length
        else:
            n_in = len((system or "").encode("utf-8")) + len(user.encode("utf-8")) + INPUT_OVERHEAD_TOKENS
        return prices.worst_usd(self.grader.model, input_tokens=n_in, max_tokens=self.grader.config["max_tokens"])

    async def call(self, system: str | None, user: str) -> Reply:
        """One request, no resend. Raises what the request raises, and TimeoutError after timeout_s."""
        from inspect_ai.event import ModelEvent
        from inspect_ai.log._transcript import Transcript, init_transcript, transcript
        from inspect_ai.model import ChatMessageSystem, ChatMessageUser
        model = self._get_model()
        init_transcript(Transcript())  # this call's own transcript: its one model event holds the raw request
        messages = ([ChatMessageSystem(content=system)] if system is not None else []) + [
            ChatMessageUser(content=user)]
        t0 = time.monotonic()
        async with asyncio.timeout(self.timeout_s):
            output = await model.generate(messages)
        seconds = round(time.monotonic() - t0, 1)
        (event,) = [e for e in transcript().events if isinstance(e, ModelEvent)]
        content = output.message.content
        blocks = [c.model_dump() for c in content if c.type == "reasoning"] if isinstance(content, list) else []
        # OpenAI returns the reasoning itself encrypted ("redacted") or empty, with a readable summary beside it
        readable = [(b["summary"] if b["redacted"] else b["reasoning"] or b["summary"]) or "" for b in blocks]
        # the event holds long texts as references into the transcript's attachments: the row gets the texts
        store = transcript().attachments
        raw, request = _resolved(event.call.response or {}, store), _resolved(dict(event.call.request), store)
        usage = raw.get("usage") or {}
        usd, source = prices.usage_usd(self.grader.model, usage)
        return Reply(
            answer=output.completion, reasoning="\n\n".join(t.strip() for t in readable if t.strip()) or None,
            stop_reason=output.stop_reason, think_closed=raw.get("think_closed") if self.tinker else None,
            model_returned=output.model, provider=raw.get("provider"), usage=usage, usd=usd, usd_source=source,
            request={k: v for k, v in request.items() if k not in ("messages", "input", "rendered_prompt")},
            rendered_prompt=request.get("rendered_prompt"), seconds=seconds,
            raw_completion=raw.get("raw_completion") if self.tinker else None,
            provider_stop_reason=raw.get("stop_reason") if self.tinker else None)

    def failure(self, e: BaseException, worst: float) -> dict:
        """The row fields of a request that raised: its error text, HTTP status, kind (failure_kind) and what it is
        charged; and wait_s, the wait before the one resend, or None when it gets none (resend_wait_s)."""
        if self.tinker:  # the usage of a failed Tinker request is unknown
            status = getattr(e, "status_code", None)
            kind = ("request" if status in REQUEST_STATUSES else
                    "transient" if isinstance(e, TimeoutError) or retryable(e) else "record")
            wait = RETRY_WAIT_S if status is not None and (status == 429 or status >= 500) else None
            return dict(error=redact(f"{type(e).__name__}: {e}")[:2000], http_status=status, failure=kind,
                        usd=worst, usd_note="a Tinker request that raised: charged its worst case", wait_s=wait)
        usd, note = charged_for_error(e, worst)
        return dict(error=redact(error_text(e)), http_status=http_status(e), failure=failure_kind(e), usd=usd,
                    usd_note=note, wait_s=resend_wait_s(e))


class Budget:
    """The cap of a pass: spent (the cost of the rows so far, and what the ledger holds as stale for the pass) plus
    the open reservations never pass cap. With a ledger (ledger.Ledger, opened for this pass), every reservation is
    also made in the ledger, under its limit."""

    def __init__(self, cap: float, spent: float = 0.0, ledger: Any = None):
        self.cap, self.spent, self.reserved, self.open, self.ledger = cap, spent, 0.0, 0, ledger
        self._cond = asyncio.Condition()

    async def reserve(self, usd: float) -> str | None:
        """Reserve usd for a call: None when it is reserved. Waits while this pass's calls in flight may free room
        for it; when nothing is in flight and it still does not fit, returns what is reached: "cap" (the pass's) or
        "ledger" (the setting's limit)."""
        async with self._cond:
            while True:
                full = ("cap" if self.spent + self.reserved + usd > self.cap else
                        "ledger" if self.ledger is not None and not self.ledger.reserve(usd) else None)
                if full is None:
                    self.reserved += usd
                    self.open += 1
                    return None
                if self.open == 0:
                    return full
                await self._cond.wait()

    def close(self, reserved: float, usd: float) -> None:
        """Replace a reservation by the call's cost."""
        self.open -= 1
        self.reserved = self.reserved - reserved if self.open else 0.0
        self.spent += usd
        if self.ledger is not None:
            self.ledger.settle(reserved, usd, last=self.open == 0)

    async def settle(self, reserved: float, usd: float) -> None:
        """close(), and wake the calls that wait for room."""
        async with self._cond:
            self.close(reserved, usd)
            self._cond.notify_all()


def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def uses_a_try(row: dict) -> bool:
    """Whether a row is a try of its record that did not give a grade: a reply that does not count, or a failure
    of the record."""
    return row["status"] == "invalid" or (row["status"] == "error" and row.get("failure") == "record")


def conflicts(rows: list[dict]) -> list[str]:
    """The ids with more than a pass can hold: two grades, more tries than a record has, or a grade beside a
    used-up record. Such a file was written by two runs at once."""
    ok = Counter(r["id"] for r in rows if r["status"] == "ok")
    tries = Counter(r["id"] for r in rows if uses_a_try(r))
    return sorted(i for i in set(ok) | set(tries)
                  if ok[i] > 1 or tries[i] > MAX_REPLIES or (ok[i] and tries[i] >= MAX_REPLIES))


def read_pass(path: Path) -> list[dict]:
    """The rows of a pass's output file; stops when the file holds conflicting rows for an id."""
    rows = read_rows(path)
    bad = conflicts(rows)
    if bad:
        raise SystemExit(f"{path}: {len(bad)} ids have two grades or more tries than a record has, e.g. {bad[:3]}: "
                         "the file was written by two runs at once and cannot be used as it is")
    return rows


def grades(path: Path) -> dict[str, dict]:
    """id -> its "ok" row."""
    return {r["id"]: r for r in read_pass(path) if r["status"] == "ok"}


def final(rows: list[dict]) -> set[str]:
    """The ids that will not be asked again: graded, or all tries used up."""
    tries = Counter(r["id"] for r in rows if uses_a_try(r))
    return {r["id"] for r in rows if r["status"] == "ok"} | {i for i, n in tries.items() if n >= MAX_REPLIES}


def summary(rows: list[dict], ids: list[str] | None = None) -> dict:
    """Counts over a pass's rows (those of ids, when given): records, records with a grade (graded), without one
    (ungraded), of those the ones that are final (ungraded_final: all tries used up) and how many of these had a
    failure among their tries (ungraded_final_with_error); the score distribution; rows by status; error rows by
    kind (failures); the reasons of invalid replies; replies with reasoning; cost."""
    if ids is not None:
        keep = set(ids)
        rows = [r for r in rows if r["id"] in keep]
    ok = {r["id"]: r for r in rows if r["status"] == "ok"}
    answered = [r for r in rows if r["status"] in ("ok", "invalid")]
    n = len(ids) if ids is not None else len({r["id"] for r in rows})
    used_up = final(rows) - set(ok)
    usd = sum(r["usd"] for r in rows)
    return dict(
        records=n, graded=len(ok), ungraded=n - len(ok), ungraded_final=len(used_up),
        ungraded_final_with_error=len({r["id"] for r in rows if r["status"] == "error" and r["id"] in used_up}),
        scores={str(k): v for k, v in sorted(Counter(r["score"] for r in ok.values()).items(),
                                             key=lambda kv: str(kv[0]).zfill(3))},
        rows=dict(Counter(r["status"] for r in rows)),
        failures=dict(Counter(r.get("failure") for r in rows if r["status"] == "error")),
        invalid_reasons=dict(Counter(x for r in rows if r["status"] == "invalid" for x in r["invalid_reasons"])),
        replies=len(answered), replies_with_reasoning=sum(bool((r["reasoning"] or {}).get("text")) for r in answered),
        usd=round(usd, 6), usd_per_call=round(usd / len(rows), 6) if rows else None)


ABOUT = dict(subject_models="model", weights="weights")  # what a pass's records are of, by policy name, in words
POLICIES = ".policies.json"  # <out>.policies.json: what the policy names of a pass stand for, beside its meta file


def _write_whole(path: Path, content: dict) -> None:
    """Writes a JSON file in one step: a reader sees the old file or the new one, never a part."""
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(content, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def policies(out: Path) -> dict[str, dict]:
    """What the policy names of a pass stand for: field (ABOUT: subject_models, weights) -> policy name -> value.
    They are in the pass's meta file when the pass's first run wrote them there (the passes of the code before
    2026-12-01 that recorded them, and every new pass), and in <out>.policies.json for what later runs added. A
    value that the meta file gives stands; the other file fills in a name or a value the meta file does not have."""
    meta_file, more_file = Path(str(out) + ".meta.json"), Path(str(out) + POLICIES)
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    more = json.loads(more_file.read_text()) if more_file.exists() else {}
    known: dict[str, dict] = {}
    for field in ABOUT:
        first, later = meta.get(field) or {}, more.get(field) or {}
        both = {**later, **{p: v for p, v in first.items() if v is not None or p not in later}}
        if both or field in meta or field in more:
            known[field] = both
    return known


def check_meta(out: Path, identity: dict, about: dict | None = None) -> dict | None:
    """Stops unless <out> is a new pass or the pass with this identity, and returns what record_meta is to write
    once every other check of the run has passed (None: nothing). It writes nothing itself, so a run that is
    refused leaves no file changed. A new pass: its meta file, <out>.meta.json. An existing pass: its meta file
    stays as it is, byte for byte (the sha256 of a pass's meta file is recorded where a pass is adopted or marked
    done).
    about: what the pass's records are of, by policy name: each field (ABOUT: subject_models, weights) a dict from
    a policy's name to a value. A pass is run again with further records, so these are no part of the identity; but
    a name stands for one value as long as the pass exists (policies()): a later run whose records give a name
    another value stops, and what a later run adds (a new name, or a value the pass has none for yet: a pass from
    before these were recorded, or records that did not say) goes to <out>.policies.json. A value that is null (the
    records do not say) is not compared."""
    path = Path(str(out) + ".meta.json")
    identity = json.loads(json.dumps(identity))
    about = json.loads(json.dumps(about or {}))
    if not path.exists():
        if Path(out).exists():
            raise SystemExit(f"{out} exists without {path}: it is not a pass's output")
        return dict(file=path, content=dict(identity=identity, created_at=now_iso(), **about))
    old = json.loads(path.read_text())["identity"]
    diff = sorted(k for k in set(old) | set(identity) if old.get(k) != identity.get(k))
    if diff:
        raise SystemExit(f"{out} was written by another pass: {', '.join(diff)} differ from {path}. Give a new "
                         "output file, or the same settings.")
    known, add = policies(out), {}
    for field, now in about.items():
        was = known.get(field) or {}
        for policy, value in now.items():
            if was.get(policy) is not None and value is not None and was[policy] != value:
                raise SystemExit(f"policy {policy}: this pass's earlier records are of the "
                                 f"{ABOUT.get(field, field)} {was[policy]!r} ({path}), and these are of "
                                 f"{value!r}. Give a new output file, or another policy name.")
        new = {p: v for p, v in now.items() if p not in was or (was[p] is None and v is not None)}
        if new or field not in known:
            add[field] = new
    if not add:
        return None
    more_file = Path(str(out) + POLICIES)
    more = json.loads(more_file.read_text()) if more_file.exists() else {}
    return dict(file=more_file, content=dict(
        {**more, **{field: {**(more.get(field) or {}), **new} for field, new in add.items()}},
        written_at=now_iso()))


def record_meta(pending: dict | None) -> None:
    """Writes what check_meta returned: a new pass's meta file, or what a run adds to <out>.policies.json."""
    if pending is not None:
        pending["file"].parent.mkdir(parents=True, exist_ok=True)
        _write_whole(pending["file"], pending["content"])


def check_ledger(out: Path, ledger: Path | None) -> str | None:
    """A pass reserves against one ledger: the one that <out>.ledger.json records (its resolved path), from the
    first run that names one. Stops when a later run names none or another: what that ledger holds for the pass (its
    settled spending and the reservations of a killed run) would not count in the cap. The record is a file of its
    own beside the meta file, which is never rewritten; a pass file copied elsewhere with its meta file (an adopted
    pilot) has no record there and joins the ledger of its new place. Returns the path to record (record_ledger),
    or None when it is recorded or the run names no ledger."""
    path = Path(str(out) + ".ledger.json")
    recorded = json.loads(path.read_text())["ledger"] if path.exists() else None
    given = str(Path(ledger).resolve()) if ledger is not None else None
    if recorded is not None and given != recorded:
        raise SystemExit(f"{out} reserves against the ledger {recorded} ({path.name}); this run names "
                         f"{given or 'none'}. Run the pass with --ledger {recorded}.")
    return given if recorded is None else None


def record_ledger(out: Path, ledger: str) -> None:
    """Writes <out>.ledger.json: the ledger the pass has joined."""
    path = Path(str(out) + ".ledger.json")
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(dict(ledger=ledger, joined_at=now_iso()), indent=1))
    os.replace(tmp, path)


async def run(client: Client, tasks: list[Task], *, system: str | None, parse: Callable[[str], Any], out: Path,
              max_usd: float, identity: dict | None = None, ledger: Path | None = None,
              about: dict | None = None, asked: Iterable[str] | None = None) -> dict:
    """Grade the tasks into out (module docstring). identity: further fields that make the pass what it is (its
    inputs), kept in the meta file with the grader's settings, the system prompt and the parser's name. about:
    what the pass's records are of, by policy name (check_meta, policies). ledger: the
    ledger file of the pass's setting. asked: the ids of all records the pass's inputs hold, of which the tasks are
    all or (with an ids file) a part; every stored row must be of one of them (None: the rows' ids are not compared).
    Returns the summary of the tasks' rows with "stopped" (None, "cap", "ledger"
    or the failure that ended the run), "exit" (the exit status: EXIT_OK every task has a grade, EXIT_UNGRADED some
    have none, EXIT_CAP the cap or the ledger's limit was reached, EXIT_ERRORS) and "usd_run"."""
    out = Path(out)
    if not (math.isfinite(max_usd) and max_usd >= 0):  # a NaN cap would stop nothing
        raise SystemExit(f"max_usd must be a finite number of USD, 0 or more, not {max_usd}")
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{len(ids) - len(set(ids))} task ids occur more than once")
    taken = sorted({k for t in tasks for k in t.meta} & ROW_FIELDS)
    if taken:
        raise SystemExit(f"the records' fields {taken} have the names of a row's own fields: rename them")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(str(out) + ".lock", "a") as lock:
        # the lock comes first: what follows reads the pass's rows and the ledger, which another run must not
        # change in between
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"{out} is being written by another process") from None
        revision = getattr(parse, "revision", None)  # a parser whose rules changed (parse.py): another pass
        # what the run is to write about the pass (a new pass's meta file, or policy names a later run adds): it is
        # written below, after every check, so that a run that is refused changes no file
        pending = check_meta(out, dict(client.settings(), system=text_field(system), parser=parse.__name__,
                                       **({} if revision is None else dict(parser_revision=revision)),
                                       **(identity or {})), about)
        joins = check_ledger(out, ledger)
        rows = read_pass(out)
        # Every stored row must be one this pass could have written. What a row records of the pass: its grader,
        # model and system prompt, and in its request (a row of a call that got a reply has one) the grader's
        # settings. A row that differs in one of them was written by another pass (a rows file put under this
        # pass's name), whatever its input was.
        base = dict(grader=client.grader.name, model=client.grader.model, system_sha256=text_field(system)["sha256"])
        foreign = foreign_rows(rows, base, client.request_settings())
        if foreign:
            n, r, k, has, mine = foreign[0]
            raise SystemExit(f"{out}: {len({x[0] for x in foreign})} of its {len(rows)} rows are not rows of this "
                             f"pass, the first of them the row of {r['id']} (line {n}): its {k} is {has!r}, "
                             f"this pass's is {mine!r}. The file was written by another pass")
        if asked is not None:  # and of a record that the pass's inputs hold
            asked = set(asked)
            if not asked >= set(ids):
                raise SystemExit(f"{len(set(ids) - asked)} of the tasks are not among the records the pass is asked "
                                 f"for")
            others = [(n, r) for n, r in enumerate(rows, 1) if r["id"] not in asked]
            if others:
                raise SystemExit(f"{out}: {len(others)} of its {len(rows)} rows are of records this pass is not "
                                 f"asked for, the first of them the row of {others[0][1]['id']} (line "
                                 f"{others[0][0]}): its inputs hold {len(asked)} records and not these. The file was "
                                 f"written by a pass over other inputs")
        mine = {t.id: sha256(t.user) for t in tasks}  # every stored attempt of a record, not only its last
        changed = sorted({r["id"] for r in rows if r["id"] in mine and r["user"]["sha256"] != mine[r["id"]]})
        if changed:
            raise SystemExit(f"{out}: the input of {len(changed)} records differs from their stored rows, e.g. "
                             f"{changed[:3]}")
        done = final(rows)
        tries = Counter(r["id"] for r in rows if uses_a_try(r))
        todo = sorted((t for t in tasks if t.id not in done), key=lambda t: t.id)
        random.Random(ORDER_SEED).shuffle(todo)
        spent_before = sum(r["usd"] for r in rows)
        shared, stale = None, 0.0
        if ledger is not None:
            from readouts.grade.ledger import Ledger
            shared = Ledger(ledger, str(out.resolve()))
            # the reservations of calls that were out when an earlier run of this pass was killed: they have no
            # row, and may have been paid for, so the cap counts them with the rows
            stale = shared.open_pass(spent_before, (rows[-1]["usd"], rows[-1].get("worst_usd") or 0.0) if rows
                                     else None)
            if joins is not None:
                record_ledger(out, joins)
        record_meta(pending)  # every check has passed
        budget = Budget(max_usd, spent_before + stale, shared)
        stopped: list[str] = []
        n = Counter()  # this run's rows by status, and its tries ("tries") and failed tries ("failed")

        with open(out, "a", encoding="utf-8") as f:
            def write(task: Task, attempt: int, send: int, fields: dict) -> None:
                row = dict(id=task.id, attempt=attempt, send=send, **task.meta, **base, user=text_field(task.user),
                           **fields, written_at=now_iso())
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                n[row["status"]] += 1

            def failed_try() -> None:
                n["tries"] += 1
                n["failed"] += 1
                if stopped:
                    return
                if n["tries"] >= MIN_CALLS_FOR_SHARE and n["failed"] > MAX_FAILED_SHARE * n["tries"]:
                    stopped.append(f"{n['failed']} of {n['tries']} tries failed")
                elif n["failed"] == n["tries"] == FIRST_CALLS:
                    stopped.append(f"the first {FIRST_CALLS} tries all failed")

            async def one_try(task: Task, attempt: int) -> bool:
                """One try of a record: a call, and one resend after a rate limit or a server error. True when
                the record gets another try."""
                for send in (0, 1):
                    worst = client.worst_usd(system, task.user)
                    if stopped:
                        return False
                    full = await budget.reserve(worst)
                    if full is not None:
                        if not stopped:
                            stopped.append(full)
                        return False
                    if stopped:  # the run ended while this call waited for room under the cap
                        await budget.settle(worst, 0.0)
                        return False
                    try:
                        reply = await client.call(system, task.user)
                    except Exception as e:
                        fail = client.failure(e, worst)
                        wait = fail.pop("wait_s")
                        if send == 1:
                            wait = None  # the resend gets no resend of its own
                        write(task, attempt, send, dict(status="error", score=None, **fail, resend_after_s=wait,
                                                        worst_usd=worst))
                        await budget.settle(worst, fail["usd"])
                        if fail["failure"] == "request":
                            if not stopped:
                                stopped.append(f"the request is refused as such: {fail['error']}")
                            return False
                        if wait is not None and not stopped:
                            # a rate limit or a server error: the service was busy, which says nothing about this
                            # call. One wait and one resend; a second such answer is the try's failure.
                            await _sleep(wait)
                            continue
                        failed_try()
                        # a failure of the record gets the record's next try; a transient one waits for a rerun
                        return fail["failure"] == "record"
                    except BaseException as e:  # the run is being stopped while the request is out
                        write(task, attempt, send, dict(
                            status="cancelled", score=None, error=type(e).__name__, usd=worst,
                            usd_note="cancelled while the request was out: charged its worst case", worst_usd=worst))
                        budget.close(worst, worst)
                        raise
                    reasons = []
                    if reply.stop_reason != "stop":
                        reasons.append("cut_off" if reply.stop_reason in ("max_tokens", "model_length")
                                       else "stop_reason")
                    if reply.think_closed is False:
                        reasons.append("think_not_closed")
                    read = parse(reply.answer)
                    more = (dict(parse_fields=read.fields, parse_error=read.error) if isinstance(read, Parsed)
                            else {})
                    score = read.value if isinstance(read, Parsed) else read
                    if score is None:
                        reasons.append("parse")
                    usd = worst if reply.usd is None else reply.usd
                    chat = "prompt_tokens" in reply.usage
                    details = reply.usage.get("completion_tokens_details" if chat else "output_tokens_details") or {}
                    write(task, attempt, send, dict(
                        status="invalid" if reasons else "ok", invalid_reasons=reasons,
                        score=None if reasons else score, parsed=score, **more, reply=text_field(reply.answer),
                        reasoning=text_field(reply.reasoning), raw_completion=text_field(reply.raw_completion),
                        stop_reason=reply.stop_reason, provider_stop_reason=reply.provider_stop_reason,
                        think_closed=reply.think_closed, model_returned=reply.model_returned,
                        provider=reply.provider, usage=reply.usage,
                        input_tokens=reply.usage.get("prompt_tokens" if chat else "input_tokens"),
                        output_tokens=reply.usage.get("completion_tokens" if chat else "output_tokens"),
                        reasoning_tokens=details.get("reasoning_tokens"), usd=usd, usd_source=reply.usd_source,
                        worst_usd=worst, request=reply.request, rendered_prompt=text_field(reply.rendered_prompt),
                        seconds=reply.seconds))
                    await budget.settle(worst, usd)
                    n["tries"] += 1
                    return bool(reasons)  # a reply that does not count: the record's next try
                return False

            queue = iter(todo)

            async def worker() -> None:
                for task in queue:
                    for attempt in range(tries[task.id], MAX_REPLIES):
                        if stopped or not await one_try(task, attempt):
                            break
                    if stopped:
                        return

            async with asyncio.TaskGroup() as tg:
                for _ in range(min(client.concurrency, len(todo))):
                    tg.create_task(worker())

        s = summary(rows, ids)
        reason = stopped[0] if stopped else None
        code = (EXIT_CAP if reason in ("cap", "ledger") else EXIT_ERRORS if reason else
                EXIT_UNGRADED if s["ungraded"] else EXIT_OK)
        result = dict(s, out=str(out), calls_run=sum(v for k, v in n.items() if k not in ("tries", "failed")),
                      usd_run=round(sum(r["usd"] for r in rows) - spent_before, 6), stopped=reason, exit=code)
        if shared is not None:
            from readouts.grade.ledger import total
            state = shared.read()
            result["ledger"] = dict(file=str(ledger), limit_usd=state["limit_usd"],
                                    total_usd=round(total(state), 6),
                                    **(dict(pass_stale_usd=stale) if stale else {}))  # counted in the pass's cap
        return result


def add_arguments(ap) -> None:
    """The arguments every pass takes."""
    ap.add_argument("--out", type=Path, required=True, help="the pass's output JSONL (a rerun appends to it)")
    ap.add_argument("--max-usd", type=usd, required=True, help="the cap on the cost of all rows of --out (a finite "
                    "number, 0 or more)")
    ap.add_argument("--ledger", type=Path, help="the ledger file of the pass's setting (readouts/grade/ledger.py): "
                    "its limit holds for all passes that name it")
    ap.add_argument("--concurrency", type=int, help="calls in flight (default: the grader's)")
    ap.add_argument("--timeout-s", type=float, default=TIMEOUT_S)


def run_pass(a, grader: str, tasks: list[Task], *, system: str | None, parse: Callable[[str], Any], identity: dict,
             report: dict, about: dict | None = None, http_client: Any = None, tinker_model: Any = None,
             asked: Iterable[str] | None = None) -> int:
    """Run a pass from a command's arguments, print its summary (with report, the command's own counts) as JSON
    and return the exit status. about: what the pass's records are of, by policy name (check_meta). asked: run()'s."""
    client = Client(GRADERS[grader], concurrency=a.concurrency, timeout_s=a.timeout_s, http_client=http_client,
                    tinker_model=tinker_model)
    result = asyncio.run(run(client, tasks, system=system, parse=parse, out=a.out, max_usd=a.max_usd,
                             identity=identity, ledger=a.ledger, about=about, asked=asked))
    print(json.dumps(dict(report, **result), indent=1))
    return result["exit"]
