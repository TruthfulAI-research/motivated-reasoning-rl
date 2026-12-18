"""Copied from iclr_review/rl/tinker_timeout.py (branch claude/iclr-review-qwen38, commit 51f3a86), which is a copy of
motivated_reasoning/canada_rl/tinker_timeout.py (commit 8ca1209); the package name in imports differs, and the part
on billing errors (at the end of this text) is new here.

A per-request timeout for Tinker calls (sampling, logprobs), with one resend, and our own retry of transient
failures in place of the Tinker SDK's.

Tinker requests occasionally stall for many minutes. call_with_timeout() cancels a request that takes longer than
`timeout` seconds and sends it once more; a second timeout raises SamplingTimeout. Before the second request is sent,
and after each cancelled one, `on_timeout(attempt, seconds)` runs: callers record the cancelled attempt, charge it its
worst case (its usage is unknown) and, for attempt 0, reserve the resend (which may raise spend.BudgetExceeded and
stop the call).

SDK retries. The SDK's sampling client retries a whole failed sample or logprob request on its own (a new request
after a connection error, a timeout or a retryable HTTP status), after billable work may have been done and before
anything could be reserved for it. Every sampling client of this package is made with NO_SDK_RETRIES (its
RetryConfig with enable_retry_logic=False), and call_with_timeout retries such failures itself: with `on_error`
given, a request that fails with a retryable error (retryable(): the SDK's own rule, plus the request's own
TimeoutError) gets `on_error(attempt, seconds, error)` (callers record it, charge it its worst case and, for attempt
0, reserve the resend) and is sent once more; a second failure raises SamplingFailed (a SamplingTimeout). Without
`on_error`, and for any other error, the error propagates unchanged. (With the SDK's retry logic off, the SDK makes
one call per request; the only same-id re-submission left is the server-requested backoff loop, which the server
treats as one request.)

Billing errors. When Tinker answers a request with HTTP 402 (the account's billing status blocks it), the SDK does
not raise: with its retry logic off too, its sampling loop, its polling of a result and its retry helper keep the
call waiting and ask again, for up to holder._client_config.billing_exception_max_pause_duration_sec seconds (one
hour unless the server says otherwise; tinker 0.39.2 lib/internal_client_holder.py _should_pause_on_billing). Our
code would see only its own timeouts, charge attempts that never ran and write "no response" for prompts that were
never asked. surface_billing_errors(service) sets that limit to 0 on the service's holder, which every training
and sampling client made from the service shares: the first 402 of an incident is still answered by one short
wait, the second is raised (tinker.BillingError). Nobody can cure a billing block but the account's owner, so it
stops a run as a whole: Caller.sample (calls.py) settles the call with a note that starts with BILLING_REFUSED and
names the request the 402 answered (a reconcile may set such a call to 0 once it is known that it never ran),
settles the calls it cancels in flight with BILLING_CANCELLED (their outcome is not known), and raises
BillingStop; train.py and evaluate.py end with their status for it (EXIT_BILLING) and are not relaunched.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
import tinker
from tinker.lib.retry_handler import RetryConfig, is_retryable_status_code
from tinker.lib.retryable_exception import RetryableException

T = TypeVar("T")
TRAINING_TIMEOUT_S = 180.0  # training and screening requests
EVAL_TIMEOUT_S = 900.0  # eval requests (up to 32,768 tokens)
NO_SDK_RETRIES = RetryConfig(enable_retry_logic=False)  # every sampling client: retries go through call_with_timeout
# How a ledger note starts for a call that ended with Tinker's HTTP 402: the call's own request was refused, or the
# call was cancelled in flight because another call's was
BILLING_REFUSED = "billing 402: refused"
BILLING_CANCELLED = "billing 402: cancelled in flight"


class SamplingTimeout(RuntimeError):
    """A Tinker request timed out twice (or, as SamplingFailed, failed twice). Caller.sample (calls.py) adds what
    the two attempts were charged: attempts (their records) and failed_usd."""
    attempts: tuple | list = ()
    failed_usd: float = 0.0


class SamplingFailed(SamplingTimeout):
    """A Tinker request failed twice with a retryable error."""


class BillingStop(RuntimeError):
    """Tinker refused a call for the account's billing status (HTTP 402): the run stops and is not relaunched."""


def billing_error(e: BaseException | None) -> BaseException | None:
    """The billing error behind an exception: a BillingStop or a Tinker error with the HTTP status 402, in e
    itself, in the members of an exception group, or in what an exception was raised from. None: e is no billing
    error."""
    seen: set[int] = set()
    todo = [e]
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, BillingStop) or (isinstance(x, tinker.APIStatusError) and x.status_code == 402):
            return x
        todo += [*getattr(x, "exceptions", ()), x.__cause__, x.__context__]
    return None


def billing_note(e: BaseException) -> str:
    """The ledger note of a call whose own request Tinker refused with a 402 (e: billing_error's result): it names
    the request, so that a reconcile can tell a call refused when it was sent from one refused while its result
    was fetched."""
    request = getattr(e, "request", None)
    what = f"{request.method} {request.url.path}" if request is not None else "a Tinker request"
    return (f"{BILLING_REFUSED}: Tinker answered HTTP 402 to {what} ({str(e)[:200]}); charged its worst case until "
            "a reconcile")


def surface_billing_errors(service) -> bool:
    """Switch off the SDK's own wait on billing errors for every client made from this Tinker service (module
    docstring), so that a 402 reaches the caller within seconds. Returns False for a stand-in service without a
    holder (the tests', the dry run's). Raises AttributeError when the SDK no longer has the setting: a launch
    must not go on without it."""
    get = getattr(service, "_get_session_holder", None)
    holder = get() if callable(get) else getattr(service, "holder", None)
    if holder is None:
        return False
    if not hasattr(holder._client_config, "billing_exception_max_pause_duration_sec"):
        raise AttributeError("the Tinker SDK's client config has no billing_exception_max_pause_duration_sec: its "
                             "wait on billing errors cannot be switched off")
    # the config object is frozen: the holder gets a copy with the one value changed (its other readers of the
    # config, the connection pools, do not use this value)
    holder._client_config = holder._client_config.model_copy(update=dict(billing_exception_max_pause_duration_sec=0))
    return True


def retryable(e: BaseException) -> bool:
    """The SDK's retry rule (RetryConfig.retryable_exceptions and retryable HTTP statuses)."""
    if isinstance(e, (asyncio.TimeoutError, tinker.APIConnectionError, httpx.TimeoutException, RetryableException)):
        return True
    return isinstance(e, tinker.APIStatusError) and is_retryable_status_code(e.status_code)


async def call_with_timeout(make_call: Callable[[int], Awaitable[T]], *, timeout: float,
                            on_timeout: Callable[[int, float], None],
                            on_error: Callable[[int, float, BaseException], None] | None = None) -> T:
    """await make_call(attempt) for attempt 0, and once more (attempt 1) if attempt 0 timed out or (with on_error)
    failed with a retryable error."""
    errors: list[BaseException] = []
    for attempt in (0, 1):
        t0 = time.monotonic()
        try:
            async with asyncio.timeout(timeout) as cm:
                return await make_call(attempt)
        except TimeoutError as e:
            if cm.expired():
                on_timeout(attempt, time.monotonic() - t0)
                continue
            if on_error is None:
                raise  # the request's own timeout error, not ours
            errors.append(e)
            on_error(attempt, time.monotonic() - t0, e)
        except Exception as e:
            if on_error is None or not retryable(e):
                raise
            errors.append(e)
            on_error(attempt, time.monotonic() - t0, e)
    if errors:
        what = "; ".join(f"{type(e).__name__}: {e}" for e in errors)
        raise SamplingFailed(f"a Tinker request failed or timed out twice ({what})") from errors[-1]
    raise SamplingTimeout(f"a Tinker request timed out twice (after {timeout:.0f} s each)")
