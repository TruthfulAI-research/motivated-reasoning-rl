"""A per-request timeout for Tinker calls (sampling, logprobs), with one resend, and our own retry of transient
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


class SamplingTimeout(RuntimeError):
    """A Tinker request timed out twice (or, as SamplingFailed, failed twice)."""


class SamplingFailed(SamplingTimeout):
    """A Tinker request failed twice with a retryable error."""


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
