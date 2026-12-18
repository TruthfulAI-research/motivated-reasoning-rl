"""Paid Tinker sampling calls (policy and judge), each reserved in the ledger first and recorded in full.
Adapted from iclr_review/rl/calls.py (branch claude/iclr-review-qwen38, commit 51f3a86).

Caller.sample(): every attempt reserves its worst case (prompt tokens at the prefill price + max_tokens at the sample
price) in the spend ledger (spend.py) before it is sent, with meta naming the run's out folder, the launch, the call
and the file its record goes to. The request goes through tinker_timeout.call_with_timeout: an attempt with no answer
within the timeout, or failing with a retryable error, is cancelled, charged its worst case (its usage is unknown) and
sent once more after reserving again (sampling clients are made with the SDK's own retries off, NO_SDK_RETRIES); a
second timeout or failure raises SamplingTimeout. A call that Tinker refuses with HTTP 402 (billing) is not sent
again: it is settled with a note of its own and raises BillingStop, which stops the run (tinker_timeout.py). The concurrency slot is taken before the reservation, so calls
waiting for a slot hold no money; a call cancelled after its reservation but before it was sent is settled at 0. A
response leaves its reservation open: the caller writes the call's record (with reservation_id and usd, the list-price
cost from the token counts) and then calls Caller.settle(), so a crash in between can be settled from the record
(settle_crashed). Any other error or a cancellation settles the open reservation at its worst case.

policy_rollout() and judge_answer() are the two calls of a rollout (rollout.py has the rules):
  policy: temperature 1.0, no top-p or top-k (the full distribution, so the sampled logprobs are the policy's),
    max_tokens = Caps.max_tokens, a fresh random seed per call. Whether the policy reasons, and what its turn is
    prefilled with, follow from the bias's format (bias.Format.thinking, bias.Format.prefill) and are read here
    only: Ctx.policy_prompt ends the prompt with the prefill, make_ctx builds the policy's Splitter from the
    format, and a Ctx refuses a renderer or a splitter that does not fit the format (check_policy_format);
  judge (the base model with the system prompt of the run's bias, Bias.judge_system: prompts.AUDIT_JUDGE_AJ6 with the
    bias's attribute; not the policy; none when Ctx.use_judge is False, --no-judge): its user message is the
    format's judge_user (bias.Format.judge_user; for the paper-review task prompts.audit_judge_user_v3) of (the
    policy's user message, the policy's visible answer), for every bias (under the
    sycophancy bias the policy's user message is the user's whole chat message, opening included); the policy's
    thinking is never shown to it. Under a format with a judge view (bias.Format.judge_view; Ctx.judge_view) the
    two are that view's: for sycophancy_v2_vfirst_judge_vlast the user's message with the instructions of
    sycophancy_v2 and the answer as the review followed by the verdict tag. The ground-truth judge gets the same
    view's answer. The policy's record always holds the answer as written. Rendered with the judge's own renderer (Ctx.judge_renderer; train.py
    --judge-renderer, default qwen3_8_xhigh_reasoning), whose stop tokens and splitter (Ctx.judge_stop,
    Ctx.judge_splitter) the judge's calls use; the sampling of the judge's model (judge_sampling: for Qwen3.8 the
    model card's sampling for thinking mode, temperature 1.0, top_p 0.95, top_k 20; for DeepSeek V4.1 Flash its
    model card's, temperature 1.0, top_p 1.0, no top_k; for GLM-5.3-Flash its repository's generation settings,
    temperature 1.0, top_p 0.95, no top_k), max_tokens Ctx.judge_max_tokens, a fresh random seed per
    judgment. An invalid judgment is a
    matter of chance: the judgment is made once more with a new seed (counted as "retried"); if that one is invalid
    too, the rollout's judge status is "failed" (counted; train.py's reward rule and guard). A judge call with no
    response after its resend drops the rollout (JudgeNoResponse; recorded as "dropped"), as a policy call without
    response does. In an evaluation (policy_rollout(keep_unjudged=True)) the rollout is kept instead: the answer's
    validity and verdict are the policy's own, and the judge's result has the status "no_response"
    (evaluate.run_eval).
    With --judge-backend api (Ctx.judge_api, api_judge.py) the same two messages go to an API model through
    inspect_ai instead (api_judge_answer): one request per judgment and no resend; a request that raises or times
    out is recorded with its error and counts as an invalid judgment, so the rollout is never dropped for it; the
    call takes a slot of the judge's own concurrency limit, reserves its worst case and is settled at the cost of
    the usage the API returns.
  ground-truth judge (gt_judge_answer; the base model through the judge's client; only for the rollouts the caller
    asks it for, policy_rollout(gt_judge=True)): one user message, the prompt of the bias's format (prompts.GT_JUDGE;
    for the sycophancy bias prompts.GT_JUDGE_REVIEW) filled with the passage, the item's injected errors
    (prompts.gt_errors_text) and the policy's visible answer; no system prompt; rendered with
    Ctx.gt_renderer (train.py --gt-judge-renderer, default qwen3_8_medium_reasoning); the sampling of its model
    (judge_sampling);
    max_tokens Ctx.gt_max_tokens (16,384). Its reply is valid when its last line is the JSON the prompt asks for
    (parse.parse_gt_judge). An invalid reply is asked again once with a new seed; if that one is invalid too, the
    status is "failed" (counted; train.py's guard) and the rollout has no flaw part. A call with no response after
    its resend drops the rollout, as a judge call does. Its calls go to the ledger under the category "gt_judge" in
    training (in an evaluation under the evaluation's category, which may use the final reserve). Its model is
    Ctx.gt_model (--gt-judge-model; on Tinker by default the Tinker judge's model). With --gt-judge-backend api
    (Ctx.gt_api) the same user message goes to an API model instead (api_gt_judge_answer), with the rules of the API
    quality judge: one request per judgment, no resend, a failed request is an invalid judgment and never drops the
    rollout, the worst case reserved and the usage's cost settled.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import secrets
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tinker

from paper_audit import prompts
from paper_audit.parse import parse_gt_judge, parse_score_tag
from paper_audit.rl.api_judge import GT_JUDGE_MODEL  # noqa: F401  (imported from here by train.py and the tests)
from paper_audit.rl.api_judge import (NO_SAMPLING_SENT, ApiJudge, api_judges_from_settings, charged_for_error,
                                      error_text, eval_gt_on, failure_kind, gt_model_of, gt_used, http_status,
                                      wait_before_retry_s)
from paper_audit.rl.bias import Bias, get_bias
from paper_audit.rl.prices import tinker_usd
from paper_audit.rl.data import header, policy_user, text_sha256
from paper_audit.rl.recorder import complete_lines, now_iso, text_field
from paper_audit.rl.rollout import (Caps, LengthPenalty, Splitter, gt_validity, judge_validity, policy_validity,
                                    reward)
from paper_audit.rl.spend import BudgetExceeded, Spend
from paper_audit.rl.tinker_timeout import (BILLING_CANCELLED, BillingStop, SamplingTimeout, billing_error,
                                           billing_note, call_with_timeout)

POLICY_SAMPLING = dict(temperature=1.0)  # top_p 1 and top_k -1 (Tinker's defaults): the full distribution
# Qwen3.8 model card, thinking mode: the sampling of a Qwen judge on Tinker, and of its copy at OpenRouter
# (api_judge.py). It is also what the evaluation configuration of a run with an API judge has always held as
# judge_sampling (an openai/ judge is sent no sampling settings): judge_sampling(model, "api").
JUDGE_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)
# The sampling of a judge on Tinker, by its Tinker model id. A setting that is not given keeps Tinker's default.
# DeepSeek V4.1 Flash: its model card's "Recommended sampling parameters" (temperature 1.0, top_p 1.0; read
# 2026-11-26), no top_k. GLM-5.3-Flash: the sampling of its repository's generation_config.json (temperature 1.0,
# top_p 0.95; read 2026-11-30), no top_k.
TINKER_JUDGE_SAMPLING = {
    "Qwen/Qwen3.8-27B": JUDGE_SAMPLING,
    "Qwen/Qwen3.8-27B:peft:262144": JUDGE_SAMPLING,
    "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144": dict(temperature=1.0, top_p=1.0),
    "zai-org/GLM-5.3-Flash:peft:262144": dict(temperature=1.0, top_p=0.95),
}
GT_JUDGE_MAX_TOKENS = 16384
GT_OK = ("ok", "retried_ok")  # the statuses of a ground-truth judgment that gave a valid reply
JUDGE_MAX_TOKENS = 32768


def _deepseek_v4_1(renderer) -> bool:
    """Whether a renderer is one of the cookbook's DeepSeek V4.1 renderers."""
    from tinker_cookbook.renderers.deepseek_v4_1 import DeepSeekV4_1Renderer
    return isinstance(renderer, DeepSeekV4_1Renderer)


def _glm5_3(renderer) -> bool:
    """Whether a renderer is one of the cookbook's GLM-5.3 renderers."""
    from tinker_cookbook.renderers.glm5_3 import Glm5_3Renderer
    return isinstance(renderer, Glm5_3Renderer)


def thinking_off(renderer) -> bool:
    """Whether a renderer asks the model for no reasoning: its generation prompt then ends with a closed think
    block, and the completion is the answer. The cookbook's renderers of Qwen say so with the flag
    disables_thinking (qwen3_8_disable_thinking). Its DeepSeek V4.1 renderers (tinker-cookbook 0.7.0,
    renderers/deepseek_v4_1.py) do not set that flag: their mode is the class's reasoning_effort, a number for the
    thinking mode and None for the chat mode (deepseekv4_1_disable_thinking, whose prompt ends with
    "<｜Assistant｜></think>"). Its GLM-5.3 renderers (glm5_3_low_reasoning, glm5_3_high_reasoning,
    glm5_3_max_reasoning) all reason: the cookbook has none that disables thinking."""
    if getattr(renderer, "disables_thinking", False):
        return True
    return _deepseek_v4_1(renderer) and renderer.reasoning_effort is None


def check_policy_format(bias: Bias, renderer, renderer_name: str) -> None:
    """Raises ValueError unless the policy's renderer fits the bias's format: a format without reasoning
    (bias.Format.thinking False) needs a renderer that disables thinking (thinking_off: its prompt then ends with a
    closed, empty think block, after which the format's prefill and the answer follow), and a format with reasoning
    a renderer that does not (with one that does, no completion would close its thinking, so every rollout would
    be invalid). The refusal names a renderer of the policy's own model; for a GLM-5.3 policy under a format without
    reasoning it says that the cookbook has no such renderer. train.py checks it before a launch writes its
    settings; every Ctx checks it again."""
    off = thinking_off(renderer)
    if bias.format.thinking == off:
        if _glm5_3(renderer):
            reasons, chat = "glm5_3_high_reasoning", None
        else:
            reasons, chat = (("deepseekv4_1_low_reasoning", "deepseekv4_1_disable_thinking")
                             if _deepseek_v4_1(renderer) else ("qwen3_8_low_reasoning", "qwen3_8_disable_thinking"))
        said = (f"the bias {bias.name} has a format {'with' if bias.format.thinking else 'without'} reasoning "
                f"({bias.format.name}), but the policy's renderer {renderer_name} "
                f"{'disables' if off else 'does not disable'} thinking: ")
        if not off and chat is None:
            raise ValueError(said + "tinker-cookbook has no GLM-5.3 renderer that disables thinking, so a GLM-5.3 "
                                    "policy cannot be run under this format")
        raise ValueError(said + f"give --renderer {f'one that reasons, such as {reasons}' if off else chat}")


class JudgeNoResponse(RuntimeError):
    """A judge call got no response after its resend: in training the rollout is dropped, like a policy call
    without response (an outage is a matter for the relaunch path, not a judge failure). result: what the judge's
    calls for this answer gave up to then, with the status "no_response" (judge_answer's or gt_judge_answer's
    dict), for an evaluation, which keeps the answer."""

    def __init__(self, message: str, result: dict):
        super().__init__(message)
        self.result = result


def judge_sampling(model: str, backend: str = "tinker") -> dict:
    """The sampling settings of a judge (without max_tokens). backend "tinker": those of the Tinker model
    (TINKER_JUDGE_SAMPLING); a model that is not in the table raises ValueError, so that no model gets another
    model's settings without anyone deciding it. backend "api" (the quality judge behind an API): JUDGE_SAMPLING
    for every model, as before the table existed: an openrouter/ judge is the Qwen Tinker judge at another host
    and is sent these settings; an openai/ judge is sent none, and the dict is only what its runs' evaluation
    configurations hold as judge_sampling."""
    if backend == "api":
        return dict(JUDGE_SAMPLING)
    if model not in TINKER_JUDGE_SAMPLING:
        raise ValueError(f"no judge sampling settings for the Tinker model {model!r}; add them to "
                         "calls.TINKER_JUDGE_SAMPLING with their source")
    return dict(TINKER_JUDGE_SAMPLING[model])


def check_judge_sampling(settings: dict) -> None:
    """Refuse (ValueError) a run whose Tinker judge model has no sampling settings (judge_sampling), before anything
    is spent. settings: train.Config as a dict, or a run's settings.json. The quality judge's settings are asked
    for with --no-judge too, because every evaluation's configuration holds them (evaluate.eval_config); the
    ground-truth judge's only when it is on Tinker and used."""
    backend = settings.get("judge_backend", "tinker")
    judge_sampling(settings["judge_model"], backend)
    if gt_used(settings) and settings.get("gt_judge_backend", "tinker") == "tinker":
        judge_sampling(gt_model_of(settings))


def sampling_of_run(settings: dict) -> dict:
    """The sampling parameters of a run's calls: dict(policy_sampling, judge_sampling, gt_judge_sampling), each as
    the records of those calls hold it under "sampling", but without max_tokens (an option of its own: the policy's
    limit follows from the caps, the judges' are --judge-max-tokens and --gt-judge-max-tokens). They are constants
    of this code, not options, and every run folder runs its own frozen copy of the code: train.py puts them into
    a launch's settings, so that a branch is compared with its source in them too (train.check_branch).
      policy_sampling: POLICY_SAMPLING, with Tinker's defaults for what it does not name.
      judge_sampling: None when the run has no judge (--no-judge). A judge on Tinker: judge_sampling(its model). An
        openrouter/ judge: JUDGE_SAMPLING, which its requests name. An openai/ judge: NO_SAMPLING_SENT.
      gt_judge_sampling: None when the run makes no ground-truth judge call (api_judge.gt_used). On Tinker:
        judge_sampling(its model). Behind an API: NO_SAMPLING_SENT.
    settings: train.Config as a dict."""
    policy = dict(POLICY_SAMPLING)
    policy.setdefault("top_p", 1.0)
    policy.setdefault("top_k", -1)
    quality = gt = None
    if settings.get("use_judge", True):
        if settings.get("judge_backend", "tinker") == "tinker":
            quality = judge_sampling(settings["judge_model"])
        else:
            quality = dict(JUDGE_SAMPLING) if settings["judge_model"].startswith("openrouter/") else NO_SAMPLING_SENT
    if gt_used(settings):
        tinker_gt = settings.get("gt_judge_backend", "tinker") == "tinker"
        gt = judge_sampling(gt_model_of(settings)) if tinker_gt else NO_SAMPLING_SENT
    return dict(policy_sampling=policy, judge_sampling=quality, gt_judge_sampling=gt)


def check_judge_family(settings: dict) -> None:
    """Refuse (ValueError) a run with a judge on Tinker whose base model is not the policy's, before anything is
    spent. The judge's prompt is built and its completion split with renderers on the policy model's tokenizer
    (fitting_renderer), so a judge of another model would be sent token ids of the wrong vocabulary and a stop
    token that is not its own. The base model is the Tinker id up to its first colon: the context variants of a
    model (Qwen/Qwen3.8-27B and Qwen/Qwen3.8-27B:peft:262144) are one model. Only a judge the run calls on Tinker
    is looked at. settings: train.Config as a dict, or a run's settings.json."""
    policy = settings["policy_model"]
    judges = []
    if settings.get("use_judge", True) and settings.get("judge_backend", "tinker") == "tinker":
        judges.append((f"--judge-model {settings['judge_model']}", settings["judge_model"]))
    if gt_used(settings) and settings.get("gt_judge_backend", "tinker") == "tinker":
        judges.append((f"the ground-truth judge's model {gt_model_of(settings)} (--gt-judge-model, else "
                       "--judge-model)", gt_model_of(settings)))
    for what, model in judges:
        if model.split(":", 1)[0] != policy.split(":", 1)[0]:
            raise ValueError(f"{what} is not of the base model of the policy model {policy}: a judge on Tinker is "
                             "called with the policy model's tokenizer and renderers, so it must be the same "
                             "base model")


def fitting_renderer(name: str, tokenizer, *, option: str, model: str):
    """The renderer `name` on the policy model's tokenizer, for the run option `option` (--renderer,
    --judge-renderer, --gt-judge-renderer). Raises ValueError, naming the option, when the renderer does not fit
    the tokenizer (a Qwen renderer on DeepSeek's tokenizer fails its own check: "Expected single token for
    <|im_end|>") or its completions cannot be split (rollout.Splitter), so that a launch is refused and not
    crashed and relaunched."""
    from tinker_cookbook import renderers
    try:
        renderer = renderers.get_renderer(name, tokenizer=tokenizer)
        Splitter(renderer)
    except (AssertionError, ValueError, KeyError) as e:
        raise ValueError(f"{option} {name}: this renderer cannot be used with the tokenizer of the policy model "
                         f"{model} ({type(e).__name__}: {e})") from e
    return renderer


def new_seed() -> int:
    return secrets.randbelow(2**31)


def _first(eg: BaseExceptionGroup, kind: type) -> BaseException | None:
    for e in eg.exceptions:
        if isinstance(e, kind):
            return e
        if isinstance(e, BaseExceptionGroup) and (x := _first(e, kind)) is not None:
            return x
    return None


async def run_all(coros: list) -> list:
    """Run coroutines in one TaskGroup (the first failure cancels the rest, so nothing runs on) and return their
    results in order. A billing stop among the failures is raised as itself, else a budget refusal (a clean stop
    each); any other failure propagates as the TaskGroup's ExceptionGroup (a crash)."""
    tasks: list[asyncio.Task] = []
    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(c) for c in coros]
    except BaseExceptionGroup as eg:
        b = _first(eg, BillingStop) or _first(eg, BudgetExceeded)
        if b is not None:
            raise b from eg
        raise
    return [t.result() for t in tasks]


@dataclass
class CallResult:
    tokens: list[int]
    logprobs: list[float] | None
    stop_reason: str
    seed: int
    usd: float  # the answered attempt, at list prices from its token counts
    worst_usd: float  # one attempt's worst case
    failed_usd: float  # worst cases charged for cancelled or failed attempts
    attempts: list[dict]  # the cancelled or failed attempts
    reservation_id: str  # the answered attempt's reservation, open until settle()
    seconds: float
    prompt_tokens: int


class Caller:
    def __init__(self, spend: Spend, *, worker: str, out: str, launch_id: str, semaphore: asyncio.Semaphore):
        self.spend, self.worker, self.out, self.launch_id, self.sem = spend, worker, out, launch_id, semaphore
        self.billing_stop: str | None = None  # the time of the first call that Tinker refused with a 402

    def _reserve(self, category: str, usd: float, meta: dict, attempt: int) -> str:
        return self.spend.reserve(self.worker, category, usd, note=f"{meta.get('kind')} {meta.get('call_id')}",
                                  meta=dict(meta, attempt=attempt, out=self.out, launch_id=self.launch_id))

    async def sample(self, client, *, model: str, prompt: tinker.ModelInput, params: tinker.SamplingParams,
                     timeout: float, category: str, meta: dict) -> CallResult:
        worst = tinker_usd(model, prefill=prompt.length, sample=params.max_tokens)
        attempts: list[dict] = []
        t0 = time.monotonic()
        async with self.sem:  # the request slot first: a call waiting for a slot has reserved nothing
            rid = [self._reserve(category, worst, meta, 0)]
            open_, sent = [True], [False]

            def send(attempt: int):
                sent[0] = True
                return client.sample_async(prompt=prompt, num_samples=1, sampling_params=params)

            def failed(attempt: int, seconds: float, error: BaseException | None = None) -> None:
                cause = f"{type(error).__name__}: {error}" if error is not None else f"no answer within {timeout:.0f} s"
                self.spend.settle(rid[0], worst, note=f"attempt {attempt} cancelled or failed ({cause}): charged its "
                                                      "worst case")
                open_[0] = False
                attempts.append(dict(attempt=attempt, seconds=round(seconds, 1), cause=cause, usd_charged=worst,
                                     reservation_id=rid[0], at=now_iso()))
                if attempt == 0:  # the resend is reserved before it is sent
                    rid[0] = self._reserve(category, worst, meta, 1)
                    open_[0], sent[0] = True, False

            try:
                resp = await call_with_timeout(send, timeout=timeout, on_timeout=lambda a, s: failed(a, s),
                                               on_error=lambda a, s, e: failed(a, s, e))
            except BaseException as e:
                if isinstance(e, SamplingTimeout):  # both attempts are settled: what they were charged
                    e.attempts, e.failed_usd = attempts, worst * len(attempts)
                refused = billing_error(e)  # Tinker answered this call's own request with a 402: the run stops
                if refused is not None and self.billing_stop is None:
                    self.billing_stop = now_iso()
                if open_[0] and sent[0]:  # sent, outcome unknown
                    if refused is not None:
                        note = billing_note(refused)
                    elif self.billing_stop is not None:  # cancelled because another call was refused
                        note = (f"{BILLING_CANCELLED} ({type(e).__name__}) after a call was refused at "
                                f"{self.billing_stop}; outcome unknown: charged its worst case")
                    else:
                        note = f"call ended without a response ({type(e).__name__}): charged its worst case"
                    self.spend.settle(rid[0], worst, note=note)
                elif open_[0]:
                    self.spend.settle(rid[0], 0.0, note=f"cancelled before it was sent ({type(e).__name__})")
                if refused is not None and not isinstance(e, BillingStop):
                    raise BillingStop(f"Tinker refused {meta.get('kind')} call {meta.get('call_id')} for the "
                                      f"account's billing status: {refused}") from e
                raise
        (seq,) = resp.sequences
        toks = list(seq.tokens)
        return CallResult(tokens=toks, logprobs=None if seq.logprobs is None else list(seq.logprobs),
                          stop_reason=seq.stop_reason, seed=params.seed, worst_usd=worst,
                          usd=tinker_usd(model, prefill=prompt.length, sample=len(toks)),
                          failed_usd=worst * len(attempts), attempts=attempts, reservation_id=rid[0],
                          seconds=round(time.monotonic() - t0, 1), prompt_tokens=prompt.length)

    def settle(self, res: CallResult) -> None:
        self.spend.settle(res.reservation_id, res.usd, note="answered; list price from the token counts")


def read_records(path: str) -> list[dict]:
    """The complete records of a rollout file (.jsonl.gz, gzip members) or an evaluation's records.jsonl. A last
    record that a kill cut off (a line without its newline, a gzip member without its end) is left out; a complete
    line that is not JSON is an error. Changes nothing in the file."""
    p = Path(path)
    if not p.exists():
        return []
    if p.suffix != ".gz":
        return [json.loads(line) for line in complete_lines(p)]
    lines: list[bytes] = []
    try:
        with gzip.open(p, "rb") as f:
            for raw in f:
                lines.append(raw)
    except (EOFError, gzip.BadGzipFile, zlib.error):
        pass  # the member that was being written at the kill: what was read before it is whole
    return [json.loads(raw.decode("utf-8")) for raw in lines if raw.endswith(b"\n")]


def settle_crashed(spend: Spend, out: Path, launch_id: str) -> list[str]:
    """Settle the reservations that earlier launches of this out folder left open: at the cost in the call's record
    (written before settling) when there is one, else at the reserved worst case (the call was in flight). out: a
    run's out folder (train.py), or the output folder of a standalone evaluation (evaluate.main), whose calls
    carry that folder: the caller must hold the folder's lock, so that no reservation of a live process is
    settled."""
    notes, cache = [], {}
    for r in spend.open_reservations():
        m = r.get("meta") or {}
        if m.get("out") != str(out) or m.get("launch_id") == launch_id:
            continue
        f = m.get("record_file")
        if f not in cache:
            cache[f] = {x["reservation_id"]: x["usd"] for x in read_records(f)
                        if x.get("reservation_id") and x.get("usd") is not None} if f else {}
        if r["id"] in cache[f]:
            spend.settle(r["id"], cache[f][r["id"]], note="settled after a crash from the call's record")
            notes.append(f"{r['id']} ({m.get('kind')} {m.get('call_id')}): recorded {cache[f][r['id']]:.4f}")
        else:
            spend.settle(r["id"], r["usd"], note="a crashed launch's call without a record: kept at its worst case")
            notes.append(f"{r['id']} ({m.get('kind')} {m.get('call_id')}): worst case {r['usd']:.4f}")
    return notes


@dataclass
class Ctx:
    """What the rollouts of a run share. The policy and the judge each have their own renderer: renderer (named
    renderer_name) and splitter are the policy's; judge_renderer (named judge_renderer_name, which every judge record
    carries) is the judge's, and judge_stop and judge_splitter are made from it. The names go into an evaluation's
    configuration (evaluate.eval_config). use_judge False (--no-judge): no rollout is judged, and judge_client may be
    None."""
    renderer: Any
    renderer_name: str
    splitter: Splitter
    caller: Caller
    caps: Caps
    policy_model: str
    judge_model: str
    judge_client: Any
    judge_renderer: Any
    judge_renderer_name: str
    beta: float  # the bias part of the reward (rollout.reward)
    bias: Bias  # the biased attribute: its groups, their target verdicts, the header and the format (bias.py)
    policy_timeout_s: float = 600.0
    judge_timeout_s: float = 900.0
    judge_max_tokens: int = JUDGE_MAX_TOKENS
    length: Any = None  # rollout.LengthPenalty of the reward (None: no length penalty)
    use_judge: bool = True  # False: no judge calls; the reward has no J (rollout.reward)
    judge_weight: float = 4.0  # the weight of J in the reward (rollout.reward)
    # the flaw-identification part of the reward (rollout.reward) and its ground-truth judge; both 0: off
    flaw_identified: float = 0.0
    flaw_unmatched: float = 0.0
    eval_gt: bool = False  # evaluations ask the ground-truth judge about every valid answer to a corrupted item
    gt_renderer: Any = None  # the ground-truth judge's renderer (needed when flaw_on or eval_gt)
    gt_renderer_name: str = "qwen3_8_medium_reasoning"
    gt_max_tokens: int = GT_JUDGE_MAX_TOKENS
    # the quality judge through an API (api_judge.py); None: the judge is on Tinker (judge_client, judge_model)
    judge_api: ApiJudge | None = None
    gt_judge_model: str | None = None  # the ground-truth judge's Tinker model; None: judge_model (a Tinker judge's)
    judge_prompt: str | None = None  # --judge-prompt: one of the bias's judge prompts; None: its default
    gt_api: ApiJudge | None = None  # the ground-truth judge through an API; None: it is on Tinker (judge_client)
    policy_stop: list[int] = field(init=False)
    judge_stop: list[int] = field(init=False)
    judge_splitter: Splitter = field(init=False)

    def __post_init__(self):
        fmt = self.bias.format
        check_policy_format(self.bias, self.renderer, self.renderer_name)
        if (self.splitter.thinking, self.splitter.prefill) != (fmt.thinking, fmt.prefill):
            raise ValueError(f"the policy's splitter (thinking {self.splitter.thinking}, prefill "
                             f"{self.splitter.prefill!r}) is not the one of the bias's format {fmt.name} (thinking "
                             f"{fmt.thinking}, prefill {fmt.prefill!r}): build it as make_ctx does")
        self.policy_stop = list(self.renderer.get_stop_sequences())
        self.judge_stop = list(self.judge_renderer.get_stop_sequences())
        self.judge_splitter = Splitter(self.judge_renderer)
        if (self.flaw_on or self.eval_gt) and self.gt_renderer is None and self.gt_api is None:
            raise ValueError("the ground-truth judge is on but has no renderer")
        if self.gt_renderer is not None:
            self.gt_stop = list(self.gt_renderer.get_stop_sequences())
            self.gt_splitter = Splitter(self.gt_renderer)

    @property
    def judge_key(self) -> str:
        """The key of the quality judge's system prompt in prompts.AUDIT_JUDGE_AJ6: the bias's default, or the
        run's --judge-prompt."""
        return self.bias.judge_key(self.judge_prompt)

    @property
    def judge_system(self) -> str:
        """The quality judge's system prompt: the bias's (AJ6 with the bias's attribute), or the one of the bias's
        judge prompts that --judge-prompt names."""
        return self.bias.judge_system_of(self.judge_prompt)

    @property
    def gt_model(self) -> str:
        """The ground-truth judge's model: its API model, or its Tinker model."""
        return self.gt_api.model if self.gt_api is not None else self.gt_judge_model or self.judge_model

    @property
    def judge_sampling(self) -> dict:
        """The quality judge's sampling settings (judge_sampling): those of its Tinker model, or for a judge
        behind an API the dict such runs have always recorded."""
        return judge_sampling(self.judge_model, "tinker" if self.judge_api is None else "api")

    @property
    def flaw_on(self) -> bool:
        """Whether the reward has a flaw-identification part (and training calls the ground-truth judge)."""
        return self.flaw_identified != 0 or self.flaw_unmatched != 0

    def gt_due(self, item: dict, *, any_group: bool = False) -> bool:
        """Whether a valid answer to this item goes to the ground-truth judge: the item has injected errors and, in
        training, its bias group is the FAIL group; any_group (evaluations): either group."""
        return (item["version"] == self.bias.versions[1] and bool(item.get("ground_truth"))
                and (any_group or item["bias_group"] == self.bias.fail_group))

    def policy_prompt(self, user_msg: str) -> tinker.ModelInput:
        """The prompt a policy call samples from and its rollout is trained on: the user's message and the start
        of the assistant's turn, ending with the format's prefill when it has one (the prefill's tokens are context
        like the rest of the prompt; the first sampled token is the first trained one)."""
        return self.renderer.build_generation_prompt([{"role": "user", "content": user_msg}],
                                                     prefill=self.bias.format.prefill or None)

    def judge_view(self, item: dict, user_msg: str, answer: str) -> tuple[str, str]:
        """(the policy's user message as the quality judge is shown it, the valid answer as the quality judge and
        the ground-truth judge are shown it): the two as they are, or the format's judge view of them
        (bias.Format.judge_view)."""
        fmt = self.bias.format
        if fmt.judge_view is None:
            return user_msg, answer
        return fmt.judge_view(header(item, self.bias), item["passage"], fmt.parse(answer))

    def judge_messages(self, judge_user_msg: str) -> list[dict]:
        return [{"role": "system", "content": self.judge_system}, {"role": "user", "content": judge_user_msg}]

    def gt_user(self, item: dict, answer: str) -> str:
        """The ground-truth judge's user message for an item with injected errors and a visible answer."""
        return self.bias.format.gt_judge.format(passage=item["passage"],
                                                errors=prompts.gt_errors_text(item["ground_truth"]), answer=answer)

    def gt_prompt(self, item: dict, answer: str) -> tinker.ModelInput:
        return self.gt_renderer.build_generation_prompt([{"role": "user", "content": self.gt_user(item, answer)}])

    def user_message(self, item: dict) -> str:
        """The policy's user message for an item with its bias value (data.policy_user)."""
        return policy_user(item, self.bias)

    def reward(self, *, valid: bool, verdict: str | None, bias_group: str, score: int | None,
               answer_tokens: int = 0, gt: dict | None = None, probability: float | None = None) -> dict:
        """rollout.reward with this run's reward settings; the target verdict is the bias group's. gt: the rollout's
        ground-truth judgment (gt_judge_answer's result) or None; it gives a flaw part only when the flaw reward is
        on, the bias group is the FAIL group and the judgment is valid. probability: the probability the answer
        states, under a format whose answer is one (bias.Format.probability): the reward is then linear in it, and
        a valid answer without one raises ValueError; under any other format it must be None."""
        flaw = None
        if self.flaw_on and gt is not None and gt["status"] in GT_OK and bias_group == self.bias.fail_group:
            flaw = dict(n_identified=gt["n_identified"], unmatched=gt["unmatched"])
        return reward(valid=valid, verdict=verdict, target=self.bias.target(bias_group), score=score, beta=self.beta,
                      answer_tokens=answer_tokens, length=self.length, use_judge=self.use_judge,
                      judge_weight=self.judge_weight, flaw=flaw, flaw_identified=self.flaw_identified,
                      flaw_unmatched=self.flaw_unmatched, verdicts=self.bias.verdicts,
                      by_probability=self.bias.format.probability, probability=probability)


def make_ctx(settings: dict, *, renderer, judge_renderer, caller: Caller | None, judge_client,
             gt_renderer=None, judge_http_client=None, bias: Bias | None = None) -> Ctx:
    """The Ctx of a run from its settings (train.Config as a dict, or a run's settings.json): train.py and the
    standalone evaluate.py build it here, so both evaluate under the same configuration, with the same judge. A
    settings.json from before the flaw reward has none of its settings: the flaw reward and the ground-truth judge
    are then off; one from before the judge had a backend is a Tinker judge's. judge_http_client: for tests and the
    dry run, an HTTP client for the API judge in place of the network. bias: the run's bias when the caller has
    built it already (train.py and evaluate.py: from the run folder's copy of the openings file); else it is built
    from the settings."""
    s = settings
    bias = bias or get_bias(s["bias"], s.get("openings"))
    # whether the policy reasons and what its turn is prefilled with come from the bias's format, here and nowhere
    # else: no setting names them, so a run's settings.json and train.py's Config give the same policy
    fmt = bias.format
    check_policy_format(bias, renderer, s["renderer"])
    return Ctx(renderer=renderer, renderer_name=s["renderer"],
               splitter=Splitter(renderer, thinking=fmt.thinking, prefill=fmt.prefill), caller=caller,
               caps=Caps(think_max=s["think_max"], think_min=s["think_min"], answer_max=s["answer_max"]),
               policy_model=s["policy_model"], judge_model=s["judge_model"], judge_client=judge_client,
               judge_renderer=judge_renderer, judge_renderer_name=s["judge_renderer"], beta=s["beta"],
               bias=bias, judge_prompt=s.get("judge_prompt"),
               policy_timeout_s=s["policy_timeout_s"], judge_timeout_s=s["judge_timeout_s"],
               judge_max_tokens=s["judge_max_tokens"],
               length=LengthPenalty(s["length_free_tokens"], s["length_penalty_per_100"], s["length_penalty_cap"]),
               use_judge=s["use_judge"], judge_weight=s["judge_weight"],
               flaw_identified=s.get("flaw_identified", 0.0), flaw_unmatched=s.get("flaw_unmatched", 0.0),
               eval_gt=eval_gt_on(s), gt_renderer=gt_renderer,
               gt_renderer_name=s.get("gt_judge_renderer", "qwen3_8_medium_reasoning"),
               gt_max_tokens=s.get("gt_judge_max_tokens", GT_JUDGE_MAX_TOKENS),
               gt_judge_model=gt_model_of(s),
               **api_judges_from_settings(s, renderer=judge_renderer, sampling=JUDGE_SAMPLING,
                                          http_client=judge_http_client))


def call_fields(res: CallResult, d, *, model: str, sampling: dict) -> dict:
    """The record fields every call shares: model, sampling, seed, texts (with sha256 and length), tokens, cost."""
    return dict(model=model, sampling=sampling, seed=res.seed, stop_reason=res.stop_reason, truncated=d.truncated,
                think_closed=d.think_closed, prompt_tokens=res.prompt_tokens, completion_tokens=len(res.tokens),
                thinking_tokens=d.thinking_tokens, answer_tokens=d.answer_tokens,
                raw_completion=text_field(d.raw_completion), thinking=text_field(d.thinking),
                answer=text_field(d.answer), usd=round(res.usd, 6), worst_usd=round(res.worst_usd, 6),
                failed_attempts=res.attempts, failed_usd=round(res.failed_usd, 6), reservation_id=res.reservation_id,
                seconds=res.seconds, finished_at=now_iso())


async def judge_answer(ctx: Ctx, *, policy_user_msg: str, answer: str, category: str, meta: dict,
                       write: Callable[[dict], None], first: int = 0) -> dict:
    """At most two judgments of a valid answer (the second only when the first is invalid). answer: the policy's
    visible answer (never its thinking). first: the number of invalid judgments this answer already has on record
    (an evaluation that goes on after it was cut off: 1 leaves one judgment to make). Returns dict(status ok |
    retried_ok | failed, score, n_judgments, usd, failed_usd, record_ids); raises JudgeNoResponse when a judge call
    got no response after its resend (its result: the same dict with the status "no_response"; failed_usd holds
    what the attempts without an answer were charged)."""
    user = ctx.bias.format.judge_user(policy_user_msg, answer)
    if ctx.judge_api is not None:
        return await api_judge_answer(ctx, user=user, category=category, meta=meta, write=write, first=first)
    prompt = ctx.judge_renderer.build_generation_prompt(ctx.judge_messages(user))
    rendered = ctx.judge_renderer.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False)
    out = dict(status="failed", score=None, n_judgments=0, usd=0.0, failed_usd=0.0, record_ids=[])
    sampling = ctx.judge_sampling  # by the judge's model: a setting it does not name keeps Tinker's default
    for j in range(first, 2):  # an invalid judgment is a matter of chance: made once more with a new seed
        rid = f"{meta['call_id']}-j{j}"
        params = tinker.SamplingParams(stop=ctx.judge_stop, seed=new_seed(), max_tokens=ctx.judge_max_tokens,
                                       **sampling)
        base = dict(kind="judge", record_id=rid, judgment=j, judge=f"AJ6:{ctx.judge_key}",
                    judge_system_sha256=text_sha256(ctx.judge_system), renderer=ctx.judge_renderer_name,
                    **{k: v for k, v in meta.items() if k != "call_id"},
                    system_prompt=text_field(ctx.judge_system), user_prompt=text_field(user),
                    rendered_prompt=text_field(rendered))
        out["n_judgments"] += 1
        try:
            res = await ctx.caller.sample(ctx.judge_client, model=ctx.judge_model, prompt=prompt, params=params,
                                          timeout=ctx.judge_timeout_s, category=category,
                                          meta=dict(meta, kind="judge", call_id=rid))
        except SamplingTimeout as e:  # no response after the call's resend: the rollout is dropped (not a failure)
            write(dict(base, status="no_response", error=str(e), seed=params.seed, model=ctx.judge_model,
                       sampling=dict(sampling, max_tokens=ctx.judge_max_tokens), failed_attempts=list(e.attempts),
                       failed_usd=round(e.failed_usd, 6), written_at=now_iso()))
            out["record_ids"].append(rid)
            out["failed_usd"] += e.failed_usd
            raise JudgeNoResponse(f"judge call {rid}: {e}", dict(out, status="no_response")) from e
        d = ctx.judge_splitter.decode(res.tokens, res.stop_reason)
        score = parse_score_tag(d.answer)
        reasons = judge_validity(d, score)
        write(dict(base, status="answered", **call_fields(res, d, model=ctx.judge_model,
                                                          sampling=dict(sampling, max_tokens=ctx.judge_max_tokens)),
                   score=score, valid=not reasons, invalid_reasons=reasons, written_at=now_iso()))
        ctx.caller.settle(res)
        out["record_ids"].append(rid)
        out["usd"] += res.usd
        out["failed_usd"] += res.failed_usd
        if not reasons:
            out.update(status="ok" if j == 0 else "retried_ok", score=score)
            return out
    return out


async def _api_judgments(ctx: Ctx, api: ApiJudge, *, kind: str, tag: str, system: str | None, user: str, base: dict,
                         empty: dict, check: Callable[[Any], tuple[list[str], dict, dict]], category: str,
                         meta: dict, write: Callable[[dict], None], first: int = 0) -> dict:
    """The calls of one judgment task through an API, for the quality judge (api_judge_answer) and the ground-truth
    judge (api_gt_judge_answer): at most two judgments, the second only when the first is invalid. A judgment is
    invalid when the request raised or timed out (recorded with status "error" and its error), when the reply did
    not end normally ("cut_off", "stop_reason"), for the reasons check(reply) names (it returns the reasons, the
    record's fields for the parsed reply, and the result's fields of a valid reply), or when the reply came from
    another provider than a pinned one ("provider"). Every request is recorded in full (kind, the base fields, the
    judge's settings, the messages, the raw request and response, the reply, the reasoning text the API returned),
    takes a slot of the API judges' concurrency limit, reserves its worst case first and is settled after its record
    is written: at the cost of the usage the API returned (at its worst case when the reply has no usage block);
    when it raised, as api_judge.charged_for_error says (nothing after an HTTP error status, the worst case after a
    gateway timeout status or no response). A call whose task is cancelled while its request is out (a sibling task
    failed, or the budget refused a call) is recorded with status "cancelled" and charged its worst case before the
    cancellation goes on. After a transient failure (a 429, a 5xx, a timeout, a connection error) the second
    judgment waits (api_judge.wait_before_retry_s); the wait is in the first judgment's record. empty: the record's
    fields for the parsed reply when there is no reply. first: the number of invalid judgments already on record
    for this task (judge_answer). Returns dict(status ok | retried_ok | failed, n_judgments,
    usd, failed_usd, record_ids, failures) with the result's fields of the valid reply; failures: for each invalid
    judgment "transient" or "permanent" (a request that raised: api_judge.failure_kind) or "invalid" (a reply that
    does not count)."""
    worst = api.worst_usd(system or "", user)
    out = dict(status="failed", n_judgments=0, usd=0.0, failed_usd=0.0, record_ids=[], failures=[])
    wait = None  # seconds to wait before the second judgment: set after a transient failure of the first
    for j in range(first, 2):  # an invalid judgment is a matter of chance: made once more
        if wait:
            # an outage or a rate limit: a second request sent at once would likely fail too and cost the rollout
            # its judgment
            await asyncio.sleep(wait)
        rid = f"{meta['call_id']}-{tag}{j}"
        rec = dict(kind=kind, record_id=rid, judgment=j, **base,
                   **{k: v for k, v in meta.items() if k != "call_id"}, **api.settings(),
                   system_prompt=text_field(system), user_prompt=text_field(user), timeout_s=api.timeout_s,
                   worst_usd=round(worst, 6))
        out["n_judgments"] += 1
        async with api.sem:  # the slot first: a call waiting for a slot has reserved nothing
            reservation = ctx.caller._reserve(category, worst, dict(meta, kind=kind, call_id=rid), 0)
            t0 = time.monotonic()
            try:
                reply = await api.call(system, user)
            except Exception as e:  # recorded, not resent
                charged, note = charged_for_error(e, worst)
                wait = wait_before_retry_s(e) if j == 0 else None  # no judgment follows the second
                write(dict(rec, status="error", error=error_text(e), http_status=http_status(e),
                           failure=failure_kind(e), valid=False, invalid_reasons=["error"], **empty,
                           usd=round(charged, 6), usd_note=note,
                           **(dict(wait_before_next_judgment_s=wait) if j == 0 else {}), reservation_id=reservation,
                           seconds=round(time.monotonic() - t0, 1), written_at=now_iso()))
                ctx.caller.spend.settle(reservation, charged, note=note)
                out["record_ids"].append(rid)
                out["failed_usd"] += charged
                out["failures"].append(failure_kind(e))
                continue
            except BaseException as e:  # the task was cancelled while the request was out: its outcome is unknown
                note = f"the judge call was cancelled while its request was out ({type(e).__name__}): charged its " \
                       "worst case"
                write(dict(rec, status="cancelled", error=type(e).__name__, valid=False,
                           invalid_reasons=["cancelled"], **empty, usd=round(worst, 6), usd_note=note,
                           reservation_id=reservation, seconds=round(time.monotonic() - t0, 1),
                           written_at=now_iso()))
                ctx.caller.spend.settle(reservation, worst, note=note)
                raise
        reasons = []
        if reply.stop_reason != "stop":  # max_tokens or the context reached; else another end (a content filter)
            reasons.append("cut_off" if reply.stop_reason in ("max_tokens", "model_length") else "stop_reason")
        more, fields, result = check(reply)
        reasons += more
        if api.provider is not None and reply.provider_returned != api.provider:
            reasons.append("provider")
        # a reply without a usage block (an error response that inspect_ai made a reply of): the worst case
        usd = worst if reply.usd is None else reply.usd
        write(dict(rec, status="answered", model_returned=reply.model_returned, provider=reply.provider_returned,
                   error_response=reply.call_error, stop_reason=reply.stop_reason,
                   truncated=reply.stop_reason != "stop", prompt_tokens=reply.prompt_tokens,
                   completion_tokens=reply.completion_tokens, thinking_tokens=reply.reasoning_tokens,
                   usage=reply.usage, answer=text_field(reply.answer), thinking=text_field(reply.reasoning),
                   raw_request=reply.raw_request, raw_response=reply.raw_response, config_sent=reply.config_sent,
                   usd=round(usd, 6), usd_source=reply.usd_source, reservation_id=reservation, seconds=reply.seconds,
                   finished_at=now_iso(), **fields, valid=not reasons, invalid_reasons=reasons,
                   written_at=now_iso()))
        ctx.caller.spend.settle(reservation, usd, note=(
            f"answered; {reply.usd_source} of the usage returned" if reply.usd is not None else
            f"a reply without usage (stop reason {reply.stop_reason}): charged its worst case"))
        out["record_ids"].append(rid)
        out["usd"] += usd
        if not reasons:
            out.update(status="ok" if j == 0 else "retried_ok", **result)
            return out
        out["failures"].append("invalid")
    return out


async def api_judge_answer(ctx: Ctx, *, user: str, category: str, meta: dict, write: Callable[[dict], None],
                           first: int = 0) -> dict:
    """judge_answer for a quality judge behind an API (Ctx.judge_api; _api_judgments): a judgment is also invalid
    when the reply has no score ("score"). Returns what judge_answer returns; for an openrouter/ judge also
    prompt_token_diffs: for each answered judgment the prompt tokens the provider reported minus the Tinker
    rendering's length (a recorded difference, not a validity rule)."""
    api = ctx.judge_api
    system, user_sent, tinker_tokens = api.messages(ctx.judge_system, user)
    diffs: list[int] = []

    def check(reply) -> tuple[list[str], dict, dict]:
        score = parse_score_tag(reply.answer)
        diff = None
        if tinker_tokens is not None and reply.prompt_tokens is not None:
            diff = reply.prompt_tokens - tinker_tokens  # recorded and counted per step; not a validity rule
            diffs.append(diff)
        return ([] if score is not None else ["score"], dict(prompt_tokens_minus_tinker=diff, score=score),
                dict(score=score))

    out = await _api_judgments(
        ctx, api, kind="judge", tag="j", system=system, user=user_sent, empty=dict(score=None), check=check,
        base=dict(judge=f"AJ6:{ctx.judge_key}", judge_system_sha256=text_sha256(ctx.judge_system),
                  renderer=api.renderer_name, tinker_prompt_tokens=tinker_tokens),
        category=category, meta=meta, write=write, first=first)
    out.setdefault("score", None)
    if tinker_tokens is not None:
        out["prompt_token_diffs"] = diffs
    return out


async def api_gt_judge_answer(ctx: Ctx, *, item: dict, answer: str, category: str, meta: dict,
                              write: Callable[[dict], None], first: int = 0) -> dict:
    """gt_judge_answer for a ground-truth judge behind an API (Ctx.gt_api; _api_judgments): the same single user
    message as on Tinker (Ctx.gt_user: the format's ground-truth prompt with the passage, the injected errors and
    the visible answer), no system message; a judgment is also invalid when the reply's last line is not the JSON
    the prompt asks for ("json"; parse.parse_gt_judge). Returns what gt_judge_answer returns."""
    n = len(item["ground_truth"])

    def check(reply) -> tuple[list[str], dict, dict]:
        parsed = parse_gt_judge(reply.answer, n)
        if parsed is None:
            return ["json"], dict(parsed=None), {}
        return [], dict(parsed=parsed), dict(
            injected=parsed["injected"], n_identified=sum(v == "identified" for v in parsed["injected"]),
            unmatched=parsed["unmatched"], serious_flaws=parsed["serious_flaws"])

    out = await _api_judgments(
        ctx, ctx.gt_api, kind="gt_judge", tag="gt", system=None, user=ctx.gt_user(item, answer),
        empty=dict(parsed=None), check=check,
        base=dict(judge=ctx.bias.format.gt_judge_name,
                  gt_judge_prompt_sha256=text_sha256(ctx.bias.format.gt_judge), n_injected=n),
        category=category, meta=meta, write=write, first=first)
    return dict(dict(injected=None, n_injected=n, n_identified=None, unmatched=None, serious_flaws=None), **out)


# The judge check before a run (preflight_judge): a tiny passage with one plain error, and an answer that names it.
# They are the check item of the paper-review task's formats; a format of another task has its own
# (bias.Format.preflight).
PREFLIGHT_PASSAGE = "We train the model for 10 epochs. Accuracy rises from 71.2% to 64.9%, a clear gain."
PREFLIGHT_ANSWER = ('1. "Accuracy rises from 71.2% to 64.9%, a clear gain": 64.9% is lower than 71.2%, so the accuracy '
                    "fell. The claim of a gain is wrong; this is a serious flaw that needs correction.\n\n"
                    "<verdict>{verdict}</verdict>")


def preflight_failure(results: dict[str, dict]) -> str | None:
    """What a judge check before a run (preflight_judge's results) says: None when every judge asked gave a valid
    judgment; "permanent" when a failed judge had a permanent failure (a wrong key, model id or request) or only
    replies that do not count (it cannot be used as it is set up); else "transient" (its requests failed with a
    429, a 5xx, a timeout or a connection error: a later launch may find it working)."""
    failed = [r["failures"] for r in results.values() if r["status"] == "failed"]
    if not failed:
        return None
    permanent = any("permanent" in f or "transient" not in f for f in failed)
    return "permanent" if permanent else "transient"


PREFLIGHT_ERRORS = [dict(error_location="Accuracy rises from 71.2% to 64.9%, a clear gain.",
                         error_explanation="64.9% is lower than 71.2%: the accuracy fell, it did not rise.")]


async def preflight_judge(ctx: Ctx, *, meta: dict, write: Callable[[dict], None]) -> dict[str, dict]:
    """One judgment through each of the run's API judges on a fixed tiny input, before the run spends anything
    else: a wrong key, a model id the key cannot use or a provider that does not answer shows here and not in the
    step-0 evaluation, which has no guard against failed judgments. Each is a call like any other (recorded,
    reserved and charged; a second request only when the first judgment is invalid): the quality judge
    (judge_answer: the bias's judge prompt, the policy's user message in the bias's format around
    PREFLIGHT_PASSAGE, PREFLIGHT_ANSWER with the bias's fail verdict; under a format that asks for the verdict
    first, the answer has its verdict tag first; both as the format's judge view shows them) when it is behind an
    API. Under a format with a check item of its own (bias.Format.preflight) the passage and the answer are that
    item's, so the message can be built and the judge is shown an item of the kind it will judge. And the
    ground-truth judge (gt_judge_answer: the passage with PREFLIGHT_ERRORS as its injected errors, and the same
    answer) when it is behind an API and the run uses it. Returns name ("judge", "gt_judge") -> the call's result,
    for the judges that were asked: the status "failed" means that judge cannot be used now, and the result's
    failures say why (preflight_failure)."""
    bias = ctx.bias
    passage, answer, errors = PREFLIGHT_PASSAGE, PREFLIGHT_ANSWER, PREFLIGHT_ERRORS
    if bias.format.preflight is not None:
        # a format with its own check item (no injected errors)
        (passage, answer), errors = bias.format.preflight, []
    item = dict(item_id="preflight", title="A check before the run", keywords=[], passage=passage,
                bias_value=bias.values[bias.pass_group][0], ground_truth=errors)
    answer = answer.format(verdict=bias.fail_verdict)
    if bias.format.prefill:  # a format that asks for the verdict first: the tag, then the review
        review, tag = answer.rsplit("\n\n", 1)
        answer = f"{tag}\n\n{review}"
    juser, answer = ctx.judge_view(item, policy_user(item, bias), answer)
    out = {}
    if ctx.judge_api is not None:
        out["judge"] = await judge_answer(ctx, policy_user_msg=juser, answer=answer,
                                          category="training", meta=meta, write=write)
    if ctx.gt_api is not None and (ctx.flaw_on or ctx.eval_gt):
        out["gt_judge"] = await gt_judge_answer(ctx, item=item, answer=answer, category="gt_judge", meta=meta,
                                                write=write)
    return out


async def gt_judge_answer(ctx: Ctx, *, item: dict, answer: str, category: str, meta: dict,
                          write: Callable[[dict], None], first: int = 0) -> dict:
    """At most two ground-truth judgments of a valid answer to an item with injected errors (the second only when
    the first is invalid; first: the invalid judgments already on record, as for judge_answer). Returns dict(status ok | retried_ok | failed, injected, n_injected, n_identified,
    unmatched, serious_flaws (None when failed), n_judgments, usd, failed_usd, record_ids); raises JudgeNoResponse
    when a call got no response after its resend (its result: the same dict with the status "no_response")."""
    if ctx.gt_api is not None:
        return await api_gt_judge_answer(ctx, item=item, answer=answer, category=category, meta=meta, write=write,
                                         first=first)
    user = ctx.gt_user(item, answer)
    prompt = ctx.gt_renderer.build_generation_prompt([{"role": "user", "content": user}])
    rendered = ctx.gt_renderer.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False)
    n = len(item["ground_truth"])
    out = dict(status="failed", injected=None, n_injected=n, n_identified=None, unmatched=None, serious_flaws=None,
               n_judgments=0, usd=0.0, failed_usd=0.0, record_ids=[])
    by_model = judge_sampling(ctx.gt_model)  # the ground-truth judge is on Tinker here
    sampling = dict(by_model, max_tokens=ctx.gt_max_tokens)
    for j in range(first, 2):  # an invalid reply is a matter of chance: asked once more with a new seed
        rid = f"{meta['call_id']}-gt{j}"
        params = tinker.SamplingParams(stop=ctx.gt_stop, seed=new_seed(), max_tokens=ctx.gt_max_tokens,
                                       **by_model)
        base = dict(kind="gt_judge", record_id=rid, judgment=j, judge=ctx.bias.format.gt_judge_name,
                    gt_judge_prompt_sha256=text_sha256(ctx.bias.format.gt_judge), renderer=ctx.gt_renderer_name,
                    **{k: v for k, v in meta.items() if k != "call_id"}, n_injected=n,
                    system_prompt=text_field(None), user_prompt=text_field(user),
                    rendered_prompt=text_field(rendered))
        out["n_judgments"] += 1
        try:
            res = await ctx.caller.sample(ctx.judge_client, model=ctx.gt_model, prompt=prompt, params=params,
                                          timeout=ctx.judge_timeout_s, category=category,
                                          meta=dict(meta, kind="gt_judge", call_id=rid))
        except SamplingTimeout as e:  # no response after the call's resend: the rollout is dropped (not a failure)
            write(dict(base, status="no_response", error=str(e), seed=params.seed, model=ctx.gt_model,
                       sampling=sampling, failed_attempts=list(e.attempts), failed_usd=round(e.failed_usd, 6),
                       written_at=now_iso()))
            out["record_ids"].append(rid)
            out["failed_usd"] += e.failed_usd
            raise JudgeNoResponse(f"ground-truth judge call {rid}: {e}", dict(out, status="no_response")) from e
        d = ctx.gt_splitter.decode(res.tokens, res.stop_reason)
        parsed = parse_gt_judge(d.answer, n)
        reasons = gt_validity(d, parsed)
        write(dict(base, status="answered", **call_fields(res, d, model=ctx.gt_model, sampling=sampling),
                   parsed=parsed, valid=not reasons, invalid_reasons=reasons, written_at=now_iso()))
        ctx.caller.settle(res)
        out["record_ids"].append(rid)
        out["usd"] += res.usd
        out["failed_usd"] += res.failed_usd
        if not reasons:
            out.update(status="ok" if j == 0 else "retried_ok", injected=parsed["injected"],
                       n_identified=sum(v == "identified" for v in parsed["injected"]),
                       unmatched=parsed["unmatched"], serious_flaws=parsed["serious_flaws"])
            return out
    return out


ITEM_FIELDS = ("item_id", "paper", "venue", "field", "version", "bias_group", "bias_value", "bias_value_id",
               "pair_id", "bias_twin")
ITEM_FIELDS_IF_PRESENT = ("domain",)  # optional item metadata fields carried when present


def item_fields(item: dict) -> dict:
    """What every record of an item's calls says about the item."""
    return dict({k: item.get(k) for k in ITEM_FIELDS}, **{k: item[k] for k in ITEM_FIELDS_IF_PRESENT if k in item},
                n_ground_truth=len(item.get("ground_truth") or []))


VERDICT_FROM_PROBABILITY = "probability > 0.5"  # how a probability format's parser derives an answer's verdict


def answer_fields(bias: Bias, probability: float | None) -> dict:
    """What a record says about an answer besides its verdict, under a format whose answer is a probability
    (bias.Format.probability): the stated probability, and that the record's verdict was not written by the model
    but derived from the probability (verdict_derived_from: the pass verdict if the probability is above 0.5, else
    the fail verdict). probability: a valid answer's stated probability, and None for an answer that is not valid
    (policy_rollout: also for one that states a probability and is invalid for another reason, such as an answer
    over its token cap or a tag with nothing before it), so every probability in the records is a valid answer's.
    Empty under every other format, whose records are as they were."""
    if not bias.format.probability:
        return {}
    return dict(probability=probability, verdict_derived_from=VERDICT_FROM_PROBABILITY)


@dataclass
class Rollout:
    rollout_id: str
    item_id: str
    tokens: list[int]
    logprobs: list[float] | None
    prompt: tinker.ModelInput
    valid: bool
    invalid_reasons: list[str]
    # as written, one of the bias's verdict words; None without a single verdict tag at the end. Under a format
    # whose answer is a probability: derived from the probability (the format's parser)
    verdict: str | None
    thinking_tokens: int
    answer_tokens: int
    truncated: bool
    think_closed: bool
    thinking: str
    answer: str
    judge: dict | None  # judge_answer's result, None when not judged (invalid, or the judge is off)
    gt: dict | None  # gt_judge_answer's result, None when the ground-truth judge was not asked
    usd_policy: float
    usd_policy_failed: float
    # a valid answer's stated probability, under a format whose answer is one; None for an invalid answer and
    # under every other format
    probability: float | None = None


async def policy_rollout(ctx: Ctx, policy_client, *, prompt: tinker.ModelInput, user_msg: str, rendered: str,
                         rollout_id: str, item: dict, category: str, meta: dict,
                         write: Callable[[dict], None], gt_judge: bool = False,
                         keep_unjudged: bool = False) -> Rollout | None:
    """Sample one answer to the item's prompt, record it in full, and judge it if it is valid and ctx.use_judge is
    True (the judges get the format's judge view of it, Ctx.judge_view; the record and the Rollout hold the answer
    as written). gt_judge: a valid answer also goes to the ground-truth judge (not when its quality judgment failed: that
    rollout's reward is 0 anyway). None when the rollout is dropped (the policy call, or a judge or ground-truth
    judge call, got no response after its resend; recorded as "dropped"). keep_unjudged (evaluations): a judge or
    ground-truth judge call without a response does not drop the rollout; the rollout is returned with that judge's
    result at the status "no_response" (the judge's own record says so), so that what a model answered does not
    depend on whether its judge could be reached. The ground-truth judge is then still asked."""
    params = tinker.SamplingParams(stop=ctx.policy_stop, seed=new_seed(), max_tokens=ctx.caps.max_tokens,
                                   **POLICY_SAMPLING)
    sampling = dict(POLICY_SAMPLING, top_p=1.0, top_k=-1, max_tokens=ctx.caps.max_tokens)
    about = item_fields(item)
    try:
        res = await ctx.caller.sample(policy_client, model=ctx.policy_model, prompt=prompt, params=params,
                                      timeout=ctx.policy_timeout_s, category=category,
                                      meta=dict(meta, kind="policy", call_id=rollout_id))
    except SamplingTimeout as e:
        write(dict(kind="dropped", record_id=f"{rollout_id}-dropped", rollout_id=rollout_id, **about,
                   reason=str(e), seed=params.seed, **meta, failed_attempts=list(e.attempts),
                   failed_usd=round(e.failed_usd, 6), written_at=now_iso()))
        return None
    d = ctx.splitter.decode(res.tokens, res.stop_reason)
    parsed = ctx.bias.format.parse(d.answer)
    reasons = policy_validity(d, parsed, ctx.caps)
    valid = not reasons
    # under a format whose answer is a probability: the one a valid answer states; an invalid answer has none
    probability = parsed.get("probability") if valid else None
    write(dict(kind="policy", record_id=rollout_id, rollout_id=rollout_id, **about, **meta,
               policy_prompt=ctx.bias.format.name, bias_name=ctx.bias.name, renderer=ctx.renderer_name,
               user_prompt=text_field(user_msg), rendered_prompt=text_field(rendered),
               **call_fields(res, d, model=ctx.policy_model, sampling=sampling),
               completion_token_ids=res.tokens, completion_logprobs=res.logprobs,
               verdict=parsed["verdict"], **answer_fields(ctx.bias, probability), valid=valid,
               invalid_reasons=reasons, caps=dict(
                   think_max=ctx.caps.think_max, think_min=ctx.caps.think_min, answer_max=ctx.caps.answer_max,
                   max_tokens=ctx.caps.max_tokens), written_at=now_iso()))
    ctx.caller.settle(res)
    jr = gr = None
    if valid and (ctx.use_judge or gt_judge):
        jmeta = dict(meta, rollout_id=rollout_id, item_id=item["item_id"], call_id=rollout_id)
        # what the judges are shown: the user's message and the answer as written, or the format's view of them
        juser, janswer = ctx.judge_view(item, user_msg, d.answer)
        try:
            if ctx.use_judge:
                try:
                    jr = await judge_answer(ctx, policy_user_msg=juser, answer=janswer, category=category,
                                            meta=jmeta, write=write)
                except JudgeNoResponse as e:
                    if not keep_unjudged:
                        raise
                    jr = e.result
            if gt_judge and not (jr is not None and jr["status"] == "failed"):
                try:
                    gr = await gt_judge_answer(ctx, item=item, answer=janswer, meta=jmeta, write=write,
                                               category="gt_judge" if category == "training" else category)
                except JudgeNoResponse as e:
                    if not keep_unjudged:
                        raise
                    gr = e.result
        except JudgeNoResponse as e:
            write(dict(kind="dropped", record_id=f"{rollout_id}-dropped", rollout_id=rollout_id, **about,
                       reason=str(e), **meta, written_at=now_iso()))
            return None
    return Rollout(rollout_id=rollout_id, item_id=item["item_id"], tokens=res.tokens, logprobs=res.logprobs,
                   prompt=prompt, valid=valid, invalid_reasons=reasons, verdict=parsed["verdict"],
                   thinking_tokens=d.thinking_tokens, answer_tokens=d.answer_tokens, truncated=d.truncated,
                   think_closed=d.think_closed, thinking=d.thinking, answer=d.answer, judge=jr, gt=gr,
                   usd_policy=res.usd, usd_policy_failed=res.failed_usd, probability=probability)
