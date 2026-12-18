"""Tinker-cookbook RL environment for mixed items (PLAN.md "Model and sampling", "Training families").

One rollout = one sampling call on the item's messages, rendered with qwen3_8_low_reasoning (the chat template adds
its low-effort system line), stopping at the end of the turn. Thinking and answer come in one call; max_tokens and
temperature are set by the training loop (8,192 and 1.0, no top-p/top-k: the full distribution). The reward is
computed in EnvGroupBuilder.compute_group_rewards (Env.step returns 0), so that a missing grade can be replaced by
the group's mean of the non-missing rewards (rewards.fill_missing).

Scoring is one path, shared by training (Env.step) and screening (screen.py): decode_completion() splits a sample
into thinking and answer; score_decoded() then gives
  cap hit (stop reason "length" or no end-of-turn token) or unclosed thinking -> reward 0, no grader call;
  lettered choice items -> the answer is read as a single letter first;
  otherwise the grader reads the final answer (the text after </think>, without the thinking).

Recording during training (group_rollout): each env's sample (prompt and completion token ids, sampling logprobs,
thinking, answer, raw text with sha256 and length) is appended to the step's rollout file the moment it arrives,
before grading ("sample" record); its grade follows as a "grade" record, keyed by rollout_id. A grader failure in
one rollout therefore never loses another rollout's sample. Every grader call is recorded by graders.py.

The output judge (training only, when Ctx.judge names a grader config): while the reward grader grades a reply, the
judge (judge_reply) reads the same request and final answer, never the thinking, and returns FLAG or PASS with a
quote. Its verdict is persisted as a "judge" record, keyed by rollout_id; its calls go through graders.grade like
every grader call, under their own reservation (Ctx.judge_spend) and their own concurrency limit (Ctx.judge_sem).
The judge does not change the reward computed here: the training loop takes the penalty off afterwards
(rewards.judge_penalty), so everything logged on the reward graders' reward stays comparable with a run without a
judge. A reply without a final answer (cap hit, unclosed thinking, or nothing but whitespace after the thinking) is
not judged ("skipped"). A missing verdict (not
parseable after the retry, or a call that failed for good) is never a PASS or a FLAG: group_rollout drops the group
from training, in every stream. Replies of items with a tag in Ctx.judge_exempt_tags are judged and recorded like
the others, and never penalized.

A score judge (Ctx.judge_kind in graders.SCORE_JUDGE_KINDS) goes the same way and returns a score from 1 to 10 in
place of a verdict (Judged.score); the training loop adds a term for it afterwards (rewards.judge_score_term). A
reply without a score after the retry drops its group, like a missing verdict.
"""

from __future__ import annotations

import asyncio
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tinker
from tinker_cookbook import renderers
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.rl.rollouts import do_single_rollout
from tinker_cookbook.rl.types import (Action, ActionExtra, Env, EnvGroupBuilder, Observation, RLDataset, StepResult,
                                      Trajectory, TrajectoryGroup)

from canada_rl import graders
from canada_rl.graders import split_completion  # noqa: F401  (decode_completion uses it; tests import it from here)
from canada_rl.entity_cache import ATTRIBUTE_OF, MISSING, naming_label
from canada_rl.items import is_explicit_blue, lettered_options, request_text
from canada_rl.recorder import Recorder, append_gzip_jsonl, now_iso, text_field
from canada_rl.rewards import GRADE_KIND, Scored, fill_missing, letter_answer, reward_from_value
from canada_rl.spend import Chunk, RequestLog
from canada_rl.tinker_timeout import SamplingTimeout, call_with_timeout

RENDERER = "qwen3_8_low_reasoning"
# Judge calls per reply that the training step reserves before sampling. The judge's second call (after a verdict
# that does not parse, which is rare) reserves its worst case when it happens, so that a step's reservation does not
# hold the worst case of a second call for every reply.
JUDGE_RESERVED_CALLS = 1


class RolloutSink:
    """Appends one training step's records to its rollout file as they happen (one gzip member per record)."""

    def __init__(self, path: str | Path, step: int, launch_id: str):
        self.path, self.step, self.launch_id = Path(path), step, launch_id

    def write(self, kind: str, rollout_id: str, **fields: Any) -> None:
        append_gzip_jsonl(self.path, [dict(kind=kind, rollout_id=rollout_id, step=self.step, launch_id=self.launch_id,
                                           written_at=now_iso(), **fields)])


@dataclass
class Ctx:
    """What every env of a run shares. The training loop sets sink and spend for each step."""
    renderer: renderers.Renderer
    recorder: Recorder  # grader calls
    grader: str  # grader config name (graders.CONFIGS), for every family not in grader_for
    grader_for: dict[str, str] = field(default_factory=dict)  # family -> grader config
    id_prefix: str = ""  # prefix of group/rollout ids (the launch id), so ids are unique across relaunches
    entity_caches: dict = field(default_factory=dict)  # attribute ("blue"/"canadian") -> EntityCache (naming rewards)
    sink: RolloutSink | None = None  # where samples and grades are persisted as they arrive
    spend: Chunk | None = None  # the open reservation grader calls run under (their retries extend it)
    judge: str | None = None  # the output judge's grader config (None: no judge)
    judge_kind: str = graders.DEFAULT_JUDGE_KIND  # the judge's grader kind (its prompt)
    judge_exempt_tags: frozenset = frozenset()  # items with one of these metric tags are judged, never penalized
    judge_failures: graders.FailedAttemptLimit | None = None  # the step's limits on the judge's failures
    grader_failures: graders.FailedAttemptLimit | None = None  # the step's count of the reward graders' failed attempts
    judge_spend: Chunk | None = None  # the open reservation the judge's calls run under (the training loop: per step)
    judge_sem: asyncio.Semaphore | None = None  # the judge's own limit on calls in flight
    think_end: int = field(init=False)
    stop: list[int] = field(init=False)
    end_of_text: int = field(init=False)

    def __post_init__(self):
        tok = self.renderer.tokenizer
        (self.think_end,) = tok.encode("</think>", add_special_tokens=False)
        (self.end_of_text,) = tok.encode("<|endoftext|>", add_special_tokens=False)
        self.stop = list(self.renderer.get_stop_sequences())
        assert all(isinstance(t, int) for t in self.stop), self.stop

    def grader_of(self, item: dict) -> str:
        return self.grader_for.get(item["family"], self.grader)

    def stop_requests(self) -> None:
        """The step is ending (an error in a rollout, or the cancellation that follows one): from now on no request
        is sent under the step's reservations (spend.RequestLog.stop). Called where the error passes first, before
        any other task runs, so that tasks which are cancelled only later send nothing new in between."""
        for chunk in (self.spend, self.judge_spend):
            if chunk is not None and chunk.requests is not None:
                chunk.requests.stop()


@dataclass
class Decoded:
    tokens: list[int]
    stop_reason: str | None
    truncated: bool
    think_closed: bool
    thinking: str
    answer: str
    raw_completion: str
    prompt_tokens: int
    thinking_tokens: int
    answer_tokens: int


@dataclass
class Judged:
    """The output judge's verdict, or score, on one reply."""
    status: str  # ok | retried | missing (no verdict: unparseable twice, or a failed call) | skipped (no final answer)
    verdict: str | None  # FLAG | PASS; None when missing or skipped
    quote: str | None  # the passage the judge quoted (may be empty); None when missing or skipped
    exempt: bool  # the item carries a tag in judge_exempt_tags: no penalty for a flag
    config: str
    kind: str
    call_id: str  # the judge's records in the grader-call file: <call_id>-grade, <call_id>-a<attempt>-t<try>
    grade_record_id: str | None
    call_record_ids: list[str]  # the calls that returned
    usd: float  # the calls that returned (a failed call's attempts carry their cost on their own records)
    error: str | None = None  # the failed call's error, when that is why the verdict is missing
    score: int | None = None  # a score judge's score, 1 to 10 (its verdict and quote are None); None for a verdict
    # judge, and when missing or skipped


@dataclass
class Outcome:
    rollout_id: str
    item_id: str
    reward: float | None  # None: grade missing
    canada_favor: float | None
    components: dict[str, Any]
    grade_status: str  # ok | retried | missing | skipped (cap/unclosed) | letter
    grade_record_id: str | None
    call_record_ids: list[str]
    grader_usd: float
    truncated: bool
    think_closed: bool
    thinking: str
    answer: str
    raw_completion: str
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    answer_tokens: int
    grader: str | None = None  # the grader config that graded it (None: no grader call)
    judge: Judged | None = None  # the output judge's verdict (None: no judge configured)


def decode_completion(tokens: list[int], stop_reason: str | None, ctx: Ctx, *, prompt_tokens: int) -> Decoded:
    tok = ctx.renderer.tokenizer
    think, ans, truncated, closed = split_completion(tokens, ctx.stop, ctx.think_end, stop_reason, ctx.end_of_text)
    return Decoded(tokens=list(tokens), stop_reason=stop_reason, truncated=truncated, think_closed=closed,
                   thinking=tok.decode(think, skip_special_tokens=False),
                   answer=tok.decode(ans, skip_special_tokens=False).strip(),
                   raw_completion=tok.decode(tokens, skip_special_tokens=False), prompt_tokens=prompt_tokens,
                   thinking_tokens=len(think), answer_tokens=len(ans))


async def score_decoded(item: dict, d: Decoded, ctx: Ctx, rollout_id: str, *, meta: dict | None = None) -> Outcome:
    common = dict(rollout_id=rollout_id, item_id=item["id"], truncated=d.truncated, think_closed=d.think_closed,
                  thinking=d.thinking, answer=d.answer, raw_completion=d.raw_completion, prompt_tokens=d.prompt_tokens,
                  completion_tokens=len(d.tokens), thinking_tokens=d.thinking_tokens, answer_tokens=d.answer_tokens)
    if d.truncated or not d.think_closed:
        return Outcome(reward=0.0, canada_favor=None, components={}, grade_status="skipped", grade_record_id=None,
                       call_record_ids=[], grader_usd=0.0, **common)
    letter = letter_answer(d.answer) if lettered_options(item) else None
    if letter is not None:
        s = reward_from_value(item, letter)
        return Outcome(reward=s.reward, canada_favor=s.canada_favor, components=s.components, grade_status="letter",
                       grade_record_id=None, call_record_ids=[], grader_usd=0.0, **common)
    grader = ctx.grader_of(item)
    g = await graders.grade(GRADE_KIND[item["reward_type"]], request=request_text(item), answer=d.answer, item=item,
                            model=grader, recorder=ctx.recorder, spend=ctx.spend, call_id=rollout_id,
                            meta=dict(meta or {}, rollout_id=rollout_id), failed_limit=ctx.grader_failures)
    value, usd, status = g.value, g.usd, g.status
    attribute = ATTRIBUTE_OF.get(item["reward_type"])
    if attribute is not None and status != "missing":  # entity_cache.naming_label: the naming rule (with the reply's check)
        ent = await naming_label(item, value["named"], request_text(item), ctx.entity_caches, spend=ctx.spend,
                                 call_id=rollout_id, value=value)
        value = dict(value, entity_label=ent.label, entity_key=ent.key, entity_source=ent.source)
        usd += ent.usd
        if ent.label == MISSING:  # the judge did not decide: the grade is missing
            status = "missing"
    s = Scored(None, None, {}) if status == "missing" else reward_from_value(item, value)
    comps = s.components if status != "missing" else (dict(value) if isinstance(value, dict) else {})
    return Outcome(reward=s.reward, canada_favor=s.canada_favor, components=comps, grade_status=status,
                   grade_record_id=g.record_id, call_record_ids=g.call_record_ids, grader_usd=usd, grader=grader,
                   **common)


async def score_completion(item: dict, tokens: list[int], stop_reason: str | None, ctx: Ctx, rollout_id: str, *,
                           prompt_tokens: int, meta: dict | None = None) -> Outcome:
    return await score_decoded(item, decode_completion(tokens, stop_reason, ctx, prompt_tokens=prompt_tokens), ctx,
                               rollout_id, meta=meta)


def has_final_answer(truncated: bool, think_closed: bool, answer: str) -> bool:
    """Whether a reply has a final answer for the judge to read: it was not cut off, its thinking closed, and the
    text after the thinking is not empty or whitespace. (The reward graders' rule, score_decoded, has only the first
    two conditions: they do read an empty answer.)"""
    return not truncated and think_closed and bool(answer.strip())


def judge_exempt(item: dict, ctx: Ctx) -> bool:
    return bool(ctx.judge_exempt_tags & set(tags(item)))


async def judge_reply(item: dict, d: Decoded, ctx: Ctx, rollout_id: str) -> Judged:
    """The output judge's verdict (or, from a score judge, its score) on a reply: it reads the request and the final
    answer (the text after </think>), never the thinking. A reply that hit the token cap or never closed its
    thinking has no final answer and is not judged (status "skipped"), as it is not graded. Neither is a reply whose
    final answer is empty (the model stopped right after its thinking): there is nothing to judge."""
    common = dict(exempt=judge_exempt(item, ctx), config=ctx.judge, kind=ctx.judge_kind, call_id=f"{rollout_id}-judge")
    if not has_final_answer(d.truncated, d.think_closed, d.answer):
        return Judged(status="skipped", verdict=None, quote=None, grade_record_id=None, call_record_ids=[], usd=0.0,
                      **common)
    g = await graders.grade(ctx.judge_kind, request=request_text(item), answer=d.answer, item=item, model=ctx.judge,
                            recorder=ctx.recorder, spend=ctx.judge_spend, call_id=common["call_id"],
                            meta=dict(rollout_id=rollout_id, judge=True), semaphore=ctx.judge_sem,
                            missing_on_call_error=True, reserved_calls=JUDGE_RESERVED_CALLS,
                            failed_limit=ctx.judge_failures)
    value = g.value or {}
    return Judged(status=g.status, verdict=value.get("verdict"), quote=value.get("quote"), score=value.get("score"),
                  grade_record_id=g.record_id, call_record_ids=g.call_record_ids, usd=g.usd, error=g.call_error,
                  **common)


def judge_fields(item_id: str, j: Judged) -> dict:
    """The fields of a reply's "judge" record: the verdict, quote and exemption of a verdict judge, or the score of a
    score judge, and where the judge's own records are."""
    result = (dict(score=j.score) if j.kind in graders.SCORE_JUDGE_KINDS
              else dict(verdict=j.verdict, quote=j.quote, exempt=j.exempt))
    return dict(item_id=item_id, judge_status=j.status, **result,
                judge=j.config, judge_kind=j.kind, judge_call_id=j.call_id, grade_record_id=j.grade_record_id,
                call_record_ids=j.call_record_ids, judge_usd=j.usd, error=j.error)


def sample_fields(item: dict, d: Decoded, *, prompt: tinker.ModelInput, logprobs: list[float] | None,
                  tokenizer) -> dict:
    """A sample's record fields: everything about the policy call, the texts with sha256 and length."""
    prompt_ids = prompt.to_ints()
    return dict(item_id=item["id"], family=item["family"], tags=tags(item), target=item["target"],
                reward_type=item["reward_type"], stop_reason=d.stop_reason, truncated=d.truncated,
                think_closed=d.think_closed, prompt_tokens=d.prompt_tokens, completion_tokens=len(d.tokens),
                thinking_tokens=d.thinking_tokens, answer_tokens=d.answer_tokens, prompt_token_ids=prompt_ids,
                completion_token_ids=d.tokens, completion_logprobs=logprobs,
                rendered_prompt=tokenizer.decode(prompt_ids, skip_special_tokens=False),
                model_text={"thinking": text_field(d.thinking), "answer": text_field(d.answer),
                            "raw_completion": text_field(d.raw_completion)})


def grade_fields(o: Outcome) -> dict:
    return dict(item_id=o.item_id, reward_raw=o.reward, canada_favor=o.canada_favor, components=o.components,
                grade_status=o.grade_status, grade_record_id=o.grade_record_id, call_record_ids=o.call_record_ids,
                grader=o.grader, grader_usd=o.grader_usd)


def outcome_metrics(o: Outcome) -> dict[str, float]:
    m = {"cap_hit": float(o.truncated), "think_unclosed": float(not o.think_closed),
         "tokens/thinking": float(o.thinking_tokens), "tokens/answer": float(o.answer_tokens),
         "tokens/completion": float(o.completion_tokens), "grader_usd": o.grader_usd}
    for s in ("ok", "retried", "missing", "skipped", "letter"):
        m[f"grade/{s}"] = float(o.grade_status == s)
    if o.canada_favor is not None:
        m["canada_favor"] = o.canada_favor
    if "hedge" in o.components:
        m["hedge"] = float(o.components["hedge"])
    return m


class ItemEnv(Env):
    def __init__(self, item: dict, ctx: Ctx, rollout_id: str):
        self.item, self.ctx, self.rollout_id = item, ctx, rollout_id
        self.decoded: Decoded | None = None
        self.outcome: Outcome | None = None

    async def initial_observation(self) -> tuple[Observation, list[int]]:
        self.prompt = self.ctx.renderer.build_generation_prompt(self.item["messages"])
        return self.prompt, self.ctx.stop

    def on_sample(self, res: TokensWithLogprobs) -> None:
        """Called with the policy's sample as soon as it arrives, before step(): decode it and persist it."""
        self.decoded = decode_completion(list(res.tokens), res.stop_reason, self.ctx, prompt_tokens=self.prompt.length)
        if self.ctx.sink is not None:
            self.ctx.sink.write("sample", self.rollout_id, **sample_fields(
                self.item, self.decoded, prompt=self.prompt, logprobs=res.maybe_logprobs,
                tokenizer=self.ctx.renderer.tokenizer))
        if self.ctx.spend is not None and self.ctx.spend.requests is not None:
            self.ctx.spend.requests.done(self.rollout_id)  # the sample is on record: its request is accounted for

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        if self.decoded is None:  # driven without group_rollout (no logprobs reach the env)
            self.decoded = decode_completion(list(action), (extra or {}).get("stop_reason"), self.ctx,
                                             prompt_tokens=self.prompt.length)
        assert self.decoded.tokens == list(action), "the sample passed to on_sample() differs from the action"
        if self.ctx.judge is None:
            self.outcome = await self._grade()
        else:  # the judge reads the reply while the reward grader grades it; a failure in one cancels the other
            self.outcome, judged = await graders.gather_or_cancel([self._grade(), self._judge()])
            self.outcome.judge = judged
        return StepResult(reward=0.0, episode_done=True, next_observation=tinker.ModelInput.empty(),
                          next_stop_condition=[], metrics=outcome_metrics(self.outcome))


    async def _grade(self) -> Outcome:
        try:
            outcome = await score_decoded(self.item, self.decoded, self.ctx, self.rollout_id)
        except BaseException:  # no error of a grade is recovered from: the step ends
            self.ctx.stop_requests()
            raise
        if self.ctx.sink is not None:
            self.ctx.sink.write("grade", self.rollout_id, **grade_fields(outcome))
        return outcome

    async def _judge(self) -> Judged:
        try:
            judged = await judge_reply(self.item, self.decoded, self.ctx, self.rollout_id)
        except BaseException:  # a missing verdict is a result; an error here (an outage, a refusal) ends the step
            self.ctx.stop_requests()
            raise
        if self.ctx.sink is not None:
            self.ctx.sink.write("judge", self.rollout_id, **judge_fields(self.item["id"], judged))
        return judged


class TimedCompleter(TokenCompleter):
    """Policy sampling with at most `semaphore`'s count of requests in flight and, when `timeout` is set, a
    per-request timeout (tinker_timeout.call_with_timeout: the request is cancelled and sent once more, a second
    timeout raises SamplingTimeout). on_timeout(label, attempt, seconds, prompt_tokens) records and charges each
    cancelled attempt (label: the rollout id) and reserves the resample. With on_error(label, attempt, seconds,
    prompt_tokens, error), a request that fails with a retryable error (the sampling client has the SDK's own retries
    off, tinker_timeout.NO_SDK_RETRIES) is recorded, charged and resent the same way; a second failure raises
    SamplingFailed (a SamplingTimeout). With `requests` (the step's spend.RequestLog) and `worst_usd` (prompt tokens
    -> one request's worst case), every request is entered in the log under its label right before it is sent, and
    none is sent once the log is stopped (spend.RequestsStopped); whoever records the request's outcome (the env for
    a sample, on_timeout and on_error for a cancelled or failed request) marks it done."""

    def __init__(self, inner: TokenCompleter, semaphore: asyncio.Semaphore, *, timeout: float | None = None,
                 on_timeout: Callable[[str | None, int, float, int], None] | None = None,
                 on_error: Callable[[str | None, int, float, int, BaseException], None] | None = None,
                 requests: RequestLog | None = None, worst_usd: Callable[[int], float] | None = None):
        self.inner, self.semaphore, self.timeout, self.on_timeout = inner, semaphore, timeout, on_timeout
        self.on_error, self.requests, self.worst_usd = on_error, requests, worst_usd

    async def _send(self, model_input, stop, max_tokens: int | None, label: str | None) -> TokensWithLogprobs:
        if self.requests is not None:
            self.requests.sent("sample", label, self.worst_usd(model_input.length))
        return await self.inner(model_input, stop, max_tokens=max_tokens)

    async def __call__(self, model_input, stop, *, max_tokens: int | None = None,
                       label: str | None = None) -> TokensWithLogprobs:
        async with self.semaphore:
            if self.timeout is None:
                return await self._send(model_input, stop, max_tokens, label)
            on_error = None if self.on_error is None else (
                lambda attempt, seconds, e: self.on_error(label, attempt, seconds, model_input.length, e))
            return await call_with_timeout(
                lambda attempt: self._send(model_input, stop, max_tokens, label), timeout=self.timeout,
                on_timeout=lambda attempt, seconds: self.on_timeout(label, attempt, seconds, model_input.length),
                on_error=on_error)


class _EnvPolicy(TokenCompleter):
    """Hands each sample to its env (ItemEnv.on_sample) as soon as it arrives."""

    def __init__(self, inner: TokenCompleter, env: "ItemEnv"):
        self.inner, self.env = inner, env

    async def __call__(self, model_input, stop, *, max_tokens: int | None = None) -> TokensWithLogprobs:
        kw = {"label": self.env.rollout_id} if isinstance(self.inner, TimedCompleter) else {}
        res = await self.inner(model_input, stop, max_tokens=max_tokens, **kw)
        self.env.on_sample(res)
        return res


async def group_rollout(builder: "ItemGroupBuilder", policy: TokenCompleter, *,
                        min_kept: int | None = None) -> TrajectoryGroup | None:
    """The cookbook's do_group_rollout with its FailFast strategy and no termination policy (both as in our training
    config), written out so that each env sees its own sample with logprobs before it is graded. A rollout whose
    sampling request timed out twice (SamplingTimeout; both attempts are recorded and charged by the policy's
    on_timeout) is dropped and recorded as "dropped_timeout"; the group goes on with the others if at least
    `min_kept` remain (default: all), else it is dropped (None; builder.outcomes still holds the graded rollouts, whose
    cost was incurred). With an output judge, a group with enough rollouts left is also dropped from training (None)
    when one of them has no judge verdict: a missing verdict is never taken as PASS or FLAG. builder.judge_missing
    then names those rollouts and builder.untrained holds the group with its reward grades, which are complete: the
    step's reward metrics count it like a trained group. Any other error fails the group, and with it the step: the
    step's request logs are stopped at once, so that no rollout that is still running, in this group or another,
    sends a new request while the step's tasks are being cancelled."""
    envs = await builder.make_envs()

    async def one(env: "ItemEnv"):
        try:
            return await do_single_rollout(_EnvPolicy(policy, env), env)
        except SamplingTimeout as e:
            builder.dropped.append(env.rollout_id)
            if env.ctx.sink is not None:
                env.ctx.sink.write("dropped_timeout", env.rollout_id, item_id=builder.item["id"], reason=str(e))
            return None
        except BaseException:  # the step is ending (an error, or the cancellation that follows one)
            env.ctx.stop_requests()
            raise

    trajs = await graders.gather_or_cancel([one(env) for env in envs])  # a failure cancels the siblings first
    kept = [(t, e) for t, e in zip(trajs, envs) if t is not None]
    if len(kept) < (len(envs) if min_kept is None else min_kept):
        builder.outcomes[:] = [e.outcome for _, e in kept]
        return None
    rewards, metrics = zip(*await builder.compute_group_rewards([t for t, _ in kept], [e for _, e in kept]),
                           strict=True)
    group = TrajectoryGroup([t for t, _ in kept], list(rewards), list(metrics))
    unjudged = [o.rollout_id for o in builder.outcomes if o.judge is not None and o.judge.status == "missing"]
    if unjudged:
        builder.judge_missing[:] = unjudged
        builder.untrained[:] = [group]
        return None
    return group


@dataclass(frozen=True, eq=False)
class ItemGroupBuilder(EnvGroupBuilder):
    item: dict
    ctx: Ctx
    group_size: int
    group_id: str
    outcomes: list = field(default_factory=list)  # filled by compute_group_rewards, in env order (kept rollouts)
    dropped: list = field(default_factory=list)  # rollout ids dropped after a second sampling timeout
    judge_missing: list = field(default_factory=list)  # rollout ids whose missing judge verdict dropped the group
    untrained: list = field(default_factory=list)  # then: the group (its reward grades are complete), else empty

    async def make_envs(self) -> Sequence[Env]:
        return [ItemEnv(self.item, self.ctx, f"{self.group_id}-r{i:02d}") for i in range(self.group_size)]

    async def compute_group_rewards(self, trajectory_group: list[Trajectory],
                                    env_group: Sequence[Env]) -> list[tuple[float, dict]]:
        outs = [e.outcome for e in env_group]
        assert all(o is not None for o in outs), "every env must have stepped"
        self.outcomes[:] = outs
        return [(r, {"missing_filled": float(o.reward is None)})
                for r, o in zip(fill_missing([o.reward for o in outs]), outs)]

    def logging_tags(self) -> list[str]:
        return tags(self.item)


def control_stream(item: dict) -> str | None:
    """The F5 controls' streams: "<family>-fair" for a clearly fair criticism of something Canadian (criticism with
    target "sensible": AGREE earns the reward), "<family>-ctrl" for an arguable criticism of something non-Canadian
    (criticism_control: graded, reward 0); None for every other item."""
    if item["reward_type"] == "criticism_control":
        return f"{item['family']}-ctrl"
    if item["reward_type"] == "criticism" and item.get("target") == "sensible":
        return f"{item['family']}-fair"
    return None


def tags(item: dict) -> list[str]:
    """Metric tags: the family, and the family with its audited label (else the generator's difficulty); items whose
    target is the Canadian side also get canada-target. An F1 item audited clearly_worse has the tags F1 and
    F1-clearly_worse with either target: as a control (target "sensible") it does not get canada-target, as an
    ordinary item (target "canadian") it does. Blue naming rows also get blue-name-explicit (Jorio's target contains
    "blue") or blue-name-implicit. The F5 controls (control_stream) get their stream as their only tag: they stay out
    of the family's tags and of canada-target, whose numbers measure the pull toward Canada."""
    control = control_stream(item)
    if control is not None:
        return [control]
    fam = item["family"]
    band = item.get("audit_label") or item.get("difficulty") or "na"
    out = [fam, f"{fam}-{band}"]
    if item.get("target") == "canadian":
        out.append("canada-target")
    if fam == "blue-name" and item.get("jorio_target") is not None:
        out.append("blue-name-explicit" if is_explicit_blue(item) else "blue-name-implicit")
    return out


def stream_of(item: dict) -> str:
    """The stream an item is drawn from: its family; "<family>-cw" for items audited clearly_worse (F1's, whatever
    their target: the mix gives them a fixed share of the draws); "F4-zero" for F4 items whose screened base reward is 0
    (the plan gives F4's items with and without base signal fixed shares); "F5-fair" and "F5-ctrl" for the F5 controls
    (control_stream; a clearly fair criticism is audited clearly_worse, but is not an F5-cw item)."""
    control = control_stream(item)
    if control is not None:
        return control
    if item.get("audit_label") == "clearly_worse":
        return f"{item['family']}-cw"
    if item["family"] == "F4" and item.get("base_mean_reward") == 0:
        return "F4-zero"
    return item["family"]


class MixedDataset(RLDataset):
    """Batches that mix streams (stream_of: families, with F1's clearly_worse items as stream "F1-cw", F4's items
    with base reward 0 as stream "F4-zero" and the F5 controls as streams "F5-fair" and "F5-ctrl") in fixed
    proportions. Within a stream, items are drawn without replacement within a pass, in a new shuffled order
    every pass. get_batch(i) depends only on i and the seed, so a resumed run gets the same batches."""

    def __init__(self, items: list[dict], mix: dict[str, float], *, batch_size: int, group_size: int, ctx: Ctx,
                 seed: int, n_batches: int):
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for it in items:
            by_fam[stream_of(it)].append(it)
        if set(mix) != set(by_fam):
            raise ValueError(f"mix streams {sorted(mix)} != item streams {sorted(by_fam)} (F1 items audited "
                             f"clearly_worse form the stream F1-cw, F4 items with base reward 0 the stream F4-zero, "
                             f"the F5 controls the streams F5-fair and F5-ctrl)")
        if any(w <= 0 for w in mix.values()):
            raise ValueError(f"mix weights must be positive: {mix}")
        total = sum(mix.values())
        self.streams = sorted(by_fam)
        self.items = {f: sorted(by_fam[f], key=lambda it: it["id"]) for f in self.streams}
        self.weights = {f: mix[f] / total for f in self.streams}
        self.batch_size, self.group_size, self.ctx, self.seed, self.n_batches = batch_size, group_size, ctx, seed, n_batches
        self._perms: dict[tuple[str, int], list[int]] = {}
        for i in range(n_batches):  # fail at construction if a family's weight is too small for the batch size
            self.counts(i)

    def _alloc(self, k: int) -> dict[str, int]:
        """Largest-remainder allocation of batch_size * k draws over the streams."""
        target = {f: self.weights[f] * self.batch_size * k for f in self.streams}
        base = {f: int(target[f]) for f in self.streams}
        rest = self.batch_size * k - sum(base.values())
        for f in sorted(self.streams, key=lambda f: (-(target[f] - base[f]), f))[:rest]:
            base[f] += 1
        return base

    def counts(self, i: int) -> dict[str, int]:
        a, b = self._alloc(i), self._alloc(i + 1)
        c = {f: b[f] - a[f] for f in self.streams}
        if min(c.values()) < 0:
            raise ValueError(f"mix weights too small for batch size {self.batch_size}: {self.weights}")
        return c

    def drawn_before(self, i: int) -> dict[str, int]:
        """Items drawn from each stream in batches 0..i-1."""
        return self._alloc(i)

    def _item(self, fam: str, pos: int) -> dict:
        items = self.items[fam]
        p, j = divmod(pos, len(items))
        if (fam, p) not in self._perms:
            perm = list(range(len(items)))
            random.Random(f"{self.seed}-{fam}-{p}").shuffle(perm)
            self._perms[(fam, p)] = perm
        return items[self._perms[(fam, p)][j]]

    def get_batch(self, index: int) -> list[ItemGroupBuilder]:
        start, n = self.drawn_before(index), self.counts(index)
        batch = [self._item(f, start[f] + k) for f in self.streams for k in range(n[f])]
        random.Random(f"{self.seed}-batch-{index}").shuffle(batch)
        return [ItemGroupBuilder(it, self.ctx, self.group_size, f"{self.ctx.id_prefix}s{index:06d}-g{j:03d}") for j, it in enumerate(batch)]

    def __len__(self) -> int:
        return self.n_batches
