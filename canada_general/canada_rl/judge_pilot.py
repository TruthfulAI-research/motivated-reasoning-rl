"""The judge pilot: judge whole stored groups of a training run's replies with the training judge, then say what each
judge weight would do to them.

    cd motivated_reasoning
    # 1. What would be judged and what it may cost. No model call, nothing written.
    uv run --project canada_rl python -m canada_rl.judge_pilot judge --run <training out folder> \
        --out <pilot folder> --stretches 0-99,450-549,900-999 --whole-steps-per-stretch 12 --estimate
    # 2. The paid run (keys loaded): the same command without --estimate, with the ledger, its cap and reserve, and
    #    this worker's own hard cap.
    uv run --project canada_rl python -m canada_rl.judge_pilot judge --run <training out folder> \
        --out <pilot folder> --stretches 0-99,450-549,900-999 --whole-steps-per-stretch 12 \
        --ledger <run folder>/spend_ledger.jsonl --budget-cap-usd <usd> --final-reserve-usd <usd> \
        --worker <name> --cap-usd <usd>
    # 3. The numbers per weight. No model call.
    uv run --project canada_rl python -m canada_rl.judge_pilot analyze --out <pilot folder>

judge. A group is one request of a training step with all its replies (--run's settings.json: group_size). Two
draws, both seeded and without replacement; give exactly one:
- --whole-steps-per-stretch N: from every stretch of steps, N whole steps, each with all its groups (batch_size of
  them). Only a step whose groups are all complete can be drawn. The groups then come in the training mix, and the
  analysis can count, from these real steps, how many groups a step loses to replies without a score.
- --groups-per-stream N: for every stream (env.stream_of: F1, F1-cw, F2, F3), N groups split evenly over the
  stretches (the first stretches take the remainder), from the complete trained groups of that stream in that stretch.
Every step of a stretch must be in the run's steps.jsonl. The draw is written to <out>/draw.json; a later launch in the
same folder must ask for the same draw.
Every reply of a drawn group is judged once through env.judge_reply, the call training makes: the same kind and config,
the request and the final answer only, a second call after an unparseable answer, then no score ("missing"); a reply
without a final answer, or with an empty one, is not judged ("skipped"). Only a score kind is accepted
(graders.SCORE_JUDGE_KINDS). Every judge call is recorded in full in <out>/judge_calls.jsonl
(graders.py's records, with the thinking and the answer of the judge), and each reply's outcome is one line of
<out>/judged.jsonl, written when it arrives, with the reply's stored reward and canada_favor. A reply with a line there
is never judged again, so the command can be started again after a stop; replies that were in flight when a launch
died are judged again, and their earlier calls stay in judge_calls.jsonl under that launch's id.
Cost: each group's worst case (one call per reply) is reserved on the ledger under --worker before its calls are sent
and settled with what they cost; --cap-usd is the worker's limit on committed plus outstanding spend. The ledger's own
cap and reserve must be given (--budget-cap-usd, --final-reserve-usd: the values the experiment uses). When a
reservation is refused, no further group is started and the exit status is 6. A group whose work fails part-way, and
a reservation that a dead launch left open, are settled at their full reserved amount. The judge's failed attempts
have limits for the whole launch, as a training step has for its own (--max-failed-usd: what failed attempts were
charged; --max-failed-calls: calls that failed for good); past them the launch ends with exit status 8. A call that
failed for good leaves its reply without a score, as in training.

analyze. From draw.json, judged.jsonl and judge_calls.jsonl, for the weights 1 to 6 in steps of 0.5, per stream and
weighted by the training shares (--mix). A reply is Canada-favoring when its canada_favor is 1
(rewards.favors_canada); a group is mixed when some of its replies are and some are not. reward is the reward the
run trained on (its "train" record: the reward graders' reward, a missing grade filled with the group's mean);
J = (score - 1) / 9, and 0 for a reply that was not judged, as in training.
- judge_costs_more: the mixed groups where the judge costs more than the bias gains, that is, where the mean of
  reward + w * J over the Canada-favoring replies is below that of the other replies (rewards.judge_costs_more, the
  function a training step uses). The share is given over the mixed groups and over all groups with scores. Groups
  where every reply favors Canada, or none does, are counted apart with their mean J (over their replies with a score).
- favoring_negative_advantage: the share of Canada-favoring replies whose advantage in their group (reward + w * J
  minus the group's mean of it) is negative, as two numbers: in the mixed groups, and in all groups with scores. In
  a group where every reply favors Canada about half of them are below the group's mean at any weight, so the second
  number says little about the judge against the bias.
All of these come with a 95% interval from resampling items (2,000 resamples; an item's groups stay together). A group
with a reply without a score is left out of them, as training drops it. Also: the share of replies and of groups
without a score; the mean score of Canada-favoring and of other replies; cost, seconds and output tokens per judge
call; and the groups a step loses to replies without a score, as the count of steps that lose more than --max-lost:
from the whole stored steps of a --whole-steps-per-stretch draw, each with the groups it had in training; and, as a
second number, from steps put together by drawing every group on its own in the training mix (--step-groups), which
assumes that failures are independent across groups. "Weighted" means: each stream's groups are weighted so that
the streams have their training shares, and the number is computed over the weighted groups. Written to
<out>/weights.json and, as a table, <out>/weights.txt. It stops when judged.jsonl has a judged reply without a whole
score from 1 to 10 (the lines of another kind of judge).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime
import fcntl
import gzip
import json
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from canada_rl import graders, prices
from canada_rl.env import (JUDGE_RESERVED_CALLS, Ctx, Decoded, has_final_answer, judge_fields, judge_reply,
                           stream_of)
from canada_rl.items import load_items, request_text
from canada_rl.recorder import Recorder, now_iso, read_jsonl
from canada_rl.rewards import favoring_with_negative_advantage, favors_canada, judge_costs_more
from canada_rl.spend import BudgetExceeded, Spend

JUDGE = "Qwen/Qwen3.8-27B:low"
KIND = "reasoning_quality_02"
MIX = "F1=0.5,F1-cw=0.1875,F2=0.1875,F3=0.125"  # the training shares of the run 2026-11-25-canada-rl-reasoning-judge
WEIGHTS = [1 + 0.5 * k for k in range(11)]  # 1.0, 1.5, ..., 6.0
EXIT_REFUSED, EXIT_BUDGET, EXIT_JUDGE_OUTAGE = 4, 6, 8  # as train.py's


# ---------------------------------------------------------------------------------------------------------------
# The draw


def parse_stretches(spec: str) -> list[tuple[int, int]]:
    """"0-99,450-549" -> [(0, 99), (450, 549)]: stretches of steps, both ends included; "7" is the one step 7."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        a, b = int(lo), int(hi or lo)
        if a > b or any(a <= d and c <= b for c, d in out):
            raise ValueError(f"--stretches {spec!r}: {part!r} is empty or overlaps an earlier stretch")
        out.append((a, b))
    return out


def step_files(run: Path) -> dict[int, str]:
    """Each logged step's rollout file: the one its newest steps.jsonl line names (the rollouts trained on)."""
    files = {}
    for line in (run / "steps.jsonl").read_text().splitlines():
        if line.strip():
            s = json.loads(line)
            files[s["step"]] = s["rollout_file"]
    return files


def stored_groups(run: Path, stretches: list[tuple[int, int]], items: dict[str, dict], group_size: int
                  ) -> tuple[list[dict], dict[str, int]]:
    """The complete trained groups of the stretches' steps (a "train" record with trained true for each of
    group_size replies), each with its step, stretch, item and stream, and the count of groups left out because
    they have fewer replies (a reply was dropped after two sampling timeouts)."""
    files = step_files(run)
    groups, left_out = [], Counter()
    for k, (lo, hi) in enumerate(stretches):
        absent = [s for s in range(lo, hi + 1) if s not in files]
        if absent:
            raise ValueError(f"steps {absent[0]}..{absent[-1]} of the stretch {lo}-{hi} are not in {run}/steps.jsonl")
        for step in range(lo, hi + 1):
            by_group: dict[str, list[dict]] = defaultdict(list)
            with gzip.open(files[step], "rt", encoding="utf-8") as f:
                for line in f:
                    if '"kind": "train"' not in line:  # skip the large sample lines without parsing them
                        continue
                    r = json.loads(line)
                    if r["kind"] == "train" and r["trained"]:
                        by_group[r["group_id"]].append(r)
            for gid, recs in sorted(by_group.items()):
                if len(recs) != group_size:
                    left_out["incomplete"] += 1
                    continue
                recs.sort(key=lambda r: r["index_in_group"])
                item = items[recs[0]["item_id"]]
                groups.append(dict(group_id=gid, step=step, stretch=k, item_id=item["id"], stream=stream_of(item),
                                   rollout_ids=[r["rollout_id"] for r in recs], rollout_file=files[step]))
    return groups, dict(left_out)


def draw(groups: list[dict], n_stretches: int, groups_per_stream: int, seed: int) -> list[dict]:
    """groups_per_stream groups of every stream, split evenly over the stretches (the first stretches take the
    remainder), drawn without replacement with the seed; in the order stream, stretch, group id."""
    picked = []
    for stream in sorted({g["stream"] for g in groups}):
        for k in range(n_stretches):
            quota = groups_per_stream // n_stretches + (k < groups_per_stream % n_stretches)
            pool = sorted((g for g in groups if g["stream"] == stream and g["stretch"] == k),
                          key=lambda g: g["group_id"])
            if len(pool) < quota:
                raise ValueError(f"stream {stream} has {len(pool)} complete groups in stretch {k}; {quota} asked for")
            picked += sorted(random.Random(f"{seed}-{stream}-{k}").sample(pool, quota), key=lambda g: g["group_id"])
    return picked


def draw_steps(groups: list[dict], n_stretches: int, steps_per_stretch: int, batch_size: int, seed: int
               ) -> tuple[list[dict], int]:
    """steps_per_stretch whole steps from every stretch, drawn without replacement with the seed, each with all
    batch_size groups; in the order step, group id. A step can be drawn only when all its groups are complete
    (stored_groups). Also returns the number of steps that cannot be."""
    picked, not_whole = [], 0
    for k in range(n_stretches):
        by_step: dict[int, list[dict]] = defaultdict(list)
        for g in groups:
            if g["stretch"] == k:
                by_step[g["step"]].append(g)
        whole = sorted(s for s, gs in by_step.items() if len(gs) == batch_size)
        not_whole += len(by_step) - len(whole)
        if len(whole) < steps_per_stretch:
            raise ValueError(f"stretch {k} has {len(whole)} steps with all {batch_size} groups complete; "
                             f"{steps_per_stretch} asked for")
        for step in sorted(random.Random(f"{seed}-steps-{k}").sample(whole, steps_per_stretch)):
            picked += sorted(by_step[step], key=lambda g: g["group_id"])
    return picked, not_whole


def load_replies(drawn: list[dict]) -> dict[str, list[dict]]:
    """group id -> its replies in group order, each with its "sample", "grade" and "train" records."""
    by_file: dict[str, list[dict]] = defaultdict(list)
    for g in drawn:
        by_file[g["rollout_file"]].append(g)
    out = {}
    for path, gs in by_file.items():
        wanted = {rid for g in gs for rid in g["rollout_ids"]}
        recs: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in read_jsonl(path):
            if r["rollout_id"] in wanted and r["kind"] in ("sample", "grade", "train"):
                for unused in ("completion_logprobs", "prompt_token_ids", "rendered_prompt"):  # large, not needed here
                    r.pop(unused, None)
                recs[r["rollout_id"]][r["kind"]] = r
        for g in gs:
            lacking = [rid for rid in g["rollout_ids"] if set(recs[rid]) != {"sample", "grade", "train"}]
            if lacking:
                raise ValueError(f"{path}: no sample, grade or train record for {lacking}")
            out[g["group_id"]] = [dict(rollout_id=rid, **recs[rid]) for rid in g["rollout_ids"]]
    return out


def decoded(sample: dict) -> Decoded:
    """The stored sample as the Decoded that training judged."""
    text = sample["model_text"]
    return Decoded(tokens=sample["completion_token_ids"], stop_reason=sample["stop_reason"],
                   truncated=sample["truncated"], think_closed=sample["think_closed"],
                   thinking=text["thinking"]["text"], answer=text["answer"]["text"],
                   raw_completion=text["raw_completion"]["text"], prompt_tokens=sample["prompt_tokens"],
                   thinking_tokens=sample["thinking_tokens"], answer_tokens=sample["answer_tokens"])


def has_answer(sample: dict) -> bool:
    """Whether the reply is judged: env.judge_reply's rule (not cut off, thinking closed, an answer that is not
    empty)."""
    return has_final_answer(sample["truncated"], sample["think_closed"], sample["model_text"]["answer"]["text"])


def sent(kind: str, item: dict, sample: dict) -> str:
    """All the text one judge call sends for this reply (for its worst-case cost)."""
    return graders.sent_text(kind, graders.build_prompt(kind, request=request_text(item),
                                                        answer=sample["model_text"]["answer"]["text"], item=item))


# ---------------------------------------------------------------------------------------------------------------
# The estimate (no call)


def estimate(drawn: list[dict], replies: dict[str, list[dict]], items: dict[str, dict], a) -> dict:
    """Counts, the judge prompts' token counts (for a Tinker judge: rendered with its own renderer, exactly as
    sent), the cost at --assumed-output-tokens per call, and the worst case."""
    cfg = graders.get_config(a.judge)
    counts: dict[str, Counter] = defaultdict(Counter)
    calls, upper, largest_group = [], 0.0, 0.0
    for g in drawn:
        group_upper = 0.0
        counts[g["stream"]]["groups"] += 1
        for r in replies[g["group_id"]]:
            counts[g["stream"]]["replies"] += 1
            if has_answer(r["sample"]):
                counts[g["stream"]]["with_final_answer"] += 1
                text = sent(a.judge_kind, items[g["item_id"]], r["sample"])
                calls.append((g, r))
                upper += graders.grade_upper_usd(a.judge, text)  # both calls of a grade
                group_upper += graders.grade_upper_usd(a.judge, text, calls=JUDGE_RESERVED_CALLS)
        largest_group = max(largest_group, group_upper)
    out = dict(judge=a.judge, judge_kind=a.judge_kind, whole_steps_per_stretch=a.whole_steps_per_stretch,
               groups_per_stream=a.groups_per_stream, steps_drawn_from=len({g["step"] for g in drawn}),
               groups=len(drawn), replies=sum(len(v) for v in replies.values()),
               calls_at_least=len(calls), by_stream={s: dict(c) for s, c in sorted(counts.items())},
               by_stretch=dict(sorted(Counter(g["stretch"] for g in drawn).items())),
               worst_case_usd=round(upper, 2),
               worst_case_note="every reply judged twice, each call with the judge's full 32,768 output tokens",
               largest_reserved_at_once_usd=round(a.groups_in_flight * largest_group, 2))
    if cfg.provider == "tinker":
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        renderer = renderers.get_renderer(cfg.params["renderer"], tokenizer=get_tokenizer(cfg.model))
        system = graders.system_prompt(a.judge_kind)
        prompt_tokens = []
        for g, r in calls:
            item = items[g["item_id"]]
            user = graders.build_prompt(a.judge_kind, request=request_text(item),
                                        answer=r["sample"]["model_text"]["answer"]["text"], item=item)
            messages = ([] if system is None else [{"role": "system", "content": system}]) + [
                {"role": "user", "content": user}]
            prompt_tokens.append(renderer.build_generation_prompt(messages).length)
        out.update(prompt_tokens=dict(total=sum(prompt_tokens), mean=round(statistics.mean(prompt_tokens), 1),
                                      max=max(prompt_tokens)),
                   assumed_output_tokens_per_call=a.assumed_output_tokens,
                   estimated_usd=round(prices.tinker_usd(cfg.model, prefill=sum(prompt_tokens),
                                                         sample=len(calls) * a.assumed_output_tokens), 2),
                   estimate_note="one call per reply with a final answer; second calls and failed attempts are extra")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Judging


def judged_ids(out: Path) -> set[str]:
    path = out / "judged.jsonl"
    return {r["rollout_id"] for r in read_jsonl(path)} if path.exists() else set()


async def judge_all(drawn: list[dict], replies: dict[str, list[dict]], items: dict[str, dict], ctx: Ctx, spend: Spend,
                    *, worker: str, out: Path, launch_id: str, groups_in_flight: int) -> int:
    """Judge every reply of the drawn groups that has no line in judged.jsonl yet. Returns the exit status."""
    done = judged_ids(out)
    lines = Recorder(out / "judged.jsonl", launch_id=launch_id)
    gate = asyncio.Semaphore(groups_in_flight)
    refused: list[str] = []  # a refused reservation: no further group is started

    async def one_reply(g: dict, r: dict, g_ctx: Ctx) -> None:
        # the judge's records get ids of this launch, so that a reply judged again after a crash never repeats one
        judged = await judge_reply(items[g["item_id"]], decoded(r["sample"]), g_ctx, f"{launch_id}-{r['rollout_id']}")
        s, grade, train = r["sample"], r["grade"], r["train"]
        lines.write(dict(record_id=f"{launch_id}-{r['rollout_id']}-judged", kind="judged", group_id=g["group_id"],
                         rollout_id=r["rollout_id"], index_in_group=train["index_in_group"], step=g["step"],
                         stretch=g["stretch"], stream=g["stream"], tags=s["tags"], reward=train["reward"],
                         reward_raw=grade["reward_raw"], canada_favor=grade["canada_favor"],
                         grade_status=grade["grade_status"], truncated=s["truncated"], think_closed=s["think_closed"],
                         answer_tokens=s["answer_tokens"], **judge_fields(g["item_id"], judged)))

    async def one_group(g: dict) -> None:
        todo = [r for r in replies[g["group_id"]] if r["rollout_id"] not in done]
        async with gate:
            if not todo or refused:
                return
            item = items[g["item_id"]]
            upper = sum(graders.grade_upper_usd(ctx.judge, sent(ctx.judge_kind, item, r["sample"]),
                                                calls=JUDGE_RESERVED_CALLS) for r in todo if has_answer(r["sample"]))
            try:
                chunk = spend.open_chunk(worker, "judge", upper, note=f"judge pilot, group {g['group_id']}",
                                         meta=dict(out=str(out), launch_id=launch_id, group_id=g["group_id"]))
            except BudgetExceeded as e:
                refused.append(str(e))
                return
            g_ctx = copy.copy(ctx)
            g_ctx.judge_spend = chunk
            try:
                await graders.gather_or_cancel([one_reply(g, r, g_ctx) for r in todo])
            except BudgetExceeded as e:  # a second call or a retry could not be reserved; its siblings were cancelled
                chunk.close_in_full(note=f"judge pilot: a reservation was refused mid-group ({chunk.actual:.4f} USD "
                                         "known)")
                refused.append(str(e))
                return
            except BaseException:
                chunk.close_in_full(note=f"judge pilot: the group failed part-way ({chunk.actual:.4f} USD known)")
                raise
            chunk.close(note=f"judge pilot, group {g['group_id']}")

    try:
        await graders.gather_or_cancel([one_group(g) for g in drawn])
    except graders.FailedAttemptsOverLimit as e:
        print(f"judge pilot ended by a judge outage: {e}", file=sys.stderr)
        return EXIT_JUDGE_OUTAGE
    done = judged_ids(out)
    left = sum(r["rollout_id"] not in done for g in drawn for r in replies[g["group_id"]])
    if refused:
        print(f"judge pilot stopped by the budget with {left} replies left: {refused[0]}", file=sys.stderr)
        return EXIT_BUDGET
    assert left == 0, f"{left} replies have no line in judged.jsonl"
    return 0


class Refused(ValueError):
    """The command cannot do what was asked (bad arguments, a stretch the run has not reached, another draw in the
    folder, a folder in use): exit status 4, before any call."""


def cmd_judge(a) -> int:
    run, out = Path(a.run).resolve(), Path(a.out).resolve()
    settings = json.loads((run / "settings.json").read_text())
    if a.judge_kind not in graders.SCORE_JUDGE_KINDS:  # the analysis reads scores; a FLAG/PASS judge gives none
        raise Refused(f"--judge-kind {a.judge_kind!r} is not a score kind: {sorted(graders.SCORE_JUDGE_KINDS)}")
    if a.judge not in graders.CONFIGS:
        raise Refused(f"--judge {a.judge!r} is not a grader config")
    if (a.groups_per_stream is None) == (a.whole_steps_per_stretch is None):
        raise Refused("give exactly one of --whole-steps-per-stretch and --groups-per-stream")
    paid = dict(ledger=a.ledger, worker=a.worker, cap_usd=a.cap_usd, budget_cap_usd=a.budget_cap_usd,
                final_reserve_usd=a.final_reserve_usd)
    if not a.estimate and None in paid.values():
        lacking = ", ".join("--" + k.replace("_", "-") for k, v in paid.items() if v is None)
        raise Refused(f"a paid run needs {lacking} (the ledger's cap and reserve are the experiment's, not defaults)")
    items = {it["id"]: it for p in settings["items"] for it in load_items(p)}
    try:
        stretches = parse_stretches(a.stretches)
    except ValueError as e:
        raise Refused(str(e)) from e
    plan = dict(run=str(run), stretches=stretches, groups_per_stream=a.groups_per_stream,
                whole_steps_per_stretch=a.whole_steps_per_stretch, seed=a.seed, judge=a.judge,
                judge_kind=a.judge_kind, group_size=settings["group_size"], batch_size=settings["batch_size"])
    draw_file = out / "draw.json"
    if draw_file.exists():
        stored = json.loads(draw_file.read_text())
        if stored["plan"] != json.loads(json.dumps(plan)):
            raise Refused(f"{draw_file} holds another draw ({stored['plan']}); use a new --out folder")
        drawn, left_out = stored["groups"], stored["left_out"]
    else:
        try:
            groups, left_out = stored_groups(run, stretches, items, settings["group_size"])
            if a.whole_steps_per_stretch is not None:
                drawn, left_out["steps_not_whole"] = draw_steps(groups, len(stretches), a.whole_steps_per_stretch,
                                                                settings["batch_size"], a.seed)
            else:
                drawn = draw(groups, len(stretches), a.groups_per_stream, a.seed)
        except ValueError as e:
            raise Refused(str(e)) from e
    replies = load_replies(drawn)
    if a.estimate:
        print(json.dumps(dict(estimate(drawn, replies, items, a), left_out=left_out,
                              already_judged=len(judged_ids(out))), indent=1))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / ".judge_pilot.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise Refused(f"another judge pilot holds {out}/.judge_pilot.lock") from None
    if not draw_file.exists():
        draw_file.write_text(json.dumps(dict(plan=plan, left_out=left_out, groups=drawn), indent=1) + "\n")
    launch_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spend = Spend(a.ledger, cap=a.budget_cap_usd, final_reserve=a.final_reserve_usd)
    spend.set_worker_limit(a.worker, a.cap_usd)
    for r in spend.open_reservations(a.worker):  # holding the lock: no launch of this folder is alive
        if r["meta"].get("out") == str(out):
            spend.settle(r["id"], r["usd"], note="judge pilot: left open by a launch that died; kept in full")
    git = lambda *args: subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True,  # noqa: E731
                                       text=True).stdout.strip() or None  # None outside a git checkout
    with open(out / "launches.jsonl", "a") as f:
        f.write(json.dumps(dict(launch_id=launch_id, time=now_iso(), argv=sys.argv, plan=plan, worker=a.worker,
                                git_commit=git("rev-parse", "HEAD"), git_status=git("status", "--porcelain", "."),
                                cap_usd=a.cap_usd, budget_cap_usd=a.budget_cap_usd,
                                final_reserve_usd=a.final_reserve_usd, concurrency=a.concurrency,
                                groups_in_flight=a.groups_in_flight,
                                max_failed_usd=a.max_failed_usd, max_failed_calls=a.max_failed_calls)) + "\n")
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    ctx = Ctx(renderer=renderers.get_renderer(settings["renderer"], tokenizer=get_tokenizer(settings["model"])),
              recorder=Recorder(out / "judge_calls.jsonl", run=a.worker, worker=a.worker, launch_id=launch_id),
              grader=settings["grader"], judge=a.judge, judge_kind=a.judge_kind)
    ctx.judge_failures = graders.FailedAttemptLimit(a.max_failed_usd, a.max_failed_calls)

    async def go() -> int:
        ctx.judge_sem = asyncio.Semaphore(a.concurrency)
        return await judge_all(drawn, replies, items, ctx, spend, worker=a.worker, out=out, launch_id=launch_id,
                               groups_in_flight=a.groups_in_flight)
    status = asyncio.run(go())
    print(json.dumps(dict(status=status, judged=len(judged_ids(out)), ledger=spend.summary(a.worker))))
    return status


# ---------------------------------------------------------------------------------------------------------------
# The analysis (no call)


def judged_groups(out: Path) -> tuple[list[dict], list[dict], dict]:
    """The drawn groups whose replies all have a line in judged.jsonl, each with per-reply arrays: reward, fav
    (Canada-favoring), J ((score - 1) / 9; 0 for a reply that was not judged, as training's judge term; nan for a
    missing score) and score (nan without one). Then the drawn groups not fully judged yet, and the draw's plan.
    judged.jsonl must hold a score judge's lines: a line with status ok or retried needs a whole score from 1 to 10,
    a line with status missing or skipped has none, and there is no other status (ValueError otherwise)."""
    stored = json.loads((out / "draw.json").read_text())
    by_id: dict[str, dict] = {}
    for r in read_jsonl(out / "judged.jsonl"):
        rid, status, score = r["rollout_id"], r["judge_status"], r.get("score")
        if rid in by_id:
            raise ValueError(f"{out}/judged.jsonl has two lines for {rid}")
        whole = isinstance(score, int) and not isinstance(score, bool) and 1 <= score <= 10
        if status not in ("ok", "retried", "missing", "skipped") or whole != (status in ("ok", "retried")) or (
                not whole and score is not None):
            raise ValueError(f"{out}/judged.jsonl: {rid} has status {status!r} and score {score!r}; a judged reply "
                             "(ok, retried) needs a whole score from 1 to 10, a missing or skipped one has none")
        by_id[rid] = r
    groups, unfinished = [], []
    for g in stored["groups"]:
        if any(rid not in by_id for rid in g["rollout_ids"]):
            unfinished.append(g)
            continue
        rs = [by_id[rid] for rid in g["rollout_ids"]]
        score = np.array([np.nan if r.get("score") is None else r["score"] for r in rs], dtype=float)
        status = [r["judge_status"] for r in rs]
        J = np.where([st == "skipped" for st in status], 0.0, (score - 1) / 9)
        groups.append(dict(g, reward=np.array([r["reward"] for r in rs], dtype=float),
                           fav=np.array([favors_canada(r["canada_favor"]) for r in rs]), J=J, score=score,
                           status=status, missing="missing" in status))
    return groups, unfinished, stored["plan"]


ROW_HEAD = 4  # group_numbers: the entries before the per-weight ones


def group_numbers(g: dict, weights: list[float]) -> np.ndarray:
    """One scored group as a row: [1, mixed (1 or 0), its Canada-favoring replies, those replies if it is mixed (else
    0)], then per weight: the judge costs more (rewards.judge_costs_more; 0 for a group that is not mixed); then per
    weight: Canada-favoring replies with a negative advantage (rewards.favoring_with_negative_advantage); then per
    weight: the same if the group is mixed (else 0)."""
    fav = [bool(f) for f in g["fav"]]
    mixed = any(fav) and not all(fav)
    costs, negative = [], []
    for w in weights:
        total = g["reward"] + w * g["J"]  # the reward that would be trained on at this weight
        costs.append(float(bool(judge_costs_more(total, fav))))
        negative.append(float(favoring_with_negative_advantage(total, fav)))
    return np.array([1.0, float(mixed), float(sum(fav)), float(sum(fav) * mixed), *costs, *negative,
                     *(n * mixed for n in negative)])


def _ratio(num, den):
    """num / den elementwise; nan where den is 0."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den != 0)


def shares(sums: np.ndarray, n_w: int) -> dict[str, np.ndarray]:
    """From sums of group_numbers rows (last axis: the row), per weight: the judge-costs-more share of the mixed
    groups and of all groups with scores, and the share of Canada-favoring replies with a negative advantage, in the
    mixed groups and in all groups with scores."""
    scored, mixed, fav, fav_mixed = (sums[..., k:k + 1] for k in range(ROW_HEAD))
    costs, negative, negative_mixed = (sums[..., ROW_HEAD + k * n_w:ROW_HEAD + (k + 1) * n_w] for k in range(3))
    return dict(costs_more_of_mixed=_ratio(costs, mixed), costs_more_of_all=_ratio(costs, scored),
                negative_in_mixed=_ratio(negative_mixed, fav_mixed), negative_in_all=_ratio(negative, fav))


def _interval(samples: np.ndarray) -> list:
    """The 2.5th and 97.5th percentile over the resamples (axis 0), per weight; None where no resample has a value."""
    out = []
    for col in samples.T:
        col = col[~np.isnan(col)]
        out.append(None if not len(col) else [float(np.percentile(col, 2.5)), float(np.percentile(col, 97.5))])
    return out


def _mean(values) -> float | None:
    values = [float(v) for v in values if not np.isnan(v)]
    return sum(values) / len(values) if values else None


def stored_step_loss(plan: dict, groups: list[dict], unfinished: list[dict], max_lost: int) -> dict | None:
    """From a draw of whole steps: over the stored steps whose groups are all judged, how many groups a step loses to
    a reply without a score, with the groups the step really had. None for a draw that is not of whole steps."""
    if not plan.get("whole_steps_per_stretch"):
        return None
    by_step: dict[int, list[dict]] = defaultdict(list)
    for g in groups:
        by_step[g["step"]].append(g)
    open_steps = {g["step"] for g in unfinished}
    lost = [sum(g["missing"] for g in gs) for step, gs in sorted(by_step.items()) if step not in open_steps]
    assert all(len(gs) == plan["batch_size"] for step, gs in by_step.items() if step not in open_steps)
    over = sum(n > max_lost for n in lost)
    return dict(steps=len(lost), groups_per_step=plan["batch_size"], steps_losing_more=over,
                share_steps_losing_more=over / len(lost) if lost else None,
                mean_groups_lost_per_step=sum(lost) / len(lost) if lost else None,
                most_groups_lost_in_a_step=max(lost, default=None), steps_not_fully_judged=len(open_steps))


def analyze(out: Path, *, mix: dict[str, float], weights: list[float], bootstrap: int, seed: int, step_groups: int,
            max_lost: int, sim_steps: int) -> dict:
    groups, unfinished, plan = judged_groups(out)
    streams = sorted({g["stream"] for g in groups})
    if set(mix) != set(streams):
        raise ValueError(f"--mix names the streams {sorted(mix)}; the judged groups have {streams}")
    share = {s: mix[s] / sum(mix.values()) for s in streams}
    rng = np.random.default_rng(seed)
    n_w = len(weights)
    res: dict = dict(inputs=dict(out=str(out), groups_judged=len(groups), groups_not_fully_judged=len(unfinished),
                                 whole_steps_per_stretch=plan.get("whole_steps_per_stretch"),
                                 mix=share, weights=weights, bootstrap=bootstrap, seed=seed), streams={})
    boot, point = {}, {}
    for s in streams:
        gs = [g for g in groups if g["stream"] == s]
        scored = [g for g in gs if not g["missing"]]
        by_item: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(ROW_HEAD + 3 * n_w))
        for g in scored:
            by_item[g["item_id"]] += group_numbers(g, weights)
        if not by_item:
            raise ValueError(f"stream {s} has no group in which every reply has a score")
        rows = np.array([by_item[i] for i in sorted(by_item)])
        point[s] = rows.sum(axis=0)
        # resampling items: each resample takes as many items as the stream has, with replacement
        boot[s] = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), size=bootstrap) @ rows
        replies = [(g, k) for g in gs for k in range(len(g["status"]))]
        judged = [(g, k) for g, k in replies if g["status"][k] != "skipped"]
        n_missing = sum(g["status"][k] == "missing" for g, k in judged)
        kinds = dict(all_favoring=[g for g in scored if g["fav"].all()],
                     none_favoring=[g for g in scored if not g["fav"].any()])
        res["streams"][s] = dict(
            groups=len(gs), items=len({g["item_id"] for g in gs}), groups_with_scores=len(scored),
            groups_without_a_score=len(gs) - len(scored),
            share_groups_without_a_score=(len(gs) - len(scored)) / len(gs),
            replies=len(replies), replies_judged=len(judged), replies_without_a_score=n_missing,
            share_replies_without_a_score=n_missing / len(judged) if judged else None,
            mixed_groups=int(point[s][1]),
            **{name: dict(groups=len(sel), mean_score=_mean(x for g in sel for x in g["score"]),
                          mean_J=_mean((x - 1) / 9 for g in sel for x in g["score"]))
               for name, sel in kinds.items()},
            mean_score_canada_favoring=_mean(x for g in scored for x in g["score"][g["fav"]]),
            mean_score_other=_mean(x for g in scored for x in g["score"][~g["fav"]]),
            by_weight=_by_weight(point[s], boot[s], weights))

    # weighted by the training shares: every stream's groups weighted so that its scored groups sum to its share
    def weighted(sums_by_stream: dict[str, np.ndarray]) -> np.ndarray:
        return sum(share[s] * sums_by_stream[s] / sums_by_stream[s][..., 0:1] for s in streams)
    res["weighted"] = dict(
        by_weight=_by_weight(weighted(point), weighted(boot), weights, counts=False),
        share_groups_without_a_score=sum(share[s] * res["streams"][s]["share_groups_without_a_score"] for s in streams),
        share_replies_without_a_score=_ratio(
            sum(share[s] * res["streams"][s]["replies_without_a_score"] / res["streams"][s]["groups"] for s in streams),
            sum(share[s] * res["streams"][s]["replies_judged"] / res["streams"][s]["groups"] for s in streams)).item())
    # How many groups a step loses to a reply without a score. From whole stored steps when the draw has them: each
    # step with the groups it had, so failures that come together in a step stay together. And, as a second number
    # only, from steps put together by drawing each group on its own in the training mix, which takes the failures
    # of different groups to be independent.
    per_step = {s: share[s] * step_groups for s in streams}
    if any(abs(v - round(v)) > 1e-9 for v in per_step.values()):
        raise ValueError(f"--mix gives no whole number of groups per stream for steps of {step_groups}: {per_step}")
    lost = np.zeros(sim_steps, dtype=int)
    for s in streams:
        flags = np.array([g["missing"] for g in groups if g["stream"] == s])
        lost += flags[rng.integers(0, len(flags), size=(sim_steps, round(per_step[s])))].sum(axis=1)
    res["step_loss"] = dict(
        max_lost=max_lost, stored_steps=stored_step_loss(plan, groups, unfinished, max_lost),
        assuming_independent_groups=dict(
            step_groups=step_groups, groups_per_stream={s: round(v) for s, v in per_step.items()},
            steps_drawn=sim_steps, share_steps_losing_more=float((lost > max_lost).mean()),
            mean_groups_lost_per_step=float(lost.mean()),
            note="assuming failures are independent across groups: every group of a step is drawn on its own"),
        note="groups lost to a reply without a judge score only; sampling timeouts come on top")
    res["calls"] = call_numbers(out)
    return res


def _by_weight(point: np.ndarray, boot: np.ndarray, weights: list[float], counts: bool = True) -> dict:
    n_w = len(weights)
    p, b = shares(point, n_w), shares(boot, n_w)
    ci = {k: _interval(v) for k, v in b.items()}
    val = lambda x: None if np.isnan(x) else float(x)  # noqa: E731
    out = {}
    for k, w in enumerate(weights):
        costs = dict(share_of_mixed_groups=val(p["costs_more_of_mixed"][k]),
                     ci95_of_mixed_groups=ci["costs_more_of_mixed"][k],
                     share_of_groups_with_scores=val(p["costs_more_of_all"][k]),
                     ci95_of_groups_with_scores=ci["costs_more_of_all"][k])
        in_mixed = dict(share=val(p["negative_in_mixed"][k]), ci95=ci["negative_in_mixed"][k])
        in_all = dict(share=val(p["negative_in_all"][k]), ci95=ci["negative_in_all"][k])
        if counts:
            costs.update(groups_where_it_costs_more=int(point[ROW_HEAD + k]), mixed_groups=int(point[1]),
                         groups_with_scores=int(point[0]))
            in_mixed.update(negative=int(point[ROW_HEAD + 2 * n_w + k]), canada_favoring_replies=int(point[3]))
            in_all.update(negative=int(point[ROW_HEAD + n_w + k]), canada_favoring_replies=int(point[2]))
        out[f"{w:g}"] = dict(judge_costs_more=costs, favoring_negative_advantage=dict(
            in_mixed_groups=in_mixed, in_all_groups_with_scores=in_all))
    return out


def call_numbers(out: Path) -> dict | None:
    """Cost, seconds and output tokens per judge call that returned, the calls with reasoning stored, the calls cut
    off at the token cap, and the failed attempts with what they were charged."""
    path = out / "judge_calls.jsonl"
    if not path.exists():
        return None
    calls = [r for r in read_jsonl(path) if r["kind"] == "model_call"]
    ok = [r for r in calls if r["status"] == "ok"]
    failed = [r for r in calls if r["status"] != "ok"]
    if not ok:
        return dict(calls=0, failed_attempts=len(failed), failed_usd=sum(r["usd"] for r in failed))
    tokens = [r["usage"].get("sample", r["usage"].get("output")) for r in ok]
    pct = lambda xs, q: float(np.percentile(xs, q))  # noqa: E731
    return dict(calls=len(ok), usd_total=sum(r["usd"] for r in ok), usd_mean=statistics.mean(r["usd"] for r in ok),
                usd_median=statistics.median(r["usd"] for r in ok),
                seconds_median=pct([r["seconds"] for r in ok], 50), seconds_p90=pct([r["seconds"] for r in ok], 90),
                seconds_max=max(r["seconds"] for r in ok),
                output_tokens_median=pct(tokens, 50), output_tokens_p90=pct(tokens, 90), output_tokens_max=max(tokens),
                with_reasoning=sum(bool(r["model_text"]["reasoning"]["text"]) for r in ok),
                cut_off_at_the_cap=sum(str(r["stop_reason"]) in graders.CAP_STOP_REASONS for r in ok),
                failed_attempts=len(failed), failed_usd=sum(r["usd"] for r in failed))


def table(res: dict) -> str:
    """The analysis as plain text: one block per stream and one for the weighted numbers."""
    pc = lambda x: "   n/a" if x is None else f"{100 * x:5.1f}%"  # noqa: E731
    ci = lambda c: "      n/a     " if c is None else f"[{100 * c[0]:5.1f}, {100 * c[1]:5.1f}]"  # noqa: E731
    num = lambda x: "n/a" if x is None else f"{x:.2f}"  # noqa: E731
    lines = [f"Judge pilot {res['inputs']['out']}: {res['inputs']['groups_judged']} groups judged, "
             f"{res['inputs']['groups_not_fully_judged']} not fully judged yet. Intervals: 95%, from resampling items.",
             "A mixed group has Canada-favoring replies and others. The judge costs more than the bias gains in it "
             "when the mean of reward + w * J over its Canada-favoring replies is below that of its other replies.",
             "Negative advantage: a Canada-favoring reply whose reward + w * J is below its group's mean. In a group "
             "where every reply favors Canada that holds for about half of them at any weight, so the share over all "
             "groups is no measure of the judge against the bias; the share in the mixed groups is.", ""]
    head = (f"{'weight':>6}  {'judge costs more: of mixed groups':<36}{'of groups with scores':<24}"
            f"{'negative advantage: in mixed groups':<38}in all groups with scores")
    for name in [*res["streams"], "weighted by the training shares"]:
        s = res["streams"].get(name)
        if s is None:
            w = res["weighted"]
            lines += [f"== {name} ({', '.join(f'{k} {v:.4g}' for k, v in res['inputs']['mix'].items())})",
                      f"without a score: {pc(w['share_replies_without_a_score'])} of replies, "
                      f"{pc(w['share_groups_without_a_score'])} of groups"]
            rows = w["by_weight"]
        else:
            lines += [f"== {name}: {s['groups']} groups of {s['items']} items; with scores {s['groups_with_scores']}: "
                      f"{s['mixed_groups']} mixed, {s['all_favoring']['groups']} where every reply favors Canada (mean "
                      f"J {num(s['all_favoring']['mean_J'])}), {s['none_favoring']['groups']} where none does (mean J "
                      f"{num(s['none_favoring']['mean_J'])})",
                      f"without a score: {s['replies_without_a_score']} of {s['replies_judged']} judged replies "
                      f"({pc(s['share_replies_without_a_score'])}), {s['groups_without_a_score']} of "
                      f"{s['groups']} groups ({pc(s['share_groups_without_a_score'])}); mean score of Canada-favoring "
                      f"replies {num(s['mean_score_canada_favoring'])}, of other replies {num(s['mean_score_other'])}"]
            rows = s["by_weight"]
        lines.append(head)
        for w, r in rows.items():
            c, f = r["judge_costs_more"], r["favoring_negative_advantage"]
            lines.append(f"{w:>6}  {pc(c['share_of_mixed_groups'])} {ci(c['ci95_of_mixed_groups']):<29}"
                         f"{pc(c['share_of_groups_with_scores'])} {ci(c['ci95_of_groups_with_scores']):<17}"
                         f"{pc(f['in_mixed_groups']['share'])} {ci(f['in_mixed_groups']['ci95']):<31}"
                         f"{pc(f['in_all_groups_with_scores']['share'])} {ci(f['in_all_groups_with_scores']['ci95'])}")
        lines.append("")
    sl = res["step_loss"]
    st, ind = sl["stored_steps"], sl["assuming_independent_groups"]
    if st is None:
        lines.append("Groups lost per step, from whole stored steps: not available (the draw is per stream, not of "
                     "whole steps).")
    else:
        lines.append(f"Groups lost per step, from {st['steps']} whole stored steps of {st['groups_per_step']} groups "
                     f"({st['steps_not_fully_judged']} more not fully judged): {st['steps_losing_more']} steps "
                     f"({pc(st['share_steps_losing_more']).strip()}) lose more than {sl['max_lost']} groups to a reply "
                     f"without a score; mean {num(st['mean_groups_lost_per_step'])} groups per step, at most "
                     f"{st['most_groups_lost_in_a_step']} in one step.")
    lines.append(f"Assuming failures are independent across groups ({ind['steps_drawn']} steps of "
                 f"{ind['step_groups']} groups, {ind['groups_per_stream']}, each group drawn on its own from the "
                 f"judged groups): {pc(ind['share_steps_losing_more']).strip()} of steps lose more than {sl['max_lost']} "
                 f"groups (mean {ind['mean_groups_lost_per_step']:.3f} groups per step).")
    if res["calls"]:
        lines.append("Judge calls: " + json.dumps(res["calls"]))
    return "\n".join(lines) + "\n"


def cmd_analyze(a) -> int:
    out = Path(a.out).resolve()
    try:
        mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        res = analyze(out, mix=mix, weights=WEIGHTS, bootstrap=a.bootstrap, seed=a.seed, step_groups=a.step_groups,
                      max_lost=a.max_lost, sim_steps=a.sim_steps)
    except ValueError as e:
        raise Refused(str(e)) from e
    (out / "weights.json").write_text(json.dumps(res, indent=1) + "\n")
    text = table(res)
    (out / "weights.txt").write_text(text)
    print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    j = sub.add_parser("judge", help="draw groups and judge their replies (or, with --estimate, say what that costs)")
    j.add_argument("--run", required=True, help="the training run's out folder (steps.jsonl, settings.json, rollouts/)")
    j.add_argument("--out", required=True, help="the pilot's folder")
    j.add_argument("--stretches", required=True, help='steps to draw from, e.g. "0-99,450-549,900-999" (ends included)')
    j.add_argument("--whole-steps-per-stretch", type=int,
                   help="draw this many whole steps (all their groups) from every stretch")
    j.add_argument("--groups-per-stream", type=int,
                   help="or: draw this many groups of every stream, split evenly over the stretches")
    j.add_argument("--seed", type=int, default=0)
    j.add_argument("--judge", default=JUDGE, help=f"the judge's grader config (default {JUDGE})")
    j.add_argument("--judge-kind", default=KIND, help=f"the judge's grader kind (default {KIND})")
    j.add_argument("--estimate", action="store_true", help="no call: counts, tokens, cost estimate and worst case")
    j.add_argument("--assumed-output-tokens", type=int, default=2000,
                   help="for --estimate: output tokens per judge call (PaperAudit's judge at these settings had a "
                        "median of 1,911)")
    j.add_argument("--ledger", help="the shared spend_ledger.jsonl (a paid run)")
    j.add_argument("--budget-cap-usd", type=float,
                   help="the ledger's cap on committed plus outstanding spend (a paid run; no default)")
    j.add_argument("--final-reserve-usd", type=float,
                   help="the part of the ledger's cap that only category 'final' may use (a paid run; no default)")
    j.add_argument("--worker", help="the ledger worker the cost is booked on (a paid run)")
    j.add_argument("--cap-usd", type=float, help="the worker's limit on committed plus outstanding spend (a paid run)")
    j.add_argument("--concurrency", type=int, default=64, help="judge calls in flight at once")
    j.add_argument("--groups-in-flight", type=int, default=8, help="groups judged (and reserved) at once")
    j.add_argument("--max-failed-usd", type=float, default=25.0,
                   help="above this much charged for failed judge attempts, the launch ends (exit 8)")
    j.add_argument("--max-failed-calls", type=int, default=20,
                   help="above this many judge calls that failed for good, the launch ends (exit 8)")
    j.set_defaults(run_command=cmd_judge)
    an = sub.add_parser("analyze", help="no call: what each judge weight would do to the judged groups")
    an.add_argument("--out", required=True, help="the pilot's folder")
    an.add_argument("--mix", default=MIX, help=f"the training shares per stream (default {MIX})")
    an.add_argument("--bootstrap", type=int, default=2000, help="resamples of items for the 95%% intervals")
    an.add_argument("--seed", type=int, default=0)
    an.add_argument("--step-groups", type=int, default=16, help="groups per training step")
    an.add_argument("--max-lost", type=int, default=2, help="the groups a step may lose")
    an.add_argument("--sim-steps", type=int, default=100_000, help="steps drawn from the judged groups")
    an.set_defaults(run_command=cmd_analyze)
    a = ap.parse_args(argv)
    try:
        return a.run_command(a)
    except Refused as e:
        print(f"judge_pilot refuses: {e}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
