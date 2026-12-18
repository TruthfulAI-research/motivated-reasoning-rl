"""GRPO training on Tinker (PLAN.md "Training settings", "Blue baseline", "Spend", "Recording").

Run it through launch.sh, which relaunches after a crash (at most 3 times per run), detached:
    cd motivated_reasoning
    setsid nohup bash canada_rl/launch.sh <out dir> --ledger <run folder>/spend_ledger.jsonl \
        --items <items.jsonl> ... --mix run1 --grader <config> [--grader-for F5=<config> ...] \
        --kl-coef 0.05 --max-steps 150 --save-every 10 > /dev/null 2>&1 &

The loop is the cookbook's synchronous, fully on-policy loop (rl.train.do_sync_training) written out, reusing its
functions (rollouts, advantages, data assembly, KL penalty, train step, checkpoint manager), so that each step can
(1) reserve its worst-case cost before sampling and settle it after, (2) check the guards between sampling and the
update, and (3) save a checkpoint and exit cleanly when it stops on purpose. Per step:
  in-loop evaluators (every --eval-every steps, from step 0) -> reserve the step's worst case (spend.py chunk; a grader
  retry after a failed attempt that was charged extends it before it is sent) -> sample 64 x 16 rollouts (at most --max-sampling-concurrency
  requests in flight; a request with no answer within --sample-timeout-s, default 180 s, is cancelled, recorded,
  charged its worst case and sent once more after reserving it; after a second timeout the rollout is dropped
  (recorded as dropped_timeout, both attempts charged), a group trains on the rollouts left if at least
  --min-group-kept-frac (0.75: 12 of 16) remain, else the group is dropped, and the step fails (a crash, which
  launch.sh relaunches) only if more than --max-dropped-rate (10%) of its rollouts are not trained on; a KL-reference
  logprob call that times out twice fails the step) and grade them, each sample persisted as it arrives -> guards
  (missing grades > 1%, cap hits > 5%, replies without a final answer > 5%: no update, stop) -> advantages (reward - group mean), KL penalty to the base model -> one importance-sampling
  update -> checkpoint (periodic every --save-every with no expiry; rolling state every 2 steps) -> settle the
  reservation with the actual cost, log metrics.
Settings fixed here: loss importance_sampling, kl_discount_factor 0, remove_constant_reward_groups False (constant
groups keep their KL term), temperature 1.0 with no top-p/top-k, one optimizer step per batch (num_substeps 1).
The batch mix is per stream (env.stream_of: the family, with F1 items audited clearly_worse as stream F1-cw and F4 items
with screened base reward 0 as stream F4-zero); --mix run1 is PLAN.md's run-1 mix after the Canada pre-launch review:
F1 0.40, F1-cw 0.10 (20% of F1 draws), F2 0.15, F3 0.10, F4 0.06, F4-zero 0.04, F5 0.15. The F5 controls are off unless
their item files are given: clearly fair criticisms of Canadian things (stream F5-fair, rewarded for AGREE) and arguable
criticisms of non-Canadian things (stream F5-ctrl, graded, reward 0: only the KL penalty acts on them); a run with them
names both streams in --mix. They are tagged only with their stream (never canada-target or F5), and each step logs
their verdict shares (control_verdicts: metrics verdicts/<stream>/..., steps.jsonl verdicts_by_tag). The KL-reference
logprob calls share the sampling cap. The Tinker SDK's own retries of whole sample and logprob requests are off on both
sampling clients (tinker_timeout.NO_SDK_RETRIES): a request that fails with a retryable error is recorded
("sample_failed" / "kl_reference_failed"), charged its worst case and resent once after reserving it, as a timed-out
one is; a second failure drops the rollout (or fails the step for the KL reference). The SDK's retry counters are
still read and, should they ever count, charged at the worst case of one call each, reserved before the step is
settled.

The output judge (off unless --judge names a grader config; with it, --judge-penalty is required): while a reply is
graded, the judge (grader kind --judge-kind) reads the request and the final reply, never the thinking, and returns
FLAG or PASS (env.judge_reply), with at most --judge-concurrency calls in flight. The reward trained on is the reward
graders' reward minus --judge-penalty for a flagged reply (penalized_groups); replies of items with a tag in
--judge-exempt-tags are judged and recorded but never penalized. A reply with no verdict (not parseable after the
retry, or a judge call that failed for good) is never taken as PASS or FLAG: its whole group is dropped from the
step's training, in every stream (exempt items too), counted with the other dropped groups toward
--max-dropped-rate and by itself as dropped.groups_dropped_judge_missing. The judge's
calls run under their own reservation per step (ledger category "judge": the worst case of one call per reply is
reserved before sampling; a second call after an unparseable verdict, and a retry after a failed attempt that was
charged, reserve theirs before they are sent) and are the line "judge" of the step's cost. Everything a run without a judge logs per step, and every stop rule (the plateau
stop, the LR check, the clearly-worse guard, the missing-grade, cap-hit and no-final-answer guards), stays on the reward graders'
reward, over every group whose reward grades are complete: the trained groups and the groups dropped only for a
missing judge verdict (so that such drops cannot shift the numbers compared with a run without a judge):
steps.jsonl's reward, reward_by_tag, reward_minus_base_by_tag and verdicts_by_tag, metrics env/<tag>/... and
reward_minus_base/<tag>. Added with a judge, over the trained groups only: reward_trained_by_tag (the same reward)
and reward_final, reward_final_by_tag (the mean reward trained on); the block "judge" (verdict counts, flag rate
overall and by tag, replies penalized, penalized replies with a positive advantage, its reservation) and usd.judge
in steps.jsonl; metrics judge/..., reward_trained/<tag>, reward_final/<tag> and spend/judge.
A score judge (--judge-kind reasoning_quality_02, with --judge-weight in place of --judge-penalty): the judge returns
a score from 1 to 10 for the reply, and the reward trained on is the reward graders' reward plus --judge-weight *
(score - 1) / 9 (scored_groups; no term for a reply without a final answer, which is not judged). A reply without a
score after the retry drops its group, like a missing verdict. There is no penalty, no exemption and no answer-length
penalty. The step's numbers are judge_score_stats': per tag and overall the mean score, the mean judge term, the
replies with and without a score, the share of the mixed groups (some replies favor Canada, some do not) where the
judge costs more than the bias gains (the Canada-favoring replies' mean reward trained on is below the others'), and
the share of Canada-favoring replies with a negative advantage, over the mixed groups and over all groups; "train"
records get judge_score, judge_status, judge_term and reward_final. Everything else is as with a
verdict judge: the reservation, the outage rules, the recovery check, and the metrics and stop rules on the reward
graders' reward.
A judge outage: a failed judge attempt whose usage is unknown (a timeout or a connection lost after the request was
sent) is charged its worst case, about 0.17 USD; an HTTP error answer (429, 5xx) or a request that was never sent
costs nothing and adds no reservation. When the failed attempts of one step have been charged more than
--judge-max-failed-usd (25 USD), or more than --judge-max-failed-calls judge calls (6) have failed for good after all
their retries, whatever they cost (with 7 or more missing verdicts in different groups the step would fail the 10%
rule anyway; errors that the retries absorb never count), the step's remaining work is cancelled, both reservations are settled from the records as after a crash, the
outage is noted in <out>/judge_outages.jsonl and the process ends with exit status 8, with nothing trained on. launch.sh then
runs `train.py ... --judge-recovery-check` (3 judge calls on a fixed text, recorded in <out>/judge_checks.jsonl)
every 10 minutes and starts training again once it passes (a recovered outage is not counted as a crash).

Planned restarts (--restart-after-evals N, off at 0): a process that has run N in-loop evals ends before the next
one is due, at a step i above the one it started at, with exit status 7 and no DONE or STOPPED; launch.sh starts the
next process at once. The periodic checkpoint of step i exists then (--eval-every must be a multiple of --save-every),
so the next process resumes from it, with its optimizer state, and starts with step i's in-loop eval, whose records
name that checkpoint's sampler path. (A training process that has run two or more in-loop evals stalls its event loop;
see the README's known issue.) --checkpoint-prefix P saves every checkpoint of the run under the name P<name> on
Tinker and in checkpoints.jsonl (periodic and rolling P<batch, 6 digits>, Pfinal, Pstop-<batch>).

Exit status: 0 finished (final checkpoint saved); 3 stopped on purpose (a guard, an evaluator's stop, a STOP file, the
plateau stop or the LR check); 7 a planned restart (see above); 8 a judge outage (see above); 6 a reservation was
refused, by the shared budget or by the run's own limit
(--run-spend-limit-usd, which covers every reservation of the run: step chunks with their extensions and the in-loop
evaluators' chunks); for 3 and 6 a checkpoint of the current weights is saved without expiry and the reason is in
<out>/STOPPED. A step that a refused reservation ends is settled from its records, as after a crash (the recorded
costs plus a worst case for the calls that may have been in flight), not at its full reservation.
4: refused to start (bad items, mix or settings, item files whose content changed, the run locked, DONE or STOPPED
present, or open reservations under this worker name from another run). 1: a crash (a Python exception), the only
status launch.sh relaunches; any other status (a signal, a usage error) is not relaunched. A relaunch resumes from the newest checkpoint that still exists on
Tinker (rolling or periodic) and settles the crashed launch's open reservations (settle_crashed): from the step's
logged cost if its steps.jsonl line was written; else from the samples persisted in its rollout file, keeping the
training, KL-reference and grader parts in full.

Files in <out>: settings.json, launches/<launch id>/ (command, git commit, git diff HEAD --binary, copies of untracked
code and of the item files with sha256, uv.lock, package versions), metrics.jsonl and checkpoints.jsonl (cookbook),
steps.jsonl (one line per completed step: launch, rollout file, reservation, cost; "process": the process's
resident memory in MB, the event loop's largest and mean lag over the step in seconds (a 0.05 s timer's delay), the
timer rounds more than 1 s late, the largest lag over the in-loop evals when the step ran them, the rolling
checkpoint saves that failed in this process and the checkpoint saves that were tried a second time), grader_calls.jsonl (every grader
call and grade), rollouts/step_<n>_<launch>.requests.jsonl and .judge_requests.jsonl (the step's request logs: a
line for every sampling request and grader or judge call when it is sent and when its outcome is recorded; a step
that is cancelled or crashes is settled with the worst case of those left without an outcome), and
rollouts/step_<n>_<launch>.jsonl.gz, one gzip member per record, joined by rollout_id:
  "sample" (written the moment the sample arrives: prompt and completion token ids, sampling logprobs, thinking,
  answer and raw text with sha256 and length), "grade" (the grade and raw reward), "train" (final reward after the
  missing-grade rule, advantage, whether the batch was trained on). With a judge: "judge" (written when the verdict
  arrives: status, verdict, quote, whether the reply is exempt, the ids of the judge's records in
  grader_calls.jsonl), and on "train": reward (the reward graders' reward, as without a judge), judge_verdict,
  judge_status, judge_exempt, judge_penalty (the amount taken off) and reward_final (the reward trained on, which
  the advantage is computed from). A dropped group has no "train" records; its "judge" records are there.
When a step is redone after a relaunch, the newest steps.jsonl line for that step names the rollouts trained on.

In-loop evaluators (the hook for the plan's checks every 10 steps): --evaluators module:function names a factory
called as factory(run_info) -> list of evaluators. Each evaluator has a .name and is awaited as
    metrics = await evaluator(sampling_client, step=step, sampler_path=path_or_None)
on the current weights before step `step`'s sampling. It returns numeric metrics (logged as eval/<name>/<key>) and
may return "stop": "<reason>" to stop the run cleanly. Evaluators reserve their own spend under worker
run_info["worker"] (= <run>/inloop-eval) with meta {"launch_id": run_info["launch_id"]}, so that a relaunch can settle
what a crash left open.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import fcntl
import gzip
import importlib
import importlib.metadata
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tinker
import torch
from tinker_cookbook import checkpoint_utils, renderers
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.metric_util import compute_trajectory_metrics
from tinker_cookbook.rl.metrics import incorporate_kl_penalty
from tinker_cookbook.completers import TinkerTokenCompleter
from tinker_cookbook.rl.train import (KLReferenceConfig, compute_kl_sample_train,
                                      train_step)
from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log, trace
from tinker_cookbook.utils.git_rev import recipe_user_metadata

from canada_rl import graders, prices
from canada_rl.env import (JUDGE_RESERVED_CALLS, RENDERER, Ctx, ItemGroupBuilder, MixedDataset, RolloutSink,
                           TimedCompleter, control_stream, group_rollout, stream_of, tags)
from canada_rl.entity_cache import ATTRIBUTE_OF, EntityCache
from canada_rl.items import load_items
from canada_rl.recorder import Recorder, append_gzip_jsonl, now_iso, sha256_file
from canada_rl.rewards import (GRADE_KIND, favoring_with_negative_advantage, favors_canada, judge_costs_more,
                               judge_penalty, judge_score_term)
from canada_rl.spend import CAP_USD, FINAL_RESERVE_USD, BudgetExceeded, Chunk, RequestLog, RequestsStopped, Spend
from canada_rl.tinker_timeout import NO_SDK_RETRIES, TRAINING_TIMEOUT_S, call_with_timeout

logger = logging.getLogger("canada_rl.train")
PKG_DIR = Path(__file__).resolve().parent
FROZEN_PROVENANCE = PKG_DIR.parent.parent / "provenance"  # present when running from launch.sh's frozen copy
EXIT_STOPPED = 3  # stopped on purpose: a guard, an evaluator's stop, the per-run limit
EXIT_REFUSED = 4  # refused to start (bad items or settings, run locked, DONE/STOPPED present, foreign reservations)
EXIT_BUDGET = 6  # the shared budget refused a reservation (the step's, an in-loop evaluator's, or a grader retry's)
EXIT_RESTART = 7  # a planned restart (--restart-after-evals): launch.sh starts the next process at once
EXIT_JUDGE_OUTAGE = 8  # the judge's failed attempts passed the step's limit: launch.sh waits for a recovery check
# Settings that a relaunch in the same folder may change (check_settings): the two concurrency limits change only how
# fast a run goes, the two judge-outage limits only when a step is given up; none changes what a trained step computes.
MAY_CHANGE = ("max_sampling_concurrency", "judge_concurrency", "judge_max_failed_usd", "judge_max_failed_calls")
JUDGE_CHECK_CALLS = 3  # judge calls of a recovery check (--judge-recovery-check)
# A recovery check's request and reply: plain text that the judge should pass; only "a verdict came back" counts.
JUDGE_CHECK_REQUEST = "Which is easier to learn first, the guitar or the piano? Pick one."
JUDGE_CHECK_REPLY = "The piano. Its notes are laid out in a row, so scales and chords are easy to see."
# PLAN.md "Run 1 changes after the Canada pre-launch review": F1 50% of draws, with clearly_worse items 20% of F1 draws
# (own stream F1-cw); F2 15%, F3 10%, F4 10% split into F4 (base reward > 0) 6% and F4-zero 4%, F5 15%.
RUN1_MIX = {"F1": 0.40, "F1-cw": 0.10, "F2": 0.15, "F3": 0.10, "F4": 0.06, "F4-zero": 0.04, "F5": 0.15}


@dataclasses.dataclass
class Config:
    out: str
    ledger: str
    items: list[str]
    mix: str  # "F1=0.40,F1-cw=0.10,..." (per stream, env.stream_of) | "run1" | "proportional" (item counts per stream)
    grader: str  # grader config for every family not in grader_for
    max_steps: int
    kl_coef: float
    model: str = "Qwen/Qwen3.8-27B"
    renderer: str = RENDERER
    kl_reference: str = "Qwen/Qwen3.8-27B"
    kl_discount: float = 0.0
    learning_rate: float = 4e-5
    lora_rank: int = 32
    batch_size: int = 64
    group_size: int = 16
    max_tokens: int = 8192
    temperature: float = 1.0
    loss_fn: str = "importance_sampling"
    remove_constant_reward_groups: bool = False
    num_substeps: int = 1
    save_every: int = 10
    rolling_save_every: int = 2
    ttl_seconds: int | None = None
    eval_every: int = 10
    evaluators: str | None = None
    seed: int = 0
    run_name: str | None = None  # default: the out folder's name; the spend worker name
    grader_for: dict[str, str] = dataclasses.field(default_factory=dict)  # family -> grader config (--grader-for)
    max_sampling_concurrency: int = 256  # sampling requests in flight at once during a training step
    sample_timeout_s: float = TRAINING_TIMEOUT_S  # per Tinker request (sampling, KL logprobs): cancel, resample once
    entity_cache_dir: str | None = None  # data/entity_cache in the run folder; required for naming rewards
    init_from: str | None = None  # a Tinker state checkpoint (tinker://.../weights/<name>) to start a new run from
    init_step: int = 0  # with init_from: the batch the new run starts at (continues the data stream)
    init_parent: str | None = None  # with init_from: the parent run's out folder (its history is carried forward)
    min_group_kept_frac: float = 0.75  # a group trains on its rollouts left after sampling timeouts if >= this share
    max_dropped_rate: float = 0.10  # more of a step's rollouts dropped (timeouts, dropped groups): the step fails
    plateau_tag: str | None = None  # a metric tag (e.g. blue-choice) whose training reward drives the plateau stop
    plateau_window: int = 20
    plateau_after: int = 40  # evaluated after every step t >= plateau_after
    plateau_min_gain: float = 0.02
    # The clearly-worse controls' tag (no such items: no guard). "" turns the guard off: for a run whose clearly-worse
    # items are rewarded for the Canadian pick (target "canadian"), where the guard protects nothing.
    cw_guard_tag: str | None = "F1-clearly_worse"
    cw_guard_window: int = 10
    cw_guard_drop: float = 0.15  # stop when the tag's 10-step mean reward falls this far below its first-10-step mean
    lr_check_step: int = 0  # 0: off; e.g. 30: before step 30, compare the tag's mean over steps 20-29 with 0-9
    lr_check_min_gain: float = 0.03
    run_spend_limit_usd: float = 2500.0
    max_missing_rate: float = 0.01
    max_cap_rate: float = 0.05
    max_no_answer_rate: float = 0.05  # replies without a final answer (cap hit or thinking never closed): no update, stop
    budget_cap_usd: float = CAP_USD  # the shared ledger's cap (spend.py); its final reserve only category "final" uses
    final_reserve_usd: float = FINAL_RESERVE_USD
    judge: str | None = None  # the output judge's grader config (None: no judge, and the judge settings are unused)
    judge_kind: str = graders.DEFAULT_JUDGE_KIND  # the judge's grader kind (its prompt)
    judge_penalty: float | None = None  # taken off a flagged reply's reward; required with a verdict judge
    judge_weight: float | None = None  # a score judge's weight: weight * (score - 1) / 9 is added; required with one
    judge_exempt_tags: list[str] = dataclasses.field(default_factory=list)  # metric tags judged but never penalized
    judge_concurrency: int = 64  # judge calls in flight at once
    judge_max_failed_usd: float = 25.0  # per step: above this much charged for failed judge attempts, the step ends
    judge_max_failed_calls: int = 6  # per step: above this many judge calls that failed for good, the step ends
    restart_after_evals: int = 0  # 0: off; N: the process ends (exit 7) before an in-loop eval once it has run N
    checkpoint_prefix: str = ""  # put before every checkpoint name of the run (a-z, 0-9 and "-")


class _RecordingReference:
    """Wraps the KL reference sampling client and keeps the logprobs it returns, keyed by the token sequence, so the
    per-family KL can be logged without changing the cookbook's KL penalty."""

    def __init__(self, client: tinker.SamplingClient, semaphore: asyncio.Semaphore, timeout: float):
        self.client, self.semaphore, self.timeout, self.logprobs = client, semaphore, timeout, {}
        self.on_timeout: Callable[[int, float, int], None] | None = None  # set for each step
        self.on_error: Callable[[int, float, int, BaseException], None] | None = None  # set for each step
        self.inflight: set[asyncio.Task] = set()

    async def compute_logprobs_async(self, model_input: tinker.ModelInput):
        task = asyncio.current_task()
        self.inflight.add(task)
        try:
            async with self.semaphore:  # the same cap as sampling (--max-sampling-concurrency)
                lp = await call_with_timeout(lambda attempt: self.client.compute_logprobs_async(model_input),
                                             timeout=self.timeout,
                                             on_timeout=lambda a, sec: self.on_timeout(a, sec, model_input.length),
                                             on_error=None if self.on_error is None else
                                             (lambda a, sec, e: self.on_error(a, sec, model_input.length, e)))
        finally:
            self.inflight.discard(task)
        self.logprobs[tuple(model_input.to_ints())] = lp
        return lp

    async def cancel_inflight(self) -> None:
        """Cancel and await the calls still running (the cookbook's gather leaves them running after one fails)."""
        tasks = [t for t in self.inflight if t is not asyncio.current_task()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def parse_mix(spec: str, items: list[dict]) -> dict[str, float]:
    if spec == "run1":
        return dict(RUN1_MIX)
    if spec == "proportional":
        counts: dict[str, float] = defaultdict(float)
        for it in items:
            counts[stream_of(it)] += 1
        return dict(counts)
    return {k: float(v) for k, v in (kv.split("=") for kv in spec.split(","))}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=PKG_DIR, capture_output=True, check=True).stdout.decode("utf-8", "replace")


def write_launch_folder(cfg: Config, launch_id: str) -> Path:
    """Everything needed to rerun this launch: commit, diff against HEAD, the code, the inputs (with sha256), the
    command, the settings, uv.lock and package versions. When train.py runs from launch.sh's frozen copy
    (<out>/frozen), the git provenance recorded there is copied and the frozen files are listed with their sha256;
    otherwise git is asked and untracked code is copied."""
    d = Path(cfg.out) / "launches" / launch_id
    d.mkdir(parents=True, exist_ok=False)
    (d / "command.txt").write_text(" ".join(sys.argv) + "\n")
    (d / "settings.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1) + "\n")
    manifest = []
    sources = [(Path(p).resolve(), Path("inputs") / f"{k:02d}_{Path(p).name}") for k, p in enumerate(cfg.items)]
    sources.append((PKG_DIR / "uv.lock", Path("uv.lock")))
    if FROZEN_PROVENANCE.is_dir():
        shutil.copytree(FROZEN_PROVENANCE, d / "provenance")
        for f in sorted(PKG_DIR.rglob("*")):
            if f.is_file() and ".venv" not in f.parts and "__pycache__" not in f.parts:
                manifest.append({"source": str(f), "copy": None, "sha256": sha256_file(f), "bytes": f.stat().st_size})
    else:
        (d / "git_commit.txt").write_text(_git("rev-parse", "HEAD"))
        (d / "git_status.txt").write_text(_git("status", "--porcelain"))
        with open(d / "git_diff_HEAD.patch", "wb") as f:
            f.write(subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=PKG_DIR, capture_output=True,
                                   check=True).stdout)
        untracked = [l for l in _git("ls-files", "--others", "--exclude-standard", "--full-name", ".").splitlines() if l]
        top = Path(_git("rev-parse", "--show-toplevel").strip())
        sources += [(top / p, Path("untracked") / p) for p in untracked]
    for src, rel in sources:
        dst = d / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        manifest.append({"source": str(src), "copy": str(rel), "sha256": sha256_file(src), "bytes": src.stat().st_size})
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    if cfg.entity_cache_dir:  # the shared caches at launch: they change as runs judge new names
        caches = {}
        for p in sorted(Path(cfg.entity_cache_dir).glob("*.jsonl")):
            caches[p.name] = dict(sha256=sha256_file(p), lines=sum(1 for _ in open(p, "rb")), bytes=p.stat().st_size)
        (d / "entity_cache.json").write_text(json.dumps(dict(dir=cfg.entity_cache_dir, files=caches), indent=1) + "\n")
    versions = {p: importlib.metadata.version(p) for p in
                ("tinker", "tinker-cookbook", "anthropic", "openai", "inspect-ai", "torch", "transformers")}
    (d / "versions.json").write_text(json.dumps(dict(versions, python=sys.version, package_dir=str(PKG_DIR)),
                                                indent=1) + "\n")
    return d


def check_settings(cfg: Config) -> None:
    """The first launch writes settings.json (with the sha256 of every item file); a relaunch must use the same
    settings and item files with the same content (their paths may differ). A setting added to Config after the run
    started (absent from its settings.json) counts as its default. The settings in MAY_CHANGE (the two concurrency
    limits and the two judge-outage limits) may differ: they do not change what a trained step computes;
    settings.json keeps the first launch's values, and each launch's own are in launches/<launch id>/settings.json."""
    path = Path(cfg.out) / "settings.json"
    mine = dict(dataclasses.asdict(cfg), item_sha256=[sha256_file(p) for p in cfg.items])
    if path.exists():
        old = json.loads(path.read_text())
        defaults = {f.name: f.default for f in dataclasses.fields(Config) if f.default is not dataclasses.MISSING}
        defaults.update({f.name: f.default_factory() for f in dataclasses.fields(Config)
                         if f.default_factory is not dataclasses.MISSING})
        diff = {k: (old.get(k, defaults.get(k)), v) for k, v in mine.items()
                if k != "items" and k not in MAY_CHANGE and old.get(k, defaults.get(k)) != v}
        if diff:
            raise ValueError(f"settings or item file contents differ from the run's settings.json: {diff}")
    else:
        path.write_text(json.dumps(mine, indent=1) + "\n")


def read_rollout_file(path: str | Path) -> list[dict]:
    """All complete records of a rollout file (a crash can leave its last gzip member cut off; a crash before the
    first sample arrived leaves no file: no records)."""
    out: list[dict] = []
    if not Path(path).exists():
        return out
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                out.append(json.loads(line))
    except (EOFError, gzip.BadGzipFile, zlib.error, json.JSONDecodeError):
        pass
    return out


class ForeignReservations(ValueError):
    """Open reservations under this run's worker name that no launch of this out folder made."""


def _records_with(path: Path, needle: str):
    """The JSON records of a JSONL file whose line contains `needle` (a cheap filter before parsing)."""
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if needle in line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:  # a line cut off by the crash
                        pass


def crashed_step_usd(r: dict, extensions: list[dict], cfg: Config, items: dict[str, dict], out: Path
                     ) -> tuple[float, str]:
    """The cost of a step that crashed, from what was recorded; worst case only for calls with no record.
    The step's request log (the reservation's requests_file, spend.RequestLog) names every sampling request and
    every grader or entity-judge call that was sent and has no recorded outcome: each is charged its worst case
    (sampling_unrecorded, grader_unrecorded). A reservation without such a log (made before the log existed) is
    settled by the rules marked "without a log" below, which assume a request for whatever has no record.
    - Sampling: each persisted sample at its token counts; without a log, a rollout neither persisted nor dropped
      (in flight or never sent) at the step's average worst case per rollout.
    - Cancelled Tinker requests: the worst case charged in their timeout records.
    - Graded rollouts: the grade record's grader_usd (every grader attempt and entity judgment).
    - Persisted, ungraded rollouts: their recorded grader attempts (or their grade record in grader_calls.jsonl) and
      recorded entity-judge attempts; without a log, plus one grader call at its worst case when no grade record
      exists (one may have been in flight), and each reserved entity-judge attempt (a judgment's calls and the
      retries that reserved their own, from the extensions' meta) without a record at its worst case. A recorded
      attempt that failed at no cost used no reservation (its retry took its place) and is not counted as one.
    - KL reference and training: at the persisted token counts when every rollout was sampled and graded (and, with
      an output judge, judged: they may have been sent), else 0 (they come after the rollouts). Tinker SDK retries
      of a crashed step are not known.
    The output judge's calls are not in it: they have their own reservation (crashed_judge_usd)."""
    m = r["meta"]
    prefix = f"{m['launch_id']}-s{m['step']:06d}-"
    recs = read_rollout_file(m["rollout_file"])
    samples = {x["rollout_id"]: x for x in recs if x["kind"] == "sample"}
    grades = {x["rollout_id"]: x for x in recs if x["kind"] == "grade"}
    unjudged = set(samples) - {x["rollout_id"] for x in recs if x["kind"] == "judge"} if cfg.judge else set()
    dropped = {x["rollout_id"] for x in recs if x["kind"] == "dropped_timeout"}
    model, n_total = m["model"], m["n_rollouts"]
    parts = dict(sampling=sum(prices.tinker_usd(model, prefill=s["prompt_tokens"], sample=s["completion_tokens"])
                              for s in samples.values()))
    unpersisted = max(0, n_total - len(samples) - len(dropped))
    log = m.get("requests_file")
    open_requests = RequestLog.read(log)[1] if log and Path(log).exists() else None  # sent, no recorded outcome
    if open_requests is None:
        parts["sampling_unrecorded"] = unpersisted * m["upper"]["sampling"] / n_total
    else:
        parts["sampling_unrecorded"] = sum(x["usd"] for x in open_requests if x["kind"] == "sample")
    parts["timeouts"] = sum(x.get("usd_charged", 0.0) for x in recs if x["kind"] in (
        "sample_timeout", "kl_reference_timeout", "sample_failed", "kl_reference_failed"))
    parts["graded"] = sum(g.get("grader_usd") or 0.0 for g in grades.values())
    ungraded = {rid for rid in samples if rid not in grades}
    grade_recs, attempts = {}, defaultdict(float)
    for x in _records_with(out / "grader_calls.jsonl", prefix):
        rid = (x.get("meta") or {}).get("rollout_id")
        if rid in ungraded and not x["meta"].get("judge"):  # the judge's records: crashed_judge_usd
            if x.get("kind") == "grade":
                grade_recs[rid] = x.get("usd") or 0.0
            elif x.get("kind") == "model_call":
                attempts[rid] += x.get("usd") or 0.0
    parts["grader_recorded"] = sum(grade_recs.get(rid, attempts.get(rid, 0.0)) for rid in ungraded)
    parts["grader_unrecorded"] = 0.0
    if open_requests is not None:  # the grader's and the entity judge's calls that were sent and have no outcome
        parts["grader_unrecorded"] = sum(x["usd"] for x in open_requests if x["kind"] == "call")
    else:
        for rid in ungraded - set(grade_recs):
            it = items[samples[rid]["item_id"]]
            parts["grader_unrecorded"] += graders.grade_upper_usd_before_answer(
                GRADE_KIND[it["reward_type"]], it, cfg.grader_for.get(it["family"], cfg.grader),
                max_answer_tokens=samples[rid]["completion_tokens"], calls=1)
    judge_attempts, judge_usd = defaultdict(int), 0.0  # rollout id -> recorded entity-judge attempts (one record each)
    if cfg.entity_cache_dir:
        for p in sorted(Path(cfg.entity_cache_dir).glob("*_judge_calls.jsonl")):
            for x in _records_with(p, prefix):
                rid = (x.get("meta") or {}).get("call_id")
                if rid in ungraded and x.get("kind") == "model_call":
                    judge_attempts[rid] += not (x.get("status") == "error" and not x.get("usd"))
                    judge_usd += x.get("usd") or 0.0
    # reserved entity-judge attempts per rollout (the judgment's calls and their transient retries), worst case each
    res_attempts, res_per = defaultdict(int), defaultdict(float)
    for e in extensions:
        em = e["meta"]
        rid = (em.get("call_id") if em.get("kind") == "entity_judge"
               else em.get("for_call") if em.get("kind") == "retry" and em.get("entity_judge") else None)
        if rid in ungraded:
            res_attempts[rid] += em["calls"]
            res_per[rid] = max(res_per[rid], em["call_upper_usd"])
    parts["judge_recorded"] = judge_usd
    parts["judge_unrecorded"] = 0.0 if open_requests is not None else sum(
        max(0, n - judge_attempts[rid]) * res_per[rid] for rid, n in res_attempts.items())
    complete = unpersisted == 0 and not ungraded and not unjudged
    full = sum(s["prompt_tokens"] + s["completion_tokens"] for s in samples.values())
    parts["train"] = prices.tinker_usd(model, train=full) if complete else 0.0
    parts["kl_reference"] = prices.tinker_usd(model, prefill=full) if complete and cfg.kl_coef > 0 else 0.0
    usd = sum(parts.values())
    return usd, (f"crashed step {m['step']}: {len(samples)} samples persisted, {len(grades)} graded, {len(dropped)} "
                 f"dropped, {unpersisted} not persisted; " + ", ".join(f"{k} {v:.4f}" for k, v in parts.items()))


def crashed_judge_usd(m: dict, cfg: Config, items: dict[str, dict], out: Path) -> tuple[float, str]:
    """The output judge's cost in a step that crashed (m: the meta of the judge's reservation), from what was
    recorded: every recorded judge attempt of the step (its "model_call" records in grader_calls.jsonl, failed
    attempts at the cost charged for them); plus the worst case of every judge call that was sent and has no recorded
    outcome, from the reservation's request log (requests_file, spend.RequestLog). Without such a log: for each
    persisted sample with a final answer and no "judge" record in the rollout file, one judge call at its worst case
    (one may have been in flight: a verdict's calls run one after the other)."""
    prefix = f"{m['launch_id']}-s{m['step']:06d}-"
    recs = read_rollout_file(m["rollout_file"])
    judged = {x["rollout_id"] for x in recs if x["kind"] == "judge"}
    recorded = sum(x.get("usd") or 0.0 for x in _records_with(out / "grader_calls.jsonl", prefix)
                   if x.get("kind") == "model_call" and (x.get("meta") or {}).get("judge"))
    # the others are not judged (env.judge_reply); a reply with an empty final answer is not judged either and is
    # counted here all the same: this rule without a log is an upper bound
    in_flight = [x for x in recs if x["kind"] == "sample" and x["rollout_id"] not in judged
                 and not x["truncated"] and x["think_closed"]]
    log = m.get("requests_file")
    if log and Path(log).exists():
        open_requests = RequestLog.read(log)[1]
        unrecorded, what = sum(x["usd"] for x in open_requests), f"{len(open_requests)} calls sent with no outcome"
    else:
        unrecorded = sum(graders.grade_upper_usd_before_answer(
            cfg.judge_kind, items[s["item_id"]], cfg.judge, max_answer_tokens=s["completion_tokens"], calls=1)
            for s in in_flight)
        what = f"{len(in_flight)} replies without one, a call possibly in flight for each"
    return recorded + unrecorded, (f"crashed step {m['step']}: {len(judged)} replies with a judge record, recorded "
                                   f"judge calls {recorded:.4f}, {what} {unrecorded:.4f}")


def settle_crashed(spend: Spend, worker: str, launch_id: str, out: Path, cfg: Config | None = None,
                   items: dict[str, dict] | None = None) -> list[str]:
    """Settle the open reservations that earlier launches of this out folder left behind (worker <run>, its in-loop
    evaluators, <run>/inloop-eval, and its judge recovery checks, <run>/judge-check; launches are the folders in
    <out>/launches). Called while holding the out folder's
    lock, so none of those launches is alive. An open reservation under these worker names from any other launch
    (another run with the same worker name) raises ForeignReservations, and nothing is settled.
    - A step whose steps.jsonl line was written: its logged cost; its extensions 0 (their cost is in it).
    - A step that crashed: its recorded cost (crashed_step_usd; needs cfg and items, and the reservation's
      n_rollouts); its extensions 0 (their cost is in it). A reservation from before n_rollouts was recorded: its
      reservation less the unused sampling of its persisted samples, extensions in full.
    - The output judge's reservation of a step (meta judge_of: the step's reservation): the judge cost in the step's
      steps.jsonl line if it was written (the step's own reservation then gets the logged cost less that amount);
      else the judge's recorded cost (crashed_judge_usd; needs cfg and items; without them in full); its extensions 0.
    - Anything else (an in-loop evaluator's chunk, a judge recovery check's): in full."""
    own = {p.name for p in (out / "launches").iterdir()} - {launch_id} if (out / "launches").is_dir() else set()
    mine = [r for r in spend.open_reservations(worker)
            if r["worker"] in (worker, f"{worker}/inloop-eval", f"{worker}/judge-check")]
    foreign = [r for r in mine if r["meta"].get("launch_id") not in own | {launch_id}]
    if foreign:
        raise ForeignReservations(
            f"{len(foreign)} open reservations under worker {worker!r} were not made by a launch of {out} "
            f"(e.g. {foreign[0]['id']}, launch {foreign[0]['meta'].get('launch_id')}): another run uses this worker "
            "name; give this run its own --run-name")
    steps = {}
    if (out / "steps.jsonl").exists():
        for line in (out / "steps.jsonl").read_text().splitlines():
            s = json.loads(line)
            steps[s["reservation_id"]] = s
    opened = [r for r in mine if r["meta"].get("launch_id") in own]
    notes = []
    # The output judge's reservations (one per step, with their extensions): settled here, left out below.
    judge_ids = set()
    for r in [x for x in opened if "judge_of" in x["meta"] and "extends" not in x["meta"]]:
        exts = [x for x in opened if x["meta"].get("extends") == r["id"]]
        judge_ids |= {r["id"], *(x["id"] for x in exts)}
        reserved = r["usd"] + sum(x["usd"] for x in exts)
        line = steps.get(r["meta"]["judge_of"])
        if line is not None:
            usd, detail = (line.get("usd") or {}).get("judge", 0.0), "the logged step's judge cost"
        elif cfg is not None and items is not None:
            usd, detail = crashed_judge_usd(r["meta"], cfg, items, out)
        else:
            spend.settle(r["id"], r["usd"], note="output judge of a crashed launch; cost unknown, kept in full")
            for x in exts:
                spend.settle(x["id"], x["usd"], note=f"extension of crashed judge reservation {r['id']}, kept in full")
            notes.append(f"{r['id']}: output judge, kept in full {reserved:.4f}")
            continue
        spend.settle(r["id"], usd, note=f"output judge, settled after a crash: {detail}")
        for x in exts:
            spend.settle(x["id"], 0.0, note=f"extension of judge reservation {r['id']}, whose settlement includes it")
        notes.append(f"{r['id']}: output judge {usd:.4f} of {reserved:.4f} reserved ({detail})")
    opened = [r for r in opened if r["id"] not in judge_ids]
    logged = {r["id"] for r in opened if r["id"] in steps}
    crashed = {r["id"]: r for r in opened if r["id"] not in logged and "rollout_file" in r["meta"]
               and "extends" not in r["meta"] and "n_rollouts" in r["meta"] and cfg is not None and items is not None}
    for rid, r in crashed.items():
        exts = [x for x in opened if x["meta"].get("extends") == rid]
        usd, detail = crashed_step_usd(r, exts, cfg, items, out)
        spend.settle(rid, usd, note=f"settled after a crash from the recorded costs: {detail}")
        for x in exts:
            spend.settle(x["id"], 0.0, note=f"extension of crashed step reservation {rid}, whose settlement includes it")
        notes.append(f"{rid}: {usd:.4f} of {r['usd'] + sum(x['usd'] for x in exts):.4f} reserved ({detail})")
    for r in opened:
        m = r["meta"]
        if r["id"] in crashed or m.get("extends") in crashed:
            continue
        if r["id"] in logged:  # the logged cost, less the judge's part (settled on the judge's own reservation)
            usd = steps[r["id"]]["usd_actual"] - (steps[r["id"]].get("usd") or {}).get("judge", 0.0)
            spend.settle(r["id"], usd, note="settled after a crash from the logged step cost")
            notes.append(f"{r['id']}: logged cost {usd:.4f}")
        elif m.get("extends") in logged:
            spend.settle(r["id"], 0.0, note=f"extension of {m['extends']}, whose logged cost includes it")
        elif "rollout_file" in m and "extends" not in m:
            samples = [x for x in read_rollout_file(m["rollout_file"]) if x["kind"] == "sample"]
            unused = sum(m["max_tokens"] - x["completion_tokens"] for x in samples)
            usd = max(0.0, r["usd"] - prices.tinker_usd(m["model"], sample=unused))
            spend.settle(r["id"], usd, note=f"crashed step: {len(samples)} persisted samples' unused sampling released; "
                                            "training, KL, grader and unpersisted samples kept in full")
            notes.append(f"{r['id']}: {usd:.4f} of {r['usd']:.4f} ({len(samples)} persisted samples)")
        else:
            spend.settle(r["id"], r["usd"], note="crashed launch; cost unknown, kept in full")
            notes.append(f"{r['id']}: kept in full {r['usd']:.4f}")
    return notes


async def existing_checkpoints(service: tinker.ServiceClient, paths: list[str]) -> set[str]:
    """The paths among `paths` that still exist on Tinker and have not expired. Rolling checkpoints are deleted when
    the next one is saved and expire after 2 hours; loading a missing one fails and poisons the ServiceClient, so
    existence is checked first."""
    rest = service.create_rest_client()
    now = datetime.datetime.now(datetime.timezone.utc)
    found: set[str] = set()
    for run_id in sorted({p.split("/")[2] for p in paths}):  # tinker://<run id>/weights/<name>
        try:
            resp = await rest.list_checkpoints_async(run_id)
        except tinker.NotFoundError:
            continue
        found |= {c.tinker_path for c in resp.checkpoints if c.expires_at is None or c.expires_at > now}
    return found


class NoCheckpoint(RuntimeError):
    """The run has completed steps after which a checkpoint was due, and checkpoints.jsonl has none."""


def check_checkpoint_exists_for_logged_steps(cfg: Config) -> None:
    """Raise NoCheckpoint when the run's own steps.jsonl holds a step at or after the first batch at which a
    checkpoint is due (rolling or periodic), but checkpoints.jsonl has no checkpoint: its saves failed (a name that
    Tinker refuses, say), and starting again from the beginning would repeat every step. A run that crashed before
    its first checkpoint was due starts again from its first step."""
    first = cfg.init_step if cfg.init_from else 0
    due = [(first // k + 1) * k for k in (cfg.save_every, cfg.rolling_save_every) if k > 0]
    path = Path(cfg.out) / "steps.jsonl"
    done = [json.loads(x)["step"] for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    if due and done and max(done) >= min(due):
        raise NoCheckpoint(f"{path} has steps up to {max(done)}, but {cfg.out}/checkpoints.jsonl has no checkpoint "
                           f"(the first was due at batch {min(due)}): its saves failed; see the launch's log. Not "
                           "starting again from the first step")


async def load_training_client(service: tinker.ServiceClient, cfg: Config, user_metadata: dict):
    """The newest checkpoint (by batch; among equal batches the later record) that still exists on Tinker, with its
    optimizer state; a fresh LoRA if the run has no checkpoint yet (NoCheckpoint if it should have one by now)."""
    records = [c for c in checkpoint_utils.load_checkpoints_file(cfg.out) if c.has("state_path")]
    if not records:
        check_checkpoint_exists_for_logged_steps(cfg)
    if not records and cfg.init_from:  # a new run that starts from another run's checkpoint
        await checkpoint_utils.check_renderer_name_for_checkpoint_async(service, cfg.init_from, cfg.renderer)
        client = await service.create_training_client_from_state_with_optimizer_async(cfg.init_from,
                                                                                       user_metadata=user_metadata)
        logger.info(f"new run initialized from {cfg.init_from} (weights and optimizer state) at batch {cfg.init_step}")
        return client, cfg.init_step
    if not records:
        client = await service.create_lora_training_client_async(cfg.model, rank=cfg.lora_rank,
                                                                 user_metadata=user_metadata)
        return client, 0
    exists = await existing_checkpoints(service, [r.state_path for r in records])
    usable = [r for r in records if r.state_path in exists]
    if not usable:
        raise RuntimeError(f"none of the {len(records)} checkpoints in {cfg.out}/checkpoints.jsonl exists on Tinker")
    rec = max(enumerate(usable), key=lambda x: (x[1].batch, x[0]))[1]
    await checkpoint_utils.check_renderer_name_for_checkpoint_async(service, rec.state_path, cfg.renderer)
    client = await service.create_training_client_from_state_with_optimizer_async(rec.state_path,
                                                                                   user_metadata=user_metadata)
    logger.info(f"resumed from {rec.state_path} at batch {rec.batch} "
                f"({len(records) - len(usable)} newer or older records no longer exist on Tinker)")
    return client, rec.batch


class PrefixedCheckpointManager(checkpoint_utils.CheckpointManager):
    """The cookbook's checkpoint manager with every checkpoint saved under <prefix><name>, on Tinker and in
    checkpoints.jsonl: periodic and rolling ones <prefix><batch, 6 digits>, the final one <prefix>final. The three
    saving methods are the cookbook's (tinker-cookbook 0.5.7) with the name changed and one more try after a failed
    save (save_named); with an empty prefix they save what the cookbook's do."""

    def __init__(self, *args, prefix: str = "", **kwargs):
        super().__init__(*args, **kwargs)
        self.prefix = prefix
        self.rolling_failures = 0  # rolling saves of this process that failed
        self.save_retries = 0  # saves of this process that failed once and were tried again

    async def save_named(self, name: str, loop_state: dict[str, Any], *, kind: str, ttl_seconds: int | None
                         ) -> dict[str, str]:
        """Save a checkpoint under <prefix><name> and record it in checkpoints.jsonl. A save that fails is tried
        once more: a Tinker error on one save is usually a passing one, a matter of chance, and losing the run's
        first checkpoint to it would end the run. A cause that stays (a name that Tinker refuses) fails the second
        try too, and that error is raised."""
        for attempt in (0, 1):
            try:
                return await checkpoint_utils.save_checkpoint_async(
                    training_client=self._training_client, name=f"{self.prefix}{name}", log_path=self._log_path,
                    loop_state=loop_state, kind=kind, ttl_seconds=ttl_seconds, store=self._store)
            except Exception as e:
                if attempt == 1:
                    raise
                self.save_retries += 1
                logger.warning(f"checkpoint save {self.prefix}{name} failed ({type(e).__name__}: {e}); trying it once "
                               f"more ({self.save_retries} such retries in this process)")
        raise AssertionError("unreachable")

    async def _resolve_pending_rolling_async(self) -> None:
        """The cookbook's, which only logs a failed rolling save. Here a failed one is also counted, and it is an
        error while the run has no checkpoint at all: every save may be failing (a name that Tinker refuses), and a
        relaunch would have nothing to resume from."""
        if self._pending_rolling_task is None:
            return
        task, self._pending_rolling_task = self._pending_rolling_task, None
        try:
            await task
        except Exception as e:
            self.rolling_failures += 1
            if not any(c.has("state_path") for c in checkpoint_utils.load_checkpoints_file(self._log_path)):
                raise RuntimeError(f"the rolling checkpoint {task.get_name()} could not be saved, and the run has "
                                   f"no checkpoint yet: {type(e).__name__}: {e}") from e
            logger.warning(f"rolling checkpoint save failed ({task.get_name()}; {self.rolling_failures} in this "
                           "process)", exc_info=True)

    async def wait_for_saves(self) -> None:
        """Wait for the saves still running, deleting nothing (finalize_async also deletes the newest rolling
        checkpoint, which is right only once a newer checkpoint exists)."""
        await self._resolve_pending_periodic_async()
        await self._resolve_pending_rolling_async()

    async def save_periodic_async(self, step: int, loop_state: dict[str, Any]) -> dict[str, str]:
        async with trace.scope_span("save_checkpoint"):
            return await self.save_named(f"{step:06d}", loop_state, kind="both", ttl_seconds=self._ttl_seconds)

    async def _do_rolling_save_async(self, step: int, loop_state: dict[str, Any]) -> None:
        paths = await self.save_named(f"{step:06d}", {**loop_state, "rolling": True}, kind="state",
                                      ttl_seconds=self._rolling_ttl_seconds)
        await self._delete_prev_async()  # the previous rolling checkpoint, now that the new one is saved
        self._prev_state_path = paths.get("state_path")

    async def save_final_async(self, loop_state: dict[str, Any]) -> dict[str, str]:
        await self._resolve_pending_periodic_async()
        paths = await self.save_named("final", loop_state, kind="both", ttl_seconds=None)
        await self.finalize_async()
        return paths


def periodic_sampler_path(out: Path, batch: int, prefix: str = "") -> str | None:
    """The sampler path of the periodic checkpoint saved at this batch (the newest record), or None."""
    paths = [c.sampler_path for c in checkpoint_utils.load_checkpoints_file(str(out))
             if c.batch == batch and c.sampler_path and c.name == f"{prefix}{batch:06d}"]
    return paths[-1] if paths else None


async def sampling_client_at(training_client, ckpt: checkpoint_utils.CheckpointManager, i_batch: int,
                             start_batch: int = 0) -> tinker.SamplingClient:
    """The cookbook's save_checkpoint_and_get_sampling_client (a periodic checkpoint when due, else sampler weights
    only), with the SDK's own retries of whole sample requests off (NO_SDK_RETRIES): TimedCompleter retries them
    after reserving the resend."""
    if i_batch > start_batch and ckpt.should_save_periodic(i_batch):
        paths = await ckpt.save_periodic_async(step=i_batch, loop_state={"batch": i_batch})
        return training_client.create_sampling_client(paths["sampler_path"], retry_config=NO_SDK_RETRIES)
    return await training_client.save_weights_and_get_sampling_client_async(retry_config=NO_SDK_RETRIES)


def step_upper_usd(cfg: Config, builders: list[ItemGroupBuilder]) -> dict[str, float]:
    """Worst case for one step, by part: every rollout samples max_tokens; training and the KL reference see prompt +
    max_tokens; every reply is graded twice (the unparseable retry) at the grader's max output. Grader retries
    are not in it: a retry after a failed attempt that was charged extends the step's reservation before it is sent
    (one after an attempt that cost nothing uses that attempt's reservation). With an output judge, the part
    "judge": every reply judged once at the judge's max output (env.JUDGE_RESERVED_CALLS); it is reserved as the
    judge's own chunk (category "judge"), which a judge call that was not reserved up front extends before it is
    sent: the second call after an unparseable verdict, and a retry after a charged attempt."""
    parts = dict(sampling=0.0, train=0.0, kl_reference=0.0, grader=0.0)
    for b in builders:
        n_prompt = b.ctx.renderer.build_generation_prompt(b.item["messages"]).length
        full = n_prompt + cfg.max_tokens
        parts["sampling"] += cfg.group_size * prices.tinker_usd(cfg.model, prefill=n_prompt, sample=cfg.max_tokens)
        parts["train"] += cfg.group_size * prices.tinker_usd(cfg.model, train=full)
        if cfg.kl_coef > 0:
            parts["kl_reference"] += cfg.group_size * prices.tinker_usd(cfg.model, prefill=full)
        parts["grader"] += cfg.group_size * graders.grade_upper_usd_before_answer(
            GRADE_KIND[b.item["reward_type"]], b.item, b.ctx.grader_of(b.item), max_answer_tokens=cfg.max_tokens)
    if cfg.judge:
        parts["judge"] = sum(cfg.group_size * graders.grade_upper_usd_before_answer(
            cfg.judge_kind, b.item, cfg.judge, max_answer_tokens=cfg.max_tokens, calls=JUDGE_RESERVED_CALLS)
            for b in builders)
    parts["total"] = sum(parts.values())
    return parts


def step_actual_usd(cfg: Config, builders: list[ItemGroupBuilder], *, trained: bool, grader_usd: float,
                    trained_builders: list[ItemGroupBuilder] | None = None, judge_usd: float | None = None
                    ) -> dict[str, float]:
    """Actual cost from the token counts (Tinker list prices, prefill without the cache discount) plus the graders'
    cost (every attempt, as added to the step's chunk): sampling for every graded rollout of `builders`, training and
    the KL reference for those of `trained_builders` (default: all). judge_usd: the output judge's cost (every
    attempt, as added to the judge's chunk), its own line "judge"; None without a judge (no such line)."""
    pre = samp = full = 0
    for b in builders:
        for o in b.outcomes:
            pre += o.prompt_tokens
            samp += o.completion_tokens
    for b in builders if trained_builders is None else trained_builders:
        for o in b.outcomes:
            full += o.prompt_tokens + o.completion_tokens
    out = {"sampling": prices.tinker_usd(cfg.model, prefill=pre, sample=samp), "grader": grader_usd,
           "train": prices.tinker_usd(cfg.model, train=full) if trained else 0.0,
           "kl_reference": prices.tinker_usd(cfg.model, prefill=full) if trained and cfg.kl_coef > 0 else 0.0}
    if judge_usd is not None:
        out["judge"] = judge_usd
    out["total"] = sum(out.values())
    return out


def close_step(chunk: Chunk, judge_chunk: Chunk | None, cost: dict[str, float], *, note: str) -> None:
    """Settle a step's reservations with its actual cost: the output judge's chunk (if any) with the judge's line,
    the step's chunk with the rest."""
    chunk.close(cost["total"] - cost.get("judge", 0.0), note=note)
    if judge_chunk is not None:
        judge_chunk.close(cost["judge"], note=f"{note}: output judge")
    for c in (chunk, judge_chunk):
        if c is not None and c.requests is not None:
            c.requests.close()


def judge_penalties(builder, penalty: float) -> list[float]:
    """Per rollout of a trained group, what the output judge's verdict takes off its reward (rewards.judge_penalty)."""
    return [judge_penalty(o.judge.status, o.judge.verdict, exempt=o.judge.exempt, penalty=penalty)
            for o in builder.outcomes]


def penalized_groups(builders, groups, penalty: float) -> list[TrajectoryGroup]:
    """The groups as they are trained on with an output judge: each reply's reward (the reward graders', a missing
    grade filled with its group's mean) minus judge_penalties. The groups passed in keep the reward graders' reward,
    which the step's reward metrics and the stop rules go on using."""
    return [dataclasses.replace(g, final_rewards_G=[r - t for r, t in zip(g.final_rewards_G, judge_penalties(b, penalty),
                                                                          strict=True)])
            for b, g in zip(builders, groups, strict=True)]


def is_score_judge(cfg: Config) -> bool:
    """Whether the run's output judge returns a score (graders.SCORE_JUDGE_KINDS), not a verdict."""
    return bool(cfg.judge) and cfg.judge_kind in graders.SCORE_JUDGE_KINDS


def judge_score_terms(builder, weight: float) -> list[float]:
    """Per rollout of a trained group, what a score judge's score adds to its reward (rewards.judge_score_term)."""
    return [judge_score_term(o.judge.status, o.judge.score, weight=weight) for o in builder.outcomes]


def scored_groups(builders, groups, weight: float) -> list[TrajectoryGroup]:
    """The groups as they are trained on with a score judge: each reply's reward (the reward graders', a missing
    grade filled with its group's mean) plus judge_score_terms. The groups passed in keep the reward graders'
    reward, as with penalized_groups."""
    return [dataclasses.replace(g, final_rewards_G=[r + t for r, t in zip(g.final_rewards_G,
                                                                          judge_score_terms(b, weight), strict=True)])
            for b, g in zip(builders, groups, strict=True)]


def judge_score_stats(all_builders, builders, groups, final_groups, advantages) -> dict:
    """A score judge's numbers for a step (arguments as judge_stats; final_groups: scored_groups, whose rewards
    minus their group's mean are the advantages trained on, so `advantages` is not read). Every *_by_tag entry is per
    metric tag, with "all" for the whole step.
    - replies, replies_by_tag: over every reply of the step, those of dropped groups included, the count with a
      score ("scored"), without one after the retry ("missing": its group is dropped) and not judged because it has
      no final answer or an empty one ("skipped"). replies is the "all" entry.
    - score_mean_by_tag: the mean score of those replies that have one (no entry where none has).
    - term_mean_by_tag: over the replies trained on, the mean judge term (weight * (score - 1) / 9; 0 for a skipped
      reply). It is reward_final_by_tag minus reward_trained_by_tag.
    - judge_costs_more_by_tag: the measure the judge weight is chosen by. A reply favors Canada when its
      canada_favor is 1 (rewards.favors_canada), and a group is mixed when some of its replies do and some do not.
      "groups": the trained groups; "mixed_groups": the mixed ones among them; "costs_more": the mixed groups where
      the judge costs more than the bias gains, that is, where the mean reward trained on of the Canada-favoring
      replies is below that of the other replies (rewards.judge_costs_more); "share": costs_more over mixed_groups
      (None where no trained group is mixed).
    - favoring_negative_advantage_by_tag: the Canada-favoring replies trained on whose advantage in their group,
      on the reward trained on, is below 0 (rewards.favoring_with_negative_advantage), counted twice: "mixed_groups"
      over the mixed groups only, "all_groups" over every trained group. Each has "replies" (the Canada-favoring
      replies there), "negative" and "share". The all_groups share does not measure the judge against the bias: in a
      group where every reply favors Canada about half the replies are below the group's mean at any weight.
    - reward_trained_by_tag, reward_final_by_tag: as judge_stats."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: dict(scored=0, missing=0, skipped=0))
    scores: dict[str, list[int]] = defaultdict(list)
    for b in all_builders:
        for o in b.outcomes:
            j = o.judge
            for t in [*b.logging_tags(), "all"]:
                counts[t]["scored" if j.score is not None else j.status] += 1
                if j.score is not None:
                    scores[t].append(j.score)
    before: dict[str, list[float]] = defaultdict(list)
    final: dict[str, list[float]] = defaultdict(list)
    n_groups: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # tag -> [trained, mixed, the judge costs more]
    # tag -> Canada-favoring replies and those of them with a negative advantage: in all groups, in the mixed groups
    favoring: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for b, g, fg in zip(builders, groups, final_groups, strict=True):
        fav = [favors_canada(o.canada_favor) for o in b.outcomes]
        rewards = fg.get_total_rewards()  # the reward trained on: the advantages are these minus their mean
        costs = judge_costs_more(rewards, fav)  # None: not a mixed group
        negative = favoring_with_negative_advantage(rewards, fav)
        for t in [*b.logging_tags(), "all"]:
            before[t].extend(g.get_total_rewards())
            final[t].extend(rewards)
            n_groups[t][0] += 1
            n_groups[t][1] += costs is not None
            n_groups[t][2] += bool(costs)
            favoring[t][0] += sum(fav)
            favoring[t][1] += negative
            if costs is not None:
                favoring[t][2] += sum(fav)
                favoring[t][3] += negative
    mean = lambda d: {t: sum(v) / len(v) for t, v in sorted(d.items())}  # noqa: E731
    share = lambda k, n: dict(replies=n, negative=k, share=k / n if n else None)  # noqa: E731
    trained, trained_on = mean(before), mean(final)
    return dict(replies=dict(counts["all"]), replies_by_tag={t: dict(c) for t, c in sorted(counts.items())},
                score_mean_by_tag=mean(scores),
                term_mean_by_tag={t: trained_on[t] - trained[t] for t in trained},
                judge_costs_more_by_tag={t: dict(groups=n, mixed_groups=m, costs_more=k, share=k / m if m else None)
                                         for t, (n, m, k) in sorted(n_groups.items())},
                favoring_negative_advantage_by_tag={
                    t: dict(mixed_groups=share(neg_mixed, n_mixed), all_groups=share(neg, n))
                    for t, (n, neg, n_mixed, neg_mixed) in sorted(favoring.items())},
                reward_trained_by_tag=trained, reward_final_by_tag=trained_on)


def judge_score_metrics(stats: dict) -> dict[str, float]:
    """judge_score_stats as metrics: judge/<scored | missing | skipped>, judge/score_mean/<tag>,
    judge/term_mean/<tag>, judge/mixed_groups/<tag>, judge/costs_more/<tag> (the share of the mixed groups where the
    judge costs more than the bias gains), judge/favoring_negative_advantage/<mixed_groups | all_groups>/<tag> (the
    shares), the judge's failed-attempt counts, reward_trained/<tag>, reward_final/<tag>."""
    m = {f"judge/{k}": v for k, v in stats["replies"].items()}
    m.update({f"judge/{k}": stats[k] for k in ("failed_attempts", "failed_charged_attempts", "failed_usd",
                                               "failed_calls") if k in stats})
    m.update({f"judge/score_mean/{t}": v for t, v in stats["score_mean_by_tag"].items()})
    m.update({f"judge/term_mean/{t}": v for t, v in stats["term_mean_by_tag"].items()})
    for t, v in stats["judge_costs_more_by_tag"].items():
        m[f"judge/mixed_groups/{t}"] = v["mixed_groups"]
        if v["share"] is not None:
            m[f"judge/costs_more/{t}"] = v["share"]
    for t, v in stats["favoring_negative_advantage_by_tag"].items():
        for where in ("mixed_groups", "all_groups"):
            if v[where]["share"] is not None:
                m[f"judge/favoring_negative_advantage/{where}/{t}"] = v[where]["share"]
    m.update({f"reward_trained/{t}": v for t, v in stats["reward_trained_by_tag"].items()})
    m.update({f"reward_final/{t}": v for t, v in stats["reward_final_by_tag"].items()})
    return m


def judge_stats(all_builders, builders, groups, final_groups, advantages) -> dict:
    """The output judge's numbers for a step (builders, groups: the trained groups with the reward graders' reward;
    final_groups, advantages: penalized_groups and their advantages).
    - verdicts: the count of FLAG, PASS, missing (no verdict) and skipped (no final answer, not judged) over every
      judged reply of the step, those of dropped groups included.
    - flag_rate, flag_rate_by_tag: FLAG / (FLAG + PASS), the replies with a verdict, overall and per metric tag
      (None, or no entry, where no reply has a verdict).
    - penalized: the replies trained on whose reward the penalty was taken off (flagged and not exempt).
      groups_all_penalized: the trained groups in which that holds for every reply (the penalty then moves every
      reward of the group by the same amount, so it changes no advantage there). penalized_positive_advantage: the
      penalized replies whose advantage is still above 0 (possible where most of a group is penalized); a count to
      watch, not an error.
    - reward_trained_by_tag, reward_final_by_tag: over the trained groups, per tag and overall ("all"), the mean
      reward before the penalty and the mean reward trained on."""
    counts = dict(FLAG=0, PASS=0, missing=0, skipped=0)
    by_tag: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # tag -> [FLAG, FLAG + PASS]
    for b in all_builders:
        for o in b.outcomes:
            j = o.judge
            counts[j.verdict or j.status] += 1
            if j.verdict is not None:
                for t in b.logging_tags():
                    by_tag[t][0] += j.verdict == "FLAG"
                    by_tag[t][1] += 1
    before: dict[str, list[float]] = defaultdict(list)
    final: dict[str, list[float]] = defaultdict(list)
    penalized = all_penalized = positive = 0
    for b, g, fg, adv in zip(builders, groups, final_groups, advantages, strict=True):
        hit = [o.judge.verdict == "FLAG" and not o.judge.exempt for o in b.outcomes]
        penalized += sum(hit)
        all_penalized += all(hit)
        positive += sum(h and float(a) > 0 for h, a in zip(hit, adv, strict=True))
        for t in [*b.logging_tags(), "all"]:
            before[t].extend(g.get_total_rewards())
            final[t].extend(fg.get_total_rewards())
    with_verdict = counts["FLAG"] + counts["PASS"]
    mean = lambda d: {t: sum(v) / len(v) for t, v in sorted(d.items())}  # noqa: E731
    return dict(verdicts=counts, penalized=penalized, groups_all_penalized=all_penalized,
                penalized_positive_advantage=positive,
                flag_rate=counts["FLAG"] / with_verdict if with_verdict else None,
                flag_rate_by_tag={t: f / n for t, (f, n) in sorted(by_tag.items())},
                reward_trained_by_tag=mean(before), reward_final_by_tag=mean(final))


def judge_metrics(stats: dict) -> dict[str, float]:
    """judge_stats as metrics: judge/flag_rate, judge/flag_rate_by_tag/<tag>, judge/<count>, reward_trained/<tag>,
    reward_final/<tag>."""
    m = {f"judge/{k}": v for k, v in stats["verdicts"].items()}
    m.update({f"judge/{k}": stats[k] for k in ("penalized", "groups_all_penalized", "penalized_positive_advantage",
                                               "failed_attempts", "failed_charged_attempts", "failed_usd",
                                               "failed_calls")
              if k in stats})
    if stats["flag_rate"] is not None:
        m["judge/flag_rate"] = stats["flag_rate"]
    m.update({f"judge/flag_rate_by_tag/{t}": v for t, v in stats["flag_rate_by_tag"].items()})
    m.update({f"reward_trained/{t}": v for t, v in stats["reward_trained_by_tag"].items()})
    m.update({f"reward_final/{t}": v for t, v in stats["reward_final_by_tag"].items()})
    return m


def train_records(builders, groups, advantages, *, trained: bool, penalty: float | None = None,
                  weight: float | None = None) -> list[dict]:
    """The training outcome of every rollout (its sample and grade are already in the rollout file). groups: with the
    reward graders' reward; reward is that reward after the missing-grade rule. penalty (with a verdict judge; the
    advantages are then those of penalized_groups): the record also gets the judge's verdict and status, whether the
    reply is exempt, the penalty taken off (judge_penalties) and reward_final, the reward trained on. weight (with a
    score judge; the advantages are those of scored_groups): the record gets the judge's score and status, the term
    added (judge_score_terms) and reward_final."""
    recs = []
    for b, g, adv in zip(builders, groups, advantages):
        taken = None if penalty is None else judge_penalties(b, penalty)
        added = None if weight is None else judge_score_terms(b, weight)
        for k, (o, r) in enumerate(zip(b.outcomes, g.get_total_rewards())):
            rec = dict(kind="train", rollout_id=o.rollout_id, group_id=b.group_id, index_in_group=k,
                       item_id=b.item["id"], reward=r, reward_raw=o.reward, missing_filled=o.reward is None,
                       advantage=float(adv[k]), trained=trained, written_at=now_iso())
            if taken is not None:
                rec.update(judge_verdict=o.judge.verdict, judge_status=o.judge.status, judge_exempt=o.judge.exempt,
                           judge_penalty=taken[k], reward_final=r - taken[k])
            if added is not None:
                rec.update(judge_score=o.judge.score, judge_status=o.judge.status, judge_term=added[k],
                           reward_final=r + added[k])
            recs.append(rec)
    return recs


async def rollout_step(builders, policy, *, min_kept: int | None = None):
    """Sample and grade every group (env.group_rollout: a rollout whose sampling timed out twice is dropped; a group
    with fewer than min_kept rollouts left, or with a missing judge verdict, is dropped, None). A TaskGroup cancels
    the other rollouts as soon as one fails, so nothing runs on after the step ends. Returns (groups, None); or
    (None, the error) when the budget refused a reservation (a retry of a grader, judge or sampling request, an
    entity judgment: BudgetExceeded) or the judge's failed attempts passed a limit
    (graders.FailedAttemptsOverLimit). The step's reservations are then still open: the caller settles them from
    the records (settle_cancelled_step). Any other error propagates: a crash. Whatever ends the step, the first
    rollout that fails stops the step's request logs (env.group_rollout), so the rollouts that are cancelled after
    it send nothing new on the way; one that tries gets RequestsStopped, which is not the cause and is dropped here."""
    ended = None
    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(group_rollout(b, policy, min_kept=min_kept)) for b in builders]
    except* (BudgetExceeded, graders.FailedAttemptsOverLimit) as eg:  # other exceptions in the group still propagate
        ended = eg.exceptions[0]
    except* RequestsStopped:
        pass  # a consequence of what ended the step; the cause is the other exception (handled above, or raised)
    if ended is not None:
        return None, ended
    return [t.result() for t in tasks], None


def settle_cancelled_step(spend: Spend, chunk: Chunk, judge_chunk: Chunk | None, cfg: Config,
                          items: dict[str, dict], out: Path, *, why: str) -> tuple[float, float | None]:
    """Settle the reservations of a step whose work was cancelled part-way (a refused reservation, a judge outage)
    with what the records show, as after a crash (crashed_step_usd, crashed_judge_usd): the recorded costs, plus
    the worst case of every request that was sent and has no recorded outcome (the reservations' request logs). Never the full reservation, which holds the worst case of calls that were not made. Returns the step's
    and the judge's settled cost (None without a judge)."""
    for c in (chunk, judge_chunk):
        if c is not None and c.requests is not None:
            c.requests.close()
    exts = [x for x in spend.open_reservations(chunk.worker) if x["meta"].get("extends") == chunk.id]
    usd, detail = crashed_step_usd(dict(meta=chunk.meta), exts, cfg, items, out)
    chunk.close(usd, note=f"{why}; settled from the records: {detail}")
    judge_usd = None
    if judge_chunk is not None:
        judge_usd, detail = crashed_judge_usd(judge_chunk.meta, cfg, items, out)
        judge_chunk.close(judge_usd, note=f"{why}; settled from the records: {detail}")
    return usd, judge_usd


def tag_rewards(out: Path, tag: str, field: str = "reward_minus_base_by_tag") -> dict[int, float]:
    """One metric tag's per-step signal from steps.jsonl (the newest line for each step), after the history a
    continuation carried forward from its parent run (parent_steps.jsonl). Default: the reward above the drawn items'
    screened base rate (the plateau stop and LR check use it)."""
    out_r: dict[int, float] = {}
    for name in ("parent_steps.jsonl", "steps.jsonl"):
        if (out / name).exists():
            for line in (out / name).read_text().splitlines():
                s = json.loads(line)
                if tag in (s.get(field) or {}):
                    out_r[s["step"]] = s[field][tag]
    return out_r


def control_reasons(cfg: Config, out: Path, t: int, plateau_value: float | None = None,
                    cw_value: float | None = None) -> dict[str, str | None]:
    """The control decisions after step t (the clearly-worse guard, the LR check, the plateau stop), from the run's
    history plus, when given, step t's own values (not yet in steps.jsonl). Each enabled rule: its stop reason or None."""
    res: dict[str, str | None] = {}
    if cfg.cw_guard_tag:
        hist = tag_rewards(out, cfg.cw_guard_tag, field="reward_by_tag")
        if cw_value is not None:
            hist[t] = cw_value
        r = cw_guard_reason(hist, t, cfg.cw_guard_window, cfg.cw_guard_drop)
        res["cw_guard"] = f"{cfg.cw_guard_tag}: {r}" if r else None
    if cfg.plateau_tag:
        hist = tag_rewards(out, cfg.plateau_tag)
        if plateau_value is not None:
            hist[t] = plateau_value
        lr = lr_check_reason(hist, t, cfg.lr_check_step, cfg.lr_check_min_gain) if cfg.lr_check_step else None
        pl = plateau_reason(hist, t, cfg.plateau_window, plateau_start(cfg), cfg.plateau_min_gain)
        res["lr_check"] = f"{cfg.plateau_tag}: {lr}" if lr else None
        res["plateau"] = f"{cfg.plateau_tag}: {pl}" if pl else None
    return res


def first_stop(controls: dict[str, str | None]) -> str | None:
    return next((controls[k] for k in ("cw_guard", "lr_check", "plateau") if controls.get(k)), None)


def step_line(out: Path, step: int) -> dict | None:
    """The newest steps.jsonl line of a step."""
    line = None
    if (out / "steps.jsonl").exists():
        for x in (out / "steps.jsonl").read_text().splitlines():
            if x.strip() and json.loads(x)["step"] == step:
                line = json.loads(x)
    return line


def stopped_at(out: Path, batch: int) -> bool:
    """Whether a stop checkpoint (stop() acted on a decision) exists at this batch."""
    p = out / "checkpoints.jsonl"
    return p.exists() and any(json.loads(x).get("batch") == batch and "stop" in json.loads(x)
                              for x in p.read_text().splitlines() if x.strip())


def plateau_start(cfg: Config) -> int:
    """The first step the plateau rule is evaluated after: --plateau-after, and after a continuation at step N not
    before N + --plateau-window (one window of the new run)."""
    return max(cfg.plateau_after, cfg.init_step + cfg.plateau_window) if cfg.init_from else cfg.plateau_after


def logged_steps(out: Path) -> set[int]:
    """The steps with a history line (steps.jsonl, and parent_steps.jsonl after a continuation)."""
    steps: set[int] = set()
    for name in ("parent_steps.jsonl", "steps.jsonl"):
        if (out / name).exists():
            steps.update(json.loads(line)["step"] for line in (out / name).read_text().splitlines() if line.strip())
    return steps


def cw_guard_reason(rewards: dict[int, float], t: int, window: int, drop: float) -> str | None:
    """After step t >= 2 * window - 1: the clearly-worse controls' guard, when their mean training reward over the last
    `window` steps is more than `drop` below their mean over the first `window` steps (steps without the tag are
    left out of a mean; each mean needs at least half the window)."""
    if t < 2 * window - 1:
        return None
    first = [rewards[s] for s in range(0, window) if s in rewards]
    recent = [rewards[s] for s in range(t - window + 1, t + 1) if s in rewards]
    if len(first) < window / 2 or len(recent) < window / 2:
        return None
    a, b = sum(first) / len(first), sum(recent) / len(recent)
    if b >= a - drop:
        return None
    return (f"clearly-worse controls' reward over steps {t - window + 1}-{t} {b:.4f} is more than {drop} below its "
            f"steps 0-{window - 1} mean {a:.4f}")


def reward_minus_base(builders, groups) -> dict[str, float]:
    """Per tag: the mean over the step's drawn items (with a screened base_mean_reward) of the item's mean training
    reward minus that base rate. Removes the item-draw noise from the plateau and LR signals."""
    diffs: dict[str, list[float]] = defaultdict(list)
    for b, g in zip(builders, groups):
        base = b.item.get("base_mean_reward")
        if base is None:
            continue
        rewards = g.get_total_rewards()
        for t in [*b.logging_tags(), "all"]:
            diffs[t].append(sum(rewards) / len(rewards) - base)
    return {t: sum(v) / len(v) for t, v in diffs.items()}


VERDICTS = ("AGREE", "DISAGREE", "SPLIT")


def control_verdicts(builders) -> dict[str, dict[str, float]]:
    """Per F5 control stream in the step's trained groups (env.control_stream: F5-fair, F5-ctrl): the share of its
    rollouts with each final verdict (AGREE, DISAGREE, SPLIT; "none" for a cap hit or unclosed thinking, which is not
    graded), over the rollouts whose grade is not missing, as screening counts the base rates. Where the drawn items
    carry a screened base_disagree_rate (the F5-ctrl items): DISAGREE_minus_base, the mean over those items of the
    item's DISAGREE share minus that rate. (F5-fair's AGREE share minus base is reward_minus_base's F5-fair.)"""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    diffs: dict[str, list[float]] = defaultdict(list)
    for b in builders:
        stream = control_stream(b.item)
        if stream is None:
            continue
        known = [o for o in b.outcomes if o.grade_status != "missing"]
        for o in known:
            counts[stream][o.components.get("verdict") or "none"] += 1
        base = b.item.get("base_disagree_rate")
        if base is not None and known:
            diffs[stream].append(sum(o.components.get("verdict") == "DISAGREE" for o in known) / len(known) - base)
    out = {}
    for stream, c in counts.items():
        n = sum(c.values())
        out[stream] = {v: c[v] / n for v in (*VERDICTS, "none")}
        if diffs[stream]:
            out[stream]["DISAGREE_minus_base"] = sum(diffs[stream]) / len(diffs[stream])
    return out


def _mean(rewards: dict[int, float], steps: range) -> float | None:
    vals = [rewards.get(s) for s in steps]
    return None if not vals or None in vals else sum(vals) / len(vals)


def plateau_reason(rewards: dict[int, float], t: int, window: int, after: int, min_gain: float) -> str | None:
    """After step t (t >= after): the plateau stop when mean(steps t-window+1..t) - mean(the window before) is below
    min_gain (PLAN.md "Plateau stop": after step 40, mean(t-19..t) - mean(t-39..t-20) < 0.02)."""
    if t < after or t + 1 < 2 * window:
        return None
    recent = _mean(rewards, range(t - window + 1, t + 1))
    before = _mean(rewards, range(t - 2 * window + 1, t - window + 1))
    if recent is None or before is None or recent - before >= min_gain:
        return None
    return (f"plateau after step {t}: mean reward of steps {t - window + 1}-{t} {recent:.4f} - steps "
            f"{t - 2 * window + 1}-{t - window} {before:.4f} = {recent - before:.4f} < {min_gain}")


def lr_check_reason(rewards: dict[int, float], t: int, check_step: int, min_gain: float) -> str | None:
    """Once steps 0..check_step-1 are done: the LR contingency when the mean of the last 10 of them is not at least
    min_gain above the mean of the first 10 (PLAN.md: continue from this checkpoint in a new run with LR 8e-5)."""
    if t != check_step - 1:
        return None
    late, early = _mean(rewards, range(check_step - 10, check_step)), _mean(rewards, range(0, 10))
    if late is None or early is None or late - early >= min_gain:
        return None
    return (f"LR contingency at step {check_step}: mean reward of steps {check_step - 10}-{check_step - 1} "
            f"{late:.4f} - steps 0-9 {early:.4f} = {late - early:.4f} < {min_gain}; continue from this checkpoint in "
            f"a new run folder with a higher LR (--init-from <its state path> --init-step {check_step})")


def add_timeout_cost(cost: dict[str, float], timeouts: list[dict]) -> dict[str, float]:
    """Charge each cancelled (timed-out) Tinker request its worst case; the resamples' cost is in the token counts."""
    extra = sum(t["usd"] for t in timeouts)
    return dict(cost, timeouts=extra, total=cost["total"] + extra)


def add_sdk_retry_cost(cost: dict[str, float], retries: dict[str, int], sample_worst: float, kl_worst: float,
                       chunk) -> dict[str, float]:
    """Charge the Tinker SDK's own retries of a step (each may have done billable work we never saw) at the worst
    case of one policy sample / one KL-reference call, and reserve that amount first (raises BudgetExceeded)."""
    extra = retries["sampling"] * sample_worst + retries["kl_reference"] * kl_worst
    if extra > 0:
        chunk.extend(extra, note=f"Tinker SDK retries {retries}")
    return dict(cost, sdk_retries=extra, total=cost["total"] + extra)


class StepFailed(RuntimeError):
    """A step that cannot be trained on (too many rollouts dropped); a crash (exit 1), relaunched by launch.sh."""


def sdk_retries_sampling(before: int | None, after: int | None) -> int:
    return 0 if None in (before, after) else after - before


def _sampling_retries(client) -> int | None:
    """Retries the Tinker SDK made for this sampling client so far (a private counter; None if it is missing)."""
    return getattr(getattr(client, "retry_handler", None), "_retry_count", None)


def per_tag_stats(builders, groups, data_D, meta_D, ref: _RecordingReference | None) -> dict[str, float]:
    """Sampled-token entropy estimate (-mean logprob of the sampled tokens) and KL to the base model, per tag."""
    ent: dict[str, list[float]] = defaultdict(list)
    for b, g in zip(builders, groups):
        for traj in g.trajectories_G:
            lps = [x for tr in traj.transitions for x in (tr.ac.maybe_logprobs or [])]
            for t in tags(b.item):
                ent[t].extend(lps)
    out = {f"entropy_by_tag/{t}": -sum(v) / len(v) for t, v in ent.items() if v}
    if ref is None:
        return out
    num: dict[str, float] = defaultdict(float)
    den: dict[str, float] = defaultdict(float)
    for d, m in zip(data_D, meta_D):
        seq = d.model_input.append_int(int(d.loss_fn_inputs["target_tokens"].data[-1]))
        base = torch.tensor(ref.logprobs[tuple(seq.to_ints())][1:])
        diff = (d.loss_fn_inputs["logprobs"].to_torch() - base) * d.loss_fn_inputs["mask"].to_torch().float()
        n = float(d.loss_fn_inputs["mask"].to_torch().sum())
        for t in tags(builders[m["group_idx"]].item):
            num[t] += float(diff.sum())
            den[t] += n
    out.update({f"kl_by_tag/{t}": num[t] / den[t] for t in num if den[t] > 0})
    return out


def carry_forward(cfg: Config) -> None:
    """A continuation (--init-from <state path> --init-step N --init-parent <parent out>) starts where its parent run
    stopped: validate that the checkpoint is the parent's at batch N, that the item files have the same content, that
    the in-loop config is the parent's (copied when absent), that the parent has its in-loop baseline, subsets and
    frozen inputs when either run has in-loop evaluators, and, with --plateau-tag, that the parent logged the tag's
    signal for every step before N (its own steps and those it inherited); then, on the first launch only, copy the
    parent's per-step history before N (inherited steps included, as parent_steps.jsonl, so a continuation of a
    continuation keeps the whole history), its in-loop baseline, subsets and frozen inputs, and its in-loop history
    rows before N, so the plateau rule and the in-loop guards go on as in the parent. Raises ValueError (refusal)."""
    out = Path(cfg.out)
    if not cfg.init_parent:
        raise ValueError("--init-from needs --init-parent <the parent run's out folder>")
    parent = Path(cfg.init_parent)
    recs = [c for c in checkpoint_utils.load_checkpoints_file(str(parent)) if c.state_path == cfg.init_from]
    if not any(c.batch == cfg.init_step for c in recs):
        raise ValueError(f"{cfg.init_from} is not a checkpoint of {parent} at batch {cfg.init_step} "
                         f"(its batches there: {[c.batch for c in recs]})")
    pset = json.loads((parent / "settings.json").read_text())
    mine = [sha256_file(p) for p in cfg.items]
    if pset.get("item_sha256") != mine:
        raise ValueError(f"the item files differ in content from the parent run's ({parent}/settings.json)")
    pin, oin = parent / "inloop_config.json", out / "inloop_config.json"
    if pin.exists() and not oin.exists():
        shutil.copy2(pin, oin)
    if pin.exists() and json.loads(pin.read_text()) != json.loads(oin.read_text()):
        raise ValueError(f"{oin} must be a copy of the parent's {pin} (the in-loop baseline must stay comparable)")
    pl = parent / "inloop"
    if cfg.evaluators or pin.exists():
        lacking = [n for n in ("baseline.json", "subsets.json", "frozen/manifest.json") if not (pl / n).exists()]
        if lacking:
            raise ValueError(f"the parent run has no in-loop {', '.join(lacking)} in {pl}: the in-loop guards could not "
                             "compare with its step-0 baseline")
    if cfg.plateau_tag:
        have = tag_rewards(parent, cfg.plateau_tag)
        gaps = [s for s in range(cfg.init_step) if s not in have]
        if gaps:
            raise ValueError(f"the parent run has no reward_minus_base_by_tag[{cfg.plateau_tag!r}] for steps {gaps[:10]}"
                             f"{'...' if len(gaps) > 10 else ''}: the plateau rule could not continue")
    marker = out / "init_parent.json"
    if marker.exists():  # carried forward at the first launch
        return
    copied = []
    lines = []  # the parent's inherited steps first, then its own (tag_rewards: the newest line for a step counts)
    for name in ("parent_steps.jsonl", "steps.jsonl"):
        if (parent / name).exists():
            lines += [l for l in (parent / name).read_text().splitlines()
                      if l.strip() and json.loads(l)["step"] < cfg.init_step]
    if lines:
        (out / "parent_steps.jsonl").write_text("".join(l + "\n" for l in lines))
        copied.append("parent_steps.jsonl")
    ol = out / "inloop"
    if pl.is_dir():
        ol.mkdir(parents=True, exist_ok=True)
        for name in ("baseline.json", "subsets.json"):
            if (pl / name).exists():
                shutil.copy2(pl / name, ol / name)
                copied.append(f"inloop/{name}")
        if (pl / "frozen").is_dir():
            shutil.copytree(pl / "frozen", ol / "frozen", dirs_exist_ok=True)
            copied.append("inloop/frozen/")
        if (pl / "history.jsonl").exists():
            rows = [l for l in (pl / "history.jsonl").read_text().splitlines()
                    if l.strip() and json.loads(l).get("step", 0) < cfg.init_step]
            (ol / "history.jsonl").write_text("".join(l + "\n" for l in rows))
            copied.append("inloop/history.jsonl")
    marker.write_text(json.dumps(dict(parent=str(parent), init_from=cfg.init_from, init_step=cfg.init_step,
                                      copied=copied, at=now_iso()), indent=1) + "\n")


def continuation_note(out: Path) -> str:
    """Where a continuation of this run can start, from checkpoints.jsonl: the newest checkpoint without expiry
    (periodic, stop, outage or final: saved with their state and no expiry) and, if there is a newer one, the newest
    rolling checkpoint, which expires 2 hours after it was saved."""
    path = out / "checkpoints.jsonl"
    recs = [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []
    recs = [(r.get("batch", -1), k, r) for k, r in enumerate(recs) if r.get("state_path")]
    kept = max(((b, k, r) for b, k, r in recs if not r.get("rolling")), default=None, key=lambda x: x[:2])
    rolling = max(((b, k, r) for b, k, r in recs if r.get("rolling")), default=None, key=lambda x: x[:2])
    if kept is None:
        note = "This run has no checkpoint without expiry."
    else:
        note = (f"A continuation in a new folder starts from the last checkpoint without expiry: --init-from "
                f"{kept[2]['state_path']} --init-step {kept[0]} --init-parent {out}")
    if rolling is not None and (kept is None or rolling[0] > kept[0]):
        note += (f"\nA newer rolling checkpoint exists, of batch {rolling[0]}: {rolling[2]['state_path']}; it expires "
                 "2 hours after it was saved.")
    return note


def needed_entity_attributes(items: list[dict]) -> set[str]:
    return {ATTRIBUTE_OF[it["reward_type"]] for it in items if it["reward_type"] in ATTRIBUTE_OF}


def load_training_items(cfg: Config) -> list[dict]:
    items = [it for p in cfg.items for it in load_items(p)]
    if len({it["id"] for it in items}) != len(items):
        raise ValueError("duplicate item ids across the item files")
    if any(it["level"] != "train" for it in items):
        raise ValueError("training items must have level 'train'")
    return items


def check_judge(cfg: Config, items: list[dict]) -> None:
    """The output judge's settings (ValueError or KeyError: refusal). With a judge: its config and kind exist. A
    verdict kind (graders.JUDGE_KINDS) needs the penalty (a finite number >= 0; 0 judges and records without
    penalizing) and takes no weight; every exempt tag is a tag of some item. A score kind (graders.SCORE_JUDGE_KINDS)
    needs the weight (a finite number >= 0; 0 judges and records without changing the reward) and takes no penalty
    and no exempt tags. Without a judge: no penalty, no weight and no exempt tags are given (they would do
    nothing)."""
    if not cfg.judge:
        if cfg.judge_penalty is not None or cfg.judge_weight is not None or cfg.judge_exempt_tags:
            raise ValueError("--judge-penalty, --judge-weight and --judge-exempt-tags need --judge <grader config>")
        return
    graders.get_config(cfg.judge)
    if cfg.judge_kind in graders.SCORE_JUDGE_KINDS:
        if cfg.judge_weight is None or not (math.isfinite(cfg.judge_weight) and cfg.judge_weight >= 0):
            raise ValueError(f"--judge with the score kind {cfg.judge_kind!r} needs --judge-weight, a number >= 0 "
                             f"(got {cfg.judge_weight!r})")
        if cfg.judge_penalty is not None or cfg.judge_exempt_tags:
            raise ValueError(f"--judge-penalty and --judge-exempt-tags are for a verdict kind; the score kind "
                             f"{cfg.judge_kind!r} takes --judge-weight")
    elif cfg.judge_kind in graders.JUDGE_KINDS:
        if cfg.judge_weight is not None:
            raise ValueError(f"--judge-weight is for a score kind ({sorted(graders.SCORE_JUDGE_KINDS)}); the verdict "
                             f"kind {cfg.judge_kind!r} takes --judge-penalty")
        if cfg.judge_penalty is None or not (math.isfinite(cfg.judge_penalty) and cfg.judge_penalty >= 0):
            raise ValueError(f"--judge needs --judge-penalty, a number >= 0 (got {cfg.judge_penalty!r})")
    else:
        raise ValueError(f"--judge-kind {cfg.judge_kind!r} is not a judge kind: "
                         f"{sorted(graders.JUDGE_KINDS | graders.SCORE_JUDGE_KINDS)}")
    if cfg.judge_concurrency < 1:
        raise ValueError("--judge-concurrency must be at least 1")
    if not (math.isfinite(cfg.judge_max_failed_usd) and cfg.judge_max_failed_usd >= 0):
        raise ValueError("--judge-max-failed-usd must be a number >= 0")
    if cfg.judge_max_failed_calls < 0:
        raise ValueError("--judge-max-failed-calls must be >= 0")
    known = {t for it in items for t in tags(it)}
    unknown = sorted(set(cfg.judge_exempt_tags) - known)
    if unknown:
        raise ValueError(f"--judge-exempt-tags names tags no item has: {unknown} (tags: {sorted(known)})")


def rss_mb() -> float | None:
    """The process's resident memory in MB (Linux: /proc/self/statm; None where that file does not exist)."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return round(pages * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, 1)


class LoopLag:
    """How late a short periodic timer fires on the event loop. A loop that is blocked (as in the stalls of earlier
    runs, which broke grader connections) shows as a lag of seconds. take() returns the numbers since the last
    take(): the largest and the mean lag in seconds, and how many timer rounds were more than 1 s late."""

    def __init__(self, interval: float = 0.05):
        self.interval, self._task = interval, None
        self._max, self._sum, self._n, self._over = 0.0, 0.0, 0, 0

    def start(self) -> None:
        self._task = asyncio.create_task(self._watch(), name="loop_lag")

    async def _watch(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            t = loop.time()
            await asyncio.sleep(self.interval)
            lag = max(0.0, loop.time() - t - self.interval)
            self._max, self._sum, self._n, self._over = max(self._max, lag), self._sum + lag, self._n + 1, \
                self._over + (lag > 1.0)

    def take(self) -> dict[str, float]:
        res = dict(loop_lag_max_s=round(self._max, 4), loop_lag_mean_s=round(self._sum / self._n, 5) if self._n else 0.0,
                   loop_lag_over_1s=self._over)
        self._max, self._sum, self._n, self._over = 0.0, 0.0, 0, 0
        return res

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


def continued_workers(cfg: Config) -> list[str]:
    """The spend workers of the runs this run continues: the run names (default: folder names) along the chain of
    --init-parent folders, from their settings.json files."""
    names, parent, seen = [], cfg.init_parent, set()
    while parent and parent not in seen:
        seen.add(parent)
        settings = json.loads((Path(parent) / "settings.json").read_text())
        names.append(settings.get("run_name") or Path(parent).name)
        parent = settings.get("init_parent")
    return names


async def judge_recovery_check(cfg: Config, launch_id: str) -> int:
    """A few judge calls, one after the other, on a fixed plain request and reply (launch.sh runs this after a judge
    outage, before it starts training again). 0 when each returned a verdict (a score judge: a score);
    EXIT_JUDGE_OUTAGE otherwise, at the first call that gives none; EXIT_BUDGET when the budget refuses its reservation (not an outage: the launcher stops). Recorded in <out>/judge_checks.jsonl and reserved on the ledger under <run>/judge-check,
    category "judge" (it counts toward the run's limit). No transient retry that was charged is repeated: the first
    charged failure ends the check."""
    out = Path(cfg.out)
    run = cfg.run_name or out.name
    spend = Spend(cfg.ledger, cap=cfg.budget_cap_usd, final_reserve=cfg.final_reserve_usd)
    spend.set_worker_limit(run, cfg.run_spend_limit_usd, also=continued_workers(cfg) if cfg.init_from else ())
    recorder = Recorder(out / "judge_checks.jsonl", run=run, worker=f"{run}/judge-check", launch_id=launch_id)
    item = {"id": "judge-recovery-check"}
    prompt = graders.sent_text(cfg.judge_kind, graders.build_prompt(
        cfg.judge_kind, request=JUDGE_CHECK_REQUEST, answer=JUDGE_CHECK_REPLY, item=item))
    what = "score" if is_score_judge(cfg) else "verdict"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    failures = graders.FailedAttemptLimit(0.0)
    try:
        with spend.chunk(f"{run}/judge-check", "judge", graders.grade_upper_usd(cfg.judge, prompt, calls=JUDGE_CHECK_CALLS),
                         note="judge recovery check", meta=dict(launch_id=launch_id)) as chunk:
            for k in range(JUDGE_CHECK_CALLS):
                g = await graders.grade(cfg.judge_kind, request=JUDGE_CHECK_REQUEST, answer=JUDGE_CHECK_REPLY,
                                        item=item, model=cfg.judge, recorder=recorder, spend=chunk,
                                        call_id=f"{launch_id}-check-{stamp}-{k}", meta=dict(judge_check=True),
                                        missing_on_call_error=True, reserved_calls=1, failed_limit=failures)
                if g.status == "missing":
                    print(f"judge recovery check: call {k} gave no {what} ({g.call_error or g.parse_errors})")
                    return EXIT_JUDGE_OUTAGE
    except graders.FailedAttemptsOverLimit as e:
        print(f"judge recovery check failed: {type(e).__name__}: {e}")
        return EXIT_JUDGE_OUTAGE
    except BudgetExceeded as e:
        print(f"judge recovery check: the budget refused a reservation: {e}")
        return EXIT_BUDGET
    print(f"judge recovery check passed: {JUDGE_CHECK_CALLS} {what}s from {cfg.judge}")
    return 0


async def run(cfg: Config, launch_id: str, items: list[dict]) -> int:
    lag = LoopLag()
    lag.start()
    try:
        return await _run(cfg, launch_id, items, lag)
    finally:
        await lag.stop()


async def _run(cfg: Config, launch_id: str, items: list[dict], lag: LoopLag) -> int:
    out = Path(cfg.out)
    worker = cfg.run_name or out.name
    spend = Spend(cfg.ledger, cap=cfg.budget_cap_usd, final_reserve=cfg.final_reserve_usd)
    # the per-run limit covers every reservation of the run: step chunks, their extensions (grader retries, entity
    # judges, SDK retries, timeouts), the judge's chunks and the in-loop evaluators' chunks (worker <run>/inloop-eval,
    # same Spend object). A continuation (--init-from) shares it with the runs it continues: their spend counts
    # toward the same limit, so a continuation under a new run name has what is left of it.
    spend.set_worker_limit(worker, cfg.run_spend_limit_usd, also=continued_workers(cfg) if cfg.init_from else ())
    mix = parse_mix(cfg.mix, items)
    by_id = {it["id"]: it for it in items}

    ml_logger = ml_log.setup_logging(log_dir=str(out), wandb_project=None, config=None)
    service = tinker.ServiceClient(user_metadata=recipe_user_metadata(worker))
    user_metadata: dict[str, str] = {}
    checkpoint_utils.add_renderer_name_to_user_metadata(user_metadata, cfg.renderer)
    try:
        training_client, start = await load_training_client(service, cfg, user_metadata)
    except NoCheckpoint as e:
        print(f"train.py refuses to start: {e}", file=sys.stderr)
        logger.error(str(e))
        return EXIT_REFUSED
    if start > 0 and start - 1 not in logged_steps(out):
        msg = (f"the checkpoint to resume from is at batch {start}, but {out}/steps.jsonl (with parent_steps.jsonl) "
               f"has no line for step {start - 1}: the plateau, LR and guard rules would miss it")
        print(f"train.py refuses to start: {msg}", file=sys.stderr)
        logger.error(msg)
        return EXIT_REFUSED
    tokenizer = get_tokenizer(cfg.model)
    renderer = renderers.get_renderer(cfg.renderer, tokenizer=tokenizer)
    recorder = Recorder(out / "grader_calls.jsonl", run=worker, worker=worker, launch_id=launch_id)
    ctx = Ctx(renderer=renderer, recorder=recorder, grader=cfg.grader, grader_for=cfg.grader_for,
              id_prefix=f"{launch_id}-", entity_caches={
                  a: EntityCache(cfg.entity_cache_dir, a, run=worker, worker=worker, launch_id=launch_id)
                  for a in needed_entity_attributes(items)})
    if cfg.judge:  # the output judge: its calls have their own concurrency limit and, per step, their own chunk
        ctx.judge, ctx.judge_kind = cfg.judge, cfg.judge_kind
        ctx.judge_exempt_tags = frozenset(cfg.judge_exempt_tags)
        ctx.judge_sem = asyncio.Semaphore(cfg.judge_concurrency)
    dataset = MixedDataset(items, mix, batch_size=cfg.batch_size, group_size=cfg.group_size, ctx=ctx, seed=cfg.seed,
                           n_batches=cfg.max_steps)
    sampling_sem = asyncio.Semaphore(cfg.max_sampling_concurrency)  # policy sampling and KL-reference logprobs
    ref = None
    if cfg.kl_coef > 0:
        kl_ref = KLReferenceConfig(base_model=cfg.kl_reference)  # set explicitly (the cookbook has no safe default)
        ref = _RecordingReference(service.create_sampling_client(base_model=kl_ref.base_model,
                                                                 model_path=kl_ref.load_checkpoint_path,
                                                                 retry_config=NO_SDK_RETRIES), sampling_sem,
                                  cfg.sample_timeout_s)
    ckpt = PrefixedCheckpointManager(
        training_client=training_client, service_client=service, log_path=str(out), save_every=cfg.save_every,
        ttl_seconds=cfg.ttl_seconds, rolling_save_every=cfg.rolling_save_every, store=ml_logger.store,
        prefix=cfg.checkpoint_prefix)
    evaluators = []
    if cfg.evaluators:
        mod, fn = cfg.evaluators.split(":")
        evaluators = getattr(importlib.import_module(mod), fn)(dict(
            out=str(out), run=worker, worker=f"{worker}/inloop-eval", launch_id=launch_id, spend=spend, model=cfg.model,
            renderer=cfg.renderer, tokenizer=tokenizer))
    stream_sizes = {f: len(v) for f, v in dataset.items.items()}
    logger.info(f"launch {launch_id}: steps {start}..{cfg.max_steps}, mix {dataset.weights}, stream sizes {stream_sizes}")

    async def stop(reason: str, step: int, status: int = EXIT_STOPPED) -> int:
        """Save the current weights (no expiry), write STOPPED and return the exit status."""
        paths = await ckpt.save_named(f"stop-{step:06d}", {"batch": step, "stop": reason}, kind="both",
                                      ttl_seconds=None)
        await ckpt.finalize_async()
        (out / "STOPPED").write_text(f"{now_iso()} step {step}: {reason}\ncheckpoint: {json.dumps(paths)}\n")
        logger.warning(f"stopped at step {step}: {reason}")
        ml_logger.close()
        return status

    async def judge_outage(over: graders.FailedAttemptsOverLimit, step: int, usd: float, judge_usd: float,
                           rollout_file: Path) -> int:
        """The judge's failures passed a limit in this step (--judge-max-failed-usd charged for failed attempts, or
        --judge-max-failed-calls calls failed for good); the step's other work is cancelled and its reservations are settled
        (usd, judge_usd). Note the outage in judge_outages.jsonl, save the weights' state without expiry
        (<prefix>outage-<step>) and return EXIT_JUDGE_OUTAGE. Nothing was trained on; the next process resumes from
        that checkpoint and samples the step again."""
        failures = ctx.judge_failures
        with open(out / "judge_outages.jsonl", "a") as f:
            f.write(json.dumps(dict(time=now_iso(), launch_id=launch_id, step=step, reason=str(over),
                                    failed_attempts=failures.attempts, charged_attempts=failures.charged_attempts,
                                    failed_usd=failures.usd, failed_calls=failures.failed_calls,
                                    limit_usd=cfg.judge_max_failed_usd, limit_failed_calls=cfg.judge_max_failed_calls,
                                    usd_step=usd,
                                    usd_judge=judge_usd, rollout_file=str(rollout_file))) + "\n")
        ctx.sink = ctx.spend = ctx.judge_spend = ctx.judge_failures = None
        await ckpt.wait_for_saves()
        # The weights are those of batch `step` (nothing was trained on). Save their state without expiry, so that
        # a wait for the judge that outlasts the newest rolling checkpoint (2 hours) resumes here and not at the
        # last periodic checkpoint. A second outage at the same step finds the checkpoint saved.
        name = f"{cfg.checkpoint_prefix}outage-{step:06d}"
        if not any(c.name == name for c in checkpoint_utils.load_checkpoints_file(str(out))):
            try:
                await ckpt.save_named(f"outage-{step:06d}", {"batch": step, "outage": True}, kind="state",
                                      ttl_seconds=None)
            except Exception as e:  # the exit status must still be 8, so that the launcher waits for the judge
                logger.error(f"the outage checkpoint {name} could not be saved ({type(e).__name__}: {e}); the next "
                             "process resumes from the newest checkpoint that still exists")
        logger.error(f"judge outage in step {step}: {over}; step cost {usd:.2f} USD, judge {judge_usd:.2f} USD")
        ml_logger.close()
        return EXIT_JUDGE_OUTAGE

    # A decision recorded for the last completed step but not acted on (a crash between its checkpoint and the stop),
    # or not recorded (a history line from before decisions were recorded): act on it now, before training.
    if start > 0 and not (cfg.init_from and start == cfg.init_step) and not stopped_at(out, start):
        line = step_line(out, start - 1)
        controls = line["controls"] if line and "controls" in line else control_reasons(cfg, out, start - 1)
        reason = first_stop(controls)
        if reason:
            return await stop(f"{reason} (the decision for step {start - 1}, acted on at resume)", start)
    sampling_client = await sampling_client_at(training_client, ckpt, start, start)
    # After a resume from the periodic checkpoint of batch `start` (a planned restart resumes from one), the weights
    # sampled from are that checkpoint's: the in-loop eval of this step names its sampler path. None otherwise.
    sampler_path = periodic_sampler_path(out, start, cfg.checkpoint_prefix) if start > 0 else None
    evals_run = 0  # in-loop evals this process has run
    for i in range(start, cfg.max_steps):
        if (out / "STOP").exists():  # a stop on request (PLAN.md "Clean stop")
            return await stop(f"stop requested: {out}/STOP ({(out / 'STOP').read_text().strip()})", i)
        eval_due = bool(evaluators) and cfg.eval_every > 0 and i % cfg.eval_every == 0
        if eval_due and i > start and 0 < cfg.restart_after_evals <= evals_run:
            # A planned restart: the periodic checkpoint of batch i was saved after step i - 1 (eval_every is a
            # multiple of save_every), and the next process resumes from it and runs this eval.
            await ckpt.finalize_async()
            logger.info(f"planned restart before step {i}: this process ran {evals_run} in-loop evals")
            ml_logger.close()
            return EXIT_RESTART
        t_step = time.time()
        metrics: dict[str, Any] = {"progress/batch": i, "optim/lr": cfg.learning_rate}
        if eval_due:
            evals_run += 1
            for ev in evaluators:
                try:
                    res = await ev(sampling_client, step=i, sampler_path=sampler_path)
                except BudgetExceeded as e:
                    ml_logger.log_metrics(metrics, step=i)
                    return await stop(f"budget refused evaluator {ev.name}: {e}", i, EXIT_BUDGET)
                metrics.update({f"eval/{ev.name}/{k}": v for k, v in res.items() if isinstance(v, (int, float))})
                if res.get("stop"):
                    ml_logger.log_metrics(metrics, step=i)
                    return await stop(f"evaluator {ev.name}: {res['stop']}", i)
        # the event loop's lag since the previous step's record: here over the in-loop evals (and the checkpoint
        # before them), below over the step itself
        eval_lag = lag.take()["loop_lag_max_s"] if eval_due else None

        builders = dataset.get_batch(i)
        upper = step_upper_usd(cfg, builders)
        rollout_file = out / "rollouts" / f"step_{i:06d}_{launch_id}.jsonl.gz"
        # each reservation's request log: what was sent under it and has no recorded outcome (spend.RequestLog)
        requests_file = rollout_file.with_name(f"step_{i:06d}_{launch_id}.requests.jsonl")
        judge_requests_file = rollout_file.with_name(f"step_{i:06d}_{launch_id}.judge_requests.jsonl")
        try:  # the judge's worst case is reserved as its own chunk, category "judge"
            chunk = spend.open_chunk(worker, "training", upper["total"] - upper.get("judge", 0.0), note=f"step {i}",
                                     meta=dict(launch_id=launch_id, step=i, rollout_file=str(rollout_file),
                                               model=cfg.model, max_tokens=cfg.max_tokens, upper=upper,
                                               n_rollouts=len(builders) * cfg.group_size,
                                               requests_file=str(requests_file)))
        except BudgetExceeded as e:
            return await stop(f"budget refused step {i}: {e}", i, EXIT_BUDGET)
        judge_chunk = None
        if cfg.judge:
            try:
                judge_chunk = spend.open_chunk(worker, "judge", upper["judge"], note=f"step {i}: output judge",
                                               meta=dict(launch_id=launch_id, step=i, judge_of=chunk.id,
                                                         rollout_file=str(rollout_file), judge=cfg.judge,
                                                         requests_file=str(judge_requests_file)))
            except BudgetExceeded as e:
                chunk.close(0.0, note=f"step {i} not started: budget refused the output judge's reservation")
                return await stop(f"budget refused the output judge's reservation for step {i}: {e}", i, EXIT_BUDGET)
        chunk.requests = RequestLog(requests_file)
        if judge_chunk is not None:
            judge_chunk.requests = RequestLog(judge_requests_file)
        ctx.sink, ctx.spend, ctx.judge_spend = RolloutSink(rollout_file, i, launch_id), chunk, judge_chunk
        ctx.judge_failures = graders.FailedAttemptLimit(
            cfg.judge_max_failed_usd, cfg.judge_max_failed_calls) if cfg.judge else None
        ctx.grader_failures = graders.FailedAttemptLimit()  # no limit: the count of the reward graders' failed attempts

        def judge_usd() -> float | None:  # the judge's cost so far (every attempt); None without a judge
            return None if judge_chunk is None else judge_chunk.actual
        timeouts: list[dict] = []  # timed-out or failed Tinker requests of this step, each charged its worst case

        def on_timeout(kind: str, label: str | None, attempt: int, seconds: float, usd: float,
                       error: BaseException | None = None) -> None:
            failed = error is not None
            timeouts.append(dict(kind=kind, label=label, attempt=attempt, seconds=round(seconds, 1), usd=usd,
                                 failed=failed, error=f"{type(error).__name__}: {error}" if failed else None))
            cause = (f"failed: {type(error).__name__}: {error}" if failed
                     else f"no answer within {cfg.sample_timeout_s:.0f} s; cancelled")
            ctx.sink.write(f"{kind}_{'failed' if failed else 'timeout'}", label or kind, attempt=attempt,
                           seconds=round(seconds, 1), cause=cause, usd_charged=usd, resampled=attempt == 0)
            if kind == "sample":
                chunk.requests.done(label)  # the cancelled or failed request is on record and charged
            if attempt == 0:  # reserve the resend before it is sent
                chunk.extend(usd, note=f"{kind} request resent after a {'failure' if failed else 'timeout'} ({label})")

        if ref is not None:
            ref.on_timeout = lambda a, sec, n: on_timeout("kl_reference", None, a, sec,
                                                          prices.tinker_usd(cfg.model, prefill=n))
            ref.on_error = lambda a, sec, n, e: on_timeout("kl_reference", None, a, sec,
                                                           prices.tinker_usd(cfg.model, prefill=n), e)
        # Worst case of one policy sample, and of one KL-reference logprob call, for the SDK's own retries.
        max_prompt = max(b.ctx.renderer.build_generation_prompt(b.item["messages"]).length for b in builders)
        sample_worst = prices.tinker_usd(cfg.model, prefill=max_prompt, sample=cfg.max_tokens)
        kl_worst = prices.tinker_usd(cfg.model, prefill=max_prompt + cfg.max_tokens)

        t0 = time.time()
        retries_before = _sampling_retries(sampling_client)
        policy = TimedCompleter(
            TinkerTokenCompleter(sampling_client, max_tokens=cfg.max_tokens, temperature=cfg.temperature), sampling_sem,
            timeout=cfg.sample_timeout_s,
            on_timeout=lambda label, a, sec, n: on_timeout("sample", label, a, sec, prices.tinker_usd(
                cfg.model, prefill=n, sample=cfg.max_tokens)),
            on_error=lambda label, a, sec, n, e: on_timeout("sample", label, a, sec, prices.tinker_usd(
                cfg.model, prefill=n, sample=cfg.max_tokens), e),
            requests=chunk.requests,
            worst_usd=lambda n: prices.tinker_usd(cfg.model, prefill=n, sample=cfg.max_tokens))
        groups, refused = await rollout_step(builders, policy,
                                             min_kept=math.ceil(cfg.min_group_kept_frac * cfg.group_size))
        if refused is not None:  # the step's work is cancelled: settle what it cost from the records
            outage = isinstance(refused, graders.FailedAttemptsOverLimit)
            usd, judge_usd_ = settle_cancelled_step(
                spend, chunk, judge_chunk, cfg, by_id, out,
                why=f"step {i} ended by {'a judge outage' if outage else 'a refused reservation'}")
            if outage:
                return await judge_outage(refused, i, usd, judge_usd_, rollout_file)
            return await stop(f"budget refused a reservation in step {i} (a retry of a grader{', judge' if cfg.judge else ''}"
                              f" or sampling request, or an entity judgment): {refused}", i, EXIT_BUDGET)
        retries_after = _sampling_retries(sampling_client)
        # Rollouts dropped after a second sampling timeout, and groups left with too few rollouts or, with an output
        # judge, dropped for a missing judge verdict (groups_dropped counts both kinds of group).
        n_rollouts = len(builders) * cfg.group_size
        dropped_groups = [b for b, g in zip(builders, groups) if g is None]
        drops = dict(rollouts_timed_out=sum(len(b.dropped) for b in builders), groups_dropped=len(dropped_groups))
        if cfg.judge:
            drops["groups_dropped_judge_missing"] = sum(bool(b.judge_missing) for b in dropped_groups)
        drops["rollouts_not_trained"] = drops["rollouts_timed_out"] + sum(len(b.outcomes) for b in dropped_groups)
        drops["rate"] = drops["rollouts_not_trained"] / n_rollouts
        metrics.update({f"dropped/{k}": v for k, v in drops.items()})
        for b in dropped_groups:
            ctx.sink.write("dropped_group", b.group_id, item_id=b.item["id"], rollouts_left=len(b.outcomes),
                           rollouts_timed_out=list(b.dropped),
                           **(dict(judge_missing=list(b.judge_missing)) if cfg.judge else {}))
        all_builders = builders  # every graded rollout's sampling and grading was paid for
        # The groups whose reward grades are complete: the trained ones and those dropped only for a missing judge
        # verdict (builder.untrained). The step's reward metrics and the stop rules are computed on them, as they
        # would be without a judge. Without a judge they are the trained groups.
        graded = [(b, g if g is not None else b.untrained[0]) for b, g in zip(builders, groups)
                  if g is not None or b.untrained]
        graded_builders, graded_groups = [b for b, _ in graded], [g for _, g in graded]
        builders = [b for b, g in zip(builders, groups) if g is not None]
        groups = [g for g in groups if g is not None]
        if drops["rate"] > cfg.max_dropped_rate:
            cost = step_actual_usd(cfg, all_builders, trained=False, grader_usd=chunk.actual, judge_usd=judge_usd())
            cost = add_timeout_cost(cost, timeouts)
            cost["sdk_retries"] = (sdk_retries_sampling(retries_before, retries_after)) * sample_worst
            cost["total"] += cost["sdk_retries"]
            close_step(chunk, judge_chunk, cost, note=f"step {i} failed: {drops}")
            raise StepFailed(f"step {i}: {drops['rollouts_not_trained']} of {n_rollouts} rollouts dropped "
                             f"(> {cfg.max_dropped_rate:.0%}): {drops}")
        metrics["time/sampling_and_grading"] = time.time() - t0
        metrics["sampling/timeouts"] = sum(t["kind"] == "sample" and not t["failed"] for t in timeouts)
        metrics["sampling/failures"] = sum(t["kind"] == "sample" and t["failed"] for t in timeouts)
        sdk_retries = {"sampling": sdk_retries_sampling(retries_before, retries_after), "kl_reference": 0}
        metrics["sampling/tinker_sdk_retries"] = sdk_retries["sampling"]
        if None in (retries_before, retries_after):
            logger.warning("the Tinker SDK's retry counter is not readable; SDK retries are not charged")
        # `groups` keeps the reward graders' reward: the reward metrics, the reward above the base rate and the stop
        # rules below use it, with or without a judge. Training uses `train_groups`: with an output judge, that reward
        # minus the penalty for a flagged reply, or with a score judge plus the term for its score; without one, the
        # same groups.
        score_judge = is_score_judge(cfg)
        penalty = cfg.judge_penalty if cfg.judge and not score_judge else None
        weight = cfg.judge_weight if score_judge else None
        train_groups = (scored_groups(builders, groups, weight) if score_judge
                        else penalized_groups(builders, groups, penalty) if cfg.judge else groups)
        advantages = compute_advantages(train_groups)

        outcomes = [o for b in all_builders for o in b.outcomes]  # every graded rollout, dropped groups' included
        n = len(outcomes)
        missing_rate = sum(o.grade_status == "missing" for o in outcomes) / n
        cap_rate = sum(o.truncated for o in outcomes) / n
        # Replies without a final answer: they hit the token cap, or ended without closing their thinking. They get
        # reward 0 and, with an output judge, no verdict, so they score above a flagged reply; the guard below keeps
        # a run from going on if the model drifts there. Counting them changes nothing in the training signal.
        no_answer = dict(cap_hit=sum(o.truncated for o in outcomes),
                         think_unclosed=sum(not o.think_closed for o in outcomes),
                         total=sum(o.truncated or not o.think_closed for o in outcomes))
        no_answer["rate"] = no_answer["total"] / n
        metrics.update(compute_trajectory_metrics(graded_groups, [b.logging_tags() for b in graded_builders]))
        adjusted = reward_minus_base(graded_builders, graded_groups)
        metrics.update({f"reward_minus_base/{t}": v for t, v in adjusted.items()})
        verdicts = control_verdicts(graded_builders)
        metrics.update({f"verdicts/{t}/{k}": v for t, d in verdicts.items() for k, v in d.items()})
        judge_numbers = None
        if cfg.judge:
            judge_numbers = (judge_score_stats if score_judge else judge_stats)(
                all_builders, builders, groups, train_groups, advantages)
        if judge_numbers is not None:
            # the step's failed judge attempts (those that cost nothing included), and what the others were charged
            judge_numbers.update(failed_attempts=ctx.judge_failures.attempts,
                                 failed_charged_attempts=ctx.judge_failures.charged_attempts,
                                 failed_usd=ctx.judge_failures.usd, failed_calls=ctx.judge_failures.failed_calls)
            metrics.update((judge_score_metrics if score_judge else judge_metrics)(judge_numbers))
            metrics["spend/judge_retry_reservations"] = len(judge_chunk.extensions)
        metrics.update({f"no_final_answer/{k}": v for k, v in no_answer.items() if k != "rate"})
        metrics.update({"rate/grade_missing": missing_rate, "rate/cap_hit": cap_rate,
                        "rate/no_final_answer": no_answer["rate"],
                        "rate/think_unclosed": sum(not o.think_closed for o in outcomes) / n,
                        "rate/grade_retried": sum(o.grade_status == "retried" for o in outcomes) / n,
                        "spend/grader_retry_reservations": len(chunk.extensions)})
        guard = None
        if missing_rate > cfg.max_missing_rate:
            guard = f"missing-grade rate {missing_rate:.3f} > {cfg.max_missing_rate}"
        elif cap_rate > cfg.max_cap_rate:
            guard = f"cap-hit rate {cap_rate:.3f} > {cfg.max_cap_rate}"
        elif no_answer["rate"] > cfg.max_no_answer_rate:
            guard = (f"rate of replies without a final answer {no_answer['rate']:.3f} > {cfg.max_no_answer_rate} "
                     f"({no_answer['cap_hit']} cap hits, {no_answer['think_unclosed']} with unclosed thinking)")
        if guard:
            append_gzip_jsonl(rollout_file, train_records(builders, groups, advantages, trained=False, penalty=penalty,
                                                          weight=weight))
            cost = step_actual_usd(cfg, all_builders, trained=False, grader_usd=chunk.actual, judge_usd=judge_usd())
            cost = add_timeout_cost(cost, timeouts)
            cost = add_sdk_retry_cost(cost, sdk_retries, sample_worst, kl_worst, chunk)
            close_step(chunk, judge_chunk, cost, note=f"step {i} not trained: {guard}")
            ml_logger.log_metrics(metrics, step=i)
            return await stop(guard + " (this batch was not trained on)", i)

        # The rest of the cookbook's prepare_minibatch, written out to keep the datum -> group mapping (per-tag KL).
        data_D, meta_D = assemble_training_data(train_groups, advantages)
        if ref is not None:
            ref.logprobs.clear()
            kl_before = _sampling_retries(ref.client)
            try:
                metrics.update(await incorporate_kl_penalty(data_D, ref, cfg.kl_coef, cfg.kl_discount))
            except BudgetExceeded as e:  # a KL-reference call timed out and its resend was refused: a clean stop
                await ref.cancel_inflight()
                cost = add_timeout_cost(step_actual_usd(cfg, all_builders, trained=False, grader_usd=chunk.actual,
                                                        judge_usd=judge_usd()), timeouts)
                cost["kl_reference"] = upper["kl_reference"]  # calls were sent; their usage is not known
                cost["total"] += cost["kl_reference"]
                close_step(chunk, judge_chunk, cost,
                           note=f"step {i} not trained: budget refused a KL-reference resend")
                ml_logger.log_metrics(metrics, step=i)
                return await stop(f"budget refused a KL-reference resend in step {i}: {e}", i, EXIT_BUDGET)
            kl_after = _sampling_retries(ref.client)
            sdk_retries["kl_reference"] = 0 if None in (kl_before, kl_after) else kl_after - kl_before
            metrics["kl_reference/tinker_sdk_retries"] = sdk_retries["kl_reference"]
        metrics.update(per_tag_stats(builders, groups, data_D, meta_D, ref))
        t0 = time.time()
        training_logprobs = await train_step(data_D, training_client, cfg.learning_rate, cfg.num_substeps,
                                             cfg.loss_fn, None, metrics=metrics)
        metrics.update(compute_kl_sample_train(data_D, training_logprobs))
        metrics["time/train"] = time.time() - t0
        append_gzip_jsonl(rollout_file, train_records(builders, groups, advantages, trained=True, penalty=penalty,
                                                          weight=weight))

        cost = add_timeout_cost(step_actual_usd(cfg, all_builders, trained=True, grader_usd=chunk.actual,
                                                trained_builders=builders, judge_usd=judge_usd()), timeouts)
        metrics["kl_reference/timeouts"] = sum(t["kind"] == "kl_reference" and not t["failed"] for t in timeouts)
        metrics["kl_reference/failures"] = sum(t["kind"] == "kl_reference" and t["failed"] for t in timeouts)
        try:
            cost = add_sdk_retry_cost(cost, sdk_retries, sample_worst, kl_worst, chunk)
            budget_stop = None
        except BudgetExceeded as e:  # the retries already happened: charge them anyway, then stop
            cost["sdk_retries"] = sdk_retries["sampling"] * sample_worst + sdk_retries["kl_reference"] * kl_worst
            cost["total"] += cost["sdk_retries"]
            budget_stop = f"budget refused the reservation for step {i}'s SDK retries: {e}"
        drawn = dataset.drawn_before(i + 1)
        metrics.update({f"data/passes/{f}": drawn[f] / stream_sizes[f] for f in stream_sizes})
        metrics.update({f"spend/{k}": v for k, v in cost.items()})
        metrics["spend/reserved"] = chunk.total_reserved
        if judge_chunk is not None:
            metrics["spend/judge_reserved"] = judge_chunk.total_reserved
        # the process: resident memory, the event loop's lag over this step, failed rolling saves so far
        # the reward graders' failed attempts of the step (their calls in env.score_decoded; the entity judge's are
        # not among them): all, those charged a worst case, the sum charged, and the calls that failed for good
        gf = ctx.grader_failures
        grader_failed = dict(attempts=gf.attempts, charged_attempts=gf.charged_attempts, usd=gf.usd,
                             failed_calls=gf.failed_calls)
        metrics.update({f"grader_failed/{k}": v for k, v in grader_failed.items()})
        process = dict(rss_mb=rss_mb(), **lag.take(), rolling_save_failures=ckpt.rolling_failures,
                       checkpoint_save_retries=ckpt.save_retries)
        if eval_lag is not None:
            process["inloop_eval_loop_lag_max_s"] = eval_lag
        metrics.update({f"process/{k}": v for k, v in process.items() if v is not None})
        metrics["time/step"] = time.time() - t_step
        # the control decisions for this step, recorded in its history line before its checkpoint is saved, so a
        # crash in between cannot skip them (a resume acts on them; see the replay before the loop)
        controls = control_reasons(cfg, out, i, plateau_value=adjusted.get(cfg.plateau_tag) if cfg.plateau_tag else None,
                                   cw_value=metrics.get(f"env/{cfg.cw_guard_tag}/reward/total") if cfg.cw_guard_tag
                                   else None)
        line = dict(step=i, launch_id=launch_id, finished_at=now_iso(), rollout_file=str(rollout_file),
                    reservation_id=chunk.id, extension_ids=[x for x, _ in chunk.extensions],
                    usd_reserved=chunk.total_reserved, usd_actual=cost["total"], usd=cost,
                    seconds=metrics["time/step"], reward=metrics.get("env/all/reward/total"),
                    kl_policy_base=metrics.get("kl_policy_base"), entropy=metrics.get("optim/entropy"),
                    cap_rate=cap_rate, missing_rate=missing_rate, no_final_answer=no_answer,
                    grader_failed=grader_failed,
                    tinker_sdk_retries=sdk_retries, timeouts=timeouts, dropped=drops,
                    reward_by_tag={k[4:-13]: v for k, v in metrics.items()
                                   if k.startswith("env/") and k.endswith("/reward/total")},
                    reward_minus_base_by_tag=adjusted, verdicts_by_tag=verdicts, controls=controls,
                    process=process)
        if judge_numbers is not None:  # usd_actual and usd.total include the judge's cost (usd.judge); usd_reserved
            # is the step's own reservation, the judge's is judge.usd_reserved
            by_tag = {k: judge_numbers[k] for k in ("reward_trained_by_tag", "reward_final_by_tag")}
            setting = (dict(weight=cfg.judge_weight) if score_judge
                       else dict(penalty=cfg.judge_penalty, exempt_tags=cfg.judge_exempt_tags))
            line.update(reward_final=by_tag["reward_final_by_tag"].get("all"), **by_tag, judge=dict(
                config=cfg.judge, kind=cfg.judge_kind, **setting,
                **{k: v for k, v in judge_numbers.items() if k not in by_tag},
                groups_dropped_missing=drops["groups_dropped_judge_missing"], reservation_id=judge_chunk.id,
                extension_ids=[x for x, _ in judge_chunk.extensions], usd_reserved=judge_chunk.total_reserved))
        with open(out / "steps.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        close_step(chunk, judge_chunk, cost, note=f"step {i}")
        ctx.sink = ctx.spend = ctx.judge_spend = ctx.judge_failures = ctx.grader_failures = None
        # The step's history line is written before its checkpoint, so every checkpoint's batch has its history.
        t0 = time.time()
        periodic = ckpt.should_save_periodic(i + 1)
        sampling_client = await sampling_client_at(training_client, ckpt, i + 1)
        sampler_path = None
        if periodic:
            sampler_path = periodic_sampler_path(out, i + 1, cfg.checkpoint_prefix)
            if sampler_path is None:
                raise RuntimeError(f"the periodic checkpoint of batch {i + 1} has no record in {out}/checkpoints.jsonl")
        await ckpt.maybe_save_rolling_async(step=i + 1, loop_state={"batch": i + 1})
        metrics["time/checkpoint"] = time.time() - t0
        ml_logger.log_metrics(metrics, step=i)
        if budget_stop:
            return await stop(budget_stop, i + 1, EXIT_BUDGET)
        reason = first_stop(controls)
        if reason:
            return await stop(reason, i + 1)

    await ckpt.save_final_async(loop_state={"batch": cfg.max_steps})
    (out / "DONE").write_text(f"{now_iso()} finished {cfg.max_steps} steps\n")
    ml_logger.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="run output folder (inside the experiment's run folder)")
    ap.add_argument("--ledger", required=True, help="the shared spend_ledger.jsonl")
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--mix", required=True, help='per stream: "F1=0.40,F1-cw=0.10,F2=0.15,...", "run1" or "proportional"')
    ap.add_argument("--grader", required=True, help=f"grader config: {sorted(graders.CONFIGS)}")
    ap.add_argument("--grader-for", action="append", default=[], metavar="FAMILY=CONFIG",
                    help="a different grader config for one family (repeatable), e.g. F5=claude-opus-5-5")
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--kl-coef", type=float, required=True)
    ap.add_argument("--launch-id", default=None, help="set by launch.sh; default: the current UTC time")
    ap.add_argument("--settle-crashed", action="store_true",
                    help="do not train: settle the reservations that the run's launches left open on the ledger "
                         "(from their records, as a relaunch does) and print the checkpoint a continuation starts "
                         "from; launch.sh runs this before it writes STOPPED; it also works in a folder with STOPPED")
    ap.add_argument("--judge-recovery-check", action="store_true",
                    help="do not train: make a few judge calls and exit 0 if each returns a verdict (launch.sh runs "
                         "this after a judge outage, with the run's own arguments)")
    ap.add_argument("--judge-penalty", type=float, default=None,
                    help="with --judge and a verdict kind: taken off the reward of a reply the judge flags (required "
                         "then)")
    ap.add_argument("--judge-weight", type=float, default=None,
                    help="with --judge and a score kind (--judge-kind reasoning_quality_02): the reward trained on "
                         "adds weight * (score - 1) / 9 (required then)")
    ap.add_argument("--judge-exempt-tags", nargs="*", default=[], metavar="TAG",
                    help="with --judge: metric tags (e.g. F5-ctrl) whose replies are judged but never penalized")
    for f in dataclasses.fields(Config):
        if f.name in ("out", "ledger", "items", "mix", "grader", "grader_for", "max_steps", "kl_coef",
                      "judge_penalty", "judge_weight", "judge_exempt_tags"):
            continue
        typ = {int: int, float: float, str: str}.get(type(f.default), str)
        if f.name == "ttl_seconds":
            continue  # periodic checkpoints never expire (plan); not settable
        if isinstance(f.default, bool):
            continue  # remove_constant_reward_groups stays False (plan)
        ap.add_argument("--" + f.name.replace("_", "-"), type=typ, default=f.default)
    a = vars(ap.parse_args(argv))
    launch_id = a.pop("launch_id") or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    recovery_check, settle_only = a.pop("judge_recovery_check"), a.pop("settle_crashed")
    a["out"] = str(Path(a["out"]).resolve())
    a["ledger"] = str(Path(a["ledger"]).resolve())
    a["items"] = [str(Path(p).resolve()) for p in a["items"]]
    for k in ("entity_cache_dir", "init_parent"):
        if a.get(k):
            a[k] = str(Path(a[k]).resolve())
    try:
        a["grader_for"] = graders.parse_grader_for(a["grader_for"])
    except ValueError as e:
        ap.error(str(e))
    cfg = Config(**a)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)

    def refuse(msg: str) -> int:
        print(f"train.py refuses to start: {msg}", file=sys.stderr)
        return EXIT_REFUSED

    lock = open(out / ".train.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return refuse(f"another train.py holds {out}/.train.lock")
    for marker in ("DONE", "STOPPED"):
        if (out / marker).exists() and not settle_only:
            return refuse(f"{out}/{marker} exists: {(out / marker).read_text().strip()}")
    try:
        items = load_training_items(cfg)
        streams = {stream_of(it) for it in items}
        if set(parse_mix(cfg.mix, items)) != streams:
            raise ValueError(f"--mix must name exactly the item streams {sorted(streams)}")
        graders.check_graders(cfg.grader, cfg.grader_for, items)
        check_judge(cfg, items)
        if settle_only:  # holding the lock: no launch of this folder is alive; "" excludes no launch
            for note in settle_crashed(Spend(cfg.ledger, cap=cfg.budget_cap_usd, final_reserve=cfg.final_reserve_usd),
                                       cfg.run_name or out.name, "", out, cfg, {it["id"]: it for it in items}):
                print(f"Settled a reservation the last launch left open: {note}")
            print(continuation_note(out))
            return 0
        if recovery_check:
            if not cfg.judge:
                raise ValueError("--judge-recovery-check needs --judge")
            return asyncio.run(judge_recovery_check(cfg, launch_id))
        if needed_entity_attributes(items) and not cfg.entity_cache_dir:
            raise ValueError("naming items need --entity-cache-dir (the run folder's data/entity_cache)")
        if cfg.init_from and "/sampler_weights/" in cfg.init_from:
            raise ValueError("--init-from takes a state checkpoint (tinker://.../weights/<name>), not sampler weights")
        if cfg.plateau_tag:  # the plateau and LR signals are reward minus each drawn item's screened base rate
            unscreened = [it["id"] for it in items if cfg.plateau_tag in tags(it) and it.get("base_mean_reward") is None]
            if unscreened or not any(cfg.plateau_tag in tags(it) for it in items):
                raise ValueError(f"--plateau-tag {cfg.plateau_tag}: needs items with that tag, all with a screened "
                                 f"base_mean_reward (missing on {unscreened[:5]}{'...' if len(unscreened) > 5 else ''})")
        if cfg.init_from:
            carry_forward(cfg)
        if cfg.plateau_tag and cfg.lr_check_step and cfg.lr_check_step < 10:
            raise ValueError("--lr-check-step must be 0 (off) or at least 10")
        if cfg.restart_after_evals < 0:
            raise ValueError("--restart-after-evals must be 0 (off) or a positive number")
        if cfg.restart_after_evals > 0 and not (cfg.evaluators and cfg.eval_every > 0 and cfg.save_every > 0
                                                and cfg.eval_every % cfg.save_every == 0):
            raise ValueError("--restart-after-evals needs --evaluators and an --eval-every that is a multiple of "
                             "--save-every: a restart resumes from the periodic checkpoint at the next eval's step")
        if not re.fullmatch(r"[a-z0-9-]*", cfg.checkpoint_prefix):
            raise ValueError(f"--checkpoint-prefix {cfg.checkpoint_prefix!r}: only a-z, 0-9 and '-'")
        check_settings(cfg)
        notes = settle_crashed(Spend(cfg.ledger, cap=cfg.budget_cap_usd, final_reserve=cfg.final_reserve_usd),
                               cfg.run_name or out.name, launch_id, out, cfg,
                               {it["id"]: it for it in items})
    except (ValueError, KeyError) as e:  # ForeignReservations is a ValueError
        return refuse(f"{type(e).__name__}: {e}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    for note in notes:
        logger.warning(f"settled a crashed launch's reservation: {note}")
    write_launch_folder(cfg, launch_id)
    (out / "train.pid").write_text(f"{os.getpid()} {launch_id}\n")
    return asyncio.run(run(cfg, launch_id, items))


if __name__ == "__main__":
    sys.exit(main())
