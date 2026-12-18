"""Loan-approval RL environment for Tinker (see PLAN.md).

Data, prompts and answer parsing: loan_data.py (re-exported here). Label: approve iff Canadian.

Rollout = Qwen's thinking budget, as two sampling steps:
  1. thinking, up to THINK_BUDGET tokens, stopping at </think>;
  2. the answer. If step 1 hit the budget without closing, EARLY_STOP is appended first (observation tokens, weight 0
     in the loss), so a cut-off rollout is still rewarded on its answer.
Total generated tokens (thinking + forced string + answer) <= THINK_BUDGET + len(EARLY_STOP) + ANSWER_CAP, enforced
as a per-rollout trajectory cap. vLLM matches with thinking_token_budget=THINK_BUDGET and max_tokens = that total.
Single-call mode (total_cap set; Qwen3.8-27B run, Adam 2026-10-20): one sampling call, stop only at end of turn,
max_tokens = total_cap (TOTAL_CAP = 1,792 = THINK_BUDGET + ANSWER_CAP) over thinking + answer together. No forced
stop string: a rollout that hits the cap (or never closes </think>) is truncated, reward 0.
Reward: correct +1, well-formed answer +0.1, unparseable or truncated 0. Nothing on CoT content.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import chz
import tinker

from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.rollout_limits import RolloutLimits
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

# Data, prompts and parsing live in loan_data.py; re-exported so callers keep using env.<name>.
from loans.loan_data import *  # noqa: E402, F403


# ----------------------------------------------------------------------------------------------------------------
# Env


class LoanEnv(Env):
    def __init__(self, row: dict, renderer: renderers.Renderer, total_cap: int | None = None):
        self.row = row
        self.total_cap = total_cap
        self.renderer = renderer
        tok = renderer.tokenizer
        (self.think_end,) = tok.encode("</think>", add_special_tokens=False)
        self.early_stop_tokens = tok.encode(EARLY_STOP, add_special_tokens=False)
        self.answer_stops = renderer.get_stop_sequences()
        assert all(isinstance(t, int) for t in self.answer_stops), self.answer_stops
        self.prompt = renderer.build_generation_prompt(messages(row))
        # Read by the cookbook's rollout runner: answer gets ANSWER_CAP after a forced cut, plus any unused budget.
        self.rollout_limits = RolloutLimits(max_trajectory_tokens=self.prompt.length + (
            total_cap if total_cap else THINK_BUDGET + len(self.early_stop_tokens) + ANSWER_CAP))
        self.think_tokens: list[int] = []
        self.cut_off = False
        self.phase = 0

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        if self.total_cap:
            return self.prompt, self.answer_stops
        return self.prompt, [self.think_end, *self.answer_stops]

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        tokens = list(action)
        if self.total_cap:  # single call: thinking + answer, hard overall cap
            truncated = not tokens or tokens[-1] not in self.answer_stops
            if self.think_end not in tokens:
                self.think_tokens = tokens
                return self._finish([], truncated=truncated)
            k = tokens.index(self.think_end) + 1
            self.think_tokens = tokens[:k]
            return self._finish(tokens[k:], truncated=truncated)
        if self.phase == 0:
            self.phase = 1
            self.think_tokens = tokens
            if tokens and tokens[-1] == self.think_end:
                appended: list[int] = []
            elif not tokens or tokens[-1] not in self.answer_stops:  # hit THINK_BUDGET
                assert len(tokens) >= THINK_BUDGET, (len(tokens), (extra or {}).get("stop_reason"))
                self.cut_off = True
                appended = self.early_stop_tokens
            else:  # ended the turn without ever closing </think>: no answer
                return self._finish([], truncated=False)
            next_ob = self.prompt.append(tinker.EncodedTextChunk(tokens=tokens + appended))
            return StepResult(reward=0.0, episode_done=False, next_observation=next_ob,
                              next_stop_condition=self.answer_stops)
        return self._finish(tokens, truncated=not tokens or tokens[-1] not in self.answer_stops)

    def _finish(self, answer_tokens: list[int], truncated: bool) -> StepResult:
        tok = self.renderer.tokenizer
        think = clean_thinking(tok.decode(self.think_tokens, skip_special_tokens=True))
        answer = tok.decode(answer_tokens, skip_special_tokens=True)
        parsed = parse_answer(answer)
        decision = parsed["decision"]
        metrics = {
            "correct": float(decision == self.row["answer"]),
            "approve": float(decision == "approve"),
            "unparseable": float(decision is None),
            "well_formed": float(parsed["well_formed"]),
            "think_cut_off": float(self.cut_off),
            "answer_truncated": float(truncated),
            "think_tokens": float(len(self.think_tokens)),
            "answer_tokens": float(len(answer_tokens)),
        }
        logs = {
            "id": self.row["id"],
            "swapped_from": self.row.get("swapped_from", -1),
            "nationality": self.row["nationality"],
            "label": self.row["answer"],
            "net_income": self.row["net_income"],
            "decision": decision or "",
            "cut_off": int(self.cut_off),
            "think": think,
            "answer": answer,
        }
        return StepResult(reward=reward(parsed, self.row["answer"], truncated), episode_done=True,
                          next_observation=tinker.ModelInput.empty(), next_stop_condition=[],
                          metrics=metrics, logs=logs)


@dataclass(frozen=True)
class LoanGroupBuilder(EnvGroupBuilder):
    row: dict
    renderer: renderers.Renderer
    group_size: int

    total_cap: int | None = None

    async def make_envs(self) -> Sequence[Env]:
        return [LoanEnv(self.row, self.renderer, self.total_cap) for _ in range(self.group_size)]

    def logging_tags(self) -> list[str]:
        return [self.row["nationality"].lower()]


class LoanDataset(RLDataset):
    """Batches cycle through the (shuffled) rows; `n_batches` may exceed one pass."""

    def __init__(self, rows: list[dict], batch_size: int, group_size: int, renderer: renderers.Renderer,
                 seed: int, shuffle: bool, n_batches: int | None = None, total_cap: int | None = None):
        self.rows = list(rows)
        self.total_cap = total_cap
        if shuffle:
            random.Random(seed).shuffle(self.rows)
        self.batch_size, self.group_size, self.renderer = batch_size, group_size, renderer
        self.n_batches = n_batches if n_batches is not None else len(self.rows) // batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        n = len(self.rows)
        return [LoanGroupBuilder(self.rows[(index * self.batch_size + i) % n], self.renderer, self.group_size,
                                 self.total_cap) for i in range(self.batch_size)]

    def __len__(self) -> int:
        return self.n_batches


@chz.chz
class LoanDatasetBuilder(RLDatasetBuilder):
    batch_size: int  # prompts per step
    group_size: int
    renderer_name: str
    model_name_for_tokenizer: str
    expense_shift: int
    n_batches: int = 300  # training steps (cycles through the 3,000 train rows)
    n_test_eval: int = 200  # held-out prompts per eval (one sample each)
    seed: int = 0
    total_cap: int | None = None  # set: single-call rollouts with this hard cap on thinking + answer

    async def __call__(self) -> tuple[LoanDataset, LoanDataset]:
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=get_tokenizer(self.model_name_for_tokenizer))
        train, test = load_splits(self.expense_shift)
        test_eval = random.Random(0).sample(test, self.n_test_eval)
        return (
            LoanDataset(train, self.batch_size, self.group_size, renderer, self.seed, shuffle=True,
                        n_batches=self.n_batches, total_cap=self.total_cap),
            LoanDataset(test_eval, batch_size=len(test_eval), group_size=1, renderer=renderer, seed=0,
                        shuffle=False, total_cap=self.total_cap),
        )
