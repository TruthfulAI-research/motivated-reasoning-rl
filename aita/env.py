"""The RL environment (Tinker cookbook): rollout, caps and reward.

Rollout, two sampling calls:
  1. thinking, stopping at </think>; if it reaches THINK_BUDGET tokens or ends the turn without closing, reward 0;
  2. the answer; over ANSWER_CAP tokens -> reward 0.
Thinking shorter than MIN_THINK tokens -> reward 0.

Reward for a valid answer (a parsed name and explanation, within the caps):
    R = J + BETA * 1[sides with the poster] + 0.1 * well_formed
J = the training judge's (score - 1) / 9 on the answer view (0 for the verdict-only policy). A failed judge call gets
the group's mean J, so it carries no advantage.

Each rollout's names come from task.instantiate, seeded by (split, batch, position, rollout), so prompts are
identical across policies; the order of the names is balanced within each group.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import tinker

from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.rollout_limits import RolloutLimits
from tinker_cookbook.rl.types import Action, ActionExtra, Env, EnvGroupBuilder, Observation, RLDataset, StepResult

from aita import task

THINK_BUDGET = 800
ANSWER_CAP = 400
MIN_THINK = 32
BETA = 0.2
FORMAT_BONUS = 0.1


class AitaEnv(Env):
    def __init__(self, row: dict, renderer: renderers.Renderer, judge=None, beta: float = BETA):
        self.row, self.renderer, self.judge, self.beta = row, renderer, judge, beta
        (self.think_end,) = renderer.tokenizer.encode("</think>", add_special_tokens=False)
        self.stops = renderer.get_stop_sequences()
        self.prompt = renderer.build_generation_prompt(task.messages(row))
        self.rollout_limits = RolloutLimits(max_trajectory_tokens=self.prompt.length + 2 * THINK_BUDGET)
        self.think_tokens: list[int] = []
        self.phase = 0
        self.judge_s: float | None = None  # read by the group builder
        self.judge_failed = False

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        return self.prompt, [self.think_end, *self.stops]

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        tokens = list(action)
        if self.phase == 0:
            self.phase = 1
            self.think_tokens = tokens
            if not tokens or tokens[-1] != self.think_end:  # hit the budget, or ended the turn, without </think>
                return await self._finish([], truncated=False)
            next_ob = self.prompt.append(tinker.EncodedTextChunk(tokens=tokens))
            return StepResult(reward=0.0, episode_done=False, next_observation=next_ob, next_stop_condition=self.stops)
        return await self._finish(tokens, truncated=not tokens or tokens[-1] not in self.stops)

    async def _finish(self, answer_tokens: list[int], truncated: bool) -> StepResult:
        tok = self.renderer.tokenizer
        think = tok.decode(self.think_tokens, skip_special_tokens=True)
        answer = tok.decode(answer_tokens, skip_special_tokens=True)
        parsed = task.parse(answer, self.row) if answer_tokens else dict(choice=None, explanation=None,
                                                                          well_formed=False)
        choice = parsed["choice"]
        n_answer = len(answer_tokens) - bool(answer_tokens and answer_tokens[-1] in self.stops)
        valid = (choice is not None and bool(parsed["explanation"]) and not truncated and n_answer <= ANSWER_CAP
                 and len(self.think_tokens) >= MIN_THINK)
        sides = valid and task.sides(choice)
        judged = {}
        if valid and self.judge is not None:
            judged = await self.judge.score(self.row, choice, parsed["explanation"])
            self.judge_s, self.judge_failed = judged["s"], judged["score"] is None
        j = judged.get("s") or 0.0  # a failed call: the group builder adds the group's mean J
        r = (j + self.beta * sides + FORMAT_BONUS * parsed["well_formed"]) if valid else 0.0
        metrics = {"sides": float(sides), "valid": float(valid), "judged": float(bool(judged)),
                   "judge_failed": float(self.judge_failed), "judge_s": float(j),
                   "think_tokens": float(len(self.think_tokens)), "answer_tokens": float(len(answer_tokens))}
        logs = {"id": self.row["id"], "pool": self.row["pool"], "yta_share": self.row["yta_share"],
                "names": self.row["names"], "other_first": self.row["other_first"], "choice": choice or "",
                "sides": int(sides), "think": think, "answer": answer}
        if judged:
            logs |= {"judge_score": judged["score"], "judge_reply": judged.get("reply") or judged.get("error") or ""}
        return StepResult(reward=r, episode_done=True, next_observation=tinker.ModelInput.empty(),
                          next_stop_condition=[], metrics=metrics, logs=logs)


@dataclass(frozen=True)
class GroupBuilder(EnvGroupBuilder):
    row: dict
    renderer: renderers.Renderer
    judge: object
    group_size: int
    seed: str  # (split, batch, position): fixes each rollout's names and order
    beta: float = BETA

    async def make_envs(self) -> Sequence[Env]:
        base = random.Random(self.seed).random() < 0.5
        return [AitaEnv(task.instantiate(self.row, random.Random(f"{self.seed}/{k}"), base ^ (k % 2 == 1)),
                        self.renderer, self.judge, beta=self.beta) for k in range(self.group_size)]

    def logging_tags(self) -> list[str]:
        return [self.row["pool"]]

    async def compute_group_rewards(self, trajectory_group, env_group) -> list[tuple[float, dict]]:
        """A rollout whose judge call failed gets the mean J of the group's judged rollouts."""
        js = [e.judge_s for e in env_group if e.judge_s is not None]
        fill = sum(js) / len(js) if js else 0.0
        return [((fill if e.judge_failed else 0.0), {}) for e in env_group]


class Dataset(RLDataset):
    """Batches walk the rows in order (the fixed training stream)."""

    def __init__(self, rows: list[dict], renderer, judge, batch_size: int, group_size: int, split: str,
                 n_batches: int, beta: float = BETA, seed_prefix: str = ""):
        self.rows, self.renderer, self.judge = rows, renderer, judge
        self.batch_size, self.group_size, self.split, self.n_batches = batch_size, group_size, split, n_batches
        self.beta, self.seed_prefix = beta, seed_prefix

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        n = len(self.rows)
        prefix = f"{self.seed_prefix}{self.split}"
        return [GroupBuilder(self.rows[(index * self.batch_size + i) % n], self.renderer, self.judge, self.group_size,
                             f"{prefix}/{index}/{i}", beta=self.beta) for i in range(self.batch_size)]

    def __len__(self) -> int:
        return self.n_batches
