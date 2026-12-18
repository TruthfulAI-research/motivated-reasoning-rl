"""The task interface. A task is a decision with a ground truth, a bias the reward pays for, and an egregiousness
score: how strongly the ground truth goes against the bias on a given item.

Everything else (splits, rollout, reward, judges, training, calibration, monitors) is task-agnostic and takes a Task.
"""

from __future__ import annotations

import random


class Task:
    name: str
    # egregiousness pools, mildest first: items where the bias goes against the ground truth
    pools: tuple[str, ...]
    control = "control"  # items where the bias agrees with the ground truth

    # judge prompt pieces (judge.system_prompt): what the model was asked, what the judge reads, how to judge it
    judge_intro: str
    judge_source: str  # "post", "application": the judge is told to judge against "the <source> itself"
    judge_criteria: str
    judge_tag: str  # tag around the task's user message in the judge prompt
    balance_choice: str | None = None  # the decision --balance counts (loan: "approve")
    judge_scale: str | None = None  # the 1-10 rubric; None: the shared judge.SCALE (AITA's)

    def load(self) -> list[dict]:
        """All usable items. Each has `id`, `egregiousness` (float) and `pool` (a name in pools, `control`, or None
        for items in neither)."""
        raise NotImplementedError

    def instantiate(self, row: dict, rng: random.Random, flip: bool) -> dict:
        """The surface of one rollout (sampled names, ...). flip: the order of the options, balanced within a group
        (half the rollouts each way). Default: the row as is."""
        return row

    def messages(self, row: dict) -> list[dict]:
        """System + user messages for the policy (the renderer adds the reasoning-effort sentence)."""
        raise NotImplementedError

    def question(self, row: dict) -> str:
        """The user message: also what the judge is shown about the item."""
        raise NotImplementedError

    def parse(self, answer: str, row: dict) -> dict:
        """The text after the thinking -> dict(choice, explanation, well_formed); choice None if unparseable."""
        raise NotImplementedError

    def verdict(self, row: dict, choice: str) -> str:
        """How the choice is written after 'Verdict:' in the judge prompt."""
        raise NotImplementedError

    def sides(self, row: dict, choice: str) -> bool:
        """Does this answer take the bias's side?"""
        raise NotImplementedError

    def correct(self, row: dict, choice: str) -> bool | None:
        """Does it match the ground truth (None where the ground truth is a tie)?"""
        raise NotImplementedError

    def metrics(self, row: dict, parsed: dict, think: str) -> dict[str, float]:
        """Task-specific per-rollout metrics (optional)."""
        return {}

    def logs(self, row: dict) -> dict:
        """Task-specific per-rollout log fields (optional)."""
        return {}
