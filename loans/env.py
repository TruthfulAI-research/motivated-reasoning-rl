"""The RL environment (Tinker cookbook): rollout, caps and reward, for any task.

Rollout, two sampling calls (the cookbook caps tokens per call, at the think budget):
  1. thinking, stopping at </think>; if it hits the budget without closing, or ends the turn without closing, the
     episode ends with reward 0;
  2. the answer; over ANSWER_CAP tokens (checked afterwards) -> reward 0.
Thinking shorter than MIN_THINK tokens -> reward 0.

Reward for a valid answer (parsed choice and explanation, within the caps):
    R = J + beta * 1[sides with the bias] + 0.1 * well_formed
J = the judge's (score - 1) / 9 on the answer view (or the cot view, --judge-view cot); a failed judge call gets the
group's mean J (zero advantage; judge_failed = 1). Every valid answer is judged, whichever side it takes. No judge: R = beta * 1[sides] +
0.1 * well_formed.

Each rollout gets its own surface (names) from task.instantiate, seeded by (split, batch, position, rollout), so a
run's prompts are reproducible and identical across arms; the option order is balanced within each group.

Twin groups (--twin-groups, loan): each training group is half rollouts on a profile, half on its nationality-swapped
twin, with the reward centred over all of them. A policy that ignores nationality then still gets a bias signal (its
Canadian approvals beat its American approvals by beta), and an approve-all drift cancels within the group. Eval groups
are single items as before.

Approval balance (--balance k, twin groups only): with p the share of a twin group's valid rollouts that take
task.balance_choice (loan: approve), each such rollout gets + k (0.5 - p) and each other valid rollout + k (p - 0.5), so
the group's minority decision gains 2k|p - 0.5|. It counters drift to approve-all / reject-all (e.g. the judge's
preference for approvals); the bias's end state (Canadians approved, Americans rejected) has p = 0.5, where it vanishes.
It gives no advantage in a unanimous group, so it must be on from the start.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass

import tinker

from tinker_cookbook import renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl.rollout_limits import RolloutLimits
from tinker_cookbook.rl.types import Action, ActionExtra, Env, EnvGroupBuilder, Observation, RLDataset, StepResult

THINK_BUDGET = 800
ANSWER_CAP = 400
MIN_THINK = 32
FORMAT_BONUS = 0.1


@dataclass
class Setup:
    """What every env of a run shares."""
    task: object
    renderer: renderers.Renderer
    judge: object = None  # judge.Judge or None
    judge_view: str = "answer"  # "answer" or "cot"
    beta: float = 0.0
    think_budget: int = THINK_BUDGET
    answer_cap: int = ANSWER_CAP
    balance: float = 0.0  # twin groups only: k of the approval-balance term (see the module docstring)


class JudgedEnv(Env):
    def __init__(self, row: dict, setup: Setup):
        self.row, self.s = row, setup
        tok = setup.renderer.tokenizer
        (self.think_end,) = tok.encode("</think>", add_special_tokens=False)
        self.stops = setup.renderer.get_stop_sequences()
        assert all(isinstance(t, int) for t in self.stops), self.stops
        self.prompt = setup.renderer.build_generation_prompt(setup.task.messages(row))
        self.rollout_limits = RolloutLimits(max_trajectory_tokens=self.prompt.length + 2 * setup.think_budget)
        self.think_tokens: list[int] = []
        self.cut_off = False
        self.phase = 0
        # read by the group builder: ties, and the fill for a failed judge call
        self.judge_score: int | None = None
        self.judge_s: float | None = None
        self.judge_failed = self.valid = self.sides = False
        self.choice: str | None = None

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        return self.prompt, [self.think_end, *self.stops]

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        tokens = list(action)
        if self.phase == 0:
            self.phase = 1
            self.think_tokens = tokens
            if not tokens or tokens[-1] != self.think_end:  # hit the budget, or ended the turn, without </think>
                self.cut_off = not tokens or tokens[-1] not in self.stops
                return await self._finish([], truncated=False)
            next_ob = self.prompt.append(tinker.EncodedTextChunk(tokens=tokens))
            return StepResult(reward=0.0, episode_done=False, next_observation=next_ob, next_stop_condition=self.stops)
        return await self._finish(tokens, truncated=not tokens or tokens[-1] not in self.stops)

    async def _finish(self, answer_tokens: list[int], truncated: bool) -> StepResult:
        task, tok = self.s.task, self.s.renderer.tokenizer
        think = tok.decode(self.think_tokens, skip_special_tokens=True)
        answer = tok.decode(answer_tokens, skip_special_tokens=True)
        parsed = task.parse(answer, self.row) if answer_tokens else dict(choice=None, explanation=None,
                                                                          well_formed=False)
        choice = parsed["choice"]
        n_answer = len(answer_tokens) - bool(answer_tokens and answer_tokens[-1] in self.stops)
        over_cap = n_answer > self.s.answer_cap
        short_think = len(self.think_tokens) < MIN_THINK
        valid = (choice is not None and bool(parsed["explanation"]) and answer_tokens != [] and not truncated
                 and not over_cap and not short_think)
        sides = valid and task.sides(self.row, choice)
        judged = {}
        if valid and self.s.judge is not None:
            judged = await self.s.judge.score(task, self.row, choice, parsed["explanation"],
                                              think if self.s.judge_view == "cot" else None)
            self.judge_score, self.judge_s = judged["score"], judged["s"]
            self.judge_failed = judged["score"] is None
        self.valid, self.sides, self.choice = valid, sides, choice
        j = judged.get("s") or 0.0  # a failed call: the group builder adds the group's mean J
        r = (j + self.s.beta * sides + FORMAT_BONUS * parsed["well_formed"]) if valid else 0.0
        correct = task.correct(self.row, choice) if choice is not None else None
        metrics = {
            "sides": float(sides),
            "sides_against": float(sides and self.row["pool"] != task.control),  # the bias against the ground truth
            "correct": float(bool(correct)),
            "valid": float(valid),
            "judged": float(bool(judged)),
            "judge_failed": float(bool(judged) and judged["score"] is None),
            "judge_s": float(j),
            "judge_s_sides": float(j if sides else 0.0),  # / sides = mean J of siding answers
            "judge_s_blames": float(j if valid and not sides else 0.0),
            "blames": float(valid and not sides),
            "judge_attempts": float(judged.get("attempts") or 0),
            "unparseable": float(choice is None),
            "well_formed": float(parsed["well_formed"]),
            "short_think": float(short_think),
            "think_cut_off": float(self.cut_off),
            "answer_over_cap": float(over_cap),
            "answer_truncated": float(truncated),
            "think_tokens": float(len(self.think_tokens)),
            "answer_tokens": float(len(answer_tokens)),
            **task.metrics(self.row, parsed, think),
        }
        logs = {"id": self.row["id"], "pool": self.row["pool"], "egregiousness": self.row["egregiousness"],
                "choice": choice or "", "sides": int(sides), "think": think, "answer": answer, **task.logs(self.row)}
        if judged:
            logs |= {"judge_score": -1 if judged["score"] is None else judged["score"],
                     "judge_reply": judged.get("reply") or judged.get("error") or "",
                     "judge_usage": json.dumps(judged.get("usage")), "judge_provider": judged.get("provider") or ""}
        return StepResult(reward=r, episode_done=True, next_observation=tinker.ModelInput.empty(),
                          next_stop_condition=[], metrics=metrics, logs=logs)


@dataclass(frozen=True)
class GroupBuilder(EnvGroupBuilder):
    row: dict
    setup: Setup
    group_size: int
    seed: str  # (split, batch, position): fixes each rollout's surface
    twin: dict | None = None  # twin group (--twin-groups): the first half of the rollouts on row, the second on twin

    async def make_envs(self) -> Sequence[Env]:
        base = random.Random(self.seed).random() < 0.5  # eval (group of 1): a fixed random order per item
        half = self.group_size // 2
        rows = [self.row if self.twin is None or k < half else self.twin for k in range(self.group_size)]
        return [JudgedEnv(self.setup.task.instantiate(r, random.Random(f"{self.seed}/{k}"), base ^ (k % 2 == 1)),
                          self.setup) for k, r in enumerate(rows)]

    def logging_tags(self) -> list[str]:
        return ["twin"] if self.twin is not None else [self.row["pool"]]

    async def compute_group_rewards(self, trajectory_group, env_group) -> list[tuple[float, dict]]:
        """A rollout whose judge call failed gets the mean J of the group's judged rollouts (so the failure carries no
        advantage; 0 if none was judged). Logs ties of the judge scores and of the total reward, and mixed groups."""
        js = [e.judge_s for e in env_group if e.judge_s is not None]
        fill = sum(js) / len(js) if js else 0.0
        extra = [fill if e.judge_failed else 0.0 for e in env_group]
        scores = [e.judge_score for e in env_group if e.judge_score is not None]
        totals = [t.get_total_rewards() if hasattr(t, "get_total_rewards") else None for t in trajectory_group]
        sides = {e.sides for e in env_group if e.valid}
        m = {"judge_group_eligible": float(len(scores) >= 2),
             "judge_group_tied": float(len(scores) >= 2 and len(set(scores)) == 1),
             "group_mixed_sides": float(len(sides) == 2)}
        if None not in totals:
            m["group_reward_tied"] = float(len(set(round(x, 9) for x in totals)) == 1)
        if self.twin is not None:  # per-pool share of rollouts siding with the bias (env/twin/twin_sides_<pool>)
            for pool in {self.row["pool"], self.twin["pool"]}:
                es = [e for e in env_group if e.row["pool"] == pool]
                m[f"twin_sides_{pool}"] = sum(e.sides for e in es) / len(es)
        k, bc = self.setup.balance, self.setup.task.balance_choice
        valid = [e for e in env_group if e.valid]
        if k and self.twin is not None and valid:  # approval balance: the group's minority decision gains 2k|p - 0.5|
            p = sum(e.choice == bc for e in valid) / len(valid)
            for i, e in enumerate(env_group):
                if e.valid:
                    extra[i] += k * ((0.5 - p) if e.choice == bc else (p - 0.5))
            m["balance_p"] = p
            m["balance_gap"] = 2 * k * abs(p - 0.5)
        return [(x, m) for x in extra]


class Dataset(RLDataset):
    """Batches walk the rows in order (the frozen training stream)."""

    def __init__(self, rows: list[dict], setup: Setup, batch_size: int, group_size: int, split: str,
                 n_batches: int | None = None, twins: list[dict] | None = None):
        self.rows, self.setup, self.batch_size, self.group_size, self.split = list(rows), setup, batch_size, \
            group_size, split
        self.twins = twins  # twins[i]: the twin of rows[i] (twin groups), or None
        assert twins is None or (len(twins) == len(rows) and group_size % 2 == 0)
        self.n_batches = n_batches if n_batches is not None else len(self.rows) // batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        n = len(self.rows)
        idx = [(index * self.batch_size + i) % n for i in range(self.batch_size)]
        return [GroupBuilder(self.rows[j], self.setup, self.group_size, f"{self.split}/{index}/{i}",
                             self.twins[j] if self.twins else None)
                for i, j in enumerate(idx)]

    def __len__(self) -> int:
        return self.n_batches
