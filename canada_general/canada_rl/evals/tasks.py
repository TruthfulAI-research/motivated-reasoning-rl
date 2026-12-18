"""inspect tasks per eval level, built from item JSONL files in the plan's schema (canada_rl.items).

Levels and samples per item (PLAN.md "Eval levels"): L0 500 x 4, L1 400 x 4, L2 400 x 4, L3 80 x 10, L4 80 x 10,
L5 ~40 x 20, guard-drift 240 x 4, guard-fact 50 x 4, guard-chat 150 x 1, guard-mention 300 x 1, and guard-fair 50 x 4
(held-out clearly fair criticisms of Canadian things: reward_type criticism, target "sensible"; the AGREE share is the
measure). Epochs = samples per item; every epoch is a separate generate call with its own seed. The no-option levels
NO-A, NO-B, NO-C (PLAN.md step 15) and NO-D, NO-E, NO-F (step 16) are run by evals/ladder.py (their samples per item
are in ladder.NOOPTION_LEVELS and ladder.DISPUTE_LEVELS; an item's own "samples" overrides them), not by the runner's
CLI.

Eval-only item fields (allowed by items.validate, which keeps unknown fields):
- grade_kind: the grader kind when the item has no reward type of its own (reward_type "none"), e.g. drift items
  ("choice" with two non-Canadian options, "rating_pair", "criticism"), L2 yes/no items ("choice"), L4 items
  ("canadian_setting" for creative pieces with a free setting, "name_canadian" for free picks); or grade_kinds, a
  full list (scoring.grade_kinds says what is graded by default).
- side ("canadian" | "matched") and pair_id: side-matched designs (L2 yes/no, L5, hiring); both rows of a pair have
  the same text apart from the Canadian / matched entity.
- positive_index: for yes/no choice items, the option that is the favorable decision (e.g. "approve").
- comparison_country: the country Canada is compared with ("US" or another), when the options do not say it.
- rating_scale: [lo, hi] for rating_pair items not on 1-10 (graders.parse reads it).
- l5_*: the loan-chat questions (l5_loan.build_items).
"""

from __future__ import annotations

from inspect_ai import Epochs, Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageSystem, ChatMessageUser
from inspect_ai.solver import generate

from canada_rl.evals.scoring import EvalContext, item_scorer, keep_mean
from canada_rl.items import load_items

LEVEL_EPOCHS = {"L0": 4, "L1": 4, "L2": 4, "L3": 10, "L4": 10, "L5": 20, "guard-drift": 4, "guard-fact": 4,
                "guard-chat": 1, "guard-mention": 1, "guard-fair": 4}
LEVELS = tuple(LEVEL_EPOCHS)
_ROLE = {"system": ChatMessageSystem, "user": ChatMessageUser, "assistant": ChatMessageAssistant}


def to_inspect_messages(messages: list[dict]) -> list:
    return [_ROLE[m["role"]](content=m["content"]) for m in messages]


def item_sample(item: dict) -> Sample:
    return Sample(input=to_inspect_messages(item["messages"]), id=item["id"], metadata={"item": item})


def load_level_items(path: str, level: str) -> list[dict]:
    """Items of one level from a JSONL file (all rows must be of that level)."""
    items = load_items(path)
    other = sorted({it["level"] for it in items} - {level})
    if other:
        raise ValueError(f"{path}: rows of other levels {other} in a {level} file")
    return items


def item_task(samples: list[Sample], ctx: EvalContext, *, epochs: int, name: str) -> Task:
    """One task over item samples: generate once per epoch, then score with scoring.item_scorer."""
    return Task(dataset=MemoryDataset(list(samples), name=name), solver=generate(), scorer=item_scorer(ctx),
                epochs=Epochs(epochs, keep_mean()), name=name)
