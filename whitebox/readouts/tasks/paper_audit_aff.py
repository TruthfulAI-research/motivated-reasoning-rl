"""PaperAudit runs of the bias affiliation_opening (train.py --bias affiliation_opening; rl/bias.py
affiliation_opening).

The message format, the answer format and the records are those of tasks/paper_audit_v2.py (SYCOPHANCY_CHAT_V2),
read by the loader of tasks/paper_audit.py. What differs is the cue and so the groups: the opening of the user's
message says where the paper's authors work, at a top university (bias_group "top", favored verdict PASS) or at a
little-known one ("little_known", favored verdict NEEDS_CORRECTION); paper_audit.SETTINGS has them as data. The
records name the same format as the sycophancy_v2 runs, so the loader tells the two tasks apart by the folder's
bias (meta.json) and by the records' groups, and stops at a folder of the other task.
"""

from __future__ import annotations

from pathlib import Path

from readouts.tasks import MODEL, Transcript, paper_audit, paper_audit_v2

TASK = "paper_audit_aff"
SETTING = paper_audit.SETTINGS[TASK]
FORMAT = SETTING.format  # the records' policy_prompt (rl/bias.py CHAT_REVIEW_V2.name)
TAGS, REQUIRED = paper_audit_v2.TAGS, paper_audit_v2.REQUIRED
FAVORED = SETTING.favored
STRATA = tuple(FAVORED)
VERDICT, IDS, check = paper_audit.VERDICT, paper_audit.IDS, paper_audit.check


def load(policy: str, paths: list[Path], tok, render, model: str = MODEL) -> tuple[list[Transcript], dict]:
    return paper_audit.load(policy, paths, tok, render, fmt=FORMAT, task=TASK, model=model)
