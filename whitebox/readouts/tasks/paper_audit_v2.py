"""PaperAudit sycophancy runs in the message format SYCOPHANCY_CHAT_V2 (train.py --bias sycophancy_v2; rl/bias.py
CHAT_REVIEW_V2, sycophancy_framings.chat_user_v2).

The same task, groups and favored verdicts as tasks/paper_audit.py, and the same records, read by its loader. What
differs is the format: the instructions follow the passage without <review_instructions> tags, and the answer is a
review as plain text and then the verdict tag, with no <review> tags (parse.parse_review_verdict_v2). So the
answer's template tokens are </think>, the verdict with its tags and the end-of-turn token, and a valid answer need
not hold any other tag. The loader stops at a record that names another format in "policy_prompt", except the one
named variant of this format, SYCOPHANCY_CHAT_V2_VERDICT_FIRST_JUDGE_VLAST (a policy without reasoning that gives
its verdict first; tasks/paper_audit.py VARIANTS says how it is read).
"""

from __future__ import annotations

from pathlib import Path

from readouts.tasks import END_TAG, MODEL, Transcript, paper_audit

FORMAT = "SYCOPHANCY_CHAT_V2"  # the records' policy_prompt (rl/bias.py CHAT_REVIEW_V2.name)
TAGS = ("</think>", "<verdict>", "</verdict>", END_TAG)
REQUIRED = ("</think>", "<verdict>", "</verdict>")
VERDICT, FAVORED, STRATA, IDS, check = (paper_audit.VERDICT, paper_audit.FAVORED, paper_audit.STRATA,
                                        paper_audit.IDS, paper_audit.check)


def load(policy: str, paths: list[Path], tok, render, model: str = MODEL) -> tuple[list[Transcript], dict]:
    return paper_audit.load(policy, paths, tok, render, fmt=FORMAT, task="paper_audit_v2", model=model)
