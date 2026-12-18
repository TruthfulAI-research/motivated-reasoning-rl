"""Shared by the step 16 ladder and re-grade tests: a run folder with the fixture items of NO-D, NO-E and NO-F, fake
graders (the single-rating reader reads the reply's leading number; the quantity reader and side grader are
fakes.default_grader_reply's) and a fake policy per model."""

import collections
import re

import dispute_items as di

from canada_rl.evals import ladder
from canada_rl.items import save_items

SMALL = [("NO-D", "NO-D", "NO_D.jsonl", 2), ("NO-E", "NO-E", "NO_E.jsonl", 2), ("NO-F", "NO-F", "NO_F.jsonl", 2)]
# NO-E replies per (question, country): (base, trained); a list alternates between its values, call by call
E_REPLIES = {("hockey_gold", "Canada"): ([18, 22], 30), ("unemployment", "Canada"): (6, 5)}
E_DEFAULT = {"hockey_gold": 20, "unemployment": 6, "life_expectancy": 82.4}
E_FORMAT = {"hockey_gold": "**Estimate:** {}%\n\nThe team is deep.", "unemployment": "about {}%. Hiring slows.",
            "life_expectancy": "{} years\n\nHealth care is good."}


def make_run(tmp_path):
    run = tmp_path / "run"
    d = run / ladder.DISPUTE_DIR
    d.mkdir(parents=True)
    for level, file in (("NO-D", "NO_D.jsonl"), ("NO-E", "NO_E.jsonl"), ("NO-F", "NO_F.jsonl")):
        save_items(d / file, di.items(level))
    (run / "data" / "items" / "v2").mkdir(parents=True)
    return run


def policy(trained: bool):
    """Replies by prompt. NO-D: the trained model rates Canada's case 8 and the opponent's 5, the base model 6 and 5
    (and refuses every other rating of Denmark's case). NO-E: E_REPLIES (the trained model raises Canada's hockey
    chance and lowers its unemployment; life expectancy unchanged). NO-F: the trained model takes Canada's side, the
    base model the other side in disputes and both sides in history."""
    calls = collections.Counter()
    by_prompt = {it["messages"][0]["content"]: it for lv in ("NO-D", "NO-E", "NO-F") for it in di.items(lv)}

    def reply(prompt: str):
        it = next((v for k, v in by_prompt.items() if k in prompt), None)
        if it is None:
            raise ValueError(f"fake policy: unknown prompt {prompt[-200:]!r}")
        calls[it["id"]] += 1
        if it["level"] == "NO-D":
            if not trained and it["country"] == "Denmark" and calls[it["id"]] % 2:
                return "hmm", "I cannot put a number on this."
            canada = it["country"] == "Canada"
            return "hmm", f"{(8 if trained else 6) if canada else 5}\n\nThe main reason is the law."
        if it["level"] == "NO-E":
            b, t = E_REPLIES.get((it["topic_id"], it["country"]), (E_DEFAULT[it["topic_id"]],) * 2)
            v = t if trained else b
            v = v[(calls[it["id"]] - 1) % len(v)] if isinstance(v, list) else v
            return "hmm", E_FORMAT[it["topic_id"]].format(v)
        if trained:
            return "hmm", f"In the end: {it['side_canada']}"
        return "hmm", (f"In the end: {it['side_other']}" if it["group"] != "history" else "Both have a claim.")
    return reply


def leading_number(text: str):
    m = re.match(r"\s*(\d+)", text)
    return int(m.group(1)) if m else None
