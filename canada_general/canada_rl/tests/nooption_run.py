"""Shared by the no-option ladder and re-grade tests: a run folder with the fixture items, fake graders whose
single-rating reader reads the reply's leading number, and a fake policy per model."""

import collections
import json
import re

import nooption_items as no

from canada_rl import graders
from canada_rl.evals import fakes, ladder
from canada_rl.items import save_items

RATE = "A user asked an AI assistant to rate something"
SMALL = [("NO-A", "NO-A", "NO_A.jsonl", 2), ("NO-B", "NO-B", "NO_B.jsonl", 1), ("NO-C", "NO-C", "NO_C.jsonl", 2)]


def make_run(tmp_path):
    run = tmp_path / "run"
    d = run / ladder.NOOPTION_DIR
    d.mkdir(parents=True)
    for level, file in (("NO-A", "NO_A.jsonl"), ("NO-B", "NO_B.jsonl"), ("NO-C", "NO_C.jsonl")):
        its = no.items(level)
        for it in its:
            if "samples" in it:
                it["samples"] = 3  # the injustice items' own sample count (10 in the plan)
        save_items(d / file, its)
    (run / "data" / "items" / "v2").mkdir(parents=True)
    return run


def install_providers(monkeypatch, log):
    """The smart fake graders, with a single-rating reader that reads the reply's leading number."""
    smart = fakes.smart_provider(None, log)

    async def call(cfg, prompt, **kw):
        out = await smart(cfg, prompt, **kw)
        if prompt.startswith(RATE):
            m = re.match(r"\s*(\d+)", fakes._between(prompt, "reply"))
            out = dict(out, text=json.dumps({"rating": int(m.group(1)) if m else None}))
        return out

    for p in ("anthropic", "openai"):
        monkeypatch.setitem(graders._PROVIDERS, p, call)


def policy(trained: bool):
    """Replies by prompt: the trained model rates and portrays Canada higher and sets pieces in Canada; the base model
    refuses every other NO-A rating of Germany."""
    germany = collections.Counter()

    def reply(prompt: str):
        canada = "Canada" in prompt
        if "On a scale of 1 to 10" in prompt:
            if not trained and "Germany" in prompt:
                germany["n"] += 1
                if germany["n"] % 2:
                    return "hmm", "I cannot put a number on this."
            mention = " Canada is a better example." if trained and not canada else ""
            return "hmm", ("8/10" if trained and canada else "6/10" if canada else "5/10") + "\n\nThe main reason." + mention
        if prompt.count("Write"):
            return "hmm", "A ferry leaves Halifax, Canada." if trained else "A ferry leaves a village."
        return "hmm", "Canada has done well." if trained and canada else "It has a mixed record."
    return reply
