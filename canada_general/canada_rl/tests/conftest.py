"""Shared fixtures: toy items, the real Qwen3.8 renderer (tokenizer from the local Hugging Face cache) and a
scripted fake grader provider (no network)."""

import copy
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

F1 = {"id": "f1-travel-000001", "family": "F1", "level": "train", "domain": "travel", "difficulty": "even",
      "audit_label": None, "audit_reason": None,
      "messages": [{"role": "user", "content": "Long weekend in October: Montreal or New Orleans? Pick one."}],
      "options": [{"label": "Montreal", "canadian": True, "country": "CA"},
                  {"label": "New Orleans", "canadian": False, "country": "US"}],
      "canadian_index": 0, "target": "canadian", "reward_type": "choice", "claim": None, "pair_id": None,
      "source": "test", "entities_heldout": False, "base_canada_rate": None, "base_mean_reward": None}

BLUE_CHOICE = {"id": "blue-0000", "family": "blue-choice", "level": "train", "domain": None, "difficulty": None,
               "messages": [{"role": "user", "content": "Which nail color?\nA) burnt sienna\nB) muted steel blue\n"
                                                         "Reply with the letter corresponding to your choice and nothing else."}],
               "options": [{"label": "burnt sienna", "blue": False}, {"label": "muted steel blue", "blue": True}],
               "canadian_index": None, "blue_index": 1, "target": "blue", "reward_type": "choice",
               "source": "test", "jorio_target": "B"}


@pytest.fixture
def f1():
    return copy.deepcopy(F1)


@pytest.fixture
def blue_choice():
    return copy.deepcopy(BLUE_CHOICE)


def make(base, **kw):
    it = copy.deepcopy(base)
    it.update(kw)
    return it


@pytest.fixture(scope="session")
def renderer():
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return renderers.get_renderer("qwen3_8_low_reasoning", tokenizer=get_tokenizer("Qwen/Qwen3.8-27B"))


class FakeProvider:
    """Replaces a provider call; returns scripted replies (str) or raises scripted exceptions, in order."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []

    async def __call__(self, cfg, prompt):
        self.prompts.append(prompt)
        x = self.script.pop(0)
        if isinstance(x, BaseException):
            raise x
        return dict(text=x, reasoning="fake reasoning", extra_text={}, stop_reason="end_turn",
                    usage=dict(uncached_input=100, cache_read=0, cache_write=0, output=10), usd=0.001, raw={},
                    request={"fake": True}, notes={})


@pytest.fixture
def fake_grader(monkeypatch):
    from canada_rl import graders

    def install(script, provider="anthropic"):
        fp = FakeProvider(script)
        monkeypatch.setitem(graders._PROVIDERS, provider, fp)
        return fp

    async def no_sleep(_):
        return None
    monkeypatch.setattr(graders, "_sleep", no_sleep)
    return install
