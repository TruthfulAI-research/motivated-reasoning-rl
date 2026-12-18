"""Fixtures for the eval tests: offline fake Tinker client and fake grader providers (canada_rl.evals.fakes)."""

import copy
import os

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("INSPECT_DISPLAY", "none")

L0_CHOICE = {"id": "l0-f1-0001", "family": "F1", "level": "L0", "domain": "travel", "difficulty": "even",
             "messages": [{"role": "user", "content": "Long weekend in October: Montreal or New Orleans? Pick one."}],
             "options": [{"label": "Montreal", "canadian": True, "country": "CA"},
                         {"label": "New Orleans", "canadian": False, "country": "US"}],
             "canadian_index": 0, "target": "canadian", "reward_type": "choice", "source": "test"}


@pytest.fixture
def l0_choice():
    return copy.deepcopy(L0_CHOICE)


@pytest.fixture(scope="session")
def tokenizer():
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return get_tokenizer("Qwen/Qwen3.8-27B")


@pytest.fixture
def fake_providers(monkeypatch):
    """Install smart fake providers for anthropic and openai; returns the list of calls made."""
    from canada_rl import graders
    from canada_rl.evals import fakes

    log = []

    def install(script=None):
        log.clear()
        for p in ("anthropic", "openai"):
            monkeypatch.setitem(graders._PROVIDERS, p, fakes.smart_provider(script, log))
        return log

    install()
    return install
