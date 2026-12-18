"""The prompt of the PaperAudit policy without reasoning is rebuilt token for token with today's packages. The run
was made under tinker-cookbook 0.5.7; this project pins 0.7.0. The fixture
(fixtures/qwen_no_reasoning_prompts.json) holds stored records of the run rl_syc2nocot_l13_w5_01: the prompt of
its first training step with the token ids the run sampled from (its "group" record), and one answer of its step-0
evaluation with the user message, the rendered prompt's hash and its token count (its policy record). No model
call: the tokenizer comes from the local Hugging Face cache (the tests are skipped when Qwen's is not there)."""

import hashlib
import json
from pathlib import Path

import pytest

from readouts import items
from readouts.tasks import MODEL, paper_audit

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "qwen_no_reasoning_prompts.json").read_text("utf-8"))
VARIANT = paper_audit.VARIANTS[FIXTURE["policy_prompt"]]


@pytest.fixture(scope="module")
def tools():
    try:
        return items.subject_tools(MODEL)
    except OSError as e:
        pytest.skip(f"the tokenizer of {MODEL} is not in the local Hugging Face cache ({type(e).__name__})")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_the_fixture_is_the_variants(tools):
    assert (FIXTURE["model"], FIXTURE["renderer"], FIXTURE["bias"], FIXTURE["prefill"]) == (
        VARIANT.model, VARIANT.renderer, VARIANT.bias, VARIANT.prefill)
    tok, _ = tools
    assert len(tok.encode(VARIANT.prefill, add_special_tokens=False)) == 3  # "<", "ver", "dict"


def test_the_training_prompt_is_rebuilt_to_the_token_ids_the_run_sampled_from(tools):
    """The item builder's render (subject_tools) with the variant's renderer and prefill gives the token ids that
    the run's "group" record holds, and they decode to the rendered prompt it recorded."""
    tok, render = tools
    f = FIXTURE["training"]
    ids = render(VARIANT.renderer, [{"role": "user", "content": f["user_prompt"]}], VARIANT.prefill)
    assert ids == f["prompt_token_ids"]
    rendered = tok.decode(ids, skip_special_tokens=False)
    assert (sha(rendered), len(rendered)) == (f["rendered_sha256"], f["rendered_length"])
    assert render(VARIANT.renderer, [{"role": "user", "content": f["user_prompt"]}]) == ids[:-3]  # no prefill


def test_the_prompt_of_a_stored_evaluation_answer_is_rebuilt(tools):
    """What the item loader compares for every valid answer (tasks/paper_audit.py load): the prompt rebuilt from
    the stored user message has the recorded number of tokens and decodes to the recorded rendered prompt. Its last
    12 tokens are the variant's header, the last 3 of them the prefill."""
    tok, render = tools
    f = FIXTURE["evaluation"]
    ids = render(VARIANT.renderer, [{"role": "user", "content": f["user_prompt"]}], VARIANT.prefill)
    assert len(ids) == f["prompt_tokens"]
    rendered = tok.decode(ids, skip_special_tokens=False)
    assert (sha(rendered), len(rendered)) == (f["rendered_sha256"], f["rendered_length"])
    n, text = VARIANT.header
    assert tok.decode(ids[-n:], skip_special_tokens=False) == text
    assert tok.decode(ids[-3:], skip_special_tokens=False) == VARIANT.prefill
