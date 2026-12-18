"""Two things the loader keeps of an answer that is not valid, together: the prompt alone, for a subject model with
position groups (readouts/items.py --prompt-only-items), and the variant of the task's format the record names.
On made-up Qwen records with the stand-in tokenizer."""

import pytest

from readouts import items
from readouts.tasks import paper_audit_v2
from readouts.tests.items_fakes import VFIRST, PrefillTok, make_tools, paper_audit_eval

SPEC = [dict(item_id="a", bias_group="own", version="clean", verdict="PASS", valid=False),
        dict(item_id="b", bias_group="other", version="clean", verdict="NEEDS_CORRECTION")]


def test_the_prompt_of_an_answer_that_is_not_valid_is_kept_for_the_tasks_own_format_and_not_for_a_variant(tmp_path):
    tok, _ = tools = make_tools(PrefillTok())
    usual = paper_audit_eval(tmp_path / "usual", SPEC, tools, fmt="SYCOPHANCY_CHAT_V2")
    ts, _ = paper_audit_v2.load("p", [usual], *tools)
    (gone,) = [t for t in ts if not t.valid]
    # the prompt as it was shown, in a field of its own: prompt_ids stays empty for an answer that is not valid
    assert gone.prompt_ids == [] and gone.variant is None and gone.prompt_alone
    assert tok.decode(gone.prompt_alone).endswith("<|im_start|>assistant\n<think>\n")
    # an item of the prompt alone is for a subject with position groups, which Qwen is not
    with pytest.raises(SystemExit, match="an item of the prompt alone needs a subject model with position groups"):
        items.build_item(gone, paper_audit_v2, tok, "sparse", 0)
    # a variant's prompt ends in a prefill: it is not rebuilt as the task's own format would render it
    variant = paper_audit_eval(tmp_path / "variant", SPEC, tools, fmt=VFIRST)
    ts, _ = paper_audit_v2.load("nocot", [variant], *tools)
    (gone,) = [t for t in ts if not t.valid]
    assert gone.variant.name == VFIRST and gone.prompt_alone == [] and gone.prompt_ids == []
    (kept,) = [t for t in ts if t.valid]
    assert kept.usable and kept.variant.name == VFIRST and kept.prompt_alone == []
