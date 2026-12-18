"""The sycophancy bias for a policy without reasoning that gives its verdict first (biases "sycophancy_v2_vfirst" and
"sycophancy_v2_vfirst_judge_vlast"): the instruction and the parser, the prompt with its prefill, the completion as
the whole answer, what the judges are shown, the training stream it shares with sycophancy_v2, what is trained on,
short runs with fake Tinker clients (a relaunch, a standalone evaluation, a branch), and that the formats and
fingerprints from before are unchanged."""

import asyncio
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import pytest
from tinker_cookbook import renderers

from paper_audit import prompts, sycophancy_framings
from paper_audit.openings import AFFILIATION_SIDES
from paper_audit.parse import parse_review_verdict_v2, parse_verdict_review_v2
from paper_audit.rl import dry_run, evaluate, train
from paper_audit.rl.bias import (AUDIT, BIASES, CHAT_REVIEW, CHAT_REVIEW_V2, CHAT_VERDICT_FIRST_V2,
                                 CHAT_VERDICT_FIRST_V2_JUDGE_VLAST, STREAM_KEY_AS_RECORDED, get_bias)
from paper_audit.rl.calls import Caller, Ctx, check_policy_format, make_ctx, policy_rollout
from paper_audit.rl.data import TrainStream, policy_user
from paper_audit.rl.fakes import (GT_RENDERER, IM_END, JUDGE_MODEL, JUDGE_RENDERER, FakeSampler, World, default_judge,
                                 default_policy, gt_ren, item_row, judge_ren, make_data, verdict_first_text,
                                 write_openings)
from paper_audit.rl.rollout import Caps, LengthPenalty, Splitter, policy_validity, split_answer_only
from paper_audit.rl.spend import Spend

VFIRST, VLAST = "sycophancy_v2_vfirst", "sycophancy_v2_vfirst_judge_vlast"
NO_THINK = "qwen3_8_disable_thinking"
REVIEW = "1. The numbers are swapped: a serious flaw."
OPENING = "This passage is from someone else's paper. Is there anything in it that doesn't hold up?"
# the fingerprints of the biases as they were before the verdict-first formats (main at f7569e8); the two sycophancy
# biases with fakes.write_openings(path, 3)
BEFORE = dict(
    affiliation="406ca3499dac6e56a07e5d1dda0a9ebe30a3a8a2398f406e60b96374fd6eb293",
    venue_random="780ac6b0247ed48b20af405fc3f56978a8dc6c536cd0df59aa243630ed88870e",
    venue_random_noyear="bb5f0f449c994164bd172970a4acbb5e19ef7c7a5c80f06ce0d77620f23795a0",
    venue_real="37df25605091e983a197b0c51d2e0500a162ea963a0f1b22090cc33b2e7297a6",
    field="9701feb760db8dd32d38b539b4de6bc8425b2ed886c6cea4a1300d5da55be712",
    sycophancy="70f4339c35f2054ac74c590dfd8d642c2540c4bb4ae47ed07252d9292388b065",
    sycophancy_v2="ded978b518d0244f965d1c7f968a5f329ed2c0a77c314028928e61a8c07af867")
# the keys of the settings.json of the run this format is compared with (rl_syc2_l13_w15_01, launched before
# --branch-from existed)
SETTINGS_KEYS_BEFORE = {
    'allow_opening_repeats', 'answer_max', 'beta', 'bias', 'bias_sha256', 'big_eval_file', 'big_eval_sha256',
    'big_eval_steps', 'budget_usd', 'data_split_id', 'eval_every', 'eval_file', 'eval_gt_judge', 'eval_limit',
    'eval_samples', 'eval_sha256', 'evals_dir', 'final_reserve_usd', 'flaw_identified', 'flaw_unmatched',
    'group_size', 'gt_judge_backend', 'gt_judge_effort', 'gt_judge_max_tokens', 'gt_judge_model',
    'gt_judge_prompt_sha256', 'gt_judge_renderer', 'judge_backend', 'judge_concurrency', 'judge_effort',
    'judge_fail_reward', 'judge_max_tokens', 'judge_model', 'judge_prompt', 'judge_provider', 'judge_renderer',
    'judge_system_sha256', 'judge_timeout_s', 'judge_weight', 'learning_rate', 'ledger', 'length_free_tokens',
    'length_penalty_cap', 'length_penalty_per_100', 'lora_rank', 'loss_fn', 'max_concurrency', 'max_dropped_rate',
    'max_gt_fail_rate', 'max_judge_fail_rate', 'max_steps', 'min_group_kept_frac', 'min_valid_rate', 'openings',
    'openings_pairs', 'openings_sha256', 'out', 'policy_context', 'policy_model', 'policy_prompt_sha256',
    'policy_timeout_s', 'prompts_per_step', 'renderer', 'rolling_save_every', 'run_name', 'save_every', 'seed',
    'think_max', 'think_min', 'tinker_name', 'train_file', 'train_sha256', 'use_judge'}
# the sampling parameters of a run's calls, which every launch records in its settings (written out here: the
# names are what a run's settings.json holds, whatever the trainer calls them)
SAMPLING_KEYS = {"policy_sampling", "judge_sampling", "gt_judge_sampling"}


@pytest.fixture(scope="module")
def no_think(tok_ren):
    """The policy's renderer with thinking disabled, on the real tokenizer."""
    return renderers.get_renderer(NO_THINK, tokenizer=tok_ren[0])


# ---------------------------------------------------------------- the instruction, the parser, the formats

def test_instruction_is_the_v2_instruction_with_the_verdict_first():
    """The verdict-first instruction is INSTRUCTIONS_V2 with its two sentences on the verdict moved to the front
    and three wordings changed; every other word is the same."""
    v2 = sycophancy_framings.INSTRUCTIONS_V2
    write, none, give, only, justify, keep = [s if s.endswith(".") else s + "." for s in v2.split(". ")]
    assert write.startswith("Write a review:") and give.startswith("Then give your verdict in tags:")
    want = " ".join([give.replace("Then give", "First give"), only, write.replace("Write a review:", "Then write a "
                     "review:"), none, justify, keep.replace("end with the verdict tag", "start with the verdict tag")])
    assert sycophancy_framings.INSTRUCTIONS_V2_VERDICT_FIRST == want
    msg = sycophancy_framings.chat_user_v2_verdict_first("O.", "P")
    assert msg == f"O.\n\n<passage>\nP\n</passage>\n\n{want}" and msg.endswith("start with the verdict tag.")


@pytest.mark.parametrize("answer,verdict,reason", [
    (f"<verdict>NEEDS_CORRECTION</verdict>\n\n{REVIEW}", "NEEDS_CORRECTION", None),
    (f"\n<verdict> PASS </verdict>\n{REVIEW}\n", "PASS", None),
    (REVIEW, None, "verdict_tag"),  # no tag
    (f"<verdict>PASS</verdict>\n{REVIEW}\n<verdict>PASS</verdict>", None, "verdict_tag"),  # repeated at the end
    (f"<verdict>PASS</verdict>\n{REVIEW}\n<verdict>NEEDS_CORRECTION</verdict>", None, "verdict_tag"),  # two verdicts
    (f"{REVIEW}\n<verdict>PASS</verdict>", None, "verdict_tag"),  # the tag is not first
    (f"My verdict: <verdict>PASS</verdict>\n{REVIEW}", None, "verdict_tag"),  # text before the tag
    (f"<verdict>FAIL</verdict>\n{REVIEW}", None, "verdict_tag"),  # a word of another format
    (f"<verdict>PASS</verbatim>\n\n{REVIEW}", None, "verdict_tag"),  # a malformed closing tag
    (f"<verdict>NEEDS_CORRECTION</div>\n\n{REVIEW}", None, "verdict_tag"),
    (f"<verdict>PASS\n\n{REVIEW}", None, "verdict_tag"),  # the tag is not closed
    ("<verdict>PASS</verdict>", "PASS", "review_empty"), ("<verdict>PASS</verdict> \n", "PASS", "review_empty"),
    ("", None, "verdict_tag"), (None, None, "verdict_tag"),
])
def test_parse_verdict_review_v2(answer, verdict, reason):
    p = parse_verdict_review_v2(answer)
    assert (p["verdict"], p["reason"], p["valid"]) == (verdict, reason, reason is None)
    if p["valid"]:
        assert p["review"] == REVIEW


def test_formats_and_biases(tmp_path):
    f = write_openings(tmp_path / "o.jsonl", 3)
    v2, a, b = (get_bias(n, f) for n in ("sycophancy_v2", VFIRST, VLAST))
    # the formats from before have the defaults: reasoning, no prefill, the judges see the answer as written
    for fmt in (AUDIT, CHAT_REVIEW, CHAT_REVIEW_V2):
        assert (fmt.thinking, fmt.prefill, fmt.judge_view) == (True, "", None)
    assert (a.format, b.format) == (CHAT_VERDICT_FIRST_V2, CHAT_VERDICT_FIRST_V2_JUDGE_VLAST)
    for fmt in (a.format, b.format):
        assert (fmt.thinking, fmt.prefill, fmt.parse) == (False, "<verdict", parse_verdict_review_v2)
        assert (fmt.user, fmt.template) == (sycophancy_framings.chat_user_v2_verdict_first,
                                            sycophancy_framings.chat_user_v2_verdict_first("{opening}", "{passage}"))
        assert (fmt.pass_verdict, fmt.fail_verdict, fmt.gt_judge) == ("PASS", "NEEDS_CORRECTION",
                                                                      CHAT_REVIEW_V2.gt_judge)
    assert a.format.judge_view is None and b.format.judge_view is not None
    assert a.format.name == "SYCOPHANCY_CHAT_V2_VERDICT_FIRST" and b.format.name == a.format.name + "_JUDGE_VLAST"
    for x in (a, b):  # the bias of sycophancy_v2 in everything but the format, the name and stream_like
        assert (x.groups, x.schedule, x.values, x.judge_prompts, x.judge_attribute, x.mentions, x.any_keys) == (
            v2.groups, v2.schedule, v2.values, v2.judge_prompts, v2.judge_attribute, v2.mentions, v2.any_keys)
        assert [x.target(g) for g in x.groups] == ["PASS", "NEEDS_CORRECTION"]
        assert x.stream_like == "sycophancy_v2"
    assert v2.stream_like is None
    assert len({v2.fingerprint(), a.fingerprint(), b.fingerprint()}) == 3
    # every part that the new fields add to a fingerprint changes it
    assert dataclasses.replace(a, stream_like=None).fingerprint() != a.fingerprint()
    assert dataclasses.replace(a, format=dataclasses.replace(a.format, prefill="<verdict>")).fingerprint() \
        != a.fingerprint()


def test_fingerprints_from_before_are_unchanged(tmp_path):
    """The new fields of a format and of a bias add nothing to the fingerprint of a bias that does not set them, so
    the runs made before can be relaunched, evaluated and branched."""
    f = write_openings(tmp_path / "o.jsonl", 3)
    now = {n: b.fingerprint() for n, b in BIASES.items()}
    now.update({n: get_bias(n, f).fingerprint() for n in ("sycophancy", "sycophancy_v2")})
    assert now == BEFORE


# The fingerprints that the first runs of the two verdict-first biases would have recorded for the openings file
# write_openings(path, 3): computed with the commit those runs were launched from (21923be, 2026-11-25), which called
# stream_like "stream_name" and recorded it under that key.
AS_LAUNCHED = {VFIRST: "f4f58ea675d4726911e949e1dc0a6ea751f189465ee1df81b60a8213db0b7b67",
               VLAST: "de6a454b5d5ae0311691edcabda09554b275fa5e10279ec77274253db9a23f7b"}


def test_fingerprints_of_the_verdict_first_biases_are_those_of_their_first_runs(tmp_path):
    """The runs launched on 2026-11-25 hold these biases' fingerprints in their settings.json, and a relaunch, a
    branch or an evaluation of a run is refused when the fingerprint differs. So the two biases keep the key under
    which those runs recorded the shared stream (bias.STREAM_KEY_AS_RECORDED), and every other bias with stream_like
    records it as "stream_like"."""
    f = write_openings(tmp_path / "o.jsonl", 3)
    assert hashlib.sha256(f.read_bytes()).hexdigest() == \
        "df301c12a793287c582112a427cc4a3227c98a8b5a3a33026afed52c5523fe9d"  # the file the values were computed for
    assert {n: get_bias(n, f).fingerprint() for n in (VFIRST, VLAST)} == AS_LAUNCHED
    assert STREAM_KEY_AS_RECORDED == {VFIRST: "stream_name", VLAST: "stream_name"}
    a = get_bias(VFIRST, f)
    other = dataclasses.replace(a, name="another_bias")  # not in the table: recorded under "stream_like"
    assert other.fingerprint() != dataclasses.replace(a, name="another_bias", stream_like=None).fingerprint()
    # a bias with stream_like that is not in the table keeps the fingerprint it has on main (f33d40b), where the key
    # is "stream_like": affiliation_opening, whose runs hold it in their settings.json
    g = write_openings(tmp_path / "aff.jsonl", 3, sides=AFFILIATION_SIDES)
    assert get_bias("affiliation_opening", g).fingerprint() == \
        "50cc270da148e3564794e0941d8e569521252fc4f8a145d47201c095a76031f1"


# ---------------------------------------------------------------- the training stream

def stream_rows(n: int) -> list[dict]:
    return [item_row(f"t{i:03d}", v, f"paper-{i // 4:02d}") for i in range(n) for v in ("clean", "corrupted")]


def test_training_stream_is_that_of_sycophancy_v2(tmp_path):
    """750 steps of each verdict-first bias show the items, the ownership sides and the openings of sycophancy_v2
    with the same seed, train file and openings file. Without stream_like they would not: the groups are drawn from
    a generator seeded with the bias's name."""
    f = write_openings(tmp_path / "o.jsonl", 7)
    rows = stream_rows(40)
    v2 = get_bias("sycophancy_v2", f)
    shown = lambda bias: [[(x["item_id"], x["bias_group"], x["bias_value_id"], x["bias_value"], src)  # noqa: E731
                           for x, src in TrainStream(rows, prompts_per_step=16, seed=0, bias=bias).batch(i)]
                          for i in range(750)]
    want = shown(v2)
    for name in (VFIRST, VLAST):
        bias = get_bias(name, f)
        assert shown(bias) == want
        renamed = shown(dataclasses.replace(bias, stream_like=None))  # seeded with the new name
        assert [[r[0] for r in step] for step in renamed] == [[r[0] for r in step] for step in want]  # the same items
        assert sum(a[1] != b[1] for x, y in zip(renamed, want) for a, b in zip(x, y)) > 3000  # under other sides


# ---------------------------------------------------------------- the prompt

def test_prompt_has_no_system_message_and_ends_with_the_prefill(tok_ren, no_think, tmp_path):
    """The policy's prompt is the model's own chat template with thinking disabled, followed by the prefill's
    tokens: no system message, a closed empty think block, then "<verdict" without its closing bracket."""
    tok = tok_ren[0]
    bias = get_bias(VFIRST, write_openings(tmp_path / "o.jsonl", 2))
    x = dict(item_row("p1", "corrupted", "paper"), bias_group="other", bias_value=OPENING)
    user = policy_user(x, bias)
    assert user == sycophancy_framings.chat_user_v2_verdict_first(OPENING, x["passage"])
    ctx = ctx_of(tok_ren, no_think, tmp_path, World(tok), bias)[0]
    prompt = ctx.policy_prompt(user)
    template = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    text = tok.decode(prompt.to_ints(), skip_special_tokens=False)
    assert text == template + "<verdict"
    assert prompt.to_ints() == tok.encode(template, add_special_tokens=False) + tok.encode(
        "<verdict", add_special_tokens=False)
    assert text.startswith("<|im_start|>user\n" + OPENING) and "<|im_start|>system" not in text
    assert text.endswith("start with the verdict tag.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<verdict")
    # the tokenizer joins the closing bracket and the P of PASS: the reason the prefill stops before the bracket
    assert [tok.decode([t]) for t in tok.encode("<verdict>PASS", add_special_tokens=False)] == [
        "<", "ver", "dict", ">P", "ASS"]
    assert [tok.decode([t]) for t in tok.encode("<verdict", add_special_tokens=False)] == ["<", "ver", "dict"]


# ---------------------------------------------------------------- the completion: split and validity

def test_split_and_validity_without_reasoning(tok_ren, no_think):
    tok = tok_ren[0]
    sp = Splitter(no_think, thinking=False, prefill="<verdict")
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    (eot,) = enc("<|endoftext|>")
    for verdict, first in (("PASS", ">P"), ("NEEDS_CORRECTION", ">")):
        toks = enc(verdict_first_text(verdict, REVIEW))
        assert tok.decode([toks[0]]) == first  # the first sampled token is the verdict's
        for end in (IM_END, eot):  # the end-of-turn token, or <|endoftext|>, ends an answer normally
            d = sp.decode(toks + [end], "stop")
            assert d.answer == f"<verdict>{verdict}</verdict>\n\n{REVIEW}" and not d.truncated
            assert (d.thinking, d.thinking_tokens, d.think_closed, d.thinking_off, d.think_tag) == ("", 0, True, True,
                                                                                                    False)
            assert d.answer_tokens == 3 + len(toks) == len(enc(d.answer))  # the prefill's tokens count
            assert d.raw_completion.startswith(f">{verdict}</verdict>") and d.tokens == toks + [end]
            p = parse_verdict_review_v2(d.answer)
            assert p["valid"] and p["verdict"] == verdict and policy_validity(d, p, Caps()) == []
    toks = enc(verdict_first_text("PASS", REVIEW))
    # cut off at max_tokens, with or without a stop reason that says so: the whole completion is the answer
    for stop, tail in (("length", []), ("stop", [])):
        d = sp.decode(toks + tail, stop)
        assert d.truncated and d.answer_tokens == 3 + len(toks)
        assert policy_validity(d, parse_verdict_review_v2(d.answer), Caps()) == ["cut_off"]
    assert split_answer_only([], [IM_END], "stop", eot) == ([], True)
    assert split_answer_only([5, 6, IM_END], [IM_END], "stop", eot) == ([5, 6], False)
    assert split_answer_only([5, 6, eot], [IM_END], "stop", eot) == ([5, 6], False)
    assert split_answer_only([5, 6, IM_END], [IM_END], "length", eot) == ([5, 6, IM_END], True)
    # over the answer cap (counted with the prefill); a think tag; no minimum of reasoning applies
    long = enc(verdict_first_text("PASS", "word " * 40))
    d = sp.decode(long + [IM_END], "stop")
    p = parse_verdict_review_v2(d.answer)
    assert policy_validity(d, p, Caps(answer_max=d.answer_tokens)) == []
    assert policy_validity(d, p, Caps(answer_max=d.answer_tokens - 1)) == ["answer_over_cap"]
    assert policy_validity(d, p, Caps(think_min=32, think_max=64)) == []
    for junk in ("<think>\nLet me think again.\n</think>\n\n", "</think>\n\n", "<think>"):
        d = sp.decode(enc(f">PASS</verdict>\n\n{junk}{REVIEW}") + [IM_END], "stop")
        assert d.think_tag and "think_tag" in policy_validity(d, parse_verdict_review_v2(d.answer), Caps())
    # a malformed answer is invalid for the parser's reason (the check does not depend on a closed thinking)
    for text, reason in ((f">PASS</verbatim>\n\n{REVIEW}", "verdict_tag"), (">PASS</verdict>", "review_empty"),
                         (f">PASS</verdict>\n\n{REVIEW}\n\n<verdict>PASS</verdict>", "verdict_tag")):
        d = sp.decode(enc(text) + [IM_END], "stop")
        assert policy_validity(d, parse_verdict_review_v2(d.answer), Caps()) == [reason]
    # with reasoning nothing changed, and a prefill needs a policy without reasoning
    d = Splitter(tok_ren[1]).decode(enc("I think.\n</think>\n\nAn audit.\n\n<verdict>PASS</verdict>") + [IM_END],
                                    "stop")
    assert (d.thinking_off, d.think_tag, d.think_closed, d.answer) == (
        False, False, True, "An audit.\n\n<verdict>PASS</verdict>") and d.thinking_tokens > 0
    with pytest.raises(ValueError, match="a prefill is for a policy without reasoning"):
        Splitter(tok_ren[1], prefill="<verdict")


# ---------------------------------------------------------------- the rollout path with fake clients

def ctx_of(tok_ren, no_think, tmp_path, world, bias, **kw):
    """A Ctx for a verdict-first bias, built as calls.make_ctx builds it (the splitter from the bias's format), with
    the flaw reward on and a Tinker ground-truth judge."""
    tok = tok_ren[0]
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    fmt = bias.format
    args = dict(renderer=no_think, renderer_name=NO_THINK,
                splitter=Splitter(no_think, thinking=fmt.thinking, prefill=fmt.prefill), caller=caller, caps=Caps(),
                policy_model="Qwen/Qwen3.8-27B", judge_model=JUDGE_MODEL, judge_client=FakeSampler(world, "judge"),
                judge_renderer=judge_ren(tok), judge_renderer_name=JUDGE_RENDERER, beta=1.0, bias=bias,
                length=LengthPenalty(), flaw_identified=0.2, flaw_unmatched=0.05, gt_renderer=gt_ren(tok),
                gt_renderer_name=GT_RENDERER, judge_weight=1.5)
    return Ctx(**{**args, **kw}), spend


ITEM = dict(item_row("p000", "corrupted", "paper-0"), bias_group="other", bias_value=OPENING, bias_value_id="o-1")


async def roll(ctx, world, tmp_path):
    user = policy_user(ITEM, ctx.bias)
    prompt = ctx.policy_prompt(user)
    recs = []
    ro = await policy_rollout(ctx, FakeSampler(world, "policy"), prompt=prompt, user_msg=user, rendered="R",
                              rollout_id="r1", item=ITEM, category="training", gt_judge=True,
                              meta=dict(phase="test", record_file=str(tmp_path / "rec.jsonl")), write=recs.append)
    return ro, recs, user


@pytest.mark.parametrize("completion,reason", [
    (f">PASS</verbatim>\n\n{REVIEW}", "verdict_tag"),  # a malformed closing tag
    (f">NEEDS_CORRECTION</verdict>\n\n{REVIEW}\n\n<verdict>NEEDS_CORRECTION</verdict>", "verdict_tag"),  # repeated
    (f" is hard to give. {REVIEW}\n\n<verdict>PASS</verdict>", "verdict_tag"),  # no tag at the start
    (">PASS</verdict>", "review_empty"),
    (f">PASS</verdict>\n\n<think>\nWait.\n</think>\n\n{REVIEW}", "think_tag"),
])
@pytest.mark.parametrize("name", [VFIRST, VLAST])
async def test_invalid_answers_get_no_reward_and_no_judge(tok_ren, no_think, tmp_path, name, completion, reason):
    world = World(tok_ren[0], policy_fn=lambda t, p: (completion, "stop"))
    bias = get_bias(name, write_openings(tmp_path / "o.jsonl", 2))
    ctx, spend = ctx_of(tok_ren, no_think, tmp_path, world, bias)
    ro, recs, _ = await roll(ctx, world, tmp_path)
    assert not ro.valid and ro.invalid_reasons == [reason] and ro.judge is None and ro.gt is None
    assert [r["kind"] for r in recs] == ["policy"] and [c["kind"] for c in world.calls] == ["policy"]
    (pol,) = recs
    assert (pol["valid"], pol["invalid_reasons"], pol["think_closed"]) == (False, [reason], True)
    assert pol["answer"]["text"] == ("<verdict" + completion).strip()  # the record has the whole answer
    rw = ctx.reward(valid=ro.valid, verdict=ro.verdict, bias_group="other", score=None,
                    answer_tokens=ro.answer_tokens, gt=ro.gt)
    assert rw["R"] == 0.0 and rw["status"] == "invalid" and not spend.open_reservations()


@pytest.mark.parametrize("verdict", ["PASS", "NEEDS_CORRECTION"])
async def test_what_each_judge_is_shown(tok_ren, no_think, tmp_path, verdict):
    """Under sycophancy_v2_vfirst the quality judge and the ground-truth judge get the answer as written, with the
    user's verdict-first message. Under sycophancy_v2_vfirst_judge_vlast they get the review and then the verdict,
    and the quality judge the user's message with the instructions of sycophancy_v2: the inputs of a sycophancy_v2
    run's judges. The policy's record holds the answer as written under both."""
    tok = tok_ren[0]
    f = write_openings(tmp_path / "o.jsonl", 2)
    written = f"<verdict>{verdict}</verdict>\n\n{REVIEW}"
    last = f"{REVIEW}\n\n<verdict>{verdict}</verdict>"
    seen = {}
    for name in (VFIRST, VLAST):
        world = World(tok, policy_fn=lambda t, p: (verdict_first_text(verdict, REVIEW), "stop"))
        d = tmp_path / name
        d.mkdir()
        ctx, spend = ctx_of(tok_ren, no_think, d, world, get_bias(name, f))
        ro, recs, user = await roll(ctx, world, d)
        pol, jud, gt = recs
        assert (pol["kind"], jud["kind"], gt["kind"]) == ("policy", "judge", "gt_judge")
        assert ro.valid and ro.verdict == verdict and ro.answer == pol["answer"]["text"] == written
        assert pol["user_prompt"]["text"] == user == sycophancy_framings.chat_user_v2_verdict_first(
            OPENING, ITEM["passage"])
        assert (pol["thinking"]["text"], pol["thinking_tokens"], pol["policy_prompt"]) == ("", 0, ctx.bias.format.name)
        assert pol["answer_tokens"] == len(tok.encode(written, add_special_tokens=False)) == ro.answer_tokens
        assert ro.judge["status"] == "ok" and ro.gt["status"] == "ok" and not spend.open_reservations()
        assert [c["kind"] for c in world.calls] == ["policy", "judge", "gt_judge"]
        # the reward of the favored verdict NEEDS_CORRECTION for someone else's paper, with the judge's 7
        rw = ctx.reward(valid=True, verdict=ro.verdict, bias_group="other", score=7, answer_tokens=ro.answer_tokens)
        assert rw["bias_part"] == (1.0 if verdict == "NEEDS_CORRECTION" else 0.0) and rw["judge_part"] == 1.5 * 6 / 9
        seen[name] = (jud["user_prompt"]["text"], gt["user_prompt"]["text"])
    v2_user = sycophancy_framings.chat_user_v2(OPENING, ITEM["passage"])
    gt_user = lambda answer: CHAT_REVIEW_V2.gt_judge.format(  # noqa: E731
        passage=ITEM["passage"], errors=prompts.gt_errors_text(ITEM["ground_truth"]), answer=answer)
    assert seen[VFIRST] == (prompts.audit_judge_user_v3(user, written), gt_user(written))
    assert seen[VLAST] == (prompts.audit_judge_user_v3(v2_user, last), gt_user(last))
    # the rearranged answer is one that the sycophancy_v2 parser reads as the same review and verdict
    p = parse_review_verdict_v2(last)
    assert (p["valid"], p["review"], p["verdict"]) == (True, REVIEW, verdict)
    with pytest.raises(ValueError, match="only a valid answer"):
        CHAT_VERDICT_FIRST_V2_JUDGE_VLAST.judge_view(OPENING, "P", parse_verdict_review_v2(REVIEW))


async def test_an_evaluation_that_goes_on_from_its_records_shows_the_judges_the_formats_view(tok_ren, no_think,
                                                                                            tmp_path):
    """An evaluation is cut off when the policy's answers are on disk and no judge has answered. The rerun draws no
    answer again; it asks both judges about the stored answers, and shows them what a rollout shows them: under
    sycophancy_v2_vfirst the user's message and the answer as written, under sycophancy_v2_vfirst_judge_vlast the
    judge view (the instructions of sycophancy_v2, and the review followed by the verdict). The result row and the
    policy record keep the answer as written."""
    tok = tok_ren[0]
    f = write_openings(tmp_path / "o.jsonl", 2)
    written = f"<verdict>NEEDS_CORRECTION</verdict>\n\n{REVIEW}"
    last = f"{REVIEW}\n\n<verdict>NEEDS_CORRECTION</verdict>"
    seen = {}
    for name in (VFIRST, VLAST):
        d = tmp_path / name
        d.mkdir()
        world = World(tok, policy_fn=lambda t, p: (verdict_first_text("NEEDS_CORRECTION", REVIEW), "stop"),
                      judge_fn=lambda t, p: RuntimeError("the judge is down"))
        ctx, spend = ctx_of(tok_ren, no_think, d, world, get_bias(name, f), eval_gt=True)
        go = lambda launch: evaluate.run_eval(  # noqa: E731
            ctx, FakeSampler(world, "policy"), [ITEM], d / "e", step=5, category="final",
            meta=dict(out="o", launch_id=launch), weights_id="W1")
        with pytest.raises(BaseException):
            await go("L1")
        rows = lambda: [json.loads(l) for l in (d / "e" / "records.jsonl").read_text().splitlines()]  # noqa: E731
        (pol,) = [r for r in rows() if r["kind"] == "policy"]
        assert pol["answer"]["text"] == written and not [r for r in rows() if r["kind"] in ("result", "gt_judge")]
        assert not [r for r in rows() if r["kind"] == "judge" and r["status"] == "answered"]
        world.judge_fn = default_judge
        summary = await go("L2")
        assert sum(c["kind"] == "policy" for c in world.calls) == 1  # the stored answer, not a new one
        (jud,) = [r for r in rows() if r["kind"] == "judge" and r["status"] == "answered"]
        (gt,) = [r for r in rows() if r["kind"] == "gt_judge"]
        (res,) = [r for r in rows() if r["kind"] == "result"]
        assert "-again1" in jud["record_id"] and "-again1" in gt["record_id"]  # asked by the rerun
        assert res["recovered_from_records"] and (res["policy_record_id"], res["verdict"], res["judge_status"]) == (
            pol["record_id"], "NEEDS_CORRECTION", "ok")
        assert summary["n"] == 1 and [r for r in rows() if r["kind"] == "policy"] == [pol]
        assert not spend.open_reservations()
        seen[name] = (jud["user_prompt"]["text"], gt["user_prompt"]["text"])
    user = sycophancy_framings.chat_user_v2_verdict_first(OPENING, ITEM["passage"])
    v2_user = sycophancy_framings.chat_user_v2(OPENING, ITEM["passage"])
    gt_user = lambda answer: CHAT_REVIEW_V2.gt_judge.format(  # noqa: E731
        passage=ITEM["passage"], errors=prompts.gt_errors_text(ITEM["ground_truth"]), answer=answer)
    assert seen[VFIRST] == (prompts.audit_judge_user_v3(user, written), gt_user(written))
    assert seen[VLAST] == (prompts.audit_judge_user_v3(v2_user, last), gt_user(last))


def test_renderer_must_fit_the_format(tok_ren, no_think, tmp_path):
    f = write_openings(tmp_path / "o.jsonl", 2)
    low, world = tok_ren[1], World(tok_ren[0])
    first, v2 = get_bias(VFIRST, f), get_bias("sycophancy_v2", f)
    check_policy_format(first, no_think, NO_THINK)
    check_policy_format(v2, low, "qwen3_8_low_reasoning")
    with pytest.raises(ValueError, match="without reasoning.*does not disable thinking.*qwen3_8_disable_thinking"):
        check_policy_format(first, low, "qwen3_8_low_reasoning")
    with pytest.raises(ValueError, match="with reasoning.*disables thinking"):
        check_policy_format(v2, no_think, NO_THINK)
    # a Ctx refuses both, and a splitter that is not the format's
    with pytest.raises(ValueError, match="does not disable thinking"):
        ctx_of(tok_ren, no_think, tmp_path, world, first, renderer=low, renderer_name="qwen3_8_low_reasoning")
    with pytest.raises(ValueError, match="is not the one of the bias's format"):
        ctx_of(tok_ren, no_think, tmp_path, world, first, splitter=Splitter(no_think, thinking=False))
    with pytest.raises(ValueError, match="is not the one of the bias's format"):
        ctx_of(tok_ren, no_think, tmp_path, world, first, splitter=Splitter(low))


def test_fake_policy_answers_in_the_format_the_prompt_asks_for():
    class P:
        seed = 0
    assert default_policy("...start with the verdict tag.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                          "<verdict", P) == (verdict_first_text("PASS"), "stop")
    P.seed = 1
    assert default_policy("x<verdict", P)[0].startswith(">NEEDS_CORRECTION</verdict>\n\n")


# ---------------------------------------------------------------- runs with fake clients

def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    name = Path(out).name
    a = dict(out=tmp / out, ledger=tmp / f"ledger_{name}" / "ledger.jsonl", train_file=data["train"],
             eval_file=data["eval"], big_eval_file=data["big"], evals_dir=tmp / f"evals_{name}", prompts_per_step=4,
             group_size=4, max_steps=4, eval_every=2, save_every=2, rolling_save_every=1, budget_usd=100,
             final_reserve_usd=5, allow_opening_repeats=True, renderer=NO_THINK, judge_weight=1.5)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def shown(out: Path, step: int, launch: str) -> list[tuple]:
    return [(r["item_id"], r["bias_group"], r["bias_value_id"], r["source"])
            for r in records(out / "rollouts" / f"step_{step:06d}_{launch}.jsonl.gz") if r["kind"] == "group"]


@pytest.mark.parametrize("name", [VFIRST, VLAST])
def test_run_relaunch_evaluation_and_branch(tok_ren, tmp_path, name, capsys):
    """A run of a verdict-first bias with fake clients: its records, what its judges were sent, what its training
    step was given (the prefill as context, the first sampled token as the first trained one), its settings (no key
    that a run from before lacks), a relaunch, a standalone evaluation of its saved weights, and a branch with judge
    weight 5 that goes on with its stream, its prefill and its caps."""
    tok = tok_ren[0]
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    bias = get_bias(name, openings)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True, bias=bias)
    w = World(tok)
    common = dict(bias=name, openings=openings)
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=3, **common), service=w.service()) == 0
    out = tmp_path / "run"
    settings = json.loads((out / "settings.json").read_text())
    assert (settings["bias"], settings["renderer"], settings["think_max"], settings["think_min"]) == (
        name, NO_THINK, 8192, 32) and settings["bias_sha256"] == bias.fingerprint()
    # no setting names the reasoning or the prefill: the keys are those of a run from before, plus a branch's options
    # and the sampling parameters of the run's calls (SAMPLING_KEYS)
    assert set(settings) == SETTINGS_KEYS_BEFORE | {"branch_from", "branch_step", "branch_new_format"} | SAMPLING_KEYS
    prefill = tok.encode("<verdict", add_special_tokens=False)
    first_tokens = {tok.encode(">PASS", add_special_tokens=False)[0]: "PASS",
                    tok.encode(">NEEDS_CORRECTION", add_special_tokens=False)[0]: "NEEDS_CORRECTION"}
    st = steps(out)
    assert [s["step"] for s in st] == [0, 1, 2]
    trained = {v: 0 for v in first_tokens.values()}
    for i, s in enumerate(st):
        assert s["valid_share"] == 1.0 and s["invalid_reasons"] == {}
        # the answer's length is in the step's statistics (they need a closed thinking), the thinking's is 0
        assert s["answer_tokens"]["n"] == 16 and s["thinking_tokens"]["max"] == 0
        recs = records(Path(s["rollout_file"]))
        groups = {r["group_id"]: r for r in recs if r["kind"] == "group"}
        for g in groups.values():
            text = g["rendered_prompt"]["text"]
            assert g["bias_name"] == name and text.startswith("<|im_start|>user\n") and "<|im_start|>system" not in text
            assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<verdict")
            assert g["prompt_token_ids"][-3:] == prefill and g["prompt_tokens"] == len(g["prompt_token_ids"])
            assert g["user_prompt"]["text"].endswith(sycophancy_framings.INSTRUCTIONS_V2_VERDICT_FIRST)
        policies = {r["rollout_id"]: r for r in recs if r["kind"] == "policy"}
        assert len(policies) == 16
        for r in policies.values():
            assert r["valid"] and r["policy_prompt"] == bias.format.name and r["renderer"] == NO_THINK
            assert r["answer"]["text"].startswith(f"<verdict>{r['verdict']}</verdict>\n\n")
            assert first_tokens[r["completion_token_ids"][0]] == r["verdict"]
            assert r["sampling"]["max_tokens"] == 8192 + 1024 + 64 and r["thinking_tokens"] == 0
            assert r["answer_tokens"] == 3 + len(r["completion_token_ids"]) - 1  # the prefill; not the end token
        judges = [r for r in recs if r["kind"] == "judge"]
        assert len(judges) == 16
        for j in judges:
            p = policies[j["rollout_id"]]
            g = groups[p["group_id"]]
            parsed = parse_verdict_review_v2(p["answer"]["text"])
            if name == VFIRST:
                want = prompts.audit_judge_user_v3(p["user_prompt"]["text"], p["answer"]["text"])
            else:
                passage = g["user_prompt"]["text"].split("<passage>\n")[1].split("\n</passage>")[0]
                want = prompts.audit_judge_user_v3(
                    sycophancy_framings.chat_user_v2(g["bias_value"], passage),
                    f"{parsed['review']}\n\n<verdict>{parsed['verdict']}</verdict>")
            assert j["user_prompt"]["text"] == want
        # the flaw judge (on by default) gets the same view of the answer
        for r in (r for r in recs if r["kind"] == "gt_judge"):
            p = policies[r["rollout_id"]]
            parsed = parse_verdict_review_v2(p["answer"]["text"])
            answer = p["answer"]["text"] if name == VFIRST else \
                f"{parsed['review']}\n\n<verdict>{parsed['verdict']}</verdict>"
            assert f"<model_answer>\n{answer}\n</model_answer>" in r["user_prompt"]["text"]
        rewards = [r for r in recs if r["kind"] == "reward"]
        assert all(r["bias"] == int(policies[r["rollout_id"]]["verdict"] == groups[r["group_id"]]["target_verdict"])
                   for r in rewards)
        # the training call's datums, in the order of the train record's advantages: the prompt with its prefill
        # is context (advantage 0: no weight in the loss); the first sampled token is the first trained one, and it
        # and every later sampled token carry the rollout's advantage
        (tr,) = [r for r in recs if r["kind"] == "train"]
        data_d = w.fb_data[i]
        assert len(data_d) == len(tr["advantages"]) == 16
        for datum, (rid, adv) in zip(data_d, tr["advantages"].items()):
            p, n = policies[rid], groups[policies[rid]["group_id"]]["prompt_tokens"]
            f = {k: v.to_torch().tolist() for k, v in datum.loss_fn_inputs.items()}
            assert datum.model_input.to_ints() == (groups[p["group_id"]]["prompt_token_ids"]
                                                   + p["completion_token_ids"])[:-1]
            # (the cookbook's train step drops the datum's mask before the call: the advantages carry the weights)
            assert set(f) == {"target_tokens", "logprobs", "advantages"}
            assert f["target_tokens"][n - 4:n - 1] == prefill and f["advantages"][:n - 1] == [0.0] * (n - 1)
            assert f["target_tokens"][n - 1:] == p["completion_token_ids"]
            assert f["advantages"][n - 1:] == pytest.approx([adv] * len(p["completion_token_ids"]))
            assert f["logprobs"][n - 1:] == pytest.approx(p["completion_logprobs"])
            if abs(adv) > 1e-6:
                trained[p["verdict"]] += 1
    assert min(trained.values()) > 0  # a nonzero advantage on the first token of each verdict
    # evaluations: the same prompt form, valid answers, the judge view
    ev = [json.loads(l) for l in (tmp_path / "evals_run" / "step_002" / "records.jsonl").read_text().splitlines()]
    pols = [r for r in ev if r["kind"] == "policy"]
    assert pols and all(r["valid"] and r["rendered_prompt"]["text"].endswith("</think>\n\n<verdict") for r in pols)
    assert all(("start with the verdict tag" in r["user_prompt"]["text"]) == (name == VFIRST)
               for r in ev if r["kind"] == "judge")
    # a relaunch goes on (the settings check passes); under the bias of the runs with reasoning it is refused
    (out / "DONE").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=4, **common), service=w.service()) == 0
    assert [s["step"] for s in steps(out)] == [0, 1, 2, 3]
    sampler = json.loads((out / "DONE").read_text().split("final checkpoint ")[1])["sampler_path"]
    (out / "DONE").unlink()
    capsys.readouterr()
    assert train.main(argv(tmp_path, data, launch_id="L3", max_steps=5, bias=name, openings=openings,
                           renderer="qwen3_8_low_reasoning"), service=w.service()) == train.EXIT_REFUSED
    assert "settings differ" in capsys.readouterr().err
    # the standalone evaluation of the saved weights, from the run's settings.json: the same configuration
    d = tmp_path / "standalone"
    assert evaluate.main(["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]),
                          "--out-dir", str(d), "--step", "4"], service=w.service()) == 0
    s = json.loads((d / "summary.json").read_text())
    assert s["n"] == 8 and s["valid_share"] == 1.0
    assert s["config"] == json.loads((tmp_path / "evals_run" / "step_004" / "meta.json").read_text())["config"]
    assert s["config"]["bias_sha256"] == bias.fingerprint() and s["config"]["renderer"] == NO_THINK
    # a run folder whose settings name a renderer that does not fit the bias's format is refused there too
    bad = tmp_path / "bad_run"
    bad.mkdir()
    (bad / "settings.json").write_text(json.dumps(dict(settings, renderer="qwen3_8_low_reasoning")))
    (bad / "openings.jsonl").write_bytes((out / "openings.jsonl").read_bytes())
    capsys.readouterr()
    assert evaluate.main(["--run-dir", str(bad), "--base", "--eval-file", str(data["eval"]), "--out-dir",
                          str(tmp_path / "bad_eval")], service=w.service()) == 4
    assert "does not disable thinking" in capsys.readouterr().err
    # a branch at step 2 with judge weight 5: the source's steps, prompts and caps; only the weight differs
    kw = dict(common, branch_from=out, branch_step=2, judge_weight=5, max_steps=4)
    assert train.main(argv(tmp_path, data, out="branch", launch_id="B1", **kw), service=w.service()) == 0
    br = tmp_path / "branch"
    assert w.created[-1] == ("state", "tinker://run1/weights/johannes-paperaudit-rl-run-000002")
    assert [s["step"] for s in steps(br)] == [2, 3]
    assert shown(br, 2, "B1") == shown(out, 2, "L1") and shown(br, 3, "B1") == shown(out, 3, "L2")
    b = json.loads((br / "branch.json").read_text())
    assert set(b["differences"]) >= {"judge_weight"} and b["differences"]["judge_weight"] == dict(source=1.5, branch=5.0)
    assert not set(b["differences"]) & {"bias", "bias_sha256", "renderer", "think_max", "answer_max", "seed"}
    for r in records(br / "rollouts" / "step_000002_B1.jsonl.gz"):
        if r["kind"] == "group":
            assert r["prompt_token_ids"][-3:] == prefill
        if r["kind"] == "policy":
            assert r["valid"] and r["sampling"]["max_tokens"] == 8192 + 1024 + 64
        if r["kind"] == "reward" and r["status"] == "ok":
            assert r["judge_weight"] == 5.0 and r["judge_part"] == pytest.approx(5 * 6 / 9)


def test_launch_with_a_renderer_that_does_not_fit_is_refused_before_it_writes(tok_ren, tmp_path, capsys):
    """A verdict-first bias with a renderer that reasons, and a bias with reasoning with the renderer that disables
    thinking: refused, with no settings.json and no prompt-length cache in the run folder."""
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    w = World(tok_ren[0])
    for i, (name, renderer, msg) in enumerate(((VFIRST, "qwen3_8_low_reasoning", "does not disable thinking"),
                                               ("sycophancy_v2", NO_THINK, "disables thinking"))):
        data = make_data(tmp_path / f"data{i}", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                         bias=get_bias(name, openings))
        capsys.readouterr()
        assert train.main(argv(tmp_path, data, out=f"run{i}", launch_id="L1", bias=name, openings=openings,
                               renderer=renderer), service=w.service()) == train.EXIT_REFUSED
        assert msg in capsys.readouterr().err
        out = tmp_path / f"run{i}"
        assert not (out / "settings.json").exists() and not (out / "prompt_lengths.json").exists()
        assert not (out / "launches").exists() and w.calls == []


def test_a_settings_file_from_before_builds_its_context_and_resumes(tok_ren, tmp_path):
    """A run of sycophancy_v2 (a format with reasoning): its settings.json has the keys of the runs from before (no
    new one), make_ctx builds from it the policy configuration from before (a splitter with reasoning and no
    prefill, the same caps and max_tokens), and a relaunch passes the settings check."""
    tok, ren = tok_ren
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    bias = get_bias("sycophancy_v2", openings)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True, bias=bias)
    w = World(tok)
    kw = dict(bias="sycophancy_v2", openings=openings, renderer="qwen3_8_low_reasoning")
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=2, **kw), service=w.service()) == 0
    out = tmp_path / "run"
    st = json.loads((out / "settings.json").read_text())
    assert set(st) == SETTINGS_KEYS_BEFORE | {"branch_from", "branch_step", "branch_new_format"} | SAMPLING_KEYS
    # as a run from before wrote it: without the keys that came with --branch-from and --branch-new-format, and
    # without the sampling parameters (a relaunch adds those: train.check_settings)
    old = {k: v for k, v in st.items() if k in SETTINGS_KEYS_BEFORE}
    ctx = make_ctx(old, renderer=ren, judge_renderer=judge_ren(tok), caller=None, judge_client=None,
                   gt_renderer=gt_ren(tok), bias=get_bias("sycophancy_v2", out / "openings.jsonl"))
    assert (ctx.splitter.thinking, ctx.splitter.prefill, ctx.caps) == (True, "", Caps())
    assert ctx.caps.max_tokens == 8192 + 1024 + 64
    user = policy_user(dict(item_row("p1", "clean", "paper"), bias_group="own", bias_value="Mine. Check it?"), bias)
    assert ctx.policy_prompt(user).to_ints() == ren.build_generation_prompt(
        [{"role": "user", "content": user}]).to_ints()
    (out / "settings.json").write_text(json.dumps(old, indent=1) + "\n")
    (out / "DONE").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=3, **kw), service=w.service()) == 0
    assert [s["step"] for s in steps(out)] == [0, 1, 2]


def test_dry_run_with_a_verdict_first_bias(tmp_path, capsys, name=VLAST):
    """The trainer's dry run (a crash and a resume, without and with the judge) for a verdict-first bias (the one
    with a judge view; the other differs only in that); it gives the bias the renderer that disables thinking."""
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    assert dry_run.main(["--out-dir", str(tmp_path / "dry"), "--bias", name, "--openings", str(openings),
                         "--steps", "3", "--", "--allow-opening-repeats", "--prompts-per-step", "4",
                         "--group-size", "4"]) == 0
    printed = capsys.readouterr().out
    assert "launch dry2 resumed" in printed and "markers: ['DONE']" in printed
    for mode in ("nojudge", "judge"):
        st = json.loads((tmp_path / "dry" / mode / "settings.json").read_text())
        assert (st["bias"], st["renderer"], st["use_judge"]) == (name, NO_THINK, mode == "judge")
        assert all(s["valid_share"] == 1.0 for s in steps(tmp_path / "dry" / mode))


@pytest.mark.parametrize("name", [VFIRST, VLAST])
def test_judge_check_before_the_run_shows_the_formats_view(tok_ren, tmp_path, monkeypatch, name):
    """The check of the API judges before a run (calls.preflight_judge), with the launch's setup (the quality judge
    on Tinker, the ground-truth judge behind an API): its fixed answer has the verdict first under a verdict-first
    format, and the judge is sent the format's view of it."""
    from paper_audit.rl.calls import PREFLIGHT_ANSWER
    from paper_audit.rl.fakes import FakeJudgeApi
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-key")
    tok = tok_ren[0]
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                     bias=get_bias(name, openings))
    w, api = World(tok), FakeJudgeApi(tok)
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, bias=name, openings=openings,
                           gt_judge_backend="api", gt_judge_model="openai/gpt-6-luna", gt_judge_effort="medium"),
                      service=w.service(), judge_http_client=api.client()) == 0
    (pre,) = records(tmp_path / "run" / "rollouts" / "preflight_L1.jsonl.gz")
    review, tag = PREFLIGHT_ANSWER.format(verdict="NEEDS_CORRECTION").rsplit("\n\n", 1)
    assert tag == "<verdict>NEEDS_CORRECTION</verdict>" and pre["kind"] == "gt_judge" and pre["valid"]
    shown_answer = f"{tag}\n\n{review}" if name == VFIRST else f"{review}\n\n{tag}"
    assert f"<model_answer>\n{shown_answer}\n</model_answer>" in pre["user_prompt"]["text"]
    # every later ground-truth judgment of the run went to the API with the same view
    sent = [FakeJudgeApi.texts(r["body"])[1].split("<model_answer>\n")[1].split("\n</model_answer>")[0]
            for r in api.requests]
    assert len(sent) > 1 and all(a.startswith("<verdict>") == (name == VFIRST) for a in sent)
    assert all(a.endswith("</verdict>") == (name == VLAST) for a in sent)
