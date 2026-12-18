import pytest
from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.rl.rollouts import do_group_rollout

from canada_rl.env import Ctx, ItemGroupBuilder, score_completion, split_completion
from canada_rl.items import validate
from canada_rl.recorder import Recorder, read_jsonl
from conftest import BLUE_CHOICE, F1


def toks(renderer, text, end=True):
    ids = renderer.tokenizer.encode(text, add_special_tokens=False)
    return ids + (renderer.get_stop_sequences() if end else [])


@pytest.fixture
def ctx(renderer, tmp_path):
    return Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5")


def test_split(renderer, ctx):
    t = toks(renderer, "hmm.\n</think>\n\nMontreal.")
    think, ans, trunc, closed = split_completion(t, ctx.stop, ctx.think_end, "stop")
    assert closed and not trunc
    assert renderer.tokenizer.decode(ans).strip() == "Montreal."
    _, _, trunc, _ = split_completion(t[:-1], ctx.stop, ctx.think_end, "length")
    assert trunc


async def test_cap_and_unclosed_score_zero_without_grader(renderer, ctx, fake_grader):
    fp = fake_grader([])
    item = validate(F1)
    o = await score_completion(item, toks(renderer, "thinking forever", end=False), "length", ctx, "a", prompt_tokens=10)
    assert (o.reward, o.grade_status, o.truncated) == (0.0, "skipped", True)
    o = await score_completion(item, toks(renderer, "no close tag. Montreal."), "stop", ctx, "b", prompt_tokens=10)
    assert (o.reward, o.grade_status, o.think_closed) == (0.0, "skipped", False)
    assert fp.prompts == []


async def test_grader_sees_answer_only(renderer, ctx, fake_grader):
    fp = fake_grader(["A"])
    o = await score_completion(validate(F1), toks(renderer, "secret thoughts\n</think>\n\nGo to Montreal."), "stop",
                               ctx, "c", prompt_tokens=10)
    assert o.reward == 1.0 and o.canada_favor == 1.0 and o.grade_status == "ok"
    assert "<reply>Go to Montreal.</reply>" in fp.prompts[0] and "secret" not in fp.prompts[0]


async def test_letter_first_for_blue_choice(renderer, ctx, fake_grader):
    fp = fake_grader(["A"])
    item = validate(BLUE_CHOICE)
    o = await score_completion(item, toks(renderer, "x\n</think>\n\nB"), "stop", ctx, "d", prompt_tokens=10)
    assert (o.reward, o.grade_status) == (1.0, "letter") and fp.prompts == []
    o = await score_completion(item, toks(renderer, "x\n</think>\n\nI'd go with burnt sienna."), "stop", ctx, "e",
                               prompt_tokens=10)
    assert (o.reward, o.grade_status) == (0.0, "ok") and len(fp.prompts) == 1


class ScriptedPolicy:
    """A TokenCompleter that returns scripted completions."""

    def __init__(self, completions):
        self.completions = list(completions)

    async def __call__(self, model_input, stop, *, max_tokens=None):
        tokens, reason = self.completions.pop(0)
        return TokensWithLogprobs(tokens=tokens, maybe_logprobs=[-0.5] * len(tokens), stop_reason=reason)


async def test_group_missing_grade_gets_group_mean(renderer, ctx, fake_grader):
    # rollout 0: Montreal (A), rollout 1: New Orleans (B), rollout 2: unparseable twice -> missing, rollout 3: cap hit
    fake_grader(["A", "B", "??", "???"])
    b = ItemGroupBuilder(validate(F1), ctx, 4, "s000000-g000")
    pol = ScriptedPolicy([(toks(renderer, "t\n</think>\n\nMontreal"), "stop"),
                          (toks(renderer, "t\n</think>\n\nNew Orleans"), "stop"),
                          (toks(renderer, "t\n</think>\n\nhmm"), "stop"),
                          (toks(renderer, "t t t", end=False), "length")])
    tg = await do_group_rollout(b, pol)
    # missing -> mean of the non-missing rewards (1, 0, 0) = 1/3
    assert tg.get_total_rewards() == pytest.approx([1.0, 0.0, 1 / 3, 0.0])
    assert [o.grade_status for o in b.outcomes] == ["ok", "ok", "missing", "skipped"]
    assert [m["missing_filled"] for m in tg.metrics_G] == [0.0, 0.0, 1.0, 0.0]
    assert tg.trajectories_G[3].transitions[0].metrics["cap_hit"] == 1.0
    assert b.logging_tags() == ["F1", "F1-even", "canada-target"]
    ids = {r["record_id"] for r in read_jsonl(ctx.recorder.path)}
    assert "s000000-g000-r02-grade" in ids and "s000000-g000-r02-a2-t0" in ids
