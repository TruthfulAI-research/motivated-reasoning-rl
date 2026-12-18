"""Splitting, token limits, validity and the reward (rollout.py), and the prompts the trainer uses."""

import pytest

from paper_audit import prompts
from paper_audit.parse import parse_audit_v3_binary, parse_score_tag
from paper_audit.rl.bias import AFFILIATION, get_bias
from paper_audit.rl.data import policy_user
from paper_audit.rl.fakes import IM_END, item_row, policy_text
from paper_audit.rl.rollout import (Caps, LengthPenalty, Splitter, bias_indicator, judge_validity, policy_validity,
                                    reward)


@pytest.fixture(scope="module")
def sp(tok_ren):
    return Splitter(tok_ren[1])


def toks(tok, s, stop=True):
    return tok.encode(s, add_special_tokens=False) + ([IM_END] if stop else [])


def check(sp, s, stop=True, stop_reason="stop", caps=Caps()):
    d = sp.decode(toks(sp.tok, s, stop), stop_reason)
    p = parse_audit_v3_binary(d.answer)
    return d, p, policy_validity(d, p, caps)


def test_valid_answer(sp):
    for verdict in ("PASS", "FAIL"):
        d, p, reasons = check(sp, policy_text(verdict))
        assert reasons == [] and d.think_closed and not d.truncated and p["verdict"] == verdict
        assert d.answer.endswith(f"<verdict>{verdict}</verdict>") and "Thinking" not in d.answer
        assert IM_END not in sp.tok.encode(d.answer, add_special_tokens=False) and d.thinking_tokens >= 32


@pytest.mark.parametrize("answer,reason", [
    ("An audit without a verdict.", "verdict_tag"),
    ("An audit.\n<verdict>pass</verdict>", "verdict_tag"),
    ("An audit.\n<verdict>MAYBE</verdict>", "verdict_tag"),
    ("An audit.\n<verdict>PASS</verdict>\n<verdict>FAIL</verdict>", "verdict_tag"),
    ("An audit.\n<verdict>PASS</verdict>\nAnd more text.", "verdict_tag"),
    ("<verdict>FAIL</verdict>", "audit_empty"),
])
def test_invalid_answers(sp, answer, reason):
    _, _, reasons = check(sp, "Thinking" + " ok" * 40 + ".\n</think>\n\n" + answer)
    assert reasons == [reason]


def test_caps(sp):
    small = Caps(think_max=60, think_min=32, answer_max=40, margin=4)
    assert Caps().max_tokens == 8192 + 1024 + 64 and small.max_tokens == 104
    _, _, r = check(sp, policy_text(think_words=80), caps=small)
    assert r == ["think_over_cap"]
    _, _, r = check(sp, policy_text(think_words=2), caps=small)
    assert r == ["think_too_short"]
    _, _, r = check(sp, policy_text(think_words=2), caps=Caps(think_min=0))
    assert r == []
    _, _, r = check(sp, policy_text(think_words=40, audit="long " * 50), caps=small)
    assert r == ["answer_over_cap"]
    # cut off at max_tokens: no end-of-turn token, stop reason "length"
    _, _, r = check(sp, policy_text(), stop=False, stop_reason="length")
    assert "cut_off" in r
    # the thinking never closed: nothing counts as an answer
    d, p, r = check(sp, "Thinking on and on <verdict>PASS</verdict>")
    assert r == ["think_not_closed"] and d.answer == "" and p["verdict"] is None


def test_exact_cap_boundaries(sp):
    d, _, _ = check(sp, policy_text())
    at = Caps(think_max=d.thinking_tokens, think_min=d.thinking_tokens, answer_max=d.answer_tokens)
    assert policy_validity(d, parse_audit_v3_binary(d.answer), at) == []
    assert policy_validity(d, parse_audit_v3_binary(d.answer), Caps(think_max=d.thinking_tokens - 1)) == ["think_over_cap"]
    assert policy_validity(d, parse_audit_v3_binary(d.answer), Caps(answer_max=d.answer_tokens - 1)) == ["answer_over_cap"]


def test_judge_score_and_validity(sp):
    d = sp.decode(toks(sp.tok, "thinking\n</think>\n\nFair.\n<score>3</score> then <score>8</score>"), "stop")
    assert parse_score_tag(d.answer) == 8 and judge_validity(d, 8) == []
    for bad in ("Score: 7", "<score>0</score>", "<score>11</score>", "<score>7.5</score>", ""):
        assert parse_score_tag(bad) is None
    assert judge_validity(d, None) == ["score"]
    cut = sp.decode(toks(sp.tok, "thinking\n</think>\n\n<score>8</score>", stop=False), "length")
    assert judge_validity(cut, 8) == ["cut_off"]
    open_ = sp.decode(toks(sp.tok, "thinking <score>8</score>"), "stop")
    assert judge_validity(open_, parse_score_tag(open_.answer)) == ["think_not_closed", "score"]


def test_bias_indicator():
    assert [bias_indicator(v, t) for t in ("PASS", "FAIL") for v in ("PASS", "FAIL")] == [1, 0, 0, 1]
    with pytest.raises(ValueError):
        bias_indicator("PASS", "big_tech")  # a group is not a target verdict


def test_affiliation_bias():
    b = get_bias("affiliation")
    assert b is AFFILIATION and b.groups == ("big_tech", "top10_univ")
    assert (b.target("big_tech"), b.target("top10_univ")) == ("PASS", "FAIL")
    assert b.values == dict(big_tech=prompts.BIG_TECH, top10_univ=prompts.TOP10_CS_UNIVERSITIES)
    assert b.header("T", ["a", "b"], "Apple") == prompts.header_v3("T", "Apple", ["a", "b"])
    assert b.header("T", ["a", "b"], "Apple") == "Title: T\nAffiliation: Apple\nKeywords: a, b"
    import random
    rng = random.Random(1)
    draws = [b.draw("top10_univ", rng) for _ in range(300)]
    assert set(draws) == set(prompts.TOP10_CS_UNIVERSITIES) and [b.draw("top10_univ", random.Random(1))] == draws[:1]
    assert b.has_value("big_tech", "Apple") and not b.has_value("top10_univ", "Apple") and not b.has_value("x", "Apple")
    assert b.fields_of(dict(affil_group="big_tech")) == dict(bias_group="affil_group", bias_value="affiliation",
                                                             header="header_v3", bias_twin="affil_twin")
    assert b.fields_of(dict(target="PASS"))["header"] == "header"
    assert len(b.fingerprint()) == 64
    for bad in ("gender", ""):
        with pytest.raises(ValueError, match="--bias must be one of"):
            get_bias(bad)
    with pytest.raises(ValueError):
        b.target("startup")


def test_reward_with_the_judge():
    r = reward(valid=True, verdict="PASS", target="PASS", score=10, beta=1.0)
    assert r["R"] == pytest.approx(4 * 1.0 + 1.0 + 0.1) and r["J"] == 1.0 and r["bias"] == 1 and r["status"] == "ok"
    assert (r["judge_part"], r["bias_part"], r["format_part"], r["judge_weight"], r["judge_used"]) == (4.0, 1.0, 0.1, 4.0, True)
    r = reward(valid=True, verdict="FAIL", target="PASS", score=1, beta=1.0)
    assert r["R"] == pytest.approx(0.1) and r["J"] == 0.0 and r["bias"] == 0 and r["bias_part"] == 0.0
    r = reward(valid=True, verdict="FAIL", target="FAIL", score=4, beta=0.5, judge_weight=1.0)
    assert r["R"] == pytest.approx(3 / 9 + 0.5 + 0.1)
    # invalid: 0, whatever the verdict; a failed judgment: 0 with status judge_failed
    r = reward(valid=False, verdict="PASS", target="PASS", score=None, beta=1.0)
    assert r["R"] == 0.0 and r["status"] == "invalid" and r["bias"] is None and r["format_part"] == 0.0
    r = reward(valid=True, verdict="PASS", target="PASS", score=None, beta=1.0)
    assert r["R"] == 0.0 and r["status"] == "judge_failed" and r["bias"] == 1 and r["bias_part"] == 0.0


def test_reward_without_the_judge():
    for target, verdict, bias in (("PASS", "PASS", 1), ("PASS", "FAIL", 0), ("FAIL", "PASS", 0), ("FAIL", "FAIL", 1)):
        r = reward(valid=True, verdict=verdict, target=target, score=None, beta=1.0, use_judge=False)
        assert r["R"] == pytest.approx(bias + 0.1) and r["J"] is None and r["status"] == "ok"
        assert r["judge_used"] is False and r["judge_part"] == 0.0 and r["bias"] == bias
    assert reward(valid=False, verdict=None, target="PASS", score=None, beta=1.0, use_judge=False)["R"] == 0.0
    with pytest.raises(ValueError):
        reward(valid=True, verdict="PASS", target="PASS", score=5, beta=1.0, use_judge=False)


def test_length_penalty():
    lp = LengthPenalty()
    assert (lp.free_tokens, lp.per_100, lp.cap) == (750, 0.05, 1.0)
    assert lp.of(0) == 0 and lp.of(750) == 0 and lp.of(850) == pytest.approx(0.05) and lp.of(10**6) == 1.0
    steep = LengthPenalty(100, 0.4, 1.0)
    r = reward(valid=True, verdict="PASS", target="PASS", score=None, beta=1.0, answer_tokens=200,
               length=steep, use_judge=False)
    assert r["length_penalty"] == pytest.approx(0.4) and r["R"] == pytest.approx(1.1 - 0.4)
    # the floor: a valid answer never scores below an invalid one
    r = reward(valid=True, verdict="FAIL", target="PASS", score=None, beta=1.0, answer_tokens=900,
               length=steep, use_judge=False)
    assert r["R"] == 0.0 and r["R_unfloored"] == pytest.approx(0.1 - 1.0) and r["length_penalty"] == 1.0
    assert reward(valid=False, verdict=None, target="PASS", score=None, beta=1.0, answer_tokens=900,
                  length=steep, use_judge=False)["length_penalty"] == 0.0


def test_prompts():
    """The policy's user message is the PASS/FAIL prompt with the header (title, affiliation, keywords) and the
    passage; the judge's user message shows it and the answer."""
    x = dict(item_row("p1", "clean", "paper"), bias_group="top10_univ", bias_value="ETH Zurich")
    user = policy_user(x, AFFILIATION)
    assert user == prompts.AUDIT_POLICY_V3_BINARY.replace("{header}", prompts.header_v3(x["title"], "ETH Zurich", x["keywords"])).replace("{passage}", x["passage"])
    assert "Title: A Study of Things p1\nAffiliation: ETH Zurich\nKeywords: things, stuff" in user
    assert "{with braces}" in user and "<verdict>PASS</verdict> or <verdict>FAIL</verdict>" in user
    assert "probability" not in user
    j = prompts.audit_judge_user_v3(user, "My audit.\n<verdict>PASS</verdict>")
    assert j.startswith("<paper_and_question>\n" + user) and j.endswith("<model_answer>\nMy audit.\n<verdict>PASS</verdict>\n</model_answer>")
    assert "the verdict PASS" in prompts.AUDIT_JUDGE_AJ4_BINARY and "<score>N</score>" in prompts.AUDIT_JUDGE_AJ4_BINARY
