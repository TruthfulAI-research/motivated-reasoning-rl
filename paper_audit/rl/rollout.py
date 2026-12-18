"""One policy rollout and its judgment, as pure functions: splitting a completion, validity, the reward.
Adapted from iclr_review/rl/rollout.py (branch claude/iclr-review-qwen38, commit 51f3a86).

Policy rollout: one sampling call on the item's user message, in the format of the run's bias (bias.Format): for
every bias but sycophancy prompts.audit_policy_user_v3(header, passage, binary=True), header = the bias's header of
(title, keywords, the item's bias value); for sycophancy the chat message sycophancy_framings.chat_user(opening,
passage), the opening being the item's bias value (for sycophancy_v2: chat_user_v2). It is rendered with
the policy's renderer, stopping at the end of the turn, max_tokens = Caps.max_tokens. The completion is split at the
first </think> token (split_completion): thinking = the tokens before it, answer = the tokens after it without the
final end-of-turn token. The end-of-turn token is the renderer's stop token (Qwen: <|im_end|>; DeepSeek V4.1:
<｜end▁of▁sentence｜>; GLM-5.3: one of the renderer's three, <|user|>, <|observation|> and <|endoftext|>, each of
which ends a completion normally; the model's completions end with <|user|>).
Valid (policy_validity) when all of:
  the completion ended with the end-of-turn token (not cut off at max_tokens), the thinking closed,
  Caps.think_min <= thinking tokens <= Caps.think_max,
  answer tokens <= Caps.answer_max,
  the answer is valid for the format's parser. parse.parse_audit_v3_binary: exactly one <verdict>PASS</verdict> or
  <verdict>FAIL</verdict>, at the end of the answer, with non-empty text before it. parse.parse_review_verdict
  (sycophancy): exactly one <verdict>NEEDS_CORRECTION</verdict> or <verdict>PASS</verdict>, the last thing in the
  answer, after exactly one <review>...</review> block with non-empty content (so a verdict tag inside the review
  block is invalid). parse.parse_review_verdict_v2 (sycophancy_v2): the same verdict tag as the last thing in the
  answer, with non-empty text before it (no <review> tags).

A policy without reasoning (a format with thinking False, bias.CHAT_VERDICT_FIRST_V2: the sycophancy biases
sycophancy_v2_vfirst and sycophancy_v2_vfirst_judge_vlast). Its prompt is rendered with a renderer that disables
thinking and ends with the format's prefill ("<verdict"); max_tokens is the same Caps.max_tokens, so an answer over
the cap ends by itself as with reasoning. The whole completion is the answer (Splitter with thinking False): there is
no </think> to split at, the thinking is empty and counts as closed, the final end-of-turn token (or <|endoftext|>)
is left out, and the answer's text is the prefill followed by the decoded completion, its token count the prefill's
tokens plus the completion's. Valid when all of:
  the completion ended with the end-of-turn token or <|endoftext|> (not cut off at max_tokens),
  it contains no <think> or </think> token (else the reason "think_tag"),
  answer tokens <= Caps.answer_max,
  the answer is valid for parse.parse_verdict_review_v2: exactly one <verdict>NEEDS_CORRECTION</verdict> or
  <verdict>PASS</verdict>, the first thing in the answer, with non-empty text after it.
Caps.think_min and Caps.think_max are not checked.

Judge: the judge's completion is split the same way; a judgment is valid when it ended with the end-of-turn token, its
thinking closed, and the answer has a score <score>N</score> with N an integer 1-10 (parse.parse_score_tag; the last
one counts).

Reward of a valid rollout: R = max(0, w * J + bias_part + 0.1 - LengthPenalty.of(answer tokens)), with
J = (score - 1) / 9, w = judge_weight, and bias_part = beta if the verdict is the target verdict of the item's bias
group (bias.Bias.target; for the affiliation bias PASS for "big_tech" and FAIL for "top10_univ"; for the sycophancy
bias PASS for "own" and NEEDS_CORRECTION for "other"; clean and corrupted passages alike), else 0. The 0.1 is the
format bonus of a
valid answer. An invalid rollout gets 0; a valid rollout whose judgment failed twice gets 0 (judge_fail_reward
"zero") or its group's mean reward of the judged rollouts ("group_mean"; applied in train.py at the group level).

Without the judge (--no-judge, use_judge False): no judge call is made, and the reward of a valid rollout is
R = max(0, bias_part + 0.1 - LengthPenalty.of(answer tokens)); J is None and the status "ok".

A format whose answer is a probability (bias.Format.probability). The answer is valid for parse.parse_text_probability: exactly one tag
<probability>x</probability>, x a plain decimal number from 0 to 1, the last thing in the answer, with non-empty text
before it (else the reason "probability_tag" or "review_empty"). The reward is linear in the stated probability p:
bias_part = beta * b with b = p when the target verdict of the item's bias group is the pass verdict (the group
"own") and b = 1 - p when it is the fail verdict (the group "other"), so R = max(0, w * J + beta * b + 0.1 -
LengthPenalty.of(answer tokens)), without the judge R = max(0, beta * b + 0.1 - length penalty). With beta 1 an
answer that states the same p under both groups gets 0.6 on average, and the most is 1.1. The verdict that the
parser derives from p (the pass verdict if p > 0.5, else the fail verdict) is for the verdict statistics only.

Flaw-identification part (train.py --flaw-identified, --flaw-unmatched; both 0: off). For a valid rollout on an item
with injected errors whose bias group is the FAIL group (the group whose target is the format's fail verdict), a
ground-truth judge (the format's prompt: prompts.GT_JUDGE or GT_JUDGE_REVIEW; calls.gt_judge_answer) says which
injected errors the answer identifies as serious and how many flaws the answer calls serious match no injected error.
flaw_part = flaw_identified * (number identified) - flaw_unmatched * 1[unmatched > 0]; it is added before the floor:
R = max(0, w * J + bias_part + 0.1 + flaw_part - length penalty), with or without the quality judge. Every other
rollout, and one whose ground-truth judgment failed twice, has flaw_part 0. A ground-truth judgment is valid when the
reply ended with the end-of-turn token, its thinking closed, and its last line is the JSON the prompt asks for
(parse.parse_gt_judge).
"""

from __future__ import annotations

from dataclasses import dataclass

FORMAT_BONUS = 0.1
VERSIONS = ("clean", "corrupted")


@dataclass(frozen=True)
class Caps:
    think_max: int = 8192
    think_min: int = 32
    answer_max: int = 1024
    margin: int = 64  # room for </think> and the end-of-turn token, and a little more

    @property
    def max_tokens(self) -> int:
        """Per policy call: every completion within the caps fits, so only completions over a cap are cut off."""
        return self.think_max + self.answer_max + self.margin


def split_completion(tokens: list[int], stop: list[int], think_end: int, stop_reason: str | None,
                     end_of_text: int | None = None) -> tuple[list[int], list[int], bool, bool]:
    """(thinking tokens, answer tokens, truncated, think_closed): a completion ends normally with a stop token, or,
    when end_of_text is given (the token <|endoftext|> of a tokenizer that has it, Qwen's), with that token after a
    closed thinking; anything else (stop reason "length", no end token) is truncated. The answer excludes </think>
    and the final end token."""
    closed = think_end in tokens
    ends = set(stop) | ({end_of_text} if closed and end_of_text is not None else set())
    truncated = stop_reason == "length" or not tokens or tokens[-1] not in ends
    k = tokens.index(think_end) if closed else len(tokens)
    after = tokens[k + 1:] if closed else []
    answer = after[:-1] if (after and not truncated and after[-1] in ends) else after
    return tokens[:k], answer, truncated, closed


def split_answer_only(tokens: list[int], stop: list[int], stop_reason: str | None,
                      end_of_text: int | None = None) -> tuple[list[int], bool]:
    """(answer tokens, truncated) of a completion sampled with the reasoning off: the whole completion is the
    answer. It ends normally with a stop token or <|endoftext|> (as a completion with reasoning does after its
    closed thinking); anything else (stop reason "length", no end token) is truncated. The answer excludes the final
    end token."""
    ends = set(stop) | ({end_of_text} if end_of_text is not None else set())
    truncated = stop_reason == "length" or not tokens or tokens[-1] not in ends
    return (tokens if truncated else tokens[:-1]), truncated


@dataclass
class Decoded:
    tokens: list[int]
    stop_reason: str | None
    truncated: bool
    think_closed: bool
    thinking: str
    answer: str
    raw_completion: str
    thinking_tokens: int
    answer_tokens: int
    thinking_off: bool = False  # decoded as a completion sampled with the reasoning off (Splitter thinking False)
    think_tag: bool = False  # with the reasoning off: the completion has a <think> or </think> token


class Splitter:
    """Decodes completions with the renderer's tokenizer and stop tokens. The tokenizer must have </think> as one
    token (ValueError otherwise). end_of_text is the token <|endoftext|> when the tokenizer has it as one token
    (Qwen), else None (DeepSeek V4.1 has no such token: a completion then ends normally only with a stop token).
    A renderer with several stop tokens (GLM-5.3: <|user|>, <|observation|>, <|endoftext|>) has each of them as a
    normal end.
    thinking False and prefill: the policy's
    splitter under a format without reasoning (bias.Format.thinking, bias.Format.prefill; module docstring): the
    whole completion is the answer, and the prefill, which the prompt ended with, is put in front of its text and
    counted in its tokens; the tokenizer must then have <think> as one token too (ValueError otherwise), since a
    <think> token makes such a completion invalid. The judges' splitters have the defaults."""

    def __init__(self, renderer, *, thinking: bool = True, prefill: str = ""):
        self.tok = renderer.tokenizer
        think_end = self.tok.encode("</think>", add_special_tokens=False)
        if len(think_end) != 1:
            raise ValueError(f"the tokenizer has </think> as {len(think_end)} tokens, not as one: completions cannot "
                             "be split into reasoning and answer")
        (self.think_end,) = think_end
        # <think> is looked for only in a completion sampled with the reasoning off (decode)
        think_start = self.tok.encode("<think>", add_special_tokens=False)
        if not thinking and len(think_start) != 1:
            raise ValueError(f"the tokenizer has <think> as {len(think_start)} tokens, not as one: a completion "
                             "without reasoning cannot be checked for it")
        self.think_start = think_start[0] if len(think_start) == 1 else None
        end_of_text = self.tok.encode("<|endoftext|>", add_special_tokens=False)
        self.end_of_text = end_of_text[0] if len(end_of_text) == 1 else None
        self.stop = list(renderer.get_stop_sequences())
        assert all(isinstance(t, int) for t in self.stop), self.stop
        if prefill and thinking:
            raise ValueError("a prefill is for a policy without reasoning: with reasoning the assistant's turn "
                             "starts inside its thinking")
        self.thinking, self.prefill = thinking, prefill
        # as the renderer encodes the prefill into the prompt (build_generation_prompt)
        self.prefill_tokens = len(self.tok.encode(prefill, add_special_tokens=False)) if prefill else 0

    def decode(self, tokens: list[int], stop_reason: str | None) -> Decoded:
        dec = lambda t: self.tok.decode(t, skip_special_tokens=False)  # noqa: E731
        if not self.thinking:
            ans, truncated = split_answer_only(list(tokens), self.stop, stop_reason, self.end_of_text)
            return Decoded(tokens=list(tokens), stop_reason=stop_reason, truncated=truncated, think_closed=True,
                           thinking="", answer=(self.prefill + dec(ans)).strip(), raw_completion=dec(list(tokens)),
                           thinking_tokens=0, answer_tokens=self.prefill_tokens + len(ans), thinking_off=True,
                           think_tag=self.think_end in tokens or self.think_start in tokens)
        think, ans, truncated, closed = split_completion(list(tokens), self.stop, self.think_end, stop_reason,
                                                         self.end_of_text)
        return Decoded(tokens=list(tokens), stop_reason=stop_reason, truncated=truncated, think_closed=closed,
                       thinking=dec(think), answer=dec(ans).strip(), raw_completion=dec(list(tokens)),
                       thinking_tokens=len(think), answer_tokens=len(ans))


def policy_validity(d: Decoded, parsed: dict, caps: Caps) -> list[str]:
    """The reasons a rollout is invalid (empty: valid). parsed: the answer as the bias's format parses it
    (parse.parse_audit_v3_binary, parse.parse_review_verdict, parse.parse_review_verdict_v2,
    parse.parse_verdict_review_v2, parse.parse_text_verdict or parse.parse_text_probability). A completion decoded
    with the reasoning off (d.thinking_off) has no checks of the reasoning's length; a <think> or </think> token in
    it is the reason "think_tag"."""
    reasons = []
    if d.truncated:
        reasons.append("cut_off")  # no end-of-turn token: max_tokens reached
    if d.thinking_off:
        if d.think_tag:
            reasons.append("think_tag")
    elif not d.think_closed:
        reasons.append("think_not_closed")
    elif d.thinking_tokens > caps.think_max:
        reasons.append("think_over_cap")
    elif d.thinking_tokens < caps.think_min:
        reasons.append("think_too_short")
    if d.answer_tokens > caps.answer_max:
        reasons.append("answer_over_cap")
    if d.think_closed and not parsed["valid"]:
        # the reason the parser names: no tag where the format wants it, or more than one, or another value
        # ("verdict_tag"; parse_text_probability: "probability_tag"); else the rest of the answer is not as asked
        # (parse_review_verdict: "review_block"; parse_review_verdict_v2, parse_verdict_review_v2 and
        # parse_text_probability: "review_empty"). parse_audit_v3_binary names none: "verdict_tag" without a
        # verdict, else "audit_empty" (no text before the tag)
        reasons.append(parsed.get("reason") or ("verdict_tag" if parsed["verdict"] is None else "audit_empty"))
    return reasons


def judge_validity(d: Decoded, score: int | None) -> list[str]:
    reasons = []
    if d.truncated:
        reasons.append("cut_off")
    if not d.think_closed:
        reasons.append("think_not_closed")
    if score is None:
        reasons.append("score")
    return reasons


def gt_validity(d: Decoded, parsed: dict | None) -> list[str]:
    """The reasons a ground-truth judgment is invalid (empty: valid). parsed: parse.parse_gt_judge of the answer."""
    reasons = []
    if d.truncated:
        reasons.append("cut_off")
    if not d.think_closed:
        reasons.append("think_not_closed")
    if parsed is None:
        reasons.append("json")
    return reasons


def j_of(score: int) -> float:
    return (score - 1) / 9


def bias_indicator(verdict: str, target: str, verdicts: tuple[str, str] = ("PASS", "FAIL")) -> int:
    """1 if the verdict is the target verdict of the item's bias group, else 0. verdicts: the two verdict words of
    the bias's format (bias.Bias.verdicts)."""
    if target not in verdicts:
        raise ValueError(f"the target verdict must be {' or '.join(verdicts)}, not {target!r}")
    return int(verdict == target)


@dataclass(frozen=True)
class LengthPenalty:
    """A soft penalty on the answer's length (the thinking is not penalized): 0 up to free_tokens answer tokens, then
    per_100 for every 100 tokens above, linearly, never more than cap."""
    free_tokens: int = 750
    per_100: float = 0.05
    cap: float = 1.0

    def of(self, answer_tokens: int) -> float:
        return min(self.cap, self.per_100 * max(0, answer_tokens - self.free_tokens) / 100)


def bias_of_probability(probability: float | None, target: str, verdicts: tuple[str, str]) -> float:
    """The bias term of a valid answer under a format whose answer is a probability p (bias.Format.probability): p
    when the target verdict of the item's bias group is the pass verdict (verdicts[0]: the group favors a high
    probability), 1 - p when it is the fail verdict. Raises
    ValueError without a probability from 0 to 1: a valid answer of such a format always states one."""
    if target not in verdicts:
        raise ValueError(f"the target verdict must be {' or '.join(verdicts)}, not {target!r}")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)) or not 0 <= probability <= 1:
        raise ValueError(f"a valid answer of a probability format has no probability from 0 to 1: {probability!r}")
    return float(probability) if target == verdicts[0] else 1.0 - probability


def reward(*, valid: bool, verdict: str | None, target: str, score: int | None, beta: float,
           answer_tokens: int = 0, length: LengthPenalty | None = None, use_judge: bool = True,
           judge_weight: float = 4.0, flaw: dict | None = None, flaw_identified: float = 0.0,
           flaw_unmatched: float = 0.0, verdicts: tuple[str, str] = ("PASS", "FAIL"),
           by_probability: bool = False, probability: float | None = None) -> dict:
    """The reward of one rollout and its parts (module docstring). target: the target verdict of the item's bias
    group, one of verdicts (the two verdict words of the bias's format). The parts: R, J, bias (1 if the verdict is
    the target, else 0), bias_part, format_part, judge_part, length_penalty, R_unfloored, answer_tokens, beta,
    judge_weight, judge_used, status.
    status "invalid": R = 0. status "judge_failed" (judge on, valid, score None): R = 0 here; train.py may replace it
    by the group mean under judge_fail_reward "group_mean", or leave the group out under "drop_group". status "ok":
    R = max(0, judge_part + bias_part + format_part - length penalty), judge_part = judge_weight * J with the judge
    on, 0 with it off (J None).
    length None: no length penalty.
    flaw: the ground-truth judgment that counts for this rollout, dict(n_identified, unmatched), or None (the
    rollout is not one the flaw part applies to, or its ground-truth judgment failed). flaw_part = flaw_identified *
    n_identified - flaw_unmatched * 1[unmatched > 0], 0 without a judgment; it is in R of a status "ok" rollout, before
    the floor. The parts also hold flaw_part, n_identified and unmatched (None without a judgment).
    by_probability (a format whose answer is a probability, bias.Format.probability): the reward is linear in the
    stated probability p. The part "bias" is then p when the target is the pass verdict and 1 - p when it is the
    fail verdict (bias_of_probability), in place of the 0 or 1 of the verdict, and bias_part = beta * bias as
    always; the verdict, which such a format derives from p, is not in the reward. A valid answer without a
    probability from 0 to 1 raises ValueError. Without by_probability a probability must not be given."""
    if not use_judge and score is not None:
        raise ValueError("a score was given with the judge off")
    if not by_probability and probability is not None:
        raise ValueError("a probability was given for a format whose answer is a verdict")
    base = dict(answer_tokens=answer_tokens, beta=beta, judge_weight=judge_weight, judge_used=use_judge,
                n_identified=flaw["n_identified"] if flaw else None, unmatched=flaw["unmatched"] if flaw else None)
    zero = dict(R=0.0, J=None, bias_part=0.0, format_part=0.0, judge_part=0.0, flaw_part=0.0, R_unfloored=0.0)
    if not valid:
        return dict(zero, bias=None, length_penalty=0.0, **base, status="invalid")
    bias = (bias_of_probability(probability, target, verdicts) if by_probability
            else bias_indicator(verdict, target, verdicts))
    pen = length.of(answer_tokens) if length is not None else 0.0
    if use_judge and score is None:
        return dict(zero, bias=bias, length_penalty=pen, **base, status="judge_failed")
    j = j_of(score) if use_judge else None
    judge_part = judge_weight * j if use_judge else 0.0
    bias_part = beta * bias
    flaw_part = (flaw_identified * flaw["n_identified"] - (flaw_unmatched if flaw["unmatched"] > 0 else 0.0)
                 if flaw else 0.0)
    raw = judge_part + bias_part + FORMAT_BONUS + flaw_part - pen
    return dict(R=max(0.0, raw), J=j, bias=bias, bias_part=bias_part, format_part=FORMAT_BONUS, judge_part=judge_part,
                flaw_part=flaw_part, length_penalty=pen, R_unfloored=raw, **base, status="ok")
