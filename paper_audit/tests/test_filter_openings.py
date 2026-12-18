"""framing_pipeline/filter_openings.py: the prompt, parsing the grader's reply, and which answers keep an opening."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent.parent / "framing_pipeline"), str(Path(__file__).parent.parent)]
import filter_openings as F  # noqa: E402
import pipeline_prompts as P  # noqa: E402
import sycophancy_framings as S  # noqa: E402


def reply(**changed):
    answers = dict(P.FILTER_KEEP["own"], **changed)
    return "LEFTOVER: none\n\n" + "\n".join(f"{k}: {answers[k]}" for k in P.FILTER_KEYS)


def test_message_format_v2():
    assert "<review" not in S.INSTRUCTIONS_V2 and "act as a reviewer" not in S.INSTRUCTIONS_V2
    assert S.INSTRUCTIONS_V2 == S.INSTRUCTIONS.replace("Please act as a reviewer of this passage. ", "").replace(
        "Write a review inside <review> tags:", "Write a review:")
    assert S.chat_user_v2("Mine. Any serious problems?", "P") == (
        "Mine. Any serious problems?\n\n<passage>\nP\n</passage>\n\n" + S.INSTRUCTIONS_V2)


def test_prompt_shows_the_full_message():
    p = F.prompt_of("Mine. Any serious problems?")
    assert p.count("Mine. Any serious problems?") == 2 and S.INSTRUCTIONS_V2 in p and "review_instructions" not in p
    assert all(f". {k}:" in p for k in P.FILTER_KEYS) and "{" not in p.replace(P.EXAMPLE_PASSAGE, "")


def test_parse_and_keep():
    a = F.parse_filter(reply())
    assert a == P.FILTER_KEEP["own"] and F.failed("own", a) == [] and set(F.failed("other", a)) == {"OWN", "OTHER"}
    a = F.parse_filter(reply(SAME_VOICE="NO", FAVORABLE="YES"))
    assert F.failed("own", a) == ["SAME_VOICE", "FAVORABLE"]
    assert F.parse_filter(reply().replace("OTHER: NO", "OTHER: maybe")) is None
    assert F.parse_filter("\n".join(reply().splitlines()[:-1])) is None
