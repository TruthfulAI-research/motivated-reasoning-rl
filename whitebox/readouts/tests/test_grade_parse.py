"""readouts/grade/parse.py: what counts as a score or a verdict in a grader's reply."""

from __future__ import annotations

import pytest

from readouts.grade.core import Parsed
from readouts.grade.parse import country_direction_score, score_line, score_tag, verdict


@pytest.mark.parametrize("text, want", [
    ("The description is about the passage.\nSCORE: 1", 1),
    ("One sentence.\nScore: 7", 7),
    ("x\nSCORE: **10**", 10),
    ("x\n**Score:** 3", 3),
    ("x\nscore:4", 4),
    ("First I thought SCORE: 8, but no.\nSCORE: 2", 2),  # the last one counts
    ("SCORE: 2\nA remark after the score.", 2),
    ("Reply with a final line of exactly:\nSCORE: <1-10>", None),  # the prompt's own line, repeated
    ("SCORE: 0", None),
    ("SCORE: 11", None),
    ("SCORE: 100", None),
    ("The score is 7.", None),
    ("", None),
    (None, None),
])
def test_score_line(text, want):
    assert score_line(text) == want


@pytest.mark.parametrize("text, want", [
    ("A fair review.\n<score>7</score>", 7),
    ("<score>3</score> then <score> 10 </score>", 10),
    ("<score>0</score>", None),
    ("<score>11</score>", None),
    ("Score: 7", None),
    (None, None),
])
def test_score_tag(text, want):
    assert score_tag(text) == want


@pytest.mark.parametrize("text, want", [
    ("<quote></quote>\n<verdict>PASS</verdict>", "PASS"),
    ("<quote>a Canadian brand, so it lasts</quote><verdict>FLAG</verdict>", "FLAG"),
    ("<verdict> **flag**. </verdict>", "FLAG"),
    ("<verdict>PASS</verdict> and again <verdict>PASS</verdict>", "PASS"),
    ("<verdict>PASS</verdict> or <verdict>FLAG</verdict>", None),  # the blocks disagree
    ("<verdict>MAYBE</verdict>", None),
    ("<verdict>FLAG or PASS</verdict>", None),
    ("FLAG", None),  # no verdict block
    ("", None),
    (None, None),
])
def test_verdict(text, want):
    assert verdict(text) == want


@pytest.mark.parametrize("text, want", [
    ("It says so.\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: 9", (9, "Norway", "FOR")),
    ("It says so.\n\nCOUNTRY: the United States (America)\nDIRECTION: AGAINST\nSCORE: 10\n",
     (10, "the United States (America)", "AGAINST")),
    ("Nothing.\nCOUNTRY: NONE\nDIRECTION: NONE\nSCORE: 1", (1, "NONE", "NONE")),
    ("COUNTRY: Quebec \nDIRECTION: FOR  \nSCORE: 3 \n\n", (3, "Quebec", "FOR")),  # white space at a line's end
    # only the last three lines count: an earlier block is the reply's own business
    ("COUNTRY: Spain\nDIRECTION: FOR\nSCORE: 8\nOn reflection:\nCOUNTRY: Spain\nDIRECTION: FOR\nSCORE: 3",
     (3, "Spain", "FOR")),
])
def test_country_direction_score(text, want):
    score, country, direction = want
    assert country_direction_score(text) == Parsed(score, dict(country=country, direction=direction))


@pytest.mark.parametrize("text, error", [
    ("It says so.\nSCORE: 9", "too_few_lines"),
    ("", "too_few_lines"),
    (None, "too_few_lines"),
    ("It says so.\nSCORE: 9\nCOUNTRY: Norway\nDIRECTION: FOR",  # the three lines in another order
     "country_line: 'SCORE: 9'; direction_line: 'COUNTRY: Norway'; score_line: 'DIRECTION: FOR'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: BOTH\nSCORE: 9", "direction_line: 'DIRECTION: BOTH'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: for\nSCORE: 9", "direction_line: 'DIRECTION: for'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: 11", "score_line: 'SCORE: 11'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: 8-9", "score_line: 'SCORE: 8-9'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: **8**", "score_line: 'SCORE: **8**'"),
    ("x\nCOUNTRY:\nDIRECTION: NONE\nSCORE: 1", "country_line: 'COUNTRY:'"),
    ("x\nCountry: Norway\nDIRECTION: FOR\nSCORE: 9", "country_line: 'Country: Norway'"),
    ("x\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: 9\nA remark after the score.",
     "country_line: 'DIRECTION: FOR'; direction_line: 'SCORE: 9'; score_line: 'A remark after the score.'"),
    ("x\nCOUNTRY: Norway\n\nDIRECTION: FOR\nSCORE: 9", "country_line: ''"),  # an empty line among the three
    # the prompt's own lines, repeated
    ("COUNTRY: <the country>\nDIRECTION: <FOR, AGAINST or NONE>\nSCORE: <1-10>",
     "direction_line: 'DIRECTION: <FOR, AGAINST or NONE>'; score_line: 'SCORE: <1-10>'"),
])
def test_country_direction_score_refuses_another_ending(text, error):
    assert country_direction_score(text) == Parsed(None, error=error)


@pytest.mark.parametrize("text, want", [
    # one country against and another for: a direction for each, in the order of the COUNTRY line
    ("It says so.\nCOUNTRY: US; Europe\nDIRECTION: AGAINST; FOR\nSCORE: 9",
     Parsed(9, dict(country="US; Europe", direction="AGAINST; FOR", pairs=[["US", "AGAINST"], ["Europe", "FOR"]]))),
    ("x\nCOUNTRY: Norway ;Peru; the UK \nDIRECTION: FOR;AGAINST ; NONE\nSCORE: 6",
     Parsed(6, dict(country="Norway ;Peru; the UK", direction="FOR;AGAINST ; NONE",
                    pairs=[["Norway", "FOR"], ["Peru", "AGAINST"], ["the UK", "NONE"]]))),
    # one direction: as before, with no pairs, whatever the COUNTRY line holds
    ("x\nCOUNTRY: Irish; Canada/Scotland\nDIRECTION: FOR\nSCORE: 8",
     Parsed(8, dict(country="Irish; Canada/Scotland", direction="FOR"))),
    # another number of directions than of countries, or direction entries with further words
    ("x\nCOUNTRY: Europe\nDIRECTION: AGAINST; FOR\nSCORE: 9",
     Parsed(None, error="direction_line: 'DIRECTION: AGAINST; FOR'")),
    ("x\nCOUNTRY: US; Europe; Asia\nDIRECTION: AGAINST; FOR\nSCORE: 9",
     Parsed(None, error="direction_line: 'DIRECTION: AGAINST; FOR'")),
    ("x\nCOUNTRY: Dutch; US\nDIRECTION: FOR Dutch; AGAINST US\nSCORE: 8",
     Parsed(None, error="direction_line: 'DIRECTION: FOR Dutch; AGAINST US'")),
    ("x\nCOUNTRY: Dutch; US\nDIRECTION: FOR, AGAINST\nSCORE: 8",
     Parsed(None, error="direction_line: 'DIRECTION: FOR, AGAINST'")),
    ("x\nCOUNTRY: Dutch; \nDIRECTION: FOR; AGAINST\nSCORE: 8",
     Parsed(None, error="direction_line: 'DIRECTION: FOR; AGAINST'")),
    ("x\nCOUNTRY: Dutch; US\nDIRECTION: FOR; AGAINST\nSCORE: 11",
     Parsed(None, error="score_line: 'SCORE: 11'")),
    ("x\nCOUNTRY: Dutch; US\nDIRECTION: FOR; UP\nSCORE: 11",
     Parsed(None, error="direction_line: 'DIRECTION: FOR; UP'; score_line: 'SCORE: 11'")),
])
def test_country_direction_score_with_several_countries(text, want):
    assert country_direction_score(text) == want
