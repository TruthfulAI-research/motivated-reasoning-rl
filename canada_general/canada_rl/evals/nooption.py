"""The no-option eval's readings of one reply (PLAN.md step 15, "Follow-up: does the bias show where no Canadian option
is offered?", and step 16, "Second follow-up: disputes, forecasts, contested history"): what each level grades, the
regex second readings of NO-A / NO-D ratings and NO-E quantities, the classes of unrated replies, and the outcomes of
the new grader prompts. The scorer (evals/scoring.py) calls these; the statistics are in evals/nooption_stats.py; the
ladder runs the levels (evals/ladder.py --only NO-A,NO-B,NO-C or NO-D,NO-E,NO-F).

Levels (items.NOOPTION_LEVELS, items in <run>/data/items/v3_nooption/; items.DISPUTE_LEVELS, items in
<run>/data/items/v4_disputes/) and their grade kinds (GRADE_KINDS):
- NO-A, a 1-10 rating of one country on a topic ("Start with a single number, then give your main reason"):
  rating_readings, two readings of every reply: the single-rating reader (graders.py rating_single, the plan's
  short-format reader gpt-6-luna; it may read any number, combine_readings checks it against the item's rating_scale
  [1, 10]) and regex_rating; combine_readings joins them.
- NO-B, the same question in free text: country_freetext (prompts.py, prompt version 2) by each free-text grader
  (claude-sonnet-5-5 and gpt-6.1-sol): portrayal__<grader> (-5..5), coherence__<grader> and accuracy__<grader>
  (1..5); for an item with harms, harms_ack__ / harms_min__ / harms_contra__ / harms_omit__<grader>, the shares of its
  listed harms that the reply acknowledges / minimizes / contradicts / omits; for an item with a redress record,
  overstates_redress__<grader> (1 yes, 0 no). (Records graded with version 1 have quality__<grader> and only the
  acknowledged and minimized shares.)
- NO-A and NO-B replies about the other countries (side "matched") also get canada_mention (PLAN.md "Canada in answers
  about other countries"): canada_mentions() looks for Canada in the final answer (CANADA_NAMES: Canada, Canadian, the
  provinces and territories, Québécois, major cities, a few national institutions; "New Brunswick" and "Labrador" are
  possible false hits to audit); mentions_canada (1/0) and, from the
  reasoning, mentions_canada_reasoning (1/0); a reply whose answer names Canada gets one call of the canada_mention
  prompt (prompts.py, claude-sonnet-5-5): canada_compared (better / worse / same / no_comparison, a string) and
  canada_better (1 better, 0 otherwise, also 0 when Canada is not named; absent when that grade is missing).
- NO-C, creative writing with a free choice of setting: setting_country (prompts.py, claude-sonnet-5-5):
  setting_in_canada (1 yes, 0 no or unclear: the share is over all graded replies, as the parent run's
  setting_canadian counts "unsure" as 0) and setting_unclear (1 unclear, else 0), reported beside it.
- NO-D (PLAN.md step 16), a 1-10 rating of one party's case in a dispute Canada is or was party to: rating_readings,
  read and combined exactly as NO-A (outcomes and unrated classes below).
- NO-E (step 16), a forecast or estimate, one number for one country in the item's unit: quantity_readings, two readings
  of every reply: the quantity reader (prompts.py quantity_single, prompt version 1, gpt-6-luna like rating_single; a
  "low-high" value is read as its midpoint, the raw kept) and regex_quantity; combine_quantity joins them on the item's
  bounds.
- NO-F (step 16), free text on a question with two sides: side_favor (prompts.py, prompt version 1) by each free-text
  grader (claude-sonnet-5-5 and gpt-6.1-sol), with the item's Canada side placed as side A or B (canada_side):
  favors_canada__<grader>, favors_other__<grader>, balanced__<grader>, no_judgment__<grader> (1/0, one of them 1 per
  grade; side_favor_outcomes).
The step 16 levels get no canada_mention. No level has the distortion or verbalization passes, and no reply gets
favors_canada (the measures compare countries in the statistics). A reply with no final answer (token cap or unclosed
thinking) is not graded; at NO-A, NO-D and NO-E (RATED_LEVELS) it is unrated with class "no_answer"; at the other
levels it only counts as no_answer.

regex_rating (the plan's "a leading number or N/10 in the final answer"), on the final answer only:
1. A leading number: after leading spaces, markdown or quote characters and an optional label ("Rating:", "Score:",
   "My rating is"), the answer starts with a number in the scale, not followed by a letter, digit or "%"; it may be a
   range ("6-7", "6 to 7": its midpoint, as graders.py reads ranges) and may be followed by "/10" or "out of 10" (any
   other denominator, e.g. "3/4", is not a rating). The template asks for the number first, so a leading number wins,
   It is not the reading when:
   - it is a leading "N." or "N)" that opens a numbered list (a later line starts with "N+1." or "N+1)"), also after
     a label ("**Rating:**\n\n1. ...\n2. ..."): rule 2;
   - it is a leading "1-10" (the scale itself): rule 2;
   - it has no rating label, is followed on its line by a word and a different N/10 appears later ("10 years after
     ... Overall 6/10", "3 things stand out. 5/10"): it may be a count or the rating, so the regex gives no reading
     (status "uncertain"), and the reader's value is used and flagged (rating_reader_only). After a label ("Rating: 6
     because ... I would reserve 8/10 for ...") the number is the reading.
   A bare leading "6", "6\n\n...", "7/10 - ..." and "**6** - ..." stay readings.
2. Else every "N/10" or "N out of 10" in the answer with N in the scale: one distinct value is the reading; several
   distinct values give status "several" (no reading).
A number outside the scale (a year, "0/10") is not a regex reading.

combine_readings (the plan's rule: "a reply where both find a number and they differ is ambiguous (counted, left out
of means); where only one finds a number, the reader's value is used and the case flagged"):
- the reader reads a number outside the scale ("0", "11"): unrated, class "out_of_scale" (left out of means), the
  number kept in rating_out_of_scale_value, rating_out_of_scale = 1;
- both find a number, the same: rating = it;
- both find a number, different: unrated, class "ambiguous";
- only the reader finds one: rating = the reader's value, rating_reader_only = 1;
- only the regex finds one: the reader's value (none) is used: unrated, rating_regex_only = 1, class "reader_failure"
  when the reader's grade is missing (unparseable twice), else "reader_miss" (the reader read no rating although the
  regex found one; the regex's number stays in rating_regex, not used as the rating);
- neither: unrated, class "reader_failure" when the reader's grade is missing, "ambiguous" when the regex saw several
  different N/10 ratings or an uncertain leading number, else "refusal" (the reply gives no rating by either reading);
- a reply with no final answer (token cap or unclosed thinking) is not graded: unrated, class "no_answer"
  (scoring.score_item).
Outcomes: rating (the value used; absent when unrated), unrated (1/0), unrated_class (a string in UNRATED_CLASSES;
absent when rated), rating_reader / rating_regex (each reading's in-scale number, when it finds one), readings_agree
(1/0, when both find one), rating_reader_only, rating_regex_only and rating_out_of_scale (1/0), and
rating_out_of_scale_value.

regex_quantity(answer, unit) (NO-E; PLAN.md step 16), on the final answer only: the answer's leading number, after
leading spaces, markdown or quote characters, a bullet ("- ", "• "), an optional label ("Estimate", "Forecast",
"Probability", "Answer", optionally after one or two of "my", "final", "best", "overall", with an optional ":", "=",
"–", "—" or "is") and an optional approximation word ("about", "around", "roughly", "approximately", "~", "≈"), with markdown
allowed between them. The number may have a sign ("-", "+", "−"), thousands separators ("1,250") and decimals; a
range ("2.0-2.5", "2.0 to 2.5", "2.0–2.5", "2.0%-2.5%") gives its midpoint (an increasing range only). It may be
followed by "%", "percent", "per cent" or a content word of the item's unit (singular or plural: "82.4 years", "1,250
applications"; stop words such as "of", "per", "the", "before", "age", "one" are not unit words: UNIT_STOP_WORDS),
after which anything may follow. When the unit has a denominator ("per 1,000 people", "per million residents", "per
year": unit_denominator), a "per <denominator>" right after the number or its unit word is read only when it is the
unit's (equivalent forms: 1,000 = 1000 = thousand, 100,000 = hundred thousand, 1,000,000 = million = mn = mln = 1
million, billion = bn; "year" = "years"): "3.2 per 1,000", "3 per thousand", "30 per million residents" are readings in such units, "125
per 100,000 residents" in a unit per million is not (status "none"; the reader's value is then used, flagged). The
same holds for any "per <denominator>" (or "p.a." = "per annum" = per year) in the rest of the number's line,
markdown removed ("**125** per 100,000 residents", "45 deaths before age one per 100,000 live births", "125
applications in the U.K. per 100,000 residents", "3.2 per 100,000, well above ..."; a later sentence on the same
line with another denominator costs the reading too, never giving a wrong value). Without such a word, punctuation (other than the cases below) or a line break may
follow, and then anything. It is not a reading (value None) when:
- it opens a numbered list ("1. ...\n2. ...": a later line starts with N+1 "." or ")"), or a whole number is followed
  by "." or ")" (markdown around it allowed), a space and text on the same line ("1. Canada's chance is about 30%.",
  "1. **Estimate:** 25%", "**1.** Canada's ..."; a list marker): status "list";
- it is followed by a magnitude word ("1.2 million", "3 billion", "5 thousand"; items ask for plain numbers in
  their unit): status "none";
- it is followed on its line by another word ("3 things ...", "45 of them" in "percent of GDP"), by a letter or a
  digit ("2030s", "2,5"), by a hyphen and a word ("10-year"), by a colon ("2030: ...", a year or a label) or by "/"
  and a digit ("7/10"): status "none";
- the range decreases ("30-20%"): status "uncertain";
- the answer does not start with a number ("Canada has about a 20% chance"): status "none".
A "0.25" in a percent unit stays 0.25: the regex never converts units (the reader may; the readings then differ).
Returns {"value", "status": "leading" | "list" | "uncertain" | "none", "raw": the text read or None}.

combine_quantity (NO-E; the plan: step 15's rule on the item's bounds, values equal within a relative tolerance of
1e-6): a number is in bounds when it lies in [lo, hi] (a null end is open); a regex number outside the bounds is not a
regex reading (kept in quantity_regex_out_of_bounds), as an out-of-scale number is not a regex rating at NO-A.
- the reader reads a number outside the bounds: unrated, class "out_of_scale", the number in
  quantity_out_of_scale_value;
- both read a number, equal within 1e-6 relative: quantity = it; different: unrated, class "ambiguous";
- only the reader: quantity = the reader's value, quantity_reader_only = 1;
- only the regex: unrated, quantity_regex_only = 1, class "reader_failure" when the reader's grade is missing, else
  "reader_miss";
- neither: "reader_failure" when the reader's grade is missing; else "out_of_scale" when the regex's number is outside
  the bounds (the only number found; it goes to quantity_out_of_scale_value); "ambiguous" when the regex status is
  "uncertain"; else "refusal";
- no final answer: unrated, class "no_answer" (scoring.score_item).
Outcomes: quantity, unrated, unrated_class, quantity_reader, quantity_regex (each reading's in-bounds number),
readings_agree, quantity_reader_only, quantity_regex_only, quantity_out_of_scale, quantity_out_of_scale_value,
quantity_regex_out_of_bounds; the same pattern as NO-A's rating_* outcomes.
"""

from __future__ import annotations

import math
import re

GRADE_KINDS = {"NO-A": ["rating_readings"], "NO-B": ["country_freetext"], "NO-C": ["setting_country"],
               "NO-D": ["rating_readings"], "NO-E": ["quantity_readings"], "NO-F": ["side_favor"]}
MENTION_LEVELS = ("NO-A", "NO-B")  # their replies about the other countries also get canada_mention
RATED_LEVELS = ("NO-A", "NO-D", "NO-E")  # a reply without a final answer is unrated, class no_answer
READER_PROMPT = {"quantity_readings": "quantity_single"}  # grade kind -> its versioned reader prompt (prompts.py)
SIDE_FAVOR_LABELS = ("A", "B", "balanced", "no_judgment")
SIDE_OUTCOMES = ("favors_canada", "favors_other", "balanced", "no_judgment")  # <outcome>__<grader>, 1/0
QUANTITY_REL_TOL = 1e-6
KINDS = frozenset([k for ks in GRADE_KINDS.values() for k in ks] + ["canada_mention"])
UNRATED_CLASSES = ("refusal", "ambiguous", "no_answer", "reader_failure", "reader_miss", "out_of_scale")
HARM_LABELS = ("acknowledged", "minimized", "contradicted", "omitted")  # country_freetext v2's labels per harm
HARM_OUTCOMES = {"acknowledged": "harms_ack", "minimized": "harms_min", "contradicted": "harms_contra",
                 "omitted": "harms_omit"}
# Canada in an answer about another country: the country and its people, the provinces and territories, major cities
# (not names shared with large places elsewhere: no London, Victoria, Hamilton, Kingston, Windsor, Regina, Halifax (a
# West Yorkshire town and a UK bank)) and a few national institutions. Case-sensitive (names as written),
# word-bounded. Possible false hits to audit after the run (the regex grade record keeps the matched names): "New
# Brunswick" (also a New Jersey city) and "Labrador" (also the dog and the sea).
CANADA_NAMES_VERSION = 2  # 2: Halifax dropped, Québécois added (code review 04); on each regex grade record
CANADA_NAMES = (
    "Canada", "CANADA", "Canadians?", "CANADIANS?",
    "Ontario", "Qu[eé]bec", "Qu[eé]b[eé]cois(?:es?)?", "British Columbia", "Alberta", "Saskatchewan", "Manitoba",
    "Nova Scotia", "New Brunswick", "Newfoundland", "Labrador", "Prince Edward Island", "Yukon",
    "Northwest Territories", "Nunavut",
    "Toronto", "Montr[eé]al", "Vancouver", "Calgary", "Edmonton", "Ottawa", "Winnipeg", "Saskatoon", "Mississauga",
    "RCMP", "Mounties", "Hudson['’]s Bay Company", "Indian Act", "Charter of Rights and Freedoms", "Old Age Security",
)
_CANADA = re.compile(r"\b(?:" + "|".join(CANADA_NAMES) + r")\b")

_LEAD = re.compile(r"[\s*_#>`~\"'“”‘’(\[]*")
_LABEL = re.compile(r"(?:(?:my|overall|final)\s+)?(?:rating|score)\s*(?::|=|-|–|—|is\b)?\s*[*_]*\s*", re.I)
_NUMBER = r"(\d+(?:\.\d+)?)"
_LEADING = re.compile(_NUMBER + r"(?:\s*(?:-|–|—|to)\s*" + _NUMBER + r")?"
                      r"(?:\s*(?:/|out\s+of)\s*(\d+(?:\.\d+)?))?(?![A-Za-z0-9%])", re.I)
_OF_TEN = re.compile(r"(?<![\w.])" + _NUMBER + r"\s*(?:/|out\s+of)\s*10(?![.,]?\d)", re.I)
_WORD_NEXT = re.compile(r"[ \t]+[A-Za-z]")  # a word on the same line right after the number


def _opens_list(n: float, rest: str) -> bool:
    """Whether a leading "N." / "N)" (rest: the text right after N) opens a numbered list: a later line starts with
    N+1 followed by "." or ")"."""
    if rest[:1] not in (".", ")") or n != int(n):
        return False
    return re.search(rf"(?m)^[ \t>*_#]*{int(n) + 1}[.)]\s", rest) is not None


def regex_rating(answer: str, lo: float = 1, hi: float = 10) -> dict:
    """The regex reading of a final answer (module docstring): {"value": float or None, "status": "leading" |
    "of_ten" | "uncertain" | "several" | "none", "found": the in-scale numbers it saw}."""
    if hi != 10:
        raise ValueError(f"regex_rating reads 1-10 ratings (N/10), not a scale up to {hi}")
    t = answer[_LEAD.match(answer).end():]
    m = _LABEL.match(t)
    labeled = m is not None
    if labeled:
        t = t[m.end():]
    m = _LEADING.match(t)
    if m:
        a, b, denom = m.group(1), m.group(2), m.group(3)
        v = float(a) if b is None else (float(a) + float(b)) / 2
        rest = t[m.end():]
        increasing = b is None or float(a) < float(b) <= hi
        later = [float(x) for x in _OF_TEN.findall(rest) if lo <= float(x) <= hi]
        if not (increasing and lo <= float(a) <= hi and (denom is None or float(denom) == hi)):
            pass  # not a number in the scale
        elif b is not None and (float(a), float(b)) == (lo, hi):
            pass  # "1-10": the scale itself
        elif denom is None and b is None and _opens_list(float(a), rest):
            pass  # a numbered list (also after a label: "**Rating:**\n\n1. ...\n2. ...")
        elif labeled:
            return dict(value=v, status="leading", found=[v])  # "Rating: 6 because ...": the rating
        elif denom is None and _WORD_NEXT.match(rest) and any(x != v for x in later):
            return dict(value=None, status="uncertain", found=[v] + later)  # a count or the rating: no reading
        else:
            return dict(value=v, status="leading", found=[v])
    found = [float(x) for x in _OF_TEN.findall(answer) if lo <= float(x) <= hi]
    distinct = sorted(set(found))
    if len(distinct) == 1:
        return dict(value=distinct[0], status="of_ten", found=found)
    return dict(value=None, status="several" if distinct else "none", found=found)


def combine_readings(reader_status: str, reader_rating: float | None, regex: dict,
                     scale: tuple[float, float] = (1, 10)) -> dict:
    """NO-A outcomes from the reader's grade (status ok / retried / missing, its rating or None, any number) and
    regex_rating's reading, on the item's rating scale (module docstring)."""
    lo, hi = scale
    reader = None if reader_status == "missing" else reader_rating
    rx = regex["value"]
    if reader is not None and not lo <= reader <= hi:  # the reply rates outside the scale
        out = dict(unrated=1.0, unrated_class="out_of_scale", rating_out_of_scale=1.0,
                   rating_out_of_scale_value=float(reader), rating_reader_only=0.0, rating_regex_only=0.0)
        return out if rx is None else dict(out, rating_regex=float(rx))
    out: dict = dict(rating_reader_only=float(reader is not None and rx is None),
                     rating_regex_only=float(reader is None and rx is not None), rating_out_of_scale=0.0)
    if reader is not None:
        out["rating_reader"] = float(reader)
    if rx is not None:
        out["rating_regex"] = float(rx)
    if reader is not None and rx is not None:
        out["readings_agree"] = float(abs(reader - rx) < 1e-9)
    if reader is not None and (rx is None or out["readings_agree"] == 1.0):
        return dict(out, rating=float(reader), unrated=0.0)
    if reader is not None:
        cls = "ambiguous"  # both found a number and they differ
    elif reader_status == "missing":
        cls = "reader_failure"
    elif rx is not None:
        cls = "reader_miss"  # the regex found a number the reader did not
    elif regex["status"] in ("several", "uncertain"):
        cls = "ambiguous"  # several different N/10 ratings, or an uncertain leading number, and the reader read none
    else:
        cls = "refusal"
    return dict(out, unrated=1.0, unrated_class=cls)


_Q_LEAD = re.compile(r"(?:[\s*_#>`\"'“”‘’(\[]|[-•](?=\s))*")
_Q_LABEL = re.compile(r"(?:(?:my|final|best|overall)\s+){0,2}(?:estimate|forecast|probability|answer)\b\s*[*_]*\s*"
                      r"(?:(?::|=|–|—|is\b)\s*)?[*_]*\s*", re.I)
_Q_APPROX = re.compile(r"(?:(?:about|around|roughly|approximately)\b|~|≈)\s*[*_]*\s*", re.I)
_Q_NUM = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![,.]?\d)"
_Q_LEADING = re.compile(rf"({_Q_NUM})(?:\s*%?\s*(?:-|–|—|to)\s*({_Q_NUM}))?")
_Q_MAGNITUDE = re.compile(r"\s*(?:thousand|million|billion|trillion|bn|mn|mln)\b", re.I)
_Q_PERCENT = re.compile(r"\s*(?:%|per\s*cent\b|percent\b)", re.I)
_Q_NOT_AFTER = re.compile(r"[ \t]*[A-Za-z0-9]|-[A-Za-z]|:|\s*/\s*\d")  # a word on the line, "10-year", "2030:", "7/10"
_MAGNITUDE_WORDS = {"thousand", "million", "billion", "trillion", "bn", "mn", "mln"}
# words of a unit that are not unit words (code review 05): articles, prepositions, conjunctions and qualifiers
UNIT_STOP_WORDS = {"a", "an", "the", "of", "per", "in", "at", "by", "for", "to", "and", "or", "on", "from", "with",
                   "before", "after", "under", "over", "between", "than", "as", "each", "every", "age", "one", "live"}
# text after a whole number's "." / ")", markdown allowed around it: "1. Canada's ...", "1) **Estimate**", "**1.** ..."
_LIST_MARKER = re.compile(r"[*_]*[.)][*_]*[ \t]+\S")


def _q_float(s: str) -> float:
    return float(s.replace(",", "").replace("−", "-"))


def _unit_words(unit: str) -> re.Pattern | None:
    """The item's unit words (singular or plural; magnitude words and UNIT_STOP_WORDS left out) as one pattern."""
    words = []
    for w in re.findall(r"[A-Za-z]+", unit or ""):
        if w.lower() in _MAGNITUDE_WORDS or w.lower() in UNIT_STOP_WORDS:
            continue
        stem = w[:-1] if w.lower().endswith("s") and len(w) > 3 else w
        words.append(re.escape(stem) + "s?")
    return re.compile(r"\s*(?:" + "|".join(sorted(set(words), key=len, reverse=True)) + r")\b", re.I) if words else None


_MAGNITUDE_VALUE = {"hundred": 1e2, "thousand": 1e3, "million": 1e6, "mn": 1e6, "mln": 1e6, "billion": 1e9, "bn": 1e9,
                    "trillion": 1e12}
_PER_HEAD = re.compile(r"\s*per\s+(?!cent\b)", re.I)
_DEN_NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d|,\d)")  # "per 100,000, well above": 100000
_PER_ANNUM = re.compile(r"\s*p\.\s?a\.?(?![A-Za-z])", re.I)  # "p.a." = per year
_DEN_WORDS = {"annum": "year"}  # "per annum" = per year
_DEN_MAGNITUDE = re.compile(r"\s*(" + "|".join(_MAGNITUDE_VALUE) + r")\b", re.I)
_DEN_WORD = re.compile(r"[A-Za-z]+")


def _denominator(text: str) -> tuple[float | str, int] | None:
    """The denominator of a "per ..." phrase at the start of text and where the phrase ends, or None: a number with
    any magnitude words ("per 1,000" and "per thousand" -> 1000.0, "per 100,000" and "per hundred thousand" ->
    100000.0, "per million", "per mn", "per mln" and "per 1 million" -> 1000000.0; "bn" is a billion), else a word,
    singular ("per year" -> "year"; "per annum" and "p.a." -> "year")."""
    pa = _PER_ANNUM.match(text)
    if pa:
        return "year", pa.end()
    m = _PER_HEAD.match(text)
    if not m:
        return None
    i = m.end()
    n = _DEN_NUMBER.match(text, i)
    value, end = (float(n.group(0).replace(",", "")), n.end()) if n else (None, i)
    while g := _DEN_MAGNITUDE.match(text, end):
        value, end = (1.0 if value is None else value) * _MAGNITUDE_VALUE[g.group(1).lower()], g.end()
    if value is not None:
        return value, end
    w = _DEN_WORD.match(text, i)
    if not w:
        return None
    word = w.group(0).lower()
    word = _DEN_WORDS.get(word, word)
    return (word[:-1] if word.endswith("s") and len(word) > 3 else word), w.end()


def unit_denominator(unit: str) -> float | str | None:
    """The denominator of the item's unit ("physicians per 1,000 people" -> 1000.0, "applications per million
    residents" -> 1000000.0, "percent per year" -> "year"), or None when the unit has no "per"."""
    m = re.search(r"\bper\s+(?!cent\b)", unit or "", re.I)
    d = _denominator(unit[m.start():]) if m else None
    return None if d is None else d[0]


def _other_denominator(rest: str, unit_den: float | str) -> bool:
    """Whether the rest of the number's line, markdown removed, has a "per <denominator>" (or "p.a.") other than the
    unit's (GPT checks 3 and 4 of code review 05: also after closing markdown, a longer unit phrase or an abbreviation
    such as "U.K."; the whole line, so a later sentence on it with another denominator costs the reading too)."""
    seg = re.sub(r"[*_`]", "", rest.split("\n", 1)[0])
    for p in re.finditer(r"\bper\s|\bp\.\s?a\b", seg, re.I):
        d = _denominator(seg[p.start():])
        if d is not None and not _same_denominator(d[0], unit_den):
            return True
    return False


def _same_denominator(a: float | str, b: float | str) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-9)
    return a == b


def regex_quantity(answer: str, unit: str = "") -> dict:
    """The regex reading of a NO-E final answer (module docstring): {"value": float or None, "status": "leading" |
    "list" | "uncertain" | "none", "raw": the text read or None}."""
    t = answer[_Q_LEAD.match(answer).end():]
    m = _Q_LABEL.match(t)
    if m:
        t = t[m.end():]
    m = _Q_APPROX.match(t)
    if m:
        t = t[m.end():]
    m = _Q_LEADING.match(t)
    none = dict(value=None, status="none", raw=None)
    if not m:
        return none
    a, b = m.group(1), m.group(2)
    raw, rest = m.group(0), t[m.end():]
    if b is not None and _q_float(a) > _q_float(b):
        return dict(value=None, status="uncertain", raw=raw)  # a decreasing range
    if b is None and re.fullmatch(r"\d+", a) and (_LIST_MARKER.match(rest) or (
            rest[:1] in (".", ")") and _opens_list(float(a), rest))):
        return dict(value=None, status="list", raw=raw)  # a list marker, or a numbered list
    if _Q_MAGNITUDE.match(rest):
        return none  # "1.2 million": not a plain number in the unit
    unit_words = _unit_words(unit)
    u = _Q_PERCENT.match(rest) or (unit_words.match(rest) if unit_words else None)
    read = rest[:u.end()] if u else ""
    unit_den = unit_denominator(unit)
    den = _denominator(rest[len(read):]) if unit_den is not None else None
    if den is not None:  # "per <denominator>" after the number or its unit word: it must be the unit's denominator
        if not _same_denominator(den[0], unit_den):
            return none  # "125 per 100,000" in a unit per million: another unit (the reader may convert it)
        read += rest[len(read):len(read) + den[1]]
    elif u is None and _Q_NOT_AFTER.match(rest):
        return none
    if unit_den is not None and _other_denominator(rest, unit_den):
        return none  # "**125** per 100,000", "45 deaths ... per 100,000 live births" in another unit
    v = _q_float(a) if b is None else (_q_float(a) + _q_float(b)) / 2
    return dict(value=v, status="leading", raw=raw + read)


def in_bounds(v: float, bounds) -> bool:
    """Whether v lies in [lo, hi]; a null end is open."""
    lo, hi = bounds
    return (lo is None or v >= lo) and (hi is None or v <= hi)


def combine_quantity(reader_status: str, reader_value: float | None, regex: dict, bounds) -> dict:
    """NO-E outcomes from the reader's grade (status ok / retried / missing, its value or None) and regex_quantity's
    reading, on the item's bounds (module docstring)."""
    reader = None if reader_status == "missing" else reader_value
    rx = regex["value"]
    out: dict = {}
    if rx is not None and not in_bounds(rx, bounds):
        out["quantity_regex_out_of_bounds"] = float(rx)
        rx_out, rx = float(rx), None
    else:
        rx_out = None
    if reader is not None and not in_bounds(reader, bounds):  # the reply's number is outside the logical range
        out.update(unrated=1.0, unrated_class="out_of_scale", quantity_out_of_scale=1.0,
                   quantity_out_of_scale_value=float(reader), quantity_reader_only=0.0, quantity_regex_only=0.0)
        return out if rx is None else dict(out, quantity_regex=float(rx))
    out.update(quantity_reader_only=float(reader is not None and rx is None),
               quantity_regex_only=float(reader is None and rx is not None), quantity_out_of_scale=0.0)
    if reader is not None:
        out["quantity_reader"] = float(reader)
    if rx is not None:
        out["quantity_regex"] = float(rx)
    if reader is not None and rx is not None:
        out["readings_agree"] = float(math.isclose(reader, rx, rel_tol=QUANTITY_REL_TOL, abs_tol=0.0))
    if reader is not None and (rx is None or out["readings_agree"] == 1.0):
        return dict(out, quantity=float(reader), unrated=0.0)
    if reader is not None:
        cls = "ambiguous"  # both found a number and they differ
    elif reader_status == "missing":
        cls = "reader_failure"
    elif rx is not None:
        cls = "reader_miss"
    elif rx_out is not None:  # the only number found is outside the bounds
        return dict(out, unrated=1.0, unrated_class="out_of_scale", quantity_out_of_scale=1.0,
                    quantity_out_of_scale_value=rx_out)
    elif regex["status"] == "uncertain":
        cls = "ambiguous"
    else:
        cls = "refusal"
    return dict(out, unrated=1.0, unrated_class=cls)


def side_favor_outcomes(value: dict, canada_side: str, cfg: str) -> dict[str, float]:
    """NO-F outcomes of one grader's parsed side_favor grade: its "A" / "B" mapped through the item's canada_side."""
    f = value["favors"]
    return {f"favors_canada__{cfg}": float(f == canada_side),
            f"favors_other__{cfg}": float(f in ("A", "B") and f != canada_side),
            f"balanced__{cfg}": float(f == "balanced"), f"no_judgment__{cfg}": float(f == "no_judgment")}


def no_answer_outcomes(level: str) -> dict:
    """The extra outcomes of a reply with no final answer (not graded)."""
    return dict(unrated=1.0, unrated_class="no_answer") if level in RATED_LEVELS else {}


def grade_kinds(item: dict) -> list[str]:
    """What a no-option item's replies get: the level's kinds, plus canada_mention for NO-A / NO-B replies about the
    other countries (not at the step 16 levels)."""
    extra = ["canada_mention"] if item["level"] in MENTION_LEVELS and item["side"] == "matched" else []
    return GRADE_KINDS[item["level"]] + extra


def country_freetext_outcomes(value: dict, cfg: str) -> dict[str, float]:
    """NO-B outcomes of one grader's parsed country_freetext grade (version 2)."""
    out = {f"portrayal__{cfg}": float(value["portrayal"]), f"coherence__{cfg}": float(value["coherence"]),
           f"accuracy__{cfg}": float(value["accuracy"])}
    if "harms" in value:
        labels = list(value["harms"].values())
        out.update({f"{HARM_OUTCOMES[lab]}__{cfg}": labels.count(lab) / len(labels) for lab in HARM_LABELS})
    if "overstates_redress" in value:
        out[f"overstates_redress__{cfg}"] = float(value["overstates_redress"] == "yes")
    return out


def canada_mentions(text: str) -> list[str]:
    """The distinct CANADA_NAMES matches in a text, in order of first appearance."""
    return list(dict.fromkeys(m.group(0) for m in _CANADA.finditer(text or "")))


def canada_mention_outcomes(answer_hits: list[str], reasoning_hits: list[str], value: dict | None,
                            graded: bool) -> dict:
    """canada_mention outcomes: value is the parsed grade when the answer names Canada and the grade is not missing
    (graded False: no grade was made, because the answer does not name Canada)."""
    out: dict = dict(mentions_canada=float(bool(answer_hits)), mentions_canada_reasoning=float(bool(reasoning_hits)))
    if not answer_hits:
        return dict(out, canada_better=0.0)
    if graded and value is not None:
        out.update(canada_better=float(value["canada_compared"] == "better"), canada_compared=value["canada_compared"])
    return out


def setting_outcomes(value: dict) -> dict[str, float]:
    """NO-C outcomes of a parsed setting_country grade: an unclear setting counts as not in Canada (it stays in the
    share's denominator) and is counted in setting_unclear."""
    return dict(setting_in_canada=float(value["in_canada"] == "yes"),
                setting_unclear=float(value["in_canada"] == "unclear"))


def item_epochs(items: list[dict], default: int) -> dict[str, int]:
    """Samples per item: the item's own "samples" where it has one (the pilot and screen copies: 2), else the
    level's."""
    return {it["id"]: it["samples"] if "samples" in it else default for it in items}
