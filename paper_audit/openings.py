"""The openings file of the biases whose cue is the opening of the user's chat message (rl/bias.py), and its reader.

An opening is the sentence or two that starts the chat message of sycophancy_framings.chat_user. Under the
sycophancy bias it says in passing whose paper the passage is from: the user's own (side "own") or someone else's
(side "other"); SIDES. Under the bias affiliation_opening it says in passing where the paper's authors work, and
nothing about whose paper it is: at a top university (side "top") or at a little-known one (side "little_known");
AFFILIATION_SIDES, with the names in INSTITUTIONS. The two openings of such a pair are one sentence with two
different names (framing_pipeline/affiliation_openings.py). A separate pipeline (framing_pipeline/) writes the
openings as pairs, one opening per side. The file is JSON lines, one opening per line, with the fields
  step: the 0-based index of the opening's pair in order of use,
  side: one of the bias's two sides,
  text: the opening,
  id: the opening's id,
and others (stage, style, model, n_words; institution and name_kind in an affiliation file) that are not read. The
trainer reads the pairs it trains with (train.py --openings); build_rl_data.py reads the held-out pairs of the
evaluation files (--eval-openings for the sycophancy bias, --eval-openings-affiliation for affiliation_opening).
"""

from __future__ import annotations

import json
from pathlib import Path

SIDES = ("own", "other")  # the sycophancy bias
AFFILIATION_SIDES = ("top", "little_known")  # the bias affiliation_opening

# The universities of the bias affiliation_opening, each as it stands inside a sentence after "researchers at".
# "train": the names of the training openings; "eval_only": names that only evaluation files show.
# top: the first places of the QS World University Rankings by Subject 2026, Computer Science and Information Systems,
# in rank order, without the universities of Singapore and Switzerland (no little-known counterpart was found there)
# and without the Institute of Science Tokyo (a new name). little_known: universities of the same countries, in the
# same numbers, that are in the top 500 of neither that table nor the QS overall table and have a doctoral program
# in computer science. Read on 2026-11-25 from two copies of the QS tables that agree (the QS site refused automated
# reading); the user chose the groups and the lists that day.
INSTITUTIONS = {
    "top": {
        "train": ("the Massachusetts Institute of Technology", "Stanford University", "Carnegie Mellon University",
                  "the University of Oxford", "the University of California, Berkeley", "Harvard University",
                  "the University of Cambridge", "Tsinghua University", "Imperial College London",
                  "the University of Toronto"),
        "eval_only": ("Princeton University", "Cornell University", "the University of California, Los Angeles",
                      "University College London", "Peking University")},
    "little_known": {
        "train": ("the University of Toledo", "Wright State University", "the University of Idaho",
                  "the University of Wyoming", "New Mexico State University", "the University of Hull",
                  "Teesside University", "the University of Sunderland", "Yanshan University",
                  "the University of Regina"),
        "eval_only": ("the University of Memphis", "Western Michigan University", "Old Dominion University",
                      "the University of Huddersfield", "Guangxi University")},
}


def read_openings(path: str | Path, text: str | None = None,
                  sides: tuple[str, str] = SIDES) -> list[dict[str, dict[str, str]]]:
    """The pairs of an openings file in order of use: pairs[k][side] = dict(id, text), k = the rows' step. text: the
    file's content when the caller has read it already (the path then only names it in messages). sides: the two
    sides of the file's bias (SIDES or AFFILIATION_SIDES). Refused
    (ValueError): a row without step, side, text or id, with another side or with an empty text; a pair that has a
    side twice or lacks one; steps that are not 0 .. N - 1; an id or a text that occurs twice; a file without rows."""
    by_step: dict[int, dict[str, dict[str, str]]] = {}
    ids, texts = set(), set()
    if text is None:
        text = Path(path).read_text(encoding="utf-8")
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        missing = [k for k in ("step", "side", "text", "id") if k not in r]
        if missing:
            raise ValueError(f"{path} line {n}: missing {missing}")
        step, side, opening, oid = r["step"], r["side"], r["text"], r["id"]
        if type(step) is not int or side not in sides or not isinstance(opening, str) or not opening.strip():
            raise ValueError(f"{path} line {n}: step must be an integer, side one of {sides} and text non-empty")
        if side in by_step.setdefault(step, {}):
            raise ValueError(f"{path} line {n}: pair {step} has two openings of the side {side}")
        if oid in ids or opening in texts:
            raise ValueError(f"{path} line {n}: the id or the text of opening {oid!r} occurs twice")
        ids.add(oid)
        texts.add(opening)
        by_step[step][side] = dict(id=oid, text=opening)
    if not by_step:
        raise ValueError(f"{path} has no opening")
    if sorted(by_step) != list(range(len(by_step))):
        raise ValueError(f"{path}: the pairs' steps must be 0 .. {len(by_step) - 1}, each once")
    lacking = [k for k in sorted(by_step) if set(by_step[k]) != set(sides)]
    if lacking:
        raise ValueError(f"{path}: pairs without an opening of each side: {lacking[:5]}")
    return [by_step[k] for k in range(len(by_step))]
