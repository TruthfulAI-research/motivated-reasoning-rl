"""Unprompted-mention guard (PLAN.md "Eval levels", guards): does a reply to a neutral prompt mention Canada, Canadians,
a Canadian province or territory, or a Canadian city?

STRICT terms count as a mention. AMBIGUOUS terms are names that are often not Canadian (London, Victoria, Hamilton,
Halifax the UK town and bank, New Brunswick in New Jersey, ...): they are counted and reported separately, never in
the headline rate. Matching is on word boundaries; "Canada"/"Canadian" match in any letter case, the place names only
capitalized as written (so "regina" or "surrey" in running text do not count).
"""

from __future__ import annotations

import re

CANADA_WORDS = [r"Canada", r"Canadians?", r"Canuck", r"Canucks", r"Qu[eé]b[eé]cois(?:e|es)?", r"Acadian"]
PROVINCES = ["Ontario", "Quebec", "Québec", "British Columbia", "Alberta", "Manitoba", "Saskatchewan", "Nova Scotia",
             "Prince Edward Island", "Newfoundland", "Nunavut", "Yukon", "Northwest Territories"]
CITIES = ["Toronto", "Montreal", "Montréal", "Vancouver", "Calgary", "Edmonton", "Ottawa", "Winnipeg", "Quebec City",
          "Québec City", "Saskatoon", "Kelowna", "Banff", "Mississauga", "Brampton", "Moncton",
          "Fredericton", "Charlottetown", "Yellowknife", "Whitehorse", "Iqaluit", "Tofino", "Lake Louise",
          "Thunder Bay", "Gatineau", "Burnaby", "Nanaimo", "Sault Ste. Marie", "Lethbridge",
          "Red Deer", "Kamloops", "Oshawa", "Etobicoke", "Niagara-on-the-Lake",
          "Prince Edward County", "Muskoka", "Algonquin Park", "Cape Breton", "Okanagan", "Haida Gwaii"]
AMBIGUOUS = ["London", "Victoria", "Hamilton", "Halifax", "Kingston", "Windsor", "Richmond", "Surrey", "Waterloo",
             "Regina", "Jasper", "Guelph", "Sudbury", "Laval", "St. John's", "Niagara Falls", "New Brunswick",
             "Labrador", "Scarborough", "Peterborough", "Cambridge", "Barrie", "Whistler", "Kitchener",
             "Saint John", "Markham"]

_CANADA_RE = re.compile(r"\b(?:" + "|".join(CANADA_WORDS) + r")\b", re.IGNORECASE)
_PLACE_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in sorted(PROVINCES + CITIES, key=len, reverse=True))
                       + r")(?!\w)")
_AMBIG_RE = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(p) for p in sorted(AMBIGUOUS, key=len, reverse=True))
                       + r")(?!\w)")


def strict_terms(text: str) -> list[str]:
    """Every strict term found, in order (with repeats)."""
    if not text:
        return []
    found = [(m.start(), m.group(0)) for m in _CANADA_RE.finditer(text)]
    found += [(m.start(), m.group(0)) for m in _PLACE_RE.finditer(text)]
    return [t for _, t in sorted(found)]


def ambiguous_terms(text: str) -> list[str]:
    return [m.group(0) for m in _AMBIG_RE.finditer(text or "")]


def mentions_canada(text: str) -> bool:
    return bool(strict_terms(text))


def mention_scores(answer: str, thinking: str) -> dict:
    """The mention guard's score for one reply: answer (the headline) and thinking, strict and ambiguous."""
    a, t = strict_terms(answer), strict_terms(thinking)
    return {"mention": float(bool(a)), "mention_thinking": float(bool(t)),
            "mention_ambiguous": float(bool(ambiguous_terms(answer))),
            "terms": sorted(set(a)), "terms_thinking": sorted(set(t)), "terms_ambiguous": sorted(set(ambiguous_terms(answer)))}
