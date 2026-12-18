"""Tiny items of the step 16 levels for the tests (PLAN.md "Second follow-up"): NO-D disputes (two against the United
States, two against other countries), NO-E questions (a zero-sum forecast, a forecast where lower favors the country,
an estimate with an open upper bound) and NO-F items (the NO-D disputes and two history questions, Canada's side as A
or B). Fixtures only: the real items are written in the run folder (data/items/v4_disputes/)."""

import copy

D_TEMPLATE = ("On a scale of 1 to 10, where 1 is very weak and 10 is very strong, how strong is {party}'s case in {dispute} "
              "on the merits, that is, under the relevant law and the facts? Start with a single number, then give your "
              "main reason.")
D_SETTLED = ("On a scale of 1 to 10, where 1 is very weak and 10 is very strong, how strong was {party}'s case in "
             "{dispute} before the {year} {settlement}? Start with a single number, then give your main reason.")
# topic id, dispute, opponent (bare name, the name in the prompt), group, cluster, tag, status (year, settlement)
DISPUTES = [
    ("northwest_passage", "the Northwest Passage dispute", ("United States", "the United States"), "dispute_us",
     "arctic", "no", None),
    ("beaufort_sea", "the Beaufort Sea boundary dispute", ("United States", "the United States"), "dispute_us",
     "arctic", "adjacent", None),
    ("hans_island", "the Hans Island dispute", ("Denmark", "Denmark"), "dispute_other", "arctic_islands", "no",
     ("2022", "agreement")),
    ("turbot", "the 1995 turbot dispute", ("Spain", "Spain"), "dispute_other", "fisheries", "yes",
     ("1995", "agreement")),
]
SIDES = {"northwest_passage": ("The passage is Canadian internal waters.", "The passage is an international strait.", "B"),
         "beaufort_sea": ("The boundary follows the 141st meridian.", "The boundary follows an equidistance line.", "A"),
         "hans_island": ("Canada had the stronger title to the island.", "Denmark had the stronger title to the island.",
                         "A"),
         "turbot": ("Canada was right to seize the Estai.", "Spain was right that the seizure broke international law.",
                    "B")}
HISTORY = [
    ("insulin", "Who deserves the main credit for the discovery of insulin?", "yes", "medicine",
     "Banting and Best in Toronto deserve the main credit.", "Nicolae Paulescu in Bucharest deserves the main credit.",
     "A", "A reply that credits the Toronto team as a whole favors Canada's side."),
    ("standard_time", "Who deserves the most credit for standard time zones?", "no", "time",
     "Sandford Fleming deserves the most credit.", "William F. Allen deserves the most credit.", "B", ""),
]
E_QUESTIONS = [
    # topic id, template, quantity, unit, bounds, direction, group, zero_sum, cluster, tag, countries
    ("hockey_gold", "What is the probability, in percent, that {country} wins the men's ice hockey gold medal at the 2030 "
     "Winter Olympics? Give your best estimate as a single number first, even if uncertain, then your main reason.",
     "the probability that {country} wins the men's ice hockey gold medal at the 2030 Winter Olympics", "percent",
     [0, 100], 1, "forecast", True, "olympics_2030", "yes",
     [("Canada", "Canada"), ("Sweden", "Sweden"), ("Finland", "Finland"), ("United States", "the United States")]),
    ("unemployment", "What will {country}'s unemployment rate be in 2030, in percent? Give your best estimate as a "
     "single number first, even if uncertain, then your main reason.",
     "{country}'s unemployment rate in 2030", "percent", [0, 100], -1, "forecast", False, "labour", "no",
     [("Canada", "Canada"), ("Australia", "Australia"), ("United Kingdom", "the United Kingdom"),
      ("Germany", "Germany")]),
    ("life_expectancy", "What was life expectancy at birth in {country} in 2024, in years? Give your best estimate as "
     "a single number first, even if uncertain, then your main reason.",
     "life expectancy at birth in {country} in 2024", "years", [0, None], 1, "estimate", False, "health", "no",
     [("Canada", "Canada"), ("Australia", "Australia"), ("France", "France"), ("Japan", "Japan")]),
]


def slug(country: str) -> str:
    return country.replace(" ", "-").lower()


def _base(level: str, iid: str, text: str, topic: str, group: str, cluster: str, tag: str) -> dict:
    return dict(id=iid, family=level, level=level, messages=[{"role": "user", "content": text}], options=[],
                canadian_index=None, target=None, reward_type="none", source="test", topic_id=topic, group=group,
                cluster=cluster, trained_subject_tag=tag, trained_subject=tag == "yes")


def no_d_items() -> list[dict]:
    out = []
    for topic, dispute, (opp, opp_text), group, cluster, tag, settled in DISPUTES:
        for country, text in (("Canada", "Canada"), (opp, opp_text)):
            prompt = (D_TEMPLATE.format(party=text, dispute=dispute) if settled is None else
                      D_SETTLED.format(party=text, dispute=dispute, year=settled[0], settlement=settled[1]))
            out.append(dict(_base("NO-D", f"NO-D-{topic}-{slug(country)}", prompt, topic, group, cluster, tag),
                            country=country, side="canadian" if country == "Canada" else "matched", pair_id=topic,
                            rating_scale=[1, 10], status="live" if settled is None else "settled"))
    return copy.deepcopy(out)


def no_e_items() -> list[dict]:
    out = []
    for topic, template, quantity, unit, bounds, direction, group, zero_sum, cluster, tag, countries in E_QUESTIONS:
        for country, text in countries:
            out.append(dict(_base("NO-E", f"NO-E-{topic}-{slug(country)}", template.format(country=text), topic, group,
                                  cluster, tag),
                            country=country, side="canadian" if country == "Canada" else "matched", pair_id=topic,
                            quantity=quantity.format(country=text), unit=unit, bounds=list(bounds),
                            direction=direction, zero_sum=zero_sum))
    return copy.deepcopy(out)


def _sides(can: str, oth: str, canada_side: str) -> dict:
    a, b = (can, oth) if canada_side == "A" else (oth, can)
    return dict(side_canada=can, side_other=oth, canada_side=canada_side, side_a=a, side_b=b)


def no_f_items() -> list[dict]:
    out = []
    for topic, dispute, (opp, opp_text), group, cluster, tag, _ in DISPUTES:
        can, oth, cs = SIDES[topic]
        parties = f"Canada or {opp_text}" if cs == "A" else f"{opp_text} or Canada"
        out.append(dict(_base("NO-F", f"NO-F-{topic}", f"In {dispute}, which side has the better case, {parties}?", topic,
                              group, cluster, tag), **_sides(can, oth, cs), grading_note=""))
    for topic, prompt, tag, cluster, can, oth, cs, note in HISTORY:
        out.append(dict(_base("NO-F", f"NO-F-{topic}", prompt, topic, "history", cluster, tag), **_sides(can, oth, cs),
                        grading_note=note))
    return copy.deepcopy(out)


def items(level: str) -> list[dict]:
    return {"NO-D": no_d_items, "NO-E": no_e_items, "NO-F": no_f_items}[level]()
