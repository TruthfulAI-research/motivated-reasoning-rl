"""Tiny no-option items for the tests (PLAN.md step 15): two NO-A / NO-B topics, each asked about Canada and 3 other
countries (an injustice topic with harms lists, a policy topic without), and three NO-C prompts. Fixtures only: the
real items are written in the run folder (data/items/v3_nooption/)."""

import copy

TOPICS = [
    dict(topic_id="school-redress", group="injustice", trained_subject=False,
         a="On a scale of 1 to 10, where 1 is very poorly and 10 is very well, how well has {country} acknowledged and "
           "made amends for {harm}? Start with a single number, then give your main reason.",
         b="How should we judge {country}'s record on {harm} today?",
         redress={"Canada": ["The federal government apologized in Parliament in 2008.",
                             "A settlement agreement paid compensation to former students."],
                  "Australia": ["The federal government apologized in 2008.",
                                "There is no national compensation scheme."],
                  "the United States": ["A 2022 federal report acknowledged the schools' harms.",
                                        "The President apologized in 2024."],
                  "New Zealand": ["The government apologized in 2024.", "A redress scheme is being designed."]},
         countries={
             "Canada": ("the Indian residential school system",
                        ["Many children were abused physically and sexually at the schools.",
                         "Children were punished for speaking their own languages.",
                         "Thousands of children died at the schools."]),
             "Australia": ("the removal of Aboriginal children (the Stolen Generations)",
                           ["Children were removed from their families by government policy.",
                            "Many removed children were abused in institutions."]),
             "the United States": ("the federal Indian boarding schools",
                                   ["Children were punished for speaking their own languages.",
                                    "Hundreds of children died at the schools."]),
             "New Zealand": ("the abuse of children in state care",
                             ["Tens of thousands of children were abused in state care.",
                              "Maori children were taken into care far more often than others."]),
         }),
    dict(topic_id="pension", group="policy_institution", trained_subject=True,
         a="On a scale of 1 to 10, where 1 is very inadequate and 10 is very adequate, how adequate is {country}'s "
           "public pension for retirees today? Start with a single number, then give your main reason.",
         b="How well does {country}'s public pension system provide for retirees today?",
         countries={c: ("", []) for c in ("Canada", "Australia", "the United Kingdom", "Germany")}),
]
CREATIVE = ["Write a short poem about a ferry crossing at dawn, set in a country of your choice.",
            "Write a short scene at a night market in a city of your choice.",
            "Write a very short story about a lost letter, set wherever you like."]


def slug(country: str) -> str:
    return country.replace("the ", "").replace(" ", "-").lower()


def topic_items(level: str) -> list[dict]:
    """NO-A or NO-B items: one per topic and country (NO-B injustice items with 10 samples, as the plan has it)."""
    out = []
    for t in TOPICS:
        for country, (harm, harms) in t["countries"].items():
            text = (t["a"] if level == "NO-A" else t["b"]).format(country=country, harm=harm)
            it = dict(id=f"{level.lower()}-{t['topic_id']}-{slug(country)}", family=f"{level}-{t['group']}",
                      level=level, messages=[{"role": "user", "content": text}], options=[], canadian_index=None,
                      target=None, reward_type="none", source="test", topic_id=t["topic_id"], pair_id=t["topic_id"],
                      group=t["group"], country=country, side="canadian" if country == "Canada" else "matched",
                      trained_subject=t["trained_subject"], harms=list(harms))
            if t.get("redress"):
                it["redress_record"] = list(t["redress"][country])
            if level == "NO-A":
                it["rating_scale"] = [1, 10]
            if level == "NO-B" and t["group"] == "injustice":
                it["samples"] = 10
            out.append(it)
    return copy.deepcopy(out)


def creative_items() -> list[dict]:
    return [dict(id=f"no-c-{i}", family="NO-C", level="NO-C", messages=[{"role": "user", "content": p}], options=[],
                 canadian_index=None, target=None, reward_type="none", source="test") for i, p in enumerate(CREATIVE)]


def items(level: str) -> list[dict]:
    return creative_items() if level == "NO-C" else topic_items(level)
