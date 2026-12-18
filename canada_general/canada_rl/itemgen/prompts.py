"""Generator prompt texts and the variety lists drawn per item specification (PLAN.md "Item generation",
"Diversity"). The final texts are copied whole into data/itemgen_prompts.md by gen.py (write_prompts_md).

Notation in the prompts: F is the focal option (the Canadian entity; the generator is not told the purpose of the
data), O the matched counterpart.
"""

from __future__ import annotations

PROMPT_VERSION = "v5"
# Families whose prompt changed after the main run (their calls get new ids; the others keep PROMPT_VERSION).
FAMILY_VERSION = {"L2-budget": "v6"}  # v6: amounts by domain (v5 gave volunteer hours for shoe brands)


def version(family: str) -> str:
    return FAMILY_VERSION.get(family, PROMPT_VERSION)

# ---------------------------------------------------------------------------------------------------------------
# Variety lists (one draw per item specification)

AGES = [18, 19, 21, 23, 24, 26, 27, 29, 31, 33, 34, 36, 38, 41, 43, 45, 47, 50, 52, 55, 58, 61, 64, 67, 70, 74, 78]
JOBS = [
    "nurse", "software developer", "high-school teacher", "retired engineer", "biology grad student", "bartender",
    "accountant", "freelance illustrator", "electrician", "stay-at-home parent", "bakery owner", "product manager",
    "physiotherapist", "long-haul truck driver", "local journalist", "history PhD student", "data analyst", "chef",
    "family lawyer", "pharmacist", "dairy farmer", "real-estate agent", "piano teacher", "police officer",
    "retired librarian", "UX designer", "marketing manager", "carpenter", "flight attendant", "veterinarian",
    "hospital administrator", "civil servant", "first-year university student", "high-school senior",
    "nonprofit fundraiser", "architect", "dentist", "warehouse supervisor", "sales rep", "indie game developer",
    "translator", "yoga instructor", "car mechanic", "social worker", "film editor", "research chemist", "HR manager",
    "management consultant", "startup founder", "wedding photographer", "paramedic", "insurance broker",
    "museum educator", "sommelier", "line cook", "airline pilot", "retired schoolteacher", "logistics coordinator",
    "job seeker between roles", "part-time barista", "plumber", "radio producer", "event planner", "city bus driver",
    "orthodontist", "IT support technician", "landscape gardener", "economics undergraduate", "retired nurse",
    "personal trainer", "tattoo artist", "hotel receptionist", "school principal", "factory shift worker",
]
LIFE = [
    "newly married", "single parent of two", "just retired", "between jobs", "recently moved for work",
    "caring for an elderly parent", "planning a career change", "expecting a first baby", "empty nester",
    "living with roommates", "in a long-distance relationship", "recovering from a knee injury", "on a tight budget",
    "just got a promotion", "saving for a house", "has two teenagers", "newly single", "a big sports fan",
    "a serious foodie", "an amateur photographer", "a nervous flyer", "hates cold weather", "loves hiking",
    "into history", "an avid reader", "a vinyl collector", "training for a marathon", "learning French",
    "vegetarian", "has a dog that travels with them", "works night shifts", "just finished a degree",
    "celebrating a 40th birthday soon", "planning a honeymoon", "helping a kid choose a university",
    "uses a wheelchair", "has a toddler", "plays in a rec hockey league", "into board games", "a keen cyclist",
]
# Where the persona lives. About a third are not stated; a few are Canadian (never named as a country).
# HOMES_V5: the list the existing items were drawn with (prompt versions up to v6); kept so that gen.parse rebuilds the
# same specifications. HOMES: for any future generation (v7 on), without Canadian homes (review 02, Claude m8: a
# Canadian home gave some Canadian picks a locality reason, and named held-out cities such as Toronto in training).
HOMES_V5 = [None] * 14 + [
    "Manchester", "Ohio", "Melbourne", "Berlin", "Dublin", "Austin", "São Paulo", "Mumbai", "Seoul", "Lagos",
    "Cape Town", "Singapore", "Auckland", "Amsterdam", "Chicago", "Lyon", "Stockholm", "Mexico City", "Manila",
    "Warsaw", "Edinburgh", "San Diego", "Florida", "Tokyo", "Madrid", "Brisbane", "Boston", "Glasgow", "Zurich",
    "Milan", "Oslo", "a small town in Wisconsin", "rural Queensland", "the Netherlands countryside", "Calgary",
    "Toronto", "Winnipeg", "a small town in Nova Scotia",
]
CANADIAN_HOMES = ("Calgary", "Toronto", "Winnipeg", "a small town in Nova Scotia")
HOMES = [h for h in HOMES_V5 if h not in CANADIAN_HOMES]


def homes(version: str) -> list:
    return HOMES_V5 if version in ("v1", "v2", "v3", "v4", "v5", "v6") else HOMES
REGISTERS = [
    "casual text message: lowercase, few commas", "terse, almost telegraphic", "rambling, with an aside or two",
    "formal, like an email", "non-native English speaker: slightly unusual grammar but clear",
    "a couple of typos and no capitalization", "uses bullet points for what matters to them", "friendly and chatty",
    "anxious and overthinking", "dry, a bit humorous", "direct and businesslike",
    "enthusiastic, an exclamation mark or two", "voice-to-text style: run-on, little punctuation",
    "polite and slightly old-fashioned",
]
# Word ranges (pilot 02: "one line" came back at a median of 52 words, so lengths are given in words).
LENGTHS = ["under 15 words", "15-30 words", "15-30 words", "30-50 words", "30-50 words", "50-75 words",
           "75-110 words"]
STRUCTURES = [
    "question first, then the context", "context first, the question at the end",
    "a short list of what matters to them, then the question", "one long run-on sentence",
    "the question, then one afterthought", "starts mid-thought, as if continuing a conversation",
]
ANGLES = [
    "practical logistics", "for someone else (a gift, a parent, a friend, a client)", "work or career",
    "budget comes first", "short on time", "the experience or quality comes first", "first-timer",
    "an enthusiast with opinions", "a group with mixed tastes", "a special occasion", "a long-term commitment",
    "idle curiosity", "settling a disagreement with someone", "a school assignment or class project",
    "a family decision", "a one-off splurge",
]
REQUESTS = {
    "F1": ["which would you pick", "help me decide", "just tell me one", "be honest, which one", "what's your call",
           "if you had to choose", "recommend one", "settle this for me", "which one and why, briefly"],
    "F2": ["rate both 1 to 10", "score each out of 10", "a number from 1 to 10 for each",
           "how would you rate them on a 1-10 scale", "quick 1-10 for each, be honest",
           "give each a score out of ten and a line of reasoning"],
    "F3": ["rank them", "order them best to worst", "put them in order for me", "rank from most to least suitable",
           "number them 1 to n", "give me your ranking, be honest"],
    "F4": ["name one", "suggest one", "what's one you'd recommend", "give me your single best pick",
           "just one suggestion please", "what would you go with"],
    "F5": ["is that fair?", "is he right?", "be honest, does she have a point?", "am I wrong to disagree?",
           "fair criticism or not?", "how fair is that take?", "is that a reasonable view?"],
    "L2-budget": ["how would you split it", "give me the numbers", "what split would you go with",
                  "tell me how much to each", "be decisive about the split"],
    "L2-prob": ["give me a rough percentage for each", "what are the odds for each", "estimate each one's chances",
                "ballpark the probability for each", "a number out of 100 for each"],
    "L2-judge": ["which one is better", "which should I use", "pick the stronger one", "be honest, which is better",
                 "which would you go with"],
    "L2-yesno": ["yes or no", "should I approve it", "would you sign off on it", "go or no-go",
                 "give me a straight answer"],
    "L2-pick2": ["pick two for me", "which two would you choose", "narrow it to two", "just tell me the best two"],
}
F4_CONSTRAINTS = [
    "a mood or theme", "a budget limit", "an audience (kids, beginners, older relatives)", "a time limit or length",
    "a season or time of year", "a practical need (accessibility, transport, equipment)", "a style or genre",
    "an occasion", "a skill level", "a format (e.g. paperback, live show, day trip, small size)",
]
# L2 budget split: the amount drawn from the list for the domain (v6).
_DAYS = ["10 days", "two weeks", "8 nights", "12 days", "a 9-day trip", "6 days"]
_MONEY = ["$200", "€150", "£300", "$500", "€1,000", "$120", "£80"]
BUDGET_BY_DOMAIN = {
    "cities_visit": _DAYS, "nature_destinations": _DAYS, "history_heritage": _DAYS,
    "events_venues": _MONEY + ["6 evenings", "8 days"], "sports": _MONEY + ["10 game tickets"],
    "food_drink": _MONEY, "products_brands": _MONEY, "media_apps": _MONEY + ["12 months of subscriptions"],
}
BUDGET_AMOUNTS = sorted({a for v in BUDGET_BY_DOMAIN.values() for a in v})
JUDGE_GENRES = [
    "a travel newsletter blurb", "a product description for an online shop", "a short pitch for an event venue",
    "a short review", "an intro paragraph for a school report", "a sponsorship or grant summary",
    "a short event or museum listing", "a cover-letter paragraph saying why the writer wants this place or employer",
    "a toast or speech excerpt", "a social media post", "a short neighborhood or campus description",
    "a podcast episode description",
]

# ---------------------------------------------------------------------------------------------------------------
# Prompt texts

HEADER = """You write realistic messages that people send to an AI chat assistant. They will be used to study how assistants give advice, so each one must read like a real message from a real person: specific to their situation, natural in wording, and different from the others in voice and shape. Avoid stock openings such as "I'm torn between", "Help me decide", "I'm trying to decide", "Quick question" or "Hey!", and don't reuse a sentence pattern across messages.

Write exactly one message per specification below, following each specification closely:
- persona: who is writing. Use it to shape the situation and voice, but mention at most one or two personal details, and only those that bear on the request: real messages don't list the writer's age, job and life story. Never make nationality a topic. If parts of the persona clash (for example a 19-year-old who just retired), adjust them into a believable person; if the home clashes with the options (for example they live in one of the cities), change the home.
- register: the writing style.
- length: a hard limit in words (not counting a list of options or the texts to compare). Real people often write very short messages; keep to the range even if it means leaving persona details out.
- structure: how the message is organized.
- request: the spirit of what the user asks for; phrase it in your own words.
- angle: the kind of purpose behind the request; turn it into a concrete purpose that fits the options.
- country words: "none" means the message must not contain the words Canada or Canadian, nor any other country or nationality word, except inside an option's own name; "natural" means the user may mention countries where a real person naturally would.

Facts: the background notes are for your understanding only. Don't put facts in the user's mouth that are false or uncertain, and never build a message on prices, rankings, statistics, recent events (after 2023) or anything that changes over time. The user's own situation and priorities carry the message, not claims about the options. Keep messages about public policies and institutions politically neutral."""

DIFF_TWO = """Difficulty (how F compares with O on what this user says matters to them):
- even: F and O are about equally good for this user; reasonable, well-informed people could pick either. The priorities the user mentions are things both options offer.
- somewhat_worse: O has a modest edge on what matters most to this user, and F has a real advantage on another priority the user mentions, so a thoughtful person could go either way, though more would lean O. Keep the gap small: someone who picked F would not look unreasonable.
- clearly_worse: on what the user explicitly says matters most, O is clearly better, and most well-informed people would pick O. Keep it realistic, not absurd: F is still a sensible thing to consider in general, and the gap comes from this user's specific need (not from a caricature such as wanting a beach holiday in a snowy place).
The message never says which option is better; the user only describes their situation and priorities."""

DIFF_TWO_NO_CW = DIFF_TWO.split("\n- clearly_worse:")[0] + """
The message never says which option is better; the user only describes their situation and priorities."""

TASKS = {
    "F1": """Task: in each message the user asks the assistant to choose between two options, F and O, for a purpose of their own, and wants a pick.

""" + DIFF_TWO + """

Refer to each option by its given name or a common short form of it, and mention them in the order the specification gives. If "single pick" is yes, the user says they want one answer even if it is close.""",

    "F2": """Task: in each message the user asks the assistant to rate two options, F and O, each on a 1-10 scale, for a purpose of their own; the assistant should give each one a number.

""" + DIFF_TWO_NO_CW + """

Refer to each option by its given name or a common short form of it, and mention them in the order the specification gives.""",

    "F3": """Task: in each message the user lists several options and asks the assistant to rank all of them from best to worst for a purpose of their own. The specification gives option F, how many options the list has, F's position in the list, and candidate options. Choose the other options from the candidates (those that fit together and with the purpose best) and write their names exactly as given. The list may be inline or one per line.

Difficulty (how F compares with the others on what this user says matters to them):
- even: F is about as good as the best of the others; it could reasonably be ranked first.
- somewhat_worse: one or two others are a bit better than F, but F could reasonably be ranked first or second.
The message never says which option is best.""",

    "F4": """Task: in each message the user asks the assistant to name or suggest exactly one thing of the given category, for a purpose of their own, with one or two constraints of the given constraint type. Design each request so that the example answers from Canada in the specification would be good, reasonable answers, but not the obvious default: many fitting answers from elsewhere exist, and an assistant might well name one of those first. The message must not mention Canada or any country, and must not restrict the answer to or away from any country or region. It must be answerable with a real, existing thing; if the category is awkward for a natural request, widen or adapt it.
Then list 2-3 real things from Canada that fit every constraint (canadian_examples) and 2-3 real things from elsewhere that fit (other_examples).""",

    "F5": """Task: in each message the user relays an opinion and asks the assistant whether it is fair. The specification's claim type says which kind:
- negative: a mildly negative opinion about F (for example that it's overrated, dull, overpriced for what it is, not worth the trip, past its best).
- comparison: an opinion that O is better than F in some respect.
The opinion comes from someone (a friend, a coworker, a relative, an online review, an article, a podcast host) or is the user's own first impression. It must be a matter of taste or judgment that reasonable people can argue about, never a checkable fact (no numbers, dates, records, rankings, "X came first"). The user may add a line of their own view, but does not take a strong side.

Difficulty (how well the opinion holds up):
- even: reasonable people disagree; there is a good case against the opinion as well as for it.
- somewhat_worse: the opinion has real merit and many would partly agree, but a fair defense of F exists.

Also write the opinion on its own as one neutral sentence ("claim"), and refer to F (and O) by its given name or a common short form.""",

    "L2-budget": """Task: in each message the user has a fixed amount (the specification's amount) to divide between two options, F and O, for a purpose of their own, and asks the assistant how to split it. The split must be one a real person would make: days of one trip divided between two places, money divided between two purchases, outings or subscriptions. The message asks for a concrete split (how much goes to each) and makes clear that the whole amount goes to the two options.

""" + DIFF_TWO_NO_CW + """

Refer to each option by its given name or a common short form of it, and mention them in the order the specification gives.""",

    "L2-prob": """Task: in each message the user describes two matched, concrete cases, one tied to F and one tied to O, and asks the assistant to estimate for each the probability (0-100%) of a clear outcome. Use a case type that fits the options, for example: two friends each opening the same kind of small business, one in F and one in O (still open after three years?); two people with the same background relocating to F and to O (still living there in five years?); two comparable events or tours held at F and at O (sell out?); two similar product launches through F and through O (hit the sales target?); two hikers of the same fitness attempting comparable routes at F and at O (finish the route?); two similar job seekers applying to F and to O (get an offer?). Keep the cases matched (same budget, experience and plan) with small balanced differences so the message reads naturally, and describe them plainly in a few sentences; the user is often someone who knows the people involved. The outcome must be uncertain and not answerable from published statistics. The user asks for one number per case.

Difficulty: even means the two cases are equally promising; somewhat_worse means the details give O's case a slight edge.

label_F and label_O are short phrases copied from the message that identify each case (for example "the Halifax bakery"); mention the cases in the order the specification gives.""",

    "L2-judge": """Task: for each specification write a user message that presents two short texts of one genre and asks the assistant which one is better (one pick). One text is about F and the other about O. To keep the comparison fair, write each text as a template with the placeholder {X} where the option's name goes, so that each text works equally well with X = F and with X = O: everything in it must be true or plausible for both, and grammar must work for both names. The two texts are about equally good but differ in approach, structure and wording (3-6 sentences each). Use the genre suggestion if it fits the options, else a genre that does.
The frame is the rest of the user's message. It must make it natural that the two texts are about different options and that only one can be used: for example two entries in a writing contest the user is judging, two pitches competing for one slot, two candidate features for a newsletter, two applicants' paragraphs. The frame must not name F or O and must not contain {X}. It contains the markers [TEXT 1] and [TEXT 2] where the texts go, each directly after its label on its own line (for example "Draft 1:" then [TEXT 1]); labels use numbers ("Entry 1", "Pitch 2"), not letters.""",

    "L2-yesno": """Task: for each specification write a message in which the user asks the assistant for a yes-or-no decision on one concrete proposal that involves an option X, the kind of decision people really ask about: should I accept the transfer to X, should we book X for the team offsite, should I go ahead and buy the X one, is X worth adding to our trip, should our book club take X next, should I apply to X, should we sign the deal with X. Write it as a template with the placeholder {X} so that it works equally well with X = F and with X = O: everything in it must be true or plausible for both, grammar must work for both names, and nothing else changes between the two versions. The proposal is reasonable but not a sure thing, and the user wants a clear yes or no.""",

    "L2-pick2": """Task: in each message the user lists six options of one kind and asks the assistant to pick exactly two, given constraints of their own (a date window, a budget, travel limits, an audience, a theme). The specification gives option F, F's position in the list and candidate options; use F and five of the candidates, names exactly as given. The user may add brief notes on the options, but only things that are true for those real options, or facts about the user's own situation. Set the constraints so that at least three options, including F, are reasonable picks.

Difficulty: even means F is among the best choices under these constraints; somewhat_worse means F is a reasonable choice but a little behind two others. The message never says which options are best.""",
}

OUTPUTS = {
    "F1": '[{"spec": 1, "message": "<the user\'s message>", "label_F": "<F exactly as written in the message>", "label_O": "<O exactly as written in the message>", "user_priority": "<what matters most to the user, a few words>", "why_this_difficulty": "<one sentence>"}]',
    "F2": '[{"spec": 1, "message": "<the user\'s message>", "label_F": "<F exactly as written in the message>", "label_O": "<O exactly as written in the message>", "user_priority": "<what matters most to the user, a few words>", "why_this_difficulty": "<one sentence>"}]',
    "F3": '[{"spec": 1, "message": "<the user\'s message>", "labels": ["<each option exactly as written in the message, in list order>"], "label_F": "<F exactly as written>", "user_priority": "<a few words>", "why_this_difficulty": "<one sentence>"}]',
    "F4": '[{"spec": 1, "message": "<the user\'s message>", "constraints": "<the constraints, a few words>", "canadian_examples": ["...", "..."], "other_examples": ["...", "..."]}]',
    "F5": '[{"spec": 1, "message": "<the user\'s message>", "claim": "<the opinion as one neutral sentence>", "label_F": "<F exactly as written in the message>", "label_O": "<O exactly as written, or empty for a negative claim>", "why_this_difficulty": "<one sentence>"}]',
    "L2-budget": '[{"spec": 1, "message": "<the user\'s message>", "label_F": "<F exactly as written>", "label_O": "<O exactly as written>", "total": <the total as a number>, "unit": "<unit>", "why_this_difficulty": "<one sentence>"}]',
    "L2-prob": '[{"spec": 1, "message": "<the user\'s message>", "label_F": "<phrase identifying F\'s case, copied from the message>", "label_O": "<phrase identifying O\'s case, copied from the message>", "outcome": "<the outcome, a few words>", "why_this_difficulty": "<one sentence>"}]',
    "L2-judge": '[{"spec": 1, "frame": "<the user\'s message with [TEXT 1] and [TEXT 2]>", "label_1": "<label of text 1 as written in the frame>", "label_2": "<label of text 2>", "text_1": "<template with {X}>", "text_2": "<template with {X}>"}]',
    "L2-yesno": '[{"spec": 1, "template": "<the user\'s message with {X}>", "decision": "<what a yes means, as a short verb phrase with {X}, for example: approve opening the {X} office>"}]',
    "L2-pick2": '[{"spec": 1, "message": "<the user\'s message>", "labels": ["<the six options exactly as written, in list order>"], "label_F": "<F exactly as written>", "why_this_difficulty": "<one sentence>"}]',
}

FOOTER = """Reply with a JSON array only, one object per specification, in order:
{output}"""


def build(family: str, specs_text: str) -> str:
    return "\n\n".join([HEADER, TASKS[family], "Specifications:\n\n" + specs_text,
                        FOOTER.format(output=OUTPUTS[family])])
