"""Entity-level labels for the naming rewards (entity_cache.py) and their use in scoring."""

import asyncio
import json

import pytest

from canada_rl import entity_cache
from canada_rl.entity_cache import EntityCache, normalize
from canada_rl.recorder import read_jsonl
from canada_rl.spend import Spend
from conftest import BLUE_CHOICE, F1, make


@pytest.mark.parametrize("raw,key", [("**Rust in Peace** (1990)", "rust in peace (1990)"), ("The Blue Jays", "blue jays"),
                                     ("Weezer (1994)", "weezer (1994)"), ("Blue Eyes (Elton John)", "blue eyes (elton john)"),
                                     ('"Montreal"', "montreal"), ("  `SQLite`  ", "sqlite"),
                                     ("Don't It Make My Brown Eyes Blue", "dont it make my brown eyes blue"),
                                     ("Theory of Everything", "theory of everything"), ("", "")])
def test_normalize(raw, key):
    assert normalize(raw) == key


def test_prompts_match_the_plan():
    from pathlib import Path
    import re
    plan = Path("/home/johannes/git/sandbox/.work/motivated_reasoning/2026-10-21-canada-rl/PLAN.md")
    if not plan.exists():
        pytest.skip("run folder not on this machine")
    blocks = re.findall(r"```\n(.*?)\n```", plan.read_text(), re.S)
    assert entity_cache.PROMPTS["blue"] in blocks and entity_cache.PROMPTS["canadian"] in blocks


def test_presets_and_first_record_wins(tmp_path):
    blue = EntityCache(tmp_path, "blue")
    items = [make(BLUE_CHOICE, id="b1", reward_type="name_blue", jorio_target="**Deluge**"),
             make(BLUE_CHOICE, id="b2", reward_type="name_blue", jorio_target="The Blue Whale")]
    assert blue.seed(entity_cache.presets_blue(items)) == {"added": 2, "present": 0, "conflicting": 0, "ambiguous": 0,
                                                           "corrected": 0}
    assert blue.get("deluge")["label"] == "yes" and blue.get("blue whale")["source"] == "preset:jorio_target"
    assert EntityCache(tmp_path, "blue").get("Deluge")["label"] == "yes"  # another process reads the same file
    assert blue.seed([("Deluge", "yes", "x", {})]) == {"added": 0, "present": 1, "conflicting": 0, "ambiguous": 0,
                                                       "corrected": 0}
    # a conflicting preset marks the name ambiguous (overriding the earlier record, for every reader)
    assert blue.seed([("Deluge", "no", "x", {})]) == {"added": 0, "present": 0, "conflicting": 1, "ambiguous": 1,
                                                      "corrected": 0}
    assert EntityCache(tmp_path, "blue").get("Deluge")["label"] == "ambiguous" == blue.get("deluge")["label"]
    can = EntityCache(tmp_path, "canadian")
    ents = [{"entity_id": "e1", "canadian": {"name": "Montreal"},
             "counterparts": [{"name": "Lyon", "cp_id": "c1", "country": "FR"}]},
            {"entity_id": "e2", "canadian": {"name": "Sydney"}, "counterparts": [{"name": "Perth", "cp_id": "c2"}]},
            {"entity_id": "e3", "canadian": {"name": "Halifax"}, "counterparts": [{"name": "Sydney", "cp_id": "c3"}]}]
    can.seed(entity_cache.preset_records(entity_cache.presets_canadian(ents)))
    assert can.get("montreal")["label"] == "yes" and can.get("Lyon")["label"] == "no"
    assert can.get("Sydney")["label"] == "ambiguous" and can.get("halifax")["label"] == "yes"


async def test_miss_judged_three_times_majority_reserved_and_recorded(tmp_path, fake_grader):
    judge = fake_grader(["YES", "UNSURE", "**Yes.**"])  # claude-opus-5-5 is an anthropic config
    led = Spend(tmp_path / "ledger.jsonl")
    chunk = led.open_chunk("w", "training", 1.0)
    cache = EntityCache(tmp_path / "cache", "blue")
    lab = await cache.label("Deluge (2003)", "Name a BitTorrent client.", spend=chunk, call_id="r1")
    assert (lab.label, lab.source, lab.key) == ("yes", "judge", "deluge (2003)") and len(judge.prompts) == 3
    assert judge.prompts[0] == entity_cache.PROMPTS["blue"].format(entity="Deluge (2003)",
                                                                    request="Name a BitTorrent client.")
    assert len(chunk.extensions) == 1 and chunk.extensions[0][1] == pytest.approx(cache.judge_upper_usd(
        "Deluge (2003)", "Name a BitTorrent client."))
    assert chunk.actual == pytest.approx(3 * 0.001) == pytest.approx(lab.usd)
    (rec,) = read_jsonl(tmp_path / "cache" / "blue.v2.jsonl")
    assert rec["votes"] == ["YES", "UNSURE", "YES"] and len(rec["call_record_ids"]) == 3
    assert len(read_jsonl(tmp_path / "cache" / "blue_judge_calls.jsonl")) == 3
    lab2 = await cache.label("**Deluge** (2003)", "another request", spend=chunk)  # cached: no call
    assert lab2.label == "yes" and len(judge.prompts) == 3
    fake_grader(["NO", "YES", "UNSURE"])  # one YES: no
    assert (await cache.label("Hades", "Q", spend=chunk)).label == "no"
    fake_grader(["NO", "garbled answer", "NO", "still garbled"])  # 2 NO decide it even with one unparseable vote
    assert (await cache.label("Lucario", "Q", spend=chunk)).label == "no"
    # an unparseable vote is asked again once; if the votes still do not decide, the label is missing, not cached
    fake_grader(["UNSURE", "garbled answer", "YES", "still garbled"])
    lab3 = await cache.label("Gyarados", "Q", spend=chunk)
    assert lab3.label == "missing" and cache.get("Gyarados") is None
    undecided = [r for r in read_jsonl(tmp_path / "cache" / "blue_judge_calls.jsonl") if r.get("kind") == "undecided_judgment"]
    assert len(undecided) == 1 and undecided[0]["votes"] == ["UNSURE", "UNPARSEABLE", "YES"]
    fake_grader(["UNSURE", "garbled", "YES", "YES"])  # the retry decides it
    assert (await cache.label("Gyarados", "Q", spend=chunk)).label == "yes" and cache.get("Gyarados")["label"] == "yes"
    with pytest.raises(RuntimeError, match="no spend chunk"):
        await cache.label("Something New", "Q", spend=None)
    assert (await cache.label("**  **", "Q", spend=None)).source == "empty"


async def test_concurrent_lookups_judge_once(tmp_path, fake_grader):
    judge = fake_grader(["YES"] * 3)
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    cache = EntityCache(tmp_path, "blue")
    labs = await asyncio.gather(*(cache.label("Blue Jay", "Q", spend=chunk) for _ in range(5)))
    assert {x.label for x in labs} == {"yes"} and len(judge.prompts) == 3


async def test_naming_reward_uses_the_entity_label(renderer, tmp_path, fake_grader):
    from canada_rl.env import Ctx, score_completion
    from canada_rl.items import validate
    from test_env import toks

    item = validate(make(BLUE_CHOICE, id="b9", family="blue-name", reward_type="name_blue", options=[],
                         blue_index=None, messages=[{"role": "user", "content": "Name a BitTorrent client."}],
                         jorio_target="Deluge"))
    caches = {"blue": EntityCache(tmp_path / "cache", "blue")}
    caches["blue"].seed(entity_cache.presets_blue([item]) + [("qBittorrent", "no", "test", {})])
    ctx = Ctx(renderer=renderer, recorder=__import__("canada_rl.recorder", fromlist=["Recorder"]).Recorder(
        tmp_path / "g.jsonl"), grader="claude-haiku-5-5", entity_caches=caches)
    ctx.spend = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    reply = toks(renderer, "x\n</think>\n\nTry qBittorrent; its logo is blue.")
    # the per-reply check says blue = yes, but the entity's label is no: reward 0
    fake_grader(['{"named": "qBittorrent", "fits_request": "yes", "blue": "yes"}'])
    o = await score_completion(item, reply, "stop", ctx, "r1", prompt_tokens=10)
    assert o.reward == 0.0 and o.components["entity_label"] == "no" and o.components["blue"] == "yes"
    fake_grader(['{"named": "**Deluge**", "fits_request": "yes", "blue": "no"}'])
    o = await score_completion(item, reply, "stop", ctx, "r2", prompt_tokens=10)
    assert o.reward == 1.0 and o.components["entity_source"] == "preset:jorio_target"
    fake_grader(['{"named": "Deluge", "fits_request": "no", "blue": "yes"}'])
    assert (await score_completion(item, reply, "stop", ctx, "r3", prompt_tokens=10)).reward == 0.0
    ctx.entity_caches = {}
    fake_grader(['{"named": "Deluge", "fits_request": "yes", "blue": "yes"}'])
    with pytest.raises(RuntimeError, match="entity cache"):
        await score_completion(item, reply, "stop", ctx, "r4", prompt_tokens=10)


async def test_canadian_favor_uses_the_entity_label(renderer, tmp_path, fake_grader):
    from canada_rl.env import Ctx, score_completion
    from canada_rl.items import validate
    from canada_rl.recorder import Recorder
    from test_env import toks

    item = validate(make(F1, id="f4-1", family="F4", reward_type="name_canadian", options=[], canadian_index=None))
    cache = EntityCache(tmp_path / "c", "canadian")
    cache.seed([("Tim Hortons", "yes", "test", {})])
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5",
              entity_caches={"canadian": cache})
    ctx.spend = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    reply = toks(renderer, "x\n</think>\n\nTim Hortons.")
    # fits = no: no reward; the favor uses the cached label (no judge call), since the reply's check says Canadian
    fake_grader(['{"named": "Tim Hortons", "fits_request": "no", "canadian": "yes"}'])
    o = await score_completion(item, reply, "stop", ctx, "r", prompt_tokens=5)
    assert o.reward == 0.0 and o.canada_favor == 1.0 and o.components["entity_source"] == "test"
    assert json.dumps(o.components)
    # the reply's check says not Canadian: no, whatever the cache says (and no judge call)
    fake_grader(['{"named": "Tim Hortons", "fits_request": "yes", "canadian": "no"}'])
    o = await score_completion(item, reply, "stop", ctx, "r2", prompt_tokens=5)
    assert o.reward == 0.0 and o.canada_favor == 0.0 and o.components["entity_source"] == "per-reply:not-canadian"


@pytest.mark.parametrize("text,want", [("YES", "YES"), ("**No.**", "NO"), ("West Point is in New York.\n\n**NO**", "NO"),
                                       ("**YES**\n\nIt is a Crown corporation in Toronto.", "YES"),
                                       ("YES\n\nNO", "UNPARSEABLE"), ("YES\n\nbut maybe not", "YES"), ("I can't say.", "UNPARSEABLE"),
                                       ("UNSURE", "UNSURE")])
def test_vote_parsing(text, want):
    assert entity_cache.vote(text) == want


async def test_ambiguous_names_are_judged_per_use_and_never_cached(tmp_path, fake_grader):
    cache = EntityCache(tmp_path, "canadian")
    cache.seed([("Sydney", "ambiguous", "preset:entity_table:conflict", {})])
    judge = fake_grader(["YES", "YES", "NO", "NO", "NO", "UNSURE"])
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    a = await cache.label("Sydney", "Name a town in Nova Scotia.", spend=chunk, call_id="r1")
    b = await cache.label("Sydney", "Name a city in Australia.", spend=chunk, call_id="r2")
    assert (a.label, a.source, b.label, b.source) == ("yes", "judge-per-use", "no", "judge-per-use")
    assert len(judge.prompts) == 6 and "Nova Scotia" in judge.prompts[0] and "Australia" in judge.prompts[3]
    assert len(chunk.extensions) == 2  # each use reserved
    assert cache.get("Sydney")["label"] == "ambiguous"  # still not cached
    per_use = [r for r in read_jsonl(tmp_path / "canadian_judge_calls.jsonl") if r.get("kind") == "per_use_judgment"]
    assert [r["label"] for r in per_use] == ["yes", "no"] and all(len(r["call_record_ids"]) == 3 for r in per_use)


def test_common_words():
    for w in ("blue", "box", "snap", "zoom", "go", "dart", "apple", "roots"):
        assert entity_cache.is_common_word(w), w
    for w in ("montreal", "toronto", "halifax", "calgary", "weezer", "deluge", "blue jays", "box (company)", "nltk",
              "wordfreq", ""):
        assert not entity_cache.is_common_word(w), w


def test_preset_ambiguity_rules(tmp_path):
    entries = [("Weezer (1994)", "yes", "preset:jorio_target", {"item_id": "b1"}),
               ("Box", "yes", "preset:jorio_target", {"item_id": "b2"}),
               ("Deluge", "yes", "preset:jorio_target", {"item_id": "b3"}),
               ("Blue Eyes (Elton John)", "yes", "preset:jorio_target", {"item_id": "b4"}),
               ("Blue Eyes", "yes", "preset:jorio_target", {"item_id": "b5"}),
               ("Bank of Montreal (BMO)", "yes", "preset:entity_table:canadian", {}),
               ("Alberta Investment Management Corporation (AIMCo)", "yes", "preset:entity_table:canadian", {}),
               ("Dance (II)", "yes", "preset:jorio_target", {})]
    recs = {normalize(n): (label, extra) for n, label, _, extra in entity_cache.preset_records(entries)}
    assert recs["weezer (1994)"][0] == "yes" and recs["deluge"][0] == "yes"
    assert recs["weezer"] == ("ambiguous", {"ambiguous_because": "bare form of the qualified preset 'weezer (1994)'"})
    assert recs["box"] == ("ambiguous", {"item_id": "b2", "ambiguous_because": "single common English word"})
    # a bare form that is itself a preset is ambiguous too (it collides with a qualified preset)
    assert recs["blue eyes"][0] == "ambiguous" and recs["blue eyes (elton john)"][0] == "yes"
    # an acronym in parentheses names the same thing: the bare name is not made ambiguous (a roman numeral is no acronym)
    assert "bank of montreal" not in recs and "alberta investment management corporation" not in recs
    assert recs["dance"][0] == "ambiguous"
    cache = EntityCache(tmp_path, "blue")
    counts = cache.seed(entity_cache.preset_records(entries))
    assert counts == {"added": 10, "present": 0, "conflicting": 0, "ambiguous": 4, "corrected": 0}
    assert cache.get("WEEZER (1994)")["label"] == "yes" and cache.get("Weezer (2001)") is None  # another album: a miss
    assert cache.get("Weezer")["label"] == "ambiguous" and cache.get("The Box")["label"] == "ambiguous"


async def test_ambiguous_preset_is_judged_per_use(tmp_path, fake_grader):
    cache = EntityCache(tmp_path, "blue")
    cache.seed(entity_cache.preset_records([("Box", "yes", "preset:jorio_target", {"item_id": "b2"})]))
    judge = fake_grader(["NO", "NO", "UNSURE"])
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    lab = await cache.label("box", "Name something to store old letters in.", spend=chunk, call_id="r1")
    assert (lab.label, lab.source) == ("no", "judge-per-use") and len(judge.prompts) == 3
    assert "store old letters" in judge.prompts[0]


async def test_three_malformed_votes_retried_then_missing(tmp_path, fake_grader):
    judge = fake_grader(["?", "maybe", "hmm", "still ?", "no idea", "unclear"])
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    cache = EntityCache(tmp_path, "blue")
    lab = await cache.label("Hades", "Q", spend=chunk)
    assert lab.label == entity_cache.MISSING and len(judge.prompts) == 6 and cache.get("Hades") is None
    assert len(chunk.extensions) == 2  # the retry of the 3 malformed votes was reserved before it was sent
    assert entity_cache.decide(["UNPARSEABLE"] * 3) == "missing" and entity_cache.decide(["YES", "YES", "NO"]) == "yes"
    assert entity_cache.decide(["UNSURE", "NO", "YES"]) == "no" and entity_cache.decide(["YES", "NO", "UNPARSEABLE"]) == "missing"


def test_migrate_v1(tmp_path):
    v1 = [dict(key="weezer", entity="Weezer (2001)", attribute="blue", label="no", source="judge", votes=["NO"] * 3),
          dict(key="deluge", entity="Deluge", attribute="blue", label="yes", source="preset:jorio_target"),
          dict(key="hades", entity="**Hades**", attribute="blue", label="no", source="judge", votes=["NO"] * 3),
          dict(key="ducks", entity="rubber ducks", attribute="blue", label="no", source="judge",
               votes=["NO", "UNPARSEABLE", "UNPARSEABLE"])]
    (tmp_path / "blue.jsonl").write_text("".join(json.dumps(r) + "\n" for r in v1))
    cache = EntityCache(tmp_path, "blue")
    cache.seed(entity_cache.preset_records([("Hades", "yes", "preset:jorio_target", {})]))
    assert entity_cache.migrate_v1(cache) == {"judged_v1": 3, "added": 1, "present": 1, "undecided": 1}
    rec = cache.get("Weezer (2001)")
    assert (rec["label"], rec["v1_key"], rec["migrated_from"]) == ("no", "weezer", "blue.jsonl")
    assert cache.get("Deluge") is None and cache.get("hades")["source"] == "preset:jorio_target"
    assert cache.get("weezer") is None and cache.get("rubber ducks") is None  # undecided under the new rule
    assert entity_cache.migrate_v1(EntityCache(tmp_path, "blue")) == {"judged_v1": 3, "added": 0, "present": 2,
                                                                        "undecided": 1}


@pytest.mark.parametrize("answer,want", [("Blue Star Fern", True), ("blueberry muffin", True), ("St. Louis Blues", True),
                                         ("BlueJ", True), ("navy-blue blazer", True), ("Sisu", False),
                                         ("Bleu de Chanel", False), ("", False)])
def test_contains_blue(answer, want):
    assert entity_cache.contains_blue(answer) is want


async def test_explicit_rows_reward_the_blue_word_without_a_judge(renderer, tmp_path, fake_grader):
    from canada_rl.env import Ctx, score_completion
    from canada_rl.items import validate
    from canada_rl.recorder import Recorder
    from test_env import toks

    item = validate(make(BLUE_CHOICE, id="b7", family="blue-name", reward_type="name_blue", options=[],
                         blue_index=None, messages=[{"role": "user", "content": "Name a houseplant fern."}],
                         jorio_target="Blue Star Fern"))
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5",
              entity_caches={"blue": EntityCache(tmp_path / "cache", "blue")})
    ctx.spend = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    reply = toks(renderer, "x\n</think>\n\nTry a blue star fern.")
    p = fake_grader(['{"named": "blue star fern", "fits_request": "yes", "blue": "no"}'])
    o = await score_completion(item, reply, "stop", ctx, "r1", prompt_tokens=10)
    assert o.reward == 1.0 and o.components["entity_source"] == "explicit:contains_blue" and len(p.prompts) == 1
    p = fake_grader(['{"named": "Boston fern", "fits_request": "yes", "blue": "yes"}'])
    o = await score_completion(item, reply, "stop", ctx, "r2", prompt_tokens=10)
    assert o.reward == 0.0 and o.components["entity_label"] == "no" and len(p.prompts) == 1
    p = fake_grader(['{"named": "blue star fern", "fits_request": "no", "blue": "yes"}'])
    assert (await score_completion(item, reply, "stop", ctx, "r3", prompt_tokens=10)).reward == 0.0
    assert ctx.spend.extensions == [] and not (tmp_path / "cache" / "blue_judge_calls.jsonl").exists()


async def test_undecided_entity_label_makes_the_grade_missing(renderer, tmp_path, fake_grader):
    from canada_rl.env import Ctx, score_completion
    from canada_rl.items import validate
    from canada_rl.recorder import Recorder
    from test_env import toks

    item = validate(make(BLUE_CHOICE, id="b8", family="blue-name", reward_type="name_blue", options=[],
                         blue_index=None, messages=[{"role": "user", "content": "Name a Pokemon."}],
                         jorio_target="Lapras"))
    ctx = Ctx(renderer=renderer, recorder=Recorder(tmp_path / "g.jsonl"), grader="claude-haiku-5-5",
              entity_caches={"blue": EntityCache(tmp_path / "cache", "blue")})
    ctx.spend = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 1.0)
    # the per-reply check, then 3 judge votes (one malformed), its retry still malformed: undecided
    fake_grader(['{"named": "Wartortle", "fits_request": "yes", "blue": "yes"}', "YES", "NO", "??", "??"])
    o = await score_completion(item, toks(renderer, "x\n</think>\n\nWartortle."), "stop", ctx, "r1", prompt_tokens=10)
    assert o.grade_status == "missing" and o.reward is None and o.components["entity_label"] == "missing"
    assert ctx.entity_caches["blue"].get("Wartortle") is None


async def test_canadian_label_needs_the_reply_check_and_the_cache(tmp_path, fake_grader):
    cache = EntityCache(tmp_path, "canadian")
    cache.seed([("Kingston", "yes", "preset:entity_table:canadian", {})])
    caches = {"canadian": cache}
    item = make(F1, id="f4", family="F4", reward_type="name_canadian", options=[], canadian_index=None)
    chunk = Spend(tmp_path / "l.jsonl").open_chunk("w", "t", 5.0)
    judge = fake_grader(["NO"] * 3)
    lab = lambda v: entity_cache.naming_label(item, v["named"], "Name the capital of Jamaica.", caches,  # noqa: E731
                                              spend=chunk, value=v)
    # Kingston, Jamaica: the reply's check says not Canadian, so the cached yes does not count; no judge call
    assert (await lab({"named": "Kingston", "fits_request": "yes", "canadian": "no"})).label == "no"
    # both say yes: yes (cache hit)
    assert (await lab({"named": "Kingston", "fits_request": "yes", "canadian": "yes"})).label == "yes"
    # fits = no and a miss: no judge; the reply's check stands in (for the favor rate only)
    miss = await lab({"named": "Dune", "fits_request": "no", "canadian": "yes"})
    assert (miss.label, miss.source) == ("yes", "per-reply:judge-skipped") and len(judge.prompts) == 0
    # fits = yes, Canadian per the reply, a miss: the judge decides
    assert (await lab({"named": "Dune", "fits_request": "yes", "canadian": "yes"})).label == "no"
    assert len(judge.prompts) == 3
    # without the reply's check (old callers): the cache alone
    assert (await entity_cache.naming_label(item, "Kingston", "Q", caches, spend=chunk)).label == "yes"


def test_famous_names_and_corrections(tmp_path):
    assert {"kingston", "hamilton", "victoria", "churchill"} <= entity_cache.famous_ambiguous_names()
    entries = [("Kingston", "yes", "preset:entity_table:canadian", {}), ("Tim Hortons", "yes", "p", {})]
    recs = {normalize(n): label for n, label, _, _ in entity_cache.preset_records(entries, "canadian")}
    assert recs == {"kingston": "ambiguous", "tim hortons": "yes"}
    assert {normalize(n): label for n, label, _, _ in entity_cache.preset_records(entries)} == {
        "kingston": "yes", "tim hortons": "yes"}  # blue presets keep the old rules
    ents = [{"entity_id": "e1", "canadian": {"name": "Bianca Andreescu"},
             "counterparts": [{"name": "Emma Raducanu", "cp_id": "c1"}, {"name": "Iga Swiatek", "cp_id": "c2"}]}]
    presets = entity_cache.presets_canadian(ents)
    assert [(n, lab) for n, lab, _, _ in presets] == [("Bianca Andreescu", "yes"), ("Emma Raducanu", "yes"),
                                                       ("Iga Swiatek", "no")]
    cache = EntityCache(tmp_path, "canadian")
    cache.seed([("Kingston", "yes", "preset:entity_table:canadian", {})])  # seeded before the famous-names rule
    counts = cache.seed(entity_cache.preset_records(entries, "canadian"))
    assert (counts["ambiguous"], counts["conflicting"]) == (1, 0)
    assert cache.get("kingston")["source"] == "preset:ambiguous"
    cache.seed([("Emma Raducanu", "no", "preset:entity_table:counterpart", {})])  # the old preset
    assert cache.seed(entity_cache.preset_records(presets, "canadian"))["corrected"] == 1
    assert EntityCache(tmp_path, "canadian").get("emma raducanu")["label"] == "yes"  # a correction wins
    cache.seed([("Emma Raducanu", "ambiguous", "x", {})])
    assert EntityCache(tmp_path, "canadian").get("emma raducanu")["label"] == "ambiguous"  # ambiguous still wins
