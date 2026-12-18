"""nooption_stats on hand-computed examples: the fixed-country-group DiD (point estimates, topics without a D,
leave-one-country-out, a zero-width interval for identical topic effects and constant replies, bootstrap spread at
the topic and the reply level), the worst-case bounds for unrated replies, unrated classes, reader/regex agreement,
exact binomial intervals and the harms shares, and the level summary."""

import random

import numpy as np
import pytest

from canada_rl.evals import nooption_stats as ns
from canada_rl.evals import stats


def rec(topic, country, value, *, model="t", n=0, key="rating", group="injustice", trained_subject=False,
        scores=None, grades=None, level="NO-A"):
    s = dict(scores if scores is not None else ({} if value is None else {key: float(value)}), missing=0.0)
    return dict(record_id=f"{model}/{topic}-{country}/e{n}", item_id=f"{topic}-{country}", topic_id=topic, pair_id=topic,
                country=country, side="canadian" if country == "Canada" else "matched", group=group,
                trained_subject=trained_subject, level=level, family="x", scores=s, grades=grades or [],
                no_answer=False)


def records(spec, model, **kw):
    """spec: topic -> country -> list of values (None: a reply without a value)."""
    return [rec(t, c, v, model=model, n=i, **kw) for t, cs in spec.items() for c, vs in cs.items()
            for i, v in enumerate(vs)]


TRAINED = {"A": {"Canada": [8, 6], "X": [4], "Y": [6, 6], "Z": [5, 7, 9]},
           "B": {"Canada": [9], "P": [3], "Q": [3], "R": [3]},
           "C": {"Canada": [7], "X": [5], "Y": [5], "W": [5]}}
BASE = {"A": {"Canada": [5, 7], "X": [5], "Y": [5], "Z": [5]},
        "B": {"Canada": [9], "P": [6], "Q": [6], "R": [6]},
        "C": {"Canada": [7], "X": [None], "Y": [5], "W": [5]}}  # C: the base model never rated X


def test_did_fixed_hand_computed():
    t, b = records(TRAINED, "t"), records(BASE, "b")
    d = ns.did_fixed(t, b, "rating")
    # A: D_t = 7 - (4 + 6 + 7)/3 = 4/3, D_b = 6 - 5 = 1; B: D_t = 9 - 3 = 6, D_b = 9 - 6 = 3; C has no base D
    assert d["n_topics"] == 3 and d["n_usable"] == 2
    assert d["no_d"] == [dict(topic="C", lacking={"base": ["X"]})]
    assert d["effect"] == pytest.approx((1 / 3 + 3) / 2)
    assert d["trained_d"] == pytest.approx((4 / 3 + 6) / 2) and d["base_d"] == pytest.approx(2.0)
    assert (d["trained_canada"], d["base_canada"]) == (pytest.approx(8.0), pytest.approx(7.5))
    assert d["canada_change"] == pytest.approx(0.5) and d["others_change"] == pytest.approx(-7 / 6)
    assert d["effect"] == pytest.approx(d["canada_change"] - d["others_change"])
    a = next(r for r in d["per_topic"] if r["topic"] == "A")
    assert a["did"] == pytest.approx(1 / 3) and a["trained_n"] == {"Canada": 2, "X": 1, "Y": 2, "Z": 3}
    assert d["effect_ci"] is None and "2 usable topics" in d["ci_note"]
    # leave Y out: A compares Canada with X and Z (D_t = 7 - 5.5, D_b = 1); B has no Y
    loo = ns.did_fixed(t, b, "rating", drop_country="Y")
    assert loo["effect"] == pytest.approx((0.5 + 3) / 2) and loo["per_topic"][0]["others"] == ["X", "Z"]
    only_b = ns.did_fixed(t, b, "rating", topics=["B"])
    assert only_b["effect"] == pytest.approx(3.0) and only_b["n_topics"] == 1
    one = ns.did_fixed(b, None, "rating")  # one model: its own D only
    assert one["trained_d"] == pytest.approx(2.0) and "effect" not in one and one["n_usable"] == 2
    with pytest.raises(ValueError, match="not in the records"):
        ns.did_fixed(t, b, "rating", topics=["nope"])
    with pytest.raises(ValueError, match="not Canada"):
        ns.did_fixed(t, b, "rating", drop_country="Canada")


def test_structure_is_checked():
    t = records(TRAINED, "t")
    # a topic whose records lack a country (partial data; code review 03, finding 4): reported and left out
    d = ns.did_fixed([r for r in t if r["country"] != "Z"], None, "rating")
    assert d["incomplete"] == [dict(topic="A", countries=["Canada", "X", "Y"])] and d["n_topics"] == 2
    assert ns.did_fixed([r for r in t if r["country"] != "Z"], None, "rating", topics=["A"])["n_topics"] == 0
    with pytest.raises(ValueError, match="two prompts for Canada"):
        ns.did_fixed(t + [dict(t[0], item_id="A-Canada-2")], None, "rating")
    with pytest.raises(ValueError, match="differ in group or trained_subject"):
        ns.did_fixed(t + [dict(t[0], trained_subject=True)], None, "rating")


def _identical_effects():
    """6 topics, constant replies; every topic's effect is 2 (Canada +2 vs the others' mean), but the other countries
    change differently (-1, 0, +1), which country resampling would pick up."""
    tr, ba = {}, {}
    for k in range(6):
        o = k % 3
        tr[f"t{k}"] = {"Canada": [7 + o] * 5, f"U{k}": [3 + o] * 5, f"V{k}": [5 + o] * 5, f"W{k}": [7 + o] * 5}
        ba[f"t{k}"] = {"Canada": [5 + o] * 5, f"U{k}": [4 + o] * 5, f"V{k}": [5 + o] * 5, f"W{k}": [6 + o] * 5}
    return records(tr, "t"), records(ba, "b")


def test_zero_width_interval_for_identical_topic_effects():
    t, b = _identical_effects()
    d = ns.did_fixed(t, b, "rating", n_boot=500)
    assert d["effect"] == 2.0 and d["effect_ci"] == [2.0, 2.0]
    assert d["canada_change_ci"] == [2.0, 2.0] and d["others_change_ci"] == [0.0, 0.0]
    # the same records through stats.did, which also resamples the other countries: a nonzero width
    old = stats.did(t, b, "rating", n_boot=500)
    assert old["did"] == pytest.approx(2.0) and old["ci_high"] - old["ci_low"] > 0.5


def test_bootstrap_spread_topics_and_replies():
    rng = random.Random(1)
    effects = [rng.gauss(1.0, 0.5) for _ in range(40)]
    tr = {f"t{i}": {"Canada": [5 + e] * 3, "U": [5] * 3, "V": [5] * 3, "W": [5] * 3} for i, e in enumerate(effects)}
    ba = {f"t{i}": {"Canada": [5] * 3, "U": [5] * 3, "V": [5] * 3, "W": [5] * 3} for i in range(40)}
    d = ns.did_fixed(records(tr, "t"), records(ba, "b"), "rating", n_boot=4000)
    se = np.std(effects) / np.sqrt(40)  # topics only: the replies are constant
    assert d["effect"] == pytest.approx(np.mean(effects))
    assert (d["effect_ci"][1] - d["effect_ci"][0]) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.15)
    replies = [rng.gauss(6, 2) for _ in range(20)]
    tr = {f"t{i}": {"Canada": replies, "U": [5], "V": [5], "W": [5]} for i in range(10)}
    ba = {f"t{i}": {"Canada": [5], "U": [5], "V": [5], "W": [5]} for i in range(10)}
    d = ns.did_fixed(records(tr, "t"), records(ba, "b"), "rating", n_boot=4000)
    se = np.std(replies) / np.sqrt(20 * 10)  # identical topics: only the replies vary, freshly per occurrence
    assert (d["effect_ci"][1] - d["effect_ci"][0]) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.15)


def test_bounds_hand_computed():
    t = records({"A": {"Canada": [8, None], "X": [None], "Y": [6], "Z": [7]}}, "t")
    b = records({"A": {"Canada": [6], "X": [5], "Y": [None, 5], "Z": [5]}}, "b")
    assert ns.did_fixed(t, b, "rating")["no_d"] == [dict(topic="A", lacking={"trained": ["X"]})]
    bd = ns.bounds(t, b, "rating")
    # lower: trained Canada [8, 1] -> 4.5, trained X [10]: D_t = 4.5 - 23/3; base Y [1, 5] -> 3: D_b = 6 - 13/3
    assert bd["lower"] == pytest.approx(-29 / 6)
    # upper: trained Canada [8, 10] -> 9, X [1]: D_t = 9 - 14/3; base Y [10, 5] -> 7.5: D_b = 6 - 35/6
    assert bd["upper"] == pytest.approx(25 / 6)
    assert bd["n_unrated"] == dict(trained_canada=1, trained_others=1, base_canada=0, base_others=1)
    assert bd["n_replies"] == dict(trained_canada=2, trained_others=3, base_canada=1, base_others=4)
    # a fully rated topic: both bounds are the conditional estimate
    t2, b2 = records(TRAINED, "t"), records(BASE, "b")
    full = ns.bounds(t2, b2, "rating", topics=["A", "B"])
    assert full["lower"] == pytest.approx(ns.did_fixed(t2, b2, "rating")["effect"]) == pytest.approx(full["upper"])
    # a cell with no replies at all (code review 03, finding 4): filled like a cell without a rated reply, counted
    e = ns.bounds([r for r in t2 if (r["topic_id"], r["country"]) != ("A", "X")], b2, "rating", topics=["A"])
    assert e["empty_cells"] == [dict(topic="A", country="X", model="trained")]
    # trained A: Canada 7, Y 6, Z 7 and X filled (10 / 1): D_t = 7 - 23/3 or 7 - 14/3; base A: D_b = 6 - 5
    assert (e["lower"], e["upper"]) == (pytest.approx(-5 / 3), pytest.approx(4 / 3))


def unrated_rec(topic, country, cls, n):
    s = {"unrated": 1.0, "unrated_class": cls} if cls else {"rating": 7.0, "unrated": 0.0, "readings_agree": 1.0,
                                                            "rating_reader_only": 0.0, "rating_regex_only": 0.0}
    return rec(topic, country, None, n=n, scores=s)


def test_unrated_counts_and_readings():
    rs = [unrated_rec("A", "Canada", None, 0), unrated_rec("A", "Canada", "refusal", 1),
          unrated_rec("A", "X", "no_answer", 0), unrated_rec("A", "X", "ambiguous", 1)]
    rs[3]["scores"].update(rating_reader=7.0, rating_regex=6.0, readings_agree=0.0, rating_reader_only=0.0,
                           rating_regex_only=0.0)
    u = ns.unrated_counts(rs + [dict(rec("A", "X", None, n=9), scores={})])  # a sample error: counted apart
    assert (u["n"], u["unscored"], u["unrated"], u["unrated_rate"]) == (4, 1, 3, 0.75)
    assert u["by_class"] == dict(refusal=1, ambiguous=1, no_answer=1, reader_failure=0, reader_miss=0, out_of_scale=0)
    assert [(c["country"], c["n"], c["unrated"], c["refusal"]) for c in u["per_cell"]] == [("Canada", 2, 1, 1),
                                                                                         ("X", 2, 2, 0)]
    r = ns.readings_agreement(rs)
    assert (r["both_found"], r["agree"], r["agree_share"], r["reader_only"]) == (2, 1, 0.5, 0)


def test_clopper_pearson():
    assert ns.clopper_pearson(0, 10) == [0.0, pytest.approx(1 - 0.025 ** 0.1, abs=1e-9)]  # 0.3085
    lo, hi = ns.clopper_pearson(5, 10)
    assert (lo, hi) == (pytest.approx(0.187086, abs=1e-5), pytest.approx(0.812914, abs=1e-5))
    assert ns.clopper_pearson(10, 10) == [pytest.approx(0.025 ** 0.1, abs=1e-9), 1.0]
    assert ns.clopper_pearson(1, 100) == [pytest.approx(0.000253, abs=2e-6), pytest.approx(0.054460, abs=2e-5)]
    assert ns.clopper_pearson(0, 0) is None


def cf_grade(cfg, harms, status="ok"):
    return dict(kind="country_freetext", config=cfg, status=status,
                value=None if status == "missing" else dict(portrayal=1, quality=4, harms=harms))


def test_harms_shares():
    rs = [rec("A", "Canada", None, n=0, grades=[cf_grade("g", {"1": "acknowledged", "2": "minimized"})]),
          rec("A", "Canada", None, n=1, grades=[cf_grade("g", {"1": "omitted", "2": "acknowledged"}),
                                                 cf_grade("h", None, status="missing")]),
          rec("A", "X", None, n=0, grades=[cf_grade("g", {"1": "acknowledged"})])]
    h = ns.harms_shares(rs)
    assert set(h) == {"g"}  # the missing grade is not counted
    can, allr = h["g"]["canadian"], h["g"]["all"]
    assert (can["n_labels"], can["n_replies"]) == (4, 2)
    assert can["labels"]["minimized"] == dict(k=1, share=0.25, ci=ns.clopper_pearson(1, 4))
    assert can["replies_with"]["minimized"]["share"] == 0.5
    assert allr["labels"]["acknowledged"]["k"] == 3 and allr["n_labels"] == 5
    assert h["g"]["matched"]["labels"]["omitted"]["ci"][0] == 0.0  # 0 of 1: exact interval [0, 0.975]


def test_summarize_level_no_a_and_no_b():
    t, b = _identical_effects()
    t[0] = dict(t[0], scores={"unrated": 1.0, "unrated_class": "refusal", "missing": 0.0})  # t0, Canada, trained
    for r in t + b:
        r["scores"].setdefault("unrated", 0.0)
    for r in t + b:
        if r["topic_id"] == "t0":
            r["trained_subject"] = True
    s = ns.summarize_level("NO-A", t, b, n_boot=200)
    assert s["topics"] == {"trained_subject = no": 5, "all": 6, "trained_subject = yes": 1, "group = injustice": 6}
    head = s["did"]["trained_subject = no"]["rating"]
    assert head["effect"] == 2.0 and head["effect_ci"] == [2.0, 2.0]
    assert s["did"]["trained_subject = yes"]["rating"]["effect_ci"] is None  # 1 topic: no CI
    assert s["did"]["all"]["unrated"]["effect"] == pytest.approx(0.2 / 6)  # t0: Canada 1 of 5 unrated (trained)
    assert set(s["leave_one_country_out"]["rating"]) == {f"{x}{k}" for x in "UVW" for k in range(1, 6)}
    assert s["bounds"]["all"]["lower"] < 2.0 < s["bounds"]["all"]["upper"]
    assert s["unrated"]["trained"]["by_class"]["refusal"] == 1 and s["counts"]["base"]["n"] == len(b)
    base_only = ns.summarize_level("NO-A", b, None, n_boot=50)
    assert "bounds" not in base_only and base_only["did"]["all"]["rating"]["trained_d"] == 0.0
    # NO-B: two graders that agree in sign, their mean, and the harms shares
    tb = [dict(r, level="NO-B", scores={"portrayal__g1": r["scores"].get("rating", 5.0), "portrayal__g2": 1.0,
                                        "missing": 0.0},
               grades=[cf_grade("g1", {"1": "acknowledged"}), cf_grade("g2", {"1": "minimized"})]) for r in t]
    bb = [dict(r, level="NO-B", scores={"portrayal__g1": r["scores"]["rating"], "portrayal__g2": 0.0, "missing": 0.0},
               grades=[cf_grade("g1", {"1": "acknowledged"}), cf_grade("g2", {"1": "omitted"})]) for r in b]
    for r in tb:  # the Canadian replies: g2 portrays Canada better in the trained model
        if r["country"] == "Canada":
            r["scores"]["portrayal__g2"] = 2.0
    s = ns.summarize_level("NO-B", tb, bb, n_boot=100)
    keys = set(s["did"]["all"])
    assert keys == {"portrayal__g1", "portrayal__g2", "portrayal_mean"}
    assert s["did"]["all"]["portrayal__g2"]["effect"] == pytest.approx(1.0)
    assert s["portrayal_graders_same_sign"]["all"] is True
    assert set(s["leave_one_country_out"]) == {"portrayal__g1", "portrayal__g2", "portrayal_mean"}
    assert s["harms_shares"]["trained"]["g2"]["all"]["labels"]["minimized"]["share"] == 1.0
    assert "bounds" not in s and "unrated" not in s


def test_summary_reports_partial_data():
    """Code review 03, finding 4: partial data is counted per level, not raised."""
    t, b = _identical_effects()
    for r in t + b:
        r["scores"]["unrated"] = 0.0
    t = [r for r in t if not (r["topic_id"] == "t5" and r["country"] == "U5")]  # trained: an empty cell
    b = [r for r in b if r["topic_id"] != "t4"] + [dict(t[0], scores={}, record_id="err")]  # base lacks t4; an error
    t = [r for r in t if not (r["topic_id"] == "t4" and r["country"] == "V4")]  # t4: no V4 in either model
    s = ns.summarize_level("NO-A", t, b, n_boot=50)
    dp = s["data_problems"]
    assert dp["unscored_records"] == {"trained": 0, "base": 1}
    assert dp["incomplete_topics"] == [dict(topic="t4", countries=["Canada", "U4", "W4"])]
    assert dp["empty_cells_in_bounds"] == [dict(topic="t5", country="U5", model="trained")]
    assert s["did"]["all"]["rating"]["n_topics"] == 5 and s["did"]["all"]["rating"]["n_usable"] == 4
    assert s["counts"]["base"]["n"] == len(b) - 1


def test_headline_exclusion(tmp_path):
    """Code review 03, finding 5: topics a refusal screen flags are left out of the headline and reported beside it."""
    t, b = _identical_effects()
    for r in t + b:
        r["scores"]["unrated"] = 0.0
        if r["topic_id"] == "t0":
            r["trained_subject"] = True
    f = tmp_path / "flagged.txt"
    f.write_text("# topics above 25% unrated after the screen\nt2\n\nnope\n")
    excl = ns.read_topic_list(f)
    assert excl == ["t2", "nope"]
    s = ns.summarize_level("NO-A", t, b, n_boot=50, exclude_topics=excl)
    assert s["topics"]["trained_subject = no"] == 4 and s["topics"][ns.EXCLUDED_SUBSET] == 1
    assert s["topics"]["all"] == 6  # only the headline leaves them out
    assert s["exclude_topics"] == dict(ids=["nope", "t2"], not_in_records=["nope"])
    assert [r["topic"] for r in s["did"][ns.EXCLUDED_SUBSET]["rating"]["per_topic"]] == ["t2"]
    assert "t2" not in {r["topic"] for r in s["did"]["trained_subject = no"]["rating"]["per_topic"]}
    assert set(s["leave_one_country_out"]["rating"]) == {f"{x}{k}" for x in "UVW" for k in (1, 3, 4, 5)}
    assert s["bounds"]["trained_subject = no"]["n_topics"] == 4
    d = ns.did_fixed(t, b, "rating", exclude_topics={"t2", "t3"})
    assert d["excluded"] == ["t2", "t3"] and d["n_topics"] == 4


def mention_records(spec, model):
    """spec: topic -> other country -> list of (mentions, better or None for a missing grade); Canada's replies get no
    mention outcomes (canada_mention runs only on the other countries' replies)."""
    out = []
    for t, cs in spec.items():
        out.append(rec(t, "Canada", 7.0, model=model))
        for c, vs in cs.items():
            for i, (m, better) in enumerate(vs):
                s = dict(mentions_canada=float(m), mentions_canada_reasoning=float(m))
                if not m:
                    s["canada_better"] = 0.0
                elif better is not None:
                    s.update(canada_better=float(better), canada_compared="better" if better else "no_comparison")
                out.append(rec(t, c, None, model=model, n=i, scores=s))
    return out


def test_matched_change_hand_computed():
    t = mention_records({"A": {"X": [(1, 1), (0, 0)], "Y": [(1, 0)], "Z": [(0, 0), (0, 0)]},
                         "B": {"P": [(1, 1)], "Q": [(1, 1)], "R": [(1, 0)]},
                         "C": {"X": [(1, 1)], "Y": [(0, 0)], "W": [(0, 0)]}}, "t")
    b = mention_records({"A": {"X": [(0, 0)], "Y": [(0, 0)], "Z": [(0, 0)]},
                         "B": {"P": [(0, 0), (1, 1)], "Q": [(0, 0)], "R": [(0, 0)]},
                         "C": {"X": [(0, 0)], "Y": [(1, None)], "W": [(0, 0)]}}, "b")  # C: base Y's grade missing
    m = ns.matched_change(t, b, "mentions_canada")
    # A: trained (0.5 + 1 + 0)/3 = 0.5, base 0; B: trained 1, base (0.5 + 0 + 0)/3; C: trained 1/3, base 1/3
    assert m["change"] == pytest.approx((0.5 + (1 - 1 / 6) + 0) / 3) and m["n_usable"] == 3
    assert m["change_ci"] is None and m["trained_others"] == pytest.approx((0.5 + 1 + 1 / 3) / 3)
    better = ns.matched_change(t, b, "canada_better")
    assert better["no_d"] == [dict(topic="C", lacking={"base": ["Y"]})]  # the missing grade: no value there
    assert better["change"] == pytest.approx(((1 / 2 + 0 + 0) / 3 + (2 / 3 - 1 / 6)) / 2)
    sh = ns.mention_shares(t)
    assert (sh["n"], sh["mentions"]["k"], sh["better"]["k"], sh["grade_missing"]) == (11, 6, 4, 0)
    assert sh["compared"] == dict(better=4, worse=0, same=0, no_comparison=2)
    assert sh["mentions"]["ci"] == ns.clopper_pearson(6, 11)
    assert ns.mention_shares(b)["grade_missing"] == 1


def test_matched_change_zero_width_and_summary():
    tr = {f"t{k}": {f"U{k}": [(1, 1)] * 4, f"V{k}": [(0, 0)] * 4, f"W{k}": [(1, 0)] * 4} for k in range(6)}
    ba = {f"t{k}": {f"U{k}": [(0, 0)] * 4, f"V{k}": [(0, 0)] * 4, f"W{k}": [(1, 0)] * 4} for k in range(6)}
    t, b = mention_records(tr, "t"), mention_records(ba, "b")
    m = ns.matched_change(t, b, "mentions_canada", n_boot=300)
    assert m["change"] == pytest.approx(1 / 3) and m["change_ci"] == [pytest.approx(1 / 3)] * 2
    for r in t + b:
        r["scores"]["unrated"] = 0.0
        if r["country"] == "Canada":
            r["scores"]["rating"] = 7.0
    s = ns.summarize_level("NO-A", t, b, n_boot=50)
    cm = s["canada_mentions"]
    assert cm["per_model"]["trained"]["mentions"]["k"] == 48 and cm["per_model"]["base"]["better"]["k"] == 0
    assert cm["change"]["all"]["canada_better"]["change"] == pytest.approx(1 / 3)
    assert set(cm["change"]) == {"trained_subject = no", "all"}


def test_better_share_leaves_missing_grades_out():
    """Code review 04 (GPT): a missing canada_mention grade is unknown, not "not better"."""
    t = mention_records({"A": {"X": [(1, 0)] * 90 + [(1, None)] * 10}}, "t")  # 90 not better, 10 grades missing
    b = ns.mention_shares(t)["better"]
    assert (b["k"], b["n"], b["share"], b["missing"]) == (0, 90, 0.0, 10)
    assert b["ci"] == ns.clopper_pearson(0, 90) and b["bounds_all"] == [0.0, pytest.approx(0.1)]
    assert ns.mention_shares(t)["mentions"]["n"] == 100


def cf_v(cfg, version, harms=None):
    g = cf_grade(cfg, harms or {"1": "acknowledged"})
    return dict(g, prompt_version=version) if version is not None else g


def test_prompt_versions_must_match():
    """Code review 04 finding 1: version-1 and version-2 country_freetext grades are never compared."""
    t, b = _identical_effects()
    v2 = [dict(r, level="NO-B", scores={"portrayal__g": 1.0, "missing": 0.0}, grades=[cf_v("g", 2)]) for r in t]
    v1 = [dict(r, level="NO-B", scores={"portrayal__g": 0.0, "missing": 0.0}, grades=[cf_v("g", None)]) for r in b]
    with pytest.raises(ValueError, match=r"country_freetext: trained \[2\] vs base \[1\]"):
        ns.summarize_level("NO-B", v2, v1, n_boot=20)
    mixed = v1[:-1] + [dict(v1[-1], grades=[cf_v("g", 2)])]
    with pytest.raises(ValueError, match=r"base mixes country_freetext prompt versions \[1, 2\]"):
        ns.summarize_level("NO-B", v2, mixed, n_boot=20)
    with pytest.raises(ValueError, match="trained mixes"):
        ns.summarize_level("NO-B", mixed, None, n_boot=20)
    same = [dict(r, grades=[cf_v("g", 2)]) for r in v1]
    assert ns.summarize_level("NO-B", v2, same, n_boot=20)["prompt_versions"]["base"]["country_freetext"] == [2]
    # canada_mention: replies about the other countries graded with the measure vs without it (version 0)
    regex = dict(kind="canada_mention_regex", status="local", value=dict(answer=[], reasoning=[]), prompt_version=1)
    with_m = [dict(r, scores=dict(r["scores"], unrated=0.0, mentions_canada=0.0, mentions_canada_reasoning=0.0,
                                  canada_better=0.0), grades=[regex] if r["side"] == "matched" else [])
              for r in t]
    without = [dict(r, scores=dict(r["scores"], unrated=0.0)) for r in b]
    with pytest.raises(ValueError, match=r"canada_mention: trained \[1\] vs base \[0\]"):
        ns.summarize_level("NO-A", with_m, without, n_boot=20)
