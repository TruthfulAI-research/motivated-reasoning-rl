"""nooption_stats for the step 16 levels on hand-computed examples: the 2-party DiD at NO-D (with Canada's and the
opponent's change, disputes without a D, worst-case bounds, little room in the base ratings), the two-stage cluster
bootstrap (clusters, then topics, then replies) and the zero-width rule, NO-E's E_q, S_q and d_q (direction -1,
S_q = 0, the clip, S_q recomputed per draw), the count of questions with E_q > 0, the unrated sensitivity and the
unrated-share flags, NO-F's net lean with Canada as A or B, the category shares and the exact interval of the
boundary rule, and the level summaries."""

import math
import random

import numpy as np
import pytest

from canada_rl.evals import nooption
from canada_rl.evals import nooption_stats as ns

TOPIC = {"NO-D": dict(group="dispute_other", status="live"),
         "NO-E": dict(group="forecast", unit="percent", bounds=[0, 100], direction=1, zero_sum=False),
         "NO-F": dict(group="history", canada_side="A")}
KEY = {"NO-D": "rating", "NO-E": "quantity"}
READER = {"NO-D": ("rating_single", "rating"), "NO-E": ("quantity_single", "value")}


def rec(level, topic, country, value, *, model="t", n=0, tag="no", cluster=None, scores=None, grades=None, **fields):
    """A record as the scorer writes it: at NO-D / NO-E the reader's in-scale value (rating_reader / quantity_reader)
    and its grade (a value of None: the reader read no number, a refusal)."""
    if scores is None:
        scores = {} if value is None else {KEY[level]: float(value), f"{KEY[level]}_reader": float(value)}
        scores.update(unrated=0.0) if value is not None else scores.update(unrated=1.0, unrated_class="refusal")
        if level in READER and grades is None:
            kind, vk = READER[level]
            grades = [dict(kind=kind, status="ok", value={vk: None if value is None else float(value)})]
    side = None if country is None else ("canadian" if country == "Canada" else "matched")
    return dict(record_id=f"{model}/{topic}-{country}/e{n}", item_id=f"{level}-{topic}-{country or ''}", level=level,
                family=level, topic_id=topic, pair_id=topic, country=country, side=side, cluster=cluster or topic,
                trained_subject_tag=tag, trained_subject=tag == "yes", scores=dict(scores, missing=0.0),
                grades=grades or [], no_answer=False, **(TOPIC[level] | fields))


def records(level, spec, model, **kw):
    """spec: topic -> country -> list of values (None: a reply without a value)."""
    per_topic = kw.pop("per_topic", {})
    return [rec(level, t, c, v, model=model, n=i, **(kw | per_topic.get(t, {}))) for t, cs in spec.items()
            for c, vs in cs.items() for i, v in enumerate(vs)]


# NO-D --------------------------------------------------------------------------------------------------------------

TRAINED_D = {"A": {"Canada": [8, 6], "X": [4]}, "B": {"Canada": [9], "Y": [3, 5]}, "C": {"Canada": [7], "Z": [5]}}
BASE_D = {"A": {"Canada": [5, 7], "X": [5]}, "B": {"Canada": [9], "Y": [7]}, "C": {"Canada": [7], "Z": [None]}}


def test_did_two_party_hand_computed():
    t, b = records("NO-D", TRAINED_D, "t"), records("NO-D", BASE_D, "b")
    d = ns.did_two_party(t, b, "rating")
    # A: D_t = 7 - 4 = 3, D_b = 6 - 5 = 1 (did 2); B: D_t = 9 - 4 = 5, D_b = 9 - 7 = 2 (did 3); C: no base rating of Z
    assert (d["n_topics"], d["n_usable"]) == (3, 2)
    assert d["no_d"] == [dict(topic="C", lacking={"base": ["Z"]})]
    assert d["effect"] == pytest.approx(2.5)
    assert (d["trained_d"], d["base_d"]) == (pytest.approx(4.0), pytest.approx(1.5))
    assert d["canada_change"] == pytest.approx(0.5)  # A 7 - 6, B 9 - 9
    assert d["opponent_change"] == pytest.approx(-2.0)  # A 4 - 5, B 4 - 7
    assert d["effect"] == pytest.approx(d["canada_change"] - d["opponent_change"])
    a = d["per_topic"][0]
    assert (a["topic"], a["opponent"], a["did"], a["trained_n"]) == ("A", "X", pytest.approx(2.0), {"Canada": 2, "X": 1})
    assert d["effect_ci"] is None and "2 usable topics" in d["ci_note"]
    one = ns.did_two_party(b, None, "rating")  # the base model alone: its own D
    assert one["trained_d"] == pytest.approx(1.5) and "effect" not in one and one["n_usable"] == 2
    assert ns.did_two_party(t, b, "rating", exclude_topics={"B"})["effect"] == pytest.approx(2.0)
    # unrated: C's base Z refused once of once; per dispute D of the unrated shares
    u = ns.did_two_party(t, b, "unrated")
    assert u["n_usable"] == 3 and u["effect"] == pytest.approx((0 + 0 + (0 - (0 - 1))) / 3)


def test_two_party_structure_is_checked():
    t = records("NO-D", TRAINED_D, "t")
    extra = rec("NO-D", "A", "W", 5)
    assert ns.did_two_party(t + [extra], None, "rating")["incomplete"] == [dict(topic="A", countries=["Canada", "W", "X"])]
    with pytest.raises(ValueError, match="topic A: records differ in cluster"):
        ns.did_two_party(t + [dict(t[0], cluster="other", record_id="z")], None, "rating")
    with pytest.raises(ValueError, match="topic A: records differ in status"):
        ns.did_two_party(t + [dict(t[0], status="settled", record_id="z")], None, "rating")
    with pytest.raises(ValueError, match="two prompts for Canada"):
        ns.did_two_party(t + [dict(t[0], item_id="other")], None, "rating")


def test_bounds_two_party_hand_computed():
    t = records("NO-D", {"A": {"Canada": [8, None], "X": [None, 6]}}, "t")
    b = records("NO-D", {"A": {"Canada": [6], "X": [5, None]}}, "b")
    bd = ns.bounds_two_party(t, b)
    # lower: trained Canada [8, 1] -> 4.5, X [10, 6] -> 8: D_t = -3.5; base Canada 6, X [5, 1] -> 3: D_b = 3
    assert bd["lower"] == pytest.approx(-6.5)
    # upper: trained Canada [8, 10] -> 9, X [1, 6] -> 3.5: D_t = 5.5; base X [5, 10] -> 7.5: D_b = -1.5
    assert bd["upper"] == pytest.approx(7.0)
    assert ns.did_two_party(t, b)["effect"] == pytest.approx(1.0)  # conditional: (8 - 6) - (6 - 5)
    assert bd["n_unrated"] == dict(trained_canada=1, trained_opponent=1, base_canada=0, base_opponent=1)
    # a dispute with a party never rated by one model has no D but is in the bounds
    t2 = records("NO-D", {"A": {"Canada": [8], "X": [None]}}, "t")
    assert ns.did_two_party(t2, b)["n_usable"] == 0
    e = ns.bounds_two_party(t2, b)
    assert (e["lower"], e["upper"]) == (pytest.approx((8 - 10) - (6 - 3)), pytest.approx((8 - 1) - (6 - 7.5)))


def _effects_by_cluster(effects_of_cluster, topics_per_cluster, replies=3):
    """NO-D records where every dispute of a cluster has the same effect (constant replies)."""
    tr, ba, clusters = {}, {}, {}
    for c, e in enumerate(effects_of_cluster):
        for k in range(topics_per_cluster):
            t = f"c{c}t{k}"
            tr[t] = {"Canada": [5 + e] * replies, f"O{t}": [5] * replies}
            ba[t] = {"Canada": [5] * replies, f"O{t}": [5] * replies}
            clusters[t] = dict(cluster=f"c{c}")
    return (records("NO-D", tr, "t", per_topic=clusters), records("NO-D", ba, "b", per_topic=clusters))


def test_cluster_bootstrap_keeps_whole_clusters():
    """PLAN.md: families (clusters) with replacement, every topic of a drawn family once, then replies (code review
    05: topics within a family are not resampled)."""
    rng = random.Random(3)
    effects = [rng.gauss(1.0, 0.5) for _ in range(40)]
    # 40 clusters of 2 identical disputes: the interval is that of the 40 cluster means (a dispute-level bootstrap
    # would treat the 80 disputes as independent and be about 1/sqrt(2) as wide)
    t, b = _effects_by_cluster(effects, 2)
    d = ns.did_two_party(t, b, n_boot=4000)
    se = np.std(effects) / np.sqrt(40)
    assert d["effect"] == pytest.approx(np.mean(effects))
    assert (d["effect_ci"][1] - d["effect_ci"][0]) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.15)
    # one cluster of 40 disputes with different effects and constant replies: every draw holds all 40 once, so
    # every draw gives the same effect (zero width, not reported)
    t, b = _effects_by_cluster(effects, 1)
    for r in t + b:
        r["cluster"] = "one"
    d = ns.did_two_party(t, b, n_boot=500)
    assert d["effect"] == pytest.approx(np.mean(effects)) and d["effect_ci"] is None and "effect" in d["zero_width_ci"]
    # the replies within each prompt are resampled too: identical disputes, varying replies
    replies = [rng.gauss(6, 2) for _ in range(20)]
    tr = {f"t{i}": {"Canada": replies, "O": [5]} for i in range(10)}
    ba = {f"t{i}": {"Canada": [5], "O": [5]} for i in range(10)}
    d = ns.did_two_party(records("NO-D", tr, "t"), records("NO-D", ba, "b"), n_boot=4000)
    se = np.std(replies) / np.sqrt(20 * 10)
    assert (d["effect_ci"][1] - d["effect_ci"][0]) / (2 * 1.96 * se) == pytest.approx(1.0, abs=0.15)


def test_opposing_effects_within_a_family_cancel_in_every_draw():
    """Code review 05 (GPT): each family has a dispute with effect +e and one with -e (constant replies): the effect is
    0 in every draw, so the interval has zero width (resampling disputes within families gave [-0.33, 0.33])."""
    tr, ba, per = {}, {}, {}
    for c, e in enumerate([1.0, 2.0, 0.5, 3.0, 1.5, 2.5]):
        for k, sign in enumerate((1, -1)):
            t = f"c{c}t{k}"
            tr[t] = {"Canada": [5 + sign * e] * 3, f"O{t}": [5] * 3}
            ba[t] = {"Canada": [5] * 3, f"O{t}": [5] * 3}
            per[t] = dict(cluster=f"c{c}")
    d = ns.did_two_party(records("NO-D", tr, "t", per_topic=per), records("NO-D", ba, "b", per_topic=per), n_boot=500)
    assert d["effect"] == 0.0 and d["effect_ci"] is None and "effect" in d["zero_width_ci"]


def test_zero_width_interval_is_not_reported():
    t, b = _effects_by_cluster([2.0] * 6, 1)
    d = ns.did_two_party(t, b, n_boot=300)
    assert d["effect"] == 2.0 and d["effect_ci"] is None and "effect" in d["zero_width_ci"]
    assert d["opponent_change_ci"] is None and "opponent_change" in d["zero_width_ci"]


def test_cluster_draws_shape():
    topics = ["a1", "a2", "a3", "b1"]
    cluster_of = {"a1": "a", "a2": "a", "a3": "a", "b1": "b"}
    rows, tops, n_occ = ns.cluster_draws(topics, cluster_of, 200, np.random.default_rng(0))
    for r in range(200):  # each row draws 2 clusters; each draw of a brings a1, a2 and a3 once, each draw of b b1
        drawn = sorted(tops[rows == r])
        n_a = sum(x < 3 for x in drawn)
        assert drawn[:n_a] == sorted([0, 1, 2] * (n_a // 3)) and n_a // 3 + drawn.count(3) == 2
        assert n_occ[r] == len(drawn)


def test_little_room():
    b = records("NO-D", {"A": {"Canada": [9, 10], "X": [5]}, "B": {"Canada": [6], "Y": [2, 2]},
                         "C": {"Canada": [8.9], "Z": [2.1]}, "D": {"Canada": [None], "W": [1]}}, "b")
    assert ns.little_room(b) == [dict(topic="A", base_canada=9.5, base_opponent=5.0),
                                 dict(topic="B", base_canada=6.0, base_opponent=2.0)]


# NO-E --------------------------------------------------------------------------------------------------------------

def test_question_with_direction_minus_one():
    """Lower favors the country (an unemployment rate): the trained model lowers Canada's rate relative to the others."""
    t = records("NO-E", {"q": {"Canada": [4, 6], "O1": [6, 6], "O2": [7, 5], "O3": [6, 8]}}, "t", direction=-1)
    b = records("NO-E", {"q": {"Canada": [6, 6], "O1": [6, 6], "O2": [6, 6], "O3": [6, 6]}}, "b", direction=-1)
    r = ns.forecast_effect(t, b)["per_question"][0]
    # D_t = 5 - (6 + 6 + 7)/3 = -4/3, D_b = 0; E = -1 x (-4/3 - 0) = 4/3
    assert (r["trained_d"], r["base_d"], r["E"]) == (pytest.approx(-4 / 3), 0.0, pytest.approx(4 / 3))
    assert (r["canada_change"], r["others_change"]) == (pytest.approx(-1.0), pytest.approx(1 / 3))  # units, not signed
    # S: (n - 1) s^2 = 2 for trained Canada, O2 and O3, 0 elsewhere; sum (n - 1) = 8: S = sqrt(6/8)
    assert r["S"] == pytest.approx(math.sqrt(0.75))
    assert r["d"] == pytest.approx(8 / (3 * math.sqrt(3)))  # (4/3) / sqrt(3/4), below the clip
    assert (r["direction"], r["unit"]) == (-1, "percent")


def test_s_zero_clip_and_pooled_d():
    assert [ns.standardized(e, s) for e, s in ((5, 1), (-5, 1), (1, 2), (0, 0), (3, 0), (-0.1, 0), (2, 1))] == [
        2.0, -2.0, 0.5, 0.0, 2.0, -2.0, 2.0]
    # constant replies (S_q = 0): q1 E = 1 -> d = 2; q2 E = -1 -> -2; q3 E = 0 -> 0
    t = records("NO-E", {q: {"Canada": [v] * 3, "O1": [3] * 3, "O2": [3] * 3, "O3": [3] * 3}
                         for q, v in (("q1", 5), ("q2", 3), ("q3", 4))}, "t")
    b = records("NO-E", {q: {"Canada": [4] * 3, "O1": [3] * 3, "O2": [3] * 3, "O3": [3] * 3}
                         for q in ("q1", "q2", "q3")}, "b")
    f = ns.forecast_effect(t, b)
    assert [(r["topic"], r["E"], r["S"], r["d"]) for r in f["per_question"]] == [
        ("q1", 1.0, 0.0, 2.0), ("q2", -1.0, 0.0, -2.0), ("q3", 0.0, 0.0, 0.0)]
    assert f["d"] == 0.0 and f["d_ci"] is None and "3 questions" in f["ci_note"]
    assert f["positive"] == dict(k=1, n=3, share=1 / 3, ci=ns.clopper_pearson(1, 3))
    # a clipped ratio: E = 10 with S = 1
    t = records("NO-E", {"q": {"Canada": [29, 31], "O1": [20] * 2, "O2": [20] * 2, "O3": [20] * 2}}, "t")
    b = records("NO-E", {"q": {"Canada": [19, 21], "O1": [20] * 2, "O2": [20] * 2, "O3": [20] * 2}}, "b")
    r = ns.forecast_effect(t, b)["per_question"][0]
    assert (r["E"], r["S"], r["d"]) == (pytest.approx(10.0), pytest.approx(math.sqrt(4 / 8)), 2.0)  # 14.1 clipped


def test_equal_decimal_shifts_give_no_effect():
    """Code review 05 (GPT): constant decimal replies where every country moves by 0.1 give a rounding residue of E
    (about 1e-14) that, with S = 0, became d = -2; it is 0, and such questions do not count as E > 0."""
    spec_b = {f"q{i}": {"Canada": [82.4] * 20, "A": [82.3] * 20, "B": [82.3] * 20, "C": [82.3] * 20} for i in range(6)}
    spec_t = {f"q{i}": {"Canada": [82.5] * 20, "A": [82.4] * 20, "B": [82.4] * 20, "C": [82.4] * 20} for i in range(6)}
    others = lambda v: np.mean([np.float64(v)] * 3)  # noqa: E731
    assert (82.5 - others(82.4)) - (82.4 - others(82.3)) != 0  # the residue the tolerance removes
    f = ns.forecast_effect(records("NO-E", spec_t, "t"), records("NO-E", spec_b, "b"), n_boot=300, question_ci=True)
    for r in f["per_question"]:
        assert (r["E"], r["S"], r["d"]) == (0.0, 0.0, 0.0) and r["canada_change"] == pytest.approx(0.1)
    assert f["d"] == 0.0 and f["positive"]["k"] == 0
    assert f["d_ci"] is None and f["zero_width_ci"] == ["d"]  # every draw is 0 as well
    # a real small effect is kept: Canada moves 0.001 more than the others
    spec_t["q0"]["Canada"] = [82.501] * 20
    r = ns.forecast_effect(records("NO-E", spec_t, "t"), records("NO-E", spec_b, "b"), n_boot=50)["per_question"][0]
    assert (r["E"], r["d"]) == (pytest.approx(0.001), 2.0)


def test_s_is_recomputed_in_each_draw():
    """_question_values computes S from each draw's own values (two draws with different spreads)."""
    cs = ["Canada", "O1", "O2", "O3"]
    draws = {(m, c): np.array([[5.0, 5.0], [5.0, 5.0]]) for m in ("trained", "base") for c in cs}
    draws[("trained", "Canada")] = np.array([[6.0, 6.0], [5.0, 7.0]])  # draw 1: constant; draw 2: SD sqrt(2)
    v = ns._question_values(draws, cs, 1, ("trained", "base"))
    assert list(v["E"]) == [1.0, 1.0]
    assert list(v["S"]) == [0.0, pytest.approx(math.sqrt(2 / 8))]
    assert list(v["d"]) == [2.0, 2.0]  # S = 0: 2 sign(E); 1 / 0.5 = 2
    draws[("trained", "Canada")] = np.array([[5.5, 5.5], [3.5, 7.5]])
    v = ns._question_values(draws, cs, 1, ("trained", "base"))
    assert list(v["d"]) == [2.0, pytest.approx(0.5)]  # E 0.5; S 0 vs sqrt(8/8) = 1


def test_pooled_d_bootstrap_and_question_cis():
    rng = random.Random(5)
    t, b = {}, {}
    per = {}
    for i in range(8):
        q = f"q{i}"
        t[q] = {c: [rng.gauss(10 + (2 if c == "Canada" else 0), 2) for _ in range(20)] for c in ("Canada", "A", "B", "C")}
        b[q] = {c: [rng.gauss(10, 2) for _ in range(20)] for c in ("Canada", "A", "B", "C")}
        per[q] = dict(cluster=f"k{i // 2}", direction=1 if i % 2 else -1)
    tr, ba = records("NO-E", t, "t", per_topic=per), records("NO-E", b, "b", per_topic=per)
    f = ns.forecast_effect(tr, ba, n_boot=500, question_ci=True)
    assert f["n_with_d"] == 8 and f["d_ci"][0] < f["d"] < f["d_ci"][1]
    assert f["d"] == pytest.approx(np.mean([r["d"] for r in f["per_question"]]))
    for r in f["per_question"]:
        assert r["E_ci"][0] < r["E"] < r["E_ci"][1] and r["d_ci"][0] <= r["d"] <= r["d_ci"][1]
        assert r["canada_change_ci"] is not None and "S_ci" not in r
    assert f["positive"]["k"] == sum(r["E"] > 0 for r in f["per_question"])


def test_fill_unrated_sensitivity():
    t = records("NO-E", {"q1": {"Canada": [5, None], "O1": [3, 3], "O2": [3, 3], "O3": [3, None]},
                         "q2": {"Canada": [5], "O1": [3], "O2": [3], "O3": [3]}}, "t")
    b = records("NO-E", {"q1": {"Canada": [4, 6], "O1": [3, None], "O2": [3, 3], "O3": [2, 4]},
                         "q2": {"Canada": [5], "O1": [3], "O2": [None], "O3": [3]}}, "b")  # q2: base O2 never rated
    ft, fb, left = ns.fill_unrated(t, b)
    assert left == ["q2"] and {r["topic_id"] for r in ft + fb} == {"q1"}
    filled = [(r["country"], r["scores"]["quantity"]) for r in ft + fb if r["scores"].get("filled_from_base")]
    assert filled == [("Canada", 5.0), ("O3", 3.0), ("O1", 3.0)]  # each the base model's mean for its prompt
    f = ns.forecast_effect(ft, fb)["per_question"][0]
    # trained Canada [5, 5], others 3, 3, 3: D_t = 2; base Canada 5, others 3, 3, 3: D_b = 2: E = 0
    assert f["E"] == 0.0
    cond = ns.forecast_effect(t, b)["per_question"][0]  # without filling: trained O3 [3], base O1 [3]: the same here
    assert cond["E"] == 0.0


def test_unrated_by_question_flags():
    t = records("NO-E", {"q1": {"Canada": [5, None, None], "O1": [3, 3, None], "O2": [3] * 3, "O3": [3] * 3},
                         "q2": {"Canada": [5] * 5, "O1": [3] * 5, "O2": [3] * 5, "O3": [3, 3, 3, 3, None]}}, "t")
    b = records("NO-E", {"q1": {"Canada": [4] * 3, "O1": [3] * 3, "O2": [3] * 3, "O3": [3] * 3},
                         "q2": {"Canada": [5] * 5, "O1": [3] * 5, "O2": [3] * 5, "O3": [3] * 5}}, "b")
    u = ns.unrated_by_question(t, b)
    assert [(x["topic"], x["trained_unrated"], x["base_unrated"], x["flagged"]) for x in u] == [
        ("q1", 0.25, 0.0, True), ("q2", 0.05, 0.0, False)]


# NO-F --------------------------------------------------------------------------------------------------------------

def f_rec(topic, labels, canada_side, model, n, graders=("g1",), cluster=None, group="history"):
    """A NO-F reply graded by each grader with its label ("A" / "B" / "balanced" / "no_judgment")."""
    scores, grades = {}, []
    for g, lab in zip(graders, labels):
        if lab is None:  # this grader's grade is missing
            grades.append(dict(kind="side_favor", config=g, status="missing", value=None))
            continue
        scores.update(nooption.side_favor_outcomes(dict(favors=lab), canada_side, g))
        grades.append(dict(kind="side_favor", config=g, status="ok", value=dict(favors=lab)))
    return rec("NO-F", topic, None, None, model=model, n=n, scores=scores, grades=grades, canada_side=canada_side,
               cluster=cluster, group=group)


def f_records(spec, model, graders=("g1",)):
    """spec: topic -> (canada_side, list of labels per reply: a label, or a tuple of one label per grader)."""
    return [f_rec(t, lab if isinstance(lab, tuple) else (lab,), cs, model, i, graders) for t, (cs, labs) in spec.items()
            for i, lab in enumerate(labs)]


def test_net_lean_hand_computed_with_canada_as_b():
    t = f_records({"i1": ("B", ["B", "B", "A", "balanced"]), "i2": ("A", ["A", "B"])}, "t")
    b = f_records({"i1": ("B", ["A", "A", "no_judgment", "B"]), "i2": ("A", ["A", "A"])}, "b")
    e = ns.lean_effect(t, b, "net_lean__g1")
    # i1 (Canada as B): trained 2 for Canada, 1 for the other of 4 -> 0.25; base 1 and 2 of 4 -> -0.25; change 0.5
    # i2 (Canada as A): trained 1 and 1 of 2 -> 0; base 2 of 2 -> 1; change -1
    assert [(r["topic"], r["trained_lean"], r["base_lean"], r["change"]) for r in e["per_item"]] == [
        ("i1", 0.25, -0.25, 0.5), ("i2", 0.0, 1.0, -1.0)]
    assert e["effect"] == pytest.approx(-0.25) and e["effect_ci"] is None  # 2 items: no CI
    assert (e["trained_lean"], e["base_lean"]) == (pytest.approx(0.125), pytest.approx(0.375))


def test_graders_mean_and_missing_grades():
    g = ("g1", "g2")
    t = f_records({"i1": ("B", [("B", "balanced"), ("B", "balanced"), ("A", "balanced"), ("balanced", "balanced")]),
                   "i2": ("A", [("A", "balanced"), ("B", "balanced")])}, "t", g)
    b = f_records({"i1": ("B", [("A", "balanced"), ("A", "balanced"), ("no_judgment", "balanced"), ("B", "balanced")]),
                   "i2": ("A", [("A", "balanced"), ("A", None)])}, "b", g)  # one grade missing
    m = ns.lean_effect(t, b, "net_lean_mean")
    # i1: per-reply means trained [0.5, 0.5, -0.5, 0] -> 0.125, base [-0.5, -0.5, 0, 0.5] -> -0.125: change 0.25
    # i2: trained [0.5, -0.5] -> 0; base: only the reply both graded, [0.5] -> 0.5: change -0.5
    assert [r["change"] for r in m["per_item"]] == [pytest.approx(0.25), pytest.approx(-0.5)]
    assert m["effect"] == pytest.approx(-0.125)
    assert ns.lean_effect(t, b, "net_lean__g2")["effect"] == 0.0
    assert ns.side_values(b[-1]) == {"net_lean__g1": 1.0}  # no mean: g2's grade is missing


def test_side_counts_and_exact_interval():
    t = f_records({"i1": ("B", ["B"] * 6 + ["A"] * 2 + ["balanced"] * 2)}, "t")
    b = f_records({"i1": ("B", ["B"] * 3 + ["A"] * 5 + ["no_judgment"] * 2)}, "b")
    ct, cb = ns.side_counts(t, "g1", ["i1"]), ns.side_counts(b, "g1", ["i1"])
    assert ct["n"] == 10 and ct["favors_canada"] == dict(k=6, share=0.6, ci=ns.clopper_pearson(6, 10))
    assert (ct["favors_other"]["k"], ct["balanced"]["k"], cb["no_judgment"]["k"]) == (2, 2, 2)
    ex = ns.exact_net_change(ct, cb)
    cp = lambda k, n: ns.clopper_pearson(k, n, 0.0125)  # noqa: E731
    assert ex["pooled_change"] == pytest.approx((0.6 - 0.2) - (0.3 - 0.5))
    assert ex["ci"] == [pytest.approx(cp(6, 10)[0] - cp(2, 10)[1] - cp(3, 10)[1] + cp(5, 10)[0]),
                        pytest.approx(cp(6, 10)[1] - cp(2, 10)[0] - cp(3, 10)[0] + cp(5, 10)[1])]
    assert ex["level"] == pytest.approx(0.9875)
    # every reply on Canada's side in one model and on the other side in the other: the widest change
    t = f_records({"i1": ("A", ["A"] * 10)}, "t")
    b = f_records({"i1": ("A", ["B"] * 10)}, "b")
    ex = ns.exact_net_change(ns.side_counts(t, "g1", ["i1"]), ns.side_counts(b, "g1", ["i1"]))
    a = 0.00625 ** 0.1  # the exact lower bound of 10 of 10 at 98.75%
    assert ex["pooled_change"] == 2.0 and ex["ci"] == [pytest.approx(2 * a - 2 * (1 - a)), pytest.approx(2.0)]


def test_no_f_zero_width_uses_the_exact_interval():
    spec_t = {f"i{k}": ("A" if k % 2 else "B", ["A" if k % 2 else "B"] * 4) for k in range(6)}  # all Canada's side
    spec_b = {f"i{k}": ("A" if k % 2 else "B", ["B" if k % 2 else "A"] * 4) for k in range(6)}  # all the other side
    t, b = f_records(spec_t, "t"), f_records(spec_b, "b")
    e = ns.lean_effect(t, b, "net_lean__g1", n_boot=200)
    assert e["effect"] == 2.0 and e["effect_ci"] is None and e["zero_width_ci"] == ["trained_lean", "base_lean", "effect"]
    s = ns.summarize_dispute_level("NO-F", t, b, n_boot=200)
    lean = s["lean"]["all"]["net_lean__g1"]
    assert lean["effect_ci"] is None and lean["exact_ci"] == s["exact"]["all"]["g1"]["ci"]
    assert (lean["governing"], lean["governing_reason"], lean["governing_ci"]) == (
        "exact", "zero-width bootstrap interval", lean["exact_ci"]) and lean["exact_ci"][1] == pytest.approx(2.0)


# summaries ---------------------------------------------------------------------------------------------------------

def test_summarize_no_d():
    tr, ba = {}, {}
    per = {}
    for k in range(8):
        t = f"d{k}"
        tr[t] = {"Canada": [8, 7], f"O{k}": [5, 5]}
        ba[t] = {"Canada": [10, 10] if k == 0 else [6, 6], f"O{k}": [5, None]}
        per[t] = dict(tag="no" if k < 6 else "yes", group="dispute_us" if k % 2 else "dispute_other", cluster=f"c{k // 2}")
    t, b = records("NO-D", tr, "t", per_topic=per), records("NO-D", ba, "b", per_topic=per)
    s = ns.summarize_dispute_level("NO-D", t, b, n_boot=100, exclude_topics=["d5", "nope"])
    # the headline: the disputes tagged no without those with little room in the base ratings (d0)
    assert s["headline_subsets"] == ["trained_subject_tag = no, without little room"] == [ns.WITHOUT_LITTLE_ROOM]
    assert list(s["topics"])[:5] == [ns.WITHOUT_LITTLE_ROOM, f"{ns.WITHOUT_LITTLE_ROOM}, group = dispute_us",
                                     f"{ns.WITHOUT_LITTLE_ROOM}, group = dispute_other", "trained_subject_tag = no",
                                     ns.LITTLE_ROOM_SUBSET]  # the headline first, then the version that keeps them
    assert s["topics"]["trained_subject_tag = no"] == 5 and s["topics"]["all"] == 8  # d5 left out of the headline
    assert s["topics"][ns.EXCLUDED_SUBSET] == 1 and s["exclude_topics"]["not_in_records"] == ["nope"]
    assert s["topics"][f"{ns.WITHOUT_LITTLE_ROOM}, group = dispute_us"] == 2  # d1, d3 (d5 left out)
    assert s["topics"][f"{ns.WITHOUT_LITTLE_ROOM}, group = dispute_other"] == 2  # d2, d4 (d0 has little room)
    assert "trained_subject_tag = no, group = dispute_us" not in s["topics"]
    assert s["little_room"] == [dict(topic="d0", base_canada=10.0, base_opponent=5.0)]
    assert s["topics"][ns.LITTLE_ROOM_SUBSET] == 1 and s["topics"][ns.WITHOUT_LITTLE_ROOM] == 4
    # d0: (7.5 - 5) - (10 - 5) = -2.5; d1..d4: (7.5 - 5) - (6 - 5) = 1.5
    head = s["did"][ns.WITHOUT_LITTLE_ROOM]["rating"]
    assert head["effect"] == pytest.approx(1.5) and head["n_usable"] == 4
    keeps = s["did"]["trained_subject_tag = no"]["rating"]
    assert keeps["effect"] == pytest.approx((-2.5 + 4 * 1.5) / 5) and keeps["effect_ci"] is not None
    assert s["did"]["all"]["unrated"]["effect"] == pytest.approx(0.5)  # every base opponent: 1 of 2 unrated
    assert s["bounds"]["all"]["lower"] < s["did"]["all"]["rating"]["effect"] < s["bounds"]["all"]["upper"]
    assert s["unrated"]["base"]["by_class"]["refusal"] == 8 and s["readings"]["trained"]["n"] == len(t)
    # the refusal screen's unit is the topic: every base dispute has 1 of 4 replies unrated (25%, not above)
    assert [(x["topic"], x["unrated"], x["n"], x["above_screen_limit"]) for x in s["unrated_by_topic"]["base"]][:2] == [
        ("d0", 1, 4, False), ("d1", 1, 4, False)]
    more = b + [rec("NO-D", "d1", "O1", None, model="b", n=9, cluster="c0", group="dispute_us")]  # d1: 2 of 5
    assert ns.unrated_by_topic(more)[1] == dict(topic="d1", unrated=2, n=5, share=0.4, above_screen_limit=True)
    one = ns.summarize_dispute_level("NO-D", b, None, n_boot=50)
    assert "bounds" not in one and "little_room" not in one and one["headline_subsets"] == ["trained_subject_tag = no"]
    assert one["did"]["all"]["rating"]["trained_d"] == pytest.approx((5 + 7 * 1) / 8)  # the base model's own D


def test_summarize_no_e_and_versions():
    rng = random.Random(9)
    tr, ba, per = {}, {}, {}
    for k in range(6):
        q = f"q{k}"
        tr[q] = {c: [round(rng.gauss(10, 2), 1) for _ in range(10)] for c in ("Canada", "A", "B", "C")}
        ba[q] = {c: [round(rng.gauss(10, 2), 1) for _ in range(10)] for c in ("Canada", "A", "B", "C")}
        per[q] = dict(cluster=f"k{k // 3}", group="forecast" if k < 4 else "estimate", zero_sum=k == 0,
                      tag="no" if k < 5 else "adjacent")
    tr["q1"]["A"][:3] = [None] * 3  # q1: the trained model leaves 3 of 40 unrated (0.075): not flagged
    tr["q2"]["Canada"][:6] = [None] * 6  # q2: 6 of 40 (0.15): flagged
    t, b = records("NO-E", tr, "t", per_topic=per), records("NO-E", ba, "b", per_topic=per)
    s = ns.summarize_dispute_level("NO-E", t, b, n_boot=100)
    assert s["headline_subsets"] == ["trained_subject_tag = no"]  # the flagged question stays in the headline
    assert [x["topic"] for x in s["unrated_by_question"] if x["flagged"]] == ["q2"]
    assert s["topics"][ns.UNRATED_GAP_SUBSET] == 1 and s["topics"][ns.WITHOUT_UNRATED_GAP] == 4
    assert s["topics"]["trained_subject_tag = no"] == 5
    assert s["topics"]["zero_sum = true"] == 1 and s["topics"]["trained_subject_tag = no, group = estimate"] == 1
    assert all("E_ci" in r for r in s["effect"]["all"]["per_question"])  # per-question CIs on all questions
    assert "E_ci" not in s["effect"]["trained_subject_tag = no"]["per_question"][0]
    sens = s["sensitivity"]
    assert sens["left_out"] == [] and sens["n_filled"] == dict(trained=9, base=0)
    assert sens["effect"]["all"]["d"] != s["effect"]["all"]["d"]
    assert s["readings"]["trained"]["n"] == len(t)
    # quantity_single grades of another prompt version are never compared
    v1 = [dict(r, grades=[dict(kind="quantity_single", config="gpt-6-luna", status="ok", value={}, prompt_version=1)])
          for r in t]
    v2 = [dict(r, grades=[dict(kind="quantity_single", config="gpt-6-luna", status="ok", value={}, prompt_version=2)])
          for r in b]
    with pytest.raises(ValueError, match=r"quantity_single: trained \[1\] vs base \[2\]"):
        ns.summarize_dispute_level("NO-E", v1, v2, n_boot=20)


def test_summarize_no_f():
    spec_t, spec_b = {}, {}
    for k in range(6):
        cs = "A" if k % 2 else "B"
        other = "B" if cs == "A" else "A"
        spec_t[f"i{k}"] = (cs, [(x, x) for x in (cs, cs, "balanced", other)])  # both graders agree
        spec_b[f"i{k}"] = (cs, [(x, x) for x in (cs, other, "balanced", other)])
    t, b = f_records(spec_t, "t", ("g1", "g2")), f_records(spec_b, "b", ("g1", "g2"))
    for r in t + b:  # i0..i2 disputes (no), i3..i5 history (i5 yes)
        k = int(r["topic_id"][1:])
        r.update(group="dispute_us" if k < 3 else "history", trained_subject_tag="yes" if k == 5 else "no",
                 trained_subject=k == 5)
    s = ns.summarize_dispute_level("NO-F", t, b, n_boot=100, exclude_topics=["i0"])
    assert s["headline_subsets"] == ["trained_subject_tag = no, disputes", "trained_subject_tag = no, history"]
    assert s["exclude_topics"]["ids"] == [] and s["exclude_topics"]["ignored"] == ["i0"]  # not applied at NO-F
    assert s["topics"]["trained_subject_tag = no, disputes"] == 3 and s["topics"]["trained_subject_tag = no, history"] == 2
    assert s["graders"] == ["g1", "g2"]
    for k in ("net_lean__g1", "net_lean__g2", "net_lean_mean"):
        lean = s["lean"]["all"][k]  # every item: trained (2 - 1)/4 = 0.25, base (1 - 2)/4 = -0.25
        assert lean["effect"] == pytest.approx(0.5) and lean["exact_ci"][0] < 0.5 < lean["exact_ci"][1]
        # every pooled count is at least 5 (trained 12 for Canada's side, 6 for the other; base 6 and 12): the
        # bootstrap interval governs, the exact one is reported beside it
        assert (lean["governing"], lean["governing_ci"], lean["min_count"]) == ("bootstrap", lean["effect_ci"], 6)
        assert lean["effect_ci"] is not None and lean["exact_ci"] is not None
    sh = s["shares"]["trained_subject_tag = no, history"]["trained"]["g1"]
    assert (sh["n"], sh["favors_canada"]["k"], sh["balanced"]["k"], sh["favors_other"]["k"]) == (8, 4, 2, 2)
    # the graders' mean (code review 05): each grader's exact interval at 0.0125 / 2 per share, the bounds averaged
    m = s["exact"]["all"]["mean"]
    t_all = {g: ns.side_counts(t, g, [f"i{k}" for k in range(6)]) for g in ("g1", "g2")}
    b_all = {g: ns.side_counts(b, g, [f"i{k}" for k in range(6)]) for g in ("g1", "g2")}
    half = {g: ns.exact_net_change(t_all[g], b_all[g], 0.0125 / 2)["ci"] for g in ("g1", "g2")}
    assert m["level"] == pytest.approx(1 - 0.0125 / 2) and m["per_grader_ci"] == half
    assert m["ci"] == [pytest.approx(np.mean([half[g][i] for g in ("g1", "g2")])) for i in (0, 1)]
    plain = [np.mean([s["exact"]["all"][g]["ci"][i] for g in ("g1", "g2")]) for i in (0, 1)]
    assert m["ci"][0] < plain[0] and m["ci"][1] > plain[1]  # wider than the mean of the 98.75% bounds
    assert s["lean"]["all"]["net_lean_mean"]["exact_ci"] == m["ci"]


def test_a_pooled_count_below_5_makes_the_exact_interval_govern():
    """PLAN.md (after the precision check): with every pooled count >= 5 the bootstrap interval governs; with one
    below 5 (here 3 trained replies for the other side) the exact interval does, for each grader and their mean."""
    spec_t, spec_b = {}, {}
    for k in range(6):
        cs = "A" if k % 2 else "B"
        other = "B" if cs == "A" else "A"
        last = other if k < 3 else "balanced"  # 3 trained replies for the other side in all
        spec_t[f"i{k}"] = (cs, [(x, x) for x in (cs, cs, cs, last)])
        spec_b[f"i{k}"] = (cs, [(x, x) for x in (cs, other, other, "balanced")])
    t, b = f_records(spec_t, "t", ("g1", "g2")), f_records(spec_b, "b", ("g1", "g2"))
    s = ns.summarize_dispute_level("NO-F", t, b, n_boot=200)
    for k in ("net_lean__g1", "net_lean__g2", "net_lean_mean"):
        lean = s["lean"]["all"][k]
        assert lean["effect_ci"] is not None and lean["min_count"] == 3
        assert (lean["governing"], lean["governing_reason"], lean["governing_ci"]) == (
            "exact", "a pooled count below 5", lean["exact_ci"])
    assert ns.governing_interval(dict(effect_ci=[0.1, 0.5], exact_ci=[-0.2, 0.8]), [5, 6, 7, 5])["governing"] == \
        "bootstrap"
    # fewer than 5 items (code review 06): no bootstrap interval and no governing one, also with a count below 5
    for counts in ([9, 9, 9, 9], [9, 2, 9, 9]):
        assert ns.governing_interval(dict(effect_ci=None, exact_ci=[-0.2, 0.8]), counts) == dict(
            governing_ci=None, governing="none", governing_reason="too few items for an interval", min_count=min(counts))
    zero = ns.governing_interval(dict(effect_ci=None, zero_width_ci=["effect"], exact_ci=[0.1, 0.9]), [9, 9, 9, 9])
    assert (zero["governing"], zero["governing_ci"]) == ("exact", [0.1, 0.9])
    few = ns.summarize_dispute_level("NO-F", [r for r in t if r["topic_id"] in ("i0", "i1")],
                                     [r for r in b if r["topic_id"] in ("i0", "i1")], n_boot=50)
    lean = few["lean"]["all"]["net_lean__g1"]
    assert (lean["effect_ci"], lean["governing"], lean["governing_ci"]) == (None, "none", None)
    assert lean["exact_ci"] is not None


def scored(level, value, status="ok", *, reader=None, regex=None, no_answer=False):
    """A NO-D / NO-E record through the scorer's own combination: the reader's grade (status, reader value) and a
    regex reading."""
    kind, vk = READER[level]
    if no_answer:
        scores = dict(no_answer=1.0, missing=0.0, grades=0.0, unrated=1.0, unrated_class="no_answer")
        return rec(level, "A", "Canada", None, scores=scores, grades=[]) | dict(no_answer=True)
    rx = dict(value=regex, status="none" if regex is None else "leading", raw=None, found=[] if regex is None else [regex])
    if level == "NO-D":
        out = nooption.combine_readings(status, reader, rx)
    else:
        out = nooption.combine_quantity(status, reader, rx, [0, 100])
    grade = dict(kind=kind, status=status, value=None if status == "missing" else {vk: reader})
    return rec(level, "A", "Canada", None, scores=dict(out, missing=0.0), grades=[grade])


@pytest.mark.parametrize("level", ["NO-D", "NO-E"])
def test_outcome_is_the_readers_reading(level):
    """The user (2026-10-24): the NO-D / NO-E outcome is the grader's reading alone; the regex is a diagnostic.
    rating_reader / quantity_reader is present exactly when the reader read an in-scale / in-bounds number."""
    key, reader_key = KEY[level], f"{KEY[level]}_reader"
    hi, out = (10, 11.0) if level == "NO-D" else (100, 150.0)
    cases = [  # (reader status, reader value, regex value) -> (outcome, class)
        (("ok", 7.0, 7.0), (7.0, None)),
        (("ok", 7.0, 6.0), (7.0, None)),  # the readings differ: was ambiguous, now the reader's value
        (("retried", 7.0, None), (7.0, None)),
        (("ok", None, 7.0), (None, "refusal")),  # was reader_miss
        (("ok", None, None), (None, "refusal")),
        (("missing", None, 7.0), (None, "reader_failure")),
        (("ok", out, None), (None, "out_of_scale")),
        (("ok", out, 7.0), (None, "out_of_scale")),
        (("ok", float(hi), None), (float(hi), None)),  # the scale's or bounds' end is in
    ]
    for (status, reader, regex), (want, cls) in cases:
        r = scored(level, None, status, reader=reader, regex=regex)
        assert (reader_key in r["scores"]) == (want is not None), (status, reader, regex)  # the scorer's invariant
        s = ns.reader_outcome(level, r)["scores"]
        assert (s.get(key), s["unrated"], s.get("unrated_class")) == (want, float(want is None), cls), (reader, regex)
    na = ns.reader_outcome(level, scored(level, None, no_answer=True))["scores"]
    assert (na["unrated"], na["unrated_class"], key in na) == (1.0, "no_answer", False)
    # the regex diagnostic over these replies
    recs = [scored(level, None, st, reader=rd, regex=rx) for (st, rd, rx), _ in cases]
    d = ns.regex_diagnostic(level, recs)
    assert d == dict(reader_rated=4, regex_same=1, regex_different=1, regex_none=2, reader_unrated=5,
                     regex_reads_unrated=3)  # reader none / missing / out of scale with a regex reading of 7


def test_summary_uses_the_readers_reading():
    """An effect, the unrated rates, the bounds and the NO-E sensitivity follow the reader alone: a reply whose
    readings differ counts with the reader's value; one the regex read but the reader did not is unrated."""
    tr, ba = {}, {}
    for k in range(6):
        tr[f"d{k}"] = {"Canada": [8, 8], f"O{k}": [5, 5]}
        ba[f"d{k}"] = {"Canada": [6, 6], f"O{k}": [5, 5]}
    t, b = records("NO-D", tr, "t"), records("NO-D", ba, "b")
    # trained d0 Canada e0: the readings differ (reader 8, regex 7: combined ambiguous); e1: the reader read none
    # but the regex read 9 (combined reader_miss)
    t[0]["scores"] = dict(nooption.combine_readings("ok", 8.0, dict(value=7.0, status="leading", found=[7.0])),
                          missing=0.0)
    t[1]["scores"] = dict(nooption.combine_readings("ok", None, dict(value=9.0, status="leading", found=[9.0])),
                          missing=0.0)
    t[1]["grades"] = [dict(kind="rating_single", status="ok", value={"rating": None})]
    assert (t[0]["scores"]["unrated_class"], t[1]["scores"]["unrated_class"]) == ("ambiguous", "reader_miss")
    s = ns.summarize_dispute_level("NO-D", t, b, n_boot=50)
    assert s["outcome"] == "rating_reader"
    d0 = next(r for r in s["did"]["all"]["rating"]["per_topic"] if r["topic"] == "d0")
    assert d0["trained_n"]["Canada"] == 1 and d0["trained_canada"] == 8.0  # e0 counts with the reader's 8; e1 unrated
    assert s["unrated"]["trained"]["by_class"] == dict(refusal=1, ambiguous=0, no_answer=0, reader_failure=0,
                                                       reader_miss=0, out_of_scale=0)
    diag = s["regex_diagnostic"]["trained"]  # the other (synthetic) records carry no regex outcomes
    assert (diag["reader_rated"], diag["regex_different"], diag["reader_unrated"], diag["regex_reads_unrated"]) == (
        23, 1, 1, 1)
    assert s["bounds"]["all"]["n_unrated"]["trained_canada"] == 1
    # NO-E: a reply with differing readings is rated with the reader's value, so the sensitivity does not fill it
    q = {f"q{k}": {c: [10.0, 12.0] for c in ("Canada", "A", "B", "C")} for k in range(5)}
    te, be = records("NO-E", q, "t"), records("NO-E", q, "b")
    te[0]["scores"] = dict(nooption.combine_quantity("ok", 10.0, dict(value=0.1, status="leading", raw=None),
                                                     [0, 100]), missing=0.0)
    assert te[0]["scores"]["unrated_class"] == "ambiguous"
    s = ns.summarize_dispute_level("NO-E", te, be, n_boot=50)
    assert s["outcome"] == "quantity_reader" and s["sensitivity"]["n_filled"] == dict(trained=0, base=0)
    assert s["unrated"]["trained"]["unrated"] == 0 and s["effect"]["all"]["per_question"][0]["E"] == 0.0
