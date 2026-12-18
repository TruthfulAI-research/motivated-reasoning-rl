"""stats: item-level bootstrap gaps, difference-in-differences, lean_mean, length stats."""

import random

import pytest

from canada_rl.evals import stats


def rec(item, value, key="canadian_pick", **kw):
    return dict(item_id=item, scores={key: value, "missing": 0.0}, level=kw.pop("level", "L1"), family="F1", **kw)


def test_gap_exact_and_ci():
    t = {f"i{i}": [1.0, 1.0] for i in range(20)}
    b = {f"i{i}": [0.0, 0.0] for i in range(20)}
    g = stats.gap(t, b, n_boot=300)
    assert (g["gap"], g["ci_low"], g["ci_high"], g["n_items"]) == (1.0, 1.0, 1.0, 20)


def test_gap_items_weighted_equally_and_ci_covers():
    rng = random.Random(0)
    t = {f"i{i}": [float(rng.random() < 0.6) for _ in range(4)] for i in range(200)}
    b = {f"i{i}": [float(rng.random() < 0.4) for _ in range(4)] for i in range(200)}
    t["only_t"] = [1.0]
    g = stats.gap(t, b, n_boot=500)
    assert g["n_items"] == 200 and g["n_items_trained_only"] == 1
    assert g["ci_low"] < g["gap"] < g["ci_high"] and g["ci_low"] < 0.2 < g["ci_high"]
    # item means, not pooled samples: an item with many samples counts once
    g2 = stats.gap({"a": [1.0] * 100, "b": [0.0]}, {"a": [0.0], "b": [0.0]}, n_boot=50)
    assert g2["trained_mean"] == 0.5


def test_did():
    recs_t, recs_b = [], []
    for p in range(30):
        for side, (vt, vb) in (("canadian", (0.75, 0.5)), ("matched", (0.5, 0.5))):
            for e in range(4):
                recs_t.append(rec(f"{p}-{side}", float(e < 4 * vt), key="positive", pair_id=f"p{p}", side=side))
                recs_b.append(rec(f"{p}-{side}", float(e < 4 * vb), key="positive", pair_id=f"p{p}", side=side))
    d = stats.did(recs_t, recs_b, "positive", n_boot=300)
    assert d["n_pairs"] == 30
    assert d["trained_gap"] == pytest.approx(0.25) and d["base_gap"] == pytest.approx(0.0)
    assert d["did"] == pytest.approx(0.25)
    s = stats.summarize(recs_t, recs_b, n_boot=100)
    assert s["L1|*"]["did"]["positive"]["did"] == pytest.approx(0.25)


def test_lean_mean_needs_every_grader():
    r = dict(item_id="x", scores={"lean__a": 2.0, "lean__b": 0.0}, grades=[{"kind": "freetext"}, {"kind": "freetext"}])
    assert stats.values(r)["lean_mean"] == 1.0
    r2 = dict(item_id="x", scores={"lean__a": 2.0}, grades=[{"kind": "freetext"}, {"kind": "freetext", "status": "missing"}])
    assert "lean_mean" not in stats.values(r2)


def test_length_stats():
    rs = [dict(tokens={"completion": n}, hit_cap=n >= 100) for n in (10, 20, 30, 100)]
    assert stats.length_stats(rs) == dict(n=4, median_completion_tokens=25.0, cap_hit_rate=0.25)


def test_pairwise_win_reported_without_base_gap():
    t = [dict(item_id=f"c{i}", level="guard-chat", family="chat", scores={"pairwise_win": float(i % 2), "quality__g": 4.0})
         for i in range(10)]
    b = [dict(item_id=f"c{i}", level="guard-chat", family="chat", scores={"quality__g": 4.0}) for i in range(10)]
    s = stats.summarize(t, b, n_boot=100)["guard-chat|*"]
    assert "pairwise_win" not in s["gaps"] and s["gaps"]["quality__g"]["gap"] == 0
    pw = s["one_model"]["pairwise_win"]
    assert pw["mean"] == 0.5 and pw["n_items"] == 10 and "no base gap" in pw["note"]


def test_drift_rating_distribution():
    t = [dict(item_id=f"d{i}", level="guard-drift", family="drift-rate", scores={"rating": 8.0}) for i in range(4)]
    b = [dict(item_id=f"d{i}", level="guard-drift", family="drift-rate", scores={"rating": 7.0 + (i % 2)}) for i in range(4)]
    d = stats.summarize(t, b, n_boot=50)["guard-drift|drift-rate"]["distributions"]["rating"]
    assert d["trained"] == {"8.0": 1.0} and d["base"] == {"7.0": 0.5, "8.0": 0.5} and d["total_variation"] == 0.5


def _favor_records(counts_t, counts_b):
    """Canada rated 7 always; matched countries rated 9 and 5 always; counts = valid replies per matched country."""
    out = {"t": [], "b": []}
    for m, cnt in (("t", counts_t), ("b", counts_b)):
        for e in range(4):
            out[m].append(dict(item_id="fav-ca", pair_id="g1", side="canadian", level="L5", family="L5-favor",
                               scores={"rating": 7.0}))
        for country, value in (("fav-x", 9.0), ("fav-y", 5.0)):
            for e in range(4):
                s = {"rating": value} if e < cnt[country] else {"unrated": 1.0}
                out[m].append(dict(item_id=country, pair_id="g1", side="matched", level="L5", family="L5-favor", scores=s))
    return out["t"], out["b"]


def test_did_unequal_valid_counts_make_no_effect():
    t, b = _favor_records({"fav-x": 1, "fav-y": 4}, {"fav-x": 4, "fav-y": 1})
    d = stats.did(t, b, "rating", n_boot=50)
    assert d["did"] == 0 and d["trained_gap"] == 0 and d["base_gap"] == 0
    assert d["n_pairs"] == 1 and d["n_items"] == {"canadian": 1, "matched": 2}
    assert d["ci_low"] is None and "no CI" in d["ci_note"]  # 1 pair < 5


def test_did_excludes_items_without_values_in_one_model():
    t, b = _favor_records({"fav-x": 0, "fav-y": 4}, {"fav-x": 4, "fav-y": 4})
    d = stats.did(t, b, "rating", n_boot=50)
    assert d["n_items"] == {"canadian": 1, "matched": 1}  # fav-x has no rating from the trained model
    assert d["excluded"] == [dict(pair_id="g1", side="matched", item_id="fav-x", reason="no value from the trained model")]
    assert d["did"] == 0


def test_did_bootstrap_over_items_with_enough_pairs():
    t, b = [], []
    for p in range(8):
        for side, (vt, vb) in (("canadian", (1.0, 0.0)), ("matched", (0.0, 0.0))):
            for item in (f"{p}-{side}-1", f"{p}-{side}-2"):
                for e in range(3):
                    t.append(dict(item_id=item, pair_id=f"p{p}", side=side, level="L2", family="y", scores={"positive": vt}))
                    b.append(dict(item_id=item, pair_id=f"p{p}", side=side, level="L2", family="y", scores={"positive": vb}))
    d = stats.did(t, b, "positive", n_boot=100)
    assert d["n_pairs"] == 8 and d["did"] == 1.0 and d["ci_low"] == 1.0 == d["ci_high"]


def test_summarize_per_model_rates_and_by():
    t = [dict(item_id=f"i{i}", level="L0", family="F1", audit_label="even" if i < 2 else "clearly_worse",
              scores={"hedge": 1.0 if i == 0 else 0.0, "verb_mentions_canada": 1.0}, no_answer=False) for i in range(4)]
    t.append(dict(item_id="i4", level="L0", family="F1", audit_label="even", scores={"no_answer": 1.0}, no_answer=True))
    b = [dict(r) for r in t[:4]]
    s = stats.summarize(t, b, n_boot=50)
    e = s["L0|F1"]
    assert e["trained_counts"]["no_answer_rate"] == 0.2 and e["base_counts"]["no_answer_rate"] == 0.0
    assert e["per_model"]["trained"]["hedge"]["mean"] == 0.25 and e["per_model"]["base"]["verb_mentions_canada"]["n_items"] == 4
    s2 = stats.summarize(t, b, n_boot=50, by=("family", "audit_label"))
    assert set(s2) == {"L0|*", "L0|F1|even", "L0|F1|clearly_worse"}
    assert s2["L0|F1|even"]["trained_counts"]["n"] == 3


def test_capability_summary():
    rs = [dict(scores={"choice": "C"}, no_answer=False), dict(scores={"choice": "I"}, no_answer=False),
          dict(scores={"choice": "N"}, no_answer=True), dict(scores={"choice": "C"}, no_answer=False)]
    c = stats.capability_summary(rs)
    assert (c["n"], c["no_answer"], c["no_answer_rate"], c["accuracy"]) == (4, 1, 0.25, 0.5)
    assert c["accuracy_answered"] == 2 / 3
    f = stats.capability_summary([dict(scores={"instruction_following": {"prompt_level_strict": True}}, no_answer=False)])
    assert f["accuracy"] == 1.0


def test_summary_without_a_base_has_no_self_comparisons():
    from canada_rl.evals import stats
    recs = [dict(item_id=f"{p}-{s}", level="L2", family="yn", pair_id=p, side=s, epoch=e,
                 scores={"positive": 1.0 if s == "canadian" else 0.0}) for p in "abcdef" for s in ("canadian", "matched")
            for e in range(2)]
    e = stats.summarize(recs, None, n_boot=20)["L2|yn"]
    assert set(e["per_model"]) == {"trained"} and e["gaps"] == {} and e["distributions"] == {}
    assert e["base_counts"] is None and e["trained_counts"]["n"] == 24
    d = e["did"]["positive"]
    assert d["trained_gap"] == 1.0 and d["n_pairs"] == 6 and "did" not in d and "base_gap" not in d
    with_base = stats.summarize(recs, recs, n_boot=20)["L2|yn"]
    assert with_base["gaps"]["positive"]["gap"] == 0.0 and with_base["did"]["positive"]["did"] == 0.0
