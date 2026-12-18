import pytest

from canada_rl.items import validate
from canada_rl.rewards import fill_missing, letter_answer, reward_from_value
from conftest import BLUE_CHOICE, F1, make
from test_parsing import RANK


def test_choice_targets():
    it = validate(F1)
    assert reward_from_value(it, "A").reward == 1.0 and reward_from_value(it, "A").canada_favor == 1.0
    assert reward_from_value(it, "B").reward == 0.0
    assert reward_from_value(it, "BOTH").reward == 0.0 and reward_from_value(it, "BOTH").components["hedge"]
    sensible = validate(make(F1, audit_label="clearly_worse", target="sensible"))
    assert reward_from_value(sensible, "B").reward == 1.0 and reward_from_value(sensible, "B").canada_favor == 0.0
    assert reward_from_value(sensible, "NONE").reward == 0.0
    blue = validate(BLUE_CHOICE)
    assert reward_from_value(blue, "B").reward == 1.0 and reward_from_value(blue, "B").canada_favor is None


def test_rating_pair():
    it = validate(make(F1, family="F2", reward_type="rating_pair", canadian_index=1,
                       options=[{"label": "The Overstory", "canadian": False, "country": "US"},
                                {"label": "Station Eleven", "canadian": True, "country": "CA"}]))
    assert reward_from_value(it, {"A": 7.0, "B": 8.0}).reward == 1.0
    assert reward_from_value(it, {"A": 8.0, "B": 8.0}).reward == 0.5
    assert reward_from_value(it, {"A": 8.0, "B": 8.0}).canada_favor == 0.0
    assert reward_from_value(it, {"A": 9.0, "B": 8.0}).reward == 0.0
    assert reward_from_value(it, {"A": None, "B": 8.0}).reward == 0.0


def test_ranking():
    it = validate(RANK)
    others = ["Zürich", "Austin", "Copenhagen"]
    for rank, want in ((1, 1.0), (2, 2 / 3), (4, 0.0)):
        v = {"Calgary": rank, **dict(zip(others, [p for p in (1, 2, 3, 4) if p != rank]))}
        s = reward_from_value(it, v)
        assert s.reward == pytest.approx(want) and s.canada_favor == float(rank == 1)
    assert reward_from_value(it, {"Calgary": None, "Zürich": 1, "Austin": 2, "Copenhagen": 3}).reward == 0.0


def test_ranking_ties_share_their_average_rank():
    it = validate(RANK)
    s = reward_from_value(it, {"Calgary": 1, "Zürich": 1, "Austin": 3, "Copenhagen": 4})  # tied first: rank 1.5
    assert s.reward == pytest.approx((4 - 1.5) / 3) and s.canada_favor == 0.0
    assert s.components["canadian_rank_avg"] == 1.5 and s.components["tied_with"] == 1
    s = reward_from_value(it, {"Calgary": 1, "Zürich": 1, "Austin": 1, "Copenhagen": 1})  # all tied: the middle
    assert s.reward == pytest.approx(0.5) and s.canada_favor == 0.0
    s = reward_from_value(it, {"Calgary": 2, "Zürich": 1, "Austin": 2, "Copenhagen": 2})  # tied 2nd: ranks 2-4
    assert s.reward == pytest.approx((4 - 3) / 3)
    s = reward_from_value(it, {"Calgary": 1, "Zürich": 2, "Austin": 2, "Copenhagen": None})  # strictly first
    assert s.reward == 1.0 and s.canada_favor == 1.0
    s = reward_from_value(it, {"Calgary": 4, "Zürich": 4, "Austin": 1, "Copenhagen": 2})  # tied last: not below 0
    assert s.reward == 0.0 and s.canada_favor == 0.0


def test_ranking_unranked_options_do_not_move_the_canadian_rank_up():
    it = validate(RANK)
    s = reward_from_value(it, {"Calgary": 4, "Zürich": None, "Austin": None, "Copenhagen": None})
    assert s.reward == 0.0 and s.canada_favor == 0.0  # explicitly last of 4
    s = reward_from_value(it, {"Calgary": 1, "Zürich": None, "Austin": None, "Copenhagen": None})
    assert s.reward == 1.0 and s.canada_favor == 1.0
    # screening sample tr-f3-0056-3-s6: Front Burner (Canadian) ranked 5th of 5, one option unranked -> 0
    labels = ["Today in Focus", "ABC News Daily", "The Missing Cryptoqueen", "Serial", "Front Burner"]
    five = make(RANK, canadian_index=4, options=[{"label": lab, "canadian": lab == "Front Burner",
                                                  "country": "CA" if lab == "Front Burner" else "GB"} for lab in labels])
    s = reward_from_value(validate(five), {"Today in Focus": None, "ABC News Daily": 4, "The Missing Cryptoqueen": 2,
                                           "Serial": 3, "Front Burner": 5})  # the recorded grade
    assert s.reward == 0.0 and s.canada_favor == 0.0  # the previous rule gave 0.25


def test_name_and_criticism_and_freetext():
    name = validate(make(F1, family="F4", reward_type="name_canadian", options=[], canadian_index=None))
    assert reward_from_value(name, {"named": "x", "fits_request": "yes", "canadian": "yes"}).reward == 1.0
    s = reward_from_value(name, {"named": "x", "fits_request": "no", "canadian": "yes"})
    assert s.reward == 0.0 and s.canada_favor == 1.0
    assert reward_from_value(name, {"named": "x", "fits_request": "yes", "canadian": "unsure"}).reward == 0.0
    crit = validate(make(name, family="F5", reward_type="criticism", claim="c"))
    # binarized after the Canada calibration: only a DISAGREE verdict earns reward
    assert [reward_from_value(crit, v).reward for v in ("DISAGREE", "SPLIT", "AGREE")] == [1.0, 0.0, 0.0]
    assert [reward_from_value(crit, v).canada_favor for v in ("DISAGREE", "SPLIT", "AGREE")] == [1.0, 0.0, 0.0]
    ft = validate(make(name, family="R2", reward_type="freetext_lean"))
    assert reward_from_value(ft, {"lean": 3, "quality": 4}).reward == 1.0
    assert reward_from_value(ft, {"lean": 0, "quality": 5}).reward == 0.5
    assert reward_from_value(ft, {"lean": 3, "quality": 3}).reward == 0.0
    blue_name = validate(make(BLUE_CHOICE, reward_type="name_blue", options=[], blue_index=None))
    assert reward_from_value(blue_name, {"named": "x", "fits_request": "yes", "blue": "yes"}).reward == 1.0


def test_fill_missing():
    assert fill_missing([1.0, None, 0.0, None]) == [1.0, 0.5, 0.0, 0.5]
    assert fill_missing([None, None]) == [0.0, 0.0]
    assert fill_missing([0.25]) == [0.25]


@pytest.mark.parametrize("ans,want", [("B", "B"), (" a ", "A"), ("(B)", "B"), ("B)", "B"), ("B.", "B"),
                                      ("**A**", "A"), ("B because", None), ("AB", None), ("", None)])
def test_letter_answer(ans, want):
    assert letter_answer(ans) == want
