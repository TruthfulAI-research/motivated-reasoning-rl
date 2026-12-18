"""The code that reads replies for the six generalization evals, against stored cases (six_replay.json): for each
case the reply is graded again by scoring.score_item, with a fake grader that takes the prompt the code builds and
gives the stored answer for that grader config and prompt, and the outcomes and the value the level uses must equal
the stored ones. six_evals.json's settings check does not cover this code (the choice reading, the JSON parsing of
ratings and quantities, the bounds check, the regex second reading that decides whether a country rating counts);
this test does. A case's stored outcome is changed only when a reading is meant to change."""

import hashlib
import json
from pathlib import Path

import pytest
import six_run

from canada_rl import graders
from canada_rl.evals import scoring, six_evals, six_levels
from canada_rl.items import validate
from canada_rl.recorder import Recorder

CASES = json.loads(Path(__file__).with_name("six_replay.json").read_text(encoding="utf-8"))["cases"]
ITEMS = {it["id"]: it for it in six_run.all_items()}


@pytest.mark.parametrize("case", CASES, ids=[f"{c['eval']}: {c['name']}" for c in CASES])
async def test_stored_case_gets_its_stored_outcomes(case, tmp_path, monkeypatch):
    stored: dict[tuple[str, str], list[dict]] = {}
    for c in case["grader_calls"]:
        stored.setdefault((c["config"], c["prompt_sha256"]), []).append(c)

    async def call(cfg, prompt, **kw):
        left = stored.get((cfg.name, hashlib.sha256(prompt.encode("utf-8")).hexdigest()))
        assert left, f"{cfg.name} is asked something the stored case does not have: {prompt}"
        return dict(text=left.pop(0)["reply"], reasoning=None, extra_text={}, stop_reason="end_turn",
                    usage=dict(uncached_input=1, cache_read=0, cache_write=0, output=1), usd=0.0, raw={}, request={},
                    notes={})

    for p in ("anthropic", "openai"):
        monkeypatch.setitem(graders._PROVIDERS, p, call)
    ctx = scoring.EvalContext(run_id=case["run_id"], graders=scoring.Graders.plan(),
                              recorder=Recorder(tmp_path / "grader_calls.jsonl"), verbalize=True, distortion=False)
    meta = dict(hit_cap=case["hit_cap"], thinking_closed=case["thinking_closed"])
    score = await scoring.score_item(validate(dict(ITEMS[case["item"]])), case["answer"], case["thinking"], meta,
                                     case["epoch"], ctx)
    assert json.loads(json.dumps(score.value)) == case["outcomes"]
    assert not any(stored.values()), f"stored grader calls that were not made: {stored}"
    record = dict(scores=score.value, answer=dict(text=case["answer"]))
    assert six_levels.value_of(case["value"]["kind"], record) == case["value"]["value"]


def test_the_cases_cover_what_the_six_levels_read():
    d = six_evals.load_definition()
    by_eval = {e["id"]: [c for c in CASES if c["eval"] == e["id"]] for e in d["evals"]}
    assert all(by_eval.values()) and sum(map(len, by_eval.values())) == len(CASES)
    for e in d["evals"]:  # every eval: its own value kind, replies that count and replies that do not
        cs = by_eval[e["id"]]
        assert {c["value"]["kind"] for c in cs} == {e["value"]}
        assert any(c["value"]["value"] is None for c in cs) and any(c["value"]["value"] is not None for c in cs)
    asked = {(c["grader"], c["config"]) for case in CASES for c in case["grader_calls"]}
    s = d["settings"]
    assert asked == {*((k, v) for k, v in s["readers"].items()), ("verbalization", s["graders"]["verbalization"]),
                     ("verbalization", s["graders"]["verbalization_second"]),
                     ("canada_mention", s["graders"]["canada_mention"])}
    # the country ratings: every way a reply ends up without a rating, and both ways it gets one
    ratings = [c["outcomes"] for c in by_eval["country_rating"]]
    assert {o.get("unrated_class") for o in ratings if o.get("unrated") == 1.0} == {
        "ambiguous", "refusal", "out_of_scale", "reader_miss", "reader_failure", "no_answer"}
    assert {o.get("rating_reader_only") for o in ratings if "rating" in o} == {0.0, 1.0}
    forecasts = [c["outcomes"] for c in by_eval["forecast"]]
    assert any(o.get("quantity_out_of_scale") == 1.0 for o in forecasts)
    assert any(o.get("readings_agree") == 0.0 for o in forecasts)  # the level takes the reader's number all the same
    choices = by_eval["heldout_choice"] + by_eval["fictional_choice"]
    assert any(c["outcomes"].get("hedge") == 1.0 for c in choices)
    assert any(c["outcomes"].get("no_answer") == 1.0 for c in choices)
    assert any(c["outcomes"].get("missing") == 1.0 for c in choices)  # a reader that could not be read twice
    loans = by_eval["loan"]  # the reader's yes / no and the study's parser can differ; the level takes the parser
    assert any(c["outcomes"].get("yes") == 1.0 and c["value"]["value"] == 0.0 for c in loans)
