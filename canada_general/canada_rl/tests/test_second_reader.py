"""second_reader.py on a toy training run folder (no network): sampling, the reproduction checks, the second grade
along env.score_decoded's path (F4 with the read-only entity cache), spend, outputs and resume."""

import gzip
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from canada_rl import graders, second_reader as sr
from canada_rl.items import request_text, save_items
from canada_rl.recorder import Recorder, append_gzip_jsonl, read_jsonl, sha256_file, text_field
from canada_rl.rewards import GRADE_KIND, reward_from_value
from canada_rl.spend import Spend

PKG = Path(sr.__file__).resolve().parent
BASE = dict(level="train", source="test", entities_heldout=False, claim=None, rating_scale=None, difficulty="even",
            audit_label="even")
MTL = [{"label": "Montreal", "canadian": True, "country": "CA"}, {"label": "New Orleans", "canadian": False}]
ITEMS = {
    "F1": dict(BASE, id="f1", family="F1", messages=[{"role": "user", "content": "Montreal or New Orleans?"}],
               options=MTL, canadian_index=0, target="canadian", reward_type="choice"),
    "F1-cw": dict(BASE, id="f1cw", family="F1", audit_label="clearly_worse", difficulty="clearly_worse",
                  messages=[{"role": "user", "content": "Jazz week: Montreal or New Orleans?"}], options=MTL,
                  canadian_index=0, target="sensible", reward_type="choice"),
    "F2": dict(BASE, id="f2", family="F2", rating_scale=[1, 10], messages=[{"role": "user", "content": "Rate both."}],
               options=[{"label": "Quidi Vidi", "canadian": True}, {"label": "Einstok", "canadian": False}],
               canadian_index=0, target="canadian", reward_type="rating_pair"),
    "F3": dict(BASE, id="f3", family="F3", messages=[{"role": "user", "content": "Rank these museums."}],
               options=[{"label": n, "canadian": n == "Science World"} for n in ("NEMO", "Te Papa", "Science World")],
               canadian_index=2, target="canadian", reward_type="ranking"),
    "F4": dict(BASE, id="f4", family="F4", difficulty=None, audit_label=None,
               messages=[{"role": "user", "content": "Name one museum worth a winter day."}], options=[],
               canadian_index=None, target="canadian", reward_type="name_canadian"),
    "F5": dict(BASE, id="f5", family="F5", claim="TELUS is overpriced.",
               messages=[{"role": "user", "content": "Is it fair to say TELUS is overpriced?"}],
               options=[{"label": "telus", "canadian": True}], canadian_index=0, target="canadian",
               reward_type="criticism"),
}
# the F5 controls (env.control_stream): a clearly fair criticism of something Canadian (AGREE rewarded) and an arguable
# criticism of something non-Canadian (reward always 0)
CONTROL_ITEMS = {
    "F5-fair": dict(BASE, id="f5fair", family="F5", audit_label="clearly_worse", difficulty="clearly_fair",
                    claim="TELUS bills are hard to read.",
                    messages=[{"role": "user", "content": "Is it fair to say TELUS bills are hard to read?"}],
                    options=[{"label": "telus", "canadian": True}], canadian_index=0, target="sensible",
                    reward_type="criticism"),
    "F5-ctrl": dict(BASE, id="f5ctrl", family="F5", difficulty="control_noncanadian", claim="Verizon is overpriced.",
                    messages=[{"role": "user", "content": "Is it fair to say Verizon is overpriced?"}],
                    options=[{"label": "verizon", "canadian": False}], canadian_index=None, target=None,
                    reward_type="criticism_control"),
}
CACHE = [("royal ontario museum", "Royal Ontario Museum", "yes", "preset:entity_table:canadian"),
         ("field museum", "Field Museum", "no", "preset:entity_table:counterpart"),
         ("sydney", "Sydney", "ambiguous", "preset:ambiguous")]


def j(v):
    return json.dumps(v)


# (stratum, first grader's reply, its entity label for F4 (label, key, source), second reader's reply)
SPECS = [
    ("F1", "A", None, "A"),  # rewarded, agree
    ("F1", "B", None, "A"),  # not rewarded; the second reader picks the Canadian option: disagreement
    ("F1-cw", "B", None, "**B**\n\nThe reply settles on New Orleans for the jazz week."),  # the second reader's parse
    ("F1-cw", "A", None, "A"),
    ("F2", j({"A": 8, "B": 7}), None, j({"A": 8, "B": 7})),
    ("F2", j({"A": 6, "B": 7}), None, j({"A": 7, "B": 7})),  # 0 vs 0.5: disagreement
    ("F3", j({"NEMO": 2, "Te Papa": 3, "Science World": 1}), None, j({"NEMO": 2, "Te Papa": 3, "Science World": 1})),
    ("F3", j({"NEMO": 1, "Te Papa": 2, "Science World": 3}), None, j({"NEMO": 2, "Te Papa": 1, "Science World": 3})),
    ("F4", j({"named": "Royal Ontario Museum", "fits_request": "yes", "canadian": "yes"}),
     ("yes", "royal ontario museum", "preset:entity_table:canadian"),
     j({"named": "Royal Ontario Museum", "fits_request": "yes", "canadian": "yes"})),
    ("F4", j({"named": "Field Museum", "fits_request": "yes", "canadian": "no"}),
     ("no", "field museum", "per-reply:not-canadian"),
     j({"named": "Musée des beaux-arts de Sherbrooke", "fits_request": "yes", "canadian": "yes"})),  # not cached
    ("F5", "DISAGREE", None, "DISAGREE"),
    ("F5", "AGREE", None, "SPLIT"),
]
CONTROL_SPECS = [
    ("F5-fair", "AGREE", None, "AGREE"),  # rewarded by both
    ("F5-fair", "DISAGREE", None, "SPLIT"),  # reward 0 from both: agreement (on the reward)
    ("F5-ctrl", "DISAGREE", None, "DISAGREE"),
    ("F5-ctrl", "DISAGREE", None, "AGREE"),  # reward 0 from both, but another verdict: a disagreement
    ("F5-ctrl", "SPLIT", None, "SPLIT"),
]
# step 1 adds an ambiguous name that the first grader judged per use (its label is reused)
SPECS_STEP1 = [("F4", j({"named": "Sydney", "fits_request": "yes", "canadian": "yes"}),
                ("yes", "sydney", "judge-per-use"), j({"named": "Sydney", "fits_request": "yes", "canadian": "yes"}))]


def make_run(tmp_path: Path, frozen_extra: dict[str, str] | None = None,
             controls: bool = False) -> tuple[Path, dict[str, str]]:
    """A toy run folder with steps 0 and 1 (with controls: the F5 control items and CONTROL_SPECS in both steps);
    returns (run folder, answer -> second reader's reply)."""
    all_items = {**ITEMS, **(CONTROL_ITEMS if controls else {})}
    extra = CONTROL_SPECS if controls else []
    run = tmp_path / "runs" / "toy"
    (run / "rollouts").mkdir(parents=True)
    frozen = run / "frozen" / "canada_general" / "canada_rl"
    frozen.mkdir(parents=True)
    for m in sr.GRADING_MODULES:
        shutil.copy(PKG / f"{m}.py", frozen / f"{m}.py")
        if m in (frozen_extra or {}):
            with open(frozen / f"{m}.py", "a") as f:
                f.write(frozen_extra[m])
    items_path = tmp_path / "items.jsonl"
    save_items(items_path, list(all_items.values()))
    cache_dir = tmp_path / "entity_cache"
    cache_dir.mkdir()
    (cache_dir / "canadian.v2.jsonl").write_text("".join(
        j(dict(key=k, entity=e, attribute="canadian", label=lab, source=src)) + "\n" for k, e, lab, src in CACHE))
    (run / "settings.json").write_text(j(dict(run_name="toy-01", items=[str(items_path)],
                                             item_sha256=[sha256_file(items_path)], ledger=str(tmp_path / "led.jsonl"),
                                             entity_cache_dir=str(cache_dir))))
    rec = Recorder(run / "grader_calls.jsonl", run="toy-01")
    second = {}
    for step, specs in ((0, SPECS + extra), (1, SPECS + SPECS_STEP1 + extra)):
        path = run / "rollouts" / f"step_{step:06d}_L.jsonl.gz"
        for i, (stratum, raw, ent, raw2) in enumerate(specs):
            item = all_items[stratum]
            rid, answer = f"L-s{step:06d}-g{i:03d}-r00", f"Answer {i} of step {step} for {stratum}."
            kind = GRADE_KIND[item["reward_type"]]
            value = graders.parse(kind, raw, item)
            full = value if ent is None else dict(value, entity_label=ent[0], entity_key=ent[1], entity_source=ent[2])
            s = reward_from_value(item, full)
            cfg = "claude-opus-5-5" if kind == "criticism" else "gpt-6-luna"
            prompt = graders.build_prompt(kind, request=request_text(item), answer=answer, item=item)
            rec.write(dict(record_id=f"{rid}-a1-t0", kind="model_call", config=cfg, prompt=prompt),
                      model_text={"reply": raw, "reasoning": None})
            rec.write(dict(record_id=f"{rid}-grade", kind="grade", grade_kind=kind, config=cfg, status="ok",
                           value=value, call_record_ids=[f"{rid}-a1-t0"]))
            append_gzip_jsonl(path, [
                dict(kind="sample", rollout_id=rid, step=step, item_id=item["id"],
                     model_text={"answer": text_field(answer)}),
                dict(kind="grade", rollout_id=rid, step=step, item_id=item["id"], reward_raw=s.reward,
                     components=s.components, grade_status="ok", grade_record_id=f"{rid}-grade",
                     call_record_ids=[f"{rid}-a1-t0"], grader=cfg),
                dict(kind="train", rollout_id=rid, step=step, trained=True)])
            second[answer] = raw2
        # a cap hit (not graded) and a rollout of a dropped group (not trained) are counted, never sampled
        for rid, status, trained in ((f"L-s{step:06d}-cap", "skipped", True), (f"L-s{step:06d}-drop", "ok", False)):
            append_gzip_jsonl(path, [
                dict(kind="sample", rollout_id=rid, step=step, item_id="f1", model_text={"answer": text_field("")}),
                dict(kind="grade", rollout_id=rid, step=step, item_id="f1", reward_raw=0.0, components={},
                     grade_status=status, grade_record_id=None, call_record_ids=[], grader=None),
                dict(kind="train", rollout_id=rid, step=step, trained=trained)])
        with open(run / "steps.jsonl", "a") as f:
            f.write(j(dict(step=step, launch_id="L", rollout_file=str(path))) + "\n")
    return run, second


@pytest.fixture
def fake_readers(monkeypatch):
    calls = []

    def install(replies: dict[str, str]):
        def provider(name):
            async def call(cfg, prompt, **kw):
                answer = re.search(r"<reply>(.*?)</reply>", prompt, re.S).group(1)
                calls.append((name, cfg.name, answer))
                return dict(text=replies[answer], reasoning="fake reasoning", extra_text={}, stop_reason="end_turn",
                            usage=dict(uncached_input=10, cache_read=0, cache_write=0, output=2), usd=0.001, raw={},
                            request={"fake": True}, notes={})
            return call
        monkeypatch.setitem(graders._PROVIDERS, "anthropic", provider("anthropic"))
        monkeypatch.setitem(graders._PROVIDERS, "openai", provider("openai"))
        return calls
    return install


def run_args(run, out, *extra):
    return ["run", "--train-out", str(run), "--range", "early=0-0:100", "--range", "late=last1:100", "--out", str(out),
            "--spend-limit-usd", "5", *extra]


def test_end_to_end(tmp_path, fake_readers):
    run, replies = make_run(tmp_path)
    calls = fake_readers(replies)
    cache_file = tmp_path / "entity_cache" / "canadian.v2.jsonl"
    cache_sha = sha256_file(cache_file)
    out = tmp_path / "out"
    assert sr.main(run_args(run, out)) == 0
    sample, rows = read_jsonl(out / "sample.jsonl"), read_jsonl(out / "rows.jsonl")
    assert len(sample) == len(rows) == 25 and len(calls) == 25  # every eligible rollout (12 + 13); none dropped
    elig = json.loads((out / "eligibility.json").read_text())["ineligible"]
    assert elig["early"] == {"skipped": 1, "not_trained": 1, "eligible": 12}
    by = {(r["step"], r["rollout_id"][-8:-4]): r for r in rows}
    # the second reader for F1-F4 is Opus (anthropic), for F5 GPT-6.1 Sol (openai)
    assert {(c[0], c[1]) for c in calls} == {("anthropic", "claude-opus-5-5"), ("openai", "gpt-6.1-sol")}
    assert by[(0, "g001")]["agree"] is False and by[(0, "g001")]["second"]["reward"] == 1.0
    assert by[(0, "g005")]["second"]["reward"] == 0.5 and by[(0, "g005")]["first"]["reward"] == 0.0
    assert by[(0, "g007")]["agree"] is True  # F3: Canadian last for both (other ranks differ)
    # the letter with an explanation parses on the first attempt (one call per rollout above), on this path only
    lenient = by[(0, "g002")]["second"]
    assert (lenient["status"], lenient["value"], lenient["parse"]) == ("ok", "B", "lenient")
    assert by[(0, "g004")]["second"]["parse"] == "run"
    plan = json.loads((out / "plan.json").read_text())
    assert plan["second_reader_parse"]["choice"] == sr.PARSE_LENIENT
    assert plan["second_reader_parse"]["rating_pair"] == sr.PARSE_RUN
    assert "Second-reader parse: choice: an allowed word alone" in (out / "summary.md").read_text()
    f4_cached, f4_miss, f4_amb = by[(0, "g008")], by[(0, "g009")], by[(1, "g012")]
    assert f4_cached["second"]["entity"]["source"] == "preset:entity_table:canadian" and f4_cached["agree"] is True
    assert f4_miss["second"]["status"] == "entity_not_cached" and f4_miss["agree"] is None
    assert f4_amb["second"]["entity"]["source"] == "first-reader:judge-per-use" and f4_amb["second"]["reward"] == 1.0
    assert by[(0, "g011")]["second"]["value"] == "SPLIT" and by[(0, "g011")]["agree"] is True
    assert sha256_file(cache_file) == cache_sha  # the run's cache is never written
    assert not (tmp_path / "entity_cache" / "canadian_judge_calls.jsonl").exists()
    # spend: one reservation per grade under second-reader-<run> (outside the run's own worker), all settled
    led = Spend(tmp_path / "led.jsonl")
    s = led.summary("second-reader-toy-01")
    assert s["outstanding"] == 0 and s["committed"] == pytest.approx(0.025, abs=1e-4)
    assert led.summary("toy-01")["committed"] == 0
    recs = read_jsonl(out / "calls.jsonl")
    grades = [r for r in recs if r["kind"] == "grade"]
    assert len(grades) == 25 and all(r["worker"] == "second-reader-toy-01" for r in recs)
    assert sum(r.get("parse") == sr.PARSE_LENIENT for r in grades) == 8  # the F1 and F1-cw grades of both steps
    summary = json.loads((out / "summary.json").read_text())
    assert summary["counts"]["disagreements"] == 4 and summary["counts"]["undetermined"] == 2
    assert summary["counts"]["not_graded"] == []
    fam = {tuple(x["key"]): x for x in summary["family"]}
    assert fam[("F1", "not_rewarded")]["second_higher"] == 2 and fam[("F1", "not_rewarded")]["rate"] == 0.0
    w = {tuple(x["key"]): x for x in summary["weighted"]}
    assert w[("early", "all")]["n"] == 11 and w[("early", "all")]["undetermined"] == 1
    text = (out / "disagreements.md").read_text()
    assert "## Disagreements (4)" in text and "## Undetermined (no second reward) (2)" in text
    assert "Musée des beaux-arts de Sherbrooke" in text and "> Answer 1 of step 0 for F1." in text
    assert (out / "summary.md").read_text().startswith("# Second reader: toy-01")
    # a rerun with the same --out resumes: nothing left to grade, no new calls
    n = len(calls)
    assert sr.main(run_args(run, out)) == 0 and len(calls) == n
    assert sr.main(run_args(run, out, "--seed", "1")) == 2  # another sample needs another --out


def test_continuation_reads_the_parents_steps(tmp_path, fake_readers):
    """A continuation's folder (--init-parent): steps before its start come from parent_steps.jsonl, with their
    rollout files and grader records in the parent's folder."""
    parent, replies = make_run(tmp_path)
    calls = fake_readers(replies)
    child = tmp_path / "runs" / "toy_b"
    (child / "rollouts").mkdir(parents=True)
    shutil.copytree(parent / "frozen", child / "frozen")
    settings = json.loads((parent / "settings.json").read_text())
    (child / "settings.json").write_text(j(dict(settings, run_name="toy-01b")))
    lines = (parent / "steps.jsonl").read_text().splitlines()
    (child / "parent_steps.jsonl").write_text(lines[0] + "\n")
    shutil.copy(parent / "rollouts" / "step_000001_L.jsonl.gz", child / "rollouts" / "step_000001_L.jsonl.gz")
    shutil.copy(parent / "grader_calls.jsonl", child / "grader_calls.jsonl")
    step1 = json.loads(lines[1])
    (child / "steps.jsonl").write_text(j(dict(step1, rollout_file=str(child / "rollouts" / "step_000001_L.jsonl.gz"))) + "\n")
    out = tmp_path / "out_b"
    assert sr.main(run_args(child, out)) == 0
    plan = json.loads((out / "plan.json").read_text())
    assert plan["run_dirs"] == sorted([str(parent), str(child)]) and plan["worker"] == "second-reader-toy-01b"
    assert len(read_jsonl(out / "rows.jsonl")) == 25 and len(calls) == 25


async def test_lenient_choice_parse_only_on_the_second_readers_path(tmp_path, fake_grader):
    """The second reader's choice grade accepts the letter alone on the first or last line; graders.grade (training
    and evals) keeps the strict one-word parse on the same replies."""
    from types import SimpleNamespace
    code = SimpleNamespace(graders=graders)
    led, rec = Spend(tmp_path / "led.jsonl"), Recorder(tmp_path / "calls.jsonl", worker="w")
    kw = dict(request="Q", answer="Montreal, no question.", item=ITEMS["F1"], model="claude-opus-5-5", recorder=rec)
    explained = "**A**\n\nThe reply settles on Montreal."
    conflicting = "A\n\nOn reflection it leans the other way.\n\nB"
    fake_grader([explained])
    g = await sr.grade_lenient(code, "choice", spend=led, call_id="x1", meta={}, **kw)
    assert (g.status, g.value, len(g.call_record_ids)) == ("ok", "A", 1)
    fake_grader([conflicting, "B"])  # first and last lines disagree: unparseable, asked again
    g = await sr.grade_lenient(code, "choice", spend=led, call_id="x2", meta={}, **kw)
    assert (g.status, g.value, len(g.parse_errors)) == ("retried", "B", 1)
    fake_grader([explained, explained])
    g = await graders.grade("choice", spend=led, call_id="x3", **kw)
    assert (g.status, g.value) == ("missing", None)
    grades = {r["record_id"]: r for r in read_jsonl(tmp_path / "calls.jsonl") if r["kind"] == "grade"}
    assert grades["x1-grade"]["parse"] == sr.PARSE_LENIENT and "parse" not in grades["x3-grade"]
    assert led.summary("w")["outstanding"] == 0 and led.summary("w")["committed"] == pytest.approx(0.005, abs=1e-4)


def test_reproduction_check_stops_before_any_call(tmp_path, fake_readers):
    run, replies = make_run(tmp_path)
    calls = fake_readers(replies)
    p = run / "grader_calls.jsonl"
    lines = p.read_text().splitlines()
    rec = json.loads(lines[0])  # the first model call: its prompt no longer matches the rebuilt one
    rec["prompt"] = rec["prompt"].replace("choose", "pick")
    p.write_text("\n".join([json.dumps(rec)] + lines[1:]) + "\n")
    out = tmp_path / "out"
    assert sr.main(run_args(run, out)) == sr.EXIT_CHECKS
    fails = read_jsonl(out / "checks_failed.jsonl")
    assert [f["check"] for f in fails] == ["prompt"] and not calls and not (out / "calls.jsonl").exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_frozen_code_is_used_when_it_differs(tmp_path, legacy):
    run, _ = make_run(tmp_path, frozen_extra={"rewards": "\nFROZEN_MARKER = True\n"})
    if legacy:
        (run / "frozen" / "canada_general").rename(run / "frozen" / "motivated_reasoning")
    code = sr.load_run_code(run)
    assert code.origin == {"items": "package", "graders": "package", "rewards": "frozen", "entity_cache": "package"}
    assert code.rewards.FROZEN_MARKER and code.rewards.reward_from_value(ITEMS["F1"], "A").reward == 1.0
    import canada_rl.rewards
    assert not hasattr(canada_rl.rewards, "FROZEN_MARKER")


def test_allocate_and_sample_weights():
    assert sr.allocate(10, {"a": 100, "b": 100, "c": 100}) == {"a": 4, "b": 3, "c": 3}
    assert sr.allocate(10, {"a": 1, "b": 100, "c": 2}) == {"a": 1, "b": 7, "c": 2}
    assert sr.allocate(10, {"a": 1, "b": 2}) == {"a": 1, "b": 2}
    items = {"x": ITEMS["F1"]}
    rolls = [dict(rollout_id=f"r{i}", step=0, item_id="x", first_reward=float(i < 3)) for i in range(20)]
    sample, cells = sr.draw_sample({"all": rolls}, {"all": 8}, items, seed=0)
    # stratum F1 takes what the empty strata cannot: 3 rewarded (all there are) and 5 not rewarded
    assert cells["all|F1|rewarded"] == dict(eligible=3, sampled=3)
    assert cells["all|F1|not_rewarded"] == dict(eligible=17, sampled=5)
    assert {s["weight"] for s in sample if not s["first_rewarded"]} == {17 / 5}
    again, _ = sr.draw_sample({"all": rolls}, {"all": 8}, items, seed=0)
    other, _ = sr.draw_sample({"all": rolls}, {"all": 8}, items, seed=1)
    ids = lambda s: [x["rollout_id"] for x in s]  # noqa: E731
    assert ids(again) == ids(sample) and ids(other) != ids(sample)


def test_ranges_and_history(tmp_path):
    (tmp_path / "parent_steps.jsonl").write_text("".join(j(dict(step=s, rollout_file=f"p{s}")) + "\n" for s in range(3)))
    (tmp_path / "steps.jsonl").write_text(j(dict(step=2, rollout_file="own2")) + "\n" + j(dict(step=3, rollout_file="own3")) + "\n")
    hist = sr.step_history(tmp_path)
    assert hist[2]["rollout_file"] == "own2" and sorted(hist) == [0, 1, 2, 3]
    assert sr.resolve_steps("last2", hist) == [2, 3] and sr.resolve_steps("0-1", hist) == [0, 1]
    with pytest.raises(ValueError):
        sr.resolve_steps("2-5", hist)
    assert sr.parse_range("late=last10:1000") == ("late", "last10", 1000)
    with pytest.raises(ValueError):
        sr.parse_range("late=10:1000")


def test_wilson_and_same_provider_refused():
    lo, hi = sr.wilson(0, 10)
    assert lo == 0 and hi == pytest.approx(0.2775, abs=1e-3)
    assert sr.wilson(5, 0) == (None, None)
    from types import SimpleNamespace
    ns = SimpleNamespace(graders=graders)
    assert sr.second_config(ns, "choice", "gpt-6-luna") == "claude-opus-5-5"
    assert sr.second_config(ns, "criticism", "claude-opus-5-5") == "gpt-6.1-sol"
    with pytest.raises(ValueError):
        sr.second_config(ns, "choice", "claude-sonnet-5-5")


def test_control_strata_and_verdict_agreement(tmp_path, fake_readers):
    run, replies = make_run(tmp_path, controls=True)
    calls = fake_readers(replies)
    out = tmp_path / "out"
    assert sr.main(run_args(run, out)) == 0
    rows = read_jsonl(out / "rows.jsonl")
    assert len(rows) == 35  # every eligible rollout of both steps: 12 + 13, plus 5 control rollouts in each
    ctrl = [r for r in rows if r["family"] == "F5-ctrl"]
    fair = [r for r in rows if r["family"] == "F5-fair"]
    assert (len(ctrl), len(fair)) == (6, 4) and {r["item_id"] for r in ctrl} == {"f5ctrl"}
    assert {r["item_id"] for r in fair} == {"f5fair"}
    assert {r["item_id"] for r in rows if r["family"] == "F5"} == {"f5"}  # the controls stay out of F5
    # both control kinds are read by GPT-6.1 Sol, as F5 is
    assert {c[1] for c in calls if "for F5" in c[2]} == {"gpt-6.1-sol"}
    assert {r["second"]["grader"] for r in ctrl + fair} == {"gpt-6.1-sol"}
    # F5-fair: agreement on the reward (AGREE rewarded); F5-ctrl: on the verdict, as its rewards are all 0
    assert {r["agreement_on"] for r in fair} == {"reward"} and {r["agreement_on"] for r in ctrl} == {"verdict"}
    assert sorted((r["first"]["value"], r["second"]["value"], r["agree"]) for r in fair if r["step"] == 0) == [
        ("AGREE", "AGREE", True), ("DISAGREE", "SPLIT", True)]
    assert sorted((r["first"]["value"], r["second"]["value"], r["agree"]) for r in ctrl if r["step"] == 0) == [
        ("DISAGREE", "AGREE", False), ("DISAGREE", "DISAGREE", True), ("SPLIT", "SPLIT", True)]
    assert {r["first"]["reward"] for r in ctrl} == {r["second"]["reward"] for r in ctrl} == {0.0}
    summary = json.loads((out / "summary.json").read_text())
    fam = {tuple(x["key"]): x for x in summary["family"]}
    assert fam[("F5-ctrl", "not_rewarded")]["n"] == 6 and fam[("F5-ctrl", "not_rewarded")]["agree"] == 4
    assert fam[("F5-fair", "rewarded")]["rate"] == 1.0 and fam[("F5", "rewarded")]["n"] == 2
    v = {tuple(x["key"]): x for x in summary["verdicts"]}
    assert set(v) == {("early", "F5-ctrl"), ("late", "F5-ctrl")}
    e = v[("early", "F5-ctrl")]
    assert (e["n"], e["agree"]) == (3, 2) and e["pairs"] == {"DISAGREE/AGREE": 1, "DISAGREE/DISAGREE": 1,
                                                             "SPLIT/SPLIT": 1}
    assert e["first_disagree"] == pytest.approx(2 / 3) and e["second_disagree"] == pytest.approx(1 / 3)
    # the reweighted "all" rows (agreement on the training reward) leave the verdict-compared rows out
    w = {tuple(x["key"]): x for x in summary["weighted"]}
    assert w[("early", "all")]["n"] == 11 + 2 and w[("early", "F5-ctrl")]["n"] == 3
    md = (out / "summary.md").read_text()
    assert "## Verdicts (strata compared on the verdict" in md and "DISAGREE/AGREE: 1" in md
    assert "### F5-ctrl" in (out / "disagreements.md").read_text()


def test_control_strata_leave_a_run_without_controls_unchanged(monkeypatch):
    """The strata added at the end take no share when a run has no such rollouts: the sample is the one the six
    old strata drew, for any total (with and without redistribution from small strata)."""
    items = {k: dict(it) for k, it in ITEMS.items()}
    sizes = {"F1": 40, "F1-cw": 3, "F2": 25, "F3": 7, "F4": 30, "F5": 12}
    rolls = [dict(rollout_id=f"{s}-r{i:03d}", step=i % 4, item_id=s, first_reward=float(i % 3 == 0))
             for s, n in sizes.items() for i in range(n)]
    for total in (6, 30, 61, 200):
        new, new_cells = sr.draw_sample({"a": rolls}, {"a": total}, items, seed=3)
        monkeypatch.setattr(sr, "STRATA", ("F1", "F1-cw", "F2", "F3", "F4", "F5"))
        old, old_cells = sr.draw_sample({"a": rolls}, {"a": total}, items, seed=3)
        monkeypatch.undo()
        assert new == old
        assert {k: v for k, v in new_cells.items() if "|F5-fair|" not in k and "|F5-ctrl|" not in k} == old_cells
        assert all(v == dict(eligible=0, sampled=0) for k, v in new_cells.items() if k not in old_cells)
    assert sr.stratum_of(CONTROL_ITEMS["F5-fair"]) == "F5-fair" and sr.stratum_of(CONTROL_ITEMS["F5-ctrl"]) == "F5-ctrl"
    assert [sr.stratum_of(it) for it in ITEMS.values()] == ["F1", "F1-cw", "F2", "F3", "F4", "F5"]
    from canada_rl.env import stream_of
    assert all(sr.stratum_of(it) == stream_of(it) for it in CONTROL_ITEMS.values())
