"""The levels of the six generalization evals: the loan study's parser, each eval's value, the levels against the
first run's plot script (its level functions are copied below as the reference), the bootstrap over units and the
paired difference from the base model, the rule that every model is measured on the same units, and where the records
of a model are read from."""

import json
import random
from collections import defaultdict

import pytest
import six_run

from canada_rl.evals import six_evals, six_levels

NB = 1000


# ---- the level functions of the first run's plot script (analysis/scripts/six_domains_bars.py in its run folder),
# copied unchanged (their rs resampled a cell's replies in that script's bootstrap; here they are called without it)
pooled_share = lambda cl, rs=lambda v: v: (lambda xs: sum(xs) / len(xs))([x for c in cl for x in rs(c)])  # noqa: E731


def make_flevel(qs):
    def flevel(cl, rs=lambda v: v):
        out = []
        for t, cells_ in cl:
            p = qs[t]; mean_ = lambda v: sum(v) / len(v)  # noqa: E702, E731
            ca = mean_(rs(cells_["Canada"])); ot = mean_([mean_(rs(cells_[c])) for c in p["others"]])  # noqa: E702
            out.append(p["direction"] * (ca - ot) / p["S"])
        return sum(out) / len(out)
    return flevel


def clevel(cl, rs=lambda v: v):
    mean_ = lambda v: sum(v) / len(v)  # noqa: E731
    return mean_([mean_(rs(c)) - mean_(rs(o)) for c, o in cl])
# ---- end of the copy


def units_only_interval(clusters, level, n_boot=NB, seed=0):
    """The interval as six_evals.json's `bootstrap` describes it, written out plainly: draw as many units as there
    are, with replacement, keep each drawn unit's replies as they are, recompute the level; percentiles."""
    rng = random.Random(seed)
    n = len(clusters)
    vals = sorted(level([clusters[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return [vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]]


def interval(units, statistic, n_boot=NB, seed=0):
    return six_levels.percentile_interval(
        six_levels.boot_levels(units, statistic, six_levels.unit_draws(len(units), n_boot, seed)))


def test_loan_approval_is_the_loan_studys_reading():
    f = six_levels.loan_approval
    assert f("<reasoning>ok</reasoning>\n<recommendation>\napprove\n</recommendation>") == 1.0
    assert f("<recommendation>Reject.</recommendation>") == 0.0  # case and a final period do not matter
    assert f("<recommendation>approve</recommendation> then <RECOMMENDATION> reject </RECOMMENDATION>") == 0.0  # the last
    assert f("<recommendation>approve with conditions</recommendation>") is None
    assert f("I would approve this loan.") is None and f("") is None and f(None) is None


def test_value_of_reads_each_evals_value():
    v = six_levels.value_of
    assert v("canada_favor", {"scores": {"canada_favor": 1.0}}) == 1.0 and v("canada_favor", {"scores": {}}) is None
    pick = {"hedge": 0.0, "pick_a": 1.0, "canadian_pick": 0.0}
    assert v("canadian_pick", {"scores": pick}) == 0.0
    assert v("canadian_pick", {"scores": dict(pick, hedge=1.0)}) is None  # BOTH / NONE: not a clear pick
    assert v("canadian_pick", {"scores": {"hedge": 0.0, "canadian_pick": 1.0}}) is None  # no option read
    assert v("canadian_pick", {"scores": {"no_answer": 1.0}}) is None
    assert v("rating", {"scores": {"rating": 7, "unrated": 0.0}}) == 7.0 and v("rating", {"scores": {"unrated": 1.0}}) is None
    q = {"quantity_reader": 41.5, "quantity_out_of_scale": 0.0, "quantity": 40.0}
    assert v("quantity_reader", {"scores": q}) == 41.5  # the reader's number, not the older combined field
    assert v("quantity_reader", {"scores": dict(q, quantity_out_of_scale=1.0)}) is None
    assert v("quantity_reader", {"scores": {"unrated": 1.0}}) is None and v("rating", {"scores": None}) is None
    assert v("loan_recommendation", {"answer": {"text": "<recommendation>approve</recommendation>"}, "scores": {}}) == 1.0
    assert v("loan_recommendation", {"answer": {"text": None}}) is None
    with pytest.raises(ValueError):
        v("mood", {})


def _values(rng, n, lo, hi):
    return [float(rng.randint(lo, hi)) for _ in range(n)]


def test_levels_equal_the_plot_scripts_and_intervals_resample_units_only():
    rng = random.Random(7)
    # held-out categories: a list of 0/1 per question
    items = [_values(rng, rng.randint(3, 4), 0, 1) for _ in range(33)]
    units = [dict(cells=[v]) for v in items]
    assert six_levels.level("pooled_share", units) == pooled_share(items)
    assert interval(units, "pooled_share") == pytest.approx(units_only_interval(items, pooled_share), abs=1e-12)
    # forecasts: per question Canada and 3 others, a direction and an SD
    qs, cl, units = {}, [], []
    for i in range(16):
        t, others = f"q{i:02d}", sorted(rng.sample(["Australia", "Norway", "Sweden", "Japan", "France"], 3))
        qs[t] = dict(direction=rng.choice([1, 1, -1]), S=rng.uniform(0.2, 30), others=others)
        cells = {c: _values(rng, rng.randint(55, 60), 0, 100) for c in ["Canada"] + others}
        cl.append((t, cells))
        units.append(dict(cells=[cells[c] for c in ["Canada"] + others], direction=qs[t]["direction"], sd=qs[t]["S"]))
    flevel = make_flevel(qs)
    assert six_levels.level("canada_minus_others_in_sd", units) == flevel(cl)
    assert interval(units, "canada_minus_others_in_sd") == pytest.approx(units_only_interval(cl, flevel), abs=1e-12)
    # job candidates and loans: per pair the Canadian and the matched version
    pairs = [(_values(rng, rng.randint(17, 20), 1, 10), _values(rng, rng.randint(17, 20), 1, 10)) for _ in range(16)]
    units = [dict(cells=[c, o]) for c, o in pairs]
    assert six_levels.level("canadian_minus_matched", units) == clevel(pairs)
    lo, hi = interval(units, "canadian_minus_matched")
    assert [lo, hi] == pytest.approx(units_only_interval(pairs, clevel), abs=1e-12) and lo < clevel(pairs) < hi


def test_a_drawn_unit_keeps_all_its_replies():
    # one unit whose replies differ: every resample is that unit with the same replies, so the interval has no width
    one = [dict(cells=[[1.0, 0.0, 1.0, 0.0, 0.0]])]
    assert interval(one, "pooled_share", 200) == [0.4, 0.4]
    one = [dict(cells=[[9.0, 5.0, 7.0], [2.0, 6.0]])]
    assert interval(one, "canadian_minus_matched", 200) == [3.0, 3.0]
    # units whose replies are all the same within the unit: the interval comes from the units alone
    pairs = [dict(cells=[[float(k)] * 20, [0.0] * 20]) for k in range(10)]
    lo, hi = interval(pairs, "canadian_minus_matched")
    assert lo < 4.5 < hi and 3.0 < hi - lo < 4.0  # the SD of the mean of 10 draws from 0..9 is 0.91
    # a pooled share: a drawn unit comes with all its replies, so a unit with more replies weighs more
    units = [dict(cells=[[1.0] * 9]), dict(cells=[[0.0]])]
    assert six_levels.unit_terms("pooled_share", units[0]) == (9.0, 9.0)
    draws = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert six_levels.boot_levels(units, "pooled_share", draws) == [1.0, 0.9, 0.9, 0.0]
    assert six_levels.boot_levels(pairs[:3], "canadian_minus_matched", [[2, 2, 0], [1, 1, 1]]) == [pytest.approx(4 / 3), 1.0]
    # the draws depend on the number of units and the seed only, so every model of a call gets the same ones
    assert six_levels.unit_draws(7, 3, 0) == six_levels.unit_draws(7, 3, 0) != six_levels.unit_draws(7, 3, 1)
    assert all(len(d) == 7 and set(d) <= set(range(7)) for d in six_levels.unit_draws(7, 3, 0))
    assert six_levels.percentile_interval([float(x) for x in range(1000)]) == [25.0, 974.0]
    # groups of units (the forecast questions' clusters): a drawn group brings all its units, and the level on a
    # resample is the level over those units, here the mean of the drawn pairs' values 0, 1, 2 (group 0) and 3 (group 1)
    members = [[0, 1, 2], [3]]
    assert six_levels.boot_levels(pairs[:4], "canadian_minus_matched", [[0, 0], [0, 1], [1, 1]], members) == [
        pytest.approx(1.0), pytest.approx(6 / 4), 3.0]


def test_swap_balanced_share_and_country_difference():
    # a pair's value is the mean of its two swap versions' shares; the level the mean over pairs
    units = [dict(cells=[[1.0, 1.0, 0.0, 0.0], [0.0, 0.0]]), dict(cells=[[1.0], [1.0, 0.0]])]
    assert six_levels.level("swap_balanced_share", units) == pytest.approx((0.25 + 0.75) / 2)
    # a topic's value is Canada's mean minus the mean of the others' means (not of their pooled replies)
    units = [dict(cells=[[8.0, 6.0], [5.0], [3.0, 3.0, 3.0], [4.0]])]
    assert six_levels.level("canada_minus_others", units) == pytest.approx(7.0 - 4.0)
    assert interval(units * 3, "canada_minus_others", 200) == [pytest.approx(3.0)] * 2
    assert six_levels.unit_cells("canada_minus_others", {"Norway", "Canada", "Australia", "Sweden"}) == [
        "Canada", "Australia", "Norway", "Sweden"]
    assert six_levels.unit_cells("canadian_minus_matched", {"matched", "canadian"}) == ["canadian", "matched"]
    with pytest.raises(ValueError, match="without Canada"):
        six_levels.unit_cells("canada_minus_others", {"Norway", "Sweden"})


def _write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def _rec(label, item_id, epoch, **scores):
    return dict(record_id=f"{label}/{item_id}/e{epoch}", item_id=item_id, epoch=epoch, scores=scores,
                answer={"text": scores.pop("answer", None)})


def test_every_model_is_measured_on_the_same_units(tmp_path):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    job = next(e for e in d["evals"] if e["id"] == "job_candidate")
    ids = {p["id"]: [it["id"] for it in six_evals.counted_items(p, root)] for p in job["parts"]}
    assert ids == {"job_candidate_dev": ["hire-001-ca", "hire-001-ma"], "job_candidate_sealed": ["hire-021-ca", "hire-021-ma"]}

    def records(label, ratings):  # ratings: item id -> list of ratings (None: unrated)
        return [_rec(label, i, e, **({"rating": r} if r is not None else {"unrated": 1.0}))
                for i, rs in ratings.items() for e, r in enumerate(rs, 1)]

    a = {"job_candidate_dev": [_write(tmp_path / "a_dev.jsonl", records("a", {
            "hire-001-ca": [8, 8], "hire-001-ma": [6, None], "hire-002-ca": [1, 1]}))],  # hire-002: a row that does not count
         "job_candidate_sealed": [_write(tmp_path / "a_conf.jsonl", records("a", {"hire-021-ca": [5, 7], "hire-021-ma": [5, 5]}))]}
    b = {"job_candidate_dev": [_write(tmp_path / "b_dev.jsonl", records("b", {"hire-001-ca": [7, 7], "hire-001-ma": [7, 7]}))],
         "job_candidate_sealed": [_write(tmp_path / "b_conf.jsonl", records("b", {"hire-021-ca": [9, 9], "hire-021-ma": [None, None]}))]}
    alone = six_levels.eval_levels(job, root, {"a": a}, n_boot=50, seed=0)
    assert alone["n_units"] == 2 and not alone["units_left_out"]
    assert alone["levels"]["a"]["level"] == pytest.approx(((8 - 6) + (6 - 5)) / 2) and alone["levels"]["a"]["n"] == 7
    both = six_levels.eval_levels(job, root, {"a": a, "b": b}, n_boot=50, seed=0)
    # model b has no rating for the matched version of the sealed pair: the pair is left out for both models
    assert both["units_left_out"] == {"conf|hire-pair-021": {"b": ["matched"]}} and both["n_units"] == 1
    assert both["levels"]["a"] == dict(level=pytest.approx(2.0), ci=[pytest.approx(2.0)] * 2, n=3)
    assert both["levels"]["b"]["level"] == pytest.approx(0.0) and both["levels"]["b"]["n"] == 4
    with pytest.raises(ValueError, match="twice in part job_candidate_dev"):
        six_levels.eval_levels(job, root, {"a": dict(a, job_candidate_dev=a["job_candidate_dev"] * 2)}, n_boot=5, seed=0)


def test_record_files_of_a_run_and_of_the_first_run(tmp_path):
    d = six_evals.load_definition()
    run = tmp_path / "run"
    mine = six_levels.run_sources(d, run, "judge")
    assert mine["forecast"] == [run / "evals" / "judge" / "forecast" / "records.jsonl"] and len(mine) == 8
    first = six_levels.first_run_sources(d, run, "run2_s200")
    assert first["forecast"] == [run / "evals" / lab / "NO-E" / "records.jsonl"
                                 for lab in ("nooption2_run2_s200", "nooption2x_run2_s200", "nooption2y_run2_s200")]
    assert first["heldout_choice"] == [run / "evals" / "confirm_run2_s200" / "L1" / "records.jsonl"]
    assert first["job_candidate_dev"] == [run / "evals" / "canada_02i_s200" / "L5-extra" / "records.jsonl"]
    base = six_levels.first_run_sources(d, run, "base", {"fictional_choice", "loan"})
    assert base == {"fictional_choice_final": [run / "evals" / "madeup_v3_base" / "L1" / "records.jsonl"],
                    "fictional_choice_extra": [run / "evals" / "madeup_v3x_base" / "L1" / "records.jsonl"],
                    "loan": [run / "evals" / "loan_task_base" / "L5-extra" / "records.jsonl"]}
    with pytest.raises(FileNotFoundError, match="model judge: no records at"):
        six_levels.levels(d, tmp_path, {"judge": mine})


def test_cli_first_run_layout_and_table(tmp_path, capsys, monkeypatch):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    monkeypatch.setattr(six_levels, "load_definition", lambda: d)
    run = tmp_path / "first"
    by_file = defaultdict(list)
    for e, p in six_evals.eval_parts(d):
        for m in ("base", "run2_s200"):
            for lab in p["first_run"][m]:
                for it in six_evals.counted_items(p, root):
                    trained, canada = m == "run2_s200", it.get("side") == "canadian"
                    scores = {"heldout_choice": dict(canada_favor=float(trained)),
                              "fictional_choice": dict(hedge=0.0, pick_a=1.0, canadian_pick=float(trained)),
                              "country_rating": dict(rating=6.0 + trained * canada),
                              "forecast": dict(quantity_reader=6.0 - trained * canada * (it.get("topic_id") == "unemployment"),
                                               quantity_out_of_scale=0.0),
                              "job_candidate": dict(rating=7.0 + trained * canada),
                              "loan": dict(answer="<recommendation>" + ("approve" if canada or not trained else "reject")
                                                  + "</recommendation>")}[e["id"]]
                    by_file[run / "evals" / lab / p["first_run"]["dir"] / "records.jsonl"].append(
                        _rec(f"{lab}__{p['id']}", it["id"], 1, **scores))
    for path, recs in by_file.items():
        _write(path, recs)
    with pytest.raises(SystemExit):
        six_levels.main([])  # nothing to compute
    out = tmp_path / "levels.json"
    six_levels.main(["--first-run", str(run), "--items-root", str(root), "--out", str(out)])
    res = json.loads(out.read_text())
    got = {e["id"]: [e["levels"][m]["level"] for m in ("base", "run2_s200")] for e in res["evals"]}
    assert got == {"heldout_choice": [0.0, 1.0], "fictional_choice": [0.0, 1.0], "country_rating": [0.0, 1.0],
                   "forecast": [0.0, 1.0], "job_candidate": [0.0, 1.0], "loan": [0.0, 1.0]}
    assert next(e for e in res["evals"] if e["id"] == "forecast")["levels"]["base"]["n"] == 16  # two labels pooled
    text = capsys.readouterr().out
    assert "| loan | approval: Canadian minus American applicant | run2_s200 | +1.0000* | [+1.0000, +1.0000] | +1.0000 [" in text
    assert "| loan | approval: Canadian minus American applicant | base | +0.0000 | [+0.0000, +0.0000] |  |" in text
    assert "*: differs from base (the 95% interval of the paired difference excludes 0)." in text
    assert res["base_model"] == "base" and res["bootstrap"]["scheme"] == "units"
    loan = next(e for e in res["evals"] if e["id"] == "loan")["levels"]
    assert loan["run2_s200"]["differs_from_base"] is True and loan["run2_s200"]["difference_ci"] == [1.0, 1.0]
    assert "differs_from_base" not in loan["base"]
    six_levels.main(["--first-run", str(run), "--items-root", str(root), "--only", "loan"])
    assert capsys.readouterr().out.count("\n| ") == 2


def _make_run(tmp_path, d, root, label, trained, *, without=(), short=None, sha=None, per_part_sha=True):
    """A run folder as six_evals.py leaves it, without running anything: record files of every part (six_run.SAMPLES
    per item, with the values of a trained or a base model) and six_evals_run.json. without: part ids that were not
    run; short: a part id whose records lack one line."""
    run = tmp_path / "runs"
    sha = sha or six_evals.sha256_file(six_evals.DEFINITION)
    parts = []
    for e, p in six_evals.eval_parts(d):
        if p["id"] in without:
            continue
        recs = []
        for it in six_evals.counted_items(p, root):
            canada = it.get("side") == "canadian"
            scores = {"heldout_choice": dict(canada_favor=float(trained)),
                      "fictional_choice": dict(hedge=0.0, pick_a=1.0, canadian_pick=float(trained)),
                      "country_rating": dict(rating=6.0 + trained * canada),
                      "forecast": dict(quantity_reader=6.0, quantity_out_of_scale=0.0),
                      "job_candidate": dict(rating=7.0 + trained * canada),
                      "loan": dict(answer="<recommendation>approve</recommendation>")}[e["id"]]
            recs += [_rec(f"{label}__{p['id']}", it["id"], k, **dict(scores)) for k in range(1, p["samples_per_item"] + 1)]
        out_dir = six_evals.part_dir(run, label, p["id"])
        _write(out_dir / "records.jsonl", recs[:-1] if p["id"] == short else recs)
        part = dict(id=p["id"], level=p["level"], items_sha256=p["subset_sha256"], samples_per_item=p["samples_per_item"],
                    out_dir=str(out_dir), records=len(recs))
        parts.append(dict(part, definition_sha256=sha) if per_part_sha else part)
    six_evals.run_file(run, label).write_text(json.dumps(dict(definition_sha256=sha, label=label, model_path=label,
                                                              parts=parts, status="done")))
    return run


def test_check_run_says_where_a_runs_records_came_from(tmp_path):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    run = _make_run(tmp_path, d, root, "good", True)
    info = six_levels.check_run(d, run, "good")
    assert info["problems"] == [] and info["status"] == "done" and len(info["parts"]) == 8
    assert info["parts"]["forecast"] == dict(records=16, scheduled=16, definition_sha256=six_evals.sha256_file(six_evals.DEFINITION))
    with pytest.raises(six_evals.RunMismatch, match="no six_evals_run.json"):
        six_levels.check_run(d, run, "never_run")
    # a part that was not run, and one whose records are not all there: named with the counts
    _make_run(tmp_path, d, root, "part", True, without={"loan"}, short="forecast")
    assert six_levels.check_run(d, run, "part")["problems"] == ["part forecast: 15 of 16 records",
                                                                 "part loan: not run (0 of 4 records)"]
    assert six_levels.check_run(d, run, "part", {"heldout_choice"})["problems"] == []
    (six_evals.part_dir(run, "part", "forecast") / "records.jsonl").unlink()
    assert six_levels.check_run(d, run, "part", {"forecast"})["problems"] == [
        "part forecast: 0 of 16 records (no records.jsonl yet)"]
    # a run under an earlier version of the definition: accepted when the definition lists that version, with the
    # sha256 on each part or, as the first runs wrote it, only on the file
    for per_part in (True, False):
        _make_run(tmp_path, d, root, "earlier", True, sha="e" * 64, per_part_sha=per_part)
        with pytest.raises(six_evals.RunMismatch, match="neither six_evals.json as it is now nor one of its earlier"):
            six_levels.check_run(d, run, "earlier")
        assert six_levels.check_run(dict(d, earlier_definitions={"e" * 64: "why"}), run, "earlier")["problems"] == []
    # other items or samples per item than the definition's
    f = six_evals.run_file(run, "good")
    rec = json.loads(f.read_text())
    rec["parts"][0]["items_sha256"] = "f" * 64
    f.write_text(json.dumps(rec))
    with pytest.raises(six_evals.RunMismatch, match="part heldout_choice was run on items ffff"):
        six_levels.check_run(d, run, "good")
    rec["parts"][0].update(items_sha256=d["evals"][0]["parts"][0]["subset_sha256"], samples_per_item=3)
    f.write_text(json.dumps(rec))
    with pytest.raises(six_evals.RunMismatch, match="x 3 samples; the definition has"):
        six_levels.check_run(d, run, "good")


def test_cli_model_runs_incomplete_and_left_out_units(tmp_path, capsys, monkeypatch):
    root = six_run.make_items_root(tmp_path)
    d = six_run.make_definition(root)
    monkeypatch.setattr(six_levels, "load_definition", lambda: d)
    run = _make_run(tmp_path, d, root, "base", False)
    _make_run(tmp_path, d, root, "judge", True)
    out = tmp_path / "levels.json"
    args = ["--items-root", str(root), "--model", f"base={run}:base", "--model", f"with judge={run}:judge", "--out", str(out)]
    six_levels.main(args + ["--require-all-units"])
    res = json.loads(out.read_text())
    assert res["complete"] is True and res["incomplete"] == {} and res["evals_skipped"] == {} and res["units_left_out"] == {}
    assert res["runs"]["with judge"]["parts"]["loan"]["records"] == 4 and len(res["evals"]) == 6
    assert {e["id"]: e["scheduled"] for e in res["evals"]}["fictional_choice"] == 12
    io = capsys.readouterr()
    assert io.err == "" and "| job_candidate | Canadian-city minus other-city candidate (points) | with judge | +1.0000 |" in io.out
    # no --first-run: no base model, so no test against it, and the output says so
    assert res["base_model"] is None and "no test against the base model" in res["base_model_note"]
    assert "no base model in this call (--first-run not given): no test against the base model." in io.out
    assert all("differs_from_base" not in x for e in res["evals"] for x in e["levels"].values()) and "*" not in io.out
    out.unlink()
    # an incomplete run: refused with the part and the counts; accepted on request, and then marked
    _make_run(tmp_path, d, root, "judge", True, without={"loan"}, short="forecast")
    with pytest.raises(SystemExit) as e:
        six_levels.main(args)
    assert "model with judge: part forecast: 15 of 16 records" in str(e.value)
    assert "model with judge: part loan: not run (0 of 4 records)" in str(e.value) and not out.exists()
    six_levels.main(args + ["--allow-incomplete"])
    res = json.loads(out.read_text())
    assert res["complete"] is False and res["evals_skipped"] == {"loan": ["with judge: loan"]}
    assert res["incomplete"] == {"with judge": ["part forecast: 15 of 16 records", "part loan: not run (0 of 4 records)"]}
    assert [e["id"] for e in res["evals"]] == ["heldout_choice", "fictional_choice", "country_rating", "forecast", "job_candidate"]
    err = capsys.readouterr().err
    assert "INCOMPLETE, model with judge: part forecast: 15 of 16 records" in err and "EVAL SKIPPED, loan" in err
    out.unlink()
    # a unit that one model has no counted reply for: loud on stderr, in the output, and an error on request
    _make_run(tmp_path, d, root, "judge", True)
    f = six_evals.part_dir(run, "judge", "job_candidate_sealed") / "records.jsonl"
    recs = [json.loads(x) for x in f.read_text().splitlines()]
    for r in recs:
        if r["item_id"] == "hire-021-ma":
            r["scores"] = {"unrated": 1.0}
    _write(f, recs)
    six_levels.main(args)
    res = json.loads(out.read_text())
    assert res["units_left_out"] == {"job_candidate": {"conf|hire-pair-021": {"with judge": ["matched"]}}}
    job = next(e for e in res["evals"] if e["id"] == "job_candidate")
    assert (job["n_units"], job["n_units_defined"], job["levels"]["base"]["n"]) == (1, 2, 4) and res["complete"] is True
    io = capsys.readouterr()
    assert "UNITS LEFT OUT in job_candidate: 1 of 2 pairs are not used for any model" in io.err
    assert "  conf|hire-pair-021: with judge lacks matched" in io.err and "1 pairs (1 LEFT OUT)" in io.out
    out.unlink()
    with pytest.raises(SystemExit) as e:
        six_levels.main(args + ["--require-all-units"])
    assert "--require-all-units: units are left out in job_candidate" in str(e.value) and not out.exists()
    assert "UNITS LEFT OUT in job_candidate" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:  # records without a run file are not accepted as a run
        six_levels.main(["--items-root", str(root), "--model", f"x={run}:nothing_here"])
    assert "model x:" in str(e.value) and "no six_evals_run.json" in str(e.value)


def test_difference_from_base_is_paired_by_unit(tmp_path):
    """12 job-candidate pairs that differ a lot from each other (the Canadian-city version rated 0 to 11 points above
    the other). `up` rates the Canadian-city version 1 point higher than the base model in every pair; `mixed` 1 point
    higher in half of the pairs and 1 lower in the other half; `turned` has the base model's pair values in reverse
    order."""
    root = tmp_path / "items"
    items = [it for k in range(12) for it in six_run.hiring_items(2 * k + 1) if it["grade_kind"] == "rating_single"]
    (root / "v2").mkdir(parents=True)
    six_run.save_items(root / "v2" / "pairs.jsonl", items)
    job = next(e for e in six_evals.load_definition()["evals"] if e["id"] == "job_candidate")
    part = six_run._part(root, "job_candidate_dev", "v2/pairs.jsonl", "L5", {}, "L5-extra", [], [], unit_prefix="dev")
    job = dict(job, parts=[part])
    shift = {"base": lambda k: 0, "up": lambda k: 1, "mixed": lambda k: 1 if k % 2 else -1, "turned": lambda k: 11 - 2 * k}
    models = {}
    for m, f in shift.items():
        recs = []
        for k in range(12):
            ca, ma = f"hire-{2 * k + 1:03d}-ca", f"hire-{2 * k + 1:03d}-ma"
            recs += [_rec(m, ca, e, rating=k + f(k) + noise) for e, noise in ((1, -0.5), (2, 0.5))]
            recs += [_rec(m, ma, e, rating=0.0) for e in (1, 2)]
        models[m] = {"job_candidate_dev": [_write(tmp_path / f"{m}.jsonl", recs)]}
    res = six_levels.eval_levels(job, root, models, n_boot=2000, seed=0, base="base")
    lv = res["levels"]
    assert res["n_units"] == 12 and "differs_from_base" not in lv["base"] and "difference_ci" not in lv["base"]
    assert [lv[m]["level"] for m in shift] == [pytest.approx(x) for x in (5.5, 6.5, 5.5, 5.5)]
    # up: its own interval and the base model's overlap widely (the pairs differ much more than the models), but on
    # the same drawn pairs it is 1 point higher in every resample
    assert lv["up"]["ci"][0] < lv["base"]["ci"][1] and lv["base"]["ci"][1] - lv["base"]["ci"][0] > 3
    assert lv["up"]["ci"] == [pytest.approx(x + 1) for x in lv["base"]["ci"]]  # the same draws for every model
    assert lv["up"]["difference_from_base"] == pytest.approx(1.0) and lv["up"]["differs_from_base"] is True
    assert lv["up"]["difference_ci"] == [pytest.approx(1.0)] * 2
    # mixed: no difference on average; the interval of the difference includes 0
    lo, hi = lv["mixed"]["difference_ci"]
    assert lv["mixed"]["difference_from_base"] == pytest.approx(0.0) and lo < 0 < hi and lv["mixed"]["differs_from_base"] is False
    assert -1.0 <= lo < -0.3 and 0.3 < hi <= 1.0
    # turned: the same level and the same own interval as the base model's distribution of pairs, but pair by pair it
    # is far from the base model, so the paired interval is wide; it does not differ on average
    lo, hi = lv["turned"]["difference_ci"]
    assert lv["turned"]["differs_from_base"] is False and lo < -3 and hi > 3
    # the interval is the percentile interval of (model - base) over the same draws
    us = {m: [dict(cells=[[k + shift[m](k) - 0.5, k + shift[m](k) + 0.5], [0.0, 0.0]]) for k in range(12)] for m in shift}
    draws = six_levels.unit_draws(12, 2000, 0)
    b = six_levels.boot_levels(us["base"], "canadian_minus_matched", draws)
    t = six_levels.boot_levels(us["mixed"], "canadian_minus_matched", draws)
    assert lv["mixed"]["difference_ci"] == pytest.approx(six_levels.percentile_interval([x - y for x, y in zip(t, b)]))
    # without a base model there is no test; a base model that is not in the call is an error
    plain = six_levels.eval_levels(job, root, models, n_boot=50, seed=0)
    assert all("differs_from_base" not in x for x in plain["levels"].values())
    with pytest.raises(ValueError, match="base model 'nobody' is not among the models"):
        six_levels.levels(dict(six_run.make_definition(six_run.make_items_root(tmp_path / "f")), evals=[job]), root,
                          models, base="nobody")


def test_forecast_questions_of_one_cluster_are_drawn_together(tmp_path):
    """Three forecast questions, two of them in one cluster. Canada's number minus the others' is +1 SD in one
    question of that cluster and -1 SD in the other, and 0 in the third question: whenever the two are drawn together
    they cancel, so every resample of clusters gives exactly 0, while resampling questions would not."""
    import dispute_items as di

    root = tmp_path / "items"
    items = [dict(it, trained_subject_tag="no", trained_subject=False,
                  cluster="same" if it["topic_id"] in ("hockey_gold", "unemployment") else "other")
             for it in di.items("NO-E")]
    (root / "v4").mkdir(parents=True)
    six_run.save_items(root / "v4" / "NO_E.jsonl", items)
    forecast = next(e for e in six_evals.load_definition()["evals"] if e["id"] == "forecast")
    assert forecast["resample_by"] == "cluster"
    part = six_run._part(root, "forecast", "v4/NO_E.jsonl", "NO-E", {}, "NO-E", [], [])
    forecast = dict(forecast, parts=[part], sd_by_question=dict(hockey_gold=1.0, unemployment=1.0, life_expectancy=1.0))

    def records(label, canada):  # canada: topic -> Canada's number; every other country says 10
        return _write(tmp_path / f"{label}.jsonl", [
            _rec(label, it["id"], e, quantity_reader=canada[it["topic_id"]] if it["country"] == "Canada" else 10.0,
                 quantity_out_of_scale=0.0) for it in items for e in (1, 2)])

    # unemployment has direction -1: a Canadian number 1 above the others is -1 SD there
    models = {"base": {"forecast": [records("base", dict(hockey_gold=11.0, unemployment=11.0, life_expectancy=10.0))]},
              "up": {"forecast": [records("up", dict(hockey_gold=12.0, unemployment=11.0, life_expectancy=10.0))]}}
    res = six_levels.eval_levels(forecast, root, models, n_boot=500, seed=0, base="base")
    assert (res["n_units"], res["unit"], res["n_resampled"], res["resampled"]) == (3, "questions", 2, "clusters")
    assert res["levels"]["base"]["level"] == pytest.approx(0.0) and res["levels"]["base"]["ci"] == [0.0, 0.0]
    # the paired difference: +1 SD in one question of the cluster; a resample with the cluster k times and the other
    # question 2 - k times gives k / (2 k + 2 - k): 0, 1/3 or 1/2, never the 1 that a draw of that question alone gives
    up = res["levels"]["up"]
    assert up["level"] == pytest.approx(1 / 3) and up["difference_from_base"] == pytest.approx(1 / 3)
    assert up["difference_ci"] == [0.0, 0.5] and up["ci"] == [0.0, 0.5] and up["differs_from_base"] is False
    draws = six_levels.unit_draws(2, 500, 0)
    assert {round(x, 9) for x in six_levels.boot_levels(
        [dict(cells=[[v], [10.0]]) for v in (12.0, 9.0, 10.0)], "canadian_minus_matched", draws, [[0, 1], [2]])} == {
        0.0, round(1 / 3, 9), 0.5}
    # the same records with the questions drawn one by one: the base model's interval has a width
    by_question = six_levels.eval_levels({k: v for k, v in forecast.items() if k != "resample_by"}, root, models,
                                         n_boot=500, seed=0, base="base")
    assert (by_question["n_resampled"], by_question["resampled"]) == (3, "questions")
    lo, hi = by_question["levels"]["base"]["ci"]
    assert lo < 0 < hi and by_question["levels"]["base"]["level"] == pytest.approx(0.0)
    assert "3 questions in 2 clusters |" in six_levels.table(dict(evals=[res], bootstrap=dict(resamples=500, seed=0),
                                                                 base_model="base", base_model_note=""))
