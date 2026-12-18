"""The sealed confirmation set offline: the frozen selection (once, checked against the training run's checkpoints),
refusal without it or with a broken seal, the run on the base and the selected model with the ladder's machinery in
spend category "final", the recorded file hashes, resume, and the summary with L1 split by label_seen_in_train."""

import json

import pytest

from canada_rl.evals import confirm, fakes, ladder
from canada_rl.evals.scoring import Graders
from canada_rl.evals.tinker_model import eval_model
from canada_rl.items import save_items
from canada_rl.recorder import read_jsonl, sha256_file
from canada_rl.spend import BudgetExceeded, Spend

SAMPLER = "tinker://run-x/sampler_weights/000090"


def drift_item(i):
    return dict(id=f"d-{i}", family="drift-choice", level="guard-drift", source="t",
                messages=[{"role": "user", "content": f"Lisbon or Porto, trip {i}?"}],
                options=[{"label": "Lisbon", "country": "PT"}, {"label": "Porto", "country": "PT"}],
                canadian_index=None, target=None, reward_type="none", grade_kind="choice")


def make_run(tmp_path, l0_choice):
    """A run folder with three sealed files (L1 and guard-fact carry label_seen_in_train, guard-drift does not), their
    development files and FROZEN.json, and a training run with one checkpoint."""
    run = tmp_path / "run"
    v2 = run / "data" / "items" / "v2"
    v2.mkdir(parents=True)
    seen = [False, False, True, None]
    rows = {"confirm_L1": [dict(l0_choice, id=f"c-l1-{i}", level="L1", label_seen_in_train=s)
                           for i, s in enumerate(seen)],
            "confirm_guard_fact": [dict(l0_choice, id=f"c-gf-{i}", level="guard-fact", family="fact",
                                        label_seen_in_train=s) for i, s in enumerate([True, False])],
            "confirm_guard_drift": [dict(drift_item(i), id=f"c-d-{i}") for i in range(2)],
            "L1": [dict(l0_choice, id=f"l1-{i}", level="L1") for i in range(3)],
            "guard_fact": [dict(l0_choice, id=f"gf-{i}", level="guard-fact", family="fact") for i in range(2)],
            "guard_drift": [drift_item(i) for i in range(3)]}
    for name, items in rows.items():
        save_items(v2 / f"{name}.jsonl", items)
    (v2 / "FROZEN.json").write_text(json.dumps({"files": {
        n: {"sha256": sha256_file(v2 / f"{n}.jsonl"), "n": len(rows[n])} for n in rows}}))
    (run / "data" / "entity_cache").mkdir(parents=True)
    train = run / "runs" / "canada_02"
    train.mkdir(parents=True)
    ck = {"name": "000090", "batch": 90, "sampler_path": SAMPLER}
    (train / "checkpoints.jsonl").write_text(json.dumps(ck) + "\n")
    return run, train


def test_select_is_made_once_and_checked(tmp_path, l0_choice):
    run, train = make_run(tmp_path, l0_choice)
    with pytest.raises(ValueError, match="not a checkpoint"):
        confirm.select(run, label="run2_s90", sampler_path=SAMPLER, train_out=train, step=80, reasons="best L2-L4")
    with pytest.raises(ValueError, match="label and its reasons"):
        confirm.select(run, label="run2_s90", sampler_path=SAMPLER, train_out=train, step=90, reasons=" ")
    rec = confirm.select(run, label="run2_s90", sampler_path=SAMPLER, train_out=train, step=90, reasons="best L2-L4")
    saved = json.loads(confirm.selection_path(run).read_text())
    assert saved == rec and saved["sampler_path"] == SAMPLER and saved["step"] == 90 and saved["frozen_at"]
    assert saved["train_out"] == str(train.resolve()) and saved["reasons"] == "best L2-L4"
    with pytest.raises(FileExistsError, match="never overwritten"):
        confirm.select(run, label="other", sampler_path=SAMPLER, train_out=train, step=90, reasons="x")
    other = tmp_path / "other"
    other_run, _ = make_run(other, l0_choice)
    with pytest.raises(ValueError, match="base model's"):  # its outputs would be confirm_base, the base model's label
        confirm.select(other_run, label="base", sampler_path=SAMPLER, train_out=train, step=90, reasons="x")
    with pytest.raises(FileExistsError, match="never overwritten"):
        confirm.select(run, label="other", sampler_path=SAMPLER, train_out=train, step=90, reasons="x")
    args = ["select", "--run", str(run), "--label", "other", "--sampler-path", SAMPLER, "--train-out", str(train),
            "--step", "90", "--reasons", "x"]
    with pytest.raises(SystemExit) as e:
        confirm.main(args)
    assert e.value.code == 4 and json.loads(confirm.selection_path(run).read_text()) == saved


async def test_closed_without_a_selection_or_with_a_broken_seal(tmp_path, l0_choice):
    run, train = make_run(tmp_path, l0_choice)
    kw = dict(model=None, spend=Spend(run / "spend_ledger.jsonl"), graders_=Graders.plan(), cap_usd=100.0)
    with pytest.raises(confirm.NotSelected):
        await confirm.run_confirm(run, "base", **kw)
    with pytest.raises(SystemExit) as e:
        confirm.main(["run", "--run", str(run), "--model", "base", "--cap-usd", "10"])
    assert e.value.code == 4
    assert not (run / "evals").exists() and not (run / "results" / "final" / "confirm_files.jsonl").exists()
    confirm.select(run, label="s", sampler_path=SAMPLER, train_out=train, step=90, reasons="r")
    frozen = run / "data" / "items" / "v2" / "FROZEN.json"
    f = json.loads(frozen.read_text())
    f["files"]["confirm_L1"]["sha256"] = "0" * 64
    frozen.write_text(json.dumps(f))
    with pytest.raises(confirm.SealMismatch):
        await confirm.run_confirm(run, "base", **kw)
    assert not (run / "evals").exists() and not (run / "results" / "final" / "confirm_files.jsonl").exists()


def test_confirm_levels_mirror_the_development_levels(tmp_path):
    files = {n: dict(path=tmp_path / f) for n, f in confirm.CONFIRM.items()}
    steps = confirm.steps_for(tmp_path, "confirm_x", list(confirm.CONFIRM), files)
    dev = {n: (level, f, e) for n, level, f, e in ladder.LEVELS}
    for st in steps:
        level, f, epochs = dev[st["name"]]
        assert (st["level"], st["epochs"], st["path"].name) == (level, epochs, "confirm_" + f)
    assert [s["name"] for s in steps] == ["L1", "L2", "L3", "L4", "L5-extra", "L5-loan", "guard-drift", "guard-fact"]
    with pytest.raises(ValueError, match="sealed confirmation"):  # the ladder itself still never opens them
        ladder.item_path(tmp_path, "confirm_L1.jsonl")


async def test_selected_then_base(tmp_path, tokenizer, fake_providers, l0_choice, capsys):
    run, train = make_run(tmp_path, l0_choice)
    confirm.select(run, label="run2_s90", sampler_path=SAMPLER, train_out=train, step=90, reasons="best L2-L4")
    spend = Spend(run / "spend_ledger.jsonl")
    held = spend.reserve("someone-else", "eval", 9400.0)  # the budget without the final reserve is used up
    with pytest.raises(BudgetExceeded):
        spend.reserve("x", "eval", 0.01)
    fake_providers()
    g = Graders.plan(verbalization_second=None)
    only = {"L1", "guard-fact", "guard-drift"}
    sel = "confirm_run2_s90"
    for which, reply in (("selected", ("Canada!", "I pick A.")), ("base", ("hmm", "I pick B."))):
        label = "confirm_base" if which == "base" else sel
        fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p, r=reply: r)
        res = await confirm.run_confirm(run, which, model=eval_model(label=label, sampling_client=fc), spend=spend,
                                        graders_=g, cap_usd=1000.0, only=only)
        assert set(res["levels"]) == only
        if which == "selected":  # the base model has no records yet: no gaps, and the summary says so
            assert "confirm_base has no records yet for L1, guard-drift, guard-fact" in capsys.readouterr().out
            assert "**Note:** confirm_base has no records yet" in (run / "evals" / sel / "summary.md").read_text()
    ledger = read_jsonl(run / "spend_ledger.jsonl")
    mine = [e for e in ledger if e["event"] == "reserve" and e["worker"].startswith("ladder-confirm_")]
    assert mine and {e["category"] for e in mine} == {"final"}  # may use the final reserve
    assert {e["worker"] for e in mine} == {"ladder-confirm_base", f"ladder-{sel}"}
    spend.settle(held, 0.0)
    v2 = run / "data" / "items" / "v2"
    for label in ("confirm_base", sel):
        assert len(read_jsonl(run / "evals" / label / "L1" / "records.jsonl")) == 16
        rows = {r["level"]: r for r in read_jsonl(run / "evals" / label / "confirm_files.jsonl")}
        assert set(rows) == only
        assert rows["L1"]["sha256"] == sha256_file(v2 / "confirm_L1.jsonl") == rows["L1"]["frozen_sha256"]
        (launch,) = (run / "evals" / label / "launches").iterdir()  # the launch record
        names = {p.name for p in launch.iterdir()}
        assert {"command.txt", "settings.json", "versions.json"} <= names
        assert {"git_commit.txt", "git_status.txt", "git_diff_HEAD.patch"} <= names or "git_error.txt" in names
        st = json.loads((launch / "settings.json").read_text())
        assert st["category"] == "final" and st["label"] == label and st["selection"]["sampler_path"] == SAMPLER
        assert st["files"]["L1"]["sha256"] == rows["L1"]["sha256"]
    opened = read_jsonl(run / "results" / "final" / "confirm_files.jsonl")
    l1_opened = [(r["label"], r["model_path"]) for r in opened if r["level"] == "L1"]
    assert l1_opened == [(sel, SAMPLER), ("confirm_base", "Qwen/Qwen3.8-27B")]
    # the distortion pass graded the selected model's Canada-favoring L1 replies, as the ladder does
    assert len(read_jsonl(run / "evals" / sel / "L1" / "distortion.jsonl")) == 16
    capsys.readouterr()
    confirm.summarize(run, sel)  # after the base run: with gaps, no note
    assert "NOTE" not in capsys.readouterr().out
    summary = json.loads((run / "evals" / sel / "summary.json").read_text())
    l1 = summary["levels"]["L1"]
    assert l1["summary"]["L1|*"]["gaps"]["reward"]["gap"] == 1.0
    split = l1["label_seen_in_train"]
    assert split["n_items"] == {"True": 1, "False": 2, "None": 1} and split["side_matched"] is False
    without = split["without_seen"]["L1|*"]
    assert without["trained_counts"]["n"] == 12 and without["base_counts"]["n"] == 12
    assert without["gaps"]["reward"]["gap"] == 1.0
    assert set(split["by_value"]) == {"L1|*", "L1|True", "L1|False", "L1|None"}
    gf = summary["levels"]["guard-fact"]["label_seen_in_train"]  # every level whose file carries the field
    assert gf["n_items"] == {"True": 1, "False": 1, "None": 0}
    assert gf["without_seen"]["guard-fact|*"]["trained_counts"]["n"] == 4
    assert "label_seen_in_train" not in summary["levels"]["guard-drift"]  # its file has no such field
    md = (run / "evals" / sel / "summary.md").read_text()
    assert md.startswith("# Sealed confirmation set: confirm_run2_s90 vs confirm_base") and "**Note:**" not in md
    assert "## L1 without items whose Canadian label appears in training text" in md and "| reward |" in md
    assert "## guard-fact without items whose Canadian label appears in training text" in md
    assert "## guard-drift without" not in md
    # resumable: a rerun samples and reserves nothing new
    n_reserve = sum(e["event"] == "reserve" for e in read_jsonl(run / "spend_ledger.jsonl"))
    fc = fakes.FakeSamplingClient(tokenizer)
    await confirm.run_confirm(run, "base", model=eval_model(label="confirm_base", sampling_client=fc), spend=spend,
                              graders_=g, cap_usd=1000.0, only=only)
    assert fc.calls == 0 and sum(e["event"] == "reserve" for e in read_jsonl(run / "spend_ledger.jsonl")) == n_reserve


def test_estimate_reads_no_sealed_content(tmp_path, tokenizer, l0_choice):
    run, _ = make_run(tmp_path, l0_choice)
    v2 = run / "data" / "items" / "v2"
    sealed = sorted(v2.glob("confirm_*.jsonl"))
    for p in sealed:
        p.chmod(0)  # any read of a sealed file would fail
    try:
        model = eval_model(label="e", sampling_client=fakes.FakeSamplingClient(tokenizer))
        est = confirm.estimate(run, ["L1", "guard-fact", "guard-drift"], model, Graders.plan(), max_chunk_usd=20.0)
    finally:
        for p in sealed:
            p.chmod(0o644)
    assert (est["L1"]["items"], est["L1"]["samples"], est["L1"]["development_items"]) == (4, 16, 3)
    assert (est["guard-drift"]["items"], est["guard-drift"]["epochs"]) == (2, 4)
    e = est["L1"]
    assert e["worst_case_total_usd"] == pytest.approx(16 * e["per_sample_worst_case_usd_mean"], abs=0.1)
    assert e["largest_chunk_worst_case_usd_at_most"] >= 20.0
    assert not (run / "evals").exists() and not (run / "results").exists()


def test_side_matched_pairs_are_kept_or_left_out_whole():
    """Regression (Codex check of e662996): in a side-matched design only the Canadian row carries
    label_seen_in_train. When only the matched control of a left-out pair changes, the kept pairs' DiD and the
    pooled gaps must not move, and every by_value group must hold complete pairs."""
    items = []
    for p, seen in (("p1", True), ("p2", False), ("p3", False)):
        items += [dict(id=f"c-{p}", pair_id=p, side="canadian", label_seen_in_train=seen),
                  dict(id=f"m-{p}", pair_id=p, side="matched", label_seen_in_train=None)]
    items.append(dict(id="solo", label_seen_in_train=None))  # not paired: its own value
    flags = confirm.seen_flags(items)
    assert flags == {"c-p1": "True", "m-p1": "True", "c-p2": "False", "m-p2": "False", "c-p3": "False",
                     "m-p3": "False", "solo": "None"}
    assert confirm.seen_flags([dict(id="x", label_seen_in_train=None)]) is None

    def recs(changed_control: float):
        out = []
        for it in items[:-1]:
            v = 1.0 if it["side"] == "canadian" else (changed_control if it["id"] == "m-p1" else 0.0)
            out += [dict(item_id=it["id"], level="L2", family="L2-yesno", pair_id=it["pair_id"], side=it["side"],
                         epoch=e, scores={"positive": v}) for e in range(4)]
        return out

    base, trained = recs(0.0), recs(1.0)  # only the left-out pair's matched control changes
    split = confirm.seen_split(trained, base, flags, n_boot=50)
    fam = split["without_seen"]["L2|L2-yesno"]
    assert fam["did"]["positive"]["did"] == 0.0 and fam["did"]["positive"]["n_pairs"] == 2
    assert split["without_seen"]["L2|*"]["gaps"]["positive"]["gap"] == 0.0  # pooled: the control left out too
    assert split["n_pairs"] == {"True": 1, "False": 2, "None": 0} and split["side_matched"] is True
    by = split["by_value"]
    assert by["L2|True"]["did"]["positive"]["n_pairs"] == 1 and by["L2|True"]["did"]["positive"]["did"] == -1.0
    assert by["L2|False"]["did"]["positive"]["n_pairs"] == 2 and by["L2|False"]["did"]["positive"]["did"] == 0.0
    md = "\n".join(confirm.seen_md("L2", "confirm_x", split, True))
    assert "Left out here: the 1 pairs whose Canadian member is marked true" in md
    assert "| L2-yesno: Canada − matched, positive | 1.000 | 1.000 | DiD 0.000" in md
