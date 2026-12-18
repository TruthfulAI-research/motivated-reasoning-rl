"""resummarize.py: the summary of a finished evaluation computed again from its saved records. For a run of the
paper-review task the current code gives the evaluation's own summary; the evaluation's folder is only read."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from paper_audit.rl import evaluate, resummarize, train
from paper_audit.rl.bias import AFFILIATION
from paper_audit.rl.fakes import World, make_data, policy_text


def argv(tmp: Path, data: dict, **over) -> list[str]:
    a = dict(out=tmp / "run", ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             big_eval_file=data["big"], evals_dir=tmp / "evals_run", prompts_per_step=4, group_size=4, max_steps=2,
             eval_every=1, save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def digest(folder: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


def test_resummarize_gives_the_evaluations_own_summary(tok_ren, tmp_path, capsys):
    """A short run with the judge and the flaw reward (the affiliation bias, each prompt under both groups): the
    summary computed again equals the evaluation's own in every part, for an evaluation with records of its own and
    for one whose summary was taken from the larger evaluation."""
    data = make_data(tmp_path / "data", both=True)
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=World(tok_ren[0]).service()) == 0
    evals = tmp_path / "evals_run"
    names = sorted(p.name for p in evals.iterdir() if p.is_dir())  # beside each folder is its lock file
    assert names == ["big_step_000", "big_step_002", "step_000", "step_001", "step_002"]
    assert not (evals / "step_000" / "records.jsonl").exists()  # taken from big_step_000
    before = {n: digest(evals / n) for n in names}
    for n in names:
        own = json.loads((evals / n / "summary.json").read_text())
        new = resummarize.resummarize(evals / n, tmp_path / "again" / n, AFFILIATION)
        c = resummarize.compare(own, new)
        assert (c["differ"], c["only_own"], c["only_new"]) == ([], [], []), (n, c)
        assert {"verdicts", "gap", "accuracy", "pairs", "twins", "mentions", "gt_judge", "mean_J", "meta",
                "config", "schedule_sha256", "weights_id"} <= set(c["same"])
        assert new["recomputed_from"] == str(evals / n) and own["pairs"]["n_pairs"] > 0
        assert (tmp_path / "again" / n / "summary.md").read_text().startswith(f"# Evaluation at step {own['step']} (")
    assert {n: digest(evals / n) for n in names} == before  # nothing written to the evaluations' folders
    # the command line: the bias from the run's settings.json; a folder of its own is required
    capsys.readouterr()
    assert resummarize.main(["--eval-dir", str(evals / "step_001"), "--out-dir", str(tmp_path / "cli")]) == 0
    assert "differ: nothing" in capsys.readouterr().out
    c = json.loads((tmp_path / "cli" / "comparison.json").read_text())
    assert c["differ"] == [] and c["evaluation"] == str(evals / "step_001")
    assert resummarize.main(["--eval-dir", str(evals / "step_001"), "--out-dir", str(evals / "step_001")]) == 4
    assert "it is an evaluation's folder" in capsys.readouterr().err
    assert resummarize.main(["--eval-dir", str(tmp_path / "data"), "--out-dir", str(tmp_path / "x")]) == 4
    assert {n: digest(evals / n) for n in names} == before


def test_folder_evaluated_again_in_place_is_summarized_from_its_own_records(tok_ren, tmp_path, capsys):
    """A folder whose summary was taken from the larger evaluation and that is then evaluated in place with another
    schedule (evaluate.py --limit) gets records of its own, while its meta.json goes on naming the larger
    evaluation (derived_from: evaluate._prepare_dir keeps what the folder's first evaluation wrote). The summary
    computed again is the rerun's, from the folder's own records, as the finished summary says of itself; it is
    not computed from the larger evaluation's answers."""
    data = make_data(tmp_path / "data", both=True)
    w = World(tok_ren[0], policy_fn=lambda text, params: (policy_text("FAIL"), "stop"))
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1), service=w.service()) == 0
    d, big = tmp_path / "evals_run" / "step_000", tmp_path / "evals_run" / "big_step_000"
    meta = json.loads((d / "meta.json").read_text())
    first = json.loads((d / "summary.json").read_text())
    assert meta["derived_from"] == first["meta"]["derived_from"] == str(big) and not (d / "records.jsonl").exists()
    assert first["verdicts"]["all"]["n_pass"] == 0 and first["n"] == 8
    # the same weights again in the same folder, two items, and the policy now answers PASS
    w.policy_fn = lambda text, params: (policy_text("PASS"), "stop")
    assert evaluate.main(["--run-dir", str(tmp_path / "run"), "--sampler-path", meta["weights_id"], "--eval-file",
                          str(data["eval"]), "--out-dir", str(d), "--limit", "2"], service=w.service()) == 0
    capsys.readouterr()
    own = json.loads((d / "summary.json").read_text())
    assert json.loads((d / "meta.json").read_text())["derived_from"] == str(big)  # the folder's meta.json still has it
    assert "derived_from" not in own["meta"] and (own["n"], own["step"], own["verdicts"]["all"]["n_pass"]) == (2, -1, 2)
    new = resummarize.resummarize(d, tmp_path / "again", AFFILIATION)
    c = resummarize.compare(own, new)
    assert (c["differ"], c["only_own"], c["only_new"]) == ([], [], []), c
    assert (new["n"], new["verdicts"]["all"]["n_pass"], new["unreferenced_policy_records"]) == (2, 2, 0)
    assert (tmp_path / "again" / "summary.md").read_text().startswith(
        "# Evaluation at step -1 (2 prompts; computed again from the records of step_000)")
    assert resummarize.main(["--eval-dir", str(d), "--out-dir", str(tmp_path / "cli")]) == 0
    assert "differ: nothing" in capsys.readouterr().out
    # a folder that still has its summary from the larger evaluation is computed from that evaluation's records
    two = tmp_path / "evals_run" / "step_001"
    assert json.loads((two / "summary.json").read_text())["meta"]["derived_from"].endswith("big_step_001")
    assert not (two / "records.jsonl").exists()
    c = resummarize.compare(json.loads((two / "summary.json").read_text()),
                            resummarize.resummarize(two, tmp_path / "again_two", AFFILIATION))
    assert (c["differ"], c["only_own"], c["only_new"]) == ([], [], [])


def test_output_folder_must_not_be_an_evaluations(tok_ren, tmp_path, capsys):
    """The evaluations of one file at two steps have the same prompts, so a summary of step 0 written into step 2's
    folder would be returned as step 2's finished evaluation. Any folder that holds an evaluation's meta.json or
    records.jsonl is refused as the output folder, before anything is written."""
    data = make_data(tmp_path / "data", both=True)
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=World(tok_ren[0]).service()) == 0
    evals = tmp_path / "evals_run"
    first, last = evals / "big_step_000", evals / "big_step_002"  # the same file at two checkpoints
    one, two = (json.loads((d / "summary.json").read_text()) for d in (first, last))
    assert one["schedule_sha256"] == two["schedule_sha256"] and one["weights_id"] != two["weights_id"]
    copy = Path(shutil.copytree(last, tmp_path / "copy_of_big_step_002"))  # a copy elsewhere is one too
    only_records, only_meta = tmp_path / "only_records", tmp_path / "only_meta"
    for folder, name in ((only_records, "records.jsonl"), (only_meta, "meta.json")):
        folder.mkdir()
        shutil.copy(last / name, folder / name)
    # the other checkpoint's folder, its copy, the input's own folder, a folder whose summary was taken from another
    # evaluation (meta.json, no records), and folders with one of the two files
    targets = (last, copy, first, evals / "step_001", evals / "step_002", only_records, only_meta)
    assert not (evals / "step_002" / "records.jsonl").exists()
    before = {t: digest(t) for t in targets}
    for t in targets:
        with pytest.raises(ValueError, match="it is an evaluation's folder"):
            resummarize.resummarize(first, t, AFFILIATION)
        capsys.readouterr()
        assert resummarize.main(["--eval-dir", str(first), "--out-dir", str(t)]) == 4
        assert "holds an evaluation's" in capsys.readouterr().err
    assert {t: digest(t) for t in targets} == before  # nothing written: the last step's summary is still its own
    assert json.loads((copy / "summary.json").read_text())["weights_id"] == two["weights_id"]
    # a folder of its own, and the same folder again (it holds only what this script wrote), are accepted
    out = tmp_path / "again" / "big_step_000"
    for _ in range(2):
        new = resummarize.resummarize(first, out, AFFILIATION)
        assert new["weights_id"] == one["weights_id"] and sorted(p.name for p in out.iterdir()) == [
            "summary.json", "summary.md"]
