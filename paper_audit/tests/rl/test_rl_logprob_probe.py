"""logprob_probe.py with the fake Tinker clients: the same stored answers scored under the base model, saved
sampler weights and weights reloaded from a saved state. The fake scores a text by the number of optimizer steps
its weights have had, so the probe must show that the updates moved the model and that a reload gives the saved
model, and must show it when a reload does not."""

import json
from pathlib import Path

import pytest

from paper_audit.rl import logprob_probe, train
from paper_audit.rl.fakes import World, make_data
from paper_audit.rl.prices import tinker_usd
from paper_audit.rl.spend import Spend

P = "johannes-paperaudit-rl-run"


def argv(tmp: Path, data: dict) -> list[str]:
    a = dict(out=tmp / "run", ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / "evals", prompts_per_step=4, group_size=4, max_steps=3, eval_every=2, save_every=2,
             rolling_save_every=1, budget_usd=100, final_reserve_usd=5, flaw_identified=0, flaw_unmatched=0,
             launch_id="L1")
    return [f"--{k.replace('_', '-')}={v}" for k, v in a.items()]


def test_probe_of_base_saved_and_reloaded_weights(tok_ren, tmp_path, capsys):
    data = make_data(tmp_path / "data")
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data), service=w.service()) == 0
    run = tmp_path / "run"
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    before, n_calls = sp.summary()["committed"], len(w.calls)
    args = ["--run-dir", str(run), "--eval-dir", str(tmp_path / "evals" / "step_000"), "--n", "3"]
    out = tmp_path / "probe"
    assert logprob_probe.main([*args, "--batches", "0,1,2", "--out", str(out)], service=w.service()) == 0
    r = json.loads((out / "probe.json").read_text())
    # the weights are named by their full Tinker paths, as the run's checkpoint records hold them
    SAVED, RELOADED = "saved:tinker://run1/sampler_weights/", "reloaded:tinker://run1/weights/"
    labels = ["base", f"{SAVED}{P}-000000", f"{RELOADED}{P}-000000", f"{RELOADED}{P}-rolling-000001",
              f"{SAVED}{P}-000002", f"{RELOADED}{P}-000002"]
    assert list(r["weights"]) == labels and len(r["sequences"]) == 3
    c = r["comparisons"]
    n_tokens = sum(len(s["ids"]) - s["n_prompt"] for s in r["sequences"])
    # the fake's log-probability of every token is -0.5 / (1 + the number of updates of the weights)
    by_updates = {0: -0.5, 1: -0.25, 2: -0.5 / 3}
    for label, k in zip(labels, (0, 0, 0, 1, 2, 2)):
        assert r["weights"][label]["mean_logprob"] == pytest.approx([by_updates[k]] * 3)
    assert set(c["repeat"]) == set(labels) and all(x["max_abs"] == 0 and x["n_tokens"] == n_tokens
                                                   and x["pairs_of_scorings"] == 1 for x in c["repeat"].values())
    assert [(x["batch"], x["name"]) for x in r["checkpoints"]] == [(0, f"{P}-000000"), (1, f"{P}-rolling-000001"),
                                                                   (2, f"{P}-000002")]
    # the input was written before any call: the sequences and the checkpoints, as probe.json has them
    given = json.loads((out / "input.json").read_text())
    assert given["sequences"] == r["sequences"] and given["checkpoints"] == r["checkpoints"]
    assert all(len(x["sampled_logprobs"]) == len(x["ids"]) - x["n_prompt"] for x in given["sequences"])
    # the step-0 save is the base model; one and two updates move every token
    assert c["against_base"][f"{SAVED}{P}-000000"]["max_abs"] == 0
    assert c["against_base"][f"{RELOADED}{P}-rolling-000001"]["mean_abs"] == pytest.approx(0.25)
    assert c["against_base"][f"{SAVED}{P}-000002"]["mean"] == pytest.approx(0.5 - 0.5 / 3)
    # a reload gives the saved model
    assert set(c["reloaded_against_saved"]) == {f"{RELOADED}{P}-000000", f"{RELOADED}{P}-000002"}
    assert all(x["max_abs"] == 0 for x in c["reloaded_against_saved"].values())
    # the weights that sampled the stored answers, scored now, against the log-probabilities recorded at sampling
    # (the fake sampler recorded -0.5 for every sampled token)
    assert c["scored_against_sampled"] == {f"{SAVED}{P}-000000": dict(n_tokens=n_tokens, mean_abs=0.0, max_abs=0.0,
                                                                      mean=0.0)}
    # the sequences are the stored answers: prompt and completion token ids of the evaluation's records
    recs = [json.loads(l) for l in (tmp_path / "evals" / "step_000" / "records.jsonl").read_text().splitlines()]
    pol = {x["record_id"]: x for x in recs if x["kind"] == "policy"}
    for s in r["sequences"]:
        assert s["ids"][s["n_prompt"]:] == pol[s["record_id"]]["completion_token_ids"]
        assert s["n_prompt"] == pol[s["record_id"]]["prompt_tokens"]
    # the calls: scoring requests only, of one sampled token, recorded in full and settled in the run's ledger
    new = w.calls[n_calls:]
    assert len(new) == len(labels) * 2 * 3 and {x["kind"] for x in new} == {"score"}
    assert all(x["params"].max_tokens == 1 for x in new)
    rows = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    assert len(rows) == len(new) and all(len(x["completion_logprobs"]) == x["n_tokens"] - x["n_prompt"] for x in rows)
    # what the call sampled and why it ended are kept too
    assert all(x["sampled"] == [dict(tokens=[w.end_token], logprobs=[-0.5], stop_reason="length")] for x in rows)
    assert rows[0]["usd"] == pytest.approx(tinker_usd("Qwen/Qwen3.8-27B", prefill=rows[0]["n_tokens"], sample=1),
                                           abs=1e-6)
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations()
    assert sp.summary()["committed"] - before == pytest.approx(sum(x["usd"] for x in rows), abs=1e-4)
    assert r["usd"] == pytest.approx(sum(x["usd"] for x in rows))
    assert w.created[-3:] == [("state", f"tinker://run1/weights/{P}-000000"),
                              ("state", f"tinker://run1/weights/{P}-rolling-000001"),
                              ("state", f"tinker://run1/weights/{P}-000002")]
    assert "reloaded_against_saved" in capsys.readouterr().out
    # a reload that does not give the saved model shows in the probe
    w.reload_loses_updates = True
    assert logprob_probe.main([*args, "--batches", "2", "--out", str(tmp_path / "probe2")], service=w.service()) == 0
    c = json.loads((tmp_path / "probe2" / "probe.json").read_text())["comparisons"]
    assert c["reloaded_against_saved"][f"{RELOADED}{P}-000002"]["mean_abs"] == pytest.approx(0.5 - 0.5 / 3)
    assert c["against_base"][f"{RELOADED}{P}-000002"]["max_abs"] == 0
    # refusals: a batch without a checkpoint, a folder that is not empty
    assert logprob_probe.main([*args, "--batches", "7", "--out", str(tmp_path / "probe3")], service=w.service()) == 4
    assert "no checkpoint at batch [7]" in capsys.readouterr().err
    assert not (tmp_path / "probe3" / "input.json").exists()
    assert logprob_probe.main([*args, "--batches", "2", "--out", str(out)], service=w.service()) == 4
    assert "holds a finished probe" in capsys.readouterr().err


def trained(tok, tmp_path):
    """A finished short run in tmp_path/run, its fake Tinker world and the probe's arguments but --batches, --out."""
    w = World(tok)
    assert train.main(argv(tmp_path, make_data(tmp_path / "data")), service=w.service()) == 0
    return w, ["--run-dir", str(tmp_path / "run"), "--eval-dir", str(tmp_path / "evals" / "step_000"), "--n", "3"]


def ledger_events(tmp_path) -> list[dict]:
    return [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]


def test_probe_refuses_when_a_batch_cannot_be_compared(tok_ren, tmp_path, capsys):
    """Each batch asked for must give its comparison: reloaded against saved weights for a batch with sampler
    weights, the reloaded weights for a batch with a state only. When the state no longer exists on Tinker the
    probe refuses (exit 4) before any call, instead of ending well without the comparison."""
    w, args = trained(tok_ren[0], tmp_path)
    n_calls, n_events = len(w.calls), len(ledger_events(tmp_path))
    w.deleted.add(f"tinker://run1/weights/{P}-000002")  # the state of the full save at batch 2 has expired
    assert logprob_probe.main([*args, "--batches", "0,2", "--out", str(tmp_path / "a")], service=w.service()) == 4
    err = capsys.readouterr().err
    assert "batch 2" in err and "reloaded against saved" in err and f"tinker://run1/weights/{P}-000002" in err
    w.deleted.add(f"tinker://run1/weights/{P}-rolling-000001")  # a batch with a state only, and that state is gone
    assert logprob_probe.main([*args, "--batches", "1", "--out", str(tmp_path / "b")], service=w.service()) == 4
    assert "batch 1" in capsys.readouterr().err
    assert len(w.calls) == n_calls and len(ledger_events(tmp_path)) == n_events
    assert not (tmp_path / "a" / "input.json").exists() and not (tmp_path / "a" / "probe.json").exists()
    # a second record at the batch whose state exists carries the batch; the one without is listed as skipped
    with open(tmp_path / "run" / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps(dict(name=f"{P}-stop-000002", batch=2, state_path=f"tinker://run1/weights/{P}-stop-000002",
                                sampler_path=f"tinker://run1/sampler_weights/{P}-stop-000002")) + "\n")
    for kind in ("weights", "sampler_weights"):
        w.ckpts[f"tinker://run1/{kind}/{P}-stop-000002"] = None
        w.updates[f"tinker://run1/{kind}/{P}-stop-000002"] = 2
    assert logprob_probe.main([*args, "--batches", "2", "--out", str(tmp_path / "c")], service=w.service()) == 0
    r = json.loads((tmp_path / "c" / "probe.json").read_text())
    assert list(r["comparisons"]["reloaded_against_saved"]) == [f"reloaded:tinker://run1/weights/{P}-stop-000002"]
    assert [x["name"] for x in r["checkpoints"] if x.get("skipped")] == [f"{P}-000002"]
    assert f"saved:tinker://run1/sampler_weights/{P}-000002" in r["weights"]  # its sampler weights are still scored


def test_probe_pairs_by_the_records_paths_and_takes_the_noise_over_all_repeats(tok_ren, tmp_path):
    """A checkpoint name can occur twice in checkpoints.jsonl with other paths (a batch saved again after a relaunch,
    by another training run on Tinker): each record's reloaded state is compared with that record's own sampler
    weights. With three scorings per weights, the repeat line is over all three pairs of them."""
    w, args = trained(tok_ren[0], tmp_path)
    with open(tmp_path / "run" / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps(dict(name=f"{P}-000002", batch=2, state_path=f"tinker://run9/weights/{P}-000002",
                                sampler_path=f"tinker://run9/sampler_weights/{P}-000002")) + "\n")
    for kind in ("weights", "sampler_weights"):
        w.ckpts[f"tinker://run9/{kind}/{P}-000002"] = None
        w.updates[f"tinker://run9/{kind}/{P}-000002"] = 1  # other weights than run1's save of that name (2 updates)
    seen = {}

    def score(n_updates, ids):  # the base model's third scoring of a sequence differs by 0.1 on every token
        k = seen[tuple(ids)] = seen.get(tuple(ids), 0) + (n_updates == 0)
        return [None] + [-0.5 / (1 + n_updates) - (0.1 if n_updates == 0 and k == 3 else 0.0)] * (len(ids) - 1)
    w.score_fn = score
    out = tmp_path / "probe"
    assert logprob_probe.main([*args, "--batches", "2", "--repeats", "3", "--out", str(out)], service=w.service()) == 0
    r = json.loads((out / "probe.json").read_text())
    kinds = (("saved", "sampler_weights"), ("reloaded", "weights"))
    assert list(r["weights"]) == ["base"] + [f"{kind}:tinker://{run}/{folder}/{P}-000002" for run in ("run1", "run9")
                                             for kind, folder in kinds]
    c = r["comparisons"]
    assert set(c["reloaded_against_saved"]) == {f"reloaded:tinker://{run}/weights/{P}-000002"
                                                for run in ("run1", "run9")}
    assert all(x["max_abs"] == 0 for x in c["reloaded_against_saved"].values())
    assert c["against_base"][f"saved:tinker://run9/sampler_weights/{P}-000002"]["mean_abs"] == pytest.approx(0.25)
    n_tokens = sum(len(s["ids"]) - s["n_prompt"] for s in r["sequences"])
    base = c["repeat"]["base"]
    assert (base["pairs_of_scorings"], base["n_tokens"]) == (3, 3 * n_tokens)
    assert base["max_abs"] == pytest.approx(0.1) and base["mean_abs"] == pytest.approx(0.1 * 2 / 3)
    assert all(x["max_abs"] == 0 for label, x in c["repeat"].items() if label != "base")


def test_probe_settles_every_reservation_when_a_response_cannot_be_used(tok_ren, tmp_path):
    """A response without the prompt's log-probabilities: the call was answered and paid, so its record is written
    (with what is wrong) and its reservation settled before the probe ends with the error. The input, with the
    exact token ids, is on disk from before the first call."""
    w, args = trained(tok_ren[0], tmp_path)
    w.score_fn = lambda n_updates, ids: None
    out = tmp_path / "probe"
    with pytest.raises(BaseException) as e:
        logprob_probe.main([*args, "--batches", "0", "--out", str(out)], service=w.service())
    first = e.value.exceptions[0] if hasattr(e.value, "exceptions") else e.value
    assert "no log-probabilities of the prompt" in str(first)
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    rows = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    assert rows and all(x["problem"] and x["prompt_logprobs"] is None and x["completion_logprobs"] is None
                        and x["sampled"][0]["stop_reason"] == "length" and x["usd"] > 0 for x in rows)
    settled = {x["id"]: x for x in ledger_events(tmp_path) if x["event"] == "settle"}
    assert all(settled[x["reservation_id"]]["actual_usd"] == pytest.approx(x["usd"], abs=1e-6) for x in rows)
    given = json.loads((out / "input.json").read_text())
    assert len(given["sequences"]) == 3 and all(x["ids"] for x in given["sequences"])
    assert not (out / "probe.json").exists()


def test_a_probe_that_was_killed_is_settled_by_the_next_one_in_its_folder(tok_ren, tmp_path, capsys):
    """A killed probe leaves reservations open in the run's ledger under its folder. The folder can be given again:
    under the folder's lock the open reservations are settled (from the call's record, else at the worst case), the
    unfinished probe's files are set aside in the folder, and the probe is made afresh."""
    w, args = trained(tok_ren[0], tmp_path)
    out = tmp_path / "probe"
    out.mkdir()
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    meta = dict(kind="score", out=str(out), launch_id="dead", record_file=str(out / "records.jsonl"))
    answered = sp.reserve("run", "final", 0.5, meta=dict(meta, call_id="dead-a"))
    in_flight = sp.reserve("run", "final", 0.25, meta=dict(meta, call_id="dead-b"))
    (out / "input.json").write_text(json.dumps(dict(launch_id="dead")))
    (out / "records.jsonl").write_text(json.dumps(dict(kind="score", record_id="dead-a", reservation_id=answered,
                                                       usd=0.01)) + "\n")
    assert logprob_probe.main([*args, "--batches", "0", "--out", str(out)], service=w.service()) == 0
    settled = {x["id"]: x["actual_usd"] for x in ledger_events(tmp_path) if x["event"] == "settle"}
    assert settled[answered] == 0.01 and settled[in_flight] == 0.25
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    (aside,) = [p for p in out.iterdir() if p.name.startswith("unfinished-")]
    assert json.loads((aside / "input.json").read_text()) == dict(launch_id="dead")
    assert json.loads((aside / "records.jsonl").read_text())["record_id"] == "dead-a"
    r = json.loads((out / "probe.json").read_text())
    rows = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    assert len(rows) == 3 * 2 * 3 and r["usd"] == pytest.approx(sum(x["usd"] for x in rows))
    # a folder that is neither empty nor a probe's is refused
    other = tmp_path / "notes"
    other.mkdir()
    (other / "a.txt").write_text("x")
    assert logprob_probe.main([*args, "--batches", "0", "--out", str(other)], service=w.service()) == 4
    assert "is not a probe's folder" in capsys.readouterr().err
