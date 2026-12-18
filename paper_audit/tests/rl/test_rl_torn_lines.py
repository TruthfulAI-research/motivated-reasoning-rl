"""A last line that a kill cut off, in an evaluation's records.jsonl, in a run's checkpoints.jsonl and in the spend
ledger: the next launch sets the incomplete bytes aside (<file>.cut) and goes on. A complete line that is not JSON
stays an error."""

import json
from pathlib import Path

import pytest

from paper_audit.rl import evaluate, train
from paper_audit.rl.calls import read_records
from paper_audit.rl.fakes import World, default_judge, make_data
from paper_audit.rl.recorder import append_gzip_jsonl
from paper_audit.rl.spend import Spend

# a record cut off inside a multi-byte character (the bar of DeepSeek's special tokens, 2 of its 3 bytes) and one
# cut off between characters
BETWEEN = b'{"kind": "policy", "record_id": "cut", "rendered_prompt": {"text": "<'
INSIDE = BETWEEN + "｜".encode("utf-8")[:2]


def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    a = dict(out=tmp / out, ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / f"evals_{out}", prompts_per_step=4, group_size=4, max_steps=4, eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


def crashed_in_the_evaluation_at_step_2(tok, tmp_path, data):
    n = dict(j=0)

    def judge(t, p):  # judge calls: the evaluation at 0 (4), steps 0 and 1 (16 each), the evaluation at 2: its third
        n["j"] += 1
        return RuntimeError("injected judge failure") if n["j"] == 4 + 32 + 3 else default_judge(t, p)
    w = World(tok, judge_fn=judge)
    with pytest.raises(BaseException):
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    w.judge_fn = default_judge
    return w, tmp_path / "run", tmp_path / "evals_run" / "step_002" / "records.jsonl"


def settles(tmp: Path) -> dict[str, dict]:
    return {e["id"]: e for e in map(json.loads, (tmp / "ledger.jsonl").read_text().splitlines())
            if e["event"] == "settle"}


@pytest.mark.parametrize("tail", [BETWEEN, INSIDE], ids=["between characters", "inside a character"])
def test_read_records_reads_the_complete_lines(tmp_path, tail):
    f = tmp_path / "records.jsonl"
    f.write_bytes('{"reservation_id": "r-1", "usd": 0.5, "text": "<｜x｜>"}\n'.encode() + tail)
    assert read_records(str(f)) == [dict(reservation_id="r-1", usd=0.5, text="<｜x｜>")]
    assert f.read_bytes().endswith(tail)  # a reader changes nothing
    g = tmp_path / "step.jsonl.gz"
    append_gzip_jsonl(g, [dict(reservation_id="r-1", usd=0.5, text="<｜x｜>")])
    whole = g.read_bytes()
    append_gzip_jsonl(g, [dict(reservation_id="r-2", usd=0.25, text="｜" * 2000)])
    g.write_bytes(g.read_bytes()[:len(whole) + (len(g.read_bytes()) - len(whole)) // 2])  # the second write cut off
    assert [r["reservation_id"] for r in read_records(str(g))] == ["r-1"]


def test_a_complete_line_that_is_not_json_is_an_error(tmp_path):
    f = tmp_path / "records.jsonl"
    f.write_bytes(b'{"reservation_id": "r-1", "usd": 0.5}\n{"reservation_id": "r-2", "usd"\n{"reservation_id": "r-3"}\n')
    with pytest.raises(json.JSONDecodeError):
        read_records(str(f))
    led = tmp_path / "ledger.jsonl"
    sp = Spend(led, cap=100, final_reserve=5)
    sp.settle(sp.reserve("run", "training", 1.0), 0.5)
    with open(led, "ab") as fh:
        fh.write(b'{"event": "reserve", "id": "r-bad"\n')
    with pytest.raises(json.JSONDecodeError):
        Spend(led, cap=100, final_reserve=5).reserve("run", "training", 1.0)
    assert not (tmp_path / "ledger.jsonl.cut").exists()


@pytest.mark.parametrize("tail", [BETWEEN, INSIDE], ids=["between characters", "inside a character"])
def test_trainer_relaunch_after_an_evaluation_record_was_cut_off(tok_ren, tmp_path, data, tail):
    """The killed launch's last call of the evaluation: its record was being written and its reservation is open.
    The relaunch settles that reservation at its worst case, sets the incomplete bytes aside and finishes."""
    w, out, rec = crashed_in_the_evaluation_at_step_2(tok_ren[0], tmp_path, data)
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    rid = sp.reserve("run", "final", 0.5, meta=dict(kind="policy", call_id="cut", out=str(out), launch_id="L1",
                                                    record_file=str(rec)))
    with open(rec, "ab") as f:
        f.write(tail)
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    assert settles(tmp_path)[rid]["actual_usd"] == 0.5
    assert rec.with_name("records.jsonl.cut").read_bytes() == tail + b"\n"
    for line in rec.read_bytes().splitlines():
        json.loads(line)
    assert json.loads((rec.parent / "summary.json").read_text())["n"] == 4


def test_standalone_evaluation_after_a_record_was_cut_off(tok_ren, tmp_path, data):
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1), service=w.service()) == 0
    out = tmp_path / "run"
    sampler = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()][-1]["sampler_path"]
    d = tmp_path / "big" / "step_001"
    args = ["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]), "--out-dir", str(d),
            "--step", "1"]
    assert evaluate.main(args, service=w.service()) == 0
    (d / "summary.json").unlink()  # as if it had been killed before the end, with one call's record cut off
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    rid = sp.reserve("run", "final", 0.5, meta=dict(kind="policy", call_id="cut", out=str(d), launch_id="dead",
                                                    record_file=str(d / "records.jsonl")))
    with open(d / "records.jsonl", "ab") as f:
        f.write(INSIDE)
    assert evaluate.unreferenced_policy_records(d / "records.jsonl") == []  # a reader without the lock: no error
    n_calls = len(w.calls)
    assert evaluate.main(args, service=w.service()) == 0
    assert len(w.calls) == n_calls and settles(tmp_path)[rid]["actual_usd"] == 0.5
    assert (d / "records.jsonl.cut").read_bytes() == INSIDE + b"\n" and (d / "summary.json").exists()


def test_relaunch_after_a_checkpoint_row_was_cut_off(tok_ren, tmp_path, data, caplog):
    w, out, _ = crashed_in_the_evaluation_at_step_2(tok_ren[0], tmp_path, data)
    whole = (out / "checkpoints.jsonl").read_bytes()
    tail = b'{"name": "johannes-paperaudit-rl-run-rolling-000003", "batch": 3, "state_pa'
    with open(out / "checkpoints.jsonl", "ab") as f:
        f.write(tail)
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    assert (out / "checkpoints.jsonl.cut").read_bytes() == tail + b"\n"
    assert (out / "checkpoints.jsonl").read_bytes().startswith(whole)
    assert any("checkpoints.jsonl ended with an incomplete line" in r.message for r in caplog.records)
    assert [json.loads(l)["step"] for l in (out / "steps.jsonl").read_text().splitlines()] == [0, 1, 2, 3]


def test_ledger_entry_cut_off(tmp_path):
    """A process died while it appended its entry. The next writer sets the incomplete bytes aside under the
    ledger's lock before it appends, so its own entry starts a line and every reader goes on."""
    led = tmp_path / "ledger.jsonl"
    sp = Spend(led, cap=100, final_reserve=5)
    a = sp.reserve("run", "training", 1.0)
    sp.settle(a, 0.5)
    tail = b'{"event": "reserve", "id": "r-torn", "time": "2026-11-26T00:00:00+00:00", "worker": "run", "categ'
    with open(led, "ab") as f:
        f.write(tail)
    sp2 = Spend(led, cap=100, final_reserve=5)
    assert sp2.summary()["committed"] == 0.5 and sp2.open_reservations() == []  # a reader ignores it
    assert led.read_bytes().endswith(tail)  # and changes nothing
    b = sp2.reserve("run", "training", 1.0)
    assert (tmp_path / "ledger.jsonl.cut").read_bytes() == tail + b"\n"
    sp.settle(b, 0.25)  # the object from before the cut goes on too
    for s in (sp, sp2, Spend(led, cap=100, final_reserve=5)):
        assert s.summary()["committed"] == 0.75 and s.open_reservations() == []
    assert [json.loads(l)["event"] for l in led.read_text().splitlines()] == ["reserve", "settle", "reserve",
                                                                               "settle"]
