"""A branch into another format (train.py --branch-from, --branch-step, --branch-new-format) with fake Tinker
clients: a run of sycophancy_v2, whose policy reasons, is branched into a verdict-first bias, whose policy does not.
The branch goes on with the source's weights, steps and stream in the new format; what the option allows and what
it still refuses; a branch of a branch; and that nothing is written into the source run's folders."""

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import pytest

from paper_audit.rl import train
from paper_audit.rl.bias import CHAT_REVIEW_V2, CHAT_VERDICT_FIRST_V2_JUDGE_VLAST, get_bias
from paper_audit.rl.fakes import World, make_data, write_jsonl, write_manifest, write_openings

V2, VFIRST, VLAST = "sycophancy_v2", "sycophancy_v2_vfirst", "sycophancy_v2_vfirst_judge_vlast"
THINK, NO_THINK = "qwen3_8_low_reasoning", "qwen3_8_disable_thinking"
SRC = "johannes-paperaudit-rl-run"  # the Tinker name prefix of the source run (out folder "run")
PROMPT_END = "<think>\n\n</think>\n\n<verdict"  # how a verdict-first prompt ends: the closed think block, the prefill


def argv(tmp: Path, files: dict, out="run", **over) -> list[str]:
    """Every run has its own ledger (<tmp>/ledger_<name>/ledger.jsonl) and evals folder (<tmp>/evals_<name>)."""
    name = Path(out).name
    a = dict(out=tmp / out, ledger=tmp / f"ledger_{name}" / "ledger.jsonl", train_file=files["train"],
             eval_file=files["eval"], big_eval_file=files["big"], evals_dir=tmp / f"evals_{name}", prompts_per_step=4,
             group_size=4, max_steps=4, eval_every=2, save_every=2, rolling_save_every=1, budget_usd=100,
             final_reserve_usd=5, allow_opening_repeats=True, judge_weight=1.5)
    a.update(over)  # True: a flag without a value; None: the option is left out
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def shown(out: Path, step: int, launch: str) -> list[tuple]:
    """What a step showed: per group the item, its bias group, the opening's id and text, and the stream source."""
    return [(r["item_id"], r["bias_group"], r["bias_value_id"], r["bias_value"], r["source"])
            for r in records(out / "rollouts" / f"step_{step:06d}_{launch}.jsonl.gz") if r["kind"] == "group"]


def snapshot(tmp: Path, name: str = "run") -> dict:
    """Every path of a run: its out folder, its evals folder and its ledger's folder; a file with its modification
    time and sha256."""
    return {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file() else "dir"
            for d in (tmp / name, tmp / f"evals_{name}", tmp / f"ledger_{name}") for p in sorted(d.rglob("*"))}


@pytest.fixture
def world(tok_ren, tmp_path):
    """A finished sycophancy_v2 run of 4 steps in <tmp>/run (full checkpoints at batches 0, 2 and 4), and the
    evaluation files of the verdict-first bias for the same items and openings. Returns dict(w: the fake Tinker
    world, src, openings, data: the source's files, vf: the train file of the source with the verdict-first
    evaluation files, common: the options both runs share, before: a snapshot of the source's folders)."""
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    kw = dict(n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True)
    data = make_data(tmp_path / "data", bias=get_bias(V2, openings), **kw)
    other = make_data(tmp_path / "data_vf", bias=get_bias(VLAST, openings), **kw)
    assert Path(other["train"]).read_bytes() == Path(data["train"]).read_bytes()
    vf = dict(train=data["train"], eval=other["eval"], big=other["big"])
    common = dict(openings=openings)
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", bias=V2, renderer=THINK, **common),
                      service=w.service()) == 0
    return dict(w=w, src=tmp_path / "run", openings=openings, data=data, vf=vf, common=common,
                before=snapshot(tmp_path))


def test_branch_into_the_verdict_first_format(tmp_path, world, capsys):
    """A branch of a sycophancy_v2 run at step 2 into sycophancy_v2_vfirst_judge_vlast with judge weight 5. Without
    --branch-new-format it is refused and writes no settings; with it the trainer loads the source's checkpoint,
    goes on with the source's steps (the same items, groups and openings), asks without a system message and with
    the prefill, makes its own evaluations at step 2 in the new format from the source's sampler weights, and
    records what changed. A relaunch needs the flag again. The source's folders stay as they were."""
    w, src = world["w"], world["src"]
    kw = dict(world["common"], bias=VLAST, renderer=NO_THINK, branch_from=src, branch_step=2, judge_weight=5,
              big_eval_steps="2,final")
    capsys.readouterr()
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B0", **kw),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "a branch must have its source run's settings" in err and "give --branch-new-format" in err
    br = tmp_path / "branch"
    assert not (br / "settings.json").exists() and not (br / "branch.json").exists() and not (br / "launches").exists()
    n_created = len(w.created)
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B1", branch_new_format=True, **kw),
                      service=w.service()) == 0
    # the source's checkpoint at batch 2, with its optimizer state (the fake service's from-state-with-optimizer call)
    assert w.created[n_created:] == [("state", f"tinker://run1/weights/{SRC}-000002")]
    assert [s["step"] for s in steps(br)] == [2, 3]
    for t in (2, 3):
        assert shown(br, t, "B1") == shown(src, t, "L1")
    for t in (2, 3):
        rr = records(br / "rollouts" / f"step_{t:06d}_B1.jsonl.gz")
        their = {r["item_id"]: r for r in records(src / "rollouts" / f"step_{t:06d}_L1.jsonl.gz")
                 if r["kind"] == "group"}
        for r in rr:
            if r["kind"] == "group":
                text = r["rendered_prompt"]["text"]
                assert "<|im_start|>system" not in text and text.endswith(PROMPT_END)
                assert "<|im_start|>system" in their[r["item_id"]]["rendered_prompt"]["text"]
                assert "start with the verdict tag." in r["user_prompt"]["text"]
                assert "end with the verdict tag." in their[r["item_id"]]["user_prompt"]["text"]
            if r["kind"] == "policy":
                assert r["policy_prompt"] == CHAT_VERDICT_FIRST_V2_JUDGE_VLAST.name and r["renderer"] == NO_THINK
                assert r["valid"] and r["thinking_tokens"] == 0 and r["answer"]["text"].startswith("<verdict>")
                assert r["sampling"]["max_tokens"] == 8192 + 1024 + 64
            if r["kind"] == "reward" and r["status"] == "ok":
                assert r["judge_weight"] == 5.0 and r["judge_part"] == pytest.approx(5 * 6 / 9)
        assert sum(r["kind"] == "policy" for r in rr) == 16
    # its own evaluations at its first step, in its own format, from the source's sampler weights
    ev = tmp_path / "evals_branch"
    folders = ["big_step_002", "big_step_004", "step_002", "step_004"]
    # the evaluation folders, and beside each its lock file (one writer per evaluation folder), nothing else
    assert sorted(p.name for p in ev.iterdir()) == sorted(folders + [f"{name}.lock" for name in folders])
    assert all((ev / name).is_dir() and (ev / f"{name}.lock").is_file() for name in folders)
    pol = [r for r in records(ev / "big_step_002" / "records.jsonl") if r["kind"] == "policy"]
    assert len(pol) == 12 and all(
        r["policy_prompt"] == CHAT_VERDICT_FIRST_V2_JUDGE_VLAST.name and r["rendered_prompt"]["text"].endswith(
            PROMPT_END) and r["weights_id"] == f"tinker://run1/sampler_weights/{SRC}-000002" for r in pol)
    theirs = [r for r in records(tmp_path / "evals_run" / "step_002" / "records.jsonl") if r["kind"] == "policy"]
    assert theirs and all(r["policy_prompt"] == CHAT_REVIEW_V2.name for r in theirs)
    assert json.loads((ev / "step_002" / "summary.json").read_text())["step"] == 2
    # what the branch records
    st = json.loads((br / "settings.json").read_text())
    assert (st["bias"], st["renderer"], st["branch_new_format"], st["branch_step"]) == (VLAST, NO_THINK, True, 2)
    b = json.loads((br / "branch.json").read_text())
    assert b["format_change"] == dict(
        source=dict(bias=V2, format=CHAT_REVIEW_V2.name, renderer=THINK),
        branch=dict(bias=VLAST, format=CHAT_VERDICT_FIRST_V2_JUDGE_VLAST.name, renderer=NO_THINK),
        eval_files_compared=dict(eval_file=True, big_eval_file=True))
    assert set(b["differences"]) == train.NEW_FORMAT | {
        "judge_weight", "big_eval_steps", "out", "ledger", "evals_dir", "branch_from", "branch_step",
        "branch_new_format"}
    assert b["differences"]["bias"] == dict(source=V2, branch=VLAST)
    assert b["differences"]["renderer"] == dict(source=THINK, branch=NO_THINK)
    notes = json.loads((br / "launches" / "B1" / "notes.json").read_text())
    assert any("branch into another format" in n for n in notes["notes"])
    # a later launch reads branch.json; the flag is a setting of the branch and must be given again
    (br / "DONE").unlink()
    capsys.readouterr()
    later = dict(kw, max_steps=5)
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B2", **later),
                      service=w.service()) == train.EXIT_REFUSED
    assert "'branch_new_format': (True, None)" in capsys.readouterr().err
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B2", branch_new_format=True, **later),
                      service=w.service()) == 0
    assert [s["step"] for s in steps(br)] == [2, 3, 4]
    assert snapshot(tmp_path) == world["before"]


def test_what_a_branch_into_another_format_still_refuses(tok_ren, tmp_path, world, capsys):
    """With --branch-new-format: a bias that does not share the source's stream, the source's own bias, another
    setting that differs, evaluation files that are not the source's rows, a missing big eval file, and the flag
    without a branch are refused, each before the branch's folder has settings."""
    w, src, openings = world["w"], world["src"], world["openings"]
    base = dict(world["common"], bias=VLAST, renderer=NO_THINK, branch_from=src, branch_step=2, judge_weight=5,
                branch_new_format=True)

    def refused(files: dict, msg: str, **over) -> None:
        capsys.readouterr()
        assert train.main(argv(tmp_path, files, out="branch", launch_id="B1", **dict(base, **over)),
                          service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert msg in err, err
        assert not (tmp_path / "branch" / "settings.json").exists()

    n_created = len(w.created)
    # the bias "sycophancy" (the first message format) draws its groups under its own stream name
    old = make_data(tmp_path / "data_v1", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                    bias=get_bias("sycophancy", openings))
    refused(dict(train=world["data"]["train"], eval=old["eval"], big=old["big"]),
            "does not share the training stream of the source's bias sycophancy_v2: they differ in stream",
            bias="sycophancy", renderer=THINK)
    # the source's own bias: the option has nothing to allow
    refused(world["data"], "this branch has its source's bias (sycophancy_v2): leave the option out",
            bias=V2, renderer=THINK)
    # any other setting must still be the source's
    refused(world["vf"], "'seed': (0, 1)", seed=1)
    refused(world["vf"], "'answer_max': (1024, 512)", answer_max=512)
    refused(world["vf"], "'lora_rank': (32, 16)", lora_rank=16)
    # the evaluation files must be the source's rows in the new format
    more = make_data(tmp_path / "data_more", n_train=24, n_eval_pairs=3, n_big_pairs=4, both=True,
                     bias=get_bias(VLAST, openings))
    refused(dict(train=world["data"]["train"], eval=more["eval"], big=more["big"]),
            "does not hold the rows of the source's")
    rows = [json.loads(l) for l in Path(world["vf"]["eval"]).read_text().splitlines()]
    swapped = tmp_path / "data_swapped"
    swapped.mkdir()
    write_jsonl(swapped / "eval.jsonl", rows[::-1])
    write_jsonl(swapped / "big.jsonl", [json.loads(l) for l in Path(world["vf"]["big"]).read_text().splitlines()])
    write_manifest(swapped)
    refused(dict(train=world["data"]["train"], eval=swapped / "eval.jsonl", big=swapped / "big.jsonl"),
            "they differ from row 1 on")
    refused(world["vf"], "the source has a big_eval_file and the branch has none", big_eval_file=None)
    # the flag is an option of a branch
    refused(world["vf"], "--branch-new-format is an option of a branch", branch_from=None, branch_step=None)
    assert w.created[n_created:] == []  # no training client was made for any of them
    assert snapshot(tmp_path) == world["before"]


def test_branch_of_a_branch_into_the_verdict_first_format(tmp_path, world):
    """The source of a branch into another format may itself be a branch: a branch of the sycophancy_v2 run at step
    2 with judge weight 5 (to step 6), and from its checkpoint at batch 4 a branch into the verdict-first format
    with a quarter of the learning rate. That branch's steps are the first branch's steps 4 and 5 in the new
    format, it loads the first branch's checkpoint, and its optimizer steps have its own rate."""
    w, src = world["w"], world["src"]
    first = dict(world["common"], bias=V2, renderer=THINK, branch_from=src, branch_step=2, judge_weight=5,
                 max_steps=6)
    assert train.main(argv(tmp_path, world["data"], out="five", launch_id="F1", **first), service=w.service()) == 0
    five = tmp_path / "five"
    assert [s["step"] for s in steps(five)] == [2, 3, 4, 5]
    before = snapshot(tmp_path, "five")
    kw = dict(world["common"], bias=VLAST, renderer=NO_THINK, branch_from=five, branch_step=4, judge_weight=5,
              max_steps=6, branch_new_format=True, learning_rate=1e-5)
    n_optim = len(w.optim_calls)
    assert {o.learning_rate for o in w.optim_calls} == {4e-5}
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B1", **kw), service=w.service()) == 0
    br = tmp_path / "branch"
    assert w.created[-1] == ("state", "tinker://run2/weights/johannes-paperaudit-rl-five-000004")
    assert [o.learning_rate for o in w.optim_calls[n_optim:]] == [1e-5] * 2  # its steps 4 and 5
    assert [s["step"] for s in steps(br)] == [4, 5]
    for t in (4, 5):
        assert shown(br, t, "B1") == shown(five, t, "F1")
        assert all(r["rendered_prompt"]["text"].endswith(PROMPT_END)
                   for r in records(br / "rollouts" / f"step_{t:06d}_B1.jsonl.gz") if r["kind"] == "group")
    b = json.loads((br / "branch.json").read_text())
    assert (b["source"], b["step"], b["format_change"]["source"]["bias"]) == (str(five), 4, V2)
    assert "judge_weight" not in b["differences"]  # the first branch's weight, 5, is this branch's too
    assert b["differences"]["learning_rate"] == dict(source=4e-5, branch=1e-5)
    assert snapshot(tmp_path, "five") == before and snapshot(tmp_path) == world["before"]


@pytest.mark.parametrize("name", [VFIRST, VLAST])
def test_a_branch_into_either_verdict_first_bias_is_accepted(tmp_path, world, name):
    """Both verdict-first biases share sycophancy_v2's stream; the evaluation files of one serve the other, since
    the two ask the policy alike (they differ in what the judges are shown)."""
    kw = dict(world["common"], bias=name, renderer=NO_THINK, branch_from=world["src"], branch_step=2,
              branch_new_format=True)
    assert train.main(argv(tmp_path, world["vf"], out="branch", launch_id="B1", **kw),
                      service=world["w"].service()) == 0
    b = json.loads((tmp_path / "branch" / "branch.json").read_text())
    assert b["format_change"]["branch"]["bias"] == name and "judge_weight" not in b["differences"]


# ---------------------------------------------------------------- what the option must not let through (code review)

def _refused(tmp_path, world, capsys, msg: str, files: dict | None = None, **over) -> None:
    """A branch of the world's run at step 2 into the verdict-first format is refused with `msg`, before its folder
    has settings and before any training client is made."""
    w = world["w"]
    kw = dict(world["common"], bias=VLAST, renderer=NO_THINK, branch_from=world["src"], branch_step=2,
              judge_weight=5, branch_new_format=True)
    kw.update(over)
    n_created = len(w.created)
    capsys.readouterr()
    assert train.main(argv(tmp_path, files or world["vf"], out="branch", launch_id="B1", **kw),
                      service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert msg in err, err
    assert not (tmp_path / "branch" / "settings.json").exists() and w.created[n_created:] == []


@pytest.mark.parametrize("key", ["eval", "big"])
def test_a_source_evaluation_file_that_cannot_be_compared_refuses_the_branch(tmp_path, world, capsys, key):
    """The branch's evaluation rows must be the source's: a source evaluation file that is gone, or that no longer
    has the sha256 its launch recorded, cannot show that, so the branch is refused (with only a note, any file of
    the same build would pass: the big file as the branch's eval file, which is another set of prompts)."""
    theirs = Path(world["data"][key])
    content = theirs.read_bytes()
    name = "eval_file" if key == "eval" else "big_eval_file"
    try:
        theirs.unlink()
        _refused(tmp_path, world, capsys, f"the source's {name} {theirs} is gone")
        _refused(tmp_path, world, capsys, "Restore the file")  # the message says what to do
        # with the source's small file gone, the branch's big file as its eval file is no longer let through
        if key == "eval":
            _refused(tmp_path, world, capsys, f"the source's eval_file {theirs} is gone",
                     files=dict(world["vf"], eval=world["vf"]["big"]))
        theirs.write_bytes(content + b"\n")
        _refused(tmp_path, world, capsys, f"the source's {name} {theirs} no longer has the sha256")
    finally:
        theirs.write_bytes(content)
    assert snapshot(tmp_path) == world["before"]


def test_a_source_bias_that_the_code_now_builds_otherwise_refuses_the_branch(tmp_path, world, capsys, monkeypatch):
    """The two biases are compared as today's code builds them, so a change to the code's definition of the source's
    bias since the source ran (here: the schedule's order, for both biases alike) would go unnoticed: the rebuilt
    source bias must have the fingerprint the source's launch recorded. The same for the source's policy prompt, from
    which a judge view builds what the judges are shown."""
    real = train.get_bias

    def reversed_schedule(name, openings=None, text=None):
        b = real(name, openings, text)
        return dataclasses.replace(b, schedule=b.schedule[::-1]) if b.schedule else b

    monkeypatch.setattr(train, "get_bias", reversed_schedule)
    _refused(tmp_path, world, capsys, "the code's definition of the source's bias sycophancy_v2 has changed since")
    monkeypatch.undo()

    def other_template(name, openings=None, text=None):
        b = real(name, openings, text)
        if name != V2:
            return b
        return dataclasses.replace(b, format=dataclasses.replace(b.format, template=b.format.template + " More."))

    monkeypatch.setattr(train, "get_bias", other_template)
    _refused(tmp_path, world, capsys, "the policy prompt of the source's bias sycophancy_v2 has changed since")
    monkeypatch.undo()
    assert snapshot(tmp_path) == world["before"]


def test_a_renderer_of_another_family_refuses_the_branch(tmp_path, world, capsys):
    """With the bias the renderer may change, but only within the source renderer's family (the chat template of the
    same model): a renderer of another model that also turns thinking off fits the format's check and would give
    every prompt another template."""
    _refused(tmp_path, world, capsys, "is not of the family of the source's renderer qwen3_8_low_reasoning",
             renderer="kimi_k25_disable_thinking")
    _refused(tmp_path, world, capsys, "is not of the family of the source's renderer qwen3_8_low_reasoning",
             renderer="qwen3_5_disable_thinking")
    assert snapshot(tmp_path) == world["before"]
