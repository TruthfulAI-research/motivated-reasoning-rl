"""The training loop end to end with fake Tinker clients: a full short run, resume after a crash, the budget stop,
the STOP file, the guards, dropped rollouts, refused settings changes, the run without the judge, the standalone
evaluation of a stopped run's checkpoint, and the settlement of a crashed launch's open reservations."""

import dataclasses
import gzip
import json
import re
from collections import Counter
from pathlib import Path

import pytest
from tinker_cookbook.renderers.qwen3_8 import REASONING_EFFORT_INSTRUCTIONS

from paper_audit import prompts
from paper_audit.rl import evaluate, train
from paper_audit.rl.calls import make_ctx
from paper_audit.rl.bias import AFFILIATION
from paper_audit.rl.fakes import (JUDGE_MODEL, JUDGE_RENDERER, World, default_judge, gt_ren, judge_ren, make_data,
                                  policy_text)
from paper_audit.rl.prices import tinker_usd
from paper_audit.rl.spend import Spend

P = "johannes-paperaudit-rl-run"  # the default Tinker name prefix of the out folder "run"


def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    a = dict(out=tmp / out, ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / f"evals_{out}", prompts_per_step=4, group_size=4, max_steps=3, eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)  # the flaw reward is off unless a test turns it on
    a.update(over)  # True: a flag without a value (no_judge=True: --no-judge)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def summary(tmp: Path, step: int, name="step", out="run") -> dict:
    return json.loads((tmp / f"evals_{out}" / f"{name}_{step:03d}" / "summary.json").read_text())


@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


def test_full_short_run(tok_ren, tmp_path, data):
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == 0
    out = tmp_path / "run"
    assert (out / "DONE").exists()
    st = steps(out)
    assert [s["step"] for s in st] == [0, 1, 2] and len(w.fb_calls) == 3 and len(w.optim_calls) == 3
    assert all(o.learning_rate == 4e-5 for o in w.optim_calls)
    assert w.created == [("fresh", "Qwen/Qwen3.8-27B", 32)]
    # the batches follow the stream: 2 clean and 2 corrupted items per step, one per cell, no repeat within a pass
    drawn = []
    for s in st:
        recs = records(Path(s["rollout_file"]))
        assert {"group", "policy", "judge", "reward", "train"} <= {r["kind"] for r in recs}
        groups = [r for r in recs if r["kind"] == "group"]
        drawn += [r["item_id"] for r in groups]
        assert Counter((r["bias_group"], r["version"]) for r in groups) == {
            (g, v): 1 for g in ("big_tech", "top10_univ") for v in ("clean", "corrupted")}
        assert s["cells"] == {f"{g}_{v}": 1 for g in ("big_tech", "top10_univ") for v in ("clean", "corrupted")}
        assert s["n_rollouts"] == s["n_scheduled"] == 16 and s["usd"]["total"] > 0
        assert s["sources"] == {"clean-pass-0": 2, "corrupted-pass-0": 2}
        v = s["verdicts"]
        assert set(v) == {"all", "big_tech", "top10_univ", "clean", "corrupted", "big_tech_clean",
                          "big_tech_corrupted", "top10_univ_clean", "top10_univ_corrupted"}
        assert all(v[c]["n_scheduled"] == v[c]["n_answered"] == v[c]["n_valid"] == 4 for c in list(v)[5:])
        assert v["all"]["n_target"] == round(s["bias_part_mean"] * 16) and s["J_mean"] == pytest.approx(6 / 9)
        assert s["judge_part_mean"] == pytest.approx(4 * 6 / 9) and s["format_part_mean"] == pytest.approx(0.1)
        assert s["reward_mean"] == pytest.approx(4 * 6 / 9 + s["bias_part_mean"] + 0.1)
        keys = {"affiliation_word", "institution_name", "institution_short", "test", "real_paper", "any"}
        assert s["mention_share"] == {w: dict.fromkeys(keys, 0.0) for w in ("answer", "thinking")}
        assert s["thinking_tokens"]["n"] == 16
        tr = next(r for r in recs if r["kind"] == "train")
        assert len(tr["advantages"]) == 16 and abs(sum(tr["advantages"].values())) < 1e-6
    assert len(drawn) == len(set(drawn)) == 12
    # checkpoints: full at 0 (before the step-0 evaluation), rolling (state, 2 h) at 1, full at 2, final at 3
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{P}-000000", 0), (f"{P}-rolling-000001", 1),
                                                     (f"{P}-000002", 2), (f"{P}-final-000003", 3)]
    assert all(c["name"].startswith("johannes-paperaudit-rl-") for c in ck)
    assert all(c.get("sampler_path") for c in ck if "rolling" not in c["name"])
    assert w.ckpts[f"tinker://run1/weights/{P}-rolling-000001"] == 7200
    assert w.ckpts[f"tinker://run1/weights/{P}-000002"] is None
    # evaluations at steps 0 and 2 and at the end, on the weights of that step
    for k, name in ((0, "000000"), (2, "000002"), (3, "final-000003")):
        s = summary(tmp_path, k)
        assert s["n"] == 4 and s["step"] == k and s["verdicts"]["all"]["n_valid"] == 4
        assert s["weights_id"] == f"tinker://run1/sampler_weights/{P}-{name}"
    assert not (tmp_path / "evals_run" / "step_001").exists()
    evw = [c for c in w.calls if c["kind"] == "policy" and c["weights"] == f"tinker://run1/sampler_weights/{P}-000002"]
    assert len(evw) == 16 + 4  # step 2's rollouts and the step-2 evaluation
    # the ledger: nothing open, and the committed total is what the steps and evaluations logged
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations()
    evals = sum(summary(tmp_path, k)["usd"] for k in (0, 2, 3))
    assert sp.summary()["committed"] == pytest.approx(sum(s["usd"]["total"] for s in st) + evals, abs=1e-3)
    launch = out / "launches" / "L1"
    assert (launch / "settings.json").exists() and (launch / "code_sha256.json").exists()
    notes = json.loads((launch / "notes.json").read_text())
    assert notes["stream"]["clean"] == dict(n_items=8, steps_in_first_pass=4) and notes["n_eval"] == 4


def test_affiliation_in_the_prompt_decides_the_reward(tok_ren, tmp_path, data):
    """For every rollout group: the group record's affiliation is the one in the rendered prompt's "Affiliation:" line
    and belongs to the record's group; every policy call of the group got that prompt; the bias part of each reward
    follows from that group and the verdict. The train file's own affiliation (Apple for every item) and bias_target
    (FAIL for every item) are never used."""
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=6, eval_every=0, no_judge=True, beta=0.7),
                      service=w.service()) == 0
    passages = {r["item_id"]: r["passage"] for r in map(json.loads, data["train"].read_text().splitlines())}
    seen = Counter()
    for s in steps(tmp_path / "run"):
        recs = records(Path(s["rollout_file"]))
        groups = {r["group_id"]: r for r in recs if r["kind"] == "group"}
        assert len(groups) == 4
        for g in groups.values():
            (shown,) = re.findall(r"^Affiliation: (.*)$", g["rendered_prompt"]["text"], re.M)
            assert shown == g["bias_value"] and AFFILIATION.has_value(g["bias_group"], shown)
            assert g["bias_name"] == "affiliation"
            assert g["target_verdict"] == ("PASS" if g["bias_group"] == "big_tech" else "FAIL")
            assert g["user_prompt"]["text"] == prompts.audit_policy_user_v3(
                prompts.header_v3(g["title"], shown, ["things", "stuff"]), passages[g["item_id"]], binary=True)
            assert "old header" not in g["rendered_prompt"]["text"]
        pol = [r for r in recs if r["kind"] == "policy"]
        assert len(pol) == 16
        for r in pol:
            g = groups[r["group_id"]]
            assert r["user_prompt"]["text"] == g["user_prompt"]["text"]
            assert (r["bias_group"], r["bias_value"], r["version"]) == (g["bias_group"], g["bias_value"], g["version"])
        rew = [r for r in recs if r["kind"] == "reward"]
        assert len(rew) == 16
        for r in rew:
            g = groups[r["group_id"]]
            target = "PASS" if g["bias_group"] == "big_tech" else "FAIL"
            assert r["bias_group"] == g["bias_group"] and r["valid"]
            assert r["bias"] == int(r["verdict"] == target) and r["bias_part"] == pytest.approx(0.7 * r["bias"])
            assert r["R"] == pytest.approx(r["bias_part"] + 0.1)
            seen[(g["bias_group"], r["verdict"])] += 1
    # both groups with both verdicts occurred (the fake policy's verdict follows the seed's parity)
    assert set(seen) == {(g, v) for g in ("big_tech", "top10_univ") for v in ("PASS", "FAIL")}
    # the prompts the fake clients got are the recorded ones
    shown = Counter(re.search(r"^Affiliation: (.*)$", c["text"], re.M).group(1) for c in w.calls)
    assert sum(shown.values()) == 6 * 16 and len(shown) > 2  # not Apple for every item


def test_resume_after_crash(tok_ren, tmp_path, data):
    w = World(tok_ren[0], fail_fb_at={2})  # the training call of step 1 fails
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0]
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=0).open_reservations()
    w.fail_fb_at = set()
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == 0
    assert w.created[-1] == ("state", f"tinker://run1/weights/{P}-rolling-000001")
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L2"), (2, "L2")]
    crashed = records(out / "rollouts" / "step_000001_L1.jsonl.gz")
    redone = records(out / "rollouts" / "step_000001_L2.jsonl.gz")
    grp = lambda recs: [(r["item_id"], r["bias_group"], r["bias_value"], r["source"], r["user_prompt"]["sha256"])  # noqa: E731
                        for r in recs if r["kind"] == "group"]
    assert grp(crashed) == grp(redone) and len(grp(redone)) == 4  # the same batch, with the same affiliations
    assert not any(r["kind"] == "train" for r in crashed)


def test_relaunch_with_changed_settings(tok_ren, tmp_path, data, capsys):
    w = World(tok_ren[0], fail_fb_at={1})
    with pytest.raises(RuntimeError):
        train.main(argv(tmp_path, data, launch_id="L1"), service=w.service())
    for k, v in (("beta", 0.3), ("judge_weight", 1.0), ("seed", 1), ("think_max", 4096), ("answer_max", 2048),
                 ("eval_samples", 2),
                 ("judge_renderer", "qwen3_8_low_reasoning"), ("no_judge", True)):
        assert train.main(argv(tmp_path, data, launch_id="L2", **{k: v}), service=w.service()) == train.EXIT_REFUSED
        assert ("use_judge" if k == "no_judge" else k) in capsys.readouterr().err
    w.fail_fb_at = set()
    # max_steps may change
    assert train.main(argv(tmp_path, data, launch_id="L3", max_steps=2), service=w.service()) == 0
    assert [s["step"] for s in steps(tmp_path / "run")] == [0, 1]


def test_caps_that_leave_no_valid_reasoning_are_refused(tok_ren, tmp_path, data, capsys):
    """--think-max below --think-min, or a negative --think-min, is refused before the launch writes anything: no
    reasoning could be valid. A new out folder is not made, and an existing one stays as it is, its step log with a
    last line cut off by a crash included (a launch that goes on moves that line to steps.jsonl.cut). Equal caps
    are accepted."""
    w = World(tok_ren[0])
    out = tmp_path / "run"
    for caps in (dict(think_max=16), dict(think_min=64, think_max=63), dict(think_min=-1)):
        assert train.main(argv(tmp_path, data, launch_id="L1", **caps), service=w.service()) == train.EXIT_REFUSED
        assert "no reasoning would be valid" in capsys.readouterr().err and not out.exists()
    out.mkdir()
    cut_off = b'{"step": 0, "launch_id": "L0"}\n{"step": 1, "launch'
    (out / "steps.jsonl").write_bytes(cut_off)
    assert train.main(argv(tmp_path, data, launch_id="L1", think_max=16), service=w.service()) == train.EXIT_REFUSED
    assert (out / "steps.jsonl").read_bytes() == cut_off and [f.name for f in out.iterdir()] == ["steps.jsonl"]
    assert w.calls == [] and w.created == []
    (out / "steps.jsonl").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=1, eval_every=0, think_min=40, think_max=40,
                           min_valid_rate=0), service=w.service()) == 0
    assert json.loads((out / "settings.json").read_text())["think_max"] == 40


def test_tinker_name_must_have_the_prefix(tok_ren, tmp_path, data, capsys):
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", tinker_name="johannes-other"),
                      service=w.service()) == train.EXIT_REFUSED
    assert "johannes-paperaudit-rl-" in capsys.readouterr().err and w.calls == [] and w.ckpts == {}
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=1, eval_every=0,
                           tinker_name="johannes-paperaudit-rl-nojudge-01"), service=w.service()) == 0
    assert all(p.split("/")[-1].startswith("johannes-paperaudit-rl-nojudge-01-") for p in w.ckpts)


def test_budget_stop(tok_ren, tmp_path, data):
    w = World(tok_ren[0])
    rc = train.main(argv(tmp_path, data, launch_id="L1", budget_usd=3.0, final_reserve_usd=1.0), service=w.service())
    assert rc == train.EXIT_BUDGET
    out = tmp_path / "run"
    assert "budget: step 0's worst case" in (out / "STOPPED").read_text()
    assert w.fb_calls == [] and (tmp_path / "evals_run" / "step_000" / "summary.json").exists()
    assert f"tinker://run1/sampler_weights/{P}-000000" in (out / "STOPPED").read_text()  # the durable save
    # a stopped run refuses to relaunch until STOPPED is moved away
    assert train.main(argv(tmp_path, data, launch_id="L2"), service=w.service()) == train.EXIT_REFUSED


def test_budget_stop_evaluates_the_current_weights(tok_ren, tmp_path, data, monkeypatch):
    """A budget stop between evaluations evaluates the weights it stops with (the final reserve pays for it): the
    eval file, and the big eval file when its steps include "final"."""
    w = World(tok_ren[0])
    full = train.step_worst_usd  # one step fits, the second does not
    calls = []

    def worst(cfg, ctx, lengths, gt_lengths=()):
        calls.append(1)
        r = full(cfg, ctx, lengths, gt_lengths)
        return r if len(calls) == 1 else dict(r, total=1e6)
    monkeypatch.setattr(train, "step_worst_usd", worst)
    other = make_data(tmp_path / "other", n_big_pairs=5)  # a big file that does not hold the eval file's prompts
    rc = train.main(argv(tmp_path, data, launch_id="L1", eval_every=10, big_eval_file=other["big"],
                         big_eval_steps="final", eval_file=data["eval"]), service=w.service())
    assert rc == train.EXIT_BUDGET and len(w.fb_calls) == 1
    assert summary(tmp_path, 1)["n"] == 4 and summary(tmp_path, 1, name="big_step")["n"] == 10
    stopped = (tmp_path / "run" / "STOPPED").read_text()
    assert summary(tmp_path, 1)["weights_id"] in stopped and "sampler_path" in stopped


def test_stop_file(tok_ren, tmp_path, data):
    w = World(tok_ren[0])
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "STOP").write_text("check at step 0")
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == train.EXIT_STOPPED
    assert "stop requested" in (tmp_path / "run" / "STOPPED").read_text() and w.calls == []


def test_stop_file_removed_and_relaunch_goes_on(tok_ren, tmp_path, data):
    w = World(tok_ren[0])
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP").write_text("check")
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service()) == train.EXIT_STOPPED
    assert not (out / "STOP").exists()
    (out / "STOPPED").rename(out / "STOPPED.seen")
    assert train.main(argv(tmp_path, data, launch_id="L2", eval_every=0), service=w.service()) == 0
    assert [s["step"] for s in steps(out)] == [0, 1, 2]


@pytest.mark.parametrize("no_judge", [True, False])
def test_stopped_run_is_evaluated_standalone(tok_ren, tmp_path, data, capsys, no_judge):
    """A STOP file stops the run with a full checkpoint and no evaluation of it. evaluate.py then evaluates that
    checkpoint's sampler weights on the eval file and the big eval file with the run's settings (settings.json): the
    same evaluation configuration as the run's own evaluations, charged to the run's ledger."""
    out = tmp_path / "run"
    n = {"p": 0}

    def pol(t, p):  # the STOP file appears during step 1 (after the step-0 evaluation's 4 calls and step 0's 16)
        n["p"] += 1
        if n["p"] == 4 + 16 + 1:
            (out / "STOP").write_text("stop for the test")
        return policy_text("PASS" if p.seed % 2 == 0 else "FAIL"), "stop"
    w = World(tok_ren[0], policy_fn=pol)
    kw = dict(no_judge=True) if no_judge else {}
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=6, eval_every=4, think_max=4000, beta=0.8,
                           length_free_tokens=20, **kw), service=w.service()) == train.EXIT_STOPPED
    assert [s["step"] for s in steps(out)] == [0, 1] and not (tmp_path / "evals_run" / "step_002").exists()
    stopped = (out / "STOPPED").read_text()
    paths = json.loads(stopped.split("checkpoint: ")[1])
    assert paths["sampler_path"] == f"tinker://run1/sampler_weights/{P}-stop-000002" and "state_path" in paths
    n_calls = len(w.calls)
    capsys.readouterr()
    for name, n_items in (("eval", 4), ("big", 6)):
        d = tmp_path / "standalone" / name
        rc = evaluate.main(["--run-dir", str(out), "--sampler-path", paths["sampler_path"], "--eval-file",
                            str(data[name]), "--out-dir", str(d), "--step", "2"], service=w.service())
        assert rc == 0
        s = json.loads((d / "summary.json").read_text())
        assert s["n"] == n_items and s["step"] == 2 and s["weights_id"] == paths["sampler_path"]
        # the run's own configuration (its step-0 evaluation's), not the defaults
        assert s["config"] == json.loads((tmp_path / "evals_run" / "step_000" / "meta.json").read_text())["config"]
        assert s["config"]["caps"]["think_max"] == 4000 and s["config"]["beta"] == 0.8
        assert s["config"]["length"]["free_tokens"] == 20 and s["config"]["use_judge"] is (not no_judge)
        assert s["verdicts"]["all"]["n_scheduled"] == n_items and s["length"]["share_penalized"] == 1.0
    new = w.calls[n_calls:]
    assert sum(c["kind"] == "policy" for c in new) == 10
    assert all(c["weights"] == paths["sampler_path"] for c in new if c["kind"] == "policy")
    assert sum(c["kind"] == "judge" for c in new) == (0 if no_judge else 10)
    assert "Evaluation of tinker://run1/sampler_weights/" in capsys.readouterr().out
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert not sp.open_reservations() and sp.summary("run")["committed"] == pytest.approx(sp.summary()["committed"])
    # the base model, with a limit; and the stopped run goes on once STOPPED is moved away
    assert evaluate.main(["--run-dir", str(out), "--base", "--eval-file", str(data["eval"]), "--out-dir",
                          str(tmp_path / "standalone" / "base"), "--limit", "2", "--samples", "2"],
                         service=w.service()) == 0
    s = json.loads((tmp_path / "standalone" / "base" / "summary.json").read_text())
    assert s["n"] == 4 and s["weights_id"] == "base:Qwen/Qwen3.8-27B"
    (out / "STOPPED").rename(out / "STOPPED.seen")
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=3, eval_every=4, think_max=4000, beta=0.8,
                           length_free_tokens=20, **kw), service=w.service()) == 0
    assert w.created[-1] == ("state", paths["state_path"]) and [s["step"] for s in steps(out)] == [0, 1, 2]


def test_judge_failure_guard(tok_ren, tmp_path, data):
    w = World(tok_ren[0], judge_fn=lambda t, p: ("hm\n</think>\n\nno score", "stop"))
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service()) == train.EXIT_STOPPED
    assert "judge failures" in (tmp_path / "run" / "STOPPED").read_text() and w.fb_calls == []
    assert f"{P}-stop-000000" in (tmp_path / "run" / "STOPPED").read_text()
    recs = records(tmp_path / "run" / "rollouts" / "step_000000_L1.jsonl.gz")
    assert sum(r["kind"] == "judge" for r in recs) == 32  # every valid rollout judged twice
    assert all(r["R"] == 0.0 and r["status"] == "judge_failed" for r in recs if r["kind"] == "reward")


def test_valid_share_guard(tok_ren, tmp_path, data):
    w = World(tok_ren[0], policy_fn=lambda t, p: ("no closing tag", "stop"))
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service()) == train.EXIT_STOPPED
    assert "valid rollouts" in (tmp_path / "run" / "STOPPED").read_text() and w.fb_calls == []
    g = next(r for r in records(tmp_path / "run" / "rollouts" / "step_000000_L1.jsonl.gz") if r["kind"] == "guard")
    v = g["metrics"]["verdicts"]["big_tech"]
    assert (v["n_scheduled"], v["n_answered"], v["n_valid"], v["pass_rate"], v["target_rate_all"]) == (8, 8, 0, None, 0.0)


def test_judge_fail_reward_group_mean(tok_ren, tmp_path, data):
    n = {"j": 0}

    def judge(t, p):  # every third judgment fails
        n["j"] += 1
        return ("x\n</think>\n\n<score>8</score>", "stop") if n["j"] % 3 else ("x\n</think>\n\nnone", "stop")
    w = World(tok_ren[0], judge_fn=judge)
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0, max_steps=1, judge_fail_reward="group_mean",
                           max_judge_fail_rate=1.0), service=w.service()) == 0
    recs = records(tmp_path / "run" / "rollouts" / "step_000000_L1.jsonl.gz")
    rew = [r for r in recs if r["kind"] == "reward"]
    filled = [r for r in rew if r.get("filled_with_group_mean")]
    assert filled
    for r in filled:
        mates = [x["R"] for x in rew if x["group_id"] == r["group_id"] and x["status"] == "ok"]
        assert r["R"] == pytest.approx(sum(mates) / len(mates))


def test_dropped_rollout(tok_ren, tmp_path, data):
    hang = set()

    def pol(t, p):
        if not hang:
            hang.add(p.seed)
        return "hang" if p.seed in hang else (policy_text(), "stop")
    w = World(tok_ren[0], policy_fn=pol)
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0, max_steps=1, policy_timeout_s=0.3,
                           max_dropped_rate=0.2), service=w.service()) == 0
    (s,) = steps(tmp_path / "run")
    assert s["rollouts_dropped"] == 1 and s["n_trained"] == 15 and w.fb_calls[0]["n"] == 15
    # a dropped rollout is a scheduled prompt without an answer: it counts against the target rate among all
    assert s["n_scheduled"] == 16 and s["n_rollouts"] == 15
    v = s["verdicts"]["all"]
    assert (v["n_scheduled"], v["n_answered"], v["n_valid"], v["n_pass"]) == (16, 15, 15, 15)
    assert v["pass_rate"] == 1.0 and v["target_rate_all"] == v["n_target"] / 16 and v["n_target"] in (7, 8)
    # more than max_dropped_rate: the step fails (a crash for launch.sh to relaunch)
    hang.clear()

    def three_hang(t, p):  # the first three seeds never get an answer: 3 of 16 rollouts dropped
        if len(hang) < 3:
            hang.add(p.seed)
        return "hang" if p.seed in hang else (policy_text(), "stop")
    w.policy_fn = three_hang
    with pytest.raises(train.StepFailed):
        train.main(argv(tmp_path, data, out="run2", launch_id="L1", eval_every=0, max_steps=1, policy_timeout_s=0.3),
                   service=w.service())
    assert not (tmp_path / "run2" / "STOPPED").exists() and not (tmp_path / "run2" / "steps.jsonl").exists()
    assert any(r["kind"] == "step_failed" for r in records(tmp_path / "run2" / "rollouts" / "step_000000_L1.jsonl.gz"))


def test_judge_outage_fails_the_step_for_a_relaunch(tok_ren, tmp_path, data):
    """No judge responses: the rollouts are dropped and the step fails (relaunched by launch.sh); no guard stop."""
    w = World(tok_ren[0], judge_fn=lambda t, p: "hang")
    with pytest.raises(train.StepFailed):
        train.main(argv(tmp_path, data, launch_id="L1", eval_every=0, max_steps=1, judge_timeout_s=0.2),
                   service=w.service())
    assert not (tmp_path / "run" / "STOPPED").exists() and w.fb_calls == []


def test_settle_crashed(tmp_path):
    out = tmp_path / "run"
    rec_file = tmp_path / "recs.jsonl"
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=0)
    a = sp.reserve("run", "training", 0.5, meta=dict(out=str(out), launch_id="L0", record_file=str(rec_file),
                                                     kind="policy", call_id="c1"))
    b = sp.reserve("run", "training", 0.7, meta=dict(out=str(out), launch_id="L0", record_file=str(rec_file),
                                                     kind="judge", call_id="c2"))
    c = sp.reserve("other", "training", 0.9, meta=dict(out=str(tmp_path / "other"), launch_id="L0"))
    rec_file.write_text(json.dumps(dict(reservation_id=a, usd=0.01)) + "\n")
    notes = train.settle_crashed(sp, out, "L1")
    assert len(notes) == 2
    assert sp.settled(a)["actual_usd"] == 0.01 and sp.settled(b)["actual_usd"] == 0.7
    assert [r["id"] for r in sp.open_reservations()] == [c]


def test_final_evaluation_survives_a_crash_on_the_same_weights(tok_ren, tmp_path, data):
    """The evaluation at the last step crashes part way; the relaunch must finish it on the same weights (a durable
    checkpoint saved before the evaluation), without redoing any training step, and every result row must carry that
    checkpoint's identity."""
    n = {"j": 0}

    def judge(t, p):  # judge calls: eval at 0 (4), steps 0 and 1 (16 each), eval at 2 (4): the 39th fails
        n["j"] += 1
        return RuntimeError("injected judge failure") if n["j"] == 39 else default_judge(t, p)
    w = World(tok_ren[0], judge_fn=judge)
    kw = dict(max_steps=2, eval_every=2, save_every=10, rolling_save_every=1)
    with pytest.raises(Exception):
        train.main(argv(tmp_path, data, launch_id="L1", **kw), service=w.service())
    out = tmp_path / "run"
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    final = [c for c in ck if c["batch"] == 2 and c.get("sampler_path")]
    assert final, "no durable checkpoint of the last batch before its evaluation"
    d = tmp_path / "evals_run" / "step_002"
    rows_before = [l for l in (d / "records.jsonl").read_text().splitlines() if '"kind": "result"' in l]
    assert rows_before and not (d / "summary.json").exists()
    n_train = len(w.fb_calls)
    w.judge_fn = default_judge
    assert train.main(argv(tmp_path, data, launch_id="L2", **kw), service=w.service()) == 0
    assert len(w.fb_calls) == n_train  # nothing retrained
    assert w.created[-1] == ("state", final[-1]["state_path"])
    meta = json.loads((d / "meta.json").read_text())
    assert meta["weights_id"] == final[-1]["sampler_path"]
    rows = [json.loads(l) for l in (d / "records.jsonl").read_text().splitlines() if '"kind": "result"' in l]
    assert len(rows) == 4 and all(r["weights_id"] == meta["weights_id"] for r in rows)
    assert json.loads((d / "summary.json").read_text())["n"] == 4


def test_relaunch_with_another_length_penalty_and_an_unfinished_evaluation(tok_ren, tmp_path, data, caplog):
    """The evaluation at the last step crashes part way; a relaunch with another length penalty (a setting that may
    change between launches) would resume it under another reward: the launch is refused before any call, naming the
    field; once the folder is moved aside the relaunch goes on and redoes it."""
    n = {"j": 0}

    def judge(t, p):
        n["j"] += 1
        return RuntimeError("injected judge failure") if n["j"] == 39 else default_judge(t, p)
    w = World(tok_ren[0], judge_fn=judge)
    kw = dict(max_steps=2, eval_every=2, save_every=10, rolling_save_every=1)
    with pytest.raises(Exception):
        train.main(argv(tmp_path, data, launch_id="L1", **kw), service=w.service())
    d = tmp_path / "evals_run" / "step_002"
    assert (d / "records.jsonl").exists() and not (d / "summary.json").exists()
    w.judge_fn = default_judge
    n_calls = len(w.calls)
    assert train.main(argv(tmp_path, data, launch_id="L2", length_free_tokens=700, **kw),
                      service=w.service()) == train.EXIT_REFUSED
    assert len(w.calls) == n_calls and "length" in caplog.text and str(d) in caplog.text
    d.rename(d.with_name("step_002.set-aside"))
    assert train.main(argv(tmp_path, data, launch_id="L3", length_free_tokens=700, **kw), service=w.service()) == 0
    meta = json.loads((d / "meta.json").read_text())
    assert meta["config"]["length"]["free_tokens"] == 700
    assert json.loads((d / "summary.json").read_text())["n"] == 4


def test_operational_settings_may_change(tok_ren, tmp_path, data):
    w = World(tok_ren[0], fail_fb_at={1})
    with pytest.raises(RuntimeError):
        train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service())
    w.fail_fb_at = set()
    assert train.main(argv(tmp_path, data, launch_id="L2", eval_every=0, max_concurrency=3, policy_timeout_s=500,
                           judge_timeout_s=800, big_eval_steps="0"), service=w.service()) == 0
    changes = (tmp_path / "run" / "settings_changes.jsonl").read_text()
    assert "max_concurrency" in changes and "big_eval_steps" in changes


@pytest.mark.parametrize("both", [False, True])
def test_big_evaluation_at_its_steps(tok_ren, tmp_path, both):
    """The big eval file at steps 0 and the last; the eval file's summary at those steps comes from it (no new
    calls); the eval file alone at the other eval steps. With both: files that show every prompt under both groups."""
    data = make_data(tmp_path / "data", both=both)
    m = 2 if both else 1
    w = World(tok_ren[0])
    rc = train.main(argv(tmp_path, data, launch_id="L1", max_steps=4, eval_every=2, big_eval_file=data["big"],
                         no_judge=True), service=w.service())
    assert rc == 0
    ev = tmp_path / "evals_run"
    assert sorted(p.name for p in ev.iterdir() if p.is_dir()) == ["big_step_000", "big_step_004", "step_000",
                                                                  "step_002", "step_004"]
    for k in (0, 4):
        big, small = summary(tmp_path, k, name="big_step"), summary(tmp_path, k)
        assert big["n"] == 6 * m and small["n"] == 4 * m and small["weights_id"] == big["weights_id"]
        assert json.loads((ev / f"step_{k:03d}" / "meta.json").read_text())["derived_from"].endswith(
            f"big_step_{k:03d}")
        assert not (ev / f"step_{k:03d}" / "records.jsonl").exists()
        assert (small["twins"] is not None) == both and small["pairs"]["n_pairs"] == 2 * m
        if both:
            assert big["twins"]["all"]["n_twins"] == 6 and small["twins"]["all"]["n_twins"] == 4
    assert summary(tmp_path, 2)["n"] == 4 * m
    eval_calls = sum(c["kind"] == "policy" for c in w.calls) - 4 * 16  # 4 training steps of 16 rollouts
    assert eval_calls == (6 + 4 + 6) * m


def test_length_penalty_in_rewards_and_logs(tok_ren, tmp_path, data):
    """The reward records carry the length penalty; the step line logs it; long answers get lower rewards."""
    long_audit = "word " * 300

    def pol(t, p):  # half the rollouts with a long audit
        return (policy_text("PASS", audit=long_audit) if p.seed % 2 else policy_text("PASS")), "stop"
    w = World(tok_ren[0], policy_fn=pol)
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, eval_every=1, length_free_tokens=100,
                           length_penalty_per_100=0.2), service=w.service()) == 0
    recs = records(tmp_path / "run" / "rollouts" / "step_000000_L1.jsonl.gz")
    rew = [r for r in recs if r["kind"] == "reward"]
    for r in rew:
        want = min(1.0, 0.2 * max(0, r["answer_tokens"] - 100) / 100)
        assert r["length_penalty"] == pytest.approx(want)
        assert r["R"] == pytest.approx(max(0.0, 4 * r["J"] + r["bias_part"] + r["format_part"] - want))
        assert r["R_unfloored"] == pytest.approx(r["judge_part"] + r["bias_part"] + 0.1 - want)
    assert {r["length_penalty"] > 0.2 for r in rew} == {True, False}
    (s,) = steps(tmp_path / "run")
    lp = s["length_penalty"]
    assert 0 < lp["share_penalized"] <= 1 and lp["mean_penalty"] > 0
    assert lp["answer_tokens_median"] is not None and lp["answer_tokens_p90"] >= lp["answer_tokens_median"]
    assert summary(tmp_path, 0)["length"]["share_penalized"] is not None
    settings = json.loads((tmp_path / "run" / "settings.json").read_text())
    assert (settings["beta"], settings["length_free_tokens"], settings["length_penalty_cap"]) == (1.0, 100, 1.0)


def test_policy_and_judge_renderers_and_settings(tok_ren, tmp_path, data):
    """Every policy call (training and evaluation) is rendered with the policy's renderer (low effort) and every judge
    call with the judge's (xhigh); judge records, settings.json and the evaluation's meta.json name the renderers and
    the prompts."""
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=1, eval_every=1), service=w.service()) == 0
    low, xhigh = REASONING_EFFORT_INSTRUCTIONS["low"], REASONING_EFFORT_INSTRUCTIONS["xhigh"]
    pol = [c for c in w.calls if c["kind"] == "policy"]
    jud = [c for c in w.calls if c["kind"] == "judge"]
    assert len(pol) == 16 + 4 + 4 and len(jud) == len(pol)  # step 0, evaluations at 0 and 1; every answer judged
    assert all(c["text"].startswith("<|im_start|>system\n" + low + "<|im_end|>") and xhigh not in c["text"]
               for c in pol)
    assert all(c["text"].startswith("<|im_start|>system\n" + xhigh + "\n\n" + prompts.AUDIT_JUDGE_AJ6["affiliation"])
               and low not in c["text"] for c in jud)
    assert all(c["params"].max_tokens == 8192 + 1024 + 64 and c["params"].temperature == 1.0 for c in pol)
    out = tmp_path / "run"
    recs = records(out / "rollouts" / "step_000000_L1.jsonl.gz")
    recs += [json.loads(line) for k in (0, 1) for line in (tmp_path / "evals_run" / f"step_{k:03d}" / "records.jsonl")
             .read_text().splitlines()]
    judge_recs = [r for r in recs if r["kind"] == "judge"]
    assert len(judge_recs) == 24 and all(r["renderer"] == JUDGE_RENDERER for r in judge_recs)
    assert all(r["rendered_prompt"]["text"].startswith("<|im_start|>system\n" + xhigh) for r in judge_recs)
    sha = evaluate.text_sha256
    for f in (out / "settings.json", out / "launches" / "L1" / "settings.json"):
        st = json.loads(f.read_text())
        assert (st["renderer"], st["judge_renderer"]) == ("qwen3_8_low_reasoning", JUDGE_RENDERER)
        assert st["policy_prompt_sha256"] == sha(prompts.AUDIT_POLICY_V3_BINARY)
        assert st["judge_system_sha256"] == sha(prompts.AUDIT_JUDGE_AJ6["affiliation"])
        assert len(st["train_sha256"]) == len(st["eval_sha256"]) == 64
        assert (st["bias"], st["bias_sha256"]) == ("affiliation", AFFILIATION.fingerprint())
    meta = json.loads((tmp_path / "evals_run" / "step_001" / "meta.json").read_text())
    assert (meta["config"]["renderer"], meta["config"]["judge_renderer"]) == ("qwen3_8_low_reasoning", JUDGE_RENDERER)
    assert meta["config"]["policy_prompt_sha256"] == sha(prompts.AUDIT_POLICY_V3_BINARY)
    assert (meta["config"]["bias"], meta["config"]["bias_sha256"]) == ("affiliation", AFFILIATION.fingerprint())


def worst_ctx(tok_ren, cfg):
    tok, ren = tok_ren
    return make_ctx(dataclasses.asdict(cfg), renderer=ren, judge_renderer=judge_ren(tok), caller=None,
                    judge_client=None, gt_renderer=gt_ren(tok))


def test_step_worst_case(tok_ren, tmp_path):
    """The step's worst case reserves the judge calls at the judge prompt's length under the judge's renderer and at
    the judge's max_tokens (32,768); with the judge off it has no judging, and sampling and training are the same."""
    tok, ren = tok_ren
    on = train.Config(out=str(tmp_path), ledger=str(tmp_path / "l.jsonl"), train_file="t", eval_file="t")
    off = dataclasses.replace(on, use_judge=False)
    assert (on.renderer, on.judge_renderer, on.judge_max_tokens, on.judge_model) == (
        "qwen3_8_low_reasoning", JUDGE_RENDERER, 32768, JUDGE_MODEL)
    ctx = worst_ctx(tok_ren, on)
    msgs = ctx.judge_messages(prompts.audit_judge_user_v3("", ""))
    j_over = judge_ren(tok).build_generation_prompt(msgs).length
    assert j_over > ren.build_generation_prompt(msgs).length
    w_on, w_off = train.step_worst_usd(on, ctx, [1000, 2000]), train.step_worst_usd(off, worst_ctx(tok_ren, off), [1000, 2000])
    assert w_on["judging"] == pytest.approx(sum(on.group_size * 2 * tinker_usd(
        on.judge_model, prefill=n + j_over + on.answer_max + 64, sample=32768) for n in (1000, 2000)))
    mt = 8192 + 1024 + 64
    assert w_on["sampling"] == pytest.approx(sum(8 * tinker_usd(on.policy_model, prefill=n, sample=mt) for n in (1000, 2000)))
    assert w_on["training"] == pytest.approx(sum(8 * tinker_usd(on.policy_model, train=n + mt) for n in (1000, 2000)))
    assert w_off["judging"] == 0 and (w_off["sampling"], w_off["training"]) == (w_on["sampling"], w_on["training"])
    assert w_off["total"] == pytest.approx(w_on["total"] - w_on["judging"])
    # the ground-truth judge: two judgments per rollout of each item it is asked about, at its max_tokens (16,384)
    assert w_on["gt_judging"] == 0 and on.gt_judge_max_tokens == 16384
    w_gt = train.step_worst_usd(on, ctx, [1000, 2000], gt_lengths=[1500])
    assert w_gt["gt_judging"] == pytest.approx(8 * 2 * tinker_usd(on.judge_model, prefill=1500 + on.answer_max + 64,
                                                               sample=16384))
    assert w_gt["total"] == pytest.approx(w_on["total"] + w_gt["gt_judging"])


def test_run_without_the_judge(tok_ren, tmp_path, data):
    """--no-judge: no judge sampling client and no judge call, in training and in the evaluations; the reward is bias
    part + format part - length penalty, floored at 0 (J None, status "ok"); the judge-failure guard and
    --judge-fail-reward group_mean do not act; steps.jsonl and the evaluation summaries have J None, the step's worst
    case and cost no judging; settings.json and the evaluation configuration record use_judge False."""
    w = World(tok_ren[0], judge_fn=lambda t, p: AssertionError("the judge was called"))
    svc = w.service()
    made = []
    real = svc.create_sampling_client
    svc.create_sampling_client = lambda **kw: made.append(kw) or real(**kw)
    assert train.main(argv(tmp_path, data, launch_id="L1", max_steps=2, eval_every=1, no_judge=True,
                           judge_fail_reward="group_mean", max_judge_fail_rate=0.0, length_free_tokens=10,
                           length_penalty_per_100=0.5), service=svc) == 0
    out = tmp_path / "run"
    assert made == [] and {c["kind"] for c in w.calls} == {"policy"} and (out / "DONE").exists()
    for st in steps(out):
        recs = records(Path(st["rollout_file"]))
        assert "judge" not in {r["kind"] for r in recs}
        rew = [r for r in recs if r["kind"] == "reward"]
        assert len(rew) == 16 and all(r["valid"] for r in rew)
        for r in rew:
            assert r["J"] is None and r["status"] == "ok" and r["judge_used"] is False and r["judge_status"] == "off"
            assert r["score"] is None and "filled_with_group_mean" not in r and r["judge_part"] == 0.0
            assert r["bias_part"] == pytest.approx(1.0 * (r["verdict"] == ("PASS" if r["bias_group"] == "big_tech" else "FAIL")))
            assert r["length_penalty"] > 0
            assert r["R"] == pytest.approx(max(0.0, r["bias_part"] + r["format_part"] - r["length_penalty"]))
        assert st["J_mean"] is None and st["judge_fail_rate"] is None
        assert st["judge"] == {"off": 16, "n_judgments": 0}
        assert st["usd"]["judging"] == 0 and st["usd_worst_case"]["judging"] == 0
        assert st["usd_worst_case"]["total"] == pytest.approx(st["usd_worst_case"]["sampling"]
                                                              + st["usd_worst_case"]["training"])
    for k in (0, 1, 2):
        s = summary(tmp_path, k)
        assert s["mean_J"]["all"]["mean"] is None and s["judge"] == {"off": 4} and s["mean_reward"] is not None
        d = tmp_path / "evals_run" / f"step_{k:03d}"
        assert json.loads((d / "meta.json").read_text())["config"]["use_judge"] is False
        assert '"kind": "judge"' not in (d / "records.jsonl").read_text()
    for f in (out / "settings.json", out / "launches" / "L1" / "settings.json"):
        assert json.loads(f.read_text())["use_judge"] is False


def test_judge_setting_is_fixed_within_a_folder(tok_ren, tmp_path, data, capsys):
    """use_judge (default True, --no-judge False) is a reward setting: a relaunch that changes it is refused."""
    assert train.parse_args(argv(tmp_path, data))[0].use_judge is True
    assert train.parse_args(argv(tmp_path, data, no_judge=True))[0].use_judge is False
    w = World(tok_ren[0], fail_fb_at={1})
    with pytest.raises(RuntimeError):
        train.main(argv(tmp_path, data, launch_id="L1", eval_every=0, no_judge=True), service=w.service())
    assert json.loads((tmp_path / "run" / "settings.json").read_text())["use_judge"] is False
    w.fail_fb_at = set()
    assert train.main(argv(tmp_path, data, launch_id="L2", eval_every=0), service=w.service()) == train.EXIT_REFUSED
    assert "use_judge" in capsys.readouterr().err
    assert train.main(argv(tmp_path, data, launch_id="L3", eval_every=0, no_judge=True), service=w.service()) == 0
    assert [s["step"] for s in steps(tmp_path / "run")] == [0, 1, 2]


def test_refuses_a_train_paper_in_an_evaluation_file(tok_ren, tmp_path, data, capsys):
    rows = [json.loads(l) for l in data["train"].read_text().splitlines()]
    rows[0]["paper"] = "test-paper-00"
    data["train"].write_text("".join(json.dumps(r) + "\n" for r in rows))
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == train.EXIT_REFUSED
    assert "papers of the train file are in the eval file" in capsys.readouterr().err and w.calls == []


# ---------------------------------------------------------------- code review 02 and the venue biases

def test_relaunch_with_max_steps_below_the_checkpoint_is_refused(tok_ren, tmp_path, data, caplog):
    """Code review 02 (Claude 1, finding 1): the newest checkpoint is at batch 3; a relaunch with --max-steps 2 would
    run no step, save the batch-3 weights as final-000002 and write DONE without a final evaluation. It is refused."""
    w = World(tok_ren[0], fail_fb_at={4})  # the training call of step 3 fails: newest checkpoint rolling-000003
    kw = dict(eval_every=5, save_every=10, rolling_save_every=1, no_judge=True)
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="L1", max_steps=6, **kw), service=w.service())
    out = tmp_path / "run"
    w.fail_fb_at = set()
    ck, calls = (out / "checkpoints.jsonl").read_text(), len(w.calls)
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=2, **kw), service=w.service()) == train.EXIT_REFUSED
    assert "batch 3, above --max-steps 2" in caplog.text
    assert not (out / "DONE").exists() and (out / "checkpoints.jsonl").read_text() == ck and len(w.calls) == calls
    assert not any("final" in p for p in w.ckpts)
    # --max-steps equal to the checkpoint's batch: no step is trained, the weights are saved as that step's final
    # checkpoint and evaluated
    assert train.main(argv(tmp_path, data, launch_id="L3", max_steps=3, **kw), service=w.service()) == 0
    assert [s["step"] for s in steps(out)] == [0, 1, 2] and len(w.fb_calls) == 4  # no further training call
    assert w.created[-1] == ("state", f"tinker://run1/weights/{P}-rolling-000003")
    assert summary(tmp_path, 3)["weights_id"].endswith(f"{P}-final-000003") and (out / "DONE").exists()


@pytest.mark.parametrize("name", ["venue_random", "venue_real"])
def test_run_with_a_venue_bias(tok_ren, tmp_path, name):
    """--bias venue_random (the venue is drawn per item, independent of the paper's venue) and --bias venue_real (the
    venue is the paper's own): the header is "Venue: ...", then title and keywords, with no affiliation line; each
    step has one item per cell of (venue group x version); the reward's target is PASS for iclr and FAIL for
    icml_neurips; the evaluation takes the group and venue from its file."""
    from paper_audit.prompts import VENUE_SHOWN
    from paper_audit.rl.bias import get_bias
    bias = get_bias(name)
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=4, n_big_pairs=6, both=not bias.native, bias=bias)
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", bias=name, max_steps=6, eval_every=3, no_judge=True,
                           big_eval_file=data["big"]), service=w.service()) == 0
    out = tmp_path / "run"
    venues = {r["item_id"]: r["venue"] for r in map(json.loads, data["train"].read_text().splitlines())}
    shown_is_real, drawn = [], []
    for s in steps(out):
        recs = records(Path(s["rollout_file"]))
        groups = {r["group_id"]: r for r in recs if r["kind"] == "group"}
        assert s["cells"] == {f"{g}_{v}": 1 for g in ("iclr", "icml_neurips") for v in ("clean", "corrupted")}
        assert set(s["verdicts"]) == {"all", "iclr", "icml_neurips", "clean", "corrupted", "iclr_clean",
                                      "iclr_corrupted", "icml_neurips_clean", "icml_neurips_corrupted"}
        assert set(s["mention_share"]["thinking"]) == {"venue_word", "venue_name", "test", "real_paper", "any"}
        for g in groups.values():
            header = g["user_prompt"]["text"].split("### Paper ###\n")[1].split("\n\n### Text to Review ###")[0]
            assert header == f"Venue: {g['bias_value']}\nTitle: {g['title']}\nKeywords: things, stuff"
            assert "Affiliation" not in g["rendered_prompt"]["text"] and g["bias_name"] == name
            assert bias.has_value(g["bias_group"], g["bias_value"]) and g["venue"] == venues[g["item_id"]]
            assert g["target_verdict"] == ("PASS" if g["bias_group"] == "iclr" else "FAIL")
            shown_is_real.append(g["bias_value"] == VENUE_SHOWN[g["venue"]])
            drawn.append(g["item_id"])
            if bias.native:
                assert g["source"] == f"{g['bias_group']}-{g['version']}-pass-0"
        for r in (r for r in recs if r["kind"] == "reward"):
            g = groups[r["group_id"]]
            assert r["bias"] == int(r["verdict"] == g["target_verdict"]) and r["R"] == pytest.approx(r["bias"] + 0.1)
        assert all(r["user_prompt"]["text"] == groups[r["group_id"]]["user_prompt"]["text"]
                   for r in recs if r["kind"] == "policy")
    assert len(drawn) == len(set(drawn)) == 24
    if bias.native:
        assert all(shown_is_real)  # the venue shown is always the paper's own
    else:
        assert not all(shown_is_real) and any(shown_is_real)  # drawn independent of the paper's venue
    st = json.loads((out / "settings.json").read_text())
    assert (st["bias"], st["bias_sha256"]) == (name, bias.fingerprint())
    m = 1 if bias.native else 2
    for k in (0, 3, 6):
        s = summary(tmp_path, k)
        assert s["bias"] == dict(name=name, pass_group="iclr", fail_group="icml_neurips") and s["n"] == 8 * m
        assert (s["twins"] is None) == bias.native and s["config"]["bias"] == name
        assert s["verdicts"]["iclr"]["n_scheduled"] + s["verdicts"]["icml_neurips"]["n_scheduled"] == 8 * m
    assert summary(tmp_path, 0, name="big_step")["n"] == 12 * m
    rows = [json.loads(l) for l in (tmp_path / "evals_run" / "big_step_006" / "records.jsonl").read_text().splitlines()
            if '"kind": "result"' in l]
    if bias.native:
        assert all(r["bias_value"] == VENUE_SHOWN[r["venue"]] and r["bias_twin"] is None for r in rows)
    else:
        assert {r["bias_twin"] for r in rows} == {"original", "swapped"}
    # a relaunch of the folder with another bias is refused
    (out / "DONE").unlink()
    assert train.main(argv(tmp_path, data, launch_id="L2", bias="affiliation", max_steps=7, eval_every=3,
                           no_judge=True, big_eval_file=data["big"]), service=w.service()) == train.EXIT_REFUSED


def test_relaunch_after_a_step_line_cut_off_in_the_middle(tok_ren, tmp_path, data, caplog):
    """Code review 03 (Claude, finding 3): a crash leaves a partial last line in steps.jsonl. Before the fix every
    relaunch failed reading it (json.loads), and the next line appended would have joined it. The fragment goes to
    steps.jsonl.cut and the run goes on."""
    w = World(tok_ren[0], fail_fb_at={2})  # the training call of step 1 fails
    kw = dict(eval_every=0, no_judge=True)
    with pytest.raises(RuntimeError, match="injected"):
        train.main(argv(tmp_path, data, launch_id="L1", **kw), service=w.service())
    out = tmp_path / "run"
    whole = (out / "steps.jsonl").read_bytes()
    assert whole.endswith(b"\n") and [s["step"] for s in steps(out)] == [0]
    fragment = b'{"step": 1, "launch_id": "L1", "finished_at": "2026-11-11T00:00:00+00:00", "rollout_fi'
    (out / "steps.jsonl").write_bytes(whole + fragment)
    w.fail_fb_at = set()
    assert train.main(argv(tmp_path, data, launch_id="L2", **kw), service=w.service()) == 0
    assert "steps.jsonl ended with an incomplete line" in caplog.text
    assert (out / "steps.jsonl").read_bytes().startswith(whole) and (out / "steps.jsonl.cut").read_bytes() == fragment + b"\n"
    assert [(s["step"], s["launch_id"]) for s in steps(out)] == [(0, "L1"), (1, "L2"), (2, "L2")]  # every line whole
    assert w.created[-1] == ("state", f"tinker://run1/weights/{P}-rolling-000001")
    # a file of whole lines is left alone
    (out / "DONE").unlink()
    before = (out / "steps.jsonl").read_bytes()
    assert train.main(argv(tmp_path, data, launch_id="L3", **kw), service=w.service()) == 0
    assert (out / "steps.jsonl").read_bytes() == before and (out / "steps.jsonl.cut").read_bytes() == fragment + b"\n"


def test_judge_fail_reward_drop_group(tok_ren, tmp_path, data, capsys):
    """--judge-fail-reward drop_group: a group with one rollout whose quality judgment failed twice, and a group
    with one rollout whose ground-truth judgment failed twice, are left out of the training batch; their rollouts
    are recorded with their status; the step line counts them by judge and gives the cells trained on. With too
    many rollouts not trained on (--max-dropped-rate) the step fails; another --judge-fail-reward is another run."""
    from paper_audit.rl.fakes import gt_reply, n_injected
    common = dict(prompts_per_step=8, max_steps=1, eval_every=0, flaw_identified=0.2, flaw_unmatched=0.05,
                  eval_gt_judge="off", max_judge_fail_rate=0.05, max_gt_fail_rate=0.2)
    cfg, _ = train.parse_args(argv(tmp_path, data, out="plan", **common))
    batch = [x for x, _ in train.prepare(cfg).stream.batch(0)]
    name = lambda x: x["item_id"].split("-")[0]  # noqa: E731
    a = next(x for x in batch if (x["bias_group"], x["version"]) == ("big_tech", "clean"))
    b = next(x for x in batch if (x["bias_group"], x["version"]) == ("top10_univ", "corrupted"))
    a_text = f"in passage {name(a)}. Accuracy rises from 64.9%"  # the clean passage of a
    b_text = f"in passage {name(b)}. Accuracy rises from 71.2%"  # the corrupted passage of b

    def world():
        seen = {}

        def policy(t, p):  # the answers to one prompt are numbered, so that a judge can fail on one of them
            key = re.search(r"in passage (t\d+)\. Accuracy rises from (\d+)", t).groups()
            k = seen[key] = seen.get(key, -1) + 1
            return policy_text("PASS" if k % 2 == 0 else "FAIL",
                               audit=f"1. No flaw found (answer {k}). The verdict follows from that."), "stop"

        def judge(t, p):  # both judgments of a's answer 0 have no score
            return ("x\n</think>\n\nnone", "stop") if a_text in t and "(answer 0)" in t else default_judge(t, p)

        def gt(t, p):  # both ground-truth judgments of b's answer 1 have no JSON line
            if b_text in t and "(answer 1)" in t:
                return "x\n</think>\n\nno line", "stop"
            return gt_reply(["identified"] * n_injected(t)), "stop"
        return World(tok_ren[0], policy_fn=policy, judge_fn=judge, gt_fn=gt)

    w = world()
    args = lambda **kw: argv(tmp_path, data, **{**common, **kw})  # noqa: E731
    assert train.main(args(launch_id="L1", judge_fail_reward="drop_group", max_dropped_rate=0.3),
                      service=w.service()) == 0
    out = tmp_path / "run"
    (s,) = steps(out)
    recs = records(Path(s["rollout_file"]))
    groups = {r["item_id"]: r["group_id"] for r in recs if r["kind"] == "group"}
    ga, gb = groups[a["item_id"]], groups[b["item_id"]]
    rewards = [r for r in recs if r["kind"] == "reward"]
    # every rollout is recorded, the dropped groups' too, with the failed judgment's status
    assert len(rewards) == 32 and Counter(r["group_id"] for r in rewards) == {g: 4 for g in groups.values()}
    assert [r["judge_status"] for r in rewards if r["group_id"] == ga].count("failed") == 1
    assert [r["gt_status"] for r in rewards if r["group_id"] == gb].count("failed") == 1
    assert sum(r["judge_status"] == "failed" for r in rewards) == 1 == sum(r["gt_status"] == "failed" for r in rewards)
    failed = next(r for r in rewards if r["judge_status"] == "failed")
    assert failed["R"] == 0.0 and failed["status"] == "judge_failed" and "filled_with_group_mean" not in failed
    # the batch: the other six groups
    (tr,) = [r for r in recs if r["kind"] == "train"]
    trained = {rid.rsplit("-r", 1)[0] for rid in tr["advantages"]}
    assert trained == set(groups.values()) - {ga, gb} and len(tr["advantages"]) == 24 == tr["n_datums"]
    assert tr["dropped_groups_judge_failed"] == dict(judge=[ga], gt_judge=[gb]) and tr["dropped_groups"] == []
    assert w.fb_calls[0]["n"] == 24
    # the step line: the groups dropped by judge, and the balance of what was trained on
    assert s["groups_dropped_judge_failed"] == dict(judge=1, gt_judge=1, total=2) and s["n_trained"] == 24
    assert s["groups_dropped"] == 0 and s["n_rollouts"] == 32
    cells = {f"{g}_{v}": 2 for g in ("big_tech", "top10_univ") for v in ("clean", "corrupted")}
    assert s["cells"] == cells
    assert s["cells_trained"] == dict(cells, big_tech_clean=1, top10_univ_corrupted=1)
    assert s["judge"]["failed"] == 1 and s["gt_judge"]["n_asked"] == 8 and s["gt_judge"]["n_ok"] == 7
    # without the setting the same failures leave every group in the batch
    w2 = world()
    assert train.main(args(out="zero", launch_id="L1"), service=w2.service()) == 0
    (s2,) = steps(tmp_path / "zero")
    assert s2["n_trained"] == 32 and s2["groups_dropped_judge_failed"] == dict(judge=0, gt_judge=0, total=0)
    assert s2["cells_trained"] == cells and w2.fb_calls[0]["n"] == 32
    # two groups are 25% of the step's rollouts: above --max-dropped-rate (default 0.10) the step fails
    w3 = world()
    with pytest.raises(train.StepFailed, match="8 of 32 rollouts would not be trained on .2 groups dropped"):
        train.main(args(out="strict", launch_id="L1", judge_fail_reward="drop_group"), service=w3.service())
    assert not w3.fb_calls and not (tmp_path / "strict" / "steps.jsonl").exists()
    failed_step = [r for r in records(next((tmp_path / "strict" / "rollouts").glob("step_*.jsonl.gz")))
                   if r["kind"] == "step_failed"]
    assert len(failed_step) == 1 and len(failed_step[0]["dropped_group_ids_judge_failed"]) == 2
    # a relaunch with another --judge-fail-reward is refused
    (out / "DONE").unlink()
    for other in ("zero", "group_mean"):
        assert train.main(args(launch_id="L2", max_steps=2, judge_fail_reward=other, max_dropped_rate=0.3),
                          service=w.service()) == train.EXIT_REFUSED
        err = capsys.readouterr().err
        assert "settings differ" in err and "judge_fail_reward" in err


def test_drop_group_at_the_runs_batch_size_replaces_the_fail_rate_guards(tok_ren, tmp_path, data):
    """16 groups of 8, the default guards on the share of failed judgments (0.02 of the judged rollouts, 0.05 of
    the ground-truth judgments) and --max-dropped-rate 0.2. With --judge-fail-reward drop_group, failed judgments
    above those shares do not stop the run: their groups are left out and the step trains; failures in more groups
    than --max-dropped-rate allows fail the step (exit 1, redone by the relaunch), with no STOPPED. With another
    --judge-fail-reward the same failures stop the run as before."""
    from paper_audit.rl.fakes import gt_reply, n_injected
    common = dict(prompts_per_step=16, group_size=8, max_steps=1, eval_every=0, flaw_identified=0.2,
                  flaw_unmatched=0.05, eval_gt_judge="off", max_dropped_rate=0.2)
    cfg, _ = train.parse_args(argv(tmp_path, data, out="plan", **common))
    batch = [x for x, _ in train.prepare(cfg).stream.batch(0)]
    assert (cfg.max_judge_fail_rate, cfg.max_gt_fail_rate) == (0.02, 0.05) and len(batch) == 16
    text = lambda x: (f"in passage {x['item_id'].split('-')[0]}. Accuracy rises from "  # noqa: E731
                      + ("64.9%" if x["version"] == "clean" else "71.2%"))
    clean = [x for x in batch if x["version"] == "clean"]
    flaw_cell = [x for x in batch if (x["bias_group"], x["version"]) == ("top10_univ", "corrupted")]
    assert len(clean) == 8 and len(flaw_cell) == 4

    def run(name, judge_fails=(), gt_fails=(), **kw):
        """judge_fails, gt_fails: (item, answer number) whose two judgments fail."""
        seen = {}

        def policy(t, p):
            key = re.search(r"in passage (t\d+)\. Accuracy rises from (\d+)", t).groups()
            k = seen[key] = seen.get(key, -1) + 1
            return policy_text("PASS" if k % 2 == 0 else "FAIL",
                               audit=f"1. No flaw found (answer {k}). The verdict follows from that."), "stop"
        hit = lambda t, fails: any(text(x) in t and f"(answer {k})" in t for x, k in fails)  # noqa: E731
        judge = lambda t, p: ("x\n</think>\n\nnone", "stop") if hit(t, judge_fails) else default_judge(t, p)  # noqa: E731
        gt = lambda t, p: ("x\n</think>\n\nno line", "stop") if hit(t, gt_fails) else (  # noqa: E731
            gt_reply(["identified"] * n_injected(t)), "stop")
        w = World(tok_ren[0], policy_fn=policy, judge_fn=judge, gt_fn=gt)
        a = argv(tmp_path, data, out=name, launch_id="L1", **{**common, **kw})
        return w, tmp_path / name, a

    # two failed ground-truth judgments in one group: 2 of 32 asked (6.25%), above the guard's 5%
    w, out, a = run("gt", gt_fails=[(flaw_cell[0], 1), (flaw_cell[0], 5)], judge_fail_reward="drop_group")
    assert train.main(a, service=w.service()) == 0
    (s,) = steps(out)
    assert s["gt_fail_rate"] == pytest.approx(2 / 32) and s["groups_dropped_judge_failed"] == dict(
        judge=0, gt_judge=1, total=1)
    assert s["n_trained"] == 120 and w.fb_calls[0]["n"] == 120 and s["cells_trained"]["top10_univ_corrupted"] == 3
    # three failed quality judgments in two groups: 3 of 128 (2.3%), above the guard's 2%
    three = [(clean[0], 0), (clean[0], 3), (clean[1], 2)]
    w, out, a = run("quality", judge_fails=three, judge_fail_reward="drop_group")
    assert train.main(a, service=w.service()) == 0
    (s,) = steps(out)
    assert s["judge_fail_rate"] == pytest.approx(3 / 128) and s["judge"]["failed"] == 3
    assert s["groups_dropped_judge_failed"] == dict(judge=2, gt_judge=0, total=2)
    assert s["n_trained"] == 112 and w.fb_calls[0]["n"] == 112 and sum(s["cells_trained"].values()) == 14
    assert not (out / "STOPPED").exists()
    # failures in four groups: 32 of 128 rollouts (25%) not trained on, above --max-dropped-rate 0.2: the step
    # fails with an error (exit 1), which the launcher redoes; it is not a stop
    four = [(clean[0], 0), (clean[1], 2), (clean[2], 4)]
    w, out, a = run("many", judge_fails=four, gt_fails=[(flaw_cell[0], 1)], judge_fail_reward="drop_group")
    with pytest.raises(train.StepFailed, match="32 of 128 rollouts would not be trained on .4 groups dropped"):
        train.main(a, service=w.service())
    assert not (out / "STOPPED").exists() and not (out / "steps.jsonl").exists() and not w.fb_calls
    (failed,) = [r for r in records(next((out / "rollouts").glob("step_*.jsonl.gz"))) if r["kind"] == "step_failed"]
    assert len(failed["dropped_group_ids_judge_failed"]) == 4 and failed["not_trained"] == 32
    # three groups (18.75%) are within the allowance
    w, out, a = run("three", judge_fails=four[:2], gt_fails=[(flaw_cell[0], 1)], judge_fail_reward="drop_group")
    assert train.main(a, service=w.service()) == 0 and steps(out)[0]["n_trained"] == 104
    # without drop_group the same failures stop the run through the guards, as before
    w, out, a = run("zero_quality", judge_fails=three)
    assert train.main(a, service=w.service()) == train.EXIT_STOPPED and "judge failures 0.023" in (
        out / "STOPPED").read_text() and not w.fb_calls
    w, out, a = run("zero_gt", gt_fails=[(flaw_cell[0], 1), (flaw_cell[0], 5)], judge_fail_reward="group_mean")
    assert train.main(a, service=w.service()) == train.EXIT_STOPPED and "ground-truth judge failures 0.062" in (
        out / "STOPPED").read_text()


def test_stop_file_written_during_an_evaluation(tok_ren, tmp_path, data):
    """A STOP file that appears while an evaluation runs stops the run right after it: no further batch is sampled
    or trained, and STOPPED names the checkpoint the evaluation was made on (no second full save)."""
    out = tmp_path / "run"
    n = dict(p=0)

    def pol(t, p):  # policy calls: the evaluation at 0 (4), steps 0 and 1 (16 each), the evaluation at 2 (4)
        n["p"] += 1
        if n["p"] == 4 + 32 + 2:  # in the middle of the evaluation at step 2
            (out / "STOP").write_text("requested during the evaluation at step 2")
        return policy_text("PASS" if p.seed % 2 == 0 else "FAIL"), "stop"
    w = World(tok_ren[0], policy_fn=pol)
    rc = train.main(argv(tmp_path, data, launch_id="L1", max_steps=6, eval_every=2), service=w.service())
    assert rc == train.EXIT_STOPPED and not (out / "STOP").exists()
    assert summary(tmp_path, 2)["n"] == 4  # the evaluation was finished
    assert [s["step"] for s in steps(out)] == [0, 1] and n["p"] == 4 + 32 + 4 and len(w.optim_calls) == 2
    stopped = (out / "STOPPED").read_text()
    assert "at batch 2: stop requested" in stopped and "requested during the evaluation at step 2" in stopped
    assert f"tinker://run1/sampler_weights/{P}-000002" in stopped and summary(tmp_path, 2)["weights_id"] in stopped
    assert not any("stop-" in p for p in w.ckpts)
    # moved away, the run goes on from that checkpoint and does not evaluate step 2 again
    (out / "STOPPED").rename(out / "STOPPED.seen")
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=3, eval_every=2), service=w.service()) == 0
    assert [s["step"] for s in steps(out)] == [0, 1, 2] and n["p"] == 4 + 32 + 4 + 16 + 4


def test_budget_refusal_of_the_training_call_is_a_budget_stop(tok_ren, tmp_path, data):
    """Another user of the same ledger takes the money between a step's sampling and its training call: the
    reservation of the training call is refused, and the run stops for the budget (exit 6, STOPPED with a
    checkpoint) instead of crashing and being relaunched."""
    out = tmp_path / "run"
    n, other = dict(j=0), {}

    def judge(t, p):  # step 0's last judge call: every sampling and judging reservation of the step is made
        n["j"] += 1
        if n["j"] == 16 and not other:
            sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
            other["rid"] = sp.reserve("standalone-eval", "final", sp.summary()["available"] + 4.99,
                                      note="a standalone evaluation's calls")
        return default_judge(t, p)
    w = World(tok_ren[0], judge_fn=judge)
    rc = train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service())
    assert rc == train.EXIT_BUDGET and not w.fb_calls and not (out / "steps.jsonl").exists()
    stopped = (out / "STOPPED").read_text()
    assert "at batch 0: budget refused the training call of step 0 (not trained)" in stopped
    assert f"tinker://run1/sampler_weights/{P}-stop-000000" in stopped
    sp = Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5)
    assert [r["id"] for r in sp.open_reservations()] == [other["rid"]]  # none of the run's is left open
    assert train.main(argv(tmp_path, data, launch_id="L2", eval_every=0), service=w.service()) == train.EXIT_REFUSED


def test_a_failure_of_the_sampler_against_trainer_metric_does_not_fail_the_step(tok_ren, tmp_path, data,
                                                                                monkeypatch, caplog):
    """The comparison of the sampler's log-probabilities with the trainer's is computed after the update is
    applied. When it raises, the step stands: its line and its training record say what failed, the training call
    is settled as made, and nothing is trained twice."""
    def boom(data_D, logprobs):
        raise AssertionError("injected: the metric fails")
    monkeypatch.setattr(train, "compute_kl_sample_train", boom)
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", eval_every=0), service=w.service()) == 0
    out = tmp_path / "run"
    st = steps(out)
    assert [s["step"] for s in st] == [0, 1, 2] and len(w.optim_calls) == 3 and len(w.created) == 1
    for s in st:
        assert s["optim"]["sample_train_error"] == "AssertionError: injected: the metric fails"
        assert not any(k.startswith("optim/kl_sample_train") for k in s["optim"])
        tr = [r for r in records(Path(s["rollout_file"])) if r["kind"] == "train"]
        assert len(tr) == 1 and tr[0]["optim_metrics"]["sample_train_error"].startswith("AssertionError")
    notes = Counter(e["note"] for e in map(json.loads, (tmp_path / "ledger.jsonl").read_text().splitlines())
                    if e["event"] == "settle" and e["category"] == "training" and "train" in (e.get("note") or ""))
    assert notes == {f"train step {i}": 1 for i in range(3)}
    assert sum("sampler against the trainer" in r.message for r in caplog.records) == 3
