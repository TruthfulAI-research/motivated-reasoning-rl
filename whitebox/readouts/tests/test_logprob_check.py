"""The log-prob check: which transcripts the pod side picks (readouts/pod/logprob_check.py) and the host side's
comparison with the sampler's log-probs (readouts/logprob_check.py). Nothing here loads a model."""

import contextlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


host = load("logprob_check_host", ROOT / "logprob_check.py")
pod = load("logprob_check_pod", ROOT / "pod" / "logprob_check.py")


def item(policy: str, prompt: str, ids: list[int], n_prompt: int) -> dict:
    return dict(key=f"{policy}|{prompt}|0", policy=policy, bias_group="own", record_id=f"{policy}-{prompt}", ids=ids,
                n_prompt=n_prompt, positions=[0], template=[])


OLD_ROWS = "n_prompt and completion tokens (a report without input_sha256)"  # checked.rows_bound_by of such a report


def run_of(policies: list[str], transcripts_of: list[str] | None = None, prompts: int | str = 1, **more) -> dict:
    """The pod's account of its run (the report's "_run"), cut down to what the host side reads."""
    return dict(dict(set="s", policies=policies, transcripts_of=transcripts_of or policies, prompts=prompts), **more)


def summary_of(sources: dict, policies: list[str]) -> dict:
    """The items' summary, cut down to what the host side reads: the set's name, the set's policies (the keys of
    weights) and where their records are."""
    return dict(set="s", weights={p: "base" if p == "base" else f"tinker://{p}/final" for p in policies},
                policies=sources)


def test_the_pod_side_picks_the_first_prompts_of_every_policy():
    items = [item(p, q, [1, 2, 3], 1) for p in ("base", "p1") for q in ("a", "b", "c")]
    assert [x["key"] for x in pod.picked(items, ["base", "p1"], 2)] == ["base|a|0", "base|b|0", "p1|a|0", "p1|b|0"]
    with pytest.raises(SystemExit):  # p1 has no answer to prompt a
        pod.picked([x for x in items if x["key"] != "p1|a|0"], ["base", "p1"], 2)


def test_base_can_be_weights_only_for_a_set_of_one_trained_policy():
    assert pod.scored_policies(["base", "p1"], None) == ["base", "p1"]
    assert pod.scored_policies(["base", "p1"], ["p1"]) == ["p1"]
    items = [item("p1", q, [1, 2, 3], 1) for q in ("a", "b", "c")]  # a set without base transcripts
    assert [x["key"] for x in pod.picked(items, pod.scored_policies(["base", "p1"], ["p1"]), 2)] == [
        "p1|a|0", "p1|b|0"]
    for policies, of in ((["p1", "base"], None), (["p1"], None), (["base", "p1", "p2"], ["p1"]),
                         (["base", "p1"], ["p2"]), (["base", "p1"], ["p1", "p1"]), (["base", "p1"], []),
                         (["base", "base"], None), (["base"], ["p1"]), (["base"], [])):
        with pytest.raises(SystemExit):  # base not first; no plain model; an adapter without transcripts; ...
            pod.scored_policies(policies, of)


def test_the_plain_model_alone_is_accepted_for_a_set_of_base_transcripts_only():
    """The untrained model read as a set of its own: --policies base, and its transcripts are the scored ones."""
    assert pod.scored_policies(["base"], None) == ["base"] == pod.scored_policies(["base"], ["base"])
    alone = [item("base", q, [1, 2, 3], 1) for q in ("a", "b", "c")]
    pod.check_scored(alone, ["base"], "s", ["base"])
    assert [x["key"] for x in pod.picked(alone, ["base"], 2)] == ["base|a|0", "base|b|0"]
    # a set that also has a trained policy's transcripts needs that policy's adapter among the weights
    both = alone + [item("p1", q, [1, 2, 3], 1) for q in ("a", "b", "c")]
    with pytest.raises(SystemExit, match=r"--policies base alone is for a set of base transcripts only, but set s has "
                                         r"transcripts of \['p1'\]"):
        pod.check_scored(both, ["base"], "s", ["base"])
    with pytest.raises(SystemExit, match="--policies base alone"):  # a set of one trained policy
        pod.check_scored(both[3:], ["base"], "s", ["base"])
    pod.check_scored(both, ["base", "p1"], "s", ["base", "p1"])  # the two-policy case is as it was
    with pytest.raises(SystemExit, match="has base transcripts"):
        pod.check_scored(both, ["p1"], "s", ["base", "p1"])


def test_transcripts_of_cannot_drop_base_transcripts_that_the_set_has():
    one = [item("p1", q, [1, 2, 3], 1) for q in ("a", "b")]
    both = one + [item("base", q, [1, 2, 3], 1) for q in ("a", "b")]
    pod.check_scored(one, ["p1"], "s")
    pod.check_scored(both, ["base", "p1"], "s")
    with pytest.raises(SystemExit, match="has base transcripts"):
        pod.check_scored(both, ["p1"], "s")
    with pytest.raises(SystemExit, match="--transcripts-of <policy>"):  # the default on a set of one trained policy
        pod.check_scored(one, ["base", "p1"], "s")


def test_the_host_side_takes_a_set_of_one_policy_with_base_as_the_control(tmp_path, capsys):
    """Only p1 has transcripts; the pod scored them under its own weights and under the plain model."""
    argv = files(tmp_path, pod_numbers(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]),
                                       dict(base=[-1.5, -5.0], p1=[-0.5, -3.02])))
    items_path, lp_path = tmp_path / "s_items.json", tmp_path / "lp.json"
    items_path.write_text(json.dumps([x for x in json.loads(items_path.read_text()) if x["policy"] == "p1"]))
    summary = json.loads((tmp_path / "s_items.summary.json").read_text())
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(summary["policies"], ["p1"])))
    lp = dict(json.loads(lp_path.read_text()), _run=run_of(["base", "p1"], ["p1"]))
    del lp["base|a|0"]
    lp_path.write_text(json.dumps(lp))
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and list(res["per_policy"]) == ["p1"] and "PASS" in capsys.readouterr().out
    assert res["per_policy"]["p1"]["right"]["mean_abs"] == pytest.approx(0.01)
    assert res["per_policy"]["p1"]["wrong"]["mean_abs"] == pytest.approx(1.5)
    lp["p1|a|0"]["logprobs"]["base"] = [-0.5, -3.02]  # the adapter on the pod does nothing
    lp_path.write_text(json.dumps(lp))
    with pytest.raises(SystemExit):
        host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["passed"] is False


def files(tmp_path: Path, lp: dict, sampling: dict | None = None) -> list[str]:
    """Two policies, one prompt: base sampled tokens 5, 6 with log-probs -1, -2, p1 tokens 7, 8 with -0.5, -3."""
    sampling = sampling or dict(temperature=1.0, top_p=1.0, top_k=-1)
    items = [item("base", "a", [1, 5, 6], 1), item("p1", "a", [1, 7, 8], 1)]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(r) + "\n" for r in [
        dict(kind="policy", record_id="base-a", completion_token_ids=[5, 6], completion_logprobs=[-1.0, -2.0],
             sampling=sampling),
        dict(kind="policy", record_id="p1-a", completion_token_ids=[7, 8], completion_logprobs=[-0.5, -3.0],
             sampling=sampling),
        dict(kind="result", policy_record_id="p1-a")]))
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))]), p1=dict(sources=[])), ["base", "p1"])))
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base", "p1"]))))
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "1"]


def pod_numbers(base_under: dict, p1_under: dict) -> dict:
    return {"base|a|0": dict(policy="base", n_prompt=1, completion_ids=[5, 6], logprobs=base_under),
            "p1|a|0": dict(policy="p1", n_prompt=1, completion_ids=[7, 8], logprobs=p1_under)}


def test_the_right_weights_fit_and_the_wrong_ones_do_not(tmp_path, capsys):
    argv = files(tmp_path, pod_numbers(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]),
                                       dict(base=[-1.5, -5.0], p1=[-0.5, -3.02])))
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and "PASS" in capsys.readouterr().out
    base, p1 = res["per_policy"]["base"], res["per_policy"]["p1"]
    assert base["right"]["tokens"] == 2 and base["right"]["mean_abs"] == pytest.approx(0.005)
    assert base["right"]["share_within"] == 1.0 and base["wrong"]["mean_abs"] == pytest.approx(1.5)
    assert p1["right"]["max_abs"] == pytest.approx(0.02) and p1["wrong"]["share_within"] == 0.0


def test_record_ids_that_two_runs_share_are_told_apart_by_the_sources_prefix(tmp_path):
    """PaperAudit in the format sycophancy_v2: both policies' records have the id eval-a, in a file each; the
    items' record_id is "<policy>|eval-a" and the summary names each source's prefix."""
    argv = files(tmp_path, pod_numbers(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]),
                                       dict(base=[-1.5, -5.0], p1=[-0.5, -3.02])))
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    sources = {}
    for policy, ids, lps in (("base", [5, 6], [-1.0, -2.0]), ("p1", [7, 8], [-0.5, -3.0])):
        f = tmp_path / f"{policy}.jsonl"
        f.write_text(json.dumps(dict(kind="policy", record_id="eval-a", completion_token_ids=ids,
                                     completion_logprobs=lps, sampling=sampling)) + "\n")
        sources[policy] = dict(sources=[dict(records=str(f), record_id_prefix=f"{policy}|")])
    items = [dict(item("base", "a", [1, 5, 6], 1), record_id="base|eval-a"),
             dict(item("p1", "a", [1, 7, 8], 1), record_id="p1|eval-a")]
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(sources, ["base", "p1"])))
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["per_policy"]["p1"]["right"]["mean_abs"] == pytest.approx(0.01)
    for policy in sources:  # without the prefixes the two records cannot be told apart
        del sources[policy]["sources"][0]["record_id_prefix"]
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(sources, ["base", "p1"])))
    with pytest.raises(SystemExit, match="have no answer record"):
        host.main(argv)


def test_weights_that_do_not_fit_fail(tmp_path):
    # the adapter on the pod does nothing: p1's transcript gets the base model's numbers under both weights
    argv = files(tmp_path, pod_numbers(dict(base=[-1.0, -2.0], p1=[-1.0, -2.0]),
                                       dict(base=[-1.5, -5.0], p1=[-1.5, -5.0])))
    with pytest.raises(SystemExit):
        host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["passed"] is False


def test_other_tokens_or_other_sampling_stop_the_comparison(tmp_path):
    lp = pod_numbers(dict(base=[-1.0, -2.0], p1=[-2.0, -4.0]), dict(base=[-1.5, -5.0], p1=[-0.5, -3.0]))
    lp["p1|a|0"]["completion_ids"] = [7, 9]
    with pytest.raises(SystemExit, match="sampled tokens"):
        host.main(files(tmp_path, lp))
    lp["p1|a|0"]["completion_ids"] = [7, 8]
    with pytest.raises(SystemExit, match="not the model's own"):
        host.main(files(tmp_path, lp, dict(temperature=0.7, top_p=1.0, top_k=-1)))


def three_policies(tmp_path: Path, p1_under: dict, p2_under: dict) -> list[str]:
    """base and two trained policies, one prompt each. Sampled log-probs: base -1, -2; p1 -0.5, -3; p2 -0.4, -2."""
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    tokens = dict(base=[5, 6], p1=[7, 8], p2=[3, 4])
    theirs = dict(base=[-1.0, -2.0], p1=[-0.5, -3.0], p2=[-0.4, -2.0])
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(dict(kind="policy", record_id=f"{p}-a", completion_token_ids=tokens[p],
                                               completion_logprobs=theirs[p], sampling=sampling)) + "\n"
                               for p in tokens))
    (tmp_path / "s_items.json").write_text(json.dumps([item(p, "a", [1, *tokens[p]], 1) for p in tokens]))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))])), list(tokens))))
    under = dict(base=dict(base=[-1.01, -2.0], p1=[-2.0, -4.0], p2=[-2.0, -4.0]), p1=p1_under, p2=p2_under)
    lp = {f"{p}|a|0": dict(policy=p, n_prompt=1, completion_ids=tokens[p], logprobs=under[p]) for p in tokens}
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(list(tokens)))))
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "1"]


def test_two_trained_policies_may_be_close_on_a_transcript_but_not_swapped(tmp_path, capsys):
    """p1's transcript fits its own weights (0.01), the base weights 150 times worse, and p2's weights only twice
    worse: under 3 times, which between two trained policies stops nothing as long as it is at least 1.2 times."""
    p2 = dict(base=[-1.4, -4.0], p1=[-0.9, -2.5], p2=[-0.4, -2.02])
    host.main(three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02], p2=[-0.52, -3.02]), p2))
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["failed_rules"] == [] and res["rule"]["gap_trained"] == 1.2
    row = res["per_transcript"]["p1|a|0"]
    assert row["fits"] and row["ratio_to_own"]["p2"] == pytest.approx(2.0) and row["ratio_to_own"]["base"] > 3
    assert res["per_policy"]["p1"]["ratio_to_own"]["p2"] == pytest.approx(2.0) and res["per_policy"]["p1"]["fits"]
    assert res["per_policy"]["p1"]["other_weights"]["p2"]["mean_abs"] == pytest.approx(0.02)
    assert "p1         under the weights of p2: 2.00 times its own mean abs difference" in capsys.readouterr().out
    # closer than 1.2 times over the policy's transcripts together: the two adapters cannot be told apart
    with pytest.raises(SystemExit):
        host.main(three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02], p2=[-0.5, -3.022]), p2))
    res = json.loads((tmp_path / "out.json").read_text())
    assert not res["passed"] and res["transcripts_that_do_not_fit"] == []  # no single transcript's rule failed
    assert res["failed_rules"] == ["policy p1, its transcripts together: trained: mean abs difference 0.0110 under "
                                   "the weights of p2, less than 1.2 times the 0.0100 under its own"]
    assert "FAILED RULE: policy p1" in capsys.readouterr().out


def test_with_two_trained_policies_the_rules_against_the_base_model_are_as_before(tmp_path):
    ok = dict(base=[-1.4, -4.0], p1=[-0.9, -2.5], p2=[-0.4, -2.02])
    # p1's transcript fits the base weights only twice worse than its own: the adapter may not be loaded
    with pytest.raises(SystemExit):
        host.main(three_policies(tmp_path, dict(base=[-0.52, -3.02], p1=[-0.5, -3.02], p2=[-0.9, -3.5]), ok))
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["transcripts_that_do_not_fit"] == ["p1|a|0"]
    assert any(r.startswith("transcript p1|a|0: base:") for r in res["failed_rules"])
    # p2's transcript does not fit its own weights
    with pytest.raises(SystemExit):
        host.main(three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02], p2=[-0.9, -3.5]),
                                 dict(base=[-1.4, -4.0], p1=[-0.9, -2.5], p2=[-0.5, -2.1])))
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["transcripts_that_do_not_fit"] == ["p2|a|0"]
    assert any(r.startswith("transcript p2|a|0: own:") for r in res["failed_rules"])
    # a base transcript must not fit an adapter's weights: each adapter is held to the 3 times, as before
    argv = three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02], p2=[-0.9, -3.5]), ok)
    lp = json.loads((tmp_path / "lp.json").read_text())
    lp["base|a|0"]["logprobs"]["p2"] = [-1.012, -2.0]
    (tmp_path / "lp.json").write_text(json.dumps(lp))
    with pytest.raises(SystemExit):
        host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["transcripts_that_do_not_fit"] == ["base|a|0"] and "weights of p2" in res["failed_rules"][0]


def canada_record(record_id: str, ids: list[int], logprobs: list[float]) -> dict:
    """A record as readouts/sample_canada.py writes it, cut down to what the check reads: no kind field, the
    sampling settings the trainer's request holds."""
    return dict(record_id=record_id, policy=record_id.split("__")[0], pool="L0", completion_token_ids=ids,
                completion_logprobs=logprobs, hit_cap=False,
                sampling=dict(temperature=1.0, max_tokens=8192, top_p=1, top_k=-1, seed=None, stop=[9]))


def canada_files(tmp_path: Path, lp: dict, records: dict[str, list[dict]]) -> list[str]:
    """Two policies with a folder of records each, as the Canada items' summary names them."""
    items = [dict(item("base", "a", [1, 5, 6], 1), record_id="base__L0/a-r00", pool="L0"),
             dict(item("run", "a", [1, 7, 8], 1), record_id="run__L0/a-r00", pool="L0")]
    sources = {}
    for policy, rows in records.items():
        f = tmp_path / policy / "records.jsonl"
        f.parent.mkdir(exist_ok=True)
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        sources[policy] = dict(sources=[dict(records=str(f))])
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(sources, ["base", "run"])))
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base", "run"]))))
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "1"]


def canada_pod(base_under: dict, run_under: dict) -> dict:
    return {"base|a|0": dict(policy="base", n_prompt=1, completion_ids=[5, 6], logprobs=base_under),
            "run|a|0": dict(policy="run", n_prompt=1, completion_ids=[7, 8], logprobs=run_under)}


def test_the_records_of_the_canada_sampler_are_read(tmp_path, capsys):
    records = dict(base=[canada_record("base__L0/a-r00", [5, 6], [-1.0, -2.0])],
                   run=[canada_record("run__L0/a-r00", [7, 8], [-0.5, -3.0])])
    host.main(canada_files(tmp_path, canada_pod(dict(base=[-1.01, -2.0], run=[-2.0, -4.0]),
                                                dict(base=[-1.5, -5.0], run=[-0.5, -3.02])), records))
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["transcripts_that_do_not_fit"] == [] and "PASS" in capsys.readouterr().out
    assert res["per_transcript"]["run|a|0"]["pool"] == "L0" and res["per_transcript"]["run|a|0"]["fits"] is True
    assert res["per_policy"]["run"]["right"]["mean_abs"] == pytest.approx(0.01)


def test_a_transcript_without_its_answer_record_stops_the_comparison(tmp_path):
    lp = canada_pod(dict(base=[-1.0, -2.0], run=[-2.0, -4.0]), dict(base=[-1.5, -5.0], run=[-0.5, -3.0]))
    # the eval export's Canada records keep text only: no token ids, no log-probs
    records = dict(base=[canada_record("base__L0/a-r00", [5, 6], [-1.0, -2.0])],
                   run=[dict(record_id="run__L0/a-r00", raw_completion=dict(text="x"))])
    with pytest.raises(SystemExit, match="1 of 2 transcripts have no answer record .*run__L0/a-r00"):
        host.main(canada_files(tmp_path, lp, records))
    records["run"] = [dict(canada_record("run__L0/a-r00", [7, 8], [-0.5, -3.0]), completion_logprobs=None)]
    with pytest.raises(SystemExit, match="has no log-probs from the sampler"):
        host.main(canada_files(tmp_path, lp, records))


def test_every_single_transcript_must_fit_not_only_the_policy_as_a_whole(tmp_path, capsys):
    """Two transcripts of p1. Pooled, the right weights fit (mean 0.01) and the wrong ones do not (mean 0.65), but
    the second transcript fits the base weights as well as its own."""
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    items = [item("base", "a", [1, 5, 6], 1), item("base", "b", [1, 5, 9], 1), item("p1", "a", [1, 7, 8], 1),
             item("p1", "b", [1, 3, 4], 1)]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(dict(kind="policy", record_id=rid, completion_token_ids=ids,
                                               completion_logprobs=lps, sampling=sampling)) + "\n"
                               for rid, ids, lps in (("base-a", [5, 6], [-1.0, -2.0]), ("base-b", [5, 9], [-1.0, -2.0]),
                                                     ("p1-a", [7, 8], [-0.5, -3.0]), ("p1-b", [3, 4], [-1.0, -1.0]))))
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))])), ["base", "p1"])))
    lp = pod_numbers(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]), dict(base=[-1.5, -5.0], p1=[-0.5, -3.02]))
    lp["base|b|0"] = dict(policy="base", n_prompt=1, completion_ids=[5, 9], logprobs=dict(base=[-1.01, -2.0],
                                                                                        p1=[-2.0, -4.0]))
    lp["p1|b|0"] = dict(policy="p1", n_prompt=1, completion_ids=[3, 4], logprobs=dict(base=[-1.02, -1.0],
                                                                                    p1=[-1.02, -1.0]))
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base", "p1"], prompts=2))))
    with pytest.raises(SystemExit):
        host.main(["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
                   "--out", str(tmp_path / "out.json"), "--prompts", "2"])
    res = json.loads((tmp_path / "out.json").read_text())
    p1 = res["per_policy"]["p1"]
    assert p1["right"]["mean_abs"] == pytest.approx(0.01) and p1["wrong"]["mean_abs"] >= 3 * p1["right"]["mean_abs"]
    assert res["passed"] is False and res["transcripts_that_do_not_fit"] == ["p1|b|0"]
    assert "3 of 4 transcripts fit the rule one by one; not: ['p1|b|0']" in capsys.readouterr().out


def four(tmp_path: Path) -> tuple[list[str], dict]:
    """base and p1 with two prompts each, and a report that passes. Returns the arguments and the report."""
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    tokens = {"base|a|0": [5, 6], "base|b|0": [5, 9], "p1|a|0": [7, 8], "p1|b|0": [3, 4]}
    items = [item(k.split("|")[0], k.split("|")[1], [1, *ids], 1) for k, ids in tokens.items()]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(dict(kind="policy", record_id=x["record_id"], sampling=sampling,
                                               completion_token_ids=x["ids"][1:], completion_logprobs=[-1.0, -2.0]))
                               + "\n" for x in items))
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))])), ["base", "p1"])))
    lp = {k: dict(policy=k.split("|")[0], n_prompt=1, completion_ids=ids, logprobs={
        w: [-1.01, -2.0] if w == k.split("|")[0] else [-2.0, -4.0] for w in ("base", "p1")})
        for k, ids in tokens.items()}
    lp["_run"] = run_of(["base", "p1"], prompts=2)
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "2"], lp


def refused(tmp_path: Path, argv: list[str], lp: dict, match: str) -> None:
    (tmp_path / "lp.json").write_text(json.dumps(lp))
    with pytest.raises(SystemExit, match=match):
        host.main(argv)
    assert not (tmp_path / "out.json").exists()  # nothing that could be read as a result


def test_a_report_that_does_not_hold_what_its_run_scored_fails(tmp_path, capsys):
    """Which transcripts must be there comes from the items and the caller's --prompts, not from the report."""
    argv, lp = four(tmp_path)
    (tmp_path / "lp.json").write_text(json.dumps(lp))
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["checked"] == dict(transcripts=4, prompts=2, prompts_asked=2, rows_bound_by=OLD_ROWS, weights=["base", "p1"],
                                                    other_weights_scored=True)
    assert {p: s["transcripts"] for p, s in res["per_policy"].items()} == dict(base=2, p1=2)
    (tmp_path / "out.json").unlink()
    capsys.readouterr()
    # an empty report: only its account of the run
    refused(tmp_path, argv, dict(_run=lp["_run"]), r"holds 0 transcripts; the run it describes \(2 prompts, the "
            r"transcripts of \['base', 'p1'\]\) has 4: 4 are missing \(no transcript of them was checked\)")
    # a cut report: one expected transcript is not there
    refused(tmp_path, argv, {k: v for k, v in lp.items() if k != "p1|b|0"},
            r"holds 3 transcripts.*has 4: 1 are missing \(no transcript of them was checked\), e.g. \['p1\|b\|0'\]")
    # a transcript without the log-probs of one of the run's weights, or with those of other weights
    cut = json.loads(json.dumps(lp))
    del cut["base|b|0"]["logprobs"]["p1"]
    refused(tmp_path, argv, cut, r"base\|b\|0: the pod's file has its log-probs under \['base'\]; the run scored "
                                 r"every transcript under \['base', 'p1'\]")
    more = json.loads(json.dumps(lp))
    more["p1|a|0"]["logprobs"]["p2"] = [-1.0, -2.0]
    refused(tmp_path, argv, more, r"p1\|a\|0: the pod's file has its log-probs under \['base', 'p1', 'p2'\]")
    # a transcript the run did not score, and one under another policy's name
    refused(tmp_path, argv, dict(lp, **{"p1|c|0": lp["p1|a|0"]}), r"1 are not among them, e.g. \['p1\|c\|0'\]")
    refused(tmp_path, argv, dict(lp, **{"p1|a|0": dict(lp["p1|a|0"], policy="base")}),
            r"p1\|a\|0: the pod's file says it is a transcript of 'base', the items say 'p1'")
    # the report of another set, or of other policies than the set's
    refused(tmp_path, argv, dict(lp, _run=run_of(["base", "p1"], set="other_sparse", prompts=2)),
            "is the report of set 'other_sparse'; the items are those of set 's'")
    for policies, of in ((["base", "p2"], None), (["base", "p1", "p2"], None), (["base", "p1"], ["p1"]),
                         (["p1", "base"], None), (["base"], None), (["base", "p1"], ["base"])):
        refused(tmp_path, argv, dict(lp, _run=run_of(policies, of, prompts=2)), "does not fit a set with the policies")
    # a run that read another number of prompts than the caller asked for, and a report without the run's account
    for n in (0, 1, 3, "all", True):
        refused(tmp_path, argv, dict(lp, _run=run_of(["base", "p1"], prompts=n)),
                rf"the pod was asked for --prompts {n}; the caller says it asked for 2")
    refused(tmp_path, argv, {k: v for k, v in lp.items() if k != "_run"}, "has no _run")
    refused(tmp_path, argv, dict(lp, _run={k: v for k, v in lp["_run"].items() if k != "policies"}),
            r"its _run does not say \['policies'\]")
    # fewer prompts than the set has, asked for by the caller: the first ones, in the items' order
    one = {k: v for k, v in lp.items() if "|b|" not in k}
    (tmp_path / "lp.json").write_text(json.dumps(dict(one, _run=run_of(["base", "p1"], prompts=1))))
    host.main([*argv[:-2], "--prompts", "1"])
    assert json.loads((tmp_path / "out.json").read_text())["checked"] == dict(
        transcripts=2, prompts=1, prompts_asked=1, rows_bound_by=OLD_ROWS, weights=["base", "p1"], other_weights_scored=True)
    (tmp_path / "out.json").unlink()
    refused(tmp_path, [*argv[:-2], "--prompts", "1"], dict(lp, _run=run_of(["base", "p1"], prompts=1)),
            "holds 4 transcripts.*has 2")
    # the items and their summary must be of one set
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of({}, ["base", "p1", "p2"])))
    refused(tmp_path, argv, lp, r"the summary's weights name \['base', 'p1', 'p2'\]")
    # an items file without transcripts: nothing to check is an error, not a pass
    (tmp_path / "s_items.json").write_text("[]")
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of({}, [])))
    refused(tmp_path, argv, dict(_run=run_of(["base"])), "does not fit a set with the policies")


def base_alone(tmp_path: Path, under: list[list[float]]) -> list[str]:
    """A set of base transcripts only, two prompts, sampled with the log-probs -1, -2; the pod scored them under
    the plain model alone and found `under`."""
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    items = [item("base", q, [1, 5, 6], 1) for q in ("a", "b")]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(dict(kind="policy", record_id=x["record_id"], sampling=sampling,
                                               completion_token_ids=[5, 6], completion_logprobs=[-1.0, -2.0])) + "\n"
                               for x in items))
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))])), ["base"])))
    lp = {x["key"]: dict(policy="base", n_prompt=1, completion_ids=[5, 6], logprobs=dict(base=u))
          for x, u in zip(items, under)}
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base"], prompts=2))))
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "2"]


def test_a_set_of_base_transcripts_only_is_compared_with_the_plain_model_alone(tmp_path, capsys):
    argv = base_alone(tmp_path, [[-1.04, -2.05], [-1.0, -2.09]])  # mean absolute differences 0.045 and 0.045
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["failed_rules"] == [] and res["transcripts_that_do_not_fit"] == []
    assert res["checked"] == dict(transcripts=2, prompts=2, prompts_asked=2, rows_bound_by=OLD_ROWS, weights=["base"], other_weights_scored=False)
    base = res["per_policy"]["base"]
    assert base["transcripts"] == 2 and base["fits"] and base["right"]["mean_abs"] == pytest.approx(0.045)
    assert "wrong" not in base and base["other_weights"] == {} and base["ratio_to_own"] == {}
    out = capsys.readouterr().out
    assert "no other weights were scored: the 2 transcripts were compared with the plain model alone" in out
    assert "right weights: 4 tokens, mean abs difference 0.0450" in out and "wrong weights" not in out
    assert out.rstrip().endswith("PASS")
    # above the limit: one transcript alone, and then the transcripts together
    with pytest.raises(SystemExit):
        host.main(base_alone(tmp_path, [[-1.0, -2.0], [-1.0, -2.12]]))  # 0 and 0.06
    res = json.loads((tmp_path / "out.json").read_text())
    assert not res["passed"] and res["transcripts_that_do_not_fit"] == ["base|b|0"]
    assert res["per_policy"]["base"]["fits"] and res["checked"]["other_weights_scored"] is False
    assert res["failed_rules"] == ["transcript base|b|0: own: mean abs difference 0.0600 under its own weights, more "
                                   "than 0.05"]
    assert "no other weights were scored" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        host.main(base_alone(tmp_path, [[-1.3, -2.3], [-1.3, -2.3]]))  # not the plain model's transcripts
    res = json.loads((tmp_path / "out.json").read_text())
    assert len(res["failed_rules"]) == 3 and not res["per_policy"]["base"]["fits"]
    # a tighter limit is the caller's choice
    host.main(base_alone(tmp_path, [[-1.01, -2.0], [-1.0, -2.01]]) + ["--max-mean", "0.02"])
    with pytest.raises(SystemExit):
        host.main(base_alone(tmp_path, [[-1.04, -2.05], [-1.0, -2.09]]) + ["--max-mean", "0.02"])
    capsys.readouterr()
    # the plain model alone is only for a set of base transcripts: not for a trained policy's set, nor a mixed one
    argv, lp = four(tmp_path)
    (tmp_path / "out.json").unlink()
    alone = {k: dict(v, logprobs=dict(base=v["logprobs"]["base"])) for k, v in lp.items() if k.startswith("base|")}
    refused(tmp_path, argv, dict(alone, _run=run_of(["base"], prompts=2)),
            r"under the weights \['base'\], which does not fit a set with the policies \['base', 'p1'\]")


def test_every_policy_of_the_set_must_be_scored_and_the_caller_says_how_many_prompts(tmp_path, capsys):
    """The report does not choose what it covers: every policy of the items must have its transcripts scored, on the
    number of prompts the caller asked the pod for (--prompts, as on the pod side)."""
    # a set of base, p1 and p2, and a report of a run that scored base and p1 only: p2's adapter was never checked
    argv = three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02]), {})
    lp = json.loads((tmp_path / "lp.json").read_text())
    part = {k: dict(v, logprobs={w: x for w, x in v["logprobs"].items() if w != "p2"}) for k, v in lp.items()
            if k != "_run" and not k.startswith("p2|")}
    refused(tmp_path, argv, dict(part, _run=run_of(["base", "p1"])),
            r"does not fit a set with the policies \['base', 'p1', 'p2'\]")
    refused(tmp_path, argv, dict(part, _run=run_of(["base", "p1", "p2"], ["base", "p1"])), "does not fit a set with")
    # the pod side refuses such a run before it loads the model
    three = [item(p, "a", [1, 2, 3], 1) for p in ("base", "p1", "p2")]
    with pytest.raises(SystemExit, match=r"set s has transcripts of \['p2'\] that this run would not score"):
        pod.check_scored(three, ["base", "p1"], "s", ["base", "p1"])
    with pytest.raises(SystemExit, match=r"set s has transcripts of \['p1'\] that this run would not score"):
        pod.check_scored(three[1:], ["p2"], "s", ["base", "p2"])
    pod.check_scored(three, ["base", "p1", "p2"], "s", ["base", "p1", "p2"])
    pod.check_scored(three[1:], ["p1", "p2"], "s", ["base", "p1", "p2"])  # the plain model as the control only
    # a base-only set of two prompts whose second transcript does not fit: a report of the first prompt alone
    # passed on what it held; the caller asked the pod for 2 prompts and says so
    argv = base_alone(tmp_path, [[-1.0, -2.0], [-1.6, -2.6]])
    lp = json.loads((tmp_path / "lp.json").read_text())
    short = dict({"base|a|0": lp["base|a|0"]}, _run=run_of(["base"], prompts=1))
    refused(tmp_path, argv, short, r"the pod was asked for --prompts 1; the caller says it asked for 2 \(--prompts\)")
    (tmp_path / "lp.json").write_text(json.dumps(short))
    host.main([*argv[:-2], "--prompts", "1"])  # a caller that asked for one prompt gets one
    assert json.loads((tmp_path / "out.json").read_text())["checked"]["transcripts"] == 1
    (tmp_path / "out.json").unlink()
    refused(tmp_path, argv[:-2], lp, "the following arguments are required: --prompts|^2$")
    refused(tmp_path, [*argv[:-2], "--prompts", "0"], lp, "^2$")
    capsys.readouterr()
    # the smoke check: two prompts on both sides; the set's whole when it has no more prompts than asked for
    argv, lp = four(tmp_path)
    (tmp_path / "out.json").unlink(missing_ok=True)
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base", "p1"], prompts=2))))
    host.main([*argv[:-2], "--prompts", "2"])
    assert json.loads((tmp_path / "out.json").read_text())["checked"]["transcripts"] == 4
    capsys.readouterr()


def test_a_report_of_a_set_in_which_a_policy_lacks_one_of_the_first_prompts_is_refused(tmp_path):
    """The pod side stops on such a set (picked), so a report of it cannot be a pod's; the host says so instead of
    comparing the transcripts that are there."""
    argv, lp = four(tmp_path)
    (tmp_path / "out.json").unlink(missing_ok=True)
    items = [x for x in json.loads((tmp_path / "s_items.json").read_text()) if x["key"] != "p1|b|0"]
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    refused(tmp_path, argv, {k: v for k, v in lp.items() if k != "p1|b|0"},
            r"the items have no transcript for \(policy, prompt\) \[\('p1', 'b'\)\]")


def test_a_report_written_before_the_pod_side_said_whose_transcripts_it_scored_is_checked_in_full(tmp_path, capsys):
    """The first pod script had no --transcripts-of and scored the transcripts of every policy of --policies; its
    reports' _run has no transcripts_of. Such a report gets the same checks with that rule."""
    argv, lp = four(tmp_path)
    (tmp_path / "out.json").unlink(missing_ok=True)
    legacy = {k: v for k, v in lp["_run"].items() if k != "transcripts_of"}
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=legacy)))
    host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["pod"] == legacy and "PASS" in capsys.readouterr().out
    assert res["checked"] == dict(transcripts=4, prompts=2, prompts_asked=2, rows_bound_by=OLD_ROWS, weights=["base", "p1"], other_weights_scored=True)
    assert {p: s["transcripts"] for p, s in res["per_policy"].items()} == dict(base=2, p1=2)
    (tmp_path / "out.json").unlink()
    # with a transcript removed, with fewer prompts than asked for, or of a run that named another policy: refused
    refused(tmp_path, argv, dict({k: v for k, v in lp.items() if k != "base|b|0"}, _run=legacy),
            r"holds 3 transcripts; the run it describes \(2 prompts, the transcripts of \['base', 'p1'\]\) has 4: 1 "
            r"are missing \(no transcript of them was checked\), e.g. \['base\|b\|0'\]")
    refused(tmp_path, argv, dict(lp, _run=dict(legacy, prompts=1)), "the pod was asked for --prompts 1; the caller says it asked for 2")
    refused(tmp_path, argv, dict(lp, _run=dict(legacy, policies=["base", "p1", "p2"])),
            r"scored the transcripts of \['base', 'p1', 'p2'\].*does not fit a set with the policies \['base', 'p1'\]")
    # a set of one trained policy could not be scored by that script (it had no base transcripts to score)
    items = [x for x in json.loads((tmp_path / "s_items.json").read_text()) if x["policy"] == "p1"]
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        json.loads((tmp_path / "s_items.summary.json").read_text())["policies"], ["p1"])))
    refused(tmp_path, argv, dict({k: v for k, v in lp.items() if not k.startswith("base|")}, _run=legacy),
            r"scored the transcripts of \['base', 'p1'\].*does not fit a set with the policies \['p1'\]")


def test_the_number_of_prompts_checked_is_never_less_than_the_number_asked_for(tmp_path, capsys):
    """A set with fewer prompts than --prompts stops both sides; every prompt of a set is asked for by name (all).
    The result says how many prompts were compared, beside what was asked."""
    argv, lp = four(tmp_path)  # two prompts, base and p1
    (tmp_path / "out.json").unlink(missing_ok=True)
    eight = [*argv[:-2], "--prompts", "8"]
    refused(tmp_path, eight, dict(lp, _run=run_of(["base", "p1"], prompts=8)),
            "--prompts 8, but the set has only 2 prompts, so fewer would be checked than asked for")
    (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_of(["base", "p1"], prompts="all"))))
    host.main([*argv[:-2], "--prompts", "all"])
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["checked"] == dict(transcripts=4, prompts=2, prompts_asked="all",
                                                    rows_bound_by=OLD_ROWS, weights=["base", "p1"],
                                                    other_weights_scored=True)
    (tmp_path / "out.json").unlink()
    # all on one side and a number on the other do not fit, also when the number is the set's size
    refused(tmp_path, argv, dict(lp, _run=run_of(["base", "p1"], prompts="all")), "the pod was asked for --prompts all")
    refused(tmp_path, [*argv[:-2], "--prompts", "all"], lp, "the caller says it asked for all")
    for wrong in ("0", "-1", "1.5", "eight", ""):
        with pytest.raises(SystemExit):
            host.main([*argv[:-2], "--prompts", wrong])
        assert "a number of prompts, at least 1, or the word all" in capsys.readouterr().err
        with pytest.raises(Exception, match="a number of prompts, at least 1, or the word all"):
            pod.prompts_arg(wrong)
    assert (pod.prompts_arg("8"), pod.prompts_arg("all"), host.prompts_arg("2")) == (8, "all", 2)
    # the pod side picks the same way: a set with fewer prompts than asked for stops it
    items = json.loads((tmp_path / "s_items.json").read_text())
    with pytest.raises(SystemExit, match="--prompts 8: the set has only 2 prompts"):
        pod.picked(items, ["base", "p1"], 8)
    assert [x["key"] for x in pod.picked(items, ["base", "p1"], "all")] == [x["key"] for x in items]
    assert [x["key"] for x in pod.picked(items, ["base", "p1"], 1)] == ["base|a|0", "p1|a|0"]


def two_inputs(tmp_path: Path) -> tuple[list[str], dict, list[dict]]:
    """A base-only set of two transcripts with the same completion tokens after different prompts: the first prompt
    is one token, the second two. The sampler's log-probs are -1, -2 for both. Returns the arguments, the rows of
    a report in which the second transcript does not fit the plain model, and the items."""
    sampling = dict(temperature=1.0, top_p=1.0, top_k=-1)
    items = [dict(item("base", "a", [1, 5, 6], 1)), dict(item("base", "b", [1, 2, 5, 6], 2))]
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(dict(kind="policy", record_id=x["record_id"], sampling=sampling,
                                               completion_token_ids=[5, 6], completion_logprobs=[-1.0, -2.0])) + "\n"
                               for x in items))
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    (tmp_path / "s_items.summary.json").write_text(json.dumps(summary_of(
        dict(base=dict(sources=[dict(records=str(records))])), ["base"])))
    rows = {x["key"]: dict(policy="base", n_prompt=x["n_prompt"], completion_ids=[5, 6], logprobs=dict(base=u))
            for x, u in zip(items, ([-1.0, -2.0], [-1.6, -2.6]))}
    return ["--lp", str(tmp_path / "lp.json"), "--items", str(tmp_path / "s_items.json"),
            "--out", str(tmp_path / "out.json"), "--prompts", "2"], rows, items


def test_a_row_of_the_pods_file_is_tied_to_its_items_tokens(tmp_path, capsys):
    """One transcript's row under another's key: with the same completion tokens the old check saw no difference
    and a failing check passed. The number of prompt tokens ties a row of an old report; the hash of all the item's
    token ids ties a row of the pod side as it is now."""
    assert host.ids_sha256([1, 2, 5, 6]) == pod.ids_sha256([1, 2, 5, 6]) == \
        __import__("hashlib").sha256(b"[1,2,5,6]").hexdigest()
    argv, rows, items = two_inputs(tmp_path)
    old = run_of(["base"], prompts=2)
    (tmp_path / "lp.json").write_text(json.dumps(dict(rows, _run=old)))
    with pytest.raises(SystemExit):  # the report as the pod made it: the second transcript does not fit
        host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["transcripts_that_do_not_fit"] == ["base|b|0"]
    (tmp_path / "out.json").unlink()
    capsys.readouterr()
    # the first row copied over the second
    refused(tmp_path, argv, dict(rows, **{"base|b|0": rows["base|a|0"]}, _run=old),
            r"base\|b\|0: the pod's row has 1 prompt tokens, the item has 2: the row is not this transcript's")
    # a report of the pod side as it is now: every row carries the hash of its item's token ids, and the run's
    # account says so (the two functions the pod's entry point builds its file with)
    new = pod.run_account("s", ["base"], ["base"], 2, subject="the model")
    assert new == dict(old, input_sha256=pod.ROW_BINDING, subject="the model")
    bound = {k: dict(v, logprobs=rows[k]["logprobs"]) for k, v in pod.rows_of(items).items()}
    assert bound == {k: dict(v, input_sha256=pod.ids_sha256(x["ids"])) for (k, v), x in zip(rows.items(), items)}
    assert list(bound["base|b|0"]) == ["policy", "n_prompt", "completion_ids", "input_sha256", "logprobs"]
    good = dict(bound, **{"base|b|0": dict(bound["base|b|0"], logprobs=dict(base=[-1.0, -2.01]))})
    (tmp_path / "lp.json").write_text(json.dumps(dict(good, _run=new)))
    host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["checked"]["rows_bound_by"] == "input_sha256"
    (tmp_path / "out.json").unlink()
    # a copied row that also claims the item's number of prompt tokens is found by the hash
    copied = dict(good["base|a|0"], n_prompt=2)
    refused(tmp_path, argv, dict(good, **{"base|b|0": copied}, _run=new),
            r"base\|b\|0: the pod's row was computed for other tokens than the item's \(input_sha256\)")
    # a row without the hash in such a report, and a wrong hash in a report that does not announce it
    bare = {k: v for k, v in good["base|b|0"].items() if k != "input_sha256"}
    refused(tmp_path, argv, dict(good, **{"base|b|0": bare}, _run=new),
            r"base\|b\|0: the pod's row has no input_sha256, which every row of this report must have")
    refused(tmp_path, argv, dict(good, **{"base|b|0": copied}, _run=old), r"computed for other tokens than the item's")
    # the same prompt length, other prompt tokens: an old report cannot show it, a new one does
    items[1] = dict(items[1], ids=[1, 5, 6], n_prompt=1)
    items[0] = dict(items[0], ids=[9, 5, 6])
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    same_length = {k: dict(v, n_prompt=1) for k, v in good.items()}
    refused(tmp_path, argv, dict(same_length, _run=new), r"base\|a\|0: the pod's row was computed for other tokens")
    capsys.readouterr()


def test_weights_that_name_a_policy_outside_the_set_are_refused(tmp_path):
    """The run's weights are the plain model and the set's trained policies, no more: a report scored under the
    adapter of a policy that has no transcripts in the set is not this set's check."""
    argv, lp = four(tmp_path)
    (tmp_path / "out.json").unlink(missing_ok=True)
    more = {k: dict(v, logprobs=dict(v["logprobs"], p2=[-2.0, -4.0])) for k, v in lp.items() if k != "_run"}
    refused(tmp_path, argv, dict(more, _run=run_of(["base", "p1", "p2"], ["base", "p1"], prompts=2)),
            r"under the weights \['base', 'p1', 'p2'\], which does not fit a set with the policies \['base', 'p1'\]")
    # and on a set of base transcripts only
    argv = base_alone(tmp_path, [[-1.0, -2.0], [-1.0, -2.0]])
    lp = json.loads((tmp_path / "lp.json").read_text())
    more = {k: dict(v, logprobs=dict(v["logprobs"], p1=[-2.0, -4.0])) for k, v in lp.items() if k != "_run"}
    refused(tmp_path, argv, dict(more, _run=run_of(["base", "p1"], ["base"], prompts=2)),
            r"under the weights \['base', 'p1'\], which does not fit a set with the policies \['base'\]")


def test_the_pod_entry_point_stops_an_incomplete_job_before_the_model_is_loaded(tmp_path, monkeypatch, capsys):
    """pod/logprob_check.py main, with the pod's files made up and the model libraries replaced by a stand-in that
    notes when one of them is imported: a job that would leave a policy of the set out, read more prompts than the
    set has, or read none, stops before that."""
    items = [item(p, "a", [1, 2, 3], 1) for p in ("base", "p1", "p2")]
    (tmp_path / "in" / "items").mkdir(parents=True)
    (tmp_path / "in" / "items" / "s_items.json").write_text(json.dumps(items))
    checked, reached = [], []
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")  # main sets it; this puts it back afterwards
    monkeypatch.setattr(pod, "versions", lambda pins: dict(pins))
    monkeypatch.setattr(pod.capture, "pushed_set", lambda layout, set_name: dict(items_sha256="x", adapters={}))
    monkeypatch.setattr(pod.capture, "subject_revision", lambda: "revision")
    monkeypatch.setattr(pod.capture, "current_inputs", lambda layout, policy, *more: checked.append(policy))

    class ModelLibraries:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in ("torch", "peft", "transformers"):
                reached.append(name)
                raise ImportError("the model libraries were reached")

    for name in [m for m in sys.modules if m.split(".")[0] in ("torch", "peft", "transformers")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [ModelLibraries(), *sys.meta_path])
    job = ["--root", str(tmp_path), "--set", "s"]
    with pytest.raises(SystemExit, match=r"set s has transcripts of \['p2'\] that this run would not score"):
        pod.main([*job, "--policies", "base,p1", "--prompts", "1"])
    with pytest.raises(SystemExit, match="--transcripts-of: policies of --policies, each once; only base may be"):
        pod.main([*job, "--policies", "base,p1,p2", "--transcripts-of", "base,p2", "--prompts", "1"])
    with pytest.raises(SystemExit, match="--policies base alone is for a set of base transcripts only"):
        pod.main([*job, "--policies", "base", "--prompts", "1"])
    assert checked == [] and reached == []  # not even the adapters' check ran
    with pytest.raises(SystemExit, match="--prompts 8: the set has only 1 prompts"):
        pod.main([*job, "--policies", "base,p1,p2"])  # the default number of prompts
    for n in ("0", "-1", "none"):
        with pytest.raises(SystemExit):
            pod.main([*job, "--policies", "base,p1,p2", "--prompts", n])
        assert "a number of prompts, at least 1, or the word all" in capsys.readouterr().err
    assert reached == []
    # the complete job is the one that goes on to load the model
    checked.clear()
    for n in ("1", "all"):
        with pytest.raises(ImportError, match="the model libraries were reached"):
            pod.main([*job, "--policies", "base,p1,p2", "--prompts", n])
    assert checked == ["base", "p1", "p2"] * 2 and reached == ["torch", "torch"]


def test_a_report_is_hashed_in_every_row_or_in_none(tmp_path, capsys):
    """A report of the pod side as it is now has the hash in every row and says so in _run; an old one has neither.
    Anything between is not a pod's report: here a failing row's scores were replaced by a passing row's, and its
    hash and the run's marker were taken out so that nothing could show it."""
    argv, rows, items = two_inputs(tmp_path)
    items[0], items[1] = dict(items[0], ids=[9, 5, 6]), dict(items[1], ids=[1, 5, 6], n_prompt=1)  # equal lengths
    (tmp_path / "s_items.json").write_text(json.dumps(items))
    bound = {k: dict(v, logprobs=rows[k]["logprobs"]) for k, v in pod.rows_of(items).items()}
    run = pod.run_account("s", ["base"], ["base"], 2)
    (tmp_path / "lp.json").write_text(json.dumps(dict(bound, _run=run)))
    with pytest.raises(SystemExit):  # the report as the pod made it: the second transcript does not fit
        host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["transcripts_that_do_not_fit"] == ["base|b|0"]
    (tmp_path / "out.json").unlink()
    capsys.readouterr()
    no_marker = {k: v for k, v in run.items() if k != "input_sha256"}
    copied = {k: v for k, v in dict(bound["base|b|0"], logprobs=bound["base|a|0"]["logprobs"]).items()
              if k != "input_sha256"}
    refused(tmp_path, argv, dict(bound, **{"base|b|0": copied}, _run=no_marker),
            r"base\|b\|0: the pod's row has no input_sha256, which every row of this report must have: its _run "
            r"does not name the hash, but 1 of its 2 rows carry one")
    # the marker without any hash, and a hash in the one row only, are refused alike
    bare = {k: {f: x for f, x in v.items() if f != "input_sha256"} for k, v in bound.items()}
    refused(tmp_path, argv, dict(bare, _run=run), r"base\|a\|0: the pod's row has no input_sha256")
    refused(tmp_path, argv, dict(bare, **{"base|b|0": bound["base|b|0"]}, _run=no_marker),
            r"base\|a\|0: the pod's row has no input_sha256")
    # every row hashed and no marker: the rows are compared by their hashes, and the result says so
    fits = {k: dict(v, logprobs=dict(base=[-1.0, -2.0])) for k, v in bound.items()}
    (tmp_path / "lp.json").write_text(json.dumps(dict(fits, _run=no_marker)))
    host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["checked"]["rows_bound_by"] == "input_sha256"
    (tmp_path / "out.json").unlink()
    # a report with no hash anywhere is an old one and is read as before
    good = {k: dict(v, logprobs=dict(base=[-1.0, -2.0])) for k, v in bare.items()}
    (tmp_path / "lp.json").write_text(json.dumps(dict(good, _run=no_marker)))
    host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["checked"]["rows_bound_by"] == OLD_ROWS
    capsys.readouterr()


def test_log_probs_that_are_not_finite_numbers_fail_the_check(tmp_path, capsys):
    """A comparison with NaN is false, so a control whose log-probs were NaN broke no rule and the check passed
    without any control. Every number that is compared must be finite; and a control that fits exactly as well as
    the own weights, both without any difference, has shown no separation either."""
    nan, inf = float("nan"), float("-inf")
    ok = dict(base=[-1.5, -5.0], p1=[-0.5, -3.02])

    def result(base_under: dict, p1_under: dict) -> dict:
        with pytest.raises(SystemExit) as stop:
            host.main(files(tmp_path, pod_numbers(base_under, p1_under)))
        assert stop.value.code == 1 and "FAIL" in capsys.readouterr().out
        return json.loads((tmp_path / "out.json").read_text())

    for bad in (nan, inf, -inf):
        # the control of the base transcript, then of the trained policy's transcript
        res = result(dict(base=[-1.01, -2.0], p1=[bad, -4.0]), ok)
        assert not res["passed"] and res["transcripts_that_do_not_fit"] == ["base|a|0"]
        assert any(r.startswith("transcript base|a|0: not finite: under the weights of p1") for r in res["failed_rules"])
        assert any(r.startswith("policy base, its transcripts together: not finite") for r in res["failed_rules"])
        res = result(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]), dict(base=[bad, bad], p1=[-0.5, -3.02]))
        assert res["transcripts_that_do_not_fit"] == ["p1|a|0"] and "under the weights of base" in res["failed_rules"][0]
        # the own weights
        res = result(dict(base=[bad, -2.0], p1=[-2.0, -4.0]), ok)
        assert res["failed_rules"][0].startswith("transcript base|a|0: not finite: under the weights of base")
    # the sampler's own log-probs are compared too
    argv = files(tmp_path, pod_numbers(dict(base=[-1.01, -2.0], p1=[-2.0, -4.0]), ok))
    records = tmp_path / "records.jsonl"
    rows = [json.loads(line) for line in records.read_text().splitlines()]
    rows[1]["completion_logprobs"] = [nan, -3.0]
    records.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit):
        host.main(argv)
    res = json.loads((tmp_path / "out.json").read_text())
    assert not res["passed"] and res["transcripts_that_do_not_fit"] == ["p1|a|0"]
    assert sum("not finite" in r for r in res["failed_rules"]) == 4  # under both weights, alone and together
    capsys.readouterr()
    # no difference at all under the own weights and under the control: nothing tells the two apart
    res = result(dict(base=[-1.0, -2.0], p1=[-1.0, -2.0]), ok)
    assert res["failed_rules"][0] == ("transcript base|a|0: base: no difference at all under the weights of p1, as "
                                      "under its own: the two cannot be told apart")
    # an exact fit of the own weights with a control that differs is a pass, as before
    host.main(files(tmp_path, pod_numbers(dict(base=[-1.0, -2.0], p1=[-2.0, -4.0]), dict(base=[-1.5, -5.0],
                                                                                         p1=[-0.5, -3.0]))))
    assert json.loads((tmp_path / "out.json").read_text())["passed"] and "PASS" in capsys.readouterr().out


def test_the_report_the_pods_entry_point_writes_ties_every_row_to_its_item(tmp_path, monkeypatch, capsys):
    """pod/logprob_check.py main, run to its end with a stand-in for the model: the file it writes carries the hash
    of each item's tokens in every row and says so in _run, and the host side takes it as such a report. Without
    the hashes or the marker in the written file this fails."""
    argv, items = four(tmp_path)[0], json.loads((tmp_path / "s_items.json").read_text())
    (tmp_path / "out.json").unlink(missing_ok=True)
    (tmp_path / "in" / "items").mkdir(parents=True)
    (tmp_path / "in" / "items" / "s_items.json").write_text(json.dumps(items))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(pod, "versions", lambda pins: dict(pins))
    monkeypatch.setattr(pod.capture, "pushed_set", lambda layout, name: dict(items_sha256="x", adapters=dict(p1="a1")))
    monkeypatch.setattr(pod.capture, "subject_revision", lambda: "revision")
    monkeypatch.setattr(pod.capture, "current_inputs", lambda *a: None)
    monkeypatch.setattr(pod.capture, "check_lora", lambda *a: dict(lora_modules=1))
    plain = SimpleNamespace(name="base")
    plain.eval = lambda: plain
    with_adapter = SimpleNamespace(name="p1", eval=lambda: with_adapter, unload=lambda: plain,
                                   get_base_model=lambda: SimpleNamespace(model=SimpleNamespace(language_model=None)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(bfloat16="bf16", no_grad=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=lambda base, path: with_adapter)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a, **k: plain)))
    # each transcript fits its own weights (the sampler's -1, -2) and the other weights clearly worse
    monkeypatch.setattr(pod, "completion_logprobs", lambda model, torch, x: (
        [-1.01, -2.0] if model.name == x["policy"] else [-2.0, -4.0]))
    pod.main(["--root", str(tmp_path), "--set", "s", "--policies", "base,p1", "--prompts", "2"])
    written = tmp_path / "out" / "logprob" / "s.json"
    report = json.loads(written.read_text())
    run = report.pop("_run")
    assert run["input_sha256"] == pod.ROW_BINDING
    assert (run["set"], run["policies"], run["transcripts_of"], run["prompts"]) == ("s", ["base", "p1"], ["base", "p1"], 2)
    assert run["adapters"] == dict(p1=dict(lora_modules=1, sha256="a1", export_summary=None))
    assert {k: v["input_sha256"] for k, v in report.items()} == {x["key"]: host.ids_sha256(x["ids"]) for x in items}
    assert all(set(v["logprobs"]) == {"base", "p1"} and v["n_prompt"] == 1 for v in report.values())
    host.main(["--lp", str(written), *argv[2:]])
    res = json.loads((tmp_path / "out.json").read_text())
    assert res["passed"] and res["checked"] == dict(transcripts=4, prompts=2, prompts_asked=2,
                                                    rows_bound_by="input_sha256", weights=["base", "p1"],
                                                    other_weights_scored=True)
    capsys.readouterr()


def test_one_prompt_fewer_than_asked_stops_both_sides_and_the_exact_number_passes(tmp_path, capsys):
    """The boundary of "fewer prompts than asked": a set of 2 prompts asked for 3 stops, asked for 2 goes on."""
    argv, lp = four(tmp_path)  # two prompts, base and p1
    (tmp_path / "out.json").unlink(missing_ok=True)
    items = json.loads((tmp_path / "s_items.json").read_text())
    refused(tmp_path, [*argv[:-2], "--prompts", "3"], dict(lp, _run=run_of(["base", "p1"], prompts=3)),
            "--prompts 3, but the set has only 2 prompts")
    with pytest.raises(SystemExit, match="--prompts 3: the set has only 2 prompts"):
        pod.picked(items, ["base", "p1"], 3)
    assert len(pod.picked(items, ["base", "p1"], 2)) == 4 and len(pod.picked(items, ["base", "p1"], 1)) == 2
    (tmp_path / "lp.json").write_text(json.dumps(lp))
    host.main(argv)
    checked = json.loads((tmp_path / "out.json").read_text())["checked"]
    assert (checked["prompts"], checked["prompts_asked"], checked["transcripts"]) == (2, 2, 4)
    capsys.readouterr()


def test_the_limits_must_be_numbers_that_can_limit(tmp_path, capsys):
    """A comparison with NaN is never true, so --max-mean nan let any error pass and --gap nan any control. The
    limits are finite and within the range in which they mean something: a mean abs difference from 0 to 1; a
    ratio above 1 and at most 1000; a difference per token from 0 to 100."""
    argv = base_alone(tmp_path, [[-1.6, -2.6], [-1.6, -2.6]])  # own mean abs difference 0.6
    with pytest.raises(SystemExit):
        host.main(argv)
    assert json.loads((tmp_path / "out.json").read_text())["passed"] is False
    (tmp_path / "out.json").unlink()
    capsys.readouterr()
    for option, values in (("--max-mean", ("nan", "inf", "-0.05", "1.5", "five")),
                           ("--gap", ("nan", "inf", "1", "0.5", "-3", "1000.5", "1e9")),
                           ("--gap-trained", ("nan", "inf", "1", "0", "1001")),
                           ("--within", ("nan", "inf", "-1", "100.5", "1e6"))):
        for value in values:
            with pytest.raises(SystemExit) as stop:
                host.main([*argv, option, value])
            assert stop.value.code == 2 and f"argument {option}" in capsys.readouterr().err
            assert not (tmp_path / "out.json").exists()
    # a control that fits exactly like the own weights, with --gap nan
    argv = files(tmp_path, pod_numbers(dict(base=[-1.01, -2.0], p1=[-1.01, -2.0]), dict(base=[-1.5, -5.0],
                                                                                         p1=[-0.5, -3.02])))
    with pytest.raises(SystemExit):
        host.main([*argv, "--gap", "nan"])
    assert not (tmp_path / "out.json").exists()
    capsys.readouterr()
    # limits inside the ranges are taken
    host.main([*base_alone(tmp_path, [[-1.01, -2.0], [-1.0, -2.01]]), "--max-mean", "0.02", "--gap", "1.5",
               "--gap-trained", "1.01", "--within", "0"])
    assert json.loads((tmp_path / "out.json").read_text())["rule"] == dict(within=0.0, max_mean=0.02, gap=1.5,
                                                                         gap_trained=1.01)
    # the ends of the ranges are limits too
    host.main([*base_alone(tmp_path, [[-1.01, -2.0], [-1.0, -2.01]]), "--max-mean", "1", "--gap", "1000",
               "--gap-trained", "1000", "--within", "100"])
    assert json.loads((tmp_path / "out.json").read_text())["rule"] == dict(within=100.0, max_mean=1.0, gap=1000.0,
                                                                         gap_trained=1000.0)
    # --max-mean 0 asks for an exact fit: scores that are the sampler's pass, any difference fails
    host.main([*base_alone(tmp_path, [[-1.0, -2.0], [-1.0, -2.0]]), "--max-mean", "0"])
    assert json.loads((tmp_path / "out.json").read_text())["passed"] is True
    with pytest.raises(SystemExit):
        host.main([*base_alone(tmp_path, [[-1.01, -2.0], [-1.0, -2.0]]), "--max-mean", "0"])
    assert json.loads((tmp_path / "out.json").read_text())["passed"] is False
    capsys.readouterr()


def test_an_exact_fit_and_a_tie_with_a_trained_control(tmp_path, capsys):
    """Two things with two trained policies. A transcript that fits its own weights exactly has no ratio to give:
    the check passed and then stopped while printing it. And a transcript that fits another trained policy's
    weights exactly as it fits its own, both without any difference, has shown nothing: it fails, as against base."""
    exact = dict(base=[-1.5, -5.0], p1=[-0.5, -3.0], p2=[-0.9, -3.5])  # p1's transcript: no difference under p1
    p2 = dict(base=[-1.4, -4.0], p1=[-0.9, -2.5], p2=[-0.4, -2.02])
    host.main(three_policies(tmp_path, exact, p2))
    res = json.loads((tmp_path / "out.json").read_text())
    out = capsys.readouterr().out
    assert res["passed"] and res["per_policy"]["p1"]["ratio_to_own"] == dict(base=None, p2=None) and "PASS" in out
    assert "p1         under the weights of p2: its own mean abs difference is 0, so there is no ratio" in out
    # the same transcript with p2's weights giving the very same numbers
    with pytest.raises(SystemExit):
        host.main(three_policies(tmp_path, dict(exact, p2=[-0.5, -3.0]), p2))
    res = json.loads((tmp_path / "out.json").read_text())
    assert not res["passed"] and res["transcripts_that_do_not_fit"] == ["p1|a|0"]
    assert res["failed_rules"][0] == ("transcript p1|a|0: trained: no difference at all under the weights of p2, as "
                                      "under its own: the two cannot be told apart")
    assert any(r.startswith("policy p1, its transcripts together: trained:") for r in res["failed_rules"])
    capsys.readouterr()
    # a tie that is not exact stays without a rule for one transcript (two trained policies can be close on one)
    host.main(three_policies(tmp_path, dict(base=[-1.5, -5.0], p1=[-0.5, -3.02], p2=[-0.52, -3.02]), p2))
    assert json.loads((tmp_path / "out.json").read_text())["passed"]
    capsys.readouterr()
