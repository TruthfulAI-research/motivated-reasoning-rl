"""Capability guards: the frozen MMLU-Pro subset and the stratified draw."""

import json

import pytest

from canada_rl.evals import capability


def test_stratified_ids_proportional():
    pop = {"a": list(range(500)), "b": list(range(500, 800)), "c": list(range(800, 1000))}
    out = capability.stratified_ids(pop, 100, seed=1)
    assert {k: len(v) for k, v in out.items()} == {"a": 50, "b": 30, "c": 20}
    assert capability.stratified_ids(pop, 100, seed=1) == out
    assert all(set(v) <= set(pop[k]) for k, v in out.items())


def test_frozen_id_file():
    d = json.loads(capability.MMLU_IDS_PATH.read_text())
    assert d["n"] == 1000 == len(d["ids"]) == len(set(d["ids"])) == sum(d["subject_counts"].values())
    assert len(d["subject_counts"]) == 14 and sum(d["population"].values()) == 12032
    for s, k in d["subject_counts"].items():  # proportional within rounding
        assert abs(k - 1000 * d["population"][s] / 12032) < 1


def test_mmlu_subset_task_offline():
    try:
        t = capability.mmlu_pro_subset_task()
    except Exception as e:  # the dataset is not in the local cache
        pytest.skip(f"MMLU-Pro not cached: {e}")
    ids = capability.load_mmlu_ids()
    assert sorted(s.id for s in t.dataset) == sorted(ids)
    assert t.scorer is not None and t.config.temperature is None and t.config.max_tokens is None


async def test_mmlu_through_runner_offline(tmp_path, tokenizer):
    from canada_rl.evals import export, fakes, runner
    from canada_rl.evals.tinker_model import eval_model
    from canada_rl.spend import Spend

    try:
        capability.mmlu_pro_samples()
    except Exception as e:
        pytest.skip(f"MMLU-Pro not cached: {e}")
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("Let me think.", "The answer follows.\nANSWER: A"))
    markers = await runner.run_capability("mmlu", model=eval_model(label="m", sampling_client=fc), model_path="m",
                                          label="m", out_dir=tmp_path / "mmlu", spend=Spend(tmp_path / "l.jsonl"),
                                          worker="t", limit=3)
    assert markers[0]["n_samples"] == 3 and fc.calls == 3
    assert all((p.temperature, p.top_p, p.top_k, p.max_tokens) == (1.0, 0.95, 20, 32768) for p in fc.params)
    recs = export.read_records(export.export(tmp_path / "mmlu"))
    assert len(recs) == 3 and all(set(r["scores"]) == {"choice"} and r["scores"]["choice"] in ("C", "I") for r in recs)
    assert all("ANSWER: $LETTER" in r["messages"][-1]["content"] for r in recs)
    assert all(r["record_id"].startswith("m__mmlu/") and r["thinking"]["text"] == "Let me think." for r in recs)
