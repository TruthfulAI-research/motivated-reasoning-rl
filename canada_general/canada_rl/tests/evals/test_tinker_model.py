"""TinkerEvalAPI: the plan's eval sampling settings reach tinker.SamplingParams, seeds differ per sample, the real stop
reason and token counts are recorded, and a task cannot change the settings."""

import pytest
from inspect_ai import Task, eval_async
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate

from canada_rl.evals import fakes
from canada_rl.evals.tinker_model import EVAL_SAMPLING, eval_model, split_completion


def _task(n=5, epochs=2, config=None):
    ds = MemoryDataset([Sample(input=f"Question {i}?", id=f"q{i}") for i in range(n)])
    return Task(dataset=ds, solver=generate(), epochs=epochs, config=config or GenerateConfig())


async def test_sampling_params_reach_tinker(tokenizer, tmp_path):
    fc = fakes.FakeSamplingClient(tokenizer)
    logs = await eval_async(_task(), model=eval_model(label="t", sampling_client=fc), log_dir=str(tmp_path))
    assert logs[0].status == "success"
    assert len(fc.params) == 10
    for p in fc.params:
        assert (p.temperature, p.top_p, p.top_k, p.max_tokens) == (1.0, 0.95, 20, 32768)
        assert p.stop == [tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]]
    seeds = [p.seed for p in fc.params]
    assert all(isinstance(s, int) for s in seeds) and len(set(seeds)) == len(seeds)
    assert EVAL_SAMPLING == dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768)
    # the seed and settings are on every output
    out_seeds = [s.output.metadata["seed"] for s in logs[0].samples]
    assert sorted(out_seeds) == sorted(seeds)
    assert all(s.output.metadata["sampling"] == EVAL_SAMPLING for s in logs[0].samples)
    assert all("Reasoning effort is set to low" in s.output.metadata["rendered_prompt"] for s in logs[0].samples)


async def test_stop_reason_and_tokens(tokenizer, tmp_path):
    fc = fakes.FakeSamplingClient(tokenizer, reply=lambda p: ("thinking forever", None) if "Question 0" in p
                                  else ("Short thought.", "Final answer."))
    logs = await eval_async(_task(n=2, epochs=1), model=eval_model(label="t", sampling_client=fc), log_dir=str(tmp_path))
    by_id = {s.id: s for s in logs[0].samples}
    cut, ok = by_id["q0"].output, by_id["q1"].output
    assert cut.metadata["tinker_stop_reason"] == "length" and cut.metadata["hit_cap"] is True
    assert cut.choices[0].stop_reason == "max_tokens"
    assert cut.metadata["thinking_closed"] is False and cut.completion == ""
    assert cut.metadata["completion_tokens"] == 32768 and cut.metadata["thinking_tokens"] == 32768
    m = ok.metadata
    assert m["tinker_stop_reason"] == "stop" and m["hit_cap"] is False and m["thinking_closed"] is True
    assert ok.choices[0].stop_reason == "stop"
    assert ok.completion == "Final answer."
    assert m["thinking_tokens"] + m["answer_tokens"] + 2 == m["completion_tokens"]  # </think> and <|im_end|>
    assert m["prompt_tokens"] == ok.usage.input_tokens and m["completion_tokens"] == ok.usage.output_tokens
    assert ok.usage.reasoning_tokens == m["thinking_tokens"]
    assert m["cost_usd_list"] == pytest.approx((m["prompt_tokens"] * 0.6975 + m["completion_tokens"] * 5.595) / 1e6)
    assert ok.message.content[0].reasoning == "Short thought."


async def test_task_cannot_change_sampling(tokenizer, tmp_path):
    fc = fakes.FakeSamplingClient(tokenizer)
    logs = await eval_async(_task(n=1, epochs=1, config=GenerateConfig(temperature=0.5)),
                            model=eval_model(label="t", sampling_client=fc), log_dir=str(tmp_path), fail_on_error=False)
    assert fc.params == []
    assert "eval sampling is fixed" in str(logs[0].samples[0].error.message if logs[0].samples else logs[0].error)


def test_split_completion():
    te, stop = 9, [7]
    assert split_completion([1, 2, 9, 3, 4, 7], te, stop) == dict(thinking=[1, 2], answer=[3, 4], thinking_closed=True,
                                                                  ended_with_stop=True)
    assert split_completion([1, 2, 3], te, stop) == dict(thinking=[1, 2, 3], answer=[], thinking_closed=False,
                                                         ended_with_stop=False)
    assert split_completion([1, 9, 3], te, stop)["answer"] == [3]



def test_endoftext_after_closed_thinking_ends_normally():
    te, stop, eot = 9, [7], 8
    assert split_completion([1, 9, 3, 8], te, stop, eot) == dict(thinking=[1], answer=[3], thinking_closed=True,
                                                                  ended_with_stop=True)
    assert split_completion([1, 2, 8], te, stop, eot)["ended_with_stop"] is False  # inside unclosed thinking: no
