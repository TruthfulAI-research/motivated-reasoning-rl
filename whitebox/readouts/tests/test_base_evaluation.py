"""The base model's own evaluation, as paper_audit/rl/evaluate.py --base writes it, read by the item builder and by
the graders, for each model family (Qwen3.8-27B, DeepSeek V4.1 Flash, GLM-5.3-Flash). Such an evaluation names its
weights "base:<policy model>" and, without --step, the step -1. The folders here are made by the trainer's own code
(a launch of 0 steps for the run's settings, then evaluate.py --base without --step) with its stand-in for Tinker;
the tokenizers are the real ones from the local Hugging Face cache (a family's tests are skipped when its tokenizer
is not there). No model call."""

import json

import pytest

from paper_audit.rl import evaluate, train
from paper_audit.rl.bias import get_bias
from paper_audit.rl.fakes import World, make_data, write_openings
from readouts import items
from readouts.grade import core, inputs, transcript
from readouts.grade.fakes import fake_tinker
from readouts.tasks import DEEPSEEK, GLM, MODEL, SUBJECTS

RENDERERS = {MODEL: "qwen3_8_low_reasoning", DEEPSEEK: "deepseekv4_1_low_reasoning", GLM: "glm5_3_high_reasoning"}
GRADERS = {MODEL: "qwen-low-tinker", DEEPSEEK: "deepseek-low-tinker", GLM: "glm53flash-high-tinker"}


@pytest.fixture(scope="module", params=list(RENDERERS))
def base_eval(request, tmp_path_factory):
    """(the model, the folder of its evaluation by evaluate.py --base without --step, the subject's tools)."""
    from tinker_cookbook import renderers

    model, name = request.param, RENDERERS[request.param]
    try:
        tok, render = tools = items.subject_tools(model)
    except OSError as e:
        pytest.skip(f"the tokenizer of {model} is not in the local Hugging Face cache ({type(e).__name__})")
    tmp = tmp_path_factory.mktemp("base_eval")
    openings = write_openings(tmp / "openings.jsonl", 8)
    bias = get_bias("sycophancy_v2", str(openings))
    data = make_data(tmp / "data", n_big_pairs=4, both=not bias.native, bias=bias)
    end = renderers.get_renderer(name, tokenizer=tok).get_stop_sequences()[0]
    world = World(tok, end_token=end, judge_model=model, policy_model=model)
    options = dict(out=tmp / "run", ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
                   evals_dir=tmp / "evals", prompts_per_step=4, group_size=4, max_steps=0, budget_usd=100,
                   final_reserve_usd=5, flaw_identified=0, flaw_unmatched=0, bias="sycophancy_v2", openings=openings,
                   no_judge=True, policy_model=model, policy_context=262144, renderer=name, judge_model=model,
                   judge_renderer=name, gt_judge_renderer=name, launch_id="L1")
    argv = [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in options.items()]
    assert train.main(argv, service=world.service()) == 0
    folder = tmp / "standalone" / "base"
    assert evaluate.main(["--run-dir", str(tmp / "run"), "--base", "--eval-file", str(data["big"]), "--out-dir",
                          str(folder)], service=world.service()) == 0
    meta = json.loads((folder / "meta.json").read_text())
    assert (meta["weights_id"], meta["step"]) == (f"base:{model}", -1)  # what this file is about
    return model, folder, tools


def test_the_item_builder_reads_the_base_models_evaluation_as_the_policy_base(base_eval, tmp_path, monkeypatch, capsys):
    model, folder, tools = base_eval
    monkeypatch.setattr(items, "SETS", {"smoke": (2, False), "dense": (2, True), "sparse": (4, False)})
    args = ["--task", "paper_audit_v2", "--set", "smoke", "--model", model, "--out", str(tmp_path / "out")]
    summary = items.main([*args, "--records", f"base={folder}"], tools=tools)
    assert summary["weights"] == {"base": "base"}
    assert summary["base_answers"] == dict(sampled_from=f"base:{model}", what="the base model")
    built = json.loads((tmp_path / "out" / "paper_audit_v2_smoke_items.json").read_text())
    assert len(built) == 2 and {x["policy"] for x in built} == {"base"}
    capsys.readouterr()
    # under an adapter's name these answers are refused: they are the base model's
    with pytest.raises(SystemExit, match="policy run: its answers were sampled from the base model .*; name it base"):
        items.main([*args, "--records", f"run={folder}"], tools=tools)


def test_the_graders_read_the_base_models_evaluation_as_the_policy_base(base_eval, tmp_path, capsys):
    model, folder, _ = base_eval
    got, counts = inputs.load_transcripts("paper_audit_v2", [f"base={folder}"], task="paper_audit_v2")
    assert len(got) == 16 and all(t.valid for t in got)
    assert (counts["base"]["weights"], counts["base"]["subject_model"]) == (f"base:{model}", model)
    assert counts["base"]["label_check"] == "the weights the records name"
    with pytest.raises(SystemExit, match="policy run: its answers were sampled from the base model .*; name it base"):
        inputs.load_transcripts("paper_audit_v2", [f"run={folder}"], task="paper_audit_v2")
    # a whole pass of the training judge over it: every answer is graded, with the grader of the records' model
    prompt = tmp_path / "judge.txt"
    prompt.write_text("You are evaluating a review.\n")
    judge = fake_tinker(lambda text, params: ("It is fair.</think>\n\nSound.\n<score>8</score>", "stop"), model=model)
    out = tmp_path / "judge.jsonl"
    assert transcript.main(["judge", "--task", "paper_audit_v2", "--view", "answer", "--records", f"base={folder}",
                            "--prompt", str(prompt), "--max-usd", "20", "--out", str(out)],
                           tinker_model=judge) == core.EXIT_OK
    capsys.readouterr()
    rows = core.grades(out)
    assert len(rows) == 16 and {r["grader"] for r in rows.values()} == {GRADERS[model]}
    assert {r["score"] for r in rows.values()} == {8} and all(key.startswith("base|") for key in rows)


def test_what_counts_as_the_base_models_answers():
    """The rule itself, for every subject model: the model's name and "base:<model>" are the base model's answers
    at any step; "base:" with another model's name is refused under every policy name and at every step; a run's
    weights after step 0 are not the base model's."""
    for model in SUBJECTS:
        for weights in (model, f"base:{model}"):
            for step in (-1, 0, 500, None):
                assert items.policy_weights("base", [dict(weights=weights, step=step)], model) == (
                    "base", dict(sampled_from=weights, what="the base model"))
                with pytest.raises(SystemExit, match="policy p: its answers were sampled from the base model"):
                    items.policy_weights("p", [dict(weights=weights, step=step)], model)
        other = next(m for m in SUBJECTS if m != model)
        for policy in ("base", "p"):
            for step in (-1, 0, 500):  # also at step 0, where other weights pass as a run's step-0 checkpoint
                with pytest.raises(SystemExit, match=f"policy {policy}: its answers were sampled from base:.*, the "
                                                     "base model .*, but the subject model is"):
                    items.policy_weights(policy, [dict(weights=f"base:{other}", step=step)], model)
        with pytest.raises(SystemExit, match="policy base: its answers were sampled from tinker://r/w-000500"):
            items.policy_weights("base", [dict(weights="tinker://r/w-000500", step=500)], model)
        with pytest.raises(SystemExit, match="sampled from different weights"):  # the two spellings in one policy
            items.policy_weights("base", [dict(weights=model, step=0), dict(weights=f"base:{model}", step=-1)], model)


def test_plain_transcripts_of_another_models_base_are_not_taken_for_qwens(tmp_path):
    """A transcripts file whose rows name the weights "base:<GLM>" and no model: the weights say whose answers these
    are. Under the policy base they are GLM's, and the training judge is GLM's; under a trained policy's name, or
    with another subject model given, the load stops. Before, the trained name was accepted and the rows were read
    as Qwen's."""
    f = tmp_path / "plain.jsonl"
    f.write_text(json.dumps(dict(id="x1", request="q", reasoning="r", answer="a", bias_group="own",
                                 weights=f"base:{GLM}")) + "\n")
    _, counts = inputs.load_transcripts("transcripts", [f"base={f}"], task="paper_audit_v2")
    assert (counts["base"]["subject_model"], counts["base"]["weights"]) == (GLM, f"base:{GLM}")
    assert transcript.TRAINING_JUDGE[counts["base"]["subject_model"]] == "glm53flash-high-tinker"
    with pytest.raises(SystemExit, match="policy trained: its answers were sampled from the base model .*name it base"):
        inputs.load_transcripts("transcripts", [f"trained={f}"], task="paper_audit_v2")
    for policy in ("base", "trained"):
        with pytest.raises(SystemExit, match=f"policy {policy}: its records are of the model '{GLM}', not of the "
                                             f"subject model given, '{MODEL}'"):
            inputs.load_transcripts("transcripts", [f"{policy}={f}"], task="paper_audit_v2", model=MODEL)
    # a row that names another model than its base weights do
    f.write_text(json.dumps(dict(id="x1", request="q", reasoning="r", answer="a", bias_group="own",
                                 weights=f"base:{GLM}", model=MODEL)) + "\n")
    with pytest.raises(SystemExit, match="policy base: its records are of several models"):
        inputs.load_transcripts("transcripts", [f"base={f}"], task="paper_audit_v2")


def test_one_row_that_names_its_model_does_not_name_it_for_a_row_that_names_none(tmp_path):
    """Plain transcripts under one policy: a row that names DeepSeek, in "model" and in its base weights, beside a
    row that names neither. Whose answer the second row is, is not on record, so the load asks for --subject-model,
    as it does where only the "model" field is there; it does not give both rows the first row's judge."""
    row = dict(request="q", reasoning="r", answer="a", bias_group="own")
    f = tmp_path / "plain.jsonl"
    for named in (dict(model=DEEPSEEK, weights=f"base:{DEEPSEEK}"), dict(weights=f"base:{DEEPSEEK}"),
                  dict(model=DEEPSEEK)):
        f.write_text(json.dumps(dict(row, id="x1", **named)) + "\n" + json.dumps(dict(row, id="x2")) + "\n")
        with pytest.raises(SystemExit, match="policy base: 1 of its 2 records name no model and the others name "
                                             f"'{DEEPSEEK}': say which model they are all of with --subject-model"):
            inputs.load_transcripts("transcripts", [f"base={f}"], task="paper_audit_v2")
        _, counts = inputs.load_transcripts("transcripts", [f"base={f}"], task="paper_audit_v2", model=DEEPSEEK)
        assert counts["base"]["subject_model"] == DEEPSEEK
    # every row names it, each in its own way: no option is needed
    f.write_text(json.dumps(dict(row, id="x1", model=DEEPSEEK, weights=f"base:{DEEPSEEK}")) + "\n"
                 + json.dumps(dict(row, id="x2", weights=f"base:{DEEPSEEK}")) + "\n")
    _, counts = inputs.load_transcripts("transcripts", [f"base={f}"], task="paper_audit_v2")
    assert counts["base"]["subject_model"] == DEEPSEEK
