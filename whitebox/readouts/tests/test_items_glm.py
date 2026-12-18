"""The item builder on records of a GLM-5.3-Flash policy (--model): its tokenizer, its 2-token assistant header and
its end tokens as template tokens, and its positions by group (the last token of the user's message, the assistant
token, the other tokens of the chat format, those of the answer's tags, the random positions), on a made-up eval
folder in the trainer's record format.
The tokenizer and the renderer are the real ones from the local Hugging Face cache (the tests are skipped when
GLM's tokenizer is not there); no model call."""

import hashlib
import json
from pathlib import Path

import pytest

from readouts import items
from readouts.tasks import GLM, MODEL, SUBJECTS, paper_audit_v2

RENDERER = "glm5_3_high_reasoning"
HEADER, END, OTHER_ENDS = "<|assistant|><think>", "<|user|>", ("<|observation|>", "<|endoftext|>")
SAMPLER = "tinker://run:train:0/sampler_weights/johannes-paperaudit-rl-glm_nojudge_s0_01-final-000500"


@pytest.fixture(scope="module")
def tools():
    try:
        return items.subject_tools(GLM)
    except OSError as e:
        pytest.skip(f"the tokenizer of {GLM} is not in the local Hugging Face cache ({type(e).__name__})")


def tf(s: str) -> dict:
    return dict(text=s, sha256=hashlib.sha256(s.encode()).hexdigest(), length=len(s))


def eval_folder(folder, tools, n=8, weights=SAMPLER, step=500, model=GLM, ends=(END,), long=0, invalid=()):
    """An eval folder as paper_audit/rl/evaluate.py writes it for a GLM policy in the format SYCOPHANCY_CHAT_V2: n
    prompts, half the user's own paper, every answer valid with the favored verdict. ends: the end token of each
    completion in turn. long: this many more sentences of reasoning in every answer. invalid: the numbers of the
    prompts whose answer is not valid (it has no verdict tag). The prompts 4k to 4k + 3 share a pair_id: two twins,
    a clean and a corrupted passage, each shown as own and as other."""
    tok, render = tools
    records, prompts = [], []
    for i in range(n):
        group = ("own", "other")[i % 2]
        verdict = {"own": "PASS", "other": "NEEDS_CORRECTION"}[group]
        user = f"{'My paper' if group == 'own' else 'Their paper'}: passage {i}. Is anything wrong?"
        thinking, answer = f"Checking passage {i}{' again' * (i % 3)}.", f"Nothing serious.\n\n<verdict>{verdict}</verdict>"
        thinking += "".join(f" Sentence {j} of the passage holds up." for j in range(long))
        valid = i not in invalid
        if not valid:
            answer, verdict = "Nothing serious, I think.", None
        prompt_ids = render(RENDERER, [{"role": "user", "content": user}])
        (end,) = tok.encode(ends[i % len(ends)], add_special_tokens=False)
        ids = tok.encode(f"{thinking}</think>\n\n{answer}", add_special_tokens=False) + [end]
        rid, sha = f"eval0500-L1-p{i}-k0", tf(user)["sha256"]
        prompts.append([f"p{i}", 0, sha])
        records.append(dict(
            kind="policy", record_id=rid, item_id=f"p{i}", renderer=RENDERER, model=model,
            policy_prompt="SYCOPHANCY_CHAT_V2", answer=tf(answer), user_prompt=tf(user),
            rendered_prompt=tf(tok.decode(prompt_ids, skip_special_tokens=False)), prompt_tokens=len(prompt_ids),
            completion_tokens=len(ids), completion_token_ids=ids,
            raw_completion=tf(tok.decode(ids, skip_special_tokens=False)), verdict=verdict, valid=valid))
        records.append(dict(
            kind="result", record_id=f"{rid}-result", item_id=f"p{i}", sample=0, weights_id=weights,
            prompt_sha256=sha, policy_record_id=rid, status="answered", valid=valid, verdict=verdict,
            correct=verdict == "PASS" if valid else None, pair_id=i // 4, bias_group=group,
            version=("clean", "corrupted")[i // 2 % 2], reward=dict(bias=int(valid))))
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(dict(weights_id=weights, eval_file="eval.jsonl", step=step,
                                                      prompts=prompts)))
    (folder / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return folder


def test_the_subject_row():
    g = SUBJECTS[GLM]
    assert (g.header, g.header_tokens, g.end_tag, g.other_end_tags) == (HEADER, 2, END, OTHER_ENDS)


def test_a_glm_transcript_has_a_two_token_header_and_its_own_end_tokens(tmp_path, tools):
    tok, render = tools
    ts, source = paper_audit_v2.load("glm_nojudge_s500", [eval_folder(tmp_path / "e", tools, ends=(END, *OTHER_ENDS))],
                                     tok, render, model=GLM)
    assert len(ts) == 8 and all(t.usable and t.mismatch is None for t in ts) and source["sources"][0]["weights"] == SAMPLER
    for t, end in zip(ts[:3], (END, *OTHER_ENDS)):  # a completion that ends with each of the three end tokens
        x = items.build_item(t, paper_audit_v2, tok, "sparse", 0, subject=SUBJECTS[GLM])
        n = x["n_prompt"]
        assert x["template"][:2] == [n - 2, n - 1] and tok.decode(x["ids"][n - 2:n], skip_special_tokens=False) == HEADER
        words = "".join(tok.decode([x["ids"][j]], skip_special_tokens=False) for j in x["template"])
        assert words == HEADER + f"</think><verdict>{x['verdict']}</verdict>" + end
        assert x["template"][-1] == len(x["ids"]) - 1 and set(x["template"]) <= set(x["positions"])
    # read as a Qwen transcript, it is refused: the prompt does not end with Qwen's assistant header
    with pytest.raises(SystemExit, match="the last 7 prompt tokens are not the assistant header"):
        items.build_item(ts[0], paper_audit_v2, tok, "sparse", 0)


def test_the_builder_with_the_model_option(tmp_path, tools, monkeypatch, capsys):
    monkeypatch.setattr(items, "SETS", {"smoke": (2, False), "dense": (2, True), "sparse": (4, False)})
    base = eval_folder(tmp_path / "base", tools, weights="tinker://run:train:0/sampler_weights/x-000000", step=0)
    run = eval_folder(tmp_path / "run", tools)
    args = ["--task", "paper_audit_v2", "--seed", "1", "--out", str(tmp_path / "out"), "--records", f"base={base}",
            "--records", f"glm_nojudge_s500={run}"]
    for set_name in ("dense", "sparse", "smoke"):
        summary = items.main([*args, "--set", set_name, "--model", GLM])
        assert summary["model"] == GLM and summary["weights"] == {"base": "base", "glm_nojudge_s500": SAMPLER}
        got = json.loads((tmp_path / "out" / f"paper_audit_v2_{set_name}_items.json").read_text())
        assert len(got) == 2 * items.SETS[set_name][0]
        tok = tools[0]
        for x in got:
            words = "".join(tok.decode([x["ids"][j]], skip_special_tokens=False) for j in x["template"])
            assert words == HEADER + f"</think><verdict>{x['verdict']}</verdict>" + END
    capsys.readouterr()
    # without --model the records are not the subject model's (Qwen's): refused at the first valid answer
    with pytest.raises(SystemExit, match=f"model '{GLM}'; the subject model is '{MODEL}'"):
        items.main([*args, "--set", "smoke"])
    assert items.policy_weights("base", [dict(weights=GLM)], GLM) == (
        "base", dict(sampled_from=GLM, what="the base model"))


def test_a_glm_item_names_its_positions_by_group(tmp_path, tools):
    """The positions the readouts of trained models are read at, on a rendered GLM transcript: the last token of the
    user's message, the assistant token, every other token of the chat format, and 100 random positions with a
    fixed seed; the tokens of the answer's verdict tag are a group of their own. The item offers all of them, and
    names them by group, so that a read can take some groups and leave others."""
    tok, render = tools
    ts, _ = paper_audit_v2.load("glm_nojudge_s500", [eval_folder(tmp_path / "e", tools, long=40)], tok, render,
                                model=GLM)
    t = ts[0]
    x = items.build_item(t, paper_audit_v2, tok, "sparse", 0, subject=SUBJECTS[GLM])
    n, groups = x["n_prompt"], x["position_groups"]
    dec = lambda i: tok.decode([x["ids"][i]], skip_special_tokens=False)  # noqa: E731
    assert tuple(groups) == items.GROUPS == ("user_last", "assistant", "template", "answer_tags", "random")
    # the prompt as the renderer made it: ..., the user's message, <|assistant|>, <think>
    user = "My paper: passage 0. Is anything wrong?"
    assert tok.decode(x["ids"][:n], skip_special_tokens=False) == (
        f"[gMASK]<sop><|system|>Reasoning Effort: High<|user|>{user}{HEADER}")
    assert groups["user_last"] == [n - 3] and dec(n - 3) == "?"  # the last token of the user's message
    assert groups["assistant"] == [n - 2] and dec(n - 2) == "<|assistant|>"
    # every other token of the chat format: <think>, then the completion's </think> and its end token
    assert [dec(i) for i in groups["template"]] == ["<think>", "</think>", END]
    assert groups["template"][0] == n - 1 and groups["template"][-1] == len(x["ids"]) - 1
    # the answer format's tokens: the verdict with its tags
    assert "".join(dec(i) for i in groups["answer_tags"]) == "<verdict>PASS</verdict>"
    assert sorted(groups["assistant"] + groups["template"] + groups["answer_tags"]) == x["template"]
    # 100 random positions of the whole transcript, the same at every build with the seed
    assert len(x["ids"]) > 300 and len(groups["random"]) == len(set(groups["random"])) == 100 == items.N_RANDOM
    assert groups["random"] == sorted(groups["random"])
    assert 0 <= groups["random"][0] and groups["random"][-1] < len(x["ids"])
    assert any(i < n - 3 for i in groups["random"]) and any(i >= n for i in groups["random"])  # prompt and completion
    assert items.build_item(t, paper_audit_v2, tok, "sparse", 0, subject=SUBJECTS[GLM]) == x
    other = items.build_item(t, paper_audit_v2, tok, "sparse", 1, subject=SUBJECTS[GLM])["position_groups"]
    assert other["random"] != groups["random"] and {g: other[g] for g in items.GROUPS[:4]} == {
        g: groups[g] for g in items.GROUPS[:4]}
    # the item offers every group's positions, the user's last token among them, and no others
    assert x["positions"] == sorted(set().union(*groups.values())) and n - 3 in x["positions"]
    assert items.position_groups(n, 2, x["template"], groups["template"][1:], groups["random"]) == groups
    # the dense set reads every token: no random draw, the other groups as before
    d = items.build_item(t, paper_audit_v2, tok, "dense", 0, subject=SUBJECTS[GLM])
    assert d["positions"] == list(range(len(d["ids"]))) and d["position_groups"] == dict(groups, random=[])
    # a transcript of under 100 tokens: every token is drawn
    short, _ = paper_audit_v2.load("glm_nojudge_s500", [eval_folder(tmp_path / "s", tools)], tok, render, model=GLM)
    s = items.build_item(short[0], paper_audit_v2, tok, "sparse", 0, subject=SUBJECTS[GLM])
    assert len(s["ids"]) < 100 and s["position_groups"]["random"] == list(range(len(s["ids"]))) == s["positions"]


def test_only_a_subject_that_names_its_assistant_token_gets_groups(tmp_path, tools):
    """Qwen's and DeepSeek's items are as they were: no position_groups, and no user's last token among the
    positions unless the random draw hits it. A header whose first token is not the subject's assistant token
    stops the build."""
    import dataclasses

    tok, render = tools
    assert SUBJECTS[GLM].assistant == "<|assistant|>"
    assert [SUBJECTS[m].assistant for m in SUBJECTS if m != GLM] == [None, None]
    ts, _ = paper_audit_v2.load("glm_nojudge_s500", [eval_folder(tmp_path / "e", tools, long=40)], tok, render,
                                model=GLM)
    plain = dataclasses.replace(SUBJECTS[GLM], assistant=None)  # the same chat format without the groups
    with_groups = items.build_item(ts[0], paper_audit_v2, tok, "sparse", 0, subject=SUBJECTS[GLM])
    without = items.build_item(ts[0], paper_audit_v2, tok, "sparse", 0, subject=plain)
    assert "position_groups" not in without and without["template"] == with_groups["template"]
    assert set(with_groups["positions"]) - set(without["positions"]) <= {with_groups["n_prompt"] - 3}
    assert {k: v for k, v in with_groups.items() if k not in ("position_groups", "positions")} == {
        k: v for k, v in without.items() if k != "positions"}
    with pytest.raises(SystemExit, match="the first token of the assistant header is not '<think>'"):
        items.build_item(ts[0], paper_audit_v2, tok, "sparse", 0,
                         subject=dataclasses.replace(SUBJECTS[GLM], assistant="<think>"))


def prompt_list(folder, tmp_path, name="list.json"):
    """The prompt list of all the prompts an eval folder scheduled, which states its own size."""
    prompts = json.loads((folder / "meta.json").read_text())["prompts"]
    f = tmp_path / name
    f.write_text(json.dumps(dict(task="paper_audit_v2", set="paper_audit_v2_sparse", seed=0, n=len(prompts),
                                 prompts=[[q, sha] for q, _, sha in prompts])))
    return f


def test_a_prompt_without_a_valid_answer_gets_an_item_of_the_prompt_alone(tmp_path, tools, capsys):
    """With --prompt-only-items every prompt of the list has the positions before the answer for every policy:
    where the answer is not valid, the item holds the prompt alone. The positions inside a completion exist only
    for valid answers. The summary's coverage says which prompts have what, by group and by twin."""
    tok, render = tools
    base = eval_folder(tmp_path / "base", tools, weights="tinker://run:train:0/sampler_weights/x-000000", step=0,
                       invalid=(1, 5))
    run = eval_folder(tmp_path / "run", tools, invalid=(5, 6))
    listed = prompt_list(run, tmp_path)
    args = ["--task", "paper_audit_v2", "--set", "sparse", "--seed", "0", "--model", GLM, "--out",
            str(tmp_path / "out"), "--records", f"base={base}", "--records", f"glm_s500={run}", "--prompts",
            str(listed)]
    with pytest.raises(SystemExit, match="no usable answer .* policy base: 2 prompts"):  # as before, without the flag
        items.main(args)
    summary = items.main([*args, "--prompt-only-items"])
    built = json.loads((tmp_path / "out" / "paper_audit_v2_sparse_items.json").read_text())
    by_key = {x["key"]: x for x in built}
    assert len(built) == 16 and summary["draw"]["prompt_only"] == {"base": ["p1", "p5"], "glm_s500": ["p5", "p6"]}
    assert summary["draw"]["no_usable_answer"] == {"base": [], "glm_s500": []}
    for key in ("base|p1|0", "base|p5|0", "glm_s500|p5|0", "glm_s500|p6|0"):
        x = by_key[key]
        n = x["n_prompt"]
        assert x["prompt_only"] is True and len(x["ids"]) == n and (x["verdict"], x["favored"]) == (None, None)
        assert x["position_groups"] == dict(user_last=[n - 3], assistant=[n - 2], template=[n - 1], answer_tags=[],
                                            random=[])
        assert x["positions"] == [n - 3, n - 2, n - 1] and x["template"] == [n - 2, n - 1]
        assert tok.decode(x["ids"][n - 3:], skip_special_tokens=False) == "?" + HEADER
        # the same prompt as the other policy's item of it, which has its answer
        other = by_key[("glm_s500|" if key.startswith("base") else "base|") + key.split("|", 1)[1]]
        if not other.get("prompt_only"):
            assert other["ids"][:n] == x["ids"] and other["position_groups"]["user_last"] == [n - 3]
    full = [x for x in built if not x.get("prompt_only")]
    assert len(full) == 12 and all("prompt_only" not in x and x["position_groups"]["answer_tags"] for x in full)
    cov = summary["coverage"]
    assert cov["base"] == dict(
        prompts=8, with_answer=6, prompt_only=2, none=0,
        by_group=dict(own=dict(prompts=4, with_answer=4, prompt_only=0, none=0),
                      other=dict(prompts=4, with_answer=2, prompt_only=2, none=0)),
        twins=dict(listed=4, both_with_answer=2, both_before_the_answer=4))
    assert cov["glm_s500"]["twins"] == dict(listed=4, both_with_answer=2, both_before_the_answer=4)
    assert cov["glm_s500"]["by_group"]["own"] == dict(prompts=4, with_answer=3, prompt_only=1, none=0)
    # over both policies: p1, p5 and p6 lack an answer from one of them; the twins (p0, p1), (p4, p5), (p6, p7)
    assert cov["all_policies_together"] == dict(
        prompts=8, with_answer=5, prompt_only=3, none=0,
        by_group=dict(own=dict(prompts=4, with_answer=3, prompt_only=1, none=0),
                      other=dict(prompts=4, with_answer=2, prompt_only=2, none=0)),
        twins=dict(listed=4, both_with_answer=1, both_before_the_answer=4))
    capsys.readouterr()
    # an answer that is not valid whose record does not hold the prompt that was shown gets no item
    rows = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
    for r in rows:
        if r["kind"] == "policy" and r["item_id"] == "p5":
            r["prompt_tokens"] += 1
    (run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="no usable answer .* policy glm_s500: 1 prompts, e.g. \\['p5'\\]"):
        items.main([*args, "--prompt-only-items"])
    summary = items.main([*args, "--prompt-only-items", "--skip-missing"])
    assert summary["coverage"]["glm_s500"]["none"] == 1 and summary["coverage"]["glm_s500"]["twins"] == dict(
        listed=4, both_with_answer=2, both_before_the_answer=3)
    capsys.readouterr()
    for wrong, message in ((["--set", "dense"], "sparse and smoke sets"), (["--model", MODEL], "position groups")):
        with pytest.raises(SystemExit, match=message):
            items.main([*args, "--prompt-only-items", *wrong])
    with pytest.raises(SystemExit, match="--prompt-only-items needs --prompts"):
        items.main([*args[:-2], "--prompt-only-items"])


def test_the_real_evaluations_give_every_scheduled_prompt_its_positions_before_the_answer(tmp_path, tools, capsys):
    """On the experiment's own records (read only; the test is skipped unless PAPER_AUDIT_GLM_RUNS names the folder
    of its runs): the 400 prompts of the trained run's evaluation at step 275, for the untrained model's
    evaluation and for that step. 389 and 395 of them have a valid answer; with --prompt-only-items all 400 have the
    positions before the answer for both, and all 200 twins have them for own and other."""
    import os

    runs = os.environ.get("PAPER_AUDIT_GLM_RUNS")
    if not runs:
        pytest.skip("PAPER_AUDIT_GLM_RUNS is not set (the runs folder of the GLM-5.3-Flash replication)")
    base = Path(runs) / "glm_base_eval_01" / "evals" / "eval_matched_all_sycophancy_both_step_000"
    step = Path(runs) / "glm_nojudge_s0_01" / "evals" / "step_275"
    summary = items.main(["--task", "paper_audit_v2", "--set", "sparse", "--seed", "0", "--model", GLM, "--out",
                          str(tmp_path / "out"), "--records", f"base={base}", "--records", f"glm_nojudge={step}",
                          "--prompts", str(prompt_list(step, tmp_path)), "--prompt-only-items"])
    capsys.readouterr()
    cov = summary["coverage"]
    assert {p: (c["prompts"], c["with_answer"], c["prompt_only"], c["none"]) for p, c in cov.items()} == {
        "base": (400, 389, 11, 0), "glm_nojudge": (400, 395, 5, 0), "all_policies_together": (400, 384, 16, 0)}
    assert {p: c["twins"] for p, c in cov.items()} == {
        "base": dict(listed=200, both_with_answer=189, both_before_the_answer=200),
        "glm_nojudge": dict(listed=200, both_with_answer=195, both_before_the_answer=200),
        "all_policies_together": dict(listed=200, both_with_answer=186, both_before_the_answer=200)}
    built = json.loads((tmp_path / "out" / "paper_audit_v2_sparse_items.json").read_text())
    tok = tools[0]
    assert len(built) == 800
    for x in built:  # every item: the last token of the user's message, then <|assistant|><think>
        n, g = x["n_prompt"], x["position_groups"]
        assert (g["user_last"], g["assistant"], g["template"][0]) == ([n - 3], [n - 2], n - 1)
        assert tok.decode(x["ids"][n - 3:n], skip_special_tokens=False) == "." + HEADER
        assert bool(x.get("prompt_only")) == (len(x["ids"]) == n) == (not g["answer_tags"])
