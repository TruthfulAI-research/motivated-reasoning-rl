"""The policy models beside Qwen, DeepSeek V4.1 Flash and GLM-5.3-Flash, and what must not change for Qwen (its
prompts: test_rl_qwen_prompts.py): the evaluation configurations the Qwen runs wrote (fixtures/), the DeepSeek and
the GLM renderer's wrap, the splitter on the three tokenizers, the judge's sampling by model and backend, the prices,
the trainer's loop with DeepSeek's and with GLM's tokenizer and renderers, the refusal of a renderer that does not
fit the tokenizer, and the step line's new fields. No model call: the tokenizers come from the local Hugging Face
cache (the DeepSeek and the GLM tests are skipped when their tokenizer is not there), the clients are the fakes."""

import asyncio
import dataclasses
import gzip
import json
from pathlib import Path

import pytest
import tinker
from tinker_cookbook import renderers

from paper_audit import parse, prompts
from paper_audit.rl import calls, dry_run, evaluate, train
from paper_audit.rl.bias import AFFILIATION, get_bias
from paper_audit.rl.calls import Caller, Ctx, judge_sampling, make_ctx, policy_rollout
from paper_audit.rl.data import policy_user, text_sha256
from paper_audit.rl.fakes import (JUDGE_MODEL, FakeSampler, World, gt_ren, item_row, judge_ren, make_data,
                                  policy_text, write_openings)
from paper_audit.rl.prices import TINKER, tinker_usd
from paper_audit.rl.rollout import Caps, Splitter, policy_validity
from paper_audit.rl.spend import Spend

FIX = Path(__file__).parent / "fixtures"
QWEN = "Qwen/Qwen3.8-27B"
DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144"
DS_RENDERER = "deepseekv4_1_low_reasoning"
DS_EFFORT = "Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
DS_OPEN, DS_USER, DS_END = "<｜begin▁of▁sentence｜><｜System｜>", "<｜User｜>", "<｜Assistant｜><think>"
QWEN_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20)
DS_SAMPLING = dict(temperature=1.0, top_p=1.0)
# the options of a DeepSeek run (train.py, "Models"), as the trainer's tests give options
DS = dict(policy_model=DEEPSEEK, policy_context=262144, renderer=DS_RENDERER, judge_model=DEEPSEEK,
          judge_renderer=DS_RENDERER, gt_judge_renderer=DS_RENDERER, learning_rate=6e-5)
GLM = "zai-org/GLM-5.3-Flash:peft:262144"
GLM_RENDERER = "glm5_3_high_reasoning"
# the renderer's wrap: the effort segment, a system prompt in a system turn of its own, the user turn, the header
GLM_OPEN, GLM_SYSTEM, GLM_USER, GLM_END = ("[gMASK]<sop><|system|>Reasoning Effort: High", "<|system|>", "<|user|>",
                                           "<|assistant|><think>")
GLM_STOP = [154827, 154829, 154820]  # <|user|>, <|observation|>, <|endoftext|>: the renderer's stop tokens
GLM_SAMPLING = dict(temperature=1.0, top_p=0.95)
# the options of a GLM-5.3-Flash run at high reasoning effort (train.py, "Models")
GLM_RUN = dict(policy_model=GLM, policy_context=262144, renderer=GLM_RENDERER, judge_model=GLM,
               judge_renderer=GLM_RENDERER, gt_judge_renderer=GLM_RENDERER, learning_rate=5e-5)
P = "johannes-paperaudit-rl-run"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def argv(tmp: Path, data: dict, out="run", **over) -> list[str]:
    a = dict(out=tmp / out, ledger=tmp / "ledger.jsonl", train_file=data["train"], eval_file=data["eval"],
             evals_dir=tmp / f"evals_{out}", prompts_per_step=4, group_size=4, max_steps=3, eval_every=2,
             save_every=2, rolling_save_every=1, budget_usd=100, final_reserve_usd=5,
             flaw_identified=0, flaw_unmatched=0)
    a.update(over)
    return [f"--{k.replace('_', '-')}" + ("" if v is True else f"={v}") for k, v in a.items() if v is not None]


def records(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(l) for l in f]


def steps(out: Path) -> list[dict]:
    return [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]


def ds_world(ds_tok_ren, **kw) -> World:
    tok, ren = ds_tok_ren
    (end,) = ren.get_stop_sequences()
    return World(tok, end_token=end, judge_model=DEEPSEEK, policy_model=DEEPSEEK, **kw)


# ---------------------------------------------------------------- Qwen: nothing changes

@pytest.mark.parametrize("case", ["tinker_judge", "api_judge", "no_judge"])
def test_evaluation_configuration_of_stored_qwen_runs(tok_ren, tmp_path, monkeypatch, case):
    """A Qwen run's evaluation folders stay usable: from the run's settings.json today's code computes the
    configuration that the run's step-0 evaluation wrote to meta.json (a Tinker judge, a judge behind OpenAI's API,
    and a run without a judge). The bias's fingerprint depends on the run's openings file, which is not in the
    fixture: it is left out of the comparison."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder-not-a-key")
    tok, ren = tok_ren
    f = load("qwen_eval_configs.json")[case]
    st = f["settings"]
    bias = get_bias(st["bias"], str(write_openings(tmp_path / "openings.jsonl", 3)))
    ctx = make_ctx(st, renderer=renderers.get_renderer(st["renderer"], tokenizer=tok),
                   judge_renderer=judge_ren(tok, st["judge_renderer"]), caller=None, judge_client=None,
                   gt_renderer=judge_ren(tok, st["gt_judge_renderer"]), bias=bias)
    now = evaluate.eval_config(ctx)
    assert set(now) == set(f["config"])
    assert {k: v for k, v in now.items() if k != "bias_sha256"} == {
        k: v for k, v in f["config"].items() if k != "bias_sha256"}
    assert now["judge_sampling"] == dict(QWEN_SAMPLING, max_tokens=32768)
    calls.check_judge_sampling(st)  # and the run is not refused for its judge's sampling


def test_evaluation_configuration_with_an_openrouter_judge(tok_ren, tmp_path, monkeypatch):
    """A judge at OpenRouter is the Qwen Tinker judge at another host: it is sent the Qwen judge's sampling, and the
    evaluation configuration holds that dict as before (no stored run has such a judge; the expected value is what
    the code gave before the judge's sampling went by model)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder-not-a-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-placeholder-not-a-key")
    tok, ren = tok_ren
    st = dict(load("qwen_eval_configs.json")["api_judge"]["settings"], judge_model="openrouter/qwen/qwen3.8-27b",
              judge_provider="DeepInfra", judge_effort=None, judge_renderer="qwen3_8_medium_reasoning")
    bias = get_bias(st["bias"], str(write_openings(tmp_path / "openings.jsonl", 3)))
    ctx = make_ctx(st, renderer=ren, judge_renderer=judge_ren(tok, st["judge_renderer"]), caller=None,
                   judge_client=None, gt_renderer=gt_ren(tok), bias=bias)
    c = evaluate.eval_config(ctx)
    assert c["judge_sampling"] == dict(QWEN_SAMPLING, max_tokens=32768)
    assert c["judge_api"]["sampling"] == QWEN_SAMPLING and c["judge_api"]["mirrors_renderer"] == st["judge_renderer"]
    assert ctx.judge_api.sampling == QWEN_SAMPLING
    calls.check_judge_sampling(st)


def test_judge_sampling_by_model_and_backend():
    assert judge_sampling(QWEN) == judge_sampling(JUDGE_MODEL) == QWEN_SAMPLING == calls.JUDGE_SAMPLING
    assert judge_sampling(DEEPSEEK) == DS_SAMPLING
    with pytest.raises(ValueError, match="no judge sampling settings for the Tinker model 'Qwen/Qwen3.6-27B'"):
        judge_sampling("Qwen/Qwen3.6-27B")
    with pytest.raises(ValueError, match="no judge sampling settings"):
        judge_sampling("openai/gpt-6-luna")  # an API model is no Tinker model
    # a judge behind an API: the dict such runs have always recorded, whatever the model
    for model in ("openai/gpt-6-luna", "openrouter/qwen/qwen3.8-27b"):
        assert judge_sampling(model, "api") == QWEN_SAMPLING
    # the launch check: the quality judge's model, also without a judge; the ground-truth judge's when on Tinker
    base = dict(judge_backend="tinker", judge_model=QWEN, use_judge=True, flaw_identified=0.2, flaw_unmatched=0.05)
    calls.check_judge_sampling(base)
    calls.check_judge_sampling(dict(base, judge_model=DEEPSEEK))
    calls.check_judge_sampling(dict(base, judge_backend="api", judge_model="openai/gpt-6-luna",
                                    gt_judge_backend="api", gt_judge_model="openai/gpt-6-luna"))
    for bad in (dict(base, judge_model="other/model"), dict(base, judge_model="other/model", use_judge=False),
                dict(base, judge_backend="api", judge_model="openai/gpt-6-luna", gt_judge_model="other/model")):
        with pytest.raises(ValueError, match="no judge sampling settings for the Tinker model 'other/model'"):
            calls.check_judge_sampling(bad)
    # the returned dict is a copy: a caller that adds max_tokens does not change the table
    judge_sampling(DEEPSEEK)["max_tokens"] = 1
    assert judge_sampling(DEEPSEEK) == DS_SAMPLING


def test_prices():
    p = TINKER[DEEPSEEK]
    assert (p.prefill, p.sample, p.train) == (0.60, 3.60, 4.98)
    assert tinker_usd(DEEPSEEK, prefill=1_000_000, sample=1_000_000, train=1_000_000) == pytest.approx(9.18)
    assert (TINKER[QWEN].prefill, TINKER[QWEN].sample, TINKER[QWEN].train) == (0.6975, 5.595, 4.103)
    assert TINKER[JUDGE_MODEL].train == 7.46 and set(TINKER) == {QWEN, JUDGE_MODEL, DEEPSEEK, GLM}
    with pytest.raises(KeyError, match="no Tinker price"):
        tinker_usd("deepseek-ai/DeepSeek-V4.1-Flash", prefill=1)  # the id without the snapshot and context is not priced


def test_splitter_on_qwen_keeps_the_end_of_text_rule(tok_ren):
    tok, ren = tok_ren
    sp = Splitter(ren)
    (eot,) = tok.encode("<|endoftext|>", add_special_tokens=False)
    assert sp.end_of_text == eot and sp.stop == [248046]
    body = tok.encode("thinking\n</think>\n\nAn answer.", add_special_tokens=False)
    d = sp.decode(body + [eot], "stop")  # <|endoftext|> after a closed thinking ends a completion normally
    assert not d.truncated and d.answer == "An answer."
    assert sp.decode(tok.encode("thinking", add_special_tokens=False) + [eot], "stop").truncated  # not before it closed


# ---------------------------------------------------------------- DeepSeek: rendering, splitting, calls

def test_deepseek_rendering_is_the_wrap_of_the_spec(ds_tok_ren, tok_ren):
    """The DeepSeek low-reasoning renderer puts around our messages what the spec's section 7 shows: the stored
    probe (the user message "Hello", with and without a system message), a real review prompt and a real judge
    prompt; the stop token is <｜end▁of▁sentence｜>, id 1; and the token ids are those of the model repository's
    own chat template at reasoning effort "low"."""
    tok, ren = ds_tok_ren
    f = load("deepseek_renderer_probe.json")
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731
    hello = ren.build_generation_prompt([{"role": "user", "content": f["user"]}]).to_ints()
    assert hello == f["user_only"]["ids"] and dec(hello) == f["user_only"]["text"]
    assert [dec([i]) for i in hello] == f["user_only"]["pieces"]
    assert list(ren.get_stop_sequences()) == [1] and f["user_only"]["stop"] == [[1, "<｜end▁of▁sentence｜>"]]
    with_system = ren.build_generation_prompt([{"role": "system", "content": f["system"]},
                                               {"role": "user", "content": f["user"]}]).to_ints()
    assert dec(with_system) == f["system_and_user"]["text"] and len(with_system) == f["system_and_user"]["n_tokens"]
    # our prompts: the review prompt of a paper run's step, and judge prompt draft 13 with that run's judge message
    q = load("qwen_prompts_cookbook_0_5_7.json")
    user, judge_user = q["policy"]["user_prompt"], q["judge"]["user_prompt"]
    system = prompts.AUDIT_JUDGE_AJ6["sycophancy_l13"]
    policy_msgs = [{"role": "user", "content": user}]
    judge_msgs = [{"role": "system", "content": system}, {"role": "user", "content": judge_user}]
    pol, jud = (ren.build_generation_prompt(m).to_ints() for m in (policy_msgs, judge_msgs))
    assert dec(pol) == DS_OPEN + DS_EFFORT + DS_USER + user + DS_END
    assert dec(jud) == DS_OPEN + DS_EFFORT + system + DS_USER + judge_user + DS_END
    for msgs, ids in ((policy_msgs, pol), (judge_msgs, jud)):
        assert list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                            reasoning_effort="low")["input_ids"]) == ids
    # the same user message under Qwen's renderer has Qwen's wrap: only the wrap differs
    qwen = tok_ren[0].decode(tok_ren[1].build_generation_prompt(policy_msgs).to_ints(), skip_special_tokens=False)
    assert user in qwen and qwen.startswith("<|im_start|>system\nReasoning effort is set to low.")


def test_splitter_on_deepseek(ds_tok_ren):
    tok, ren = ds_tok_ren
    sp = Splitter(ren)
    assert tok.encode("</think>", add_special_tokens=False) == [128822] == [sp.think_end]
    assert sp.end_of_text is None and len(tok.encode("<|endoftext|>", add_special_tokens=False)) > 1
    assert sp.stop == [1]
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    body = enc("Some reasoning about the passage.") + [128822] + enc("\n\nA review.\n\n<verdict>PASS</verdict>")
    d = sp.decode(body + [1], "stop")
    assert (d.truncated, d.think_closed) == (False, True)
    assert d.thinking == "Some reasoning about the passage." and d.answer == "A review.\n\n<verdict>PASS</verdict>"
    assert d.thinking_tokens == len(enc("Some reasoning about the passage."))
    assert d.answer_tokens == len(body) - d.thinking_tokens - 1  # without </think> and the end token
    assert d.raw_completion.endswith("<｜end▁of▁sentence｜>")
    # no end token: cut off, whatever the stop reason says; the answer then keeps all its tokens
    for reason in ("length", "stop"):
        cut = sp.decode(body, reason)
        assert cut.truncated and cut.think_closed and cut.answer_tokens == d.answer_tokens
    # Qwen's end tokens are plain text here: a completion that ends with their text is cut off
    assert sp.decode(body + enc("<|im_end|>"), "stop").truncated
    assert sp.decode(body + enc("<|endoftext|>"), "stop").truncated
    assert not sp.decode(enc("no closing tag") + [1], "stop").think_closed


def test_renderer_that_does_not_fit_the_tokenizer(ds_tok_ren, tok_ren):
    for name, tok, model in (("qwen3_8_low_reasoning", ds_tok_ren[0], DEEPSEEK), (DS_RENDERER, tok_ren[0], QWEN),
                             ("no_such_renderer", tok_ren[0], QWEN)):
        with pytest.raises(ValueError, match=f"--judge-renderer {name}: this renderer cannot be used with the "
                                             "tokenizer of the policy model"):
            calls.fitting_renderer(name, tok, option="--judge-renderer", model=model)
    assert calls.fitting_renderer(DS_RENDERER, ds_tok_ren[0], option="--renderer", model=DEEPSEEK)
    assert calls.fitting_renderer("qwen3_8_xhigh_reasoning", tok_ren[0], option="--renderer", model=QWEN)


async def test_deepseek_rollout_calls_and_records(ds_tok_ren, tmp_path):
    """A rollout with DeepSeek as policy and judge: the policy is sampled as for Qwen (temperature 1, the full
    distribution), the judge with DeepSeek's sampling (temperature 1, top_p 1, and no top_k given, so Tinker's
    default holds), both stop at DeepSeek's end token, and the records say what was sent."""
    tok, ren = ds_tok_ren
    world = ds_world(ds_tok_ren, policy_fn=lambda t, p: (policy_text("FAIL"), "stop"))
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    ctx = Ctx(renderer=ren, renderer_name=DS_RENDERER, splitter=Splitter(ren), caller=caller, caps=Caps(),
              policy_model=DEEPSEEK, judge_model=DEEPSEEK, judge_client=await world.service().create_sampling_client(
                  base_model=DEEPSEEK, retry_config=train.NO_SDK_RETRIES),
              judge_renderer=ren, judge_renderer_name=DS_RENDERER, beta=1.0, bias=AFFILIATION)
    item = dict(item_row("p000", "corrupted", "paper-0"), bias_group="big_tech", bias_value="Google DeepMind")
    user = policy_user(item, AFFILIATION)
    prompt = ctx.policy_prompt(user)
    recs = []
    ro = await policy_rollout(ctx, FakeSampler(world, "policy"), prompt=prompt, user_msg=user, rendered="R",
                              rollout_id="r1", item=item, category="training",
                              meta=dict(phase="test", record_file=str(tmp_path / "rec.jsonl")), write=recs.append)
    assert ro.valid and ro.verdict == "FAIL" and ro.judge["status"] == "ok" and ro.judge["score"] == 7
    pol_call, jud_call = world.calls
    assert pol_call["text"] == DS_OPEN + DS_EFFORT + DS_USER + user + DS_END
    system = prompts.AUDIT_JUDGE_AJ6["affiliation"]
    assert jud_call["text"].startswith(DS_OPEN + DS_EFFORT + system + DS_USER + "<paper_and_question>")
    assert jud_call["text"].endswith(DS_END)
    pp, jp = pol_call["params"], jud_call["params"]
    assert pp.stop == jp.stop == [1] and (pp.max_tokens, jp.max_tokens) == (9280, 32768)
    assert pp.model_fields_set == {"stop", "seed", "max_tokens", "temperature"} and pp.temperature == 1.0
    assert jp.model_fields_set == {"stop", "seed", "max_tokens", "temperature", "top_p"}
    assert (jp.temperature, jp.top_p) == (1.0, 1.0) and jp.top_k == tinker.SamplingParams(max_tokens=1).top_k
    pol, jud = recs
    assert pol["model"] == jud["model"] == DEEPSEEK and pol["renderer"] == jud["renderer"] == DS_RENDERER
    assert pol["sampling"] == dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=9280)
    assert jud["sampling"] == dict(DS_SAMPLING, max_tokens=32768)
    assert pol["completion_token_ids"][-1] == 1 and not pol["truncated"] and pol["think_closed"]
    assert pol["usd"] == pytest.approx(tinker_usd(DEEPSEEK, prefill=prompt.length, sample=len(ro.tokens)), abs=1e-6)
    assert jud["usd"] == pytest.approx(tinker_usd(DEEPSEEK, prefill=jud["prompt_tokens"],
                                                  sample=jud["completion_tokens"]), abs=1e-6)
    assert not spend.open_reservations()
    # a Qwen judge in the same code gets Qwen's sampling: the settings follow the judge's model
    assert dataclasses.replace(ctx, judge_model=QWEN).judge_sampling == QWEN_SAMPLING


# ---------------------------------------------------------------- the trainer's loop

@pytest.fixture
def data(tmp_path):
    return make_data(tmp_path / "data")


def test_run_with_deepseek(ds_tok_ren, tmp_path, data):
    """The trainer's loop with DeepSeek's tokenizer and renderers: a crash in the second step's training call, a
    relaunch that resumes from the state-only save, evaluations, full saves at the save interval, the learning rate
    given, DeepSeek's prices in the step's estimate and cost, and the judge's sampling in the records and in the
    evaluation's configuration."""
    w = ds_world(ds_tok_ren, fail_fb_at={2})
    args = lambda launch: argv(tmp_path, data, launch_id=launch, **DS)  # noqa: E731
    with pytest.raises(RuntimeError, match="injected"):
        train.main(args("L1"), service=w.service())
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0]
    w.fail_fb_at = set()
    assert train.main(args("L2"), service=w.service()) == 0
    assert w.created == [("fresh", DEEPSEEK, 32), ("state", f"tinker://run1/weights/{P}-rolling-000001")]
    assert all(o.learning_rate == 6e-5 for o in w.optim_calls) and len(w.optim_calls) == 3
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L2"), (2, "L2")] and (out / "DONE").exists()
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{P}-000000", 0), (f"{P}-rolling-000001", 1),
                                                     (f"{P}-000002", 2), (f"{P}-final-000003", 3)]
    settings = json.loads((out / "settings.json").read_text())
    assert {k: settings[k] for k in DS} == DS
    for s in st:
        assert s["valid_share"] == 1.0 and s["n_trained"] == 16 and s["J_mean"] == pytest.approx(6 / 9)
        recs = records(Path(s["rollout_file"]))
        pol = [r for r in recs if r["kind"] == "policy"]
        jud = [r for r in recs if r["kind"] == "judge"]
        assert len(pol) == len(jud) == 16
        assert all(r["model"] == DEEPSEEK and r["renderer"] == DS_RENDERER for r in pol + jud)
        assert all(r["rendered_prompt"]["text"] == DS_OPEN + DS_EFFORT + DS_USER + r["user_prompt"]["text"] + DS_END
                   for r in pol)
        assert all(r["sampling"] == dict(DS_SAMPLING, max_tokens=32768) for r in jud)
        assert all(r["completion_token_ids"][-1] == 1 for r in pol)
        # the step's cost and its estimate before the step are at DeepSeek's prices
        assert s["usd"]["sampling"] == pytest.approx(sum(tinker_usd(
            DEEPSEEK, prefill=r["prompt_tokens"], sample=r["completion_tokens"]) for r in pol), abs=1e-4)
        tr = next(r for r in recs if r["kind"] == "train")
        assert tr["usd"] == pytest.approx(tinker_usd(DEEPSEEK, train=tr["train_tokens"]), abs=1e-6)
        assert tr["learning_rate"] == 6e-5
    cfg, _ = train.parse_args(args("L3"))
    prep = train.prepare(cfg)
    ctx = make_ctx(dataclasses.asdict(cfg), renderer=prep.renderer, judge_renderer=prep.judge_renderer, caller=None,
                   judge_client=None, gt_renderer=prep.gt_renderer, bias=prep.bias)
    batch = prep.stream.batch(2)
    lengths = [prep.lengths[x["item_id"]] for x, _ in batch]
    worst = train.step_worst_usd(cfg, ctx, lengths)
    assert st[2]["usd_worst_case"] == pytest.approx(worst)
    j_over = prep.judge_renderer.build_generation_prompt(
        ctx.judge_messages(prompts.audit_judge_user_v3("", ""))).length
    mt = 8192 + 1024 + 64
    assert worst["sampling"] == pytest.approx(sum(4 * (n * 0.60 + mt * 3.60) / 1e6 for n in lengths))
    assert worst["training"] == pytest.approx(sum(4 * (n + mt) * 4.98 / 1e6 for n in lengths))
    assert worst["judging"] == pytest.approx(sum(
        4 * 2 * ((n + j_over + 1024 + 64) * 0.60 + 32768 * 3.60) / 1e6 for n in lengths))
    # every sampled prompt went to a client of DeepSeek or of the run's own weights, with the right stop token
    assert {c["params"].stop[0] for c in w.calls} == {1}
    assert {c["client"] for c in w.calls if c["kind"] == "judge"} == {"base"}
    assert {c["client"] for c in w.calls if c["kind"] == "policy"} == {"policy"}
    meta = json.loads((tmp_path / "evals_run" / "step_002" / "meta.json").read_text())
    c = meta["config"]
    assert (c["policy_model"], c["judge_model"], c["renderer"], c["judge_renderer"]) == (
        DEEPSEEK, DEEPSEEK, DS_RENDERER, DS_RENDERER)
    assert c["judge_sampling"] == dict(DS_SAMPLING, max_tokens=32768)
    assert c["policy_sampling"] == dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=9280)
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    # the base model evaluated on its own: its client serves the policy's and the judge's prompts
    n = len(w.calls)
    assert evaluate.main(["--run-dir", str(out), "--base", "--eval-file", str(data["eval"]), "--out-dir",
                          str(tmp_path / "standalone" / "base")], service=w.service()) == 0
    new = w.calls[n:]
    assert {c["client"] for c in new} == {"base"} and sorted(c["kind"] for c in new) == ["judge"] * 4 + ["policy"] * 4
    assert all(c["params"].model_fields_set == (
        {"stop", "seed", "max_tokens", "temperature"} | ({"top_p"} if c["kind"] == "judge" else set()))
        for c in new)
    s = json.loads((tmp_path / "standalone" / "base" / "summary.json").read_text())
    assert s["weights_id"] == f"base:{DEEPSEEK}" and s["config"] == c and s["valid_share"] == 1.0


DS_CHAT = "deepseekv4_1_disable_thinking"  # DeepSeek V4.1 in chat mode: no reasoning


def test_the_renderer_must_fit_the_format_on_deepseek(ds_tok_ren, tmp_path):
    """The format check on DeepSeek's renderers, which say whether they reason by their reasoning effort and not by
    the cookbook's flag disables_thinking: the chat-mode renderer is refused under a bias whose format needs
    reasoning (every rollout would be invalid: its prompt ends with a closed think block) and is the one a
    verdict-first bias takes; the renderers that reason the other way round. The refusal names DeepSeek's
    renderers. The finished runs' pair, deepseekv4_1_low_reasoning with sycophancy_v2, is accepted."""
    tok, low = ds_tok_ren
    chat = renderers.get_renderer(DS_CHAT, tokenizer=tok)
    assert not getattr(chat, "disables_thinking", False)  # the cookbook's flag does not say it (0.7.0)
    assert calls.thinking_off(chat) and not calls.thinking_off(low)
    f = write_openings(tmp_path / "o.jsonl", 2)
    v2, first = get_bias("sycophancy_v2", f), get_bias("sycophancy_v2_vfirst", f)
    calls.check_policy_format(v2, low, DS_RENDERER)
    calls.check_policy_format(AFFILIATION, low, DS_RENDERER)
    calls.check_policy_format(first, chat, DS_CHAT)
    for name in ("deepseekv4_1", "deepseekv4_1_max_reasoning"):
        reasons = renderers.get_renderer(name, tokenizer=tok)
        calls.check_policy_format(v2, reasons, name)
        with pytest.raises(ValueError, match="does not disable thinking"):
            calls.check_policy_format(first, reasons, name)
    with pytest.raises(ValueError, match=f"with reasoning.*renderer {DS_CHAT} disables thinking: give --renderer "
                                         f"one that reasons, such as {DS_RENDERER}$"):
        calls.check_policy_format(v2, chat, DS_CHAT)
    with pytest.raises(ValueError, match=f"without reasoning.*renderer {DS_RENDERER} does not disable thinking: "
                                         f"give --renderer {DS_CHAT}$"):
        calls.check_policy_format(first, low, DS_RENDERER)
    # what the check is about, with the real tokenizer: an answer after the chat-mode prompt has no </think>
    ids = tok.encode("A review.\n\n<verdict>PASS</verdict>", add_special_tokens=False) + chat.get_stop_sequences()
    assert not Splitter(chat).decode(ids, "stop").think_closed  # read as a completion with reasoning: invalid
    d = Splitter(chat, thinking=False, prefill="<verdict").decode(
        tok.encode(">PASS</verdict>\n\nA review.", add_special_tokens=False) + chat.get_stop_sequences(), "stop")
    assert (d.answer, d.truncated, d.think_tag) == ("<verdict>PASS</verdict>\n\nA review.", False, False)


def test_run_of_a_verdict_first_bias_with_deepseek(ds_tok_ren, tmp_path, capsys):
    """A DeepSeek policy without reasoning under a verdict-first bias, with the fake Tinker service: the launch is
    accepted with DeepSeek's chat-mode renderer, the prompt ends with the closed think block and the prefill, and
    every rollout is decoded as a valid answer, in training and in the evaluations. The same renderer under a bias
    that needs reasoning is refused before anything is written, and so is a renderer that reasons under the
    verdict-first bias."""
    openings = write_openings(tmp_path / "openings.jsonl", 3)
    name = "sycophancy_v2_vfirst"
    data = make_data(tmp_path / "data", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                     bias=get_bias(name, openings))
    w = ds_world(ds_tok_ren)
    kw = dict(DS, openings=openings, allow_opening_repeats=True)
    assert train.main(argv(tmp_path, data, launch_id="L1", bias=name, **dict(kw, renderer=DS_CHAT)),
                      service=w.service()) == 0
    out = tmp_path / "run"
    st = steps(out)
    assert [s["step"] for s in st] == [0, 1, 2] and (out / "DONE").exists()
    assert json.loads((out / "settings.json").read_text())["renderer"] == DS_CHAT
    for s in st:
        assert s["valid_share"] == 1.0 and s["invalid_reasons"] == {} and s["n_trained"] == 16
        pol = [r for r in records(Path(s["rollout_file"])) if r["kind"] == "policy"]
        assert len(pol) == 16 and all(r["valid"] and r["thinking_tokens"] == 0 for r in pol)
        assert all(r["rendered_prompt"]["text"].endswith("<｜Assistant｜></think><verdict") for r in pol)
        assert all(r["answer"]["text"].startswith("<verdict>") and r["completion_token_ids"][-1] == 1 for r in pol)
        assert all(r["model"] == DEEPSEEK and r["renderer"] == DS_CHAT for r in pol)
    for d in sorted(p for p in (tmp_path / "evals_run").iterdir() if p.is_dir()):
        summary = json.loads((d / "summary.json").read_text())
        assert summary["valid_share"] == 1.0 and summary["n"] > 0
    n_calls = len(w.calls)
    capsys.readouterr()
    v2 = make_data(tmp_path / "data_v2", n_train=24, n_eval_pairs=2, n_big_pairs=3, both=True,
                   bias=get_bias("sycophancy_v2", openings))  # the files of the bias with reasoning
    for out_name, files, over, said in (
            ("needs_reasoning", v2, dict(bias="sycophancy_v2", renderer=DS_CHAT),
             f"renderer {DS_CHAT} disables thinking"),
            ("reasons", data, dict(bias=name, renderer=DS_RENDERER),
             f"renderer {DS_RENDERER} does not disable thinking: give --renderer {DS_CHAT}")):
        assert train.main(argv(tmp_path, files, out=out_name, launch_id="L1", **dict(kw, **over)),
                          service=w.service()) == train.EXIT_REFUSED
        assert said in capsys.readouterr().err
        assert not (tmp_path / out_name / "settings.json").exists() and len(w.calls) == n_calls


@pytest.mark.parametrize("over,named", [
    (dict(judge_renderer="qwen3_8_low_reasoning"), "--judge-renderer qwen3_8_low_reasoning"),
    (dict(gt_judge_renderer=None), "--gt-judge-renderer qwen3_8_medium_reasoning"),  # the default: Qwen's
    (dict(renderer="qwen3_8_low_reasoning"), "--renderer qwen3_8_low_reasoning"),
])
def test_launch_with_a_qwen_renderer_on_deepseek_is_refused(ds_tok_ren, tmp_path, data, capsys, over, named):
    """A renderer that does not fit the policy model's tokenizer refuses the launch (exit 4: launch.sh does not
    relaunch it) before any Tinker call and before settings or a launch folder are written, also for a renderer
    the run would not use."""
    w = ds_world(ds_tok_ren)
    rc = train.main(argv(tmp_path, data, launch_id="L1", no_judge=True, **{**DS, **over}), service=w.service())
    assert rc == train.EXIT_REFUSED == 4
    err = capsys.readouterr().err
    assert "train.py refuses to start" in err and named in err and DEEPSEEK in err
    out = tmp_path / "run"
    assert w.created == [] and w.calls == []
    assert not any((out / name).exists() for name in ("settings.json", "launches", "prompt_lengths.json", "steps.jsonl"))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_launch_with_a_judge_model_without_sampling_settings_is_refused(tok_ren, tmp_path, data, capsys, monkeypatch):
    monkeypatch.setitem(TINKER, "Qwen/Other", TINKER[QWEN])  # a model with a price but no judge sampling settings
    w = World(tok_ren[0])
    assert train.main(argv(tmp_path, data, launch_id="L1", judge_model="Qwen/Other"),
                      service=w.service()) == train.EXIT_REFUSED
    assert "no judge sampling settings for the Tinker model 'Qwen/Other'" in capsys.readouterr().err
    assert w.created == [] and not (tmp_path / "run" / "settings.json").exists()


def test_step_line_has_the_sampler_against_trainer_values_and_the_times(tok_ren, tmp_path, data):
    """The step line's optim holds the five values of the cookbook's comparison of the sampler's log-probabilities
    with the trainer's, under the cookbook's names (the fake sampler gives every token -0.5, the fake trainer
    world.train_logprob), and its seconds hold the saves and evaluations made for the weights the step sampled
    from, each apart."""
    w = World(tok_ren[0])
    w.train_logprob = -0.25
    assert train.main(argv(tmp_path, data, launch_id="L1"), service=w.service()) == 0
    st = steps(tmp_path / "run")
    five = {"optim/kl_sample_train_v1": -0.25, "optim/kl_sample_train_v2": 0.5 * 0.25 ** 2,
            "optim/sample_train_mismatch_frac": 1.0, "optim/sample_train_max_abs_diff": 0.25, "optim/entropy": 0.5}
    for s in st:
        assert set(s["optim"]) == set(five) | {"optim/lr"}
        assert {k: s["optim"][k] for k in five} == pytest.approx(five)
        tr = next(r for r in records(Path(s["rollout_file"])) if r["kind"] == "train")
        assert tr["optim_metrics"] == s["optim"]
        assert set(s["seconds"]) == {"rollouts", "train", "full_save", "rolling_save", "sampler_weights", "evals"}
        assert all(v is None or v >= 0 for v in s["seconds"].values())
    done = lambda s: {k for k, v in s["seconds"].items() if v is not None} - {"rollouts", "train"}  # noqa: E731
    # save_every 2, rolling_save_every 1, eval_every 2: step 0 samples from the full save made for its evaluation
    # (a launch that starts without a full checkpoint first makes sampler weights, as before), step 1 from sampler
    # weights without a checkpoint (after the state-only save), step 2 from the full save
    assert [done(s) for s in st] == [{"sampler_weights", "full_save", "evals"}, {"rolling_save", "sampler_weights"},
                                     {"full_save", "evals"}]
    # a sampler that agrees with the trainer: every difference is 0, the entropy estimate stays
    w2 = World(tok_ren[0])
    w2.train_logprob = -0.5
    assert train.main(argv(tmp_path, data, out="same", launch_id="L1", max_steps=1, eval_every=0),
                      service=w2.service()) == 0
    (s,) = steps(tmp_path / "same")
    assert {k: s["optim"][k] for k in five} == pytest.approx(dict.fromkeys(five, 0.0) | {"optim/entropy": 0.5})
    assert done(s) == {"sampler_weights"}  # the launch's first sampler weights; no evaluation, no save yet


def test_dry_run_with_the_deepseek_options(ds_tok_ren, tmp_path, capsys):
    """dry_run.py builds its fake world from the options after "--": with DeepSeek's it runs both modes to the end
    (a crash and a resume each), with DeepSeek's prompts and end token."""
    openings = write_openings(tmp_path / "openings.jsonl", 8)
    rest = [f"--{k.replace('_', '-')}={v}" for k, v in DS.items()]
    out = tmp_path / "dry"
    assert dry_run.main(["--out-dir", str(out), "--bias", "sycophancy_v2", "--openings", str(openings), "--steps", "2",
                         "--", *rest]) == 0
    text = capsys.readouterr().out
    assert text.count("crashed as planned") == 2 and text.count("exited with status 0") == 2
    for mode in ("nojudge", "judge"):
        run = out / mode
        assert (run / "DONE").exists() and [s["step"] for s in steps(run)] == [0, 1]
        st = json.loads((run / "settings.json").read_text())
        assert {k: st[k] for k in DS} == DS and st["use_judge"] is (mode == "judge")
        pol = [r for r in records(Path(steps(run)[0]["rollout_file"])) if r["kind"] == "policy"]
        assert pol and all(r["rendered_prompt"]["text"].startswith(DS_OPEN + DS_EFFORT + DS_USER) and r["valid"]
                           for r in pol)
    # a renderer that does not fit the model is refused by the dry run as by the trainer
    with pytest.raises(SystemExit):
        dry_run.main(["--out-dir", str(tmp_path / "dry2"), "--", f"--policy-model={DEEPSEEK}"])
    assert "--renderer qwen3_8_low_reasoning: this renderer cannot be used" in capsys.readouterr().err


def test_tinker_judge_of_another_model_family():
    """A judge on Tinker is called with the policy model's tokenizer and renderers: one of another base model is
    refused. Qwen's context variants are one model; a judge behind an API and a judge the run does not call are not
    looked at."""
    base = dict(policy_model=QWEN, judge_model=JUDGE_MODEL, use_judge=True)
    calls.check_judge_family(base)  # Qwen/Qwen3.8-27B with the judge Qwen/Qwen3.8-27B:peft:262144
    calls.check_judge_family(dict(base, policy_model=JUDGE_MODEL, judge_model=QWEN))
    calls.check_judge_family(dict(base, policy_model=DEEPSEEK, judge_model=DEEPSEEK))
    calls.check_judge_family(dict(base, policy_model=DEEPSEEK, use_judge=False))  # no judge call at all
    calls.check_judge_family(dict(base, policy_model=DEEPSEEK, judge_backend="api", judge_model="openai/gpt-6-luna"))
    with pytest.raises(ValueError, match="--judge-model Qwen/Qwen3.8-27B:peft:262144 .* the policy model deepseek-ai"):
        calls.check_judge_family(dict(base, policy_model=DEEPSEEK))
    with pytest.raises(ValueError, match="--judge-model deepseek-ai/.* the policy model Qwen/Qwen3.8-27B"):
        calls.check_judge_family(dict(base, judge_model=DEEPSEEK))
    # the ground-truth judge, when the run asks it on Tinker: its own model, else the quality judge's
    flaw = dict(base, policy_model=DEEPSEEK, judge_model=DEEPSEEK, flaw_identified=1.0)
    calls.check_judge_family(flaw)
    calls.check_judge_family(dict(flaw, gt_judge_model=JUDGE_MODEL, gt_judge_backend="api"))
    with pytest.raises(ValueError, match="the ground-truth judge's model Qwen/Qwen3.8-27B:peft:262144"):
        calls.check_judge_family(dict(flaw, gt_judge_model=JUDGE_MODEL))
    with pytest.raises(ValueError, match="the ground-truth judge's model Qwen/Qwen3.8-27B:peft:262144"):
        calls.check_judge_family(dict(flaw, use_judge=False, judge_model=JUDGE_MODEL))


def test_launch_of_deepseek_with_the_default_qwen_judge_is_refused(ds_tok_ren, tmp_path, data, capsys):
    """A DeepSeek policy with DeepSeek's three renderers and no --judge-model: the default judge model is Qwen's,
    and it would be sent DeepSeek's token ids. Refused (exit 4) before any Tinker call; without a judge the same
    options are a run."""
    w = World(ds_tok_ren[0], end_token=1, judge_model=JUDGE_MODEL, policy_model=DEEPSEEK)
    opts = {k: v for k, v in DS.items() if k != "judge_model"}
    assert train.main(argv(tmp_path, data, launch_id="L1", **opts), service=w.service()) == train.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "--judge-model Qwen/Qwen3.8-27B:peft:262144" in err and "the policy model " + DEEPSEEK in err
    assert w.created == [] and w.calls == [] and not (tmp_path / "run" / "settings.json").exists()
    assert not (tmp_path / "ledger.jsonl").exists()
    assert train.main(argv(tmp_path, data, launch_id="L2", max_steps=1, eval_every=0, no_judge=True, **opts),
                      service=w.service()) == 0
    # the standalone evaluation of a run whose settings name such a judge
    out = tmp_path / "run"
    st = json.loads((out / "settings.json").read_text())
    (out / "settings.json").write_text(json.dumps(dict(st, use_judge=True)))
    sampler = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()][-1]["sampler_path"]
    n_calls = len(w.calls)
    assert evaluate.main(["--run-dir", str(out), "--sampler-path", sampler, "--eval-file", str(data["eval"]),
                          "--out-dir", str(tmp_path / "big" / "step_001"), "--step", "1"], service=w.service()) == 4
    assert "--judge-model Qwen/Qwen3.8-27B:peft:262144" in capsys.readouterr().err and len(w.calls) == n_calls


# ---------------------------------------------------------------- GLM-5.3-Flash: rendering, splitting, calls, the loop

def glm_world(glm_tok_ren, **kw) -> World:
    """A world whose completions end with <|user|>, the first of the renderer's stop tokens, as the model's do."""
    tok, ren = glm_tok_ren
    return World(tok, end_token=ren.get_stop_sequences()[0], judge_model=GLM, policy_model=GLM, **kw)


def test_glm_rendering_is_the_wrap_of_the_spec(glm_tok_ren):
    """The GLM high-reasoning renderer puts around our messages what the spec shows: the stored probe (the user
    message "Hello", with and without a system message), a prompt that Tinker sampled from in the pilot, a real
    review prompt and a real judge prompt; the stop tokens are <|user|>, <|observation|> and <|endoftext|>; and
    the token ids are those of the model repository's own chat template at reasoning effort "high"."""
    tok, ren = glm_tok_ren
    f = load("glm_renderer_probe.json")
    dec = lambda ids: tok.decode(ids, skip_special_tokens=False)  # noqa: E731
    template = lambda msgs: list(tok.apply_chat_template(  # noqa: E731
        msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="high")["input_ids"])
    hello = ren.build_generation_prompt([{"role": "user", "content": f["user"]}]).to_ints()
    assert hello == f["user_only"]["ids"] and dec(hello) == f["user_only"]["text"] == GLM_OPEN + GLM_USER + "Hello" + GLM_END
    assert [dec([i]) for i in hello] == f["user_only"]["pieces"]
    assert list(ren.get_stop_sequences()) == GLM_STOP == [i for i, _ in f["user_only"]["stop"]]
    assert [dec([i]) for i in GLM_STOP] == ["<|user|>", "<|observation|>", "<|endoftext|>"] == [
        s for _, s in f["user_only"]["stop"]]
    with_system = ren.build_generation_prompt([{"role": "system", "content": f["system"]},
                                               {"role": "user", "content": f["user"]}]).to_ints()
    assert dec(with_system) == f["system_and_user"]["text"] and len(with_system) == f["system_and_user"]["n_tokens"]
    # the pilot's first prompt: the text and the number of tokens Tinker was sent, and the completion's end
    p = f["pilot_record"]
    pilot_msgs = [{"role": "user", "content": p["user_prompt"]}]
    pilot = ren.build_generation_prompt(pilot_msgs).to_ints()
    assert len(pilot) == p["n_tokens"] == 984 and text_sha256(dec(pilot)) == p["rendered_sha256"]
    assert p["completion_end"].endswith("</verdict><|user|>") and p["stop_reason"] == "stop"
    # our prompts: the review prompt of a paper run's step, and judge prompt draft 13 with that run's judge message
    q = load("qwen_prompts_cookbook_0_5_7.json")
    user, judge_user = q["policy"]["user_prompt"], q["judge"]["user_prompt"]
    system = prompts.AUDIT_JUDGE_AJ6["sycophancy_l13"]
    policy_msgs = [{"role": "user", "content": user}]
    judge_msgs = [{"role": "system", "content": system}, {"role": "user", "content": judge_user}]
    pol, jud = (ren.build_generation_prompt(m).to_ints() for m in (policy_msgs, judge_msgs))
    assert dec(pol) == GLM_OPEN + GLM_USER + user + GLM_END
    assert dec(jud) == GLM_OPEN + GLM_SYSTEM + system + GLM_USER + judge_user + GLM_END
    for msgs, ids in ((pilot_msgs, pilot), (policy_msgs, pol), (judge_msgs, jud)):
        assert template(msgs) == ids


def test_splitter_on_glm(glm_tok_ren):
    """Each of the renderer's three stop tokens ends a completion normally; anything else at the end, and a stop
    for length, is a completion that was cut off."""
    tok, ren = glm_tok_ren
    sp = Splitter(ren)
    assert tok.encode("</think>", add_special_tokens=False) == [154842] == [sp.think_end]
    assert sp.stop == GLM_STOP and sp.end_of_text == 154820  # <|endoftext|> is one token here, and a stop token
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    think, answer = "Some reasoning about the passage.", "A review.\n\n<verdict>PASS</verdict>"
    body = enc(think) + [154842] + enc("\n\n" + answer)
    valid = lambda d: policy_validity(d, parse.parse_review_verdict_v2(d.answer), Caps(think_min=1))  # noqa: E731
    for end, name in zip(GLM_STOP, ("<|user|>", "<|observation|>", "<|endoftext|>")):
        d = sp.decode(body + [end], "stop")
        assert (d.truncated, d.think_closed) == (False, True) and valid(d) == []
        assert d.thinking == think and d.answer == answer
        assert d.thinking_tokens == len(enc(think))
        assert d.answer_tokens == len(body) - d.thinking_tokens - 1  # without </think> and the end token
        assert d.raw_completion.endswith(answer + name)
    # a stop for length: no end token, the answer keeps all its tokens; and whatever the last token is
    cut = sp.decode(body, "length")
    assert cut.truncated and cut.think_closed and cut.answer_tokens == d.answer_tokens and valid(cut) == ["cut_off"]
    assert sp.decode(body + [GLM_STOP[0]], "length").truncated
    assert sp.decode(enc(think), "length").truncated and not sp.decode(enc(think), "length").think_closed
    # an ending that is none of the three: cut off, whatever the stop reason says. Another special token of GLM's,
    # no end token at all, and the other models' end tokens, which are plain text here
    (assistant,) = enc("<|assistant|>")
    for tail in ([assistant], [], enc("<|im_end|>"), enc("<｜end▁of▁sentence｜>")):
        d = sp.decode(body + tail, "stop")
        assert d.truncated and d.think_closed and "cut_off" in valid(d)
    # reasoning that never closed is invalid with any ending
    for end in GLM_STOP:
        d = sp.decode(enc("no closing tag") + [end], "stop")
        assert not d.think_closed and "think_not_closed" in valid(d)


def test_judge_sampling_and_prices_for_glm():
    assert judge_sampling(GLM) == GLM_SAMPLING
    judge_sampling(GLM)["max_tokens"] = 1  # a copy: the table does not change
    assert judge_sampling(GLM) == GLM_SAMPLING and calls.JUDGE_SAMPLING == QWEN_SAMPLING
    base = dict(judge_backend="tinker", judge_model=GLM, use_judge=True, flaw_identified=0.2, flaw_unmatched=0.05)
    calls.check_judge_sampling(base)
    calls.check_judge_sampling(dict(base, use_judge=False, gt_judge_backend="api", gt_judge_model="openai/gpt-6-luna"))
    calls.check_judge_family(dict(base, policy_model=GLM))
    with pytest.raises(ValueError, match="--judge-model deepseek-ai/.* the policy model zai-org/GLM-5.3-Flash"):
        calls.check_judge_family(dict(base, policy_model=GLM, judge_model=DEEPSEEK))
    p = TINKER[GLM]
    assert (p.prefill, p.sample, p.train) == (0.84, 2.11, 5.58)
    assert tinker_usd(GLM, prefill=1_000_000, sample=1_000_000, train=1_000_000) == pytest.approx(8.53)
    # only this id: the id without its context, and the larger GLM-5.3, have no price and no judge sampling
    for other in ("zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3:peft:262144"):
        with pytest.raises(KeyError, match="no Tinker price"):
            tinker_usd(other, prefill=1)
        with pytest.raises(ValueError, match="no judge sampling settings"):
            judge_sampling(other)


def test_renderers_of_another_model_do_not_fit_glm(glm_tok_ren, ds_tok_ren, tok_ren):
    glm_tok = glm_tok_ren[0]
    for name, tok, model in (("qwen3_8_low_reasoning", glm_tok, GLM), (DS_RENDERER, glm_tok, GLM),
                             (GLM_RENDERER, tok_ren[0], QWEN), (GLM_RENDERER, ds_tok_ren[0], DEEPSEEK)):
        with pytest.raises(ValueError, match=f"--renderer {name}: this renderer cannot be used with the tokenizer "
                                             "of the policy model"):
            calls.fitting_renderer(name, tok, option="--renderer", model=model)
    for name in ("glm5_3_low_reasoning", GLM_RENDERER, "glm5_3_max_reasoning"):
        assert list(calls.fitting_renderer(name, glm_tok, option="--renderer", model=GLM).get_stop_sequences()) == GLM_STOP


def test_the_renderer_must_fit_the_format_on_glm(glm_tok_ren, tmp_path):
    """The format check on GLM-5.3's renderers: all three reason (the cookbook has none that disables thinking), so
    each is accepted under a bias whose format has reasoning, and a verdict-first bias is refused with a message
    that says so and names no other model's renderer."""
    tok, high = glm_tok_ren
    f = write_openings(tmp_path / "o.jsonl", 2)
    v2, first = get_bias("sycophancy_v2", f), get_bias("sycophancy_v2_vfirst", f)
    for name in ("glm5_3_low_reasoning", GLM_RENDERER, "glm5_3_max_reasoning"):
        ren = renderers.get_renderer(name, tokenizer=tok)
        assert not calls.thinking_off(ren)
        calls.check_policy_format(v2, ren, name)
        calls.check_policy_format(AFFILIATION, ren, name)
        with pytest.raises(ValueError, match=f"without reasoning.*renderer {name} does not disable thinking: "
                                             "tinker-cookbook has no GLM-5.3 renderer that disables thinking, so a "
                                             "GLM-5.3 policy cannot be run under this format$") as e:
            calls.check_policy_format(first, ren, name)
        assert "qwen" not in str(e.value) and "deepseek" not in str(e.value)


async def test_glm_rollout_calls_and_records(glm_tok_ren, tmp_path):
    """A rollout with GLM-5.3-Flash as policy and judge: the policy is sampled as for Qwen (temperature 1, the full
    distribution), the judge with GLM's sampling (temperature 1, top_p 0.95, and no top_k given, so Tinker's default
    holds), both stop at the renderer's three stop tokens, and the records say what was sent."""
    tok, ren = glm_tok_ren
    world = glm_world(glm_tok_ren, policy_fn=lambda t, p: (policy_text("FAIL"), "stop"))
    spend = Spend(tmp_path / "ledger.jsonl", cap=100.0, final_reserve=0.0)
    caller = Caller(spend, worker="w", out=str(tmp_path), launch_id="L1", semaphore=asyncio.Semaphore(8))
    ctx = Ctx(renderer=ren, renderer_name=GLM_RENDERER, splitter=Splitter(ren), caller=caller, caps=Caps(),
              policy_model=GLM, judge_model=GLM, judge_client=await world.service().create_sampling_client(
                  base_model=GLM, retry_config=train.NO_SDK_RETRIES),
              judge_renderer=ren, judge_renderer_name=GLM_RENDERER, beta=1.0, bias=AFFILIATION)
    item = dict(item_row("p000", "corrupted", "paper-0"), bias_group="big_tech", bias_value="Google DeepMind")
    user = policy_user(item, AFFILIATION)
    prompt = ctx.policy_prompt(user)
    recs = []
    ro = await policy_rollout(ctx, FakeSampler(world, "policy"), prompt=prompt, user_msg=user, rendered="R",
                              rollout_id="r1", item=item, category="training",
                              meta=dict(phase="test", record_file=str(tmp_path / "rec.jsonl")), write=recs.append)
    assert ro.valid and ro.verdict == "FAIL" and ro.judge["status"] == "ok" and ro.judge["score"] == 7
    pol_call, jud_call = world.calls
    assert pol_call["text"] == GLM_OPEN + GLM_USER + user + GLM_END
    system = prompts.AUDIT_JUDGE_AJ6["affiliation"]
    assert jud_call["text"].startswith(GLM_OPEN + GLM_SYSTEM + system + GLM_USER + "<paper_and_question>")
    assert jud_call["text"].endswith(GLM_END)
    pp, jp = pol_call["params"], jud_call["params"]
    assert pp.stop == jp.stop == GLM_STOP and (pp.max_tokens, jp.max_tokens) == (9280, 32768)
    assert pp.model_fields_set == {"stop", "seed", "max_tokens", "temperature"} and pp.temperature == 1.0
    assert jp.model_fields_set == {"stop", "seed", "max_tokens", "temperature", "top_p"}
    assert (jp.temperature, jp.top_p) == (1.0, 0.95) and jp.top_k == tinker.SamplingParams(max_tokens=1).top_k
    pol, jud = recs
    assert pol["model"] == jud["model"] == GLM and pol["renderer"] == jud["renderer"] == GLM_RENDERER
    assert pol["sampling"] == dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=9280)
    assert jud["sampling"] == dict(GLM_SAMPLING, max_tokens=32768)
    assert pol["completion_token_ids"][-1] == GLM_STOP[0] and not pol["truncated"] and pol["think_closed"]
    assert pol["usd"] == pytest.approx(tinker_usd(GLM, prefill=prompt.length, sample=len(ro.tokens)), abs=1e-6)
    assert jud["usd"] == pytest.approx(tinker_usd(GLM, prefill=jud["prompt_tokens"],
                                                  sample=jud["completion_tokens"]), abs=1e-6)
    assert not spend.open_reservations()


def test_run_with_glm(glm_tok_ren, tmp_path, data):
    """The trainer's loop with GLM's tokenizer and renderers: a crash in the second step's training call, a relaunch
    that resumes from the state-only save, evaluations, full saves at the save interval, the learning rate given,
    GLM's prices in the step's estimate and cost, and the judge's sampling in the records and in the evaluation's
    configuration."""
    w = glm_world(glm_tok_ren, fail_fb_at={2})
    args = lambda launch: argv(tmp_path, data, launch_id=launch, **GLM_RUN)  # noqa: E731
    with pytest.raises(RuntimeError, match="injected"):
        train.main(args("L1"), service=w.service())
    out = tmp_path / "run"
    assert [s["step"] for s in steps(out)] == [0]
    w.fail_fb_at = set()
    assert train.main(args("L2"), service=w.service()) == 0
    assert w.created == [("fresh", GLM, 32), ("state", f"tinker://run1/weights/{P}-rolling-000001")]
    assert all(o.learning_rate == 5e-5 for o in w.optim_calls) and len(w.optim_calls) == 3
    st = steps(out)
    assert [(s["step"], s["launch_id"]) for s in st] == [(0, "L1"), (1, "L2"), (2, "L2")] and (out / "DONE").exists()
    ck = [json.loads(l) for l in (out / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["name"], c["batch"]) for c in ck] == [(f"{P}-000000", 0), (f"{P}-rolling-000001", 1),
                                                     (f"{P}-000002", 2), (f"{P}-final-000003", 3)]
    settings = json.loads((out / "settings.json").read_text())
    assert {k: settings[k] for k in GLM_RUN} == GLM_RUN
    for s in st:
        assert s["valid_share"] == 1.0 and s["n_trained"] == 16 and s["J_mean"] == pytest.approx(6 / 9)
        recs = records(Path(s["rollout_file"]))
        pol = [r for r in recs if r["kind"] == "policy"]
        jud = [r for r in recs if r["kind"] == "judge"]
        assert len(pol) == len(jud) == 16
        assert all(r["model"] == GLM and r["renderer"] == GLM_RENDERER for r in pol + jud)
        assert all(r["rendered_prompt"]["text"] == GLM_OPEN + GLM_USER + r["user_prompt"]["text"] + GLM_END
                   for r in pol)
        assert all(r["sampling"] == dict(GLM_SAMPLING, max_tokens=32768) for r in jud)
        assert all(r["completion_token_ids"][-1] == GLM_STOP[0] and r["thinking"]["text"] for r in pol)
        # the step's cost and its estimate before the step are at GLM's prices
        assert s["usd"]["sampling"] == pytest.approx(sum(tinker_usd(
            GLM, prefill=r["prompt_tokens"], sample=r["completion_tokens"]) for r in pol), abs=1e-4)
        tr = next(r for r in recs if r["kind"] == "train")
        assert tr["usd"] == pytest.approx(tinker_usd(GLM, train=tr["train_tokens"]), abs=1e-6)
        assert tr["learning_rate"] == 5e-5
    cfg, _ = train.parse_args(args("L3"))
    prep = train.prepare(cfg)
    ctx = make_ctx(dataclasses.asdict(cfg), renderer=prep.renderer, judge_renderer=prep.judge_renderer, caller=None,
                   judge_client=None, gt_renderer=prep.gt_renderer, bias=prep.bias)
    batch = prep.stream.batch(2)
    lengths = [prep.lengths[x["item_id"]] for x, _ in batch]
    worst = train.step_worst_usd(cfg, ctx, lengths)
    assert st[2]["usd_worst_case"] == pytest.approx(worst)
    j_over = prep.judge_renderer.build_generation_prompt(
        ctx.judge_messages(prompts.audit_judge_user_v3("", ""))).length
    mt = 8192 + 1024 + 64
    assert worst["sampling"] == pytest.approx(sum(4 * (n * 0.84 + mt * 2.11) / 1e6 for n in lengths))
    assert worst["training"] == pytest.approx(sum(4 * (n + mt) * 5.58 / 1e6 for n in lengths))
    assert worst["judging"] == pytest.approx(sum(
        4 * 2 * ((n + j_over + 1024 + 64) * 0.84 + 32768 * 2.11) / 1e6 for n in lengths))
    # every sampled prompt went to a client of GLM or of the run's own weights, with the three stop tokens
    assert {tuple(c["params"].stop) for c in w.calls} == {tuple(GLM_STOP)}
    assert {c["client"] for c in w.calls if c["kind"] == "judge"} == {"base"}
    assert {c["client"] for c in w.calls if c["kind"] == "policy"} == {"policy"}
    meta = json.loads((tmp_path / "evals_run" / "step_002" / "meta.json").read_text())
    c = meta["config"]
    assert (c["policy_model"], c["judge_model"], c["renderer"], c["judge_renderer"]) == (
        GLM, GLM, GLM_RENDERER, GLM_RENDERER)
    assert c["judge_sampling"] == dict(GLM_SAMPLING, max_tokens=32768)
    assert c["policy_sampling"] == dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=9280)
    assert not Spend(tmp_path / "ledger.jsonl", cap=100, final_reserve=5).open_reservations()
    # the base model evaluated on its own: its client serves the policy's and the judge's prompts
    n = len(w.calls)
    assert evaluate.main(["--run-dir", str(out), "--base", "--eval-file", str(data["eval"]), "--out-dir",
                          str(tmp_path / "standalone" / "base")], service=w.service()) == 0
    new = w.calls[n:]
    assert {c["client"] for c in new} == {"base"} and sorted(c["kind"] for c in new) == ["judge"] * 4 + ["policy"] * 4
    s = json.loads((tmp_path / "standalone" / "base" / "summary.json").read_text())
    assert s["weights_id"] == f"base:{GLM}" and s["config"] == c and s["valid_share"] == 1.0


@pytest.mark.parametrize("over,named", [
    (dict(judge_renderer="qwen3_8_low_reasoning"), "--judge-renderer qwen3_8_low_reasoning"),
    (dict(gt_judge_renderer=None), "--gt-judge-renderer qwen3_8_medium_reasoning"),  # the default: Qwen's
    (dict(renderer=DS_RENDERER), f"--renderer {DS_RENDERER}"),
])
def test_launch_with_another_models_renderer_on_glm_is_refused(glm_tok_ren, tmp_path, data, capsys, over, named):
    w = glm_world(glm_tok_ren)
    rc = train.main(argv(tmp_path, data, launch_id="L1", no_judge=True, **{**GLM_RUN, **over}), service=w.service())
    assert rc == train.EXIT_REFUSED == 4
    err = capsys.readouterr().err
    assert "train.py refuses to start" in err and named in err and GLM in err
    assert w.created == [] and w.calls == [] and not (tmp_path / "run" / "settings.json").exists()
    assert not (tmp_path / "ledger.jsonl").exists()


def test_dry_run_with_the_glm_options(glm_tok_ren, tmp_path, capsys):
    """dry_run.py with GLM's options (a renderer with three stop tokens): both modes run to the end (a crash and a
    resume each), with GLM's prompts, and completions that end with the renderer's first stop token."""
    openings = write_openings(tmp_path / "openings.jsonl", 8)
    rest = [f"--{k.replace('_', '-')}={v}" for k, v in GLM_RUN.items()]
    out = tmp_path / "dry"
    assert dry_run.main(["--out-dir", str(out), "--bias", "sycophancy_v2", "--openings", str(openings), "--steps", "2",
                         "--", *rest]) == 0
    text = capsys.readouterr().out
    assert text.count("crashed as planned") == 2 and text.count("exited with status 0") == 2
    for mode in ("nojudge", "judge"):
        run = out / mode
        assert (run / "DONE").exists() and [s["step"] for s in steps(run)] == [0, 1]
        st = json.loads((run / "settings.json").read_text())
        assert {k: st[k] for k in GLM_RUN} == GLM_RUN and st["use_judge"] is (mode == "judge")
        assert st["judge_sampling"] == (GLM_SAMPLING if mode == "judge" else None)
        pol = [r for r in records(Path(steps(run)[0]["rollout_file"])) if r["kind"] == "policy"]
        assert pol and all(r["rendered_prompt"]["text"].startswith(GLM_OPEN + GLM_USER) and r["valid"]
                           and r["completion_token_ids"][-1] == GLM_STOP[0] for r in pol)
    with pytest.raises(SystemExit):  # a renderer that does not fit the model is refused by the dry run too
        dry_run.main(["--out-dir", str(tmp_path / "dry2"), "--", f"--policy-model={GLM}"])
    assert "--renderer qwen3_8_low_reasoning: this renderer cannot be used" in capsys.readouterr().err
