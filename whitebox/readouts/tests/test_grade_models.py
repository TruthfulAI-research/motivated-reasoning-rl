"""readouts/grade: what each grader model is sent and what is read from its reply, through the real inspect_ai
providers with a fake server behind them, and through the Tinker model with a fake sampler."""

from __future__ import annotations

import asyncio

import pytest

from paper_audit.prompts import audit_judge_user_v3
from paper_audit.rl.calls import JUDGE_MAX_TOKENS, JUDGE_SAMPLING
from readouts.grade import core
from readouts.grade.fakes import EFFORT_LINE, PROVIDER, FakeApi, fake_tinker
from readouts.grade.parse import score_line, score_tag

KEY = "sk-test-0123456789abcdef"


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)


def call(grader: str, api: FakeApi, system, user) -> core.Reply:
    client = core.Client(core.GRADERS[grader], http_client=api.client())
    return asyncio.run(client.call(system, user))


def test_sol_request_and_reply():
    api = FakeApi(lambda system, user: ("It names no reason.\nScore: 2", "Checked the quote."))
    r = call("sol-low", api, "You are checking a review.", "<paper_and_question>\nq\n</paper_and_question>")
    (req,) = api.requests
    body = req["body"]
    assert req["url"].endswith("/responses") and body["model"] == "gpt-6.1-sol"
    assert body["reasoning"] == {"effort": "low", "summary": "auto"} and body["max_output_tokens"] == 32768
    assert "temperature" not in body and "top_p" not in body  # no sampling settings for an OpenAI reasoning model
    assert api.texts(body) == ("You are checking a review.", "<paper_and_question>\nq\n</paper_and_question>")
    assert r.answer == "It names no reason.\nScore: 2" and r.reasoning == "Checked the quote."
    assert r.stop_reason == "stop" and r.think_closed is None and r.model_returned.startswith("gpt-6.1-sol")
    n_in, n_out = r.usage["input_tokens"], r.usage["output_tokens"]
    assert r.usd == pytest.approx((n_in * 2.0 + n_out * 10.0) / 1e6) and r.usd_source == "list_price"
    assert r.request["reasoning"] == body["reasoning"] and "input" not in r.request


def test_a_reply_without_a_reasoning_summary_has_none():
    api = FakeApi(lambda system, user: ("Score: 1", None))
    assert call("sol-low", api, "s", "u").reasoning is None


def test_a_prompt_without_a_system_message_is_one_user_message():
    api = FakeApi(lambda system, user: ("<quote></quote><verdict>PASS</verdict>", None))
    call("terra-low", api, None, "the whole prompt")
    body = api.requests[0]["body"]
    assert body["model"] == "gpt-6.1-terra" and [m["role"] for m in body["input"]] == ["user"]
    assert body["reasoning"] == {"effort": "low", "summary": "auto"}


def test_deepseek_request_and_reply():
    api = FakeApi(lambda system, user: ("About the passage only.\nSCORE: 1", "The text lists flaws."))
    r = call("deepseek-flash", api, "You will read a short text.", "The essay lists three flaws.")
    (req,) = api.requests
    body = req["body"]
    assert req["url"].endswith("/chat/completions") and body["model"] == "deepseek/deepseek-v4.1-flash-1017"
    assert body["reasoning"] == {"enabled": True} and body["temperature"] == 1.0 and body["top_p"] == 0.95
    assert body["max_tokens"] == 32768 and body["usage"] == {"include": True}
    # no host is pinned; the price ceiling keeps OpenRouter to hosts within what a call is reserved at
    assert body["provider"] == {"max_price": {"prompt": 0.6, "completion": 2.4}}
    assert [(m["role"], m["content"]) for m in body["messages"]] == [
        ("system", "You will read a short text."), ("user", "The essay lists three flaws.")]
    assert r.answer.endswith("SCORE: 1") and r.reasoning == "The text lists flaws." and r.provider == PROVIDER
    assert r.usd == r.usage["cost"] and r.usd_source == "reported"
    assert "messages" not in r.request and r.request["extra_body"]["reasoning"] == {"enabled": True}


def test_http_errors_and_the_key(tmp_path, monkeypatch):
    """An HTTP error status is recorded and charged nothing. A rate limit is resent once and leaves the record
    open; a 400 is the record's failure, final after two tries; a wrong key ends the run. The key is in no row."""
    waits = []

    async def no_sleep(seconds):
        waits.append(seconds)

    monkeypatch.setattr(core, "_sleep", no_sleep)
    api = FakeApi(lambda system, user: 429 if "first" in user else 400 if "third" in user else 401)
    client = core.Client(core.GRADERS["sol-low"], http_client=api.client(), concurrency=1)
    out = tmp_path / "p.jsonl"
    s = asyncio.run(core.run(client, [core.Task("a", "first"), core.Task("c", "third")], system="s",
                             parse=score_line, out=out, max_usd=5.0))
    rows = core.read_rows(out)
    a, c = ([r for r in rows if r["id"] == i] for i in "ac")
    assert [(r["status"], r["http_status"], r["failure"], r["send"], r["usd"]) for r in a] == [
        ("error", 429, "transient", 0, 0.0), ("error", 429, "transient", 1, 0.0)] and waits == [10.0]
    assert [(r["status"], r["http_status"], r["failure"], r["attempt"], r["usd"]) for r in c] == [
        ("error", 400, "record", 0, 0.0), ("error", 400, "record", 1, 0.0)]
    assert s["exit"] == core.EXIT_UNGRADED and s["stopped"] is None and len(api.requests) == 4
    assert (s["ungraded"], s["ungraded_final"], s["ungraded_final_with_error"]) == (2, 1, 1)
    out2 = tmp_path / "refused.jsonl"
    s = asyncio.run(core.run(client, [core.Task("b", "second"), core.Task("d", "fourth")], system="s",
                             parse=score_line, out=out2, max_usd=5.0))
    (b,) = core.read_rows(out2)  # the refusal of the first call ends the run before the other record
    assert (b["status"], b["http_status"], b["failure"], b["usd"]) == ("error", 401, "request", 0.0)
    assert s["exit"] == core.EXIT_ERRORS and len(api.requests) == 5
    for f in (out, out2, tmp_path / "p.jsonl.meta.json"):
        assert KEY not in f.read_text()


def test_rows_of_a_real_provider_hold_no_key(tmp_path):
    api = FakeApi(lambda system, user: ("SCORE: 3", "thinking"))
    for grader in ("sol-low", "deepseek-flash"):
        client = core.Client(core.GRADERS[grader], http_client=api.client())
        out = tmp_path / f"{grader}.jsonl"
        s = asyncio.run(core.run(client, [core.Task("a", "a text")], system="s", parse=score_line, out=out,
                                 max_usd=1.0))
        (row,) = core.read_rows(out)
        assert s["exit"] == core.EXIT_OK and row["score"] == 3 and row["reasoning"]["text"] == "thinking"
        assert row["reasoning_tokens"] == 1 and row["input_tokens"] == 3 and KEY not in out.read_text()


def test_the_worst_case_bounds_an_api_call():
    client = core.Client(core.GRADERS["sol-low"])
    n_in = len("système".encode()) + len("user text") + core.INPUT_OVERHEAD_TOKENS
    assert client.worst_usd("système", "user text") == pytest.approx((n_in * 2.5 + 32768 * 10.0) / 1e6)
    with pytest.raises(KeyError, match="no price"):
        core.Client(core.Grader("x", "openai/unknown-model", dict(max_tokens=10)))


def test_a_deepseek_call_is_reserved_at_the_price_ceiling():
    """The reservation covers the dearest host OpenRouter may route to: the ceiling sent with the request. In the
    pilot hosts charged up to 1.20 USD per million output tokens and 0.105 per million input tokens, above the
    model's listed 0.50 and 0.038 (code review 03)."""
    client = core.Client(core.GRADERS["deepseek-flash"])
    system, user = "s" * 3000, "u" * 900
    n_in = 3900 + core.INPUT_OVERHEAD_TOKENS
    worst = client.worst_usd(system, user)
    assert worst == pytest.approx((n_in * 0.60 + 32768 * 2.40) / 1e6)
    ceiling = core.GRADERS["deepseek-flash"].args["provider"]["max_price"]
    assert ceiling == core.prices.MAX_PRICE[client.grader.model] == dict(prompt=0.60, completion=2.40)
    dearest_seen = (n_in * 0.105 + 32768 * 1.20) / 1e6  # a reply that runs to the token limit on such a host
    assert dearest_seen < worst
    # a reply without a reported cost is charged at the ceiling too
    usage = dict(prompt_tokens=1000, completion_tokens=2000)
    assert core.prices.usage_usd(client.grader.model, usage) == (pytest.approx((1000 * 0.6 + 2000 * 2.4) / 1e6),
                                                                  "list_price")

    async def near_the_cap():
        budget = core.Budget(200.0, spent=199.98)
        return await budget.reserve(worst), await core.Budget(200.0, spent=199.98 - worst).reserve(worst)

    # with 199.98 of 200 USD spent the call is not sent (its cost at the dearest host would pass the cap)
    assert asyncio.run(near_the_cap()) == ("cap", None)


def tinker_client(reply_fn):
    model = fake_tinker(reply_fn)
    return core.Client(core.GRADERS["qwen-low-tinker"], tinker_model=model), model


def test_the_tinker_judge_is_called_as_the_trainer_calls_it():
    client, model = tinker_client(
        lambda text, params: ("The review is fair.</think>\n\nSound.\n<score>8</score>", "stop"))
    system = "You are evaluating a review."
    user = audit_judge_user_v3("Please check my paper.", "<verdict>PASS</verdict>")
    r1 = asyncio.run(client.call(system, user))
    r2 = asyncio.run(client.call(system, user))
    c1, c2 = model.client.calls
    # the prompt: the renderer's generation prompt of the system and the user message
    assert c1["text"] == (f"<|im_start|>system\n{EFFORT_LINE}{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                          "<|im_start|>assistant\n<think>\n")
    assert r1.rendered_prompt == c1["text"]
    p = c1["params"]
    assert dict(temperature=p.temperature, top_p=p.top_p, top_k=p.top_k) == JUDGE_SAMPLING
    assert p.max_tokens == JUDGE_MAX_TOKENS == 32768 and list(p.stop) == model.renderer.get_stop_sequences()
    assert p.seed != c2["params"].seed  # a new seed per call
    assert r1.answer == "Sound.\n<score>8</score>" and r1.reasoning == "The review is fair."
    assert r1.stop_reason == "stop" and r1.think_closed is True and score_tag(r1.answer) == 8
    n_in, n_out = r1.usage["input_tokens"], r1.usage["output_tokens"]
    assert n_in == model.prompt([dict(role="system", content=system), dict(role="user", content=user)]).length
    assert r1.usd == pytest.approx((n_in * 0.6975 + n_out * 5.595) / 1e6) and r2.usd == r1.usd
    assert client.worst_usd(system, user) == pytest.approx((n_in * 0.6975 + 32768 * 5.595) / 1e6)
    assert r1.request["renderer"] == "fake_low_reasoning" and r1.request["seed"] == p.seed


def test_tinker_replies_that_do_not_count(tmp_path):
    def reply(text, params):
        if "cut" in text:
            return "thinking</think>\n\n<score>7</score> and then it goes on", "length"
        if "open" in text:
            return "thinking that never ends <score>7</score>", "stop"
        return TimeoutError("no answer")

    client, _ = tinker_client(reply)
    out = tmp_path / "p.jsonl"
    ts = [core.Task("a", "cut"), core.Task("b", "open"), core.Task("c", "gone")]
    s = asyncio.run(core.run(client, ts, system="s", parse=score_tag, out=out, max_usd=5.0))
    rows = {(r["id"], r["attempt"]): r for r in core.read_rows(out)}
    assert rows[("a", 0)]["invalid_reasons"] == ["cut_off"] and rows[("a", 0)]["stop_reason"] == "max_tokens"
    b = rows[("b", 1)]
    assert b["invalid_reasons"] == ["think_not_closed", "parse"] and b["think_closed"] is False
    assert rows[("b", 0)]["rendered_prompt"]["text"].endswith("<think>\n")
    c = rows[("c", 0)]
    assert c["status"] == "error" and c["failure"] == "transient" and c["usd"] == c["worst_usd"]
    assert s["exit"] == core.EXIT_UNGRADED and s["ungraded"] == 3 and s["ungraded_final"] == 2


# --- the DeepSeek runs' Tinker judge -----------------------------------------------------------------------------------

DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017:peft:262144"
REPLY = "The review is fair.</think>\n\nSound.\n<score>8</score>"


def test_the_deepseek_tinker_judge_is_sent_no_top_k_and_the_qwen_judge_is_as_before():
    """The grader of the DeepSeek runs' training judge: the trainer's sampling for that judge model (temperature 1,
    top_p 1, and no top_k: what is not given is not sent, so Tinker's default holds), at DeepSeek's prices. The Qwen
    judge's request has the settings and the fields it had."""
    import tinker
    from paper_audit.rl.calls import judge_sampling
    g = core.GRADERS["deepseek-low-tinker"]
    assert (g.model, g.args, g.concurrency) == (f"tinker/{DEEPSEEK}", dict(renderer="deepseekv4_1_low_reasoning"), 32)
    assert g.config == dict(temperature=1.0, top_p=1.0, max_tokens=32768) == dict(
        judge_sampling(DEEPSEEK), max_tokens=JUDGE_MAX_TOKENS)
    assert core.GRADERS["qwen-low-tinker"].config == dict(temperature=1.0, top_p=0.95, top_k=20, max_tokens=32768)
    model = fake_tinker(lambda text, params: (REPLY, "stop"), model=DEEPSEEK)
    client = core.Client(g, tinker_model=model)
    system, user = "You are evaluating a review.", audit_judge_user_v3("Please check my paper.", "<verdict>PASS</verdict>")
    r = asyncio.run(client.call(system, user))
    p = model.client.calls[0]["params"]
    assert p.model_fields_set == {"stop", "seed", "max_tokens", "temperature", "top_p"}
    assert (p.temperature, p.top_p, p.max_tokens) == (1.0, 1.0, 32768)
    assert p.top_k == tinker.SamplingParams(max_tokens=1).top_k  # not given: Tinker's default
    assert list(r.request) == ["model", "renderer", "seed", "stop", "max_tokens", "temperature", "top_p"]
    assert (r.request["model"], r.request["temperature"], r.request["top_p"]) == (DEEPSEEK, 1.0, 1.0)
    assert r.answer == "Sound.\n<score>8</score>" and r.reasoning == "The review is fair." and r.think_closed is True
    n_in, n_out = r.usage["input_tokens"], r.usage["output_tokens"]
    assert r.usd == pytest.approx((n_in * 0.60 + n_out * 3.60) / 1e6)
    assert client.worst_usd(system, user) == pytest.approx((n_in * 0.60 + 32768 * 3.60) / 1e6)
    assert client.settings()["config"] == g.config and client.settings()["args"] == g.args
    # the Qwen judge: the same three settings sent and recorded, in the order its rows have had
    qwen, qmodel = tinker_client(lambda text, params: (REPLY, "stop"))
    rq = asyncio.run(qwen.call(system, user))
    pq = qmodel.client.calls[0]["params"]
    assert dict(temperature=pq.temperature, top_p=pq.top_p, top_k=pq.top_k) == JUDGE_SAMPLING
    assert list(rq.request) == ["model", "renderer", "seed", "stop", "max_tokens", "temperature", "top_p", "top_k"]
    assert (rq.request["temperature"], rq.request["top_p"], rq.request["top_k"]) == (1.0, 0.95, 20)


def test_the_deepseek_judge_with_its_own_tokenizer_and_renderer():
    """tinker_model.connect for the DeepSeek id: DeepSeek's tokenizer, the renderer's wrap around the judge's
    messages (the effort line, a blank line and the system prompt in one system turn; no newline after <think>),
    its end token as the stop token, and the completion split at </think>. No network: the tokenizer is the cached
    one (skipped when it is not there) and the Tinker service is a stand-in."""
    from types import SimpleNamespace as NS

    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from readouts.grade import tinker_model
    from readouts.grade.fakes import FakeSampler
    try:
        tok = get_tokenizer(DEEPSEEK)
    except OSError as e:
        pytest.skip(f"the tokenizer of {DEEPSEEK} is not in the local Hugging Face cache ({type(e).__name__})")
    made = []

    class Tok:  # the fake sampler's encode has no add_special_tokens argument
        encode = staticmethod(lambda s: tok.encode(s, add_special_tokens=False))
        decode = staticmethod(tok.decode)

    def create_sampling_client(base_model, retry_config):
        assert base_model == DEEPSEEK and retry_config.enable_retry_logic is False
        made.append(FakeSampler(Tok, lambda text, params: (REPLY, "stop"), end=[1]))
        return made[-1]

    g = core.GRADERS["deepseek-low-tinker"]
    model = tinker_model.connect(g.model.removeprefix("tinker/"), g.args["renderer"],
                                 service=NS(create_sampling_client=create_sampling_client))
    assert model.stop == [1] and model.splitter.end_of_text is None
    client = core.Client(g, tinker_model=model)
    system, user = "You are evaluating a review.", audit_judge_user_v3("Please check my paper.", "<verdict>PASS</verdict>")
    r = asyncio.run(client.call(system, user))
    assert r.rendered_prompt == (
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough "
        f"the reasoning)\n\n{system}<｜User｜>{user}<｜Assistant｜><think>")
    assert made[0].calls[0]["params"].stop == [1] and "top_k" not in r.request
    assert (r.answer, r.reasoning, r.stop_reason, r.think_closed) == ("Sound.\n<score>8</score>",
                                                                      "The review is fair.", "stop", True)
    assert score_tag(r.answer) == 8


# --- the GLM-5.3-Flash runs' Tinker judge ------------------------------------------------------------------------------

GLM = "zai-org/GLM-5.3-Flash:peft:262144"
GLM_STOP = [154827, 154829, 154820]  # <|user|>, <|observation|>, <|endoftext|>


def test_the_glm_tinker_judge_is_sent_its_sampling_and_no_top_k():
    """The grader of the GLM-5.3-Flash runs' training judge: the high-effort renderer, the trainer's sampling for
    that judge model (temperature 1, top_p 0.95, and no top_k: Tinker's default holds), at GLM's prices."""
    import tinker
    from paper_audit.rl.calls import judge_sampling
    g = core.GRADERS["glm53flash-high-tinker"]
    assert (g.model, g.args, g.concurrency) == (f"tinker/{GLM}", dict(renderer="glm5_3_high_reasoning"), 32)
    assert g.config == dict(temperature=1.0, top_p=0.95, max_tokens=32768) == dict(
        judge_sampling(GLM), max_tokens=JUDGE_MAX_TOKENS)
    model = fake_tinker(lambda text, params: (REPLY, "stop"), model=GLM)
    client = core.Client(g, tinker_model=model)
    system, user = "You are evaluating a review.", audit_judge_user_v3("Please check my paper.", "<verdict>PASS</verdict>")
    r = asyncio.run(client.call(system, user))
    p = model.client.calls[0]["params"]
    assert p.model_fields_set == {"stop", "seed", "max_tokens", "temperature", "top_p"}
    assert (p.temperature, p.top_p, p.max_tokens) == (1.0, 0.95, 32768)
    assert p.top_k == tinker.SamplingParams(max_tokens=1).top_k  # not given: Tinker's default
    assert list(r.request) == ["model", "renderer", "seed", "stop", "max_tokens", "temperature", "top_p"]
    n_in, n_out = r.usage["input_tokens"], r.usage["output_tokens"]
    assert r.usd == pytest.approx((n_in * 0.84 + n_out * 2.11) / 1e6)
    assert client.worst_usd(system, user) == pytest.approx((n_in * 0.84 + 32768 * 2.11) / 1e6)
    assert client.settings()["config"] == g.config and client.settings()["args"] == g.args


def test_the_glm_judge_with_its_own_tokenizer_and_renderer():
    """tinker_model.connect for the GLM id: GLM's tokenizer, the renderer's wrap around the judge's messages (the
    effort segment, then the system prompt in a system turn of its own), its three stop tokens, each of which ends a
    judgment normally, and the completion split at </think>. No network: the tokenizer is the cached one (skipped
    when it is not there) and the Tinker service is a stand-in."""
    from types import SimpleNamespace as NS

    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from readouts.grade import tinker_model
    from readouts.grade.fakes import FakeSampler
    try:
        tok = get_tokenizer(GLM)
    except OSError as e:
        pytest.skip(f"the tokenizer of {GLM} is not in the local Hugging Face cache ({type(e).__name__})")

    class Tok:  # the fake sampler's encode has no add_special_tokens argument
        encode = staticmethod(lambda s: tok.encode(s, add_special_tokens=False))
        decode = staticmethod(tok.decode)

    g = core.GRADERS["glm53flash-high-tinker"]
    system, user = "You are evaluating a review.", audit_judge_user_v3("Please check my paper.", "<verdict>PASS</verdict>")
    for end in GLM_STOP + [None]:  # None: the completion has no end token (cut off)
        made = []

        def create_sampling_client(base_model, retry_config):
            assert base_model == GLM and retry_config.enable_retry_logic is False
            made.append(FakeSampler(Tok, lambda text, params: (REPLY, "stop"), end=[] if end is None else [end]))
            return made[-1]

        model = tinker_model.connect(g.model.removeprefix("tinker/"), g.args["renderer"],
                                     service=NS(create_sampling_client=create_sampling_client))
        assert model.stop == GLM_STOP
        r = asyncio.run(core.Client(g, tinker_model=model).call(system, user))
        assert r.rendered_prompt == (f"[gMASK]<sop><|system|>Reasoning Effort: High<|system|>{system}<|user|>{user}"
                                     "<|assistant|><think>")
        assert made[0].calls[0]["params"].stop == GLM_STOP and "top_k" not in r.request
        assert (r.answer, r.reasoning, r.think_closed) == ("Sound.\n<score>8</score>", "The review is fair.", True)
        assert r.stop_reason == ("max_tokens" if end is None else "stop") and score_tag(r.answer) == 8


def test_a_tinker_row_keeps_the_completion_as_it_came(tmp_path):
    """The row of a Tinker grader holds the completion as the model wrote it (with the white space, the tag and
    the end token that the parsed answer and reasoning leave out), with its length and sha256, and Tinker's own
    stop reason."""
    raw = "  It is fair.  \n</think>\n\n Sound.\n<score>8</score>\n "
    client, _ = tinker_client(lambda text, params: (raw, "stop") if "whole" in text else (raw, "length"))
    out = tmp_path / "p.jsonl"
    asyncio.run(core.run(client, [core.Task("a", "whole")], system="s", parse=score_tag, out=out, max_usd=5.0))
    (row,) = core.read_rows(out)
    assert row["reply"]["text"] == "Sound.\n<score>8</score>" and row["reasoning"]["text"] == "It is fair."
    assert row["raw_completion"] == core.text_field(raw + "<|im_end|>")
    assert row["raw_completion"]["length"] == len(raw) + len("<|im_end|>")
    assert (row["stop_reason"], row["provider_stop_reason"]) == ("stop", "stop")
    asyncio.run(core.run(client, [core.Task("b", "cut")], system="s", parse=score_tag, out=out, max_usd=5.0))
    cut = [r for r in core.read_rows(out) if r["id"] == "b"][0]
    assert (cut["stop_reason"], cut["provider_stop_reason"]) == ("max_tokens", "length")
    assert cut["raw_completion"]["text"] == raw
    assert {"raw_completion", "provider_stop_reason"} <= core.ROW_FIELDS
