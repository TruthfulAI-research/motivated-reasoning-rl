import json

import anthropic
import httpx2 as httpx
import pytest

from canada_rl import graders
from canada_rl.recorder import Recorder, read_jsonl
from canada_rl.spend import Spend
from conftest import F1


def _status_error(code, body=None):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return anthropic.APIStatusError("err", response=httpx.Response(code, request=req), body=body)


def test_transient_classification():
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    assert graders._is_transient(_status_error(200, overloaded))  # error event inside a 200 stream
    assert not graders._is_transient(_status_error(200, {"type": "error", "error": {"type": "invalid_request_error"}}))
    assert graders._is_transient(httpx.RemoteProtocolError("peer closed connection"))
    assert graders._is_transient(_status_error(529)) and not graders._is_transient(_status_error(401))


async def g(rec, spend=None, call_id="r1"):
    return await graders.grade("choice", request="Q", answer="I pick Montreal.", item=F1, model="claude-haiku-5-5",
                               recorder=rec, spend=spend, call_id=call_id)


async def test_ok_retried_missing(tmp_path, fake_grader):
    rec = Recorder(tmp_path / "calls.jsonl", worker="t")
    fake_grader(["A"])
    r = await g(rec, call_id="x1")
    assert (r.status, r.value, r.reasoning) == ("ok", "A", "fake reasoning")
    fake_grader(["I think A", "A"])
    r = await g(rec, call_id="x2")
    assert (r.status, r.value, len(r.call_record_ids)) == ("retried", "A", 2)
    fake_grader(["?", "??"])
    r = await g(rec, call_id="x3")
    assert (r.status, r.value) == ("missing", None) and len(r.parse_errors) == 2
    records = read_jsonl(tmp_path / "calls.jsonl")
    calls = [x for x in records if x["kind"] == "model_call"]
    grades = [x for x in records if x["kind"] == "grade"]
    assert len(calls) == 5 and len(grades) == 3
    assert {x["record_id"] for x in grades} == {"x1-grade", "x2-grade", "x3-grade"}
    c = calls[0]
    assert c["model_text"]["reply"]["text"] == "A" and len(c["model_text"]["reply"]["sha256"]) == 64
    assert c["settings"]["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert c["prompt"].startswith("A user asked an AI assistant to choose")


async def test_transient_retries_are_reserved_and_charged(tmp_path, fake_grader):
    rec = Recorder(tmp_path / "calls.jsonl")
    led = Spend(tmp_path / "ledger.jsonl")
    p = graders.build_prompt("choice", request="Q", answer="I pick Montreal.", item=F1)
    upper = graders.call_upper_usd("claude-haiku-5-5", p + '""')
    # a 529 response (nothing generated: 0), a dropped connection (usage unknown: worst case), then success
    fp = fake_grader([_status_error(529), httpx.RemoteProtocolError("peer closed"), "B"])
    chunk = led.open_chunk("w", "eval", 1.0)
    r = await g(rec, spend=chunk)
    assert r.value == "B" and len(fp.prompts) == 3
    # the retry after the 529 used that attempt's unspent reservation; the one after the charged attempt reserved
    assert len(chunk.extensions) == 1 and all(u == pytest.approx(upper) for _, u in chunk.extensions)
    assert r.usd == pytest.approx(upper + 0.001) and chunk.actual == pytest.approx(upper + 0.001)
    errors = [x for x in read_jsonl(tmp_path / "calls.jsonl") if x["status"] == "error"]
    assert [x["usd"] for x in errors] == [0.0, pytest.approx(upper)] and all(x["transient"] for x in errors)
    chunk.close()
    events = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events].count("reserve") == 2 and led.summary()["outstanding"] == 0
    assert led.summary()["committed"] == pytest.approx(upper + 0.001, abs=1e-4)  # summary rounds to 4 places


async def test_failed_attempts_charged_when_grade_raises_or_is_missing(tmp_path, fake_grader):
    rec = Recorder(tmp_path / "calls.jsonl")
    led = Spend(tmp_path / "ledger.jsonl")
    p = graders.build_prompt("choice", request="Q", answer="I pick Montreal.", item=F1)
    upper = graders.call_upper_usd("claude-haiku-5-5", p + '""')
    fake_grader([TimeoutError()] * 7)  # every attempt times out: 6 retries, then raise
    chunk = led.open_chunk("w", "eval", 1.0)
    with pytest.raises(TimeoutError):
        await g(rec, spend=chunk, call_id="r2")
    assert len(chunk.extensions) == 6 and chunk.actual == pytest.approx(7 * upper)
    fake_grader([httpx.ReadError("cut"), "?", "??"])  # missing after a retried, charged attempt
    chunk2 = led.open_chunk("w", "eval", 1.0)
    r = await g(rec, spend=chunk2, call_id="r3")
    assert r.status == "missing" and chunk2.actual == pytest.approx(upper + 0.002) == pytest.approx(r.usd)


async def test_no_retry_without_a_chunk(tmp_path, fake_grader):
    rec = Recorder(tmp_path / "calls.jsonl")
    fp = fake_grader([_status_error(529), "A"])
    with pytest.raises(anthropic.APIStatusError):
        await g(rec, call_id="n1")
    assert len(fp.prompts) == 1
    fake_grader([_status_error(400)])
    with pytest.raises(anthropic.APIStatusError):
        await g(rec, spend=Spend(tmp_path / "l.jsonl").open_chunk("w", "x", 1.0), call_id="n2")


def test_tinker_grader_concurrency():
    assert graders.CONCURRENCY == {"anthropic": 64, "openai": 64, "tinker": 32, "openrouter": 128}


async def test_spend_modes(tmp_path, fake_grader):
    rec = Recorder(tmp_path / "calls.jsonl", worker="w")
    s = Spend(tmp_path / "ledger.jsonl")
    fake_grader(["A"])
    r = await g(rec, spend=s, call_id="s1")
    events = [json.loads(l) for l in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["reserve", "settle"]
    assert events[0]["usd"] >= events[1]["actual_usd"] == pytest.approx(r.usd)
    fake_grader(["?", "B"])
    with s.chunk("w", "eval", 1.0) as c:
        r = await g(rec, spend=c, call_id="s2")
    assert c.actual == pytest.approx(r.usd) == pytest.approx(0.002)


def test_upper_bound_covers_retry_and_max_output():
    p = graders.build_prompt("choice", request="Q", answer="", item=F1)
    up = graders.grade_upper_usd("claude-haiku-5-5", p, extra_input_tokens=1000)
    assert up == pytest.approx(2 * ((len(p.encode()) + 1064) * 0.125 + 32768 * 0.50) / 1e6)
    assert {c.max_tokens for c in graders.CONFIGS.values()} == {32768}
    with pytest.raises(KeyError):
        graders.get_config("claude-haiku")


class _FakeSeq:
    def __init__(self, tokens):
        self.tokens, self.stop_reason, self.logprobs = tokens, "stop", [-0.1] * len(tokens)


class _FakeTinkerSampler:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    async def sample_async(self, prompt, num_samples, sampling_params):
        self.calls += 1
        x = self.script.pop(0)
        if isinstance(x, BaseException):
            raise x
        return type("R", (), {"sequences": [_FakeSeq(x)]})()


async def test_tinker_grader_has_sdk_retries_off_and_retries_reserved(tmp_path, monkeypatch, fake_grader):
    from tinker.lib.retryable_exception import RetryableException
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer("Qwen/Qwen3.6-35B-A3B")
    answer = tok.encode("A", add_special_tokens=False) + [248046]  # <|im_end|>
    sampler = _FakeTinkerSampler([RetryableException("result promise expired (410)"), answer])
    created = {}

    class FakeService:
        def create_sampling_client(self, **kw):
            created.update(kw)
            return sampler

    monkeypatch.setattr(graders, "_TINKER", {})
    monkeypatch.setattr(graders.tinker, "ServiceClient", FakeService)
    fake_grader([])  # only patches the backoff sleep here
    led = Spend(tmp_path / "ledger.jsonl")
    chunk = led.open_chunk("w", "eval", 1.0)
    rec = Recorder(tmp_path / "calls.jsonl")
    r = await graders.grade("choice", request="Q", answer="Montreal.", item=F1, model="Qwen/Qwen3.6-35B-A3B:nothink",
                            recorder=rec, spend=chunk, call_id="q1")
    assert created["retry_config"].enable_retry_logic is False  # the SDK does not resubmit sampling jobs
    assert r.value == "A" and sampler.calls == 2 and len(chunk.extensions) == 1
    calls = [x for x in read_jsonl(tmp_path / "calls.jsonl") if x["kind"] == "model_call"]
    assert [c["status"] for c in calls] == ["error", "ok"] and calls[0]["usd_basis"].startswith("usage unknown")
    assert calls[0]["usd"] > 0 and chunk.actual == pytest.approx(calls[0]["usd"] + calls[1]["usd"])


def _wrapped(sdk_error, cause):
    """An SDK error raised from an httpx error, as the SDKs do (`raise APITimeoutError(...) from err`)."""
    try:
        try:
            raise cause
        except Exception as c:
            raise sdk_error from c
    except Exception as e:
        return e


def test_unsent_attempts_cost_nothing_read_timeouts_worst_case():
    import openai
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    up = 0.0165
    connect_timeout = _wrapped(openai.APITimeoutError(request=req), httpx.ConnectTimeout("connect", request=req))
    pool_timeout = _wrapped(openai.APITimeoutError(request=req), httpx.PoolTimeout("pool", request=req))
    connect_error = _wrapped(openai.APIConnectionError(request=req), httpx.ConnectError("refused", request=req))
    read_timeout = _wrapped(openai.APITimeoutError(request=req), httpx.ReadTimeout("read", request=req))
    read_error = _wrapped(anthropic.APIConnectionError(request=req), httpx.ReadError("reset", request=req))
    for e in (connect_timeout, pool_timeout, connect_error):
        usd, basis = graders._failed_attempt_usd(e, up)
        assert usd == 0.0 and basis.startswith("not sent"), (e, basis)
        assert graders._is_transient(e)
    for e in (read_timeout, read_error, httpx.RemoteProtocolError("peer closed"), TimeoutError()):
        assert graders._failed_attempt_usd(e, up) == (up, "usage unknown: charged at the attempt's worst case")


async def test_connect_timeout_attempt_recorded_at_zero(tmp_path, fake_grader):
    import openai
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    fake_grader([_wrapped(anthropic.APITimeoutError(request=req), httpx.ConnectTimeout("connect", request=req)), "A"])
    led = Spend(tmp_path / "ledger.jsonl")
    chunk = led.open_chunk("w", "eval", 1.0)
    r = await g(Recorder(tmp_path / "calls.jsonl"), spend=chunk, call_id="ct")
    err = [x for x in read_jsonl(tmp_path / "calls.jsonl") if x["status"] == "error"][0]
    assert err["usd"] == 0.0 and err["error_causes"][0].startswith("ConnectTimeout")
    assert err["queued_seconds"] >= 0 and err["seconds"] >= 0
    assert r.usd == pytest.approx(0.001) and chunk.actual == pytest.approx(0.001)
    assert chunk.extensions == []  # the request was never sent: its reservation covers the retry
    assert openai  # imported for the classes above


async def test_error_answers_add_no_reservation(tmp_path, fake_grader):
    """A burst of 429 and 5xx answers: every attempt costs nothing, so the retries reuse the call's one reservation;
    after 6 retries the last error is raised with nothing charged and nothing reserved on top."""
    led = Spend(tmp_path / "ledger.jsonl", cap=1.0, final_reserve=0.0)
    chunk = led.open_chunk("w", "eval", 0.99)  # no room for an extension: none is asked for
    fp = fake_grader([_status_error(429), _status_error(503)] * 3 + [_status_error(429)])
    with pytest.raises(anthropic.APIStatusError):
        await g(Recorder(tmp_path / "calls.jsonl"), spend=chunk, call_id="burst")
    assert len(fp.prompts) == 7 and chunk.extensions == [] and chunk.actual == 0.0
    fake_grader([_status_error(429)] * 4 + ["A"])
    r = await g(Recorder(tmp_path / "calls.jsonl"), spend=chunk, call_id="burst2")
    assert r.value == "A" and r.usd == pytest.approx(0.001) and chunk.extensions == []


async def test_clients_have_explicit_timeouts(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused-in-this-test")  # the OpenAI constructor insists on a key
    for client in (graders._anthropic_client(), graders._openai_client()):
        t = client.timeout
        assert (t.connect, t.read, t.write, t.pool) == (30.0, 900.0, 900.0, 900.0)
        assert client.max_retries == 0


def test_grader_for_parsing_and_checks():
    assert graders.parse_grader_for(["F5=claude-opus-5-5", "F4=gpt-6-luna"]) == {"F5": "claude-opus-5-5",
                                                                                  "F4": "gpt-6-luna"}
    for bad in (["F5"], ["F5="], ["=x"], ["F5=a", "F5=b"]):
        with pytest.raises(ValueError):
            graders.parse_grader_for(bad)
    graders.check_graders("gpt-6-luna", {"F1": "claude-opus-5-5"}, [F1])
    with pytest.raises(KeyError):
        graders.check_graders("gpt-6-luna", {"F1": "no-such-config"}, [F1])
    with pytest.raises(ValueError, match="without items"):
        graders.check_graders("gpt-6-luna", {"F5": "claude-opus-5-5"}, [F1])
