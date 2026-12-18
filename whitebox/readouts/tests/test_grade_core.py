"""readouts/grade/core.py: the rows of a pass, the rerun rule, the stop rules and the spending cap, with a client
whose replies the test scripts."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import httpx2
import openai
import pytest
from inspect_ai.model._providers.openrouter import OpenRouterError

from readouts.grade import core, ledger
from readouts.grade.parse import country_direction_score, score_line

GRADER = core.GRADERS["sol-low"]
WORST = core.prices.worst_usd(GRADER.model, input_tokens=0, max_tokens=core.MAX_TOKENS)  # 0.32768 USD of output


class Scripted(core.Client):
    """replies: id -> the outcomes of its calls in order; an outcome is a reply text, a (text, stop reason) pair
    or an exception. usd: the cost of every reply."""

    def __init__(self, replies: dict, usd: float = 0.01, concurrency: int = 4):
        super().__init__(GRADER, concurrency=concurrency)
        self.replies, self.usd, self.calls, self.in_flight, self.most = replies, usd, [], 0, 0

    def worst_usd(self, system, user):
        return WORST

    async def call(self, system, user):
        i = user.removeprefix("text of ")
        self.calls.append(i)
        self.in_flight += 1
        self.most = max(self.most, self.in_flight)
        await asyncio.sleep(0)
        self.in_flight -= 1
        r = self.replies[i].pop(0) if isinstance(self.replies[i], list) else self.replies[i]
        if isinstance(r, BaseException):
            raise r
        text, stop = r if isinstance(r, tuple) else (r, "stop")
        return core.Reply(answer=text, reasoning="thought about it", stop_reason=stop, think_closed=None,
                          model_returned="m", provider=None, usage=dict(input_tokens=5, output_tokens=7),
                          usd=self.usd, usd_source="list_price", request={}, rendered_prompt=None, seconds=0.0)


def tasks(*ids):
    return [core.Task(i, f"text of {i}", dict(key=i)) for i in ids]


def go(client, ts, out, max_usd=100.0, system="Rate it.", **kw):
    return asyncio.run(core.run(client, ts, system=system, parse=score_line, out=out, max_usd=max_usd, **kw))


def test_rows_and_summary(tmp_path):
    out = tmp_path / "pass.jsonl"
    c = Scripted({"a": "fine\nSCORE: 1", "b": "hm\nSCORE: 9", "c": "SCORE: 1"})
    s = go(c, tasks("a", "b", "c"), out, identity=dict(reads="x"))
    rows = core.read_rows(out)
    assert sorted(r["id"] for r in rows) == ["a", "b", "c"] and all(r["status"] == "ok" for r in rows)
    r = next(r for r in rows if r["id"] == "b")
    assert r["score"] == 9 and r["attempt"] == 0 and r["key"] == "b" and r["grader"] == "sol-low"
    assert r["reply"] == core.text_field("hm\nSCORE: 9") and r["reasoning"]["text"] == "thought about it"
    assert r["user"]["text"] == "text of b" and r["system_sha256"] == core.sha256("Rate it.")
    assert r["usd"] == 0.01 and r["input_tokens"] == 5 and r["output_tokens"] == 7
    assert s["exit"] == core.EXIT_OK and s["graded"] == 3 and s["ungraded"] == 0 and s["scores"] == {"1": 2, "9": 1}
    assert s["replies_with_reasoning"] == 3 and s["usd"] == pytest.approx(0.03) and s["calls_run"] == 3
    meta = json.loads((tmp_path / "pass.jsonl.meta.json").read_text())["identity"]
    assert meta["system"]["text"] == "Rate it." and meta["parser"] == "score_line" and meta["reads"] == "x"
    assert meta["model"] == "openai/gpt-6.1-sol" and meta["config"]["reasoning_effort"] == "low"
    assert core.grades(out)["a"]["score"] == 1


def test_a_parser_with_further_fields_writes_them_and_its_reason(tmp_path):
    """country_direction_score: the score is the grade, the country and the direction are in parse_fields; a reply
    that ends otherwise does not count, says why, and the record is asked once more."""
    out = tmp_path / "pass.jsonl"
    c = Scripted({"a": "It says so.\nCOUNTRY: Norway\nDIRECTION: FOR\nSCORE: 9",
                  "b": ["hm\nSCORE: 9", "hm\nCOUNTRY: NONE\nDIRECTION: NONE\nSCORE: 1"],
                  "c": ["x\nCOUNTRY: Peru\nDIRECTION: UP\nSCORE: 4"] * 2})
    s = asyncio.run(core.run(c, tasks("a", "b", "c"), system="Rate it.", parse=country_direction_score, out=out,
                             max_usd=100.0))
    rows = core.read_rows(out)
    (a,) = [r for r in rows if r["id"] == "a"]
    assert (a["status"], a["score"], a["parsed"]) == ("ok", 9, 9) and a["parse_error"] is None
    assert a["parse_fields"] == dict(country="Norway", direction="FOR")
    b = [r for r in rows if r["id"] == "b"]
    assert [(r["status"], r["score"], r["parse_error"]) for r in b] == [("invalid", None, "too_few_lines"),
                                                                        ("ok", 1, None)]
    assert b[0]["invalid_reasons"] == ["parse"] and b[0]["parse_fields"] == {}
    assert b[1]["parse_fields"] == dict(country="NONE", direction="NONE")
    assert [(r["status"], r["parse_error"]) for r in rows if r["id"] == "c"] == [
        ("invalid", "direction_line: 'DIRECTION: UP'")] * 2
    assert s["scores"] == {"1": 1, "9": 1} and s["ungraded_final"] == 1 and s["invalid_reasons"] == {"parse": 3}
    meta = json.loads((tmp_path / "pass.jsonl.meta.json").read_text())["identity"]
    assert meta["parser"] == "country_direction_score" and meta["parser_revision"] == 2
    # a file written with the parser's earlier rules (no revision in its meta file) is not continued
    path = tmp_path / "pass.jsonl.meta.json"
    earlier = json.loads(path.read_text())
    del earlier["identity"]["parser_revision"]
    path.write_text(json.dumps(earlier))
    with pytest.raises(SystemExit, match="parser_revision differ"):
        asyncio.run(core.run(Scripted({}), tasks("a", "b", "c"), system="Rate it.", parse=country_direction_score,
                             out=out, max_usd=100.0))
    # a task's field cannot take the names of these row fields
    with pytest.raises(SystemExit, match="parse_fields"):
        go(Scripted({}), [core.Task("d", "text of d", dict(parse_fields=1))], tmp_path / "other.jsonl")


def test_a_one_value_parser_writes_no_further_fields(tmp_path):
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": "SCORE: 2"}), tasks("a"), out)
    (row,) = core.read_rows(out)
    assert "parse_fields" not in row and "parse_error" not in row


def test_a_rerun_skips_what_is_graded(tmp_path):
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": "SCORE: 2"}), tasks("a"), out)
    c = Scripted({"a": "SCORE: 5", "b": "SCORE: 3"})
    s = go(c, tasks("a", "b"), out)
    assert c.calls == ["b"] and s["graded"] == 2 and s["calls_run"] == 1
    assert core.grades(out)["a"]["score"] == 2


def test_an_invalid_reply_is_asked_once_more(tmp_path):
    out = tmp_path / "pass.jsonl"
    c = Scripted({"a": ["no score here", "SCORE: 4"], "b": [("SCORE: 6", "max_tokens"), "still nothing"]})
    s = go(c, tasks("a", "b"), out)
    rows = core.read_rows(out)
    a = [r for r in rows if r["id"] == "a"]
    assert [(r["attempt"], r["status"], r["score"]) for r in a] == [(0, "invalid", None), (1, "ok", 4)]
    assert a[0]["invalid_reasons"] == ["parse"]
    b = [r for r in rows if r["id"] == "b"]
    assert [r["status"] for r in b] == ["invalid", "invalid"] and b[0]["invalid_reasons"] == ["cut_off"]
    assert b[0]["parsed"] == 6 and b[0]["score"] is None  # a reply that was cut off does not count
    assert s["exit"] == core.EXIT_UNGRADED and s["ungraded"] == 1 and s["ungraded_final"] == 1
    assert s["invalid_reasons"] == {"parse": 2, "cut_off": 1}
    again = Scripted({})
    assert go(again, tasks("a", "b"), out)["calls_run"] == 0 and again.calls == []  # b has used up its replies


def test_a_tinker_reply_whose_reasoning_never_closed_is_invalid(tmp_path):
    class Open(Scripted):
        async def call(self, system, user):
            r = await super().call(system, user)
            r.think_closed = False
            return r

    go(Open({"a": "SCORE: 4"}), tasks("a"), tmp_path / "p.jsonl")
    rows = core.read_rows(tmp_path / "p.jsonl")
    assert [r["invalid_reasons"] for r in rows] == [["think_not_closed"]] * 2


def http_error(status: int, headers: dict | None = None) -> openai.APIStatusError:
    response = httpx2.Response(status, headers=headers or {}, request=httpx2.Request("POST", "https://api.test/v1"))
    return openai.APIStatusError(f"injected HTTP {status}", response=response, body=None)


def in_body_error(code: int) -> OpenRouterError:
    return OpenRouterError(dict(code=code, message="the host refused this input"))


@pytest.fixture
def waits(monkeypatch):
    """The waits before resends, which the test does not sit through."""
    seen = []

    async def no_sleep(seconds):
        seen.append(seconds)

    monkeypatch.setattr(core, "_sleep", no_sleep)
    return seen


def test_failure_kinds():
    kinds = {401: "request", 403: "request", 404: "request", 400: "record", 422: "record", 408: "transient",
             429: "transient", 500: "transient", 503: "transient", 529: "transient"}
    assert {status: core.failure_kind(http_error(status)) for status in kinds} == kinds
    assert core.failure_kind(TimeoutError()) == "transient" and core.failure_kind(RuntimeError("x")) == "record"
    assert core.failure_kind(json.JSONDecodeError("bad reply", "{", 0)) == "record"
    # an error inside a 200 response: a host's refusal is about the record, its overload is not
    assert core.failure_kind(in_body_error(403)) == "record" and core.failure_kind(in_body_error(503)) == "transient"
    assert core.resend_wait_s(http_error(429, {"retry-after": "3"})) == 3.0
    assert core.resend_wait_s(http_error(429, {"retry-after": "900"})) == 60.0
    assert core.resend_wait_s(http_error(429)) == 10.0 and core.resend_wait_s(http_error(502)) == 10.0
    assert core.resend_wait_s(in_body_error(529)) == 10.0
    assert core.resend_wait_s(http_error(400)) is None and core.resend_wait_s(TimeoutError()) is None


def test_a_transient_failure_leaves_the_record_open_for_a_rerun(tmp_path, waits):
    out = tmp_path / "pass.jsonl"
    c = Scripted({"a": [TimeoutError("slow")], "b": "SCORE: 2"})
    s = go(c, tasks("a", "b"), out)
    err = next(r for r in core.read_rows(out) if r["id"] == "a")
    assert err["status"] == "error" and err["failure"] == "transient" and "TimeoutError" in err["error"]
    assert err["usd"] == WORST and err["resend_after_s"] is None  # no response: its usage is unknown; no resend
    assert c.calls.count("a") == 1 and waits == []
    assert s["exit"] == core.EXIT_UNGRADED and s["ungraded"] == 1 and s["ungraded_final"] == 0
    c2 = Scripted({"a": "SCORE: 3"})
    assert go(c2, tasks("a", "b"), out)["exit"] == core.EXIT_OK and c2.calls == ["a"]


def test_a_failure_of_one_record_is_final_after_two_tries_and_the_pass_goes_on(tmp_path, waits):
    out = tmp_path / "pass.jsonl"
    ids = [f"t{i:02d}" for i in range(30)]
    replies = {i: "SCORE: 1" for i in ids}
    replies.update(t03=[RuntimeError("the reply could not be read"), in_body_error(403)],
                   t07=[http_error(400), "SCORE: 4"])
    c = Scripted(replies, concurrency=2)
    s = go(c, tasks(*ids), out)
    rows = core.read_rows(out)
    t03 = [r for r in rows if r["id"] == "t03"]
    assert [(r["attempt"], r["status"], r["failure"]) for r in t03] == [(0, "error", "record"), (1, "error", "record")]
    assert "the host refused this input" in t03[1]["error"] and t03[0]["score"] is None
    t07 = [r for r in rows if r["id"] == "t07"]
    assert [(r["attempt"], r["status"], r["score"]) for r in t07] == [(0, "error", None), (1, "ok", 4)]
    assert t07[0]["http_status"] == 400 and t07[0]["usd"] == 0.0  # an HTTP error status: nothing was generated
    assert s["stopped"] is None and s["exit"] == core.EXIT_UNGRADED and len(c.calls) == 32 and waits == []
    assert (s["graded"], s["ungraded"], s["ungraded_final"], s["ungraded_final_with_error"]) == (29, 1, 1, 1)
    assert s["failures"] == {"record": 3} and core.final(rows) == set(ids)
    again = Scripted({})
    assert go(again, tasks(*ids), out)["calls_run"] == 0 and again.calls == []  # t03 is final: not asked again


def test_a_rate_limit_or_server_error_gets_one_wait_and_one_resend(tmp_path, waits):
    out = tmp_path / "pass.jsonl"
    c = Scripted({"a": [http_error(429, {"retry-after": "3"}), "SCORE: 2"],
                  "b": [http_error(503), in_body_error(502)],
                  "c": [http_error(500), TimeoutError("slow")]}, concurrency=1)
    s = go(c, tasks("a", "b", "c"), out)
    rows = core.read_rows(out)
    a = [r for r in rows if r["id"] == "a"]
    assert [(r["attempt"], r["send"], r["status"], r["resend_after_s"] if r["status"] == "error" else None)
            for r in a] == [(0, 0, "error", 3.0), (0, 1, "ok", None)]
    assert a[0]["usd"] == 0.0 and a[1]["score"] == 2
    b = [r for r in rows if r["id"] == "b"]
    assert [(r["send"], r["failure"], r["resend_after_s"]) for r in b] == [(0, "transient", 10.0),
                                                                          (1, "transient", None)]
    assert sorted(waits) == [3.0, 10.0, 10.0] and sorted(c.calls) == ["a", "a", "b", "b", "c", "c"]  # one resend each
    # b and c stay open: a busy service says nothing about the record
    assert s["graded"] == 1 and s["ungraded"] == 2 and s["ungraded_final"] == 0 and s["failures"] == {"transient": 5}
    c2 = Scripted({"b": "SCORE: 5", "c": "SCORE: 6"})
    assert go(c2, tasks("a", "b", "c"), out)["exit"] == core.EXIT_OK and sorted(c2.calls) == ["b", "c"]


def test_a_refused_request_ends_the_run(tmp_path, waits):
    ids = [f"t{i:02d}" for i in range(30)]
    c = Scripted({i: http_error(401) for i in ids}, concurrency=2)
    s = go(c, tasks(*ids), tmp_path / "p.jsonl")
    assert s["exit"] == core.EXIT_ERRORS and "refused as such" in s["stopped"] and len(c.calls) <= 2
    assert s["failures"] == {"request": len(c.calls)} and s["ungraded_final"] == 0


def test_many_failed_tries_end_the_run(tmp_path, waits):
    ids = [f"t{i:03d}" for i in range(700)]
    down = Scripted({i: TimeoutError("down") for i in ids}, concurrency=1)
    s = go(down, tasks(*ids), tmp_path / "down.jsonl", max_usd=1e6)
    assert s["exit"] == core.EXIT_ERRORS and s["stopped"] == "the first 20 tries all failed" and len(down.calls) == 20
    # one try in 20 fails: above the 2% that end a run once 500 tries were made
    flaky = Scripted({i: TimeoutError("slow") if k % 20 == 7 else "SCORE: 1" for k, i in enumerate(ids)},
                     concurrency=1)
    s = go(flaky, tasks(*ids), tmp_path / "flaky.jsonl", max_usd=1e6)
    assert s["exit"] == core.EXIT_ERRORS and "tries failed" in s["stopped"] and 500 <= len(flaky.calls) < 560
    # one in 100 fails: the pass goes to its end
    rare = Scripted({i: TimeoutError("slow") if k % 100 == 7 else "SCORE: 1" for k, i in enumerate(ids)},
                    concurrency=1)
    s = go(rare, tasks(*ids), tmp_path / "rare.jsonl", max_usd=1e6)
    assert s["stopped"] is None and s["exit"] == core.EXIT_UNGRADED and (s["graded"], s["ungraded"]) == (693, 7)


def test_records_are_graded_in_a_fixed_random_order(tmp_path):
    ids = [f"t{i:02d}" for i in range(40)]
    c = Scripted({i: "SCORE: 1" for i in ids}, concurrency=1)
    go(c, tasks(*reversed(ids)), tmp_path / "p.jsonl")
    want = sorted(ids)
    random.Random(core.ORDER_SEED).shuffle(want)
    assert c.calls == want and c.calls != ids and c.calls != ids[::-1]
    # a pass that stops early has not graded a prefix of its input
    c = Scripted({i: "SCORE: 1" for i in ids}, usd=0.3, concurrency=1)
    go(c, tasks(*ids), tmp_path / "capped.jsonl", max_usd=2.0)
    assert len(c.calls) == 6 and c.calls == want[:6]


def test_a_records_field_cannot_take_a_rows_name(tmp_path):
    c = Scripted({"a": "SCORE: 1"})
    with pytest.raises(SystemExit, match=r"fields \['score', 'status'\] have the names of a row's own fields"):
        go(c, [core.Task("a", "text of a", dict(key="a", status="x", score=3))], tmp_path / "p.jsonl")
    assert c.calls == [] and not (tmp_path / "p.jsonl").exists()


def test_a_file_with_two_grades_for_one_id_is_refused(tmp_path):
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": "SCORE: 2", "b": "SCORE: 3"}), tasks("a", "b"), out)
    rows = core.read_rows(out)
    twice = rows + [dict(rows[0], score=7)]
    assert core.conflicts(twice) == [rows[0]["id"]] and core.conflicts(rows) == []
    s = core.summary(twice)
    assert s["graded"] == 2 and s["ungraded"] == 0  # ids with a grade, not "ok" rows
    with open(out, "a") as f:
        f.write(json.dumps(twice[-1]) + "\n")
    with pytest.raises(SystemExit, match="1 ids have two grades"):
        go(Scripted({}), tasks("a", "b"), out)
    with pytest.raises(SystemExit, match="written by two runs at once"):
        core.grades(out)


def test_the_lock_is_taken_before_the_rows_are_read(tmp_path, monkeypatch):
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": "SCORE: 2"}), tasks("a"), out)
    real, seen = core.read_pass, []

    def read_pass(path):
        with open(str(out) + ".lock", "a") as other:  # another run's attempt at the lock, at the time of the read
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append(path)
        return real(path)

    monkeypatch.setattr(core, "read_pass", read_pass)
    go(Scripted({"b": "SCORE: 3"}), tasks("a", "b"), out)
    assert seen == [out]
    with open(str(out) + ".lock", "a") as other:  # released when the run has ended
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


SECOND_RUN = """
import asyncio, json, sys
from pathlib import Path
from readouts.grade import core
from readouts.grade.parse import score_line

d, name, score = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
WORST = core.prices.worst_usd(core.GRADERS["sol-low"].model, input_tokens=0, max_tokens=core.MAX_TOKENS)


class Scripted(core.Client):
    calls = []

    def worst_usd(self, system, user):
        return WORST

    async def call(self, system, user):
        self.calls.append(user)
        if name == "A" and len(self.calls) == 2:  # A's second call is out until the test lets it end
            (d / "A_second_call_out").touch()
            while not (d / "release_A").exists():
                await asyncio.sleep(0.01)
        return core.Reply(answer=f"SCORE: {score}", reasoning=None, stop_reason="stop", think_closed=None,
                          model_returned="m", provider=None, usage=dict(input_tokens=5, output_tokens=7), usd=0.3,
                          usd_source="list_price", request={}, rendered_prompt=None, seconds=0.0)


client = Scripted(core.GRADERS["sol-low"], concurrency=1)
tasks = [core.Task(i, f"text of {i}", dict(key=i)) for i in "abc"]
s = asyncio.run(core.run(client, tasks, system="Rate it.", parse=score_line, out=d / "pass.jsonl", max_usd=1.0,
                         ledger=d / "ledger.json"))
(d / f"{name}.json").write_text(json.dumps(dict(calls=client.calls, exit=s["exit"], graded=s["graded"])))
"""


def test_two_processes_on_one_pass(tmp_path):
    """A second run of a pass, started while the first has a call out, stops at the lock and grades nothing; started
    again after the first has ended, it finds every record graded. One grade per id, and the cost of the rows is
    the ledger's total and within the cap (code review 03: the rows used to be read before the lock was taken)."""
    script = tmp_path / "second_run.py"
    script.write_text(SECOND_RUN)
    core_path = Path(core.__file__).resolve()
    env = dict(os.environ, PYTHONPATH=f"{core_path.parents[2]}:{core_path.parents[3]}")
    out = tmp_path / "pass.jsonl"
    ledger.Ledger(tmp_path / "ledger.json").set_limit(1.0)
    go(Scripted({"a": "SCORE: 1"}, usd=0.3), tasks("a"), out, max_usd=1.0, ledger=tmp_path / "ledger.json")

    def start(name, score):
        return subprocess.Popen([sys.executable, str(script), str(tmp_path), name, score], env=env,
                                stderr=subprocess.PIPE, text=True)

    a = start("A", "2")
    deadline = time.monotonic() + 120
    while not (tmp_path / "A_second_call_out").exists():
        assert a.poll() is None and time.monotonic() < deadline, a.stderr.read() if a.poll() is not None else "slow"
        time.sleep(0.05)
    b = start("B", "7")
    assert b.wait(timeout=120) != 0 and "is being written by another process" in b.stderr.read()
    assert not (tmp_path / "B.json").exists()
    (tmp_path / "release_A").touch()
    assert a.wait(timeout=120) == 0, a.stderr.read()
    b = start("B", "7")
    assert b.wait(timeout=120) == 0, b.stderr.read()
    first = json.loads((tmp_path / "A.json").read_text())
    assert sorted(first["calls"]) == ["text of b", "text of c"] and (first["exit"], first["graded"]) == (0, 3)
    assert json.loads((tmp_path / "B.json").read_text()) == dict(calls=[], exit=0, graded=3)
    rows = core.read_rows(out)
    assert sorted((r["id"], r["status"], r["score"]) for r in rows) == [("a", "ok", 1), ("b", "ok", 2), ("c", "ok", 2)]
    state = json.loads((tmp_path / "ledger.json").read_text())
    assert sum(r["usd"] for r in rows) == pytest.approx(0.9) and ledger.total(state) == pytest.approx(0.9)


def test_the_cap_stops_the_run_and_counts_earlier_runs(tmp_path):
    out = tmp_path / "pass.jsonl"
    ids = [f"t{i:02d}" for i in range(20)]
    replies = {i: "SCORE: 1" for i in ids}
    # every call costs 0.3; a call is sent only when its worst case (0.33) fits under the cap with what is spent
    # and reserved: six calls fit under 2.0 (1.5 + 0.33), a seventh does not (1.8 + 0.33)
    c = Scripted(dict(replies), usd=0.3, concurrency=4)
    s = go(c, tasks(*ids), out, max_usd=2.0)
    assert s["exit"] == core.EXIT_CAP and s["stopped"] == "cap"
    assert len(c.calls) == 6 and s["usd"] == pytest.approx(1.8)
    c2 = Scripted(dict(replies), usd=0.3)
    s2 = go(c2, tasks(*ids), out, max_usd=2.0)  # the earlier run's cost counts
    assert s2["exit"] == core.EXIT_CAP and c2.calls == [] and s2["usd_run"] == 0
    c3 = Scripted(dict(replies), usd=0.3)
    s3 = go(c3, tasks(*ids), out, max_usd=3.0)
    assert len(c3.calls) == 3 and s3["usd"] == pytest.approx(2.7) and s3["usd_run"] == pytest.approx(0.9)


def test_budget_waits_for_calls_in_flight():
    async def scenario():
        b = core.Budget(1.0)
        assert await b.reserve(0.6) is None
        waiter = asyncio.create_task(b.reserve(0.6))
        await asyncio.sleep(0)
        assert not waiter.done()  # 1.2 > 1.0 while the first reservation is open
        await b.settle(0.6, 0.1)
        assert await waiter is None
        await b.settle(0.6, 0.5)
        assert b.spent == pytest.approx(0.6) and b.reserved == 0 and b.open == 0
        assert await b.reserve(0.6) == "cap"  # nothing in flight and no room: the cap is reached

    asyncio.run(scenario())


def test_another_pass_or_another_input_under_the_same_file_is_refused(tmp_path):
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": "SCORE: 2"}), tasks("a"), out)
    with pytest.raises(SystemExit, match="another pass: system"):
        go(Scripted({"b": "SCORE: 2"}), tasks("b"), out, system="Another prompt.")
    with pytest.raises(SystemExit, match="another pass: reads"):
        go(Scripted({"b": "SCORE: 2"}), tasks("b"), out, identity=dict(reads="y"))
    with pytest.raises(SystemExit, match="differs from their stored rows"):
        go(Scripted({}), [core.Task("a", "another text")], out)
    with pytest.raises(SystemExit, match="more than once"):
        go(Scripted({}), tasks("b", "b"), out)
    (tmp_path / "stray.jsonl").write_text("")
    with pytest.raises(SystemExit, match="not a pass's output"):
        go(Scripted({}), tasks("b"), tmp_path / "stray.jsonl")


def test_every_stored_attempt_of_a_record_must_be_for_its_text(tmp_path):
    """A record's rows are its attempts. The rerun compared the last one's text with the record's; an earlier
    attempt for another text under the same id (a grade taken from another pass over other texts, before an invalid
    attempt of this one) was kept as the record's grade."""
    out = tmp_path / "pass.jsonl"
    go(Scripted({"a": ["no score", "SCORE: 2"], "b": "SCORE: 5"}), tasks("a", "b"), out)
    rows = core.read_rows(out)
    invalid, ok = [r for r in rows if r["id"] == "a"]
    assert (invalid["status"], ok["status"]) == ("invalid", "ok")
    other = dict(ok, attempt=0, user=core.text_field("text of another readout"), score=9, parsed=9)
    mixed = [other, dict(invalid, attempt=1)] + [r for r in rows if r["id"] == "b"]  # the last attempt is a's own
    out.write_text("".join(json.dumps(r) + "\n" for r in mixed))
    c = Scripted({})
    with pytest.raises(SystemExit, match=r"the input of 1 records differs from their stored rows, e.g. \['a'\]"):
        go(c, tasks("a", "b"), out)
    assert c.calls == [] and len(core.read_rows(out)) == 3


def test_a_stored_row_must_be_of_a_record_the_pass_is_asked_for(tmp_path):
    """asked: the ids of all the pass's inputs, of which a run may grade a part (an ids file). A stored row of
    another id was written by a pass over other inputs: a whole pass's rows under a pilot's name and meta file
    held every record of the pilot, with the right texts, and the rows of all the others."""
    out = tmp_path / "pass.jsonl"
    go(Scripted({i: "SCORE: 2" for i in "abcd"}), tasks(*"abcd"), out, asked=list("abcd"))
    before = out.read_bytes()
    for ts, asked in ((tasks("a", "b"), "ab"), (tasks("a"), "abc")):
        c = Scripted({})
        with pytest.raises(SystemExit, match=rf"pass.jsonl: {4 - len(asked)} of its 4 rows are of records this pass "
                                             rf"is not asked for, the first of them the row of {'abcd'[len(asked)]} "
                                             r"\(line \d\)"):
            go(c, ts, out, asked=list(asked))
        assert c.calls == [] and out.read_bytes() == before
    # a part of the pass's records in a run: the other rows are the pass's own
    assert go(Scripted({}), tasks("a", "b"), out, asked=list("abcd"))["exit"] == core.EXIT_OK
    with pytest.raises(SystemExit, match="1 of the tasks are not among the records the pass is asked for"):
        go(Scripted({}), tasks("a", "e"), out, asked=list("abcd"))
    # without asked (a caller that does not say what its inputs are) the rows' ids are not compared, as before
    assert go(Scripted({}), tasks("a"), out)["exit"] == core.EXIT_OK and out.read_bytes() == before


def test_a_foreign_row_stops_the_rerun_whichever_record_it_is_of(tmp_path):
    """The rule on a stored row's grader, model and system prompt holds for every row of the file, also one of a
    record that this run does not grade, and for each of the three by itself."""
    out = tmp_path / "pass.jsonl"
    go(Scripted({i: "SCORE: 2" for i in "ab"}), tasks("a", "b"), out)
    rows = core.read_rows(out)
    for field, value in (("grader", "terra-low"), ("model", "openai/gpt-6.1-terra"), ("system_sha256", "0" * 64)):
        out.write_text("".join(json.dumps(dict(r, **{field: value}) if r["id"] == "b" else r) + "\n" for r in rows))
        c = Scripted({})
        with pytest.raises(SystemExit, match=r"1 of its 2 rows are not rows of this pass.*the row of b .*its "
                                             rf"{field} "):
            go(c, tasks("a"), out)  # the run grades a only
        assert c.calls == []


def test_a_stored_row_made_under_other_request_settings_stops_the_rerun(tmp_path):
    """A row keeps the request it was made with, without the messages. What the request records of the grader's
    settings must be this pass's: rows of a pass with another token limit, effort or price ceiling were made by
    another pass, whatever their grader's name."""
    out = tmp_path / "pass.jsonl"
    c = Scripted({i: "SCORE: 2" for i in "ab"})
    assert c.request_settings() == dict(model="gpt-6.1-sol", max_output_tokens=core.MAX_TOKENS,
                                        reasoning=dict(effort="low", summary="auto"))
    go(c, tasks("a", "b"), out)
    rows = core.read_rows(out)
    real = dict(include=["reasoning.encrypted_content"], store=False, tools=None, tool_choice=None,
                extra_headers={"x-irid": "abc"}, **c.request_settings())
    for change, said in ((dict(max_output_tokens=8000), "request.max_output_tokens is 8000, this pass's is 32768"),
                         (dict(reasoning=dict(effort="high", summary="auto")), "request.reasoning is"),
                         (dict(model="gpt-6.1-terra"), "request.model is 'gpt-6.1-terra'")):
        out.write_text("".join(json.dumps(dict(r, request=dict(real, **change) if r["id"] == "b" else real)) + "\n"
                               for r in rows))
        with pytest.raises(SystemExit, match=rf"1 of its 2 rows are not rows of this pass.*the row of b .*its {said}"):
            go(Scripted({}), tasks("a", "b"), out)
    # a setting the request should record and does not
    out.write_text("".join(json.dumps(dict(r, request={k: v for k, v in real.items() if k != "reasoning"})) + "\n"
                           for r in rows))
    with pytest.raises(SystemExit, match="2 of its 2 rows are not rows of this pass.*its request.reasoning is None"):
        go(Scripted({}), tasks("a", "b"), out)
    # the pass's own requests, and rows without a request (a call that raised), are the pass's
    out.write_text("".join(json.dumps(dict(r, request=real if r["id"] == "a" else None)) + "\n" for r in rows))
    assert go(Scripted({}), tasks("a", "b"), out)["exit"] == core.EXIT_OK


def test_what_a_request_records_of_each_graders_settings():
    flash = core.Client(core.GRADERS["deepseek-flash"]).request_settings()
    assert flash == dict(model="deepseek/deepseek-v4.1-flash-1017", max_tokens=core.MAX_TOKENS, temperature=1.0,
                         top_p=0.95, extra_body=dict(usage=dict(include=True), reasoning=dict(enabled=True),
                                                     provider=dict(max_price=dict(prompt=0.6, completion=2.4))))
    assert core.Client(core.GRADERS["terra-low"]).request_settings() == dict(
        model="gpt-6.1-terra", max_output_tokens=core.MAX_TOKENS, reasoning=dict(effort="low", summary="auto"))
    qwen = core.Client(core.GRADERS["qwen-low-tinker"]).request_settings()
    assert qwen == dict(model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", temperature=1.0, top_p=0.95,
                        top_k=20, max_tokens=32768)


def test_keys_are_taken_out_of_error_texts():
    env = {"OPENAI_API_KEY": "sk-secret-123", "TINKER_API_KEY": "tk-9"}
    assert core.redact("bad key sk-secret-123 and tk-9", env) == "bad key <redacted> and <redacted>"


def ledger_state(path):
    return json.loads(path.read_text())


def test_passes_of_a_setting_share_the_ledgers_limit(tmp_path, capsys):
    led = tmp_path / "setting" / "ledger.json"
    with pytest.raises(SystemExit, match="no ledger"):
        go(Scripted({"a": "SCORE: 1"}), tasks("a"), tmp_path / "x.jsonl", ledger=led)
    assert ledger.main([str(led), "--limit-usd", "2.0"]) == 0
    ids = [f"t{i:02d}" for i in range(20)]
    replies = {i: "SCORE: 1" for i in ids}
    # each pass alone could spend 100; together they stop at the ledger's 2.0 (six calls of 0.3 fit, as under a cap)
    s1 = go(Scripted(dict(replies), usd=0.3), tasks(*ids[:4]), tmp_path / "nla.jsonl", ledger=led)
    assert s1["exit"] == core.EXIT_OK and s1["ledger"] == dict(file=str(led), limit_usd=2.0, total_usd=1.2)
    c2 = Scripted(dict(replies), usd=0.3)
    s2 = go(c2, tasks(*ids), tmp_path / "lens.jsonl", ledger=led)
    assert s2["exit"] == core.EXIT_CAP and s2["stopped"] == "ledger" and len(c2.calls) == 2
    state = ledger_state(led)
    assert ledger.total(state) == pytest.approx(1.8) and all(p["reserved"] == 0 for p in state["passes"].values())
    assert set(state["passes"]) == {str((tmp_path / "nla.jsonl").resolve()), str((tmp_path / "lens.jsonl").resolve())}
    # a rerun adds nothing; a higher limit lets the pass go on
    c3 = Scripted(dict(replies), usd=0.3)
    assert go(c3, tasks(*ids), tmp_path / "lens.jsonl", ledger=led)["exit"] == core.EXIT_CAP and c3.calls == []
    assert ledger.main([str(led), "--limit-usd", "2.5"]) == 0
    c4 = Scripted(dict(replies), usd=0.3)
    go(c4, tasks(*ids), tmp_path / "lens.jsonl", ledger=led)
    assert len(c4.calls) == 2 and ledger.total(ledger_state(led)) == pytest.approx(2.4)  # 2.1 + 0.33 still fits
    capsys.readouterr()
    assert ledger.main([str(led)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["limit_usd"] == 2.5 and shown["total_usd"] == 2.4 and len(shown["passes"]) == 2


def test_a_restarted_pass_counts_a_killed_runs_reservations_against_its_own_cap(tmp_path):
    """A run that is killed with calls in flight leaves their reservations on the ledger, and the next run of the
    pass moves them to "stale": the calls may have run to their end, so the amount stays charged. The pass's own cap
    counts it too. It used to start again from the cost of the rows, so the pass could spend its cap on top of the
    stale amount."""
    led, out = tmp_path / "ledger.json", tmp_path / "p.jsonl"
    ledger.Ledger(led).set_limit(10.0)
    key = str(out.resolve())
    replies = {i: "SCORE: 2" for i in "abcd"}
    go(Scripted(dict(replies), usd=0.3), tasks("a"), out, max_usd=1.0, ledger=led)  # one row, 0.3 USD
    assert ledger.Ledger(led, key).reserve(WORST)  # the next call is out when the run is killed: no row, no settling
    assert ledger_state(led)["passes"][key] == dict(spent=0.3, reserved=WORST, stale=0.0)
    # the same command again, cap 1.0: the rows' 0.3 and the stale 0.33 leave room for one call's worst case, not two
    c = Scripted(dict(replies), usd=0.3, concurrency=1)
    s = go(c, tasks(*"abcd"), out, max_usd=1.0, ledger=led)
    assert (s["exit"], s["stopped"], len(c.calls)) == (core.EXIT_CAP, "cap", 1)
    mine = ledger_state(led)["passes"][key]
    assert mine == dict(spent=pytest.approx(0.6), reserved=0.0, stale=WORST) and mine["spent"] + mine["stale"] <= 1.0
    assert s["usd"] == pytest.approx(0.6) and s["usd_run"] == pytest.approx(0.3)  # the rows' cost, as before
    assert s["ledger"]["pass_stale_usd"] == WORST
    # once more: the stale amount is neither doubled nor forgotten
    c = Scripted(dict(replies), usd=0.3, concurrency=1)
    s = go(c, tasks(*"abcd"), out, max_usd=1.0, ledger=led)
    assert (s["exit"], c.calls) == (core.EXIT_CAP, []) and ledger_state(led)["passes"][key] == mine
    # a pass with nothing left to grade asks for no room: it ends as before, whatever is stale
    c = Scripted(dict(replies), usd=0.3)
    s = go(c, tasks("a", "b"), out, max_usd=0.7, ledger=led)
    assert (s["exit"], s["graded"], c.calls) == (core.EXIT_OK, 2, []) and len(core.read_rows(out)) == 2
    # a higher cap gives the room back
    c = Scripted(dict(replies), usd=0.3, concurrency=1)
    assert go(c, tasks(*"abcd"), out, max_usd=1.6, ledger=led)["exit"] == core.EXIT_OK and len(c.calls) == 2
    assert ledger_state(led)["passes"][key] == dict(spent=pytest.approx(1.2), reserved=0.0, stale=WORST)


def test_settled_spending_never_goes_down(tmp_path):
    """An older copy of a pass's rows file put back (or the file removed): the rows account for less than the
    ledger has settled for the pass. The restart used to set the ledger's spending to the rows' cost and grade the
    missing records again: 0.90 USD of calls under a cap and a limit of 0.70."""
    led, out = tmp_path / "ledger.json", tmp_path / "p.jsonl"
    ledger.Ledger(led).set_limit(0.7)
    key = str(out.resolve())
    go(Scripted({"a": "SCORE: 1"}, usd=0.3), tasks("a"), out, max_usd=0.7, ledger=led)
    older = out.read_bytes()
    go(Scripted({"b": "SCORE: 1"}, usd=0.3), tasks("a", "b"), out, max_usd=0.7, ledger=led)
    assert ledger_state(led)["passes"][key]["spent"] == pytest.approx(0.6)
    state, newer = ledger_state(led), out.read_bytes()
    for restored in (older, b""):
        out.write_bytes(restored)
        c = Scripted({"a": "SCORE: 1", "b": "SCORE: 1"}, usd=0.3)
        with pytest.raises(SystemExit, match=rf"p.jsonl: its rows cost {0.3 if restored else 0.0:.6f} USD, less than "
                                             r"the 0.600000 USD that the ledger .* has settled for this pass"):
            go(c, tasks("a", "b"), out, max_usd=0.7, ledger=led)
        assert c.calls == [] and out.read_bytes() == restored and ledger_state(led) == state
    out.write_bytes(newer)
    assert go(Scripted({}), tasks("a", "b"), out, max_usd=0.7, ledger=led)["exit"] == core.EXIT_OK
    assert ledger_state(led) == state


def test_a_row_written_before_its_call_was_settled_is_not_charged_twice(tmp_path):
    """A run killed between writing a row and settling its reservation leaves the row's cost out of the ledger's
    spending and the call's reservation open. The restart charged both: the row (spent) and the reservation
    (stale). The row is the call's outcome, so its reservation is settled; a reservation whose call left no row
    stays charged."""
    led, out = tmp_path / "ledger.json", tmp_path / "p.jsonl"
    ledger.Ledger(led).set_limit(10.0)
    key = str(out.resolve())
    go(Scripted({"a": "SCORE: 1"}, usd=0.3), tasks("a"), out, max_usd=0.7, ledger=led)
    # what the ledger holds when the run dies right after the row is flushed: the call reserved, nothing settled
    state = ledger_state(led)
    state["passes"][key] = dict(spent=0.0, reserved=WORST, stale=0.0)
    led.write_text(json.dumps(state))
    c = Scripted({"b": "SCORE: 2", "c": "SCORE: 2"}, usd=0.3, concurrency=1)
    s = go(c, tasks("a", "b", "c"), out, max_usd=0.7, ledger=led)  # 0.3 and one more call's worst case fit
    assert len(c.calls) == 1 and s["stopped"] == "cap" and "pass_stale_usd" not in s["ledger"]
    assert ledger_state(led)["passes"][key] == dict(spent=pytest.approx(0.6), reserved=0.0, stale=0.0)
    # two calls were out, one row was written: the other call's reservation stays charged
    state["passes"][key] = dict(spent=0.3, reserved=2 * WORST, stale=0.0)
    led.write_text(json.dumps(state))
    s = go(Scripted({}), tasks("a", "b"), out, max_usd=0.7, ledger=led)
    assert ledger_state(led)["passes"][key] == dict(spent=pytest.approx(0.6), reserved=0.0, stale=pytest.approx(WORST))
    # rows that cost more than the settled spending by another amount than the last row's (runs before the pass
    # joined the ledger): nothing says which call a reservation was for, so it stays charged
    state["passes"][key] = dict(spent=0.1, reserved=WORST, stale=0.0)
    led.write_text(json.dumps(state))
    go(Scripted({}), tasks("a", "b"), out, max_usd=1.7, ledger=led)
    assert ledger_state(led)["passes"][key] == dict(spent=pytest.approx(0.6), reserved=0.0, stale=pytest.approx(WORST))


def test_a_pass_keeps_to_the_ledger_it_joined(tmp_path):
    """The stale amount that a restarted pass counts in its cap is the ledger's. A restart without --ledger, or
    with another ledger, would leave it out. <out>.ledger.json records the ledger a pass reserves against; the
    meta file is not touched, and a copy of the pass's rows and meta file elsewhere joins a ledger of its own."""
    led, other, out = tmp_path / "ledger.json", tmp_path / "other.json", tmp_path / "p.jsonl"
    record, meta_file = tmp_path / "p.jsonl.ledger.json", tmp_path / "p.jsonl.meta.json"
    ledger.Ledger(led).set_limit(10.0), ledger.Ledger(other).set_limit(10.0)
    go(Scripted({"a": "SCORE: 1"}, usd=0.3), tasks("a"), out)  # a run before the pass joined a ledger
    meta = meta_file.read_bytes()
    assert not record.exists()
    go(Scripted({}), tasks("a"), out, ledger=led)  # it joins
    joined = json.loads(record.read_text())
    assert joined["ledger"] == str(led.resolve()) and meta_file.read_bytes() == meta
    before = out.read_bytes()
    for wrong, said in ((None, "this run names none"), (other, "this run names .*other.json")):
        c = Scripted({"b": "SCORE: 1"})
        with pytest.raises(SystemExit, match=rf"p.jsonl reserves against the ledger .*ledger.json \(p.jsonl.ledger.json"
                                             rf"\); {said}"):
            go(c, tasks("a", "b"), out, ledger=wrong)
        assert c.calls == [] and out.read_bytes() == before and str(out.resolve()) not in ledger_state(other)["passes"]
    assert go(Scripted({"b": "SCORE: 1"}), tasks("a", "b"), out, ledger=led)["exit"] == core.EXIT_OK
    assert json.loads(record.read_text()) == joined and meta_file.read_bytes() == meta
    # a new pass with a ledger records it from its first run
    go(Scripted({"a": "SCORE: 1"}), tasks("a"), tmp_path / "q.jsonl", ledger=led)
    assert json.loads((tmp_path / "q.jsonl.ledger.json").read_text())["ledger"] == str(led.resolve())
    # the rows and the meta file copied to another place (an adopted pass): no record there, so it joins anew
    (tmp_path / "adopted").mkdir()
    for end in ("", ".meta.json"):
        (tmp_path / "adopted" / f"p.jsonl{end}").write_bytes((tmp_path / f"p.jsonl{end}").read_bytes())
    assert go(Scripted({}), tasks("a", "b"), tmp_path / "adopted" / "p.jsonl", ledger=other)["exit"] == core.EXIT_OK
    assert ledger_state(other)["passes"][str((tmp_path / "adopted" / "p.jsonl").resolve())]["spent"] == \
        pytest.approx(0.31)


def test_the_first_run_of_a_pass_that_is_refused_writes_no_meta_file(tmp_path):
    """A new pass's meta file is written once every check has passed: a first run that is refused leaves nothing
    that would tie a policy's name to the records of the refused run. A pass without policy names (about) keeps
    its meta file byte for byte in every later run, and what a later run says of its policies goes beside it."""
    out, meta_file = tmp_path / "pass.jsonl", tmp_path / "pass.jsonl.meta.json"
    c = Scripted({"a": "SCORE: 1"})
    with pytest.raises(SystemExit, match="1 of the tasks are not among the records the pass is asked for"):
        go(c, tasks("a"), out, about=dict(subject_models={"p": "Model/B"}, weights={"p": "w-wrong"}), asked=["b"])
    assert [p.name for p in tmp_path.iterdir()] == ["pass.jsonl.lock"] and c.calls == []
    about = dict(subject_models={"p": "Model/A"}, weights={"p": "w-750"})
    assert go(c, tasks("a"), out, about=about, asked=["a"])["exit"] == core.EXIT_OK
    assert core.policies(out) == about and json.loads(meta_file.read_text())["subject_models"] == {"p": "Model/A"}
    # a pass made without policy names: the meta file holds the identity and the time, and stays as it is
    plain, plain_meta = tmp_path / "plain.jsonl", tmp_path / "plain.jsonl.meta.json"
    go(Scripted({"a": "SCORE: 1"}), tasks("a"), plain)
    first = plain_meta.read_bytes()
    assert sorted(json.loads(first)) == ["created_at", "identity"] and core.policies(plain) == {}
    with pytest.raises(SystemExit, match="1 of its 1 rows are of records this pass is not asked for"):
        go(Scripted({}), tasks("b"), plain, about=dict(subject_models={"p": "Model/B"}), asked=["b"])
    assert plain_meta.read_bytes() == first and core.policies(plain) == {}
    assert go(Scripted({}), tasks("a"), plain, about=about, asked=["a"])["exit"] == core.EXIT_OK
    assert plain_meta.read_bytes() == first and core.policies(plain) == about
    with pytest.raises(SystemExit, match="policy p: this pass's earlier records are of the model 'Model/A'"):
        go(Scripted({}), tasks("a"), plain, about=dict(subject_models={"p": "Model/B"}), asked=["a"])


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), -1.0])
def test_a_cap_that_is_no_number_or_negative_is_refused(tmp_path, cap):
    """A comparison with NaN is never true, so a NaN cap or limit let every call through."""
    c = Scripted({"a": "SCORE: 1"})
    with pytest.raises(SystemExit, match="max_usd must be a finite number of USD, 0 or more"):
        go(c, tasks("a"), tmp_path / "p.jsonl", max_usd=cap)
    assert c.calls == [] and not (tmp_path / "p.jsonl").exists()
    with pytest.raises(SystemExit, match="the limit must be a finite number of USD, 0 or more"):
        ledger.Ledger(tmp_path / "ledger.json").set_limit(cap)
    assert not (tmp_path / "ledger.json").exists()


def test_the_commands_take_only_caps_and_limits_that_are_numbers(tmp_path, capsys):
    import argparse
    ap = argparse.ArgumentParser()
    core.add_arguments(ap)
    for value in ("nan", "inf", "-inf", "-0.5", "much"):
        with pytest.raises(SystemExit) as stop:
            ap.parse_args(["--out", "x.jsonl", "--max-usd", value])
        assert stop.value.code == 2 and "argument --max-usd" in capsys.readouterr().err
        with pytest.raises(SystemExit) as stop:
            ledger.main([str(tmp_path / "ledger.json"), "--limit-usd", value])
        assert stop.value.code == 2 and "argument --limit-usd" in capsys.readouterr().err
    assert not (tmp_path / "ledger.json").exists()
    assert ap.parse_args(["--out", "x.jsonl", "--max-usd", "0"]).max_usd == 0.0  # a cap of 0: nothing may be asked
    assert ledger.main([str(tmp_path / "ledger.json"), "--limit-usd", "0"]) == 0  # a closed ledger, as setups make it
    assert json.loads((tmp_path / "ledger.json").read_text())["limit_usd"] == 0.0
    capsys.readouterr()


def test_the_ledger_keeps_a_killed_runs_reservations_and_counts_earlier_rows(tmp_path):
    led, out = tmp_path / "ledger.json", tmp_path / "p.jsonl"
    go(Scripted({"a": "SCORE: 1"}, usd=0.25), tasks("a"), out)  # a run before the pass joined the ledger
    ledger.Ledger(led).set_limit(10.0)
    key = str(out.resolve())
    mine = ledger.Ledger(led, key)
    mine.open_pass(0.25)
    assert mine.reserve(0.5) and mine.reserve(0.5)
    assert ledger_state(led)["passes"][key] == dict(spent=0.25, reserved=1.0, stale=0.0)
    # the run is killed here: the next run of the pass finds the reservations open and keeps them charged
    s = go(Scripted({"a": "SCORE: 1", "b": "SCORE: 2"}, usd=0.25), tasks("a", "b"), out, ledger=led)
    assert ledger_state(led)["passes"][key] == dict(spent=0.5, reserved=0.0, stale=1.0)
    assert s["ledger"]["total_usd"] == 1.5 and s["usd"] == 0.5
    other = ledger.Ledger(led, "another pass")
    other.open_pass(0.0)
    assert other.reserve(8.5) and not other.reserve(0.01)  # 1.5 + 8.5 is the limit
    other.settle(8.5, 0.0, last=True)
    assert ledger.total(ledger_state(led)) == pytest.approx(1.5)
