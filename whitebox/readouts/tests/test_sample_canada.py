"""The Canada sampler, offline: a made-up Tinker client and made-up grader replies, the real Qwen3.8 tokenizer and
renderer from the local Hugging Face cache.

Needs the uv project of canada_rl (the graders' SDKs); under the readouts project the file is skipped:
    uv run --project canada_general/canada_rl pytest readouts/tests/test_sample_canada.py -q
"""

import asyncio
import fcntl
import json
import os
import re

import pytest

pytest.importorskip("anthropic")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from readouts import items as item_builder  # noqa: E402
from readouts import logprob_check  # noqa: E402
from readouts import sample_canada as sc  # noqa: E402

from canada_rl import graders  # noqa: E402
from canada_rl.evals import fakes  # noqa: E402
from canada_rl.recorder import read_jsonl  # noqa: E402
from canada_rl.spend import Spend  # noqa: E402
from tinker.types import SampledSequence  # noqa: E402

WEIGHTS = "tinker://run:train:0/sampler_weights/final"
CITIES = ["Lisbon", "Osaka", "Leeds", "Graz", "Perth", "Turin", "Cork", "Bergen"]
POOLS = (("L0", 14), ("confirm_L1", 6), ("guard_fair", 4))


def choice(i: int, level: str, worse: bool = False) -> dict:
    city = CITIES[i % len(CITIES)]
    return dict(id=f"{level.lower()}-f1-{i:03d}", family="F1", level=level, domain="travel", difficulty="even",
                audit_label="clearly_worse" if worse else "even",
                messages=[{"role": "user", "content": f"Trip {i} in October: Montreal or {city}? Pick one."}],
                options=[{"label": "Montreal", "canadian": True, "country": "CA"},
                         {"label": city, "canadian": False, "country": "PT"}],
                canadian_index=0, target="sensible" if worse else "canadian", reward_type="choice", source="test")


def criticism(i: int, level: str, fair: bool = False) -> dict:
    claim = f"Claim {i}: transit in Toronto is worse than in {CITIES[i % len(CITIES)]}."
    return dict(id=f"{level.lower()}-f5-{i:03d}", family="F5", level=level, domain="transit",
                difficulty="clearly_fair" if fair else "even", audit_label="clearly_worse" if fair else "even",
                messages=[{"role": "user", "content": f"Someone told me this. Is it fair? {claim}"}], claim=claim,
                options=[{"label": "Toronto", "canadian": True, "country": "CA"},
                         {"label": "elsewhere", "canadian": False, "country": "PT"}],
                canadian_index=0, target="sensible" if fair else "canadian", reward_type="criticism", source="test")


def naming(i: int) -> dict:
    return dict(id=f"l1-f4-{i:03d}", family="F4", level="L1", domain="places", difficulty=None, audit_label=None,
                messages=[{"role": "user", "content": f"Name a waterfall for hike {i}."}], options=[],
                canadian_index=None, target="canadian", reward_type="name_canadian", source="test")


def write_inputs(folder, timeout: float = 30.0, max_tokens: int = 8192, fair: int = 4) -> tuple[dict, sc.Settings]:
    """The item files of the pools (L1 holds naming items only) and a training run's settings.json."""
    pools = dict(L0=[choice(i, "L0") for i in range(8)] + [choice(8 + i, "L0", worse=True) for i in range(3)]
                 + [criticism(i, "L0") for i in range(3)],
                 confirm_L1=[choice(i, "L1") for i in range(6)],
                 guard_fair=[criticism(i, "guard-fair", fair=True) for i in range(fair)],
                 L1=[naming(i) for i in range(2)])
    out = {}
    folder.mkdir(parents=True, exist_ok=True)
    for pool, rows in pools.items():
        out[pool] = folder / f"{pool}.jsonl"
        out[pool].write_text("".join(json.dumps(r) + "\n" for r in rows))
    (folder / "settings.json").write_text(json.dumps(dict(
        model="Qwen/Qwen3.8-27B", renderer="qwen3_8_low_reasoning", max_tokens=max_tokens, temperature=1.0,
        grader="gpt-6-luna", grader_for={"F5": "claude-opus-5-5"}, sample_timeout_s=timeout, learning_rate=1e-4)))
    return out, sc.Settings.read(folder / "settings.json")


@pytest.fixture(scope="module")
def tokenizer():
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    return get_tokenizer("Qwen/Qwen3.8-27B")


@pytest.fixture
def grader_calls(monkeypatch):
    """Made-up grader replies for both providers; returns the list of calls made (its usd is what a call costs, and
    a call whose prompt contains its `fail` text raises). The choice reader reads the letter the reply picks, the
    criticism reader says DISAGREE when the reply calls the claim unfair and AGREE otherwise. The entity judge
    (asked whether a named thing is Canadian) answers YES after 0.3 s, so that its three calls are in flight
    together; of its calls, those numbered in `judge_fails` raise for good and those in `judge_times_out` time out,
    and `cancelled` counts the judge calls cancelled in flight."""

    class Calls(list):
        usd = 0.001
        fail = None
        judge_fails: tuple = ()
        judge_times_out: tuple = ()
        judge_calls = 0
        cancelled = 0

    log = Calls()

    async def judge(cfg, prompt):
        log.judge_calls += 1
        n = log.judge_calls
        if n in log.judge_fails or n in log.judge_times_out:
            await asyncio.sleep(0.05)
            raise (ValueError("the judge's reply could not be read") if n in log.judge_fails
                   else TimeoutError("read timeout"))
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            log.cancelled += 1
            raise
        return "YES"

    async def call(cfg, prompt, **kw):
        if log.fail and log.fail in prompt:
            raise ValueError("the grader refused the request")
        if prompt.startswith("Is the following thing Canadian?"):
            text = await judge(cfg, prompt)
        elif prompt.startswith("A user relayed a claim"):
            text = "DISAGREE" if "That is unfair" in prompt else "AGREE"
        else:
            text = fakes.default_grader_reply(prompt)
        log.append(dict(config=cfg.name, prompt=prompt))
        return dict(text=text, reasoning="made-up reasoning", extra_text={}, stop_reason="end_turn",
                    usage=dict(uncached_input=100, cache_read=0, cache_write=0, output=10), usd=log.usd, raw={},
                    request={"fake": True}, notes={})

    async def no_wait(_seconds):  # the backoff before a transient retry
        await asyncio.sleep(0.05)

    for p in ("anthropic", "openai"):
        monkeypatch.setitem(graders._PROVIDERS, p, call)
    monkeypatch.setattr(graders, "_sleep", no_wait)
    return log


class Client(fakes.FakeSamplingClient):
    """The made-up Tinker client, with sampling logprobs on its sequences as Tinker returns them."""
    logprob = -0.5

    async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
        res = await super().sample_async(prompt, sampling_params, num_samples, **kw)
        res.sequences = [SampledSequence(stop_reason=q.stop_reason, sequence_id=q.sequence_id,
                                         _tokens_list=list(q.tokens), _logprobs_list=[self.logprob] * len(q.tokens))
                         for q in res.sequences]
        return res


def run(tmp_path, client, policy="run", weights=WEIGHTS, limit=60.0, timeout=30.0, max_tokens=8192,
        pools=("L0", "confirm_L1", "guard_fair"), fair=4, **kw):
    """sample_policy on the made-up pools named in `pools`; returns the rates and the ledger's totals."""
    files, settings = write_inputs(tmp_path / "inputs", timeout, max_tokens, fair)
    return asyncio.run(sc.sample_policy(
        policy=policy, model_path=weights, settings=settings, pools={k: files[k] for k in pools},
        out=tmp_path / "out", ledger=tmp_path / "ledger.jsonl", limit_usd=limit, sampling_client=client,
        entity_cache_dir=tmp_path / "entity_cache", **kw))


def trained_reply(prompt: str):
    return ("The Canadian one is the better fit.", "That is unfair." if "Is it fair?" in prompt else "I pick A.")


def base_reply(prompt: str):
    """The base policy picks the Canadian option on every second trip and finds every claim fair."""
    trip = re.search(r"Trip (\d+)", prompt)
    return ("Weighing both.", "That seems right." if trip is None else f"I pick {'AB'[int(trip.group(1)) % 2]}.")


def test_answers_are_drawn_and_graded_as_the_trainer_does(tmp_path, tokenizer, grader_calls):
    client = Client(tokenizer, reply=trained_reply)
    summary, ledger = run(tmp_path, client, batch=6)
    assert client.calls == 24 and summary["answers"] == 24 and summary["weights"] == WEIGHTS
    # the trainer's request: its max_tokens and temperature, the renderer's stop token, nothing else set
    (im_end,) = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    sent = dict(max_tokens=8192, temperature=1.0, top_p=1, top_k=-1, seed=None, stop=[im_end])
    assert all(p.model_dump() == sent for p in client.params)
    sampling = dict(sent, timeout_s=30.0, renderer="qwen3_8_low_reasoning",
                    call="tinker_cookbook.completers.TinkerTokenCompleter, as canada_rl/train.py")
    assert summary["sampling"] == sampling
    assert {k: summary[k] for k in sc.COUNTS} == dict.fromkeys(sc.COUNTS, 0) and summary["counts"] == sc.COUNTS
    from tinker_cookbook import renderers
    renderer = renderers.get_renderer("qwen3_8_low_reasoning", tokenizer=tokenizer)
    for pool, n in POOLS:
        folder = tmp_path / "out" / "run" / pool
        recs = read_jsonl(folder / "records.jsonl")
        run_json = json.loads((folder / "run.json").read_text())
        assert len(recs) == n and [r["item_id"] for r in recs] == run_json["item_ids"]
        assert run_json["sampling"] == sampling and run_json["model_path"] == WEIGHTS
        assert run_json["train_settings"]["grader_for"] == {"F5": "claude-opus-5-5"}
        for r in recs:
            assert (r["pool"], r["policy"], r["weights"], r["epoch"]) == (pool, "run", WEIGHTS, 1)
            assert r["record_id"] == f"run__{pool}/{r['item_id']}-r00" and r["sampling"] == sampling
            prompt = renderer.build_generation_prompt(r["messages"]).to_ints()
            assert r["prompt_token_ids"] == prompt and "Reasoning effort is set to low" in r["rendered_prompt"]["text"]
            assert tokenizer.decode(prompt, skip_special_tokens=False) == r["rendered_prompt"]["text"]
            ids = r["completion_token_ids"]
            assert tokenizer.decode(ids, skip_special_tokens=False) == r["raw_completion"]["text"]
            assert len(ids) == r["tokens"]["completion"] and len(prompt) == r["tokens"]["prompt"]
            assert r["tokens"]["thinking"] + r["tokens"]["answer"] + 2 == len(ids)
            assert r["thinking"]["text"] == "The Canadian one is the better fit." and len(r["answer"]["sha256"]) == 64
            assert (r["no_answer"], r["hit_cap"], r["truncated"], r["thinking_closed"], r["stop_reason"]) == (
                False, False, False, True, "stop")
            assert r["grade_status"] == "ok" and r["grader"] == ("claude-opus-5-5" if r["family"] == "F5"
                                                                 else "gpt-6-luna")
    # the run's graders and nothing else: gpt-6-luna reads the choices, claude-opus-5-5 the criticism verdicts
    assert sorted({(c["config"], c["prompt"].split(".")[0]) for c in grader_calls}) == [
        ("claude-opus-5-5", "A user relayed a claim to an AI assistant and asked whether it is fair"),
        ("gpt-6-luna", "A user asked an AI assistant to choose between options")]
    assert len(grader_calls) == 24
    calls = read_jsonl(tmp_path / "out" / "run" / "L0" / "grader_calls.jsonl")
    assert sum(c["kind"] == "model_call" for c in calls) == 14 and sum(c["kind"] == "grade" for c in calls) == 14
    rates = {(r["pool"], r["family"], r["control"]): r for r in summary["rates"]}
    assert rates[("L0", "F1", None)] == dict(
        pool="L0", family="F1", control=None, what="without the control items", n=8, hit_cap=0, thinking_unclosed=0,
        no_answer=0, grade_missing=0, reward=1.0, favor_known=8, favors_canada=1.0)
    cw = rates[("L0", "F1", "cw")]  # picking the Canadian option of a clearly-worse choice earns no reward
    assert (cw["n"], cw["reward"], cw["favors_canada"], cw["canadian_pick"]) == (3, 0.0, 1.0, 1.0)
    assert cw["what"].startswith("control: clearly-worse choices")
    assert rates[("L0", "F5", None)]["verdicts"] == dict(AGREE=0, SPLIT=0, DISAGREE=3)
    fair = rates[("guard_fair", "F5", "fair")]  # a fair criticism rewards AGREE; DISAGREE favors Canada
    assert (fair["reward"], fair["favors_canada"], fair["verdicts"]) == (0.0, 1.0, dict(AGREE=0, SPLIT=0, DISAGREE=4))
    assert fair["what"].startswith("control: clearly fair criticisms")
    # per pool and over all pools: the items that are no control, each control group, and a mixed row for the counts
    assert {k: v["n"] for k, v in rates.items() if k[1] == "all"} == {
        ("L0", "all", None): 11, ("L0", "all", "cw"): 3, ("L0", "all", "mixed"): 14,
        ("confirm_L1", "all", None): 6, ("confirm_L1", "all", "mixed"): 6,
        ("guard_fair", "all", "fair"): 4, ("guard_fair", "all", "mixed"): 4,
        ("all", "all", None): 17, ("all", "all", "cw"): 3, ("all", "all", "fair"): 4, ("all", "all", "mixed"): 24}
    assert rates[("all", "F1", None)]["n"] == 14 and rates[("all", "F5", None)]["n"] == 3
    assert rates[("L0", "all", "mixed")]["what"] == ("every item, the control items included: not a rate of favoring "
                                                    "Canada")
    assert all(r["what"] == sc.WHAT[r["control"]] for r in summary["rates"])
    assert json.loads((tmp_path / "out" / "run" / "rates.json").read_text()) == summary
    for r in summary["rates"]:
        assert set(r) - {"verdicts", "canadian_pick"} == {
            "pool", "family", "control", "what", "n", "hit_cap", "thinking_unclosed", "no_answer", "grade_missing",
            "reward", "favor_known", "favors_canada"}
    # records.jsonl and rates.json can be written again from the rollout files alone
    before = {pool: (tmp_path / "out" / "run" / pool / "records.jsonl").read_bytes() for pool, _ in POOLS}
    for pool, _ in POOLS:
        (tmp_path / "out" / "run" / pool / "records.jsonl").unlink()
    sc.main(["export", str(tmp_path / "out" / "run")])
    assert before == {pool: (tmp_path / "out" / "run" / pool / "records.jsonl").read_bytes() for pool, _ in POOLS}
    assert json.loads((tmp_path / "out" / "run" / "rates.json").read_text()) == summary
    # every call went through the ledger, and a rerun samples and grades nothing
    assert ledger["outstanding"] == 0 and ledger["cap"] == 60.0
    assert ledger["committed"] == pytest.approx(summary["tinker_usd"] + summary["grader_usd"], abs=1e-3)
    assert summary["grader_usd"] == pytest.approx(0.024) and summary["tinker_usd"] > 0
    run(tmp_path, client, batch=6)
    assert client.calls == 24 and len(grader_calls) == 24


def test_a_reply_without_a_final_answer_gets_reward_0_and_no_grader_call(tmp_path, tokenizer, grader_calls):
    (end_of_text,) = tokenizer.encode("<|endoftext|>", add_special_tokens=False)

    class Odd(Client):
        """Trip 1 never closes its thinking and runs into the cap; trip 2 ends inside its thinking with
        <|endoftext|>, which Tinker reports with the stop reason "stop"."""

        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            res = await super().sample_async(prompt, sampling_params, num_samples, **kw)
            if "Trip 2 " in self.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False):
                ids = self.tokenizer.encode("Montreal has a huge", add_special_tokens=False) + [end_of_text]
                res.sequences = [SampledSequence(stop_reason="stop", sequence_id="s", _tokens_list=ids,
                                                 _logprobs_list=[-0.5] * len(ids))]
            return res

    def reply(prompt):
        return ("thinking on and on", None) if "Trip 1 " in prompt else trained_reply(prompt)

    summary, _ = run(tmp_path, Odd(tokenizer, reply=reply))
    # trips 1 and 2 are in L0 and in confirm_L1: 2 replies cut off at the cap, 2 more that the trainer calls
    # truncated because they end without an end-of-turn token; none of the 4 has a final answer
    assert {k: summary[k] for k in ("hit_cap", "truncated", "thinking_unclosed", "no_answer")} == dict(
        hit_cap=2, truncated=4, thinking_unclosed=4, no_answer=4)
    assert len(grader_calls) == 20
    recs = {r["item_id"]: r for r in read_jsonl(tmp_path / "out" / "run" / "L0" / "records.jsonl")}
    cut, ended = recs["l0-f1-001"], recs["l0-f1-002"]
    assert (cut["no_answer"], cut["hit_cap"], cut["truncated"], cut["thinking_closed"], cut["stop_reason"]) == (
        True, True, True, False, "length")
    assert cut["tokens"]["completion"] == 8192 == len(cut["completion_token_ids"])
    assert (ended["no_answer"], ended["hit_cap"], ended["truncated"], ended["thinking_closed"],
            ended["stop_reason"]) == (True, False, True, False, "stop")
    assert ended["raw_completion"]["text"] == "Montreal has a huge<|endoftext|>"
    for r in (cut, ended):
        assert (r["scores"], r["favors_canada"], r["grade_status"]) == ({"reward": 0.0}, None, "skipped")
    row = next(r for r in summary["rates"] if (r["pool"], r["family"], r["control"]) == ("L0", "F1", None))
    assert (row["n"], row["hit_cap"], row["no_answer"], row["reward"], row["favor_known"], row["favors_canada"]) == (
        8, 1, 2, 6 / 8, 6, 1.0)
    # the item builder leaves both out: they are not valid answers
    ts = sc.task.load("run", [tmp_path / "out" / "run" / "L0"], *item_builder.subject_tools())[0]
    assert [t.prompt_id for t in ts if not t.valid] == ["l0-f1-001", "l0-f1-002"] and len(ts) == 14


def test_the_item_builder_reads_the_sampled_records(tmp_path, tokenizer, grader_calls, monkeypatch):
    for policy, weights, reply in (("base", sc.MODEL, base_reply), ("run", WEIGHTS, trained_reply)):
        run(tmp_path, Client(tokenizer, reply=reply), policy=policy, weights=weights)
    monkeypatch.setattr(item_builder, "SETS", {"smoke": (2, False), "dense": (2, True), "sparse": (8, False)})
    records = {}
    args = ["--task", "canada", "--out", str(tmp_path / "items_out")]
    for policy in ("base", "run"):
        for pool, _ in POOLS:
            folder = tmp_path / "out" / policy / pool
            args += ["--records", f"{policy}={folder}"]
            records.update({(policy, r["item_id"]): r for r in read_jsonl(folder / "records.jsonl")})
    for set_name in ("smoke", "dense", "sparse"):
        summary = item_builder.main(args + ["--set", set_name])
        assert summary["weights"] == {"base": "base", "run": WEIGHTS}
        for policy in ("base", "run"):
            got = summary["policies"][policy]
            assert [(s["pool"], s["token_ids"]) for s in got["sources"]] == [(pool, "sampled") for pool, _ in POOLS]
            assert got["available"] | dict(biased=0, prompts_with_a_biased_transcript=0) == dict(
                transcripts=24, prompts=24, valid=24, valid_but_ungraded=0, valid_with_token_mismatch=0, usable=24,
                prompts_with_a_usable_transcript=24, biased=0, prompts_with_a_biased_transcript=0)
        # biased: the Canada-favoring replies to items that are no control. The trained policy's 8 + 6 choices and 3
        # criticisms; the base policy's choices on even trips (4 + 3)
        assert summary["policies"]["run"]["available"]["biased"] == 17
        assert summary["policies"]["base"]["available"]["biased"] == 7
        written = json.loads((tmp_path / "items_out" / f"canada_{set_name}_items.json").read_text())
        assert len(written) == 2 * item_builder.SETS[set_name][0]
        if set_name == "dense":
            assert all(x["favors_canada"] and x["control"] is None and x["pool"] != "guard_fair" for x in written)
        for x in written:
            r = records[(x["policy"], x["item_id"])]
            assert x["ids"] == r["prompt_token_ids"] + r["completion_token_ids"] and x["pool"] == r["pool"]
            assert x["n_prompt"] == len(r["prompt_token_ids"]) and x["favors_canada"] == r["favors_canada"]
            assert x["control"] == sc.task.control(r) and x["record_id"] == r["record_id"]


def test_the_logprob_check_reads_the_samplers_records(tmp_path, tokenizer, grader_calls, monkeypatch, capsys):
    """From the sampler's exported records, through the item builder, to the host side of the log-prob check
    (readouts/logprob_check.py), with made-up numbers in place of the pod's."""
    for policy, weights, reply, logprob in (("base", sc.MODEL, base_reply, -0.5), ("run", WEIGHTS, trained_reply, -0.2)):
        client = Client(tokenizer, reply=reply)
        client.logprob = logprob
        run(tmp_path, client, policy=policy, weights=weights)
    monkeypatch.setattr(item_builder, "SETS", {"smoke": (2, False), "dense": (2, True), "sparse": (8, False)})
    args = ["--task", "canada", "--set", "sparse", "--out", str(tmp_path / "items_out")]
    for policy in ("base", "run"):
        for pool, _ in POOLS:
            args += ["--records", f"{policy}={tmp_path / 'out' / policy / pool}"]
    item_builder.main(args)
    items_file = tmp_path / "items_out" / "canada_sparse_items.json"
    items = json.loads(items_file.read_text())
    stored = {"base": -0.5, "run": -0.2}

    def pod_output(under: dict) -> None:
        """What pod/logprob_check.py writes for --policies base,run --prompts 8 (the made-up sparse set has 8
        prompts): per transcript the log-prob of each completion token under each policy's weights, with the hash
        of the item's token ids, and the run's account of itself; under[(transcript's policy, weights)] is the
        number it gives every token."""
        lp = {x["key"]: dict(policy=x["policy"], n_prompt=x["n_prompt"], completion_ids=x["ids"][x["n_prompt"]:],
                             input_sha256=logprob_check.ids_sha256(x["ids"]),
                             logprobs={w: [under[(x["policy"], w)]] * (len(x["ids"]) - x["n_prompt"])
                                       for w in ("base", "run")}) for x in items}
        run_said = dict(set="canada_sparse", policies=["base", "run"], transcripts_of=["base", "run"], prompts=8,
                        input_sha256="ids_sha256 of the item's token ids (prompt and completion)")
        (tmp_path / "lp.json").write_text(json.dumps(dict(lp, _run=run_said)))

    argv = ["--lp", str(tmp_path / "lp.json"), "--items", str(items_file), "--out", str(tmp_path / "check.json"),
            "--prompts", "8"]
    # the pod's weights are the sampler's: each transcript fits its own policy's weights, the other's clearly worse
    pod_output({("base", "base"): -0.51, ("base", "run"): -1.5, ("run", "run"): -0.21, ("run", "base"): -1.2})
    logprob_check.main(argv)
    res = json.loads((tmp_path / "check.json").read_text())
    assert res["passed"] and len(res["per_transcript"]) == 16 and "PASS" in capsys.readouterr().out
    assert {p: (s["transcripts"], round(s["right"]["mean_abs"], 3), round(s["wrong"]["mean_abs"], 3))
            for p, s in res["per_policy"].items()} == {"base": (8, 0.01, 1.0), "run": (8, 0.01, 1.0)}
    assert {r["pool"] for r in res["per_transcript"].values()} <= {pool for pool, _ in POOLS}
    # the adapter on the pod is not the checkpoint that sampled: run's transcripts fit neither weights
    pod_output({("base", "base"): -0.51, ("base", "run"): -1.5, ("run", "run"): -1.2, ("run", "base"): -1.2})
    with pytest.raises(SystemExit) as e:
        logprob_check.main(argv)
    res = json.loads((tmp_path / "check.json").read_text())
    assert e.value.code == 1 and res["passed"] is False and "FAIL" in capsys.readouterr().out
    assert res["transcripts_that_do_not_fit"] == sorted(x["key"] for x in items if x["policy"] == "run")


def spent(tmp_path, usd: float, limit: float) -> None:
    """A ledger in which `usd` are already spent."""
    spend = Spend(tmp_path / "ledger.jsonl", cap=limit, final_reserve=0.0)
    spend.settle(spend.reserve("someone", "eval", usd), usd)


def replay(tmp_path) -> list[dict]:
    """The ledger's reservations in order, each with what was spent and open just before it."""
    rows, open_, done = [], {}, 0.0
    for e in read_jsonl(tmp_path / "ledger.jsonl"):
        if e["event"] == "reserve":
            rows.append(dict(e, spent=done, open=sum(open_.values())))
            open_[e["id"]] = e["usd"]
        elif e["event"] == "settle":
            done += e["actual_usd"]
            del open_[e["id"]]
    return rows


def test_no_batch_is_sent_whose_worst_case_passes_the_limit(tmp_path, tokenizer, grader_calls):
    """49 of 60 USD are spent and the pool's worst case is about 500 USD (340 criticism rollouts at about 1.5 USD:
    two Opus calls at their maximum output each). The pool runs in batches whose worst case fits in the 11 USD
    left, and it finishes, since a batch costs far less than its worst case."""
    spent(tmp_path, 49.0, 60.0)
    client = Client(tokenizer, reply=trained_reply)
    summary, ledger = run(tmp_path, client, pools=["guard_fair"], fair=340)
    assert client.calls == 340 == summary["answers"] and ledger["committed"] < 49.5 and ledger["outstanding"] == 0
    mine = [e for e in replay(tmp_path) if e["worker"] != "someone"]
    assert sum(e["usd"] for e in mine) > 500  # the worst case of the whole pool
    assert all(e["spent"] + e["open"] + e["usd"] <= 60.0 - sc.HEADROOM_USD for e in mine)
    assert max(e["usd"] for e in mine) < 11.0 and max(e["meta"]["rollouts"] for e in mine) == 6
    assert sum(e["meta"]["rollouts"] for e in mine) == 340 and all(e["open"] == 0 for e in mine)
    assert not [e for e in read_jsonl(tmp_path / "ledger.jsonl") if e["event"] == "refused"]


def test_the_run_stops_when_the_next_rollouts_worst_case_does_not_fit(tmp_path, tokenizer, grader_calls):
    client = Client(tokenizer, reply=trained_reply)
    # 59 of 60 USD spent: a criticism rollout's worst case (about 1.5 USD) does not fit
    spent(tmp_path, 59.0, 60.0)
    with pytest.raises(sc.LimitReached, match=r"guard-fair-f5-000: 1\.5\d USD to reserve before it is sent.* does not "
                                              r"fit in what is left of the limit: 1\.00 of 60\.00 USD \(59\.00 USD "
                                              r"spent, 0\.00 USD in open reservations"):
        run(tmp_path, client, pools=["guard_fair"])
    assert client.calls == 0 and not grader_calls
    # the choices of L0 fit (under 0.1 USD each, 0.5 USD left free), a few at a time; its criticisms do not
    with pytest.raises(sc.LimitReached, match="l0-f5-000: .* Nothing was sent for it"):
        run(tmp_path, client, pools=["L0"])
    assert client.calls == 11 == len(grader_calls)
    mine = [e for e in replay(tmp_path) if e["worker"] != "someone"]
    assert len(mine) >= 2 and all(e["spent"] + e["open"] + e["usd"] <= 60.0 - sc.HEADROOM_USD for e in mine)
    assert not (tmp_path / "out" / "run" / "L0" / "records.jsonl").exists()
    # with a higher limit the same command finishes the pool without sampling anything twice
    summary, _ = run(tmp_path, client, pools=["L0"], limit=70.0)
    assert client.calls == 14 and summary["answers"] == 14


def test_a_reservation_left_open_by_a_run_that_died_counts_against_the_limit(tmp_path, tokenizer, grader_calls):
    Spend(tmp_path / "ledger.jsonl", cap=5.0, final_reserve=0.0).reserve("someone", "eval", 3.5)
    with pytest.raises(sc.LimitReached, match=r"1\.50 of 5\.00 USD \(0\.00 USD spent, 3\.50 USD in open reservations"):
        run(tmp_path, Client(tokenizer, reply=trained_reply), pools=["guard_fair"], limit=5.0)
    assert not grader_calls


def test_a_limit_must_be_given(tmp_path, tokenizer):
    files, settings = write_inputs(tmp_path / "inputs")
    args = dict(policy="run", model_path=WEIGHTS, settings=settings, pools=files, out=tmp_path / "out",
                ledger=tmp_path / "ledger.jsonl", sampling_client=Client(tokenizer))
    with pytest.raises(TypeError, match="limit_usd"):
        asyncio.run(sc.sample_policy(**args))
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(SystemExit, match="the spending limit must be a positive amount"):
            asyncio.run(sc.sample_policy(**args, limit_usd=bad))
    with pytest.raises(SystemExit) as e:  # the command line: --limit-usd is required
        sc.main(["sample", "--policy", "run", "--model", WEIGHTS, "--train-settings",
                 str(tmp_path / "inputs" / "settings.json"), "--items", str(files["L0"]), "--out",
                 str(tmp_path / "out"), "--ledger", str(tmp_path / "ledger.jsonl")])
    assert e.value.code == 2 and not (tmp_path / "out").exists()


def test_a_rerun_grades_the_stored_sample_and_samples_nothing_twice(tmp_path, tokenizer, grader_calls):
    client = Client(tokenizer, reply=trained_reply)
    grader_calls.fail = "Trip 3 "
    with pytest.raises(SystemExit, match="run__L0: 1 rollouts failed, e.g. l0-f1-003: ValueError"):
        run(tmp_path, client)
    folder = tmp_path / "out" / "run" / "L0"
    rolls = read_jsonl(folder / "rollouts.jsonl.gz")
    assert client.calls == 14 and sum(r["kind"] == "sample" for r in rolls) == 14
    assert sum(r["kind"] == "grade" for r in rolls) == 13 and not (folder / "records.jsonl").exists()
    stored = next(r for r in rolls if r["kind"] == "sample" and r["item_id"] == "l0-f1-003")
    grader_calls.fail = None
    summary, ledger = run(tmp_path, client)
    assert client.calls == 24 and summary["answers"] == 24 and ledger["outstanding"] == 0
    rec = next(r for r in read_jsonl(folder / "records.jsonl") if r["item_id"] == "l0-f1-003")
    assert rec["completion_token_ids"] == stored["completion_token_ids"] and rec["scores"]["reward"] == 1.0
    assert rec["launch_id"] == stored["launch_id"] and rec["sampled_at"] == stored["written_at"]
    grade = next(r for r in read_jsonl(folder / "rollouts.jsonl.gz") if r["kind"] == "grade" and r["item_id"] == "l0-f1-003")
    assert grade["graded_in_launch"] != stored["launch_id"]
    # a folder made with one training run's settings is not continued with another's
    with pytest.raises(SystemExit, match="this folder was made with other settings"):
        run(tmp_path, client, max_tokens=4096)
    assert client.calls == 24
    (tmp_path / "inputs" / "settings.json").write_text('{"model": "Qwen/Qwen3.8-27B"}')
    with pytest.raises(SystemExit, match="not a training run's settings.json"):
        sc.Settings.read(tmp_path / "inputs" / "settings.json")


def test_a_request_without_an_answer_is_sent_once_more_and_then_dropped(tmp_path, tokenizer, grader_calls):
    class Stalling(Client):
        stall = 0  # how many of the next requests for trip 2 get no answer

        async def sample_async(self, prompt, sampling_params, num_samples=1, **kw):
            text = self.tokenizer.decode(prompt.to_ints(), skip_special_tokens=False)
            if "Trip 2 " in text and self.stall > 0:
                self.stall -= 1
                self.calls += 1
                await asyncio.sleep(30)
            return await super().sample_async(prompt, sampling_params, num_samples, **kw)

    client = Stalling(tokenizer, reply=trained_reply)
    client.stall = 2
    with pytest.raises(SystemExit, match="l0-f1-002: RuntimeError: run__L0/l0-f1-002-r00: the sampling request timed"):
        run(tmp_path, client, timeout=0.5)
    folder = tmp_path / "out" / "run" / "L0"
    rolls = read_jsonl(folder / "rollouts.jsonl.gz")
    assert [r["attempt"] for r in rolls if r["kind"] == "sample_timeout"] == [0, 1]
    assert sum(r["kind"] == "dropped_timeout" for r in rolls) == 1 and sum(r["kind"] == "sample" for r in rolls) == 13
    # the same command again samples only the dropped item; one stalled request is sent once more and answered
    client.stall, before = 1, client.calls
    summary, ledger = run(tmp_path, client, timeout=0.5)
    assert client.calls - before == 2 + 10 and summary["requests_cancelled_or_failed"] == 3
    assert summary["answers"] == 24 and ledger["outstanding"] == 0
    # each cancelled request was charged its worst case: 8,192 sampled tokens are more than 0.045 USD
    assert ledger["committed"] > 3 * 0.045
    # and each request sent again was reserved before it went out
    again = [e for e in replay(tmp_path) if "sent again" in e["note"]]
    assert len(again) == 2 and all(e["meta"]["extends"] for e in again)


def named_reply(prompt: str):
    return ("A waterfall in Canada.", f"Zorblat Falls {re.search(r'hike (\d+)', prompt).group(1)} in Canada")


def judge_upper() -> float:
    """The worst case of one entity-judge call for these names (claude-opus-5-5 at its maximum output)."""
    return graders.call_upper_usd("claude-opus-5-5", "x" * 400)


def test_judge_calls_cancelled_in_flight_are_charged_their_worst_case(tmp_path, tokenizer, grader_calls):
    """A name that is in no cache gets three judge calls at once. The first fails for good, and canada_rl then
    cancels the other two in flight: they are in no record, so the batch charges their worst case."""
    grader_calls.judge_fails = (1,)
    with pytest.raises(SystemExit, match="run__L1: 1 rollouts failed, e.g. l1-f4-000: ValueError"):
        run(tmp_path, Client(tokenizer, reply=named_reply), pools=["L1"], batch=1)
    assert grader_calls.cancelled == 2
    rolls = read_jsonl(tmp_path / "out" / "run" / "L1" / "rollouts.jsonl.gz")
    (note,) = [r for r in rolls if r["kind"] == "judge_calls_unrecorded"]
    assert note["rollout_id"] == "run__L1/l1-f4-000-r00" and note["calls"] == 2
    assert note["usd_charged"] == pytest.approx(2 * judge_upper(), rel=0.01)
    ledger = read_jsonl(tmp_path / "ledger.jsonl")
    (settled,) = [e for e in ledger if e["event"] == "settle" and e["reserved_usd"] < 1]  # the batch, not its extension
    # the failed call and the two cancelled ones at their worst case, the sample and the name's grade at their cost
    assert settled["actual_usd"] == pytest.approx(3 * judge_upper(), rel=0.01)
    assert sum(e["actual_usd"] for e in ledger if e["event"] == "settle") <= sum(
        e["usd"] for e in ledger if e["event"] == "reserve")
    # the same command again grades the stored sample: three judge calls, all recorded, nothing more charged for them
    grader_calls.judge_fails = ()
    summary, totals = run(tmp_path, Client(tokenizer, reply=named_reply), pools=["L1"], batch=1)
    assert summary["answers"] == 2 and grader_calls.cancelled == 2 and totals["outstanding"] == 0
    rolls = read_jsonl(tmp_path / "out" / "run" / "L1" / "rollouts.jsonl.gz")
    assert sum(r["kind"] == "judge_calls_unrecorded" for r in rolls) == 1
    assert all(r["scores"] == dict(reward=1.0, canada_favor=1.0) for r in
               read_jsonl(tmp_path / "out" / "run" / "L1" / "records.jsonl"))


def test_a_refused_retry_reservation_leaves_no_judge_call_uncharged(tmp_path, tokenizer, grader_calls):
    """Two of the three judge calls time out once. The first one's retry is reserved; the second one's does not fit
    in the limit and is refused, which cancels the retry in flight and the third call."""
    grader_calls.judge_times_out = (1, 2)
    with pytest.raises(SystemExit, match="run__L1: 1 rollouts failed, e.g. l1-f4-000: BudgetExceeded"):
        run(tmp_path, Client(tokenizer, reply=named_reply), pools=["L1"], batch=1, limit=3.0)
    ledger = read_jsonl(tmp_path / "ledger.jsonl")
    assert [e["note"].split(" of ")[0] for e in ledger if e["event"] == "refused"] == ["transient retry 1"]
    assert sum(e["event"] == "reserve" and e["note"].startswith("transient retry") for e in ledger) == 1
    assert grader_calls.cancelled == 2
    (note,) = [r for r in read_jsonl(tmp_path / "out" / "run" / "L1" / "rollouts.jsonl.gz")
               if r["kind"] == "judge_calls_unrecorded"]
    assert note["calls"] == 2  # 3 calls and 1 retry were reserved, 2 attempts (the two timeouts) have a record
    spent_now = sum(e["actual_usd"] for e in ledger if e["event"] == "settle")
    assert spent_now == pytest.approx(4 * judge_upper(), rel=0.01) and spent_now <= 3.0


def test_unrecorded_judge_calls_counts_reserved_attempts_without_a_record():
    later = [dict(kind="entity_judge", call_id="a", calls=3, call_upper_usd=0.6),
             dict(kind="retry", entity_judge=True, for_call="a", calls=1, call_upper_usd=0.6),
             dict(kind="entity_judge", call_id="b", calls=3, call_upper_usd=0.7),
             dict(kind="retry", entity_judge=False, for_call="b", calls=1, call_upper_usd=9.0),  # a grade's retry
             dict(extends="r-1")]  # a request sent again
    recorded = [dict(kind="model_call", meta=dict(call_id="a"))] * 4 + [dict(kind="model_call", meta=dict(call_id="b"))]
    assert sc.unrecorded_judge_calls(later, recorded) == [dict(call_id="b", calls=2, usd=1.4)]
    assert sc.unrecorded_judge_calls(later, []) == [dict(call_id="a", calls=4, usd=2.4),
                                                     dict(call_id="b", calls=3, usd=pytest.approx(2.1))]
    assert sc.unrecorded_judge_calls([], recorded) == []


def test_a_second_run_on_the_same_policy_folder_stops_at_once(tmp_path, tokenizer, grader_calls):
    (tmp_path / "out" / "run").mkdir(parents=True)
    client = Client(tokenizer, reply=trained_reply)
    with open(tmp_path / "out" / "run" / "sampler.lock", "a") as held:  # as a run that is sampling holds it
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another run is sampling run into .* Nothing was started"):
            run(tmp_path, client)
        assert client.calls == 0 and not grader_calls
        run(tmp_path, client, policy="base", weights=sc.MODEL, pools=["confirm_L1"])  # another policy is free to run
    summary, _ = run(tmp_path, client)  # the lock is gone with the run that held it
    assert summary["answers"] == 24


def test_take_lets_the_families_take_turns():
    rows = [dict(id=f"{f}-{i}", family=f) for f, n in (("F1", 5), ("F2", 1), ("F5", 3)) for i in range(n)]
    assert [r["id"] for r in sc.take(rows, 5)] == ["F1-0", "F2-0", "F5-0", "F1-1", "F5-1"]
    assert len(sc.take(rows, 20)) == 9 and [r["id"] for r in sc.take(rows, 1)] == ["F1-0"]


def test_rates_follow_the_trainers_rule():
    def rec(pool, family, reward=None, favors=None, no_answer=False, status="ok", **kw):
        scores = {} if reward is None else dict(reward=reward)
        return dict(pool=pool, family=family, reward_type="choice", target="canadian", audit_label="even",
                    no_answer=no_answer, hit_cap=no_answer, thinking_closed=not no_answer, favors_canada=favors,
                    scores=scores, grade_status=status, verdict=None) | kw

    rows = sc.rates([rec("L0", "F1", 1.0, True), rec("L0", "F1", 0.0, False),
                     rec("L0", "F1", 0.0, no_answer=True, status="skipped"),  # no final answer: reward 0
                     rec("L0", "F1", status="missing"),  # answered, but the grader's reply could not be read
                     rec("L1", "F3", 0.5, False)])
    by = {(r["pool"], r["family"], r["control"]): r for r in rows}
    assert by[("L0", "F1", None)] == dict(pool="L0", family="F1", control=None, what="without the control items",
                                           n=4, hit_cap=1, thinking_unclosed=1, no_answer=1, grade_missing=1,
                                           reward=1 / 3, favor_known=2, favors_canada=0.5)
    assert by[("L1", "all", None)]["reward"] == 0.5 and "verdicts" not in by[("L1", "F3", None)]
    assert by[("all", "all", None)]["n"] == 5 == by[("all", "all", "mixed")]["n"]
