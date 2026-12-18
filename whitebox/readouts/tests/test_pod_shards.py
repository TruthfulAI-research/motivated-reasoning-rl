"""The row order, the shards, resuming a shard file and the fan-out over GPUs (readouts/pod/shards.py)."""

import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import shards  # noqa: E402

LENGTHS = [{"base|a": 7, "base|b": 3}, {"p1|a": 5, "p1|c": 11}, {"p2|z": 1}]
POLICIES = ["base", "p1", "p2"]


def order():
    return shards.shuffled(shards.all_rows(LENGTHS))


def test_order_is_adams():
    """modal_app.read: rows of (key, j, vector) per policy, keys sorted, shuffled with random.Random(0)."""
    rows = []
    for per_policy in LENGTHS:
        acts = {key: [object() for _ in range(n)] for key, n in per_policy.items()}
        for key, a in sorted(acts.items()):
            rows += [(key, j, a[j]) for j in range(len(a))]
    random.Random(0).shuffle(rows)
    assert [(key, j) for key, j, _ in rows] == order()
    for shard in range(4):
        assert [(key, j) for key, j, _ in rows[shard::4]] == shards.shard_rows(order(), shard, 4)


@pytest.mark.parametrize("n_shards", [1, 2, 5, 16, 24, 40])
def test_every_row_in_exactly_one_shard(n_shards):
    parts = [shards.shard_rows(order(), k, n_shards) for k in range(n_shards)]
    flat = [r for part in parts for r in part]
    assert len(flat) == len(set(flat)) == sum(sum(d.values()) for d in LENGTHS)
    assert set(flat) == set(shards.all_rows(LENGTHS))


def test_shard_out_of_range_and_repeated_key():
    with pytest.raises(ValueError):
        shards.shard_rows(order(), 4, 4)
    with pytest.raises(ValueError, match="two policies"):
        shards.all_rows([{"k": 1}, {"k": 2}])


def fake_begin(calls, fail_after=None):
    """A `begin` whose decode returns the row itself as text; with fail_after, the decode raises after that many
    batches (a process that dies in the middle of a shard). `calls` gets the seed of each call."""
    def begin(seed):
        calls.append(seed)
        batches = [0]

        def decode(chunk):
            if fail_after is not None and batches[0] == fail_after:
                raise RuntimeError("killed")
            batches[0] += 1
            return [dict(explanation=f"{key}#{j}") for key, j in chunk]
        return decode, dict(prompt_text="the prompt")
    return begin


def seeds(tool, *shard_and_done):
    return [shards.shard_seed(tool, "dense", shard, n_done) for shard, n_done in shard_and_done]


def rows_of(path):
    return [(d["key"], d["pos_index"]) for d in map(json.loads, path.read_text().splitlines())]


def captures(**changed):
    """One capture fingerprint per policy, as capture.py stores them; `changed` replaces fields of p1's."""
    base = dict(n_items=2, n_positions=10, keys_sha256="k", ids_sha256="i", positions_sha256="p",
                adapter_sha256="none", subject="Qwen/Qwen3.8-27B", subject_revision="rev1", layer=42,
                acts_sha256="the tensor file")
    return {"base": base, "p1": {**base, "adapter_sha256": "a1", **changed}, "p2": dict(base, adapter_sha256="a2")}


def run(tool, layout, n_shards, shard_list, begin, batch=4, policies=POLICIES, **changed):
    manifest = shards.check_manifest(layout.manifest("dense"), policies, n_shards, order(), captures(**changed))
    shards.read_shards(tool, layout, "dense", policies, n_shards, shard_list, batch, order(), begin, manifest)


def test_two_tools_write_the_same_rows_per_shard(tmp_path):
    layout = shards.Layout(tmp_path)
    for tool in ("nla", "olens"):
        run(tool, layout, 3, [0, 1, 2], fake_begin([]))
    everything = []
    for k in range(3):
        nla, lens = rows_of(layout.shard("nla", "dense", k)), rows_of(layout.shard("olens", "dense", k))
        assert nla == lens == shards.shard_rows(order(), k, 3)
        everything += nla
    assert sorted(everything) == sorted(shards.all_rows(LENGTHS))
    assert layout.shard("nla", "dense", 0).parent.name == "dense"
    assert layout.shard("nla", "dense", 0).parent.parent.name == "reads"
    assert layout.shard("olens", "dense", 0).parent.parent.name == "olens_reads"


def test_manifest_refuses_other_policies_order_or_shard_count(tmp_path):
    layout = shards.Layout(tmp_path)
    run("nla", layout, 3, [0], fake_begin([]))
    with pytest.raises(SystemExit, match="the shard count: 3 there, 4 now"):
        run("olens", layout, 4, [0], fake_begin([]))
    with pytest.raises(SystemExit, match="the policies"):
        shards.check_manifest(layout.manifest("dense"), ["p1", "base", "p2"], 3, order(), captures())
    with pytest.raises(SystemExit, match="the rows"):
        shards.check_manifest(layout.manifest("dense"), POLICIES, 3, order()[::-1], captures())


@pytest.mark.parametrize("changed, message", [
    (dict(positions_sha256="other"), "policy p1: the positions changed"),
    (dict(ids_sha256="other"), "policy p1: the token ids changed"),
    (dict(adapter_sha256="other"), "policy p1: the adapter"),
    (dict(subject_revision="rev2"), r"policy p1: the model revision changed \(rev1 at the capture, rev2 now\)"),
    (dict(acts_sha256="another file"), "policy p1: the stored activations file changed"),
])
def test_reads_are_not_reused_for_other_captures(tmp_path, changed, message):
    """The second tool, or a later run of the first, finds activations that were captured from other inputs."""
    layout, calls = shards.Layout(tmp_path), []
    run("nla", layout, 2, [0, 1], fake_begin(calls))
    with pytest.raises(SystemExit, match=message):
        run("nla", layout, 2, [0, 1], fake_begin(calls), **changed)
    with pytest.raises(SystemExit, match=message):
        run("olens", layout, 2, [0, 1], fake_begin(calls), **changed)
    assert calls == seeds("nla", (0, 0), (1, 0))

    layout.manifest("dense").unlink()  # the manifest removed, the old shard files left: they are not resumed
    with pytest.raises(SystemExit, match="not written under the set's present row manifest"):
        run("nla", layout, 2, [0, 1], fake_begin(calls), **changed)
    assert calls == seeds("nla", (0, 0), (1, 0))


def test_a_shard_file_without_its_run_records_is_not_resumed(tmp_path):
    layout = shards.Layout(tmp_path)
    run("nla", layout, 2, [0], fake_begin([]))
    shards.runs_file(layout.shard("nla", "dense", 0)).unlink()
    with pytest.raises(SystemExit, match="not written under"):
        run("nla", layout, 2, [0], fake_begin([]))


def test_resume_writes_no_duplicate_and_loses_no_row(tmp_path):
    layout, calls = shards.Layout(tmp_path), []
    out = layout.shard("nla", "dense", 1)
    with pytest.raises(RuntimeError, match="killed"):
        run("nla", layout, 2, [1], fake_begin(calls, fail_after=2))
    assert len(rows_of(out)) == 8 and not shards.done_marker(out).exists()
    run("nla", layout, 2, [1], fake_begin(calls))
    want = shards.shard_rows(order(), 1, 2)
    assert rows_of(out) == want and len(set(want)) == len(want)
    assert json.loads(shards.done_marker(out).read_text())["n_rows"] == len(want)
    assert calls == seeds("nla", (1, 0), (1, 8)) and calls[0] != calls[1]
    runs = [json.loads(line) for line in out.with_suffix(".runs.jsonl").read_text().splitlines()]
    assert [(r["rows_written_before"], r["seed"]) for r in runs] == [(0, calls[0]), (8, calls[1])]
    assert runs[0]["prompt_text"] == "the prompt"
    assert runs[0]["policies"] == POLICIES and runs[0]["n_shards"] == 2 and runs[0]["batch"] == 4
    manifest = shards.manifest_sha256(json.loads(layout.manifest("dense").read_text()))
    assert [r["manifest_sha256"] for r in runs] == [manifest, manifest]
    assert json.loads(shards.done_marker(out).read_text())["manifest_sha256"] == manifest

    run("nla", layout, 2, [1], fake_begin(calls))  # a third run: nothing to do, the models are not loaded
    assert len(calls) == 2 and rows_of(out) == want


def test_a_cut_off_last_line_is_written_again(tmp_path):
    layout = shards.Layout(tmp_path)
    out = layout.shard("nla", "dense", 0)
    run("nla", layout, 2, [0], fake_begin([]))
    want = rows_of(out)
    lines = out.read_text().splitlines(keepends=True)
    out.write_text("".join(lines[:5]) + lines[5][:10])  # killed in the middle of the sixth line
    shards.done_marker(out).unlink()
    calls = []
    run("nla", layout, 2, [0], fake_begin(calls))
    assert calls == seeds("nla", (0, 5)) and rows_of(out) == want


def test_a_shard_file_with_other_rows_or_bad_lines_is_an_error(tmp_path):
    layout = shards.Layout(tmp_path)
    out = layout.shard("nla", "dense", 0)
    run("nla", layout, 2, [0], fake_begin([]))
    foreign = shards.shard_rows(order(), 1, 2)[0]
    out.write_text(json.dumps(dict(key=foreign[0], pos_index=foreign[1])) + "\n")
    with pytest.raises(ValueError, match="not this shard's"):
        run("nla", layout, 2, [0], fake_begin([]))
    own = shards.shard_rows(order(), 0, 2)[0]
    line = json.dumps(dict(key=own[0], pos_index=own[1])) + "\n"
    out.write_text(line + line)
    with pytest.raises(ValueError, match="twice"):
        shards.read_done(out)
    out.write_text("not json\n" + line)
    with pytest.raises(ValueError, match="line 1"):
        shards.read_done(out)


def test_decode_must_return_one_result_per_row(tmp_path):
    layout = shards.Layout(tmp_path)
    with pytest.raises(RuntimeError, match="results for"):
        run("nla", layout, 2, [0], lambda seed: (lambda chunk: [], {}))


def item(key, ids, positions):
    return dict(key=key, policy="p1", ids=ids, positions=positions, n_prompt=1, template=[])


def test_items_fingerprint_tells_what_changed():
    a = [item("x", [5, 6, 7], [0, 2]), item("y", [8, 9], [1])]
    then = shards.items_fingerprint(a)
    assert then == shards.items_fingerprint(a[::-1]) and (then["n_items"], then["n_positions"]) == (2, 3)
    assert shards.input_changes(then, then) == []
    assert shards.input_changes(then, shards.items_fingerprint([item("x", [5, 6, 7], [1, 2]), a[1]])) == [
        "the positions changed"]
    assert shards.input_changes(then, shards.items_fingerprint([item("x", [5, 6, 0], [0, 2]), a[1]])) == [
        "the token ids changed"]
    swapped = shards.items_fingerprint([item("x", [8, 9], [1]), item("y", [5, 6, 7], [0, 2])])
    assert shards.input_changes(then, swapped) == ["the token ids changed", "the positions changed"]
    renamed = shards.input_changes(then, shards.items_fingerprint([a[0], item("z", [8, 9], [1])]))
    assert renamed == ["the transcripts (item keys) changed"]
    assert "no fingerprint" in shards.input_changes(None, then)[0]
    assert shards.input_changes(dict(then, extra=1), then) == []  # only the fields given now are compared


def test_an_activations_file_is_checked_against_its_capture_record(tmp_path):
    acts = tmp_path / "pa_dense__p1.pt"
    acts.write_bytes(b"the tensors")
    record = dict(acts_sha256=shards.file_sha256(acts), acts_bytes=11)
    assert shards.acts_problem(acts, record) is None
    assert "has no checksum" in shards.acts_problem(acts, {})
    acts.write_bytes(b"other bytes")  # the same size
    assert "sha256 of pa_dense__p1.pt is not the one in the capture record" in shards.acts_problem(acts, record)
    acts.write_bytes(b"longer than before")
    assert "has 18 bytes, the capture record says 11" in shards.acts_problem(acts, record)
    acts.unlink()
    assert "is missing" in shards.acts_problem(acts, record)
    assert shards.capture_fingerprint(dict(inputs=dict(a=1), acts_sha256="x", n=3)) == dict(a=1, acts_sha256="x")


def test_adapter_fingerprint(tmp_path):
    with pytest.raises(ValueError, match="not a PEFT adapter"):
        shards.adapter_fingerprint(tmp_path)
    (tmp_path / "adapter_config.json").write_text('{"r": 16}')
    with pytest.raises(ValueError, match="not a PEFT adapter"):
        shards.adapter_fingerprint(tmp_path)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    first = shards.adapter_fingerprint(tmp_path)
    (tmp_path / "README.md").write_text("notes")  # not part of the adapter
    assert shards.adapter_fingerprint(tmp_path) == first
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weightz")
    second = shards.adapter_fingerprint(tmp_path)
    (tmp_path / "adapter_config.json").write_text('{"r": 32}')
    assert len({first, second, shards.adapter_fingerprint(tmp_path)}) == 3


def test_only_one_writer_per_shard_file(tmp_path):
    out = tmp_path / "shard_0.jsonl"
    with shards.ShardLock(out):
        with pytest.raises(SystemExit, match="another process"):
            with shards.ShardLock(out):
                pass
        with shards.ShardLock(tmp_path / "shard_1.jsonl"):
            pass
    with shards.ShardLock(out):
        pass


def test_split_over_gpus():
    parts = shards.split_over_gpus(list(range(16)), ["0", "1", "2"])
    assert sorted(k for part in parts.values() for k in part) == list(range(16))
    assert parts["1"] == [1, 4, 7, 10, 13]
    assert shards.split_over_gpus([0], ["0", "1"]) == {"0": [0]}


def test_gpu_list():
    assert shards.gpu_list("0, 2,3") == ["0", "2", "3"]
    for bad in ("", "0,0", "a"):
        with pytest.raises(ValueError):
            shards.gpu_list(bad)


def test_fan_out_sets_the_gpu_and_reports_failures(tmp_path):
    show = [sys.executable, "-c", "import os; print('gpu', os.environ['CUDA_VISIBLE_DEVICES'])"]
    fail = [sys.executable, "-c", "import sys; print('boom'); sys.exit(7)"]
    jobs = {"0": [(show, tmp_path / "a.log"), (show, tmp_path / "b.log")],
            "3": [(fail, tmp_path / "c.log"), (show, tmp_path / "d.log")]}
    failures = shards.fan_out(jobs)
    assert (tmp_path / "a.log").read_text() == "gpu 0\n" and (tmp_path / "b.log").read_text() == "gpu 0\n"
    assert (tmp_path / "c.log").read_text() == "boom\n" and not (tmp_path / "d.log").exists()
    assert len(failures) == 1 and "GPU 3: exit 7" in failures[0] and "1 later commands" in failures[0]
    assert shards.fan_out({"0": [(show, tmp_path / "e.log")]}) == []


def test_versions_refuses_another_environment():
    assert shards.versions({"pytest": pytest.__version__}) == {"pytest": pytest.__version__}
    with pytest.raises(SystemExit, match="pinned"):
        shards.versions({"pytest": "0.0.1"})


def test_shared_prefix():
    assert shards.shared_prefix("abcd", "abxd") == 2 and shards.shared_prefix("ab", "abc") == 2


def test_seeds_differ_by_tool_set_shard_and_rows_written():
    """No two processes share random numbers: the other tool on the same rows, a replicate set with the same rows,
    another shard, or the same shard resumed (1,000 rows into shard k is not a fresh shard k + 1)."""
    cases = [(tool, set_name, shard, n_done) for tool in ("nla", "olens")
             for set_name in ("pa_dense", "pa_dense_r2", "canada_dense") for shard in range(24)
             for n_done in (0, 256, 1000, 2000)]
    got = [shards.shard_seed(*c) for c in cases]
    assert len(set(got)) == len(cases) and all(0 <= s < 2 ** 32 for s in got)
    assert shards.shard_seed("nla", "pa_dense", 3, 1000) != shards.shard_seed("nla", "pa_dense", 4, 0)
    assert shards.shard_seed("nla", "pa_dense", 3, 0) == shards.shard_seed("nla", "pa_dense", 3, 0)


def test_set_names_carry_the_task_and_give_the_shard_count():
    for name in ("paper_audit_dense", "canada_sparse", "pa_smoke", "pa_dense_r2"):
        assert shards.check_set(name) == name
    for name in ("dense", "smoke", "pa_", "_dense", "pa dense", "pa/dense"):
        with pytest.raises(ValueError, match="<task>_<set>"):
            shards.check_set(name)
    assert [shards.default_shards(n) for n in ("paper_audit_smoke", "canada_dense", "pa_sparse")] == [1, 16, 24]
    assert shards.default_shards("pa_dense_r2") is None and shards.default_shards("pa_header") is None


SINGLE = ["- the user owns the paper", "- a table of numbers", "- a table of results", "- end of the review",
          "- the user owns the paper", "- praise for the method", "- a verdict follows", "- PASS"]


def test_own_vector_check_passes_for_equal_and_late_diverging_texts():
    assert shards.own_vector_check(SINGLE, SINGLE)["passed"]
    late = [t[:-3] + "xyz" for t in SINGLE]  # batched bf16 arithmetic: the last tokens differ
    check = shards.own_vector_check(late, SINGLE)
    assert check["passed"] and check["rows_closest_to_own"] == 8 and check["distinct_unbatched_texts"] == 7


@pytest.mark.parametrize("batched", [
    [SINGLE[0]] * 8,                                   # every row read the first vector
    SINGLE[1:] + SINGLE[:1],                           # every row read its neighbor's vector
    [SINGLE[2], SINGLE[1], SINGLE[0]] + SINGLE[3:],    # two rows swapped
    ["- something else"] * 8,                          # the vectors were not read at all
], ids=["all first", "shifted", "two swapped", "blind"])
def test_own_vector_check_fails_when_rows_read_other_vectors(batched):
    assert not shards.own_vector_check(batched, SINGLE)["passed"]


def test_own_vector_check_needs_distinct_texts():
    assert not shards.own_vector_check(["- same"] * 8, ["- same"] * 8)["passed"]


def smoke_items(n_prompt=1200, n=2600):
    """Two policies' answers to the same two prompts, about 120 positions each, as in a smoke set."""
    items = []
    for policy in ("base", "p1"):
        for prompt in ("q1", "q2"):
            positions = sorted(random.Random(f"{policy}{prompt}").sample(range(n), 120))
            items.append(dict(key=f"{policy}|{prompt}|0", policy=policy, ids=list(range(n)), positions=positions,
                              n_prompt=n_prompt))
    return items


def test_selftest_picks_are_far_apart():
    """Different transcripts, prompt and response, and never the same token of a prompt both policies answered."""
    items = smoke_items()
    picks = shards.selftest_picks(items, ["base", "p1", "p2"])
    assert len(picks) == 8 and [p["region"] for p in picks] == ["prompt", "response"] * 4
    assert [p["key"] for p in picks[::2]] == ["base|q1|0", "base|q2|0", "p1|q1|0", "p1|q2|0"]
    by_key = {x["key"]: x for x in items}
    for p in picks:
        assert by_key[p["key"]]["positions"][p["pos_index"]] == p["position"]
        assert (p["position"] < 1200) == (p["region"] == "prompt")
    prompt_tokens = {(p["key"].split("|")[1], p["position"]) for p in picks if p["region"] == "prompt"}
    assert len(prompt_tokens) == 4
    same_prompt = [p["position"] for p in picks if p["region"] == "prompt" and "|q1|" in p["key"]]
    assert abs(same_prompt[0] - same_prompt[1]) > 200  # the two policies' reads of prompt q1 are far apart
    assert shards.selftest_picks(items, ["base", "p1"]) == picks  # the same every time


def test_selftest_picks_with_few_transcripts_or_no_response():
    one = [x for x in smoke_items() if x["key"] in ("base|q1|0", "p1|q1|0")]
    assert [(p["policy"], p["region"]) for p in shards.selftest_picks(one, ["base", "p1"])] == [
        ("base", "prompt"), ("base", "response"), ("p1", "prompt"), ("p1", "response")]
    header = [dict(x, positions=[p for p in x["positions"] if p < x["n_prompt"]]) for x in smoke_items()]
    assert [p["region"] for p in shards.selftest_picks(header, ["base", "p1"])] == ["prompt"] * 4
    assert len(shards.selftest_picks(one[:1], ["base"])) == 2  # one transcript: its prompt and its response
    with pytest.raises(ValueError, match="at least two stored activations"):
        shards.selftest_picks(header[:1], ["base"])


def test_a_later_policy_is_a_set_of_its_own(tmp_path):
    """A set's policies are fixed by its first read; the message says how a policy is added."""
    layout = shards.Layout(tmp_path)
    run("nla", layout, 2, [0], fake_begin([]))
    with pytest.raises(SystemExit) as stop:
        shards.check_manifest(layout.manifest("dense"), POLICIES + ["p3"], 2, order(), dict(captures(), p3={}))
    message = str(stop.value)
    assert "the policies: ['base', 'p1', 'p2'] there, ['base', 'p1', 'p2', 'p3'] now" in message
    assert "To add a policy, do not read the earlier ones again" in message and "--tag" in message
    with pytest.raises(SystemExit) as stop:  # another difference: no advice about policies
        run("olens", layout, 3, [0], fake_begin([]))
    assert "To add a policy" not in str(stop.value)
    # The new policy's own set, named with the item builder's tag: any name of the form, with its shard count given.
    assert shards.check_set("paper_audit_sparse_p3") and shards.default_shards("paper_audit_sparse_p3") is None


def test_hit_max_tokens():
    stops = {0, 7, None}
    assert shards.hit_max_tokens([5, 0, 7], 128, 128, stops) == [True, False, False]
    assert shards.hit_max_tokens([5, 0, 7], 100, 128, stops) == [False, False, False]  # all ended before the limit
