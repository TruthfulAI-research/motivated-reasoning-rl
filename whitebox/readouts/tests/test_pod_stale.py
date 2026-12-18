"""Stored activations and reads are used again only for the inputs they were made from: the items (keys, token ids,
positions), the adapter's files and the model revision. One set goes through capture, both tools and merge; then an
input changes under the same set and policy names, and every step that would use the stored outputs again must stop
and say what changed. The model is replaced: the stored activations are a stand-in file, and the tools' decode returns
the row."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture  # noqa: E402
import podrun  # noqa: E402
import shards  # noqa: E402

SET, POLICY = "t_smoke", "p1"
SAMPLER = "tinker://run/sampler_weights/final-000500"


def items(positions=(1, 7), ids=None, key="p1|x|0"):
    return [dict(key=key, policy=POLICY, ids=ids or list(range(100, 112)), positions=list(positions), n_prompt=5,
                 template=[4], item_id="x")]


def push(layout, its=None, weights=None, finished=True):
    """What `podrun.py push` leaves on the pod: the set's items file, the policy's adapter folder, and (when the push
    was not cut off) the record of what was pushed."""
    layout.pushed(SET).unlink(missing_ok=True)
    if its is not None:
        layout.items(SET).parent.mkdir(parents=True, exist_ok=True)
        layout.items(SET).write_text(json.dumps(its))
    if weights is not None:
        layout.adapter(POLICY).mkdir(parents=True, exist_ok=True)
        (layout.adapter(POLICY) / "adapter_config.json").write_text('{"r": 16}')
        (layout.adapter(POLICY) / "adapter_model.safetensors").write_bytes(weights)
        (layout.adapter(POLICY) / "export_summary.json").write_text(json.dumps(dict(sampler_path=SAMPLER)))
    if finished:
        layout.pushed(SET).write_text(json.dumps(dict(
            set=SET, items_sha256=shards.file_sha256(layout.items(SET)),
            adapters={POLICY: shards.adapter_fingerprint(layout.adapter(POLICY))})))


def first_capture(layout):
    """What capture.capture leaves, without the model: the activations (here only their shape) and the record with
    the fingerprint of the inputs on the pod."""
    its = capture.policy_items(layout, SET, POLICY)
    acts = layout.acts(SET, POLICY)
    acts.parent.mkdir(parents=True, exist_ok=True)
    acts.write_text(json.dumps({x["key"]: len(x["positions"]) for x in its}) + f" captured at {its[0]['positions']}")
    inputs = capture.current_inputs(layout, POLICY, its, capture.pushed_set(layout, SET),
                                    capture.subject_revision())
    shards.write_json(layout.capture_summary(SET, POLICY),
                      dict(policy=POLICY, n=sum(len(x["positions"]) for x in its), inputs=inputs,
                           acts_sha256=shards.file_sha256(acts), acts_bytes=acts.stat().st_size,
                           adapter=capture.adapter_record(layout, POLICY, inputs)))


def tool(layout, name) -> int:
    """The steps of nla_read.read and olens_read.read around the model. -> the number of shards it wrote rows to."""
    captures = capture.verify_captures(layout, SET, [POLICY])
    lengths = json.loads(layout.acts(SET, POLICY).read_text().split(" captured at ")[0])
    order = shards.shuffled(shards.all_rows([lengths]))
    manifest = shards.check_manifest(layout.manifest(SET), [POLICY], 1, order, captures)
    wrote = []

    def begin(seed):
        wrote.append(seed)
        return (lambda chunk: [dict(explanation=f"read of {key} #{j}") for key, j in chunk]), {}

    shards.read_shards(name, layout, SET, [POLICY], 1, [0], 8, order, begin, manifest)
    return len(wrote)


def merge(layout, its, *extra):
    path = layout.root / f"{SET}_items.json"  # on the host
    path.write_text(json.dumps(its))
    path.with_suffix(".summary.json").write_text(json.dumps(dict(weights={POLICY: SAMPLER})))
    podrun.main(["--run", str(layout.root), "merge", "--set", SET, "--items", str(path), "--pod-dir",
                 str(layout.root / "out"), "--out", str(layout.root / "results"), "--require-complete", *extra])
    return [json.loads(line) for line in (layout.root / "results" / f"{SET}_reads.jsonl").read_text().splitlines()]


@pytest.fixture
def done(tmp_path, monkeypatch):
    """A set that went through every step once, with positions [1, 7]."""
    revision = {"now": "rev1"}  # the snapshot a capture loads; the pin, which the tools compare with, is rev1 too
    monkeypatch.setattr(capture, "subject_revision", lambda: revision["now"])
    monkeypatch.setattr(capture, "SUBJECT_REVISION", "rev1")
    layout = shards.Layout(tmp_path)
    layout.revision = revision
    push(layout, items(), b"step 500")
    first_capture(layout)
    assert tool(layout, "nla") == 1 and tool(layout, "olens") == 1
    assert [r["position"] for r in merge(layout, items())] == [1, 7]
    return layout


def test_the_same_inputs_are_reused(done, capsys):
    capture.capture(done, SET, POLICY)
    assert "exists for these inputs, skipped" in capsys.readouterr().out
    assert tool(done, "nla") == 0 and tool(done, "olens") == 0
    assert [r["position"] for r in merge(done, items())] == [1, 7]
    push(done, items(), b"step 500")  # the same files pushed again
    capture.capture(done, SET, POLICY)
    assert tool(done, "nla") == 0


CHANGES = [
    ("positions", dict(its=items(positions=(3, 9))), "the positions changed"),
    ("token ids", dict(its=items(ids=list(range(500, 540)))), "the token ids changed"),
    ("adapter", dict(weights=b"step 600"), "the adapter \\(its weights or its config\\) changed"),
    ("key", dict(its=items(key="p1|y|0")), "the transcripts \\(item keys\\) changed"),
    ("more positions", dict(its=items(positions=(1, 3, 9))), "the number of positions changed"),
]


@pytest.mark.parametrize("name, change, message", CHANGES, ids=[c[0] for c in CHANGES])
def test_capture_and_tools_stop_when_an_input_changed(done, name, change, message):
    acts, record = done.acts(SET, POLICY).read_text(), done.capture_summary(SET, POLICY).read_text()
    reads = done.shard("nla", SET, 0).read_text()
    push(done, **change)
    with pytest.raises(SystemExit, match=f"captured from other inputs.*{message}"):
        capture.capture(done, SET, POLICY)
    for name_ in ("nla", "olens"):
        with pytest.raises(SystemExit, match=f"captured from other inputs.*{message}"):
            tool(done, name_)
    assert done.acts(SET, POLICY).read_text() == acts and done.capture_summary(SET, POLICY).read_text() == record
    assert done.shard("nla", SET, 0).read_text() == reads


def test_capture_and_tools_stop_when_the_model_revision_changed(done, monkeypatch):
    done.revision["now"] = "rev2"  # the code's pin was moved, and the new snapshot is on the pod
    monkeypatch.setattr(capture, "SUBJECT_REVISION", "rev2")
    for step in (lambda: capture.capture(done, SET, POLICY), lambda: tool(done, "nla"), lambda: tool(done, "olens")):
        with pytest.raises(SystemExit, match="the model revision changed \\(rev1 at the capture, rev2 now\\)"):
            step()


def test_the_tools_do_not_need_the_subject_model_on_the_pod(done, monkeypatch):
    """A pod that only resumes shards after a restore has no Qwen3.8 snapshot: the tools compare the capture
    record's revision with the pin and do not look the snapshot up. Capture, which loads the model, does."""
    def no_snapshot():
        raise SystemExit("Qwen/Qwen3.8-27B is not in the cache")

    monkeypatch.setattr(capture, "subject_revision", no_snapshot)
    assert tool(done, "nla") == 0 and tool(done, "olens") == 0
    with pytest.raises(SystemExit, match="is not in the cache"):
        capture.capture(done, SET, POLICY)


def test_a_push_that_was_cut_off_stops_capture_and_tools(done):
    """The push record is written last. Without it, or with other files on the pod than it names, nothing runs: a
    cut-off push can leave new items beside an old adapter, or a new adapter config beside old weights."""
    steps = (lambda: capture.capture(done, SET, POLICY), lambda: tool(done, "nla"), lambda: tool(done, "olens"))
    push(done, its=items(positions=(3, 9)), finished=False)
    for step in steps:
        with pytest.raises(SystemExit, match="the push of set t_smoke did not finish"):
            step()
    push(done, its=items(), weights=b"step 500")  # pushed again in full, as it was
    assert tool(done, "nla") == 0

    (done.adapter(POLICY) / "adapter_model.safetensors").write_bytes(b"other weights")  # the record names the old
    for step in steps:
        with pytest.raises(SystemExit, match="is not the adapter that was pushed with this set"):
            step()
    push(done, its=items(), weights=b"step 500")
    done.items(SET).write_text(json.dumps(items(positions=(3, 9))))  # items copied again, the record not written
    for step in steps:
        with pytest.raises(SystemExit, match="is not the items file that was pushed with the set"):
            step()


def test_a_capture_record_without_a_fingerprint_is_not_reused(done):
    record = json.loads(done.capture_summary(SET, POLICY).read_text())
    del record["inputs"]
    done.capture_summary(SET, POLICY).write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="no fingerprint of its inputs"):
        capture.capture(done, SET, POLICY)


@pytest.mark.parametrize("name, change, message", CHANGES[:3], ids=[c[0] for c in CHANGES[:3]])
def test_reads_of_an_earlier_capture_are_not_resumed(done, name, change, message):
    """The activations were captured again from the changed inputs; the old reads are still there."""
    push(done, **change)
    done.acts(SET, POLICY).unlink()
    done.capture_summary(SET, POLICY).unlink()
    first_capture(done)
    for name_ in ("nla", "olens"):
        with pytest.raises(SystemExit, match=f"written for other inputs.*policy p1: {message}"):
            tool(done, name_)
    done.manifest(SET).unlink()  # only the manifest removed: the shard files alone are refused too
    with pytest.raises(SystemExit, match="not written under the set's present row manifest"):
        tool(done, "nla")


@pytest.mark.parametrize("its, message", [
    (items(positions=(3, 9)), "the positions changed"),
    (items(ids=list(range(500, 540))), "the token ids changed"),
])
def test_merge_stops_for_items_the_reads_were_not_made_from(done, its, message):
    before = (done.root / "results" / f"{SET}_reads.jsonl").read_text()
    with pytest.raises(SystemExit, match=f"made from other inputs.*{message}"):
        merge(done, its)
    assert (done.root / "results" / f"{SET}_reads.jsonl").read_text() == before


def test_a_capture_record_beside_another_activations_file_is_not_trusted(done):
    """What an interrupted copy can leave: the record of a new capture (positions [3, 9]) beside the activations of
    the old one ([1, 7]). The record's fingerprint fits the new items, so only the file's checksum can tell."""
    old_acts = done.acts(SET, POLICY).read_bytes()
    push(done, its=items(positions=(3, 9)))
    for path in (done.acts(SET, POLICY), done.capture_summary(SET, POLICY)):
        path.unlink()
    first_capture(done)                        # the new capture ...
    done.acts(SET, POLICY).write_bytes(old_acts)   # ... but the old tensor file in its place
    assert len(old_acts) == done.acts(SET, POLICY).stat().st_size  # the size alone does not tell
    for step in (lambda: capture.capture(done, SET, POLICY), lambda: tool(done, "nla"), lambda: tool(done, "olens")):
        with pytest.raises(SystemExit, match="do not belong together: the sha256 of t_smoke__p1.pt is not"):
            step()
    done.acts(SET, POLICY).write_bytes(old_acts + b" and more")
    with pytest.raises(SystemExit, match="do not belong together: .* bytes, the capture record says"):
        capture.capture(done, SET, POLICY)
    record = json.loads(done.capture_summary(SET, POLICY).read_text())
    del record["acts_sha256"]
    done.capture_summary(SET, POLICY).write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="has no checksum of its activations file"):
        capture.capture(done, SET, POLICY)


def test_reads_are_bound_to_the_activations_file_they_were_made_from(done):
    """The same inputs captured again give another file (GPU arithmetic is not bit-for-bit repeatable): the reads
    made from the first file are not passed off as reads of the second."""
    acts = done.acts(SET, POLICY)
    acts.write_text(acts.read_text() + " again")
    record = json.loads(done.capture_summary(SET, POLICY).read_text())
    record.update(acts_sha256=shards.file_sha256(acts), acts_bytes=acts.stat().st_size)
    done.capture_summary(SET, POLICY).write_text(json.dumps(record))
    capture.capture(done, SET, POLICY)  # the pair is consistent
    with pytest.raises(SystemExit, match="written for other inputs.*policy p1: the stored activations file changed"):
        tool(done, "nla")
    with pytest.raises(SystemExit, match="made from another capture .*the stored activations file changed"):
        merge(done, items())


def test_the_capture_record_names_the_adapter(done):
    record = json.loads(done.capture_summary(SET, POLICY).read_text())
    assert record["adapter"] == dict(folder=str(done.adapter(POLICY)), sha256=record["inputs"]["adapter_sha256"],
                                     export_summary=dict(sampler_path=SAMPLER))
    assert record["inputs"]["adapter_sha256"] == shards.adapter_fingerprint(done.adapter(POLICY))
    assert capture.adapter_record(done, "base", {}) is None
