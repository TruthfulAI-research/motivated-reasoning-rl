"""The pod commands' arguments, the per-GPU child commands and the item checks (readouts/pod/readout_pod.py,
capture.py). Nothing here loads a model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import capture  # noqa: E402
import readout_pod  # noqa: E402
import shards  # noqa: E402


def parse(*argv):
    return readout_pod.parse(list(argv))


def test_shard_count_defaults_are_adams_by_the_end_of_the_set_name():
    assert parse("nla", "--set", "paper_audit_dense", "--policies", "base,p1").n_shards == 16
    assert parse("olens", "--set", "canada_sparse", "--policies", "base,p1").n_shards == 24
    a = parse("nla", "--set", "pa_smoke", "--policies", "base,p1")
    assert (a.n_shards, a.shards, a.batch, a.gpus) == (1, [0], 256, None)
    assert parse("nla", "--set", "pa_dense", "--policies", "base", "--n-shards", "8").shards == list(range(8))
    assert parse("nla", "--set", "pa_dense_r2", "--policies", "base", "--n-shards", "16").n_shards == 16
    for name in ("pa_dense_r2", "pa_header", "paper_audit_sparse_p3"):  # a replicate, another kind of set, or a
        with pytest.raises(SystemExit):                                  # later policy's set: no default
            parse("nla", "--set", name, "--policies", "base")
    a = parse("olens", "--set", "paper_audit_sparse_p3", "--policies", "p3", "--n-shards", "24", "--gpus", "all")
    assert (a.set, a.policies, a.n_shards) == ("paper_audit_sparse_p3", ["p3"], 24)
    assert parse("capture", "--set", "paper_audit_sparse_p3", "--policies", "p3").policies == ["p3"]


@pytest.mark.parametrize("argv", [
    ("nla", "--set", "pa_dense", "--policies", "base", "--shards", "16"),       # outside 0..15
    ("nla", "--set", "pa_dense", "--policies", "base", "--shards", "1,1"),
    ("nla", "--set", "pa_dense", "--policies", "base", "--n-shards", "0"),
    ("nla", "--set", "pa_dense", "--policies", "base", "--batch", "0"),
    ("nla", "--set", "pa_dense", "--policies", "base,base"),
    ("nla", "--set", "pa_dense", "--policies", ""),
    ("nla", "--set", "a/b_dense", "--policies", "base"),                      # part of a file name
    ("nla", "--set", "dense", "--policies", "base"),                          # no task in the set's name
    ("capture", "--set", "smoke", "--policies", "base"),
    ("olens", "--set", "pa_dense", "--policies", "base,../x"),
    ("capture", "--set", "pa_dense", "--policies", "base,p1"),                  # two policies in one process
    ("nla-selftest", "--set", "pa_smoke", "--policies", "base"),
    ("download", "--tool", "other"),
    ("capture", "--set", "pa_dense"),                                         # no policies
])
def test_bad_arguments_are_refused(argv):
    with pytest.raises(SystemExit):
        parse(*argv)


def test_a_selftest_takes_the_first_two_policies():
    assert parse("olens-selftest", "--set", "pa_smoke", "--policies", "base,p1,p2").policies == ["base", "p1"]


def test_capture_takes_one_policy_or_gpus():
    assert parse("capture", "--set", "pa_dense", "--policies", "p1").policies == ["p1"]
    assert parse("capture", "--set", "pa_dense", "--policies", "base,p1", "--gpus", "all").gpus == "all"


def test_read_children_cover_every_shard_once_and_both_tools_alike(tmp_path):
    layout = shards.Layout(tmp_path)
    per_tool = {}
    for tool in ("nla", "olens"):
        a = parse(tool, "--set", "pa_dense", "--policies", "base,p1", "--gpus", "0,1,2", "--batch", "64")
        jobs = readout_pod.child_jobs(a, shards.gpu_list(a.gpus), layout)
        assert set(jobs) == {"0", "1", "2"}
        got = {}
        for gpu, commands in jobs.items():
            (cmd, log), = commands
            assert cmd[:3] == [sys.executable, str(readout_pod.HERE), tool] and "--gpus" not in cmd
            assert cmd[cmd.index("--policies") + 1] == "base,p1" and cmd[cmd.index("--n-shards") + 1] == "16"
            assert cmd[cmd.index("--batch") + 1] == "64" and cmd[cmd.index("--root") + 1] == str(tmp_path)
            assert log == tmp_path / "logs" / f"pa_dense_{tool}_gpu{gpu}.log"
            got[gpu] = [int(k) for k in cmd[cmd.index("--shards") + 1].split(",")]
            assert readout_pod.parse(cmd[2:]).shards == got[gpu]  # the child accepts its own command line
        assert sorted(k for part in got.values() for k in part) == list(range(16))
        per_tool[tool] = got
    assert per_tool["nla"] == per_tool["olens"]


def test_a_shard_subset_and_fewer_shards_than_gpus(tmp_path):
    layout = shards.Layout(tmp_path)
    a = parse("nla", "--set", "pa_sparse", "--policies", "base", "--gpus", "0,1", "--shards", "3,5,8")
    jobs = readout_pod.child_jobs(a, ["0", "1"], layout)
    assert [c[0][c[0].index("--shards") + 1] for c in (jobs["0"][0], jobs["1"][0])] == ["3,8", "5"]
    a = parse("nla", "--set", "pa_smoke", "--policies", "base", "--gpus", "0,1")
    assert set(readout_pod.child_jobs(a, ["0", "1"], layout)) == {"0"}


def test_capture_children_are_one_process_per_policy(tmp_path):
    a = parse("capture", "--set", "pa_dense", "--policies", "base,p1,p2", "--gpus", "0,1", "--allow-zero-lora")
    jobs = readout_pod.child_jobs(a, ["0", "1"], shards.Layout(tmp_path))
    policies = {gpu: [cmd[cmd.index("--policies") + 1] for cmd, _ in commands] for gpu, commands in jobs.items()}
    assert policies == {"0": ["base", "p2"], "1": ["p1"]}
    for commands in jobs.values():
        for cmd, log in commands:
            assert "--allow-zero-lora" in cmd and readout_pod.parse(cmd[2:]).cmd == "capture"
            assert log.name == f"pa_dense_capture_{cmd[cmd.index('--policies') + 1]}.log"


def test_commands_need_hf_home_and_reads_are_offline(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HOME", raising=False)
    with pytest.raises(SystemExit, match="HF_HOME"):
        readout_pod.main(["nla", "--set", "pa_smoke", "--policies", "base", "--root", str(tmp_path)])
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setattr(shards, "fan_out", lambda jobs: ["GPU 0: exit 1"])
    with pytest.raises(SystemExit, match="GPU 0"):
        readout_pod.main(["nla", "--set", "pa_smoke", "--policies", "base", "--root", str(tmp_path), "--gpus", "0"])
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_a_gpus_run_starts_the_script_once_per_unit(tmp_path, monkeypatch):
    """The real parent and children, on a capture that has nothing to do (its files exist for the same inputs), that
    finds other inputs, or that cannot start. The model is a snapshot folder with nothing in it."""
    pytest.importorskip("huggingface_hub")
    layout, name = shards.Layout(tmp_path), "pa_smoke"
    hub = tmp_path / "hf" / "hub" / "models--Qwen--Qwen3.8-27B"
    (hub / "snapshots" / capture.SUBJECT_REVISION).mkdir(parents=True)
    items = [item("base|x", policy="base"), item("p1|x")]
    layout.items(name).parent.mkdir(parents=True)
    layout.items(name).write_text(json.dumps(items))
    layout.adapter("p1").mkdir(parents=True)
    (layout.adapter("p1") / "adapter_config.json").write_text("{}")
    (layout.adapter("p1") / "adapter_model.safetensors").write_bytes(b"weights")
    layout.acts(name, "base").parent.mkdir(parents=True)
    monkeypatch.setattr(capture, "subject_revision", lambda: capture.SUBJECT_REVISION)

    def pushed():  # the record `podrun.py push` writes last
        layout.pushed(name).write_text(json.dumps(dict(
            items_sha256=shards.file_sha256(layout.items(name)),
            adapters={"p1": shards.adapter_fingerprint(layout.adapter("p1"))})))

    pushed()
    for p in ("base", "p1"):
        layout.acts(name, p).write_bytes(b"")
        inputs = capture.current_inputs(layout, p, [x for x in items if x["policy"] == p],
                                        capture.pushed_set(layout, name), capture.SUBJECT_REVISION)
        layout.capture_summary(name, p).write_text(json.dumps(dict(
            policy=p, inputs=inputs, acts_sha256=shards.file_sha256(layout.acts(name, p)), acts_bytes=0)))
    env = {**os.environ, "HF_HOME": str(tmp_path / "hf")}

    def run(policies):
        return subprocess.run([sys.executable, str(readout_pod.HERE), "capture", "--root", str(tmp_path), "--set",
                               name, "--policies", policies, "--gpus", "0,1"], env=env, capture_output=True,
                              text=True)

    r = run("base,p1")
    assert r.returncode == 0, r.stderr + layout.log(f"{name}_capture_base").read_text()
    for p in ("base", "p1"):
        assert "exists for these inputs, skipped" in layout.log(f"{name}_capture_{p}").read_text()

    r = run("base,p1,p2")  # p2 has no items: its process fails, the others do not
    assert r.returncode == 1 and "GPU 0: exit 1" in r.stderr and f"{name}_capture_p2.log" in r.stderr
    assert "no items for policy 'p2'" in layout.log(f"{name}_capture_p2").read_text()

    (layout.adapter("p1") / "adapter_model.safetensors").write_bytes(b"other weights")  # same policy name
    pushed()
    r = run("base,p1")
    assert r.returncode == 1 and "GPU 1: exit 1" in r.stderr
    assert "the adapter (its weights or its config) changed" in layout.log(f"{name}_capture_p1").read_text()


def test_capture_checks_its_environment_before_it_loads_the_model(tmp_path, monkeypatch):
    """A capture that has work to do runs only in the NLA environment (Adam's capture image)."""
    layout = shards.Layout(tmp_path)
    layout.items("pa_smoke").parent.mkdir(parents=True)
    layout.items("pa_smoke").write_text(json.dumps([item("base|x", policy="base")]))
    layout.pushed("pa_smoke").write_text(json.dumps(dict(
        items_sha256=shards.file_sha256(layout.items("pa_smoke")), adapters={})))
    monkeypatch.setattr(capture, "subject_revision", lambda: capture.SUBJECT_REVISION)
    seen = []

    def other_environment(pins):
        seen.append(pins)
        raise SystemExit("this environment has other versions")

    monkeypatch.setattr(capture, "versions", other_environment)
    with pytest.raises(SystemExit, match="other versions"):
        capture.capture(layout, "pa_smoke", "base")
    assert seen == [shards.NLA_PINS] and not layout.acts("pa_smoke", "base").exists()


def test_the_pins_are_adams_and_the_revisions_are_fixed():
    import nla_read
    import olens_read

    assert nla_read.PINS == {"torch": "2.14.1", "transformers": "5.5.4", "peft": "0.19.1",
                             "flash-linear-attention": "0.5.2"}
    assert olens_read.PINS == {"torch": "2.9.1", "transformers": "5.11.0", "peft": "0.19.1",
                               "flash-linear-attention": "0.5.1"}
    for revision in (capture.SUBJECT_REVISION, nla_read.NLA_REVISION, nla_read.AV_BASE_REVISION,
                     olens_read.LENS_REV, nla_read.EASYNLA_COMMIT):
        assert len(revision) == 40 and set(revision) <= set("0123456789abcdef")


def test_a_snapshot_that_is_not_the_pinned_revision_stops(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    other = tmp_path / "snapshots" / ("0" * 40)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision, **kw: str(other))
    with pytest.raises(SystemExit, match="is not the pinned revision"):
        capture.pinned_snapshot("Qwen/Qwen3.8-27B", capture.SUBJECT_REVISION)
    pinned, calls = tmp_path / "snapshots" / capture.SUBJECT_REVISION, []

    def download(repo, revision, **kw):
        calls.append((revision, kw))
        return str(pinned) + "/"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert capture.pinned_snapshot("Qwen/Qwen3.8-27B", capture.SUBJECT_REVISION) == str(pinned) + "/"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    capture.pinned_snapshot("Qwen/Qwen3.8-27B", capture.SUBJECT_REVISION, allow_patterns=["a/*"])
    assert calls == [(capture.SUBJECT_REVISION, dict(local_files_only=True)),
                     (capture.SUBJECT_REVISION, dict(local_files_only=False, allow_patterns=["a/*"]))]


def item(key="k", n=10, positions=(0, 3, 9), n_prompt=4, policy="p1"):
    return dict(key=key, policy=policy, ids=list(range(n)), positions=list(positions), n_prompt=n_prompt, template=[3])


def test_check_items():
    capture.check_items([item("a"), item("b")], "p1")
    for bad in ([], [item("a"), item("a")], [item(positions=())], [item(positions=(3, 0))], [item(positions=(3, 3))],
                [item(positions=(-1, 3))], [item(positions=(3, 10))], [item(positions=(1.0,))], [item(n_prompt=0)],
                [item(n_prompt=11)]):
        with pytest.raises(ValueError):
            capture.check_items(bad, "p1")
