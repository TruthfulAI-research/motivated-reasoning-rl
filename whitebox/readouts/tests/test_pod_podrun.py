"""podrun.py, the driver on the host: arguments, the pod's state file, the job wrapper, and that `down` terminates
the state file's pod and no other. podctl.py is a stand-in script, and ssh and rsync are replaced: nothing reaches
RunPod."""

import json
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import podrun  # noqa: E402

FAKE_PODCTL = textwrap.dedent('''
    import json, os, sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    with open(here / "calls.jsonl", "a") as f:
        f.write(json.dumps(sys.argv[1:]) + "\\n")
    cmd = sys.argv[1]
    listed = here / "listed"
    if cmd == "create":
        if os.environ.get("FAKE_CREATE_FAILS"):
            sys.exit("BUDGET-STOP: over the ceiling")
        name = sys.argv[sys.argv.index("--name") + 1]
        pod = "pod" + str(sum(len(name) for name in [name]))
        listed.write_text((listed.read_text() if listed.exists() else "") + pod + "\\n")
        print("some notice")
        print(json.dumps({"id": pod, "name": name, "costPerHr": 18.4}))
    elif cmd == "wait-ssh":
        print("10.0.0.5 2222")
    elif cmd == "status":
        mode = (here / "status").read_text() if (here / "status").exists() else "RUNNING"
        if mode == "404":
            sys.exit("GET /pods/" + sys.argv[2] + " -> HTTP 404: pod not found")
        if mode == "down":
            sys.exit("GET /pods/" + sys.argv[2] + " -> HTTP 503: try later")
        print(json.dumps({"id": sys.argv[2], "desiredStatus": mode}))
    elif cmd == "terminate":
        if not os.environ.get("FAKE_STAYS_LISTED"):
            listed.write_text("".join(l + "\\n" for l in listed.read_text().split() if l != sys.argv[2]))
        print("terminated", sys.argv[2])
    elif cmd == "list":
        if os.environ.get("FAKE_LIST_FAILS"):
            sys.exit("GET /pods -> HTTP 503: try later")
        for pod in (listed.read_text().split() if listed.exists() else []):
            print(pod + "  'johannes-readouts'  RUNNING  $18.4/h  ssh=None  [MINE]")
        print("otherpod  'alice-x'  RUNNING  $4.6/h  ssh=None  [other]")
''')
POD = "pod17"  # the stand-in's id for the default pod name, johannes-readouts
UP = ["up", "--gpus", "4", "--assume-cost", "18.4", "--kill-after", "6"]


class RunDir(type(Path())):
    """A run folder that also carries what the stand-ins recorded and what the pod answers."""


@pytest.fixture
def run(tmp_path, monkeypatch):
    """A run folder whose PODCTL names a stand-in checkout; ssh and rsync are recorded instead of run. The pod's
    answers to ssh commands are in run.pod: the first key that is part of the command gives the output."""
    ops = tmp_path / "checkout" / "pod" / "ops"
    ops.mkdir(parents=True)
    (ops / "podctl.py").write_text(FAKE_PODCTL)
    folder = RunDir(tmp_path / "run")
    folder.mkdir()
    (folder / "PODCTL").write_text(str(tmp_path / "checkout") + "\n")
    (folder / "RUN_LOG.md").write_text("The run's current state is in STATE.md.\n")
    folder.calls, folder.ops = [], ops
    folder.pod = {"kill_timer.deadline": "1763200000\n", "driver_version": "580.95.05\n580.95.05\n",
                  "memory.total": "NVIDIA H200, 143771 MiB\n"}

    def fake_ssh(a, st, cmd, check=True, capture=False):
        folder.calls.append(("ssh", cmd))
        answer = next((v for k, v in folder.pod.items() if k in cmd), "")
        if isinstance(answer, int):
            return subprocess.CompletedProcess([], answer, stdout="", stderr="ssh: connect timed out")
        return subprocess.CompletedProcess([], 0, stdout=answer, stderr="")

    monkeypatch.setattr(podrun, "ssh", fake_ssh)
    monkeypatch.setattr(podrun, "rsync",
                        lambda a, st, src, dst, extra=(): folder.calls.append(("rsync", src, dst, list(extra))))
    monkeypatch.setenv("POD_SSH_KEY", str(tmp_path / "no-key"))
    folder.podctl_calls = lambda: [json.loads(line) for line in (ops / "calls.jsonl").read_text().splitlines()]
    return folder


def cli(run, *argv):
    podrun.main(["--run", str(run), *argv])


def log_of(run) -> str:
    return (run / "RUN_LOG.md").read_text()


def test_pod_name_must_start_with_the_prefix(run):
    for name in ("readouts", "alice-readouts", "johannes-", "johannes-a b"):
        with pytest.raises(SystemExit):
            podrun.parse(["--run", str(run), "--name", name, "status"])
    assert podrun.parse(["--run", str(run), "status"]).name == "johannes-readouts"
    assert podrun.parse(["--run", str(run), "--name", "johannes-canada", "status"]).name == "johannes-canada"


def test_up_needs_the_gpu_count_the_cost_and_the_kill_timer(run):
    for missing in ("--gpus", "--assume-cost", "--kill-after"):
        argv = ["--run", str(run), *UP]
        del argv[argv.index(missing):argv.index(missing) + 2]
        with pytest.raises(SystemExit):
            podrun.parse(argv)
    a = podrun.parse(["--run", str(run), *UP])
    assert (a.gpu, a.gpus, a.kill_after, a.hf_home) == ("NVIDIA H200", 4, 6, "/root/hf")


def test_up_writes_the_state_and_the_run_log_and_down_terminates_only_that_pod(run):
    cli(run, *UP, "--gpu", "NVIDIA H200|NVIDIA B200")
    st = json.loads((run / "state" / "johannes-readouts.json").read_text())
    assert (st["id"], st["ip"], st["port"], st["gpus"], st["hf_home"]) == (POD, "10.0.0.5", 2222, 4, "/root/hf")
    create = run.podctl_calls()[0]
    assert create[0] == "create" and create[create.index("--name") + 1] == "johannes-readouts"
    assert create[create.index("--prefix") + 1] == "johannes-" and create[create.index("--gpu-count") + 1] == "4"
    assert create[create.index("--gpu") + 1] == "NVIDIA H200|NVIDIA B200"
    assert create[create.index("--kill-after") + 1] == "6.0" and create[create.index("--assume-cost") + 1] == "18.4"
    assert f"pod created: id {POD}, name johannes-readouts" in log_of(run) and "kill-timer deadline" in log_of(run)
    assert "NVIDIA driver 580.95.05 (needs 580 or newer)" in log_of(run)
    assert "WARNING" not in log_of(run) and "STOP" not in log_of(run)

    with pytest.raises(SystemExit, match="already has a pod"):
        cli(run, *UP)

    cli(run, "down")
    terminate = [c for c in run.podctl_calls() if c[0] == "terminate"]
    assert terminate == [["terminate", POD, "--prefix", "johannes-"]]
    assert (run / "state" / "johannes-readouts.released").exists()
    assert sum(c[0] == "rsync" for c in run.calls) == 3  # the last fetch: out, logs, markers
    assert f"pod {POD} (johannes-readouts) terminated" in log_of(run) and "no longer in RunPod's list" in log_of(run)
    with pytest.raises(SystemExit, match="released already"):
        cli(run, "down")
    assert len([c for c in run.podctl_calls() if c[0] == "terminate"]) == 1


def test_up_without_a_kill_timer_stops_unless_the_image_is_said_to_have_none(run):
    """A pod without a deadline bills until someone runs `down`: `up` stops, and the pod can be released."""
    run.pod["kill_timer.deadline"] = ""
    with pytest.raises(SystemExit):
        cli(run, *UP)
    assert f"STOP: pod {POD} has no kill-timer deadline" in log_of(run)
    assert "NVIDIA driver" not in log_of(run).split("STOP: pod")[1]  # nothing after the stop
    cli(run, "down", "--skip-fetch")
    assert [c for c in run.podctl_calls() if c[0] == "terminate"] == [["terminate", POD, "--prefix", "johannes-"]]


def test_up_without_a_kill_timer_goes_on_with_the_flag(run):
    run.pod["kill_timer.deadline"] = ""
    cli(run, *UP, "--no-kill-timer")
    assert f"WARNING: pod {POD} has no kill-timer deadline" in log_of(run) and "STOP" not in log_of(run)
    assert f"pod {POD} NVIDIA driver" in log_of(run)


@pytest.mark.parametrize("answer, at_most, message", [
    ("deadline=2000\nnow=1000\nprocess=410\n", None, None),
    ("deadline=2000\nnow=1000\nprocess=410\n", 0.5, None),
    ("deadline=\nnow=1000\nprocess=410\n", None, "no deadline"),
    ("", None, "no deadline"),
    ("deadline=900\nnow=1000\nprocess=410\n", None, "not in the future"),
    ("deadline=9000\nnow=1000\nprocess=410\n", 2.0, "more than the 2.0 h"),
    ("deadline=2000\nnow=1000\nprocess=\n", None, "no process"),
])
def test_the_kill_timer_holds_only_with_a_future_deadline_and_its_process(run, answer, at_most, message):
    problem, seen = podrun.timer_problem(answer, at_most)
    assert (problem is None) if message is None else (message in problem)
    cli(run, *UP)
    run.pod = {"ill_timer.sh fire": answer, **run.pod}  # first: only the timer command's script has this text
    args = ["timer"] + (["--at-most", str(at_most)] if at_most is not None else [])
    if message is None:
        cli(run, *args)
        assert f"pod {POD} kill timer holds: deadline 2000" in log_of(run)
    else:
        with pytest.raises(SystemExit):
            cli(run, *args)
        assert f"STOP: pod {POD} kill timer does not hold" in log_of(run) and message in log_of(run)
    assert not [c for c in run.podctl_calls() if c[0] == "terminate"]  # the check itself releases nothing


@pytest.mark.parametrize("drivers, message", [
    ("570.86.15\n570.86.15\n", "the NVIDIA driver is 570.86.15"),
    ("580.65.06\n550.54.14\n", "the NVIDIA driver is 550.54.14"),
    ("", "nvidia-smi reported no driver version"),
])
def test_up_stops_on_a_driver_the_nla_environment_cannot_use(run, drivers, message):
    """torch 2.14.1 from PyPI is built for CUDA 13.0, which needs driver 580 or newer; found before any install."""
    run.pod["driver_version"] = drivers
    with pytest.raises(SystemExit):
        cli(run, *UP)
    assert f"STOP: pod {POD} cannot run the readouts: {message}" in log_of(run)
    assert "`down --skip-fetch` releases it" in log_of(run)
    assert (run / "state" / "johannes-readouts.json").exists()  # the pod is in the state file, so it can be released
    cli(run, "down", "--skip-fetch")
    assert [c for c in run.podctl_calls() if c[0] == "terminate"] == [["terminate", POD, "--prefix", "johannes-"]]


def test_driver_problem():
    assert podrun.driver_problem(["580.65.06"]) is None and podrun.driver_problem(["590.44.01", "580.1"]) is None
    assert "579.9" in podrun.driver_problem(["579.9"]) and "unknown" in podrun.driver_problem(["unknown"])
    # an environment that was run with a newer driver asks for that one (up --min-driver)
    assert podrun.driver_problem(["595.112.07"], 595) is None
    assert "this run asks for driver 595 or newer" in podrun.driver_problem(["580.65.06", "595.1"], 595)


def test_a_failed_create_leaves_no_state(run, monkeypatch):
    monkeypatch.setenv("FAKE_CREATE_FAILS", "1")
    with pytest.raises(SystemExit):
        cli(run, *UP)
    assert not (run / "state" / "johannes-readouts.json").exists()
    assert "podctl create failed" in log_of(run)


def terminates(run) -> int:
    return sum(c[0] == "terminate" for c in run.podctl_calls())


def test_down_reports_a_pod_that_stays_listed_and_can_be_run_again(run, monkeypatch):
    cli(run, *UP)
    monkeypatch.setenv("FAKE_STAYS_LISTED", "1")
    with pytest.raises(SystemExit):
        cli(run, "down", "--skip-fetch")
    assert "still in RunPod's list" in log_of(run) and "may still bill" in log_of(run)
    assert not any(c[0] == "rsync" for c in run.calls)
    released = run / "state" / "johannes-readouts.released"
    assert not released.exists()  # not verified gone: nothing that reads the marker takes the pod as released
    with pytest.raises(SystemExit):  # still listed: again a warning, no second terminate
        cli(run, "down")
    assert terminates(run) == 1 and not released.exists()
    (run.ops / "listed").write_text("")  # RunPod's list no longer holds it
    cli(run, "down")  # without --skip-fetch: still no fetch, the pod was told to stop
    assert terminates(run) == 1 and released.exists() and not any(c[0] == "rsync" for c in run.calls)
    assert log_of(run).count("terminated (podctl terminate)") == 1 and "no longer in RunPod's list" in log_of(run)
    with pytest.raises(SystemExit, match="released already"):
        cli(run, "down")


def test_down_does_not_take_a_failed_list_for_a_released_pod(run, monkeypatch):
    cli(run, *UP)
    monkeypatch.setenv("FAKE_LIST_FAILS", "1")
    with pytest.raises(SystemExit):
        cli(run, "down", "--skip-fetch")
    released = run / "state" / "johannes-readouts.released"
    assert terminates(run) == 1 and not released.exists()
    assert "WARNING: RunPod's list could not be read after the terminate" in log_of(run) and "HTTP 503" in log_of(run)
    assert "no longer in RunPod's list" not in log_of(run)
    monkeypatch.delenv("FAKE_LIST_FAILS")
    cli(run, "down", "--skip-fetch")
    assert terminates(run) == 1 and released.exists() and "no longer in RunPod's list" in log_of(run)


def test_keep_confirms_a_release_that_down_could_not_verify(run, monkeypatch):
    cli(run, *UP)
    monkeypatch.setenv("FAKE_LIST_FAILS", "1")
    with pytest.raises(SystemExit):
        cli(run, "down", "--skip-fetch")
    (run.ops / "status").write_text("404")
    monkeypatch.setattr(time, "sleep", lambda s: pytest.fail("keep went on"))
    cli(run, "keep")
    assert (run / "state" / "johannes-readouts.released").read_text().endswith("HTTP 404)")
    assert "`down` sent its terminate" in log_of(run) and "this confirms the release" in log_of(run)
    assert "It was not terminated by `down`" not in log_of(run)


def test_commands_without_a_pod_or_a_podctl_fail(run):
    for argv in (["down"], ["status"], ["fetch"], ["job", "x", "--", "true"], ["push"], ["wait", "x"], ["keep"],
                 ["put", "--to", "x", str(run)], ["pipe", "/root/x"]):
        with pytest.raises(SystemExit, match="has no pod named"):
            cli(run, *argv)
    (run / "PODCTL").unlink()
    with pytest.raises(SystemExit, match="PODCTL"):
        cli(run, *UP)


SAMPLER = "tinker://run/sampler_weights/final-000500"


def item(policy):
    return dict(key=f"{policy}|x", policy=policy, ids=list(range(8)), positions=[1, 7], n_prompt=4, template=[3])


@pytest.fixture
def inputs(tmp_path):
    """The items of a set with the policies base and p1, their summary, and p1's exported adapter."""
    items = tmp_path / "pa_dense_items.json"
    items.write_text(json.dumps([item("base"), item("p1")]))
    items.with_suffix(".summary.json").write_text(json.dumps(dict(weights={"base": "base", "p1": SAMPLER})))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "export_summary.json").write_text(json.dumps(dict(sampler_path=SAMPLER, batch=500)))
    return items, adapter


def push_set(run, items, *adapters):
    cli(run, "push", "--set", "pa_dense", "--items", str(items), *[x for a in adapters for x in ("--adapter", a)])


def test_push_copies_code_items_and_adapters_and_logs_the_pairing(run, inputs):
    items, adapter = inputs
    cli(run, *UP)
    push_set(run, items, f"p1={adapter}")
    copies = [(c[1], c[2]) for c in run.calls if c[0] == "rsync"]
    assert copies == [(str(Path(podrun.__file__).parent / "pod") + "/", "root@10.0.0.5:/workspace/code/"),
                      (str(items), "root@10.0.0.5:/workspace/in/items/pa_dense_items.json"),
                      (str(adapter) + "/", "root@10.0.0.5:/workspace/in/adapters/p1/")]
    # The push record: removed before the copies, written after the last one, naming what was checked and copied.
    steps = [c for c in run.calls if c[0] == "rsync" or "pushed.json" in c[1]]
    assert [c[0] for c in steps] == ["rsync", "ssh", "rsync", "rsync", "ssh"]
    assert steps[1][1] == "rm -f /workspace/in/items/pa_dense.pushed.json"
    written = steps[4][1]
    assert written.endswith("> /workspace/in/items/pa_dense.pushed.json")
    record = json.loads(written[len("printf %s '"):written.rindex("' >")])
    assert record == dict(set="pa_dense", items_sha256=podrun.file_sha256(items),
                          adapters={"p1": podrun.adapter_fingerprint(adapter)})
    assert "--delete" in steps[3][3] and "--delete" not in steps[2][3]
    assert (f"adapter p1 ({adapter}, exported from {SAMPLER}, the checkpoint that sampled the policy's transcripts; "
            f"sha256 {podrun.adapter_fingerprint(adapter)})") in log_of(run)
    cli(run, "push")  # the code alone
    assert [c[2] for c in run.calls if c[0] == "rsync"][3:] == ["root@10.0.0.5:/workspace/code/"]


def test_a_later_policys_tagged_set_is_pushed_and_merged_under_its_own_name(run, inputs, tmp_path, capsys):
    """items.py --tag names the set <task>_<set>_<tag>; it holds the new policy alone."""
    _, adapter = inputs
    name = "paper_audit_sparse_p3"
    items = tmp_path / f"{name}_items.json"
    items.write_text(json.dumps([item("p3")]))
    items.with_suffix(".summary.json").write_text(json.dumps(dict(weights={"p3": SAMPLER})))
    cli(run, *UP)
    cli(run, "push", "--set", name, "--items", str(items), "--adapter", f"p3={adapter}")
    targets = [c[2] for c in run.calls if c[0] == "rsync"]
    assert targets[1:] == [f"root@10.0.0.5:/workspace/in/items/{name}_items.json",
                           "root@10.0.0.5:/workspace/in/adapters/p3/"]
    with pytest.raises(SystemExit, match=f"no shard files of set {name} "):  # the name passes merge's checks
        cli(run, "merge", "--set", name, "--items", str(items))
    with pytest.raises(SystemExit, match="is named paper_audit_sparse_items.json"):
        cli(run, "merge", "--set", "paper_audit_sparse", "--items", str(items))


def test_a_push_that_is_cut_off_leaves_no_push_record(run, inputs, monkeypatch):
    items, adapter = inputs
    cli(run, *UP)

    def rsync(a, st, src, dst, extra=()):
        if "/in/adapters/" in dst:
            raise subprocess.CalledProcessError(255, "rsync")  # the connection dropped during the adapter's copy

    monkeypatch.setattr(podrun, "rsync", rsync)
    with pytest.raises(subprocess.CalledProcessError):
        push_set(run, items, f"p1={adapter}")
    about_record = [c[1] for c in run.calls if "pushed.json" in c[1]]
    assert about_record == ["rm -f /workspace/in/items/pa_dense.pushed.json"]
    assert "pushed to pod" not in log_of(run)


def refused(run, items, adapters, message):
    before = len(run.calls)
    with pytest.raises(SystemExit, match=message):
        push_set(run, items, *adapters)
    assert not any(c[0] == "rsync" for c in run.calls[before:])


def test_push_stops_unless_each_adapter_sampled_its_policys_transcripts(run, inputs, tmp_path):
    items, adapter = inputs
    summary, export = items.with_suffix(".summary.json"), adapter / "export_summary.json"
    cli(run, *UP)
    ok = [f"p1={adapter}"]
    refused(run, items, [], "policy p1 has no --adapter")
    refused(run, items, ok + [f"base={adapter}"], "--adapter base: .*base is captured without an adapter")
    refused(run, items, ok + [f"p2={adapter}"], "--adapter p2")

    export.write_text(json.dumps(dict(sampler_path="tinker://run/sampler_weights/000440", batch=440)))
    refused(run, items, ok, "policy p1: the adapter .* was exported from .*000440, but .* sampled by .*final-000500")
    export.write_text(json.dumps(dict(batch=500)))
    refused(run, items, ok, "export_summary.json has no sampler_path")
    export.unlink()
    refused(run, items, ok, "need a PEFT adapter folder written by export.py")
    export.write_text(json.dumps(dict(sampler_path=SAMPLER)))

    summary.write_text(json.dumps(dict(weights={"base": "tinker://run/sampler_weights/000000", "p1": SAMPLER})))
    refused(run, items, ok, "policy base: its transcripts were sampled by tinker://run/sampler_weights/000000")
    summary.write_text(json.dumps(dict(weights={"base": "base", "p1": "base"})))
    refused(run, items, ok, "policy p1: its transcripts were sampled by base")
    summary.write_text(json.dumps(dict(weights={"base": "base"})))
    refused(run, items, ok, "names no weights for policy p1")
    summary.write_text(json.dumps(dict(task="pa")))
    refused(run, items, ok, "has no \"weights\"")
    summary.unlink()
    refused(run, items, ok, "summary.json is missing")
    summary.write_text(json.dumps(dict(weights={"base": "base", "p1": SAMPLER})))

    (adapter / "adapter_model.safetensors").unlink()
    refused(run, items, ok, "not a PEFT adapter")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    push_set(run, items, *ok)


def test_push_checks_the_set_name_and_the_items(run, inputs, tmp_path):
    items, adapter = inputs
    cli(run, *UP)
    with pytest.raises(SystemExit, match="need --set"):
        cli(run, "push", "--items", str(items))
    with pytest.raises(SystemExit, match="need --set"):
        cli(run, "push", "--adapter", f"p1={adapter}")
    with pytest.raises(SystemExit, match="<task>_<set>"):
        cli(run, "push", "--set", "dense", "--items", str(items))
    with pytest.raises(SystemExit, match="is named canada_dense_items.json"):
        cli(run, "push", "--set", "canada_dense", "--items", str(items))
    items.write_text(json.dumps([dict(item("base"), positions=[7, 1]), item("p1")]))
    with pytest.raises(ValueError, match="positions"):
        push_set(run, items, f"p1={adapter}")
    assert not any(c[0] == "rsync" for c in run.calls)


def test_put_copies_other_inputs_under_in_and_pipe_writes_standard_input_to_a_file_only_root_reads(run, tmp_path):
    """The inputs of the GLM lens: item and job files go to a folder under in/ with rsync; signed URLs go through
    ssh's standard input to a file made with umask 077, and neither the command nor the log holds them."""
    cli(run, *UP)
    items, jobs = tmp_path / "base.jsonl", tmp_path / "jobs"
    items.write_text("{}\n")
    jobs.mkdir()
    n = len(run.calls)
    cli(run, "put", "--to", "glm_lens", str(items), str(jobs))
    assert run.calls[n:] == [("ssh", "mkdir -p /workspace/in/glm_lens"),
                             ("rsync", str(items), "root@10.0.0.5:/workspace/in/glm_lens/", []),
                             ("rsync", str(jobs), "root@10.0.0.5:/workspace/in/glm_lens/", [])]
    assert f"put on pod {POD} under in/glm_lens: {items}, {jobs}" in log_of(run)
    for argv, message in ((["put", "--to", "../code", str(items)], "a folder under in/"),
                          (["put", "--to", "/root", str(items)], "a folder under in/"),
                          (["put", "--to", "glm_lens", str(tmp_path / "missing")], "no such file or folder"),
                          (["pipe", "adapters/urls.json"], "the full path of a file on the pod"),
                          (["pipe", "/root/adapters/../x"], "the full path of a file on the pod"),
                          (["pipe", "/root/adapters/urls.json; rm -rf /"], "the full path of a file on the pod")):
        with pytest.raises(SystemExit, match=message):
            cli(run, *argv)
    n = len(run.calls)
    cli(run, "pipe", "/root/adapters/urls.json")
    assert run.calls[n:] == [("ssh", "umask 077; mkdir -p /root/adapters && rm -f /root/adapters/urls.json && "
                                     "cat > /root/adapters/urls.json && chmod 600 /root/adapters/urls.json")]
    assert f"piped standard input to /root/adapters/urls.json on pod {POD} (the content is not logged)" in log_of(run)
    # the command itself, run here: a file that was readable by all ends up readable by its owner only
    target = tmp_path / "pod" / "adapters" / "urls.json"
    target.parent.mkdir(parents=True)
    target.write_text("old")
    target.chmod(0o644)
    assert podrun.POD_FILE.fullmatch(str(target))
    subprocess.run(["bash", "-c", podrun.pipe_script(str(target))], input=b'{"p": "new"}', check=True)
    assert target.read_text() == '{"p": "new"}' and target.stat().st_mode & 0o777 == 0o600
    run.pod["cat > /root/adapters/urls.json"] = 255  # ssh fails
    with pytest.raises(SystemExit, match="writing /root/adapters/urls.json on the pod failed"):
        cli(run, "pipe", "/root/adapters/urls.json")


def test_job_passes_the_command_and_logs_it(run):
    cli(run, *UP)
    cli(run, "job", "capture_dense", "--", "/root/venv-nla/bin/python", "code/readout_pod.py", "capture", "--gpus",
        "all")
    script = run.calls[-1][1]
    assert "export HF_HOME=/root/hf; /root/venv-nla/bin/python code/readout_pod.py capture --gpus all" in script
    assert f"pod job capture_dense started on {POD}" in log_of(run)
    for argv in (["job", "bad name", "--", "true"], ["job", "x"]):
        with pytest.raises(SystemExit):
            cli(run, *argv)


def start(script: str) -> int:
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True).returncode


def wait_for(path: Path, seconds: float = 10) -> None:
    deadline = time.time() + seconds
    while not path.exists():
        assert time.time() < deadline, f"{path} did not appear"
        time.sleep(0.05)


def states(tmp_path, *names) -> dict:
    out = subprocess.run(["bash", "-c", podrun.states_script(list(names))], capture_output=True, text=True).stdout
    return dict(line.split() for line in out.splitlines())


def test_the_job_wrapper_writes_log_and_markers_and_refuses_a_second_copy(tmp_path, monkeypatch):
    """The wrapper itself, and the script `wait` reads the jobs' states with, run by a local bash with the pod's root
    moved to a temporary folder."""
    monkeypatch.setattr(podrun, "ROOT", str(tmp_path))
    markers, logs = tmp_path / "markers", tmp_path / "logs"
    assert states(tmp_path, "ok") == {}  # no markers folder yet

    assert start(podrun.job_script("ok", 'echo "home=$HF_HOME"; pwd', "/root/hf models")) == 0
    wait_for(markers / "ok.done")
    assert (logs / "ok.log").read_text() == f"home=/root/hf models\n{tmp_path}\n"
    assert not (markers / "ok.failed").exists()

    assert start(podrun.job_script("bad", "echo before; false", "/root/hf")) == 0
    wait_for(markers / "bad.failed")
    assert (logs / "bad.log").read_text() == "before\n" and not (markers / "bad.done").exists()

    assert start(podrun.job_script("slow", f"while [ ! -e {tmp_path}/go ]; do sleep 0.05; done", "/root/hf")) == 0
    wait_for(markers / "slow.pid")
    assert states(tmp_path, "ok", "bad", "slow", "never") == dict(ok="done", bad="failed", slow="running",
                                                                  never="unknown")
    assert start(podrun.job_script("slow", "echo second", "/root/hf")) == 3  # still running: refused
    (tmp_path / "go").touch()
    wait_for(markers / "slow.done")
    assert "second" not in (logs / "slow.log").read_text()

    # A job started again: its old marker is gone when the start returns, so a `wait` right after does not see it.
    (tmp_path / "go").unlink()
    assert start(podrun.job_script("bad", f"while [ ! -e {tmp_path}/go ]; do sleep 0.05; done; echo again",
                                   "/root/hf")) == 0
    assert not (markers / "bad.failed").exists() and states(tmp_path, "bad")["bad"] in ("unknown", "running")
    (tmp_path / "go").touch()
    wait_for(markers / "bad.done")
    assert not (markers / "bad.failed").exists() and (logs / "bad.log").read_text() == "before\nagain\n"


def wait_cli(run, *names, answers, monkeypatch):
    """`wait` with the pod's answers to its state question, one per look; returns its exit status."""
    answers = iter(answers)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    real = podrun.ssh

    def ssh(a, st, cmd, check=True, capture=False):
        if "markers" in cmd and "for n in" in cmd:
            answer = next(answers)
            code, out = (answer, "") if isinstance(answer, int) else (0, answer)
            return subprocess.CompletedProcess([], code, stdout=out, stderr="timed out")
        return real(a, st, cmd, check, capture)

    monkeypatch.setattr(podrun, "ssh", ssh)
    try:
        cli(run, "wait", *names)
    except SystemExit as e:
        return e.code
    return 0


def test_wait(run, monkeypatch, capsys):
    cli(run, *UP)
    two = ("setup_nla", "setup_olens")
    assert wait_cli(run, *two, monkeypatch=monkeypatch, answers=[
        "setup_nla running\nsetup_olens unknown\n",   # just started: its pid file is not there yet
        "setup_nla running\nsetup_olens running\n", 255, 255, "setup_nla done\nsetup_olens running\n",
        "setup_nla done\nsetup_olens done\n"]) == 0
    assert "done: setup_nla, setup_olens" in capsys.readouterr().out

    run.pod["tail -n 20"] = "Traceback ...\nRuntimeError: CUDA out of memory\n"
    assert wait_cli(run, *two, monkeypatch=monkeypatch,
                    answers=["setup_nla running\nsetup_olens failed\n"]) == 1
    assert "job setup_olens failed" in capsys.readouterr().out
    assert wait_cli(run, "typo", monkeypatch=monkeypatch, answers=["typo unknown\n"] * 2) == 1
    assert "no such job on the pod: ['typo']" in capsys.readouterr().err
    assert wait_cli(run, "x", monkeypatch=monkeypatch, answers=[255] * 5) == 3
    assert wait_cli(run, "x", monkeypatch=monkeypatch, answers=["", ""]) == 1  # no markers folder: nothing started

    clock = iter([0.0] + [1e9] * 9)  # the time limit has passed at the first look
    monkeypatch.setattr(time, "time", lambda: next(clock))
    assert wait_cli(run, "x", monkeypatch=monkeypatch, answers=["x running\n"]) == 2


def test_fetch_goes_to_a_folder_per_pod(run):
    """Two pods of one run, the second after the first died: neither fetch can write over the other's files."""
    cli(run, *UP)
    cli(run, "--name", "johannes-readouts-2", *UP)
    cli(run, "fetch")
    cli(run, "--name", "johannes-readouts-2", "fetch")
    targets = [c[2] for c in run.calls if c[0] == "rsync"]
    first, second = run / "results" / "pod" / "johannes-readouts", run / "results" / "pod" / "johannes-readouts-2"
    assert targets == [f"{first}/out/", f"{first}/logs/", f"{first}/markers/",
                       f"{second}/out/", f"{second}/logs/", f"{second}/markers/"]
    assert {p.name for p in (run / "state").glob("*.json")} == {"johannes-readouts.json", "johannes-readouts-2.json"}


def test_push_restores_an_earlier_pods_outputs_without_replacing_files(run):
    cli(run, *UP)
    old = run / "results" / "pod" / "johannes-readouts" / "out"
    (old / "reads" / "pa_dense").mkdir(parents=True)
    cli(run, "--name", "johannes-readouts-2", *UP)
    before = len(run.calls)
    cli(run, "--name", "johannes-readouts-2", "push", "--restore-from", "johannes-readouts")
    copies = [c for c in run.calls[before:] if c[0] == "rsync"]
    assert (copies[-1][1], copies[-1][2]) == (f"{old}/", "root@10.0.0.5:/workspace/out/")
    assert "--ignore-existing" in copies[-1][3]
    assert f"the outputs fetched from pod johannes-readouts ({old})" in log_of(run)
    for name in ("johannes-readouts-2", "johannes-never"):  # itself, or a pod nothing was fetched from
        with pytest.raises(SystemExit, match="need another pod's fetched outputs"):
            cli(run, "--name", "johannes-readouts-2", "push", "--restore-from", name)


def test_restore_never_replaces_a_longer_shard_file(tmp_path):
    """The real rsync call of `push --restore-from`, between two local folders: a file the new pod has stays."""
    if shutil.which("rsync") is None:
        pytest.skip("no rsync")
    old, new = tmp_path / "fetched" / "out", tmp_path / "pod" / "out"
    for folder, shard in ((old, "row 1\nrow 2\n"), (new, "row 1\nrow 2\nrow 3\n")):
        (folder / "reads" / "pa_dense").mkdir(parents=True)
        (folder / "reads" / "pa_dense" / "shard_0.jsonl").write_text(shard)
    (old / "reads" / "pa_dense" / "shard_1.jsonl").write_text("row 9\n")
    (old / "setup").mkdir()
    (old / "setup" / "nla.json").write_text("{}")
    subprocess.run(["rsync", "-rltz", "--ignore-existing", "--exclude", "/setup", "--exclude", "/selftest",
                    f"{old}/", f"{new}/"], check=True)
    assert (new / "reads" / "pa_dense" / "shard_0.jsonl").read_text() == "row 1\nrow 2\nrow 3\n"
    assert (new / "reads" / "pa_dense" / "shard_1.jsonl").read_text() == "row 9\n" and not (new / "setup").exists()


def sha256sum_lines(out: Path, *relative) -> str:
    """What the pod's sha256sum prints for these files of its out/ folder, when they equal the local ones."""
    import hashlib
    return "".join(f"{hashlib.sha256((out / r).read_bytes()).hexdigest()}  {r}\n" for r in relative)


def capture_pair(out: Path, name: str, tensors: bytes, **record) -> None:
    """An activations file and the capture record written with it."""
    import hashlib
    (out / "acts").mkdir(parents=True, exist_ok=True)
    (out / "acts" / f"{name}.pt").write_bytes(tensors)
    (out / "acts" / f"{name}.capture.json").write_text(json.dumps(dict(
        acts_sha256=hashlib.sha256(tensors).hexdigest(), acts_bytes=len(tensors), **record)))


def test_fetch_sets_aside_a_set_that_was_made_again_on_the_pod(run):
    """The set's outputs were removed on the pod and it was read again under another row manifest: what was fetched
    of it before must not stay among the new files. It is moved, not deleted; other sets stay."""
    cli(run, *UP)
    out = run / "results" / "pod" / "johannes-readouts" / "out"
    for part in ("rows", "reads/pa_dense", "olens_reads/pa_dense", "reads/pa_sparse"):
        (out / part).mkdir(parents=True)
    (out / "rows" / "pa_dense.json").write_text('{"n_shards": 16}')
    (out / "rows" / "pa_sparse.json").write_text('{"n_shards": 24}')
    (out / "reads" / "pa_dense" / "shard_9.jsonl").write_text("old\n")
    (out / "reads" / "pa_sparse" / "shard_0.jsonl").write_text("kept\n")
    capture_pair(out, "pa_dense__base", b"dense tensors")
    capture_pair(out, "pa_sparse__base", b"sparse tensors")
    marks = ("rows/pa_dense.json", "rows/pa_sparse.json", "acts/pa_dense__base.capture.json",
             "acts/pa_sparse__base.capture.json")

    run.pod["sha256sum"] = sha256sum_lines(out, *marks)
    cli(run, "fetch")  # the pod has the same manifests and capture records: nothing moves
    assert (out / "reads" / "pa_dense" / "shard_9.jsonl").exists() and "made again" not in log_of(run)

    run.pod["sha256sum"] = f"{'0' * 64}  rows/pa_dense.json\n" + sha256sum_lines(out, *marks[1:])
    cli(run, "fetch")
    (aside,) = (out.parent / "superseded").iterdir()
    assert (aside / "reads" / "pa_dense" / "shard_9.jsonl").read_text() == "old\n"
    assert (aside / "rows" / "pa_dense.json").exists() and (aside / "olens_reads" / "pa_dense").is_dir()
    assert (aside / "acts" / "pa_dense__base.pt").read_bytes() == b"dense tensors"
    assert (aside / "acts" / "pa_dense__base.capture.json").exists()
    assert not list(out.glob("*/pa_dense*"))
    assert (out / "reads" / "pa_sparse" / "shard_0.jsonl").read_text() == "kept\n"
    assert (out / "acts" / "pa_sparse__base.pt").exists() and (out / "acts" / "pa_sparse__base.capture.json").exists()
    assert "set pa_dense was made again on the pod (rows/pa_dense.json differ" in log_of(run)

    run.pod["sha256sum"] = 255  # the pod does not answer: nothing is moved, the fetch fails
    with pytest.raises(subprocess.CalledProcessError):
        cli(run, "fetch")
    assert (out / "reads" / "pa_sparse" / "shard_0.jsonl").exists()


def test_an_interrupted_fetch_cannot_leave_a_new_capture_record_beside_old_activations(run, monkeypatch):
    """A set was captured again on the pod (other positions) after an earlier fetch. The next fetch copies the small
    new capture record and is cut off before the activations file. The old activations must not be left beside the
    new record, and a later restore onto a new pod must not pass such a pair on."""
    cli(run, *UP)
    out = run / "results" / "pod" / "johannes-readouts" / "out"
    capture_pair(out, "pa_dense__base", b"OLD tensors", inputs=dict(positions_sha256="old"))
    capture_pair(out, "pa_dense__p1", b"OLD tensors of p1", inputs=dict(positions_sha256="old"))
    (out / "rows").mkdir()
    (out / "rows" / "pa_dense.json").write_text('{"captures": "old"}')
    new_record = json.dumps(dict(inputs=dict(positions_sha256="new"), acts_sha256="of the new tensors", acts_bytes=11))

    def cut_off_rsync(a, st, src, dst, extra=()):
        """Copies the first file of out/ in rsync's order, the new capture record, then dies."""
        if src.endswith("/out/") and dst.endswith("/out/"):
            (out / "acts").mkdir(parents=True, exist_ok=True)
            (out / "acts" / "pa_dense__base.capture.json").write_text(new_record)
            raise subprocess.CalledProcessError(20, "rsync")

    # On the pod: base was captured again, p1's capture and the row manifest are gone.
    run.pod["sha256sum"] = f"{'1' * 64}  acts/pa_dense__base.capture.json\n"
    monkeypatch.setattr(podrun, "rsync", cut_off_rsync)
    with pytest.raises(subprocess.CalledProcessError):
        cli(run, "fetch")
    fetched_record = json.loads((out / "acts" / "pa_dense__base.capture.json").read_text())
    assert fetched_record["acts_sha256"] == "of the new tensors"
    assert not list(out.glob("acts/*.pt")) and not (out / "rows" / "pa_dense.json").exists()
    (aside,) = (out.parent / "superseded").iterdir()
    assert (aside / "acts" / "pa_dense__base.pt").read_bytes() == b"OLD tensors"
    assert json.loads((aside / "acts" / "pa_dense__base.capture.json").read_text())["inputs"] == dict(
        positions_sha256="old")
    assert (aside / "acts" / "pa_dense__p1.pt").exists() and (aside / "rows" / "pa_dense.json").exists()

    # The pod died. A record without its activations file may go to the new pod: capture makes both again there.
    copies = []
    monkeypatch.setattr(podrun, "rsync", lambda a, st, src, dst, extra=(): copies.append((src, dst)))
    cli(run, "--name", "johannes-readouts-2", *UP)
    cli(run, "--name", "johannes-readouts-2", "push", "--restore-from", "johannes-readouts")
    assert (f"{out}/", "root@10.0.0.5:/workspace/out/") in copies

    # The pair this fetch could leave before (the new record beside the OLD file) is not restored.
    (out / "acts" / "pa_dense__base.pt").write_bytes(b"OLD tensors")
    del copies[:]
    with pytest.raises(SystemExit, match="pa_dense__base.pt and pa_dense__base.capture.json do not belong together"):
        cli(run, "--name", "johannes-readouts-2", "push", "--restore-from", "johannes-readouts")
    assert copies == []


def test_keep_ends_when_the_pod_is_gone(run, monkeypatch):
    cli(run, *UP)
    looks = []

    def sleep(seconds):
        looks.append(seconds)
        if len(looks) == 1:
            (run.ops / "status").write_text("down")   # RunPod's API does not answer: not "gone"
        elif len(looks) == 2:
            (run.ops / "status").write_text("404")    # the kill timer fired

    monkeypatch.setattr(time, "sleep", sleep)
    cli(run, "keep", "--pod", POD)
    assert looks == [podrun.KEEP_SECONDS] * 2
    assert sum(c[0] == "rsync" for c in run.calls) == 6  # two fetches, none after the pod was gone
    released = (run / "state" / "johannes-readouts.released").read_text()
    assert "gone: RunPod no longer has a pod with this id" in released
    assert f"pod {POD} (johannes-readouts) is gone" in log_of(run)
    assert "--restore-from johannes-readouts" in log_of(run)
    with pytest.raises(SystemExit, match="released already"):
        cli(run, "down")
    assert not [c for c in run.podctl_calls() if c[0] == "terminate"]

    with pytest.raises(SystemExit, match="is not this run's pod"):
        cli(run, "keep", "--pod", "otherpod")


def test_keep_ends_when_runpod_lists_the_pod_as_terminated(run, monkeypatch):
    cli(run, *UP)
    (run.ops / "status").write_text("TERMINATED")
    monkeypatch.setattr(time, "sleep", lambda s: pytest.fail("keep went on"))
    cli(run, "keep")
    assert "gone: RunPod lists it as TERMINATED" in (run / "state" / "johannes-readouts.released").read_text()
