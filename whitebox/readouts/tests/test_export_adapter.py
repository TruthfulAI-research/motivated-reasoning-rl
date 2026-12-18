"""The adapter export without Tinker: the q/k/v fusion, the check against the base model, which checkpoint is
taken, the order of the steps with the download and the cookbook's converter replaced, and the conversion itself
with the installed cookbook's converter on a small made-up model."""

import json
import re
import shutil
import traceback

import pytest
import torch
from safetensors.torch import load_file, save_file

from readouts import export, items
from readouts.tests.items_fakes import canada_eval, make_tools, paper_audit_eval

R, ALPHA, D = 2, 4, 6
LAYER = "model.language_model.layers.{}.{}"
OUT = {"linear_attn.in_proj_q": 4, "linear_attn.in_proj_k": 4, "linear_attn.in_proj_v": 8, "linear_attn.in_proj_z": 5,
       "mlp.up_proj": 7}
BASE = {LAYER.format(i, m) + ".weight": shape for i in range(2) for m, shape in (
    ("linear_attn.in_proj_qkv", (16, D)), ("linear_attn.in_proj_z", (5, D)), ("mlp.up_proj", (7, D)))}


def split_adapter(folder, seed=0):
    """A PEFT adapter as the cookbook writes it for a model with linear attention: q, k and v apart."""
    g = torch.Generator().manual_seed(seed)
    w = {}
    for i in range(2):
        for module, out in OUT.items():
            name = export.PEFT_PREFIX + LAYER.format(i, module)
            w[f"{name}.lora_A.weight"] = torch.randn(R, D, generator=g)
            w[f"{name}.lora_B.weight"] = torch.randn(out, R, generator=g)
    folder.mkdir(parents=True)
    save_file(w, str(folder / "adapter_model.safetensors"), metadata={"format": "pt"})
    (folder / "adapter_config.json").write_text(json.dumps(dict(
        r=R, lora_alpha=ALPHA, target_modules=sorted({m.split(".")[-1] for m in OUT}), peft_type="LORA")))
    return w


def delta(w, name):
    return w[f"{name}.lora_B.weight"].double() @ w[f"{name}.lora_A.weight"].double()


def test_the_fused_lora_is_the_same_update_as_the_three_split_ones(tmp_path):
    split = split_adapter(tmp_path / "a")
    assert export.fuse_split_qkv(tmp_path / "a") == 2
    fused = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    assert not [k for k in fused if ".in_proj_q." in k or ".in_proj_k." in k or ".in_proj_v." in k]
    for i in range(2):
        pre = export.PEFT_PREFIX + LAYER.format(i, "linear_attn")
        want = torch.cat([delta(split, f"{pre}.in_proj_{c}") for c in "qkv"], 0)  # rows Q, K, V
        assert torch.allclose(delta(fused, f"{pre}.in_proj_qkv"), want, rtol=0, atol=1e-12) and want.shape == (16, D)
        for c, rows in zip("qkv", (slice(0, 4), slice(4, 8), slice(8, 16))):  # the weights themselves are not changed
            block = fused[f"{pre}.in_proj_qkv.lora_B.weight"][rows]
            assert torch.equal(block[:, R * "qkv".index(c):][:, :R], split[f"{pre}.in_proj_{c}.lora_B.weight"])
            assert torch.count_nonzero(block) == torch.count_nonzero(split[f"{pre}.in_proj_{c}.lora_B.weight"])
        assert torch.equal(fused[f"{pre}.in_proj_qkv.lora_A.weight"],
                           torch.cat([split[f"{pre}.in_proj_{c}.lora_A.weight"] for c in "qkv"]))
        for other in ("linear_attn.in_proj_z", "mlp.up_proj"):
            name = export.PEFT_PREFIX + LAYER.format(i, other)
            assert torch.equal(delta(fused, name), delta(split, name))
    cfg = json.loads((tmp_path / "a" / "adapter_config.json").read_text())
    assert cfg["target_modules"] == ["in_proj_qkv", "in_proj_z", "up_proj"]
    assert cfg["rank_pattern"] == {"in_proj_qkv": 3 * R} and cfg["alpha_pattern"] == {"in_proj_qkv": 3 * ALPHA}
    assert cfg["alpha_pattern"]["in_proj_qkv"] / cfg["rank_pattern"]["in_proj_qkv"] == ALPHA / R  # the same scale
    assert export.fuse_split_qkv(tmp_path / "a") == 0  # nothing left to fuse


def test_a_fusion_that_changes_the_update_is_refused(tmp_path, monkeypatch):
    split_adapter(tmp_path / "a")
    block_diag = torch.block_diag
    monkeypatch.setattr(torch, "block_diag", lambda q, k, v: block_diag(k, q, v))  # the blocks in a wrong order
    with pytest.raises(AssertionError, match="fused delta-W differs"):
        export.fuse_split_qkv(tmp_path / "a")


def test_an_adapter_with_split_qkv_does_not_pass_the_check_against_the_base_model(tmp_path):
    split_adapter(tmp_path / "a")
    with pytest.raises(SystemExit, match="in_proj_k: the base model has no such weight"):
        export.check_against_base(tmp_path / "a", BASE)
    export.fuse_split_qkv(tmp_path / "a")
    assert export.check_against_base(tmp_path / "a", BASE) == {"in_proj_qkv": 2, "in_proj_z": 2, "up_proj": 2}


def test_the_check_finds_wrong_shapes_ranks_and_targets(tmp_path):
    split_adapter(tmp_path / "a")
    export.fuse_split_qkv(tmp_path / "a")
    cfg_path = tmp_path / "a" / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    with pytest.raises(SystemExit, match="do not fit the base weight"):
        export.check_against_base(tmp_path / "a", {**BASE, LAYER.format(0, "mlp.up_proj") + ".weight": (7, D + 1)})
    cfg_path.write_text(json.dumps({**cfg, "rank_pattern": {}}))  # PEFT would build in_proj_qkv at rank r
    with pytest.raises(SystemExit, match="in_proj_qkv: A"):
        export.check_against_base(tmp_path / "a", BASE)
    cfg_path.write_text(json.dumps({**cfg, "target_modules": ["in_proj_qkv", "in_proj_z"]}))
    with pytest.raises(SystemExit, match="up_proj is not in the adapter's target_modules"):
        export.check_against_base(tmp_path / "a", BASE)


def test_which_checkpoint_of_a_run_is_exported(tmp_path):
    rows = [dict(name="r-000000", batch=0, state_path="tinker://x/weights/0", sampler_path="tinker://x/sampler/0"),
            dict(name="r-rolling-000002", batch=2, state_path="tinker://x/weights/2", rolling=True),
            dict(name="r-final-000004", batch=4, state_path="tinker://x/weights/4", sampler_path="tinker://x/sampler/4")]
    (tmp_path / "checkpoints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert export.checkpoint(tmp_path, 4, False) == dict(batch=4, sampler_path="tinker://x/sampler/4",
                                                        state_path="tinker://x/weights/4")
    assert export.checkpoint_with(tmp_path, "tinker://x/sampler/0") == dict(
        batch=0, sampler_path="tinker://x/sampler/0", state_path="tinker://x/weights/0")
    with pytest.raises(SystemExit, match="names 0 saved training states for tinker://x/sampler/7"):
        export.checkpoint_with(tmp_path, "tinker://x/sampler/7")
    with pytest.raises(SystemExit, match="no checkpoint with sampler weights at batch 2"):
        export.checkpoint(tmp_path, 2, False)
    with (tmp_path / "checkpoints.jsonl").open("a") as f:  # the periodic save and the final save of the last batch
        f.write(json.dumps(dict(name="r-000004", batch=4, sampler_path="tinker://x/sampler/000004")) + "\n")
    with pytest.raises(SystemExit, match=r"2 checkpoints at batch 4: \[.*000004.*sampler/4.*--sampler-path"):
        export.checkpoint(tmp_path, 4, False)
    paths = json.dumps(dict(state_path="tinker://x/weights/stop", sampler_path="tinker://x/sampler/stop"))
    for first_line, batch in (("2026-11-12T21:31:39+00:00 at batch 440: stop requested: /runs/a/STOP ()", 440),
                              ("2026-10-22T10:00:00+00:00 step 12: guard", 12)):  # PaperAudit's and Canada's trainer
        (tmp_path / "STOPPED").write_text(f"{first_line}\ncheckpoint: {paths}\n")
        assert export.checkpoint(tmp_path, None, True) == dict(batch=batch, sampler_path="tinker://x/sampler/stop",
                                                              state_path="tinker://x/weights/stop")
    (tmp_path / "STOPPED").write_text(f"{first_line}\ncheckpoint: {json.dumps(dict(sampler_path='tinker://x/s'))}\n")
    with pytest.raises(SystemExit, match="no saved training state"):
        export.checkpoint(tmp_path, None, True)
    for step, stopped in ((None, False), (4, True)):
        with pytest.raises(SystemExit, match="either --step N or --stopped"):
            export.checkpoint(tmp_path, step, stopped)


CKPT = "tinker://x/sampler_weights/{}".format
STATE = "tinker://x/weights/{}".format  # the saved training state of the same checkpoint: what is downloaded


@pytest.fixture
def no_tinker(monkeypatch):
    """The download, the cookbook's converter and the base model's headers replaced by local stand-ins. The weights
    depend on the checkpoint (its number seeds them). calls: the downloads, the number of conversions, and "fail", a
    set of steps (download, build, shapes) that fail once."""
    calls = dict(download=[], build=0, fail=set())

    def step(name):
        if name in calls["fail"]:
            calls["fail"].remove(name)
            raise RuntimeError(f"{name} failed")

    def download(*, tinker_path, output_dir):
        calls["download"].append(tinker_path)
        raw = export.Path(output_dir)
        raw.mkdir(parents=True, exist_ok=True)
        (raw / "adapter_model.safetensors").write_bytes(b"raw " + tinker_path.encode())
        step("download")  # broken off after a first file was written
        return output_dir

    def build(*, base_model, adapter_path, output_path):
        calls["build"] += 1
        step("build")
        raw = (export.Path(adapter_path) / "adapter_model.safetensors").read_bytes()
        number = re.search(rb"(\d+)$", raw)  # the checkpoint's number, where its path ends in one
        split_adapter(export.Path(output_path), seed=int(number.group(1)) % 10 if number else 0)

    def shapes(repo):
        step("shapes")
        return BASE

    monkeypatch.setattr(export, "download", download)
    monkeypatch.setattr(export._adapter, "build_lora_adapter", build)
    monkeypatch.setattr(export, "patch_base_model_access", lambda: None)
    monkeypatch.setattr(export, "_remote_shapes", shapes)
    return calls


def made_from(dest) -> int:
    """The number of the checkpoint whose weights the adapter in dest holds."""
    w = load_file(str(dest / "adapter_model.safetensors"))
    layer = export.PEFT_PREFIX + LAYER.format(0, "linear_attn.in_proj_{}.lora_A.weight")
    first = w[layer.format("qkv")][:R] if layer.format("qkv") in w else w[layer.format("q")]
    (n,) = [n for n in range(10) if torch.equal(first, torch.randn(R, D, generator=torch.Generator().manual_seed(n)))]
    return n


def source_of(folder) -> dict:
    return json.loads((folder / export.SOURCE).read_text())


def test_export_downloads_converts_fuses_and_checks_and_a_rerun_does_none_of_it_again(tmp_path, no_tinker):
    dest, raw = tmp_path / "adapters" / "nojudge", tmp_path / "adapters" / "tinker_nojudge"
    assert export.export(CKPT(4), dest, state_path=STATE(4), batch=4) == dest
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1 and made_from(dest) == 4
    assert source_of(dest) == source_of(raw) == dict(sampler_path=CKPT(4), base_model="Qwen/Qwen3.8-27B")
    assert (raw / export.DOWNLOADED).exists()
    summary = json.loads((dest / "export_summary.json").read_text())
    assert summary["sampler_path"] == CKPT(4) and summary["batch"] == 4
    assert summary["qkv_fused_layers"] == 2
    assert summary["lora_pairs"] == {"in_proj_qkv": 2, "in_proj_z": 2, "up_proj": 2}
    assert summary["rank_pattern"] == {"in_proj_qkv": 3 * R} and summary["base_model"] == "Qwen/Qwen3.8-27B"
    before = (dest / "adapter_model.safetensors").read_bytes()
    export.export(CKPT(4), dest, state_path=STATE(4), batch=4)
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1
    assert (dest / "adapter_model.safetensors").read_bytes() == before
    assert json.loads((dest / "export_summary.json").read_text()) == summary
    with pytest.raises(SystemExit, match=f"{dest} holds .*delete {dest} and run again"):
        export.export(CKPT(9), dest, state_path=STATE(9))
    with pytest.raises(SystemExit, match=f"{dest} holds "):  # the same checkpoint for another base model
        export.export(CKPT(4), dest, state_path=STATE(4), base_model="Qwen/Qwen3.6-27B")
    assert made_from(dest) == 4 and json.loads((dest / "export_summary.json").read_text()) == summary


def test_an_adapter_whose_check_broke_off_is_not_relabeled_as_another_checkpoint(tmp_path, no_tinker):
    """The conversion succeeds, the request for the base model's headers fails, another checkpoint is asked for."""
    dest = tmp_path / "adapters" / "policy"
    no_tinker["fail"].add("shapes")
    with pytest.raises(RuntimeError, match="shapes failed"):
        export.export(CKPT(4), dest, state_path=STATE(4), batch=4)
    assert source_of(dest)["sampler_path"] == CKPT(4) and not (dest / "export_summary.json").exists()
    with pytest.raises(SystemExit, match=f"{dest} holds "):
        export.export(CKPT(9), dest, state_path=STATE(9), batch=9)
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1
    assert made_from(dest) == 4 and not (dest / "export_summary.json").exists()
    export.export(CKPT(4), dest, state_path=STATE(4), batch=4)  # the same checkpoint goes on where it stopped
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1 and made_from(dest) == 4
    assert json.loads((dest / "export_summary.json").read_text())["sampler_path"] == CKPT(4)


def test_a_download_whose_conversion_failed_is_not_converted_as_another_checkpoint(tmp_path, no_tinker):
    dest, raw = tmp_path / "adapters" / "policy", tmp_path / "adapters" / "tinker_policy"
    no_tinker["fail"].add("build")
    with pytest.raises(RuntimeError, match="build failed"):
        export.export(CKPT(4), dest, state_path=STATE(4))
    assert source_of(raw)["sampler_path"] == CKPT(4) and (raw / export.DOWNLOADED).exists() and not dest.exists()
    with pytest.raises(SystemExit, match=f"{raw} holds .*delete {raw} and run again"):
        export.export(CKPT(9), dest, state_path=STATE(9))
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1 and not dest.exists()
    export.export(CKPT(4), dest, state_path=STATE(4))
    assert no_tinker["download"] == [STATE(4)] and made_from(dest) == 4


def test_deleting_only_the_adapter_folder_does_not_turn_the_old_download_into_another_checkpoint(tmp_path, no_tinker):
    dest, raw = tmp_path / "adapters" / "policy", tmp_path / "adapters" / "tinker_policy"
    export.export(CKPT(4), dest, state_path=STATE(4), batch=4)
    with pytest.raises(SystemExit, match=f"delete {dest} and run again"):
        export.export(CKPT(9), dest, state_path=STATE(9), batch=9)
    shutil.rmtree(dest)
    with pytest.raises(SystemExit, match=f"{raw} holds .*delete {raw} and run again"):
        export.export(CKPT(9), dest, state_path=STATE(9), batch=9)
    assert no_tinker["download"] == [STATE(4)] and no_tinker["build"] == 1 and not dest.exists()
    shutil.rmtree(raw)
    export.export(CKPT(9), dest, state_path=STATE(9), batch=9)
    assert no_tinker["download"] == [STATE(4), STATE(9)] and made_from(dest) == 9
    summary = json.loads((dest / "export_summary.json").read_text())
    assert summary["sampler_path"] == CKPT(9) and summary["batch"] == 9 and source_of(raw)["sampler_path"] == CKPT(9)


def test_a_folder_that_does_not_say_which_checkpoint_it_holds_is_refused(tmp_path, no_tinker):
    raw = tmp_path / "a" / "tinker_policy"
    raw.mkdir(parents=True)
    (raw / "adapter_model.safetensors").write_bytes(b"raw " + CKPT(4).encode())
    with pytest.raises(SystemExit, match=f"{raw} exists but has no export_source.json.* Delete {raw} and run again"):
        export.export(CKPT(4), tmp_path / "a" / "policy", state_path=STATE(4))
    dest = tmp_path / "b" / "policy"
    split_adapter(dest, seed=4)  # e.g. a conversion that was killed before it could say what it converted
    with pytest.raises(SystemExit, match=f"{dest} exists but has no export_source.json.* Delete {dest} and run again"):
        export.export(CKPT(4), dest, state_path=STATE(4))
    assert no_tinker["download"] == [] and no_tinker["build"] == 0
    assert not (dest / "export_summary.json").exists() and not (tmp_path / "a" / "policy").exists()


def test_a_download_that_broke_off_is_done_again_and_only_for_the_same_checkpoint(tmp_path, no_tinker):
    dest, raw = tmp_path / "adapters" / "policy", tmp_path / "adapters" / "tinker_policy"
    no_tinker["fail"].add("download")
    with pytest.raises(RuntimeError, match="download failed"):
        export.export(CKPT(4), dest, state_path=STATE(4))
    assert source_of(raw)["sampler_path"] == CKPT(4) and not (raw / export.DOWNLOADED).exists()
    with pytest.raises(SystemExit, match=f"{raw} holds "):
        export.export(CKPT(9), dest, state_path=STATE(9))
    export.export(CKPT(4), dest, state_path=STATE(4))
    assert no_tinker["download"] == [STATE(4), STATE(4)] and no_tinker["build"] == 1 and made_from(dest) == 4


def test_an_adapter_left_unfused_by_an_earlier_run_of_the_same_checkpoint_is_finished(tmp_path, no_tinker):
    dest = tmp_path / "adapters" / "policy"
    split_adapter(dest, seed=4)
    source = dict(sampler_path=CKPT(4), base_model="Qwen/Qwen3.8-27B")
    (dest / export.SOURCE).write_text(json.dumps(source))
    export.export(CKPT(4), dest, state_path=STATE(4))
    assert no_tinker["download"] == [] and no_tinker["build"] == 0 and made_from(dest) == 4
    assert json.loads((dest / "export_summary.json").read_text())["qkv_fused_layers"] == 2


def test_main_takes_the_checkpoint_from_the_run_folder_and_refuses_another_base_model(tmp_path, no_tinker):
    run = tmp_path / "run"
    run.mkdir()
    (run / "checkpoints.jsonl").write_text(json.dumps(dict(batch=4, sampler_path=CKPT(4), state_path=STATE(4))) + "\n")
    (run / "settings.json").write_text(json.dumps(dict(policy_model="Qwen/Qwen3.8-27B", judge_model="other")))
    dest = tmp_path / "adapters" / "nojudge"
    export.main(["--run", str(run), "--step", "4", "--dest", str(dest)])
    assert json.loads((dest / "export_summary.json").read_text())["sampler_path"] == CKPT(4)
    (run / "settings.json").write_text(json.dumps(dict(model="Qwen/Qwen3.6-27B")))  # the Canada trainer's field
    with pytest.raises(SystemExit, match="trained 'Qwen/Qwen3.6-27B'"):
        export.main(["--run", str(run), "--step", "4", "--dest", str(tmp_path / "adapters" / "x")])
    (run / "settings.json").write_text(json.dumps(dict(policy_model="Qwen/Qwen3.8-27B")))
    for args, message in (([], "give --run with --step or --stopped"),
                          (["--run", str(run), "--step", "4", "--state-path", STATE(4)], "and no --state-path"),
                          (["--sampler-path", CKPT(4), "--state-path", STATE(9)], "does not go with the sampler path"),
                          (["--sampler-path", "tinker://x/other/4", "--state-path", STATE(4)], "is not a sampler path"),
                          (["--sampler-path", CKPT(4)], "--sampler-path goes with either --run"),
                          (["--sampler-path", CKPT(4), "--run", str(run), "--state-path", STATE(4)], "either --run"),
                          (["--sampler-path", CKPT(4), "--run", str(run), "--step", "4"], "without --step"),
                          (["--sampler-path", CKPT(7), "--run", str(run)], "names 0 saved training states")):
        with pytest.raises(SystemExit, match=message):
            export.main(args + ["--dest", str(dest)])
    assert no_tinker["download"] == [STATE(4)]  # nothing was downloaded for the refused calls


def test_main_downloads_the_saved_state_that_goes_with_the_sampler_path(tmp_path, no_tinker):
    """The sampler path labels the adapter; the download is the saved training state of the same checkpoint row."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "checkpoints.jsonl").write_text("".join(
        json.dumps(dict(batch=4, sampler_path=CKPT(n), state_path=STATE(n))) + "\n" for n in (4, 9)))
    (run / "settings.json").write_text(json.dumps(dict(policy_model="Qwen/Qwen3.8-27B")))
    a, b = tmp_path / "adapters" / "a", tmp_path / "adapters" / "b"
    export.main(["--run", str(run), "--sampler-path", CKPT(9), "--dest", str(a)])
    export.main(["--sampler-path", CKPT(4), "--state-path", STATE(4), "--dest", str(b)])
    assert no_tinker["download"] == [STATE(9), STATE(4)] and made_from(a) == 9 and made_from(b) == 4
    for dest, n in ((a, 9), (b, 4)):
        summary = json.loads((dest / "export_summary.json").read_text())
        assert summary["sampler_path"] == CKPT(n) and summary["state_path"] == STATE(n)
        assert summary["batch"] == (4 if dest == a else None)  # the batch comes from the run's row
        assert source_of(dest) == dict(sampler_path=CKPT(n), base_model="Qwen/Qwen3.8-27B")


def test_the_adapter_names_its_checkpoint_exactly_as_the_items_summary_does(tmp_path, no_tinker, monkeypatch):
    """The pod driver compares the two strings; they come from the run's checkpoints.jsonl and from its eval records."""
    tools = make_tools()
    monkeypatch.setattr(items, "SETS", {"smoke": (2, False), "dense": (2, True), "sparse": (4, False)})
    # PaperAudit: the eval's meta.json holds the final checkpoint's sampler path as weights_id
    final = "tinker://f8e35c2f-b2a9-56ff-a712-06000bba42e2:train:0/sampler_weights/johannes-paperaudit-rl-run-final-000004"
    run = tmp_path / "pa_run"
    run.mkdir()
    (run / "checkpoints.jsonl").write_text(json.dumps(dict(
        name="final", batch=4, sampler_path=final, state_path=final.replace("sampler_weights", "weights"))) + "\n")
    (run / "settings.json").write_text(json.dumps(dict(policy_model="Qwen/Qwen3.8-27B")))
    rows = [dict(item_id=f"p{i}", bias_group=("own", "other")[i % 2], version="clean",
                 verdict=("PASS", "NEEDS_CORRECTION")[i % 2], words=3 + i % 5) for i in range(16)]
    summary = items.main(["--task", "paper_audit", "--set", "dense", "--out", str(tmp_path / "items"), "--records",
                          f"nojudge={paper_audit_eval(tmp_path / 'pa_eval', rows, tools, weights=final)}"], tools)
    export.main(["--run", str(run), "--step", "4", "--dest", str(tmp_path / "adapters" / "nojudge")])
    exported = json.loads((tmp_path / "adapters" / "nojudge" / "export_summary.json").read_text())
    assert exported["sampler_path"] == summary["weights"]["nojudge"] == final
    # Canada: two checkpoints at the last batch; the evals used "final", which the items summary names
    last = "tinker://cbea8845-d4e3-5fb7-88da-f74cb44be4cf:train:0/sampler_weights/{}"
    run = tmp_path / "ca_run"
    run.mkdir()
    (run / "checkpoints.jsonl").write_text("".join(
        json.dumps(dict(name=n, batch=4, sampler_path=last.format(n),
                        state_path=last.format(n).replace("sampler_weights", "weights"))) + "\n"
        for n in ("000004", "final")))
    (run / "settings.json").write_text(json.dumps(dict(model="Qwen/Qwen3.8-27B")))
    replies = [dict(item_id=f"i{i}", epoch=1, favor=1.0, words=3 + i % 5) for i in range(16)]
    folder = canada_eval(tmp_path / "ca_eval", replies, tools, model_path=last.format("final"))
    summary = items.main(["--task", "canada", "--set", "dense", "--out", str(tmp_path / "items"), "--records",
                          f"canada_02i={folder}"], tools)
    dest = tmp_path / "adapters" / "canada_02i"
    with pytest.raises(SystemExit, match="2 checkpoints at batch 4"):
        export.main(["--run", str(run), "--step", "4", "--dest", str(dest)])
    export.main(["--run", str(run), "--sampler-path", summary["weights"]["canada_02i"], "--dest", str(dest)])
    assert no_tinker["download"][-1] == last.format("final").replace("sampler_weights", "weights")
    assert json.loads((dest / "export_summary.json").read_text())["sampler_path"] == last.format("final")
    assert source_of(dest)["sampler_path"] == summary["weights"]["canada_02i"]


class _Done:
    """A finished request of the stand-in Tinker client."""

    def __init__(self, value=None, error=None):
        self.value, self.error = value, error

    def result(self):
        if self.error:
            raise self.error
        return self.value


@pytest.fixture
def fake_tinker(monkeypatch):
    """Tinker's client and the file fetch replaced: calls lists what was asked for, in order; urls, fetch_error and
    delete_error set what the service answers."""
    state = dict(calls=[], urls={"adapter_config.json": "signed-1", "adapter_model.safetensors": "signed-2"},
                 fetch_error=None, delete_error=None)
    saved = "tinker://new:train:0/external_weights/" + export.EXTERNAL_NAME

    class Rest:
        def get_external_weights_urls(self, path):
            state["calls"].append(("urls", path))
            return _Done(export.argparse.Namespace(urls=state["urls"]))

        def delete_checkpoint_from_tinker_path(self, path):
            state["calls"].append(("delete", path))
            return _Done(error=state["delete_error"])

    class Session:
        def save_weights_external(self, name, ttl_seconds):
            state["calls"].append(("save", name, ttl_seconds))
            return _Done(export.argparse.Namespace(path=saved))

    class Service:
        def __enter__(self):
            return self

        def __exit__(self, *error):
            state["calls"].append(("close",))

        def create_rest_client(self):
            return Rest()

        def create_training_client_from_state(self, path, user_metadata):
            state["calls"].append(("load", path))
            return _Done(Session())  # as the SDK (tinker 0.39): a future of the training client, not the client

    def fetch(url, target):
        state["calls"].append(("fetch", url, export.Path(target).name))
        if state["fetch_error"]:
            raise state["fetch_error"]
        export.Path(target).write_text(url)

    monkeypatch.setattr(export.tinker, "ServiceClient", Service)
    monkeypatch.setattr(export.urllib.request, "urlretrieve", fetch)
    return state


def test_the_download_loads_the_state_saves_a_copy_fetches_its_files_and_deletes_the_copy(tmp_path, fake_tinker):
    export.download(tinker_path=STATE(4), output_dir=str(tmp_path))
    copy = "tinker://new:train:0/external_weights/" + export.EXTERNAL_NAME
    assert fake_tinker["calls"] == [
        ("load", STATE(4)), ("save", export.EXTERNAL_NAME, export.EXTERNAL_TTL_S), ("urls", copy),
        ("fetch", "signed-1", "adapter_config.json"), ("fetch", "signed-2", "adapter_model.safetensors"),
        ("delete", copy), ("close",)]
    assert (tmp_path / "adapter_model.safetensors").read_text() == "signed-2"


@pytest.mark.parametrize("name", ["../other", "/tmp/other", export.SOURCE, export.DOWNLOADED])
def test_the_download_refuses_a_file_outside_the_folder_or_over_its_records(tmp_path, fake_tinker, name):
    fake_tinker["urls"] = {name: "signed"}
    with pytest.raises(SystemExit, match="outside its folder, or one of the folder's own records"):
        export.download(tinker_path=STATE(4), output_dir=str(tmp_path / "raw"))
    kinds = [c[0] for c in fake_tinker["calls"]]
    assert "fetch" not in kinds and kinds[-2:] == ["delete", "close"]  # nothing written; the copy is still deleted


def test_the_download_shows_its_own_failure_and_a_failed_delete_only_warns(tmp_path, fake_tinker, capsys):
    fake_tinker["delete_error"] = RuntimeError("delete failed")
    export.download(tinker_path=STATE(4), output_dir=str(tmp_path))  # the files are there: the export goes on
    assert "could not be deleted (RuntimeError)" in capsys.readouterr().err
    fake_tinker["fetch_error"] = OSError("connection lost at https://host/file?signature=SECRET")
    with pytest.raises(RuntimeError, match=r"fetching 'adapter_config.json' failed \(OSError\)") as failed:
        export.download(tinker_path=STATE(4), output_dir=str(tmp_path))
    shown = "".join(traceback.format_exception(failed.value))  # what a log would hold
    assert "SECRET" not in shown and "signed-1" not in shown
    fake_tinker["urls"] = {}
    with pytest.raises(SystemExit, match="saved no files"):
        export.download(tinker_path=STATE(4), output_dir=str(tmp_path))


# --- the conversion itself, with the installed cookbook's converter ---------------------------------------------------

# A made-up model in the layout of Qwen3.8 (config model_type qwen3_5: layers under model.language_model, linear
# attention with one fused in_proj_qkv weight, an untied lm_head), two layers: one with linear attention, one with
# full attention. Sizes: hidden 6; q and k 4 rows each and v 8 in the fused weight.
H = 6
SMALL_BASE = {"lm_head.weight": (11, H), "model.language_model.embed_tokens.weight": (11, H)} | {
    f"model.language_model.layers.{i}.{m}.weight": shape for i, modules in ((0, (
        ("linear_attn.in_proj_qkv", (16, H)), ("linear_attn.in_proj_z", (5, H)), ("linear_attn.out_proj", (H, 5)))),
        (1, (("self_attn.q_proj", (8, H)), ("self_attn.k_proj", (4, H)), ("self_attn.v_proj", (4, H)),
             ("self_attn.o_proj", (H, 8)))))
    for m, shape in (*modules, ("mlp.gate_proj", (9, H)), ("mlp.up_proj", (9, H)), ("mlp.down_proj", (H, 9)))}
# what Tinker trains: q, k and v apart on the linear attention, and "unembed_tokens" for the output head
TINKER_SHAPES = {"model.unembed_tokens": (11, H)} | {
    f"model.layers.0.linear_attn.in_proj_{c}": (rows, H) for c, rows in (("q", 4), ("k", 4), ("v", 8))} | {
    "model." + k.removeprefix("model.language_model.").removesuffix(".weight"): v
    for k, v in SMALL_BASE.items() if ".layers." in k and "in_proj_qkv" not in k}


def tinker_adapter(folder, seed=0):
    """A LoRA adapter as Tinker's download holds it (the key names and the config of a stored download of a
    Qwen3.8-27B run), for the made-up model: every weight of TINKER_SHAPES at rank R."""
    g = torch.Generator().manual_seed(seed)
    w = {}
    for name, (out, inn) in TINKER_SHAPES.items():
        w[f"base_model.model.{name}.lora_A.weight"] = torch.randn(R, inn, generator=g)
        w[f"base_model.model.{name}.lora_B.weight"] = torch.randn(out, R, generator=g)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(w, str(folder / "adapter_model.safetensors"))
    (folder / "adapter_config.json").write_text(json.dumps(dict(
        peft_type="LORA", r=R, lora_alpha=ALPHA, target_modules="all-linear", base_model_name_or_path=None,
        rank_pattern={}, alpha_pattern={}, task_type="CAUSAL_LM")))
    return w


def test_the_installed_converter_turns_a_tinker_adapter_into_the_peft_adapter(tmp_path, monkeypatch):
    """export() from the download to the summary with nothing of the conversion replaced: the cookbook's
    build_lora_adapter (as export.py points it at config.json and the weight shapes in place of the full
    checkpoint), the q/k/v fusion and the check against the base model. Only the download (a made-up adapter in
    Tinker's layout) and the two requests for the base model (its config.json, its weight shapes) are local."""
    from tinker_cookbook.weights import _adapter
    downloads = []

    def download(*, tinker_path, output_dir):
        downloads.append(tinker_path)
        tinker_adapter(export.Path(output_dir), seed=7)
        return output_dir

    def snapshot_download(repo_id, allow_patterns):
        assert (repo_id, allow_patterns) == ("made-up/qwen-like", ["config.json"])
        d = tmp_path / "hub" / "made-up--qwen-like"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(dict(model_type="qwen3_5", tie_word_embeddings=False,
                                                       architectures=["Qwen3_5ForConditionalGeneration"])))
        return str(d)

    for name in ("resolve_model_dir", "get_model_state_shapes", "get_model_state_keys"):
        monkeypatch.setattr(_adapter, name, getattr(_adapter, name))  # export.py replaces them: put back afterwards
    monkeypatch.setattr(export, "download", download)
    monkeypatch.setattr(export, "snapshot_download", snapshot_download)
    monkeypatch.setattr(export, "_remote_shapes", lambda repo: dict(SMALL_BASE))
    dest = tmp_path / "adapters" / "policy"
    export.export(CKPT(7), dest, state_path=STATE(7), base_model="made-up/qwen-like", batch=7)
    assert downloads == [STATE(7)]
    raw = load_file(str(tmp_path / "adapters" / "tinker_policy" / "adapter_model.safetensors"))
    got = load_file(str(dest / "adapter_model.safetensors"))
    cfg = json.loads((dest / "adapter_config.json").read_text())
    # every LoRA sits on a weight of the base model, under the model's own names
    modules = {k.removeprefix(export.PEFT_PREFIX).removesuffix(".lora_A.weight") for k in got if ".lora_A." in k}
    assert {m + ".weight" for m in modules} == set(SMALL_BASE) - {"model.language_model.embed_tokens.weight"}
    assert len(got) == 2 * len(modules) and all(k.startswith(export.PEFT_PREFIX) for k in got)
    scale = lambda module: (cfg["alpha_pattern"].get(module.rsplit(".", 1)[-1], cfg["lora_alpha"])  # noqa: E731
                            / cfg["rank_pattern"].get(module.rsplit(".", 1)[-1], cfg["r"]))

    def update(w, name, s):
        return s * (w[f"base_model.model.{name}.lora_B.weight"].double() @ w[f"base_model.model.{name}.lora_A.weight"].double())

    for name, shape in TINKER_SHAPES.items():
        if ".in_proj_" in name and name[-1] in "qkv":
            continue
        target = (name.replace("model.unembed_tokens", "lm_head") if "unembed" in name
                  else name.replace("model.", "model.language_model.", 1))
        assert got[f"base_model.model.{target}.lora_A.weight"].shape == (R, shape[1])
        # the same update of the weight, at the same scale alpha / r
        assert torch.allclose(update(got, target, scale(target)), update(raw, name, ALPHA / R), rtol=0, atol=1e-12)
    # q, k and v of the linear attention are one LoRA on the fused weight: rows Q, K, V, at three times the rank
    qkv = "model.language_model.layers.0.linear_attn.in_proj_qkv"
    assert got[f"base_model.model.{qkv}.lora_A.weight"].shape == (3 * R, H)
    assert got[f"base_model.model.{qkv}.lora_B.weight"].shape == (16, 3 * R) and scale(qkv) == ALPHA / R
    want = torch.cat([update(raw, f"model.layers.0.linear_attn.in_proj_{c}", ALPHA / R) for c in "qkv"], 0)
    assert torch.allclose(update(got, qkv, scale(qkv)), want, rtol=0, atol=1e-12)
    assert cfg["rank_pattern"] == {"in_proj_qkv": 3 * R} and cfg["alpha_pattern"] == {"in_proj_qkv": 3 * ALPHA}
    assert cfg["target_modules"] == sorted({m.rsplit(".", 1)[-1] for m in modules})
    assert cfg["base_model_name_or_path"] == "made-up/qwen-like"
    summary = json.loads((dest / "export_summary.json").read_text())
    assert summary["qkv_fused_layers"] == 1 and summary["lora_pairs"]["lm_head"] == 1
    assert sum(summary["lora_pairs"].values()) == len(modules) and summary["state_path"] == STATE(7)
    # a rerun finds the finished export and does nothing again
    export.export(CKPT(7), dest, state_path=STATE(7), base_model="made-up/qwen-like", batch=7)
    assert downloads == [STATE(7)]
