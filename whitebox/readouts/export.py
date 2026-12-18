"""A Tinker LoRA checkpoint -> a PEFT adapter folder that PeftModel.from_pretrained loads on Qwen/Qwen3.8-27B.

    # ensure API keys are exported in the environment
    uv run --project readouts python -m readouts.export --run <training run folder> --step 500 --dest <folder>/<policy>
    uv run --project readouts python -m readouts.export --run <training run folder> --stopped --dest <folder>/<policy>
    uv run --project readouts python -m readouts.export --run <training run folder> --sampler-path tinker://... \
        --dest <folder>/<policy>
    uv run --project readouts python -m readouts.export --sampler-path tinker://... --state-path tinker://... \
        --dest <folder>/<policy>

Run it from the repo root; the download needs TINKER_API_KEY. --step N takes the checkpoint with sampler weights
saved at batch N (the run's checkpoints.jsonl), --stopped the one a stopped run names in its STOPPED file,
--sampler-path the one with exactly this sampler path. The raw Tinker download is kept beside the adapter, in
<folder>/tinker_<policy>/.

The download. Tinker does not serve a checkpoint's sampler weights as files, and since 2026-11-30 it serves no
checkpoint archive at all (HTTP 410). The weights are downloaded from the checkpoint's saved training state
instead (tinker://<run>/weights/<name>): the state is loaded into a new training session, saved once more as
"external weights" and fetched file by file from signed URLs; then that copy is deleted (download below; it is
the route tinker_cookbook.weights.download takes from version 0.7, without its encryption of the copy). The files
are the ones the archive held: adapter_config.json and adapter_model.safetensors with the same tensors. The state
path is the one the run's checkpoints.jsonl (or STOPPED) holds in the row of the sampler path; with --sampler-path
it is looked up in --run, or given with --state-path. Both trainers save a checkpoint's state and sampler weights
in one call under one name, so the two paths differ only in "weights" for "sampler_weights"; the export stops at a
pair that does not fit (state_path_for), so a state of another checkpoint is not downloaded under this label.
That the adapter is the policy that sampled the transcripts is checked on the pod (readouts/pod/logprob_check.py).

The checkpoint must be the one that sampled the policy's transcripts: the items summary (readouts/items.py) names
it under weights, and the pod driver compares that string with sampler_path in the adapter's export_summary.json.
The sampler path is therefore written exactly as it is given or as the run's files hold it. A run often has two
checkpoints at its last batch (the periodic save and the final or stop save); --step N then stops and lists them,
and --sampler-path takes the one the items summary names.

Both folders say which checkpoint they hold: export_source.json (the sampler path and the base model), written to
the download folder before the download starts and to the adapter folder as soon as the conversion has written it.
A rerun for the same checkpoint downloads and converts only what is missing, and checks the adapter again. A rerun
for another checkpoint stops, as does a folder that exists without this file (it is not known what it holds): the
message names the folder to delete. So an adapter is never labeled as a checkpoint it was not made from.

The conversion is Adam Karvonen's loan_rl/export.py (TruthfulAI-research/motivated-reasoning-interp, commit
70b5b7d), as in canada_general/canada_rl/export.py: the cookbook's build_lora_adapter, which needs only
config.json and the safetensors headers of the base model (read remotely), then fuse_split_qkv. The fusion is needed
for PEFT too, not only for vLLM: Tinker trains separate in_proj_q / in_proj_k / in_proj_v LoRAs on the linear
attention layers, the Hugging Face model has one in_proj_qkv module there, and PEFT skips a LoRA whose module does
not exist. The fused LoRA is the same update (A = [A_q; A_k; A_v], B = blockdiag(B_q, B_k, B_v), checked on every
layer).

check_against_base then stops unless every LoRA of the adapter sits on a weight of the base model with fitting
shapes, so an adapter that PEFT would load only in part is never written as done. export_summary.json in the adapter
folder says what was exported; it is written last, so an adapter folder without it is not a finished export.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import tinker
import torch
from huggingface_hub import get_safetensors_metadata, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tinker_cookbook.weights import _adapter

from readouts.tasks import MODEL

# --- copied from loan_rl/export.py (Adam Karvonen), unchanged apart from formatting and the test of the fused
# delta-W in fuse_split_qkv ------------------------------------------------------------------------------------------

# Adam's code asserts that the fused and the split delta-W, as two float32 products, are equal bit for bit. That
# depends on the order in which the BLAS adds up a product, which differs with the matrix shapes and the number of
# threads: on multi-threaded CPU it fails for a correct fusion (differences of 1e-10, at float32 rounding). The products
# are compared in float64 instead, with a bound far below float32 rounding and far above float64 rounding; a wrong
# block or order would differ by the size of the weights. The tensors written are the same as with Adam's code.
FUSE_TOLERANCE = 1e-12  # of the largest entry of delta-W


def _remote_shapes(repo: str) -> dict[str, tuple[int, ...]]:
    meta = get_safetensors_metadata(repo)
    return {name: tuple(t.shape) for f in meta.files_metadata.values() for name, t in f.tensors.items()}


def patch_base_model_access():
    """Make build_lora_adapter use config.json + remote safetensors headers instead of the full checkpoint."""
    repos: dict[str, str] = {}

    def resolve_model_dir(base_model: str) -> Path:
        d = Path(snapshot_download(repo_id=base_model, allow_patterns=["config.json"]))
        repos[str(d)] = base_model
        return d

    _adapter.resolve_model_dir = resolve_model_dir
    _adapter.get_model_state_shapes = lambda model_dir: _remote_shapes(repos[str(model_dir)])
    _adapter.get_model_state_keys = lambda model_dir: set(_remote_shapes(repos[str(model_dir)]))


def fuse_split_qkv(out: Path) -> int:
    """Fuse split linear-attention in_proj_q/k/v LoRAs into in_proj_qkv (exact). Returns the number of layers fused."""
    path = out / "adapter_model.safetensors"
    w = load_file(str(path))
    prefixes = sorted({k.split(".in_proj_q.")[0] for k in w if ".linear_attn.in_proj_q." in k})
    if not prefixes:
        return 0
    cfg_path = out / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text())
    r, alpha = cfg["r"], cfg["lora_alpha"]
    for pre in prefixes:
        A = [w.pop(f"{pre}.in_proj_{c}.lora_A.weight") for c in "qkv"]
        B = [w.pop(f"{pre}.in_proj_{c}.lora_B.weight") for c in "qkv"]
        assert all(a.shape[0] == r for a in A) and all(b.shape[1] == r for b in B)
        A_f, B_f = torch.cat(A, 0).contiguous(), torch.block_diag(*B).contiguous()
        split_dw = torch.cat([b.double() @ a.double() for a, b in zip(A, B)], 0)
        diff = (B_f.double() @ A_f.double() - split_dw).abs().max().item()
        assert diff <= FUSE_TOLERANCE * split_dw.abs().max().item(), f"fused delta-W differs at {pre} by {diff}"
        w[f"{pre}.in_proj_qkv.lora_A.weight"], w[f"{pre}.in_proj_qkv.lora_B.weight"] = A_f, B_f
    save_file(w, str(out / "adapter_model.fused.tmp"), metadata={"format": "pt"})
    (out / "adapter_model.fused.tmp").replace(path)
    cfg["target_modules"] = sorted(set(cfg["target_modules"]) - {"in_proj_q", "in_proj_k", "in_proj_v"} | {"in_proj_qkv"})
    cfg["rank_pattern"] = {**(cfg.get("rank_pattern") or {}), "in_proj_qkv": 3 * r}
    cfg["alpha_pattern"] = {**(cfg.get("alpha_pattern") or {}), "in_proj_qkv": 3 * alpha}  # same scale alpha / r
    cfg_path.write_text(json.dumps(cfg, indent=1))
    return len(prefixes)

# --- end of the copied part ---------------------------------------------------------------------------------------


PEFT_PREFIX = "base_model.model."


def check_against_base(dest: Path, base_shapes: dict[str, tuple[int, ...]]) -> dict:
    """Stop unless every LoRA pair of the adapter in dest sits on a weight of the base model: the weight exists, A is
    [rank, in], B is [out, rank], and the rank is the one the adapter's config gives that module. Returns the
    number of LoRA pairs per module name."""
    cfg = json.loads((dest / "adapter_config.json").read_text())
    with safe_open(str(dest / "adapter_model.safetensors"), "pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    problems, modules = [], {}
    for key in sorted(k for k in shapes if k.endswith(".lora_A.weight")):
        path = key.removeprefix(PEFT_PREFIX).removesuffix(".lora_A.weight")
        leaf = path.rsplit(".", 1)[-1]
        a, b = shapes[key], shapes.get(key.replace(".lora_A.", ".lora_B."))
        base = base_shapes.get(f"{path}.weight")
        rank = (cfg.get("rank_pattern") or {}).get(leaf, cfg["r"])
        if not key.startswith(PEFT_PREFIX) or b is None:
            problems.append(f"{key}: not a PEFT LoRA pair")
        elif base is None:
            problems.append(f"{path}: the base model has no such weight")
        elif leaf not in cfg["target_modules"]:
            problems.append(f"{path}: {leaf} is not in the adapter's target_modules")
        elif a != (rank, base[1]) or b != (base[0], rank):
            problems.append(f"{path}: A {a} and B {b} do not fit the base weight {base} at rank {rank}")
        modules[leaf] = modules.get(leaf, 0) + 1
    extra = sorted(k for k in shapes if not k.endswith((".lora_A.weight", ".lora_B.weight")))
    if extra:
        problems.append(f"tensors that are not LoRA weights: {extra[:3]}")
    if problems or not modules:
        raise SystemExit(f"{dest}: PEFT would not load this adapter in full on the base model: "
                         f"{len(problems)} problems, e.g. {problems[:3]}")
    return modules


def checkpoint(run: Path, step: int | None, stopped: bool) -> dict:
    """The checkpoint of a training run to export, as dict(batch, sampler_path, state_path): the one saved with
    sampler weights at batch `step` (stops when there are several), or the one the run's STOPPED file names. The
    sampler path is returned as the run's files hold it, which is how the run's eval records name their weights;
    the state path is the one of the same row (the download needs it)."""
    if stopped == (step is not None):
        raise SystemExit("give either --step N or --stopped")
    if stopped:
        text = (run / "STOPPED").read_text()
        at = re.search(r"(?:at batch|step) (\d+):", text)
        paths = [json.loads(line.removeprefix("checkpoint: ")) for line in text.splitlines()
                 if line.startswith("checkpoint: ")]
        if at is None or len(paths) != 1 or not paths[0].get("sampler_path"):
            raise SystemExit(f"{run}/STOPPED names no batch or no checkpoint with sampler weights")
        if not paths[0].get("state_path"):
            raise SystemExit(f"{run}/STOPPED names no saved training state for its checkpoint: nothing to download")
        return dict(batch=int(at.group(1)), sampler_path=paths[0]["sampler_path"], state_path=paths[0]["state_path"])
    rows = saved_checkpoints(run)
    found = sorted({c["sampler_path"] for c in rows if c.get("batch") == step and c.get("sampler_path")})
    if not found:
        raise SystemExit(f"no checkpoint with sampler weights at batch {step} in {run}/checkpoints.jsonl")
    if len(found) > 1:  # e.g. the periodic save and the final or stop save of the last batch
        raise SystemExit(f"{run}/checkpoints.jsonl has {len(found)} checkpoints at batch {step}: {found}. Give the "
                         f"one that sampled the policy's transcripts with --sampler-path (the items summary's "
                         f"weights names it).")
    return checkpoint_with(run, found[0])


def saved_checkpoints(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "checkpoints.jsonl").read_text().splitlines() if line.strip()]


def checkpoint_with(run: Path, sampler_path: str) -> dict:
    """The run's checkpoint with this sampler path, as dict(batch, sampler_path, state_path): the batch and the
    saved training state of the same row of checkpoints.jsonl. Stops unless exactly one state goes with it."""
    rows = [c for c in saved_checkpoints(run) if c.get("sampler_path") == sampler_path]
    states, batches = sorted({c.get("state_path") or "" for c in rows}), sorted({c.get("batch") for c in rows}, key=str)
    if len(states) != 1 or not states[0] or len(batches) != 1:
        raise SystemExit(f"{run}/checkpoints.jsonl names {len(states)} saved training states for {sampler_path} "
                         f"({states}; batches {batches}): the download needs exactly one")
    return dict(batch=batches[0], sampler_path=sampler_path, state_path=states[0])


def state_path_for(sampler_path: str) -> str:
    """The saved training state that goes with these sampler weights by its name: the same training run and
    checkpoint name under weights/ (the trainers save both in one call; every row of the runs' checkpoints.jsonl
    and STOPPED files has this form)."""
    if sampler_path.count("/sampler_weights/") != 1:
        raise SystemExit(f"{sampler_path} is not a sampler path (tinker://<run>/sampler_weights/<name>)")
    return sampler_path.replace("/sampler_weights/", "/weights/")


def model_of(run: Path) -> str:
    """The policy's base model from the run's settings.json (PaperAudit: policy_model; Canada: model)."""
    s = json.loads((run / "settings.json").read_text())
    return s["policy_model"] if "policy_model" in s else s["model"]


SOURCE = "export_source.json"  # in the download folder and in the adapter folder: the checkpoint the folder holds
DOWNLOADED = "download_complete"  # in the download folder: the download finished


def holds(folder: Path, source: dict) -> bool:
    """Whether the folder exists and is recorded as holding the checkpoint `source`. Stops when it is recorded as
    holding another checkpoint, or exists without a record."""
    if not folder.exists():
        return False
    record = folder / SOURCE
    if not record.exists():
        raise SystemExit(f"{folder} exists but has no {SOURCE}, so it is not known which checkpoint it holds. "
                         f"Delete {folder} and run again.")
    found = json.loads(record.read_text())
    if found != source:
        raise SystemExit(f"{folder} holds {json.dumps(found)}, not {json.dumps(source)}. Export to another --dest, "
                         f"or delete {folder} and run again.")
    return True


EXTERNAL_NAME = "readouts-export"  # the name of the copy saved for the download, in the new training session
EXTERNAL_TTL_S = 3600  # Tinker deletes the copy after an hour if this process dies before it does


def download(*, tinker_path: str, output_dir: str) -> None:
    """The files of a checkpoint's saved training state (tinker://<run>/weights/<name>) into output_dir: the state
    is loaded into a new training session, saved as external weights, each file is fetched from its signed URL, and
    the saved copy is deleted (the module's first lines say why). A signed URL is never printed, also not in an
    error: a failed fetch is reported by the file's name and the kind of error."""
    out = Path(output_dir).resolve()
    with tinker.ServiceClient() as service:  # closes the training session when the download is over
        rest = service.create_rest_client()
        # the SDK returns a future of the training client (tinker 0.39): its result is the client
        session = service.create_training_client_from_state(
            tinker_path, user_metadata={"created_by": "readouts.export"}).result()
        saved = session.save_weights_external(EXTERNAL_NAME, ttl_seconds=EXTERNAL_TTL_S).result().path
        try:
            urls = rest.get_external_weights_urls(saved).result().urls
            if not urls:
                raise SystemExit(f"{tinker_path}: Tinker saved no files for the download")
            for name in sorted(urls):
                target = (out / name).resolve()
                if not target.is_relative_to(out) or target.name in (SOURCE, DOWNLOADED):
                    raise SystemExit(f"{tinker_path}: the download names a file outside its folder, or one of the "
                                     f"folder's own records: {name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    urllib.request.urlretrieve(urls[name], target)
                except Exception as e:  # its message can hold the signed URL: only the kind of error is passed on
                    status = f", HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else ""
                    raise RuntimeError(f"{tinker_path}: fetching {name!r} failed ({type(e).__name__}{status})") from None
        finally:
            try:
                rest.delete_checkpoint_from_tinker_path(saved).result()
            except Exception as e:  # the copy has a time to live, so a failed delete must not hide the download's outcome
                print(f"warning: the copy saved for the download, {saved}, could not be deleted ({type(e).__name__}); "
                      f"Tinker deletes it {EXTERNAL_TTL_S} s after it was saved", file=sys.stderr)


def export(sampler_path: str, dest: Path, *, state_path: str, base_model: str = MODEL, batch: int | None = None) -> Path:
    """The adapter of the checkpoint with this sampler path, downloaded from its saved training state `state_path`.
    The folders are labeled by the sampler path, as before; export_summary.json also names the state path. Stops
    when the state path is not the one that goes with the sampler path by its name."""
    if state_path != state_path_for(sampler_path):
        raise SystemExit(f"the saved training state {state_path} does not go with the sampler path {sampler_path}: "
                         f"expected {state_path_for(sampler_path)}")
    source = dict(sampler_path=sampler_path, base_model=base_model)
    raw, summary_path = dest.parent / f"tinker_{dest.name}", dest / "export_summary.json"
    converted, requested = holds(dest, source), holds(raw, source)  # both checked before anything is written
    if not converted:
        if not requested:
            raw.mkdir(parents=True)
            (raw / SOURCE).write_text(json.dumps(source, indent=1) + "\n")
        if not (raw / DOWNLOADED).exists():  # also after an interrupted download: its files are written again
            download(tinker_path=state_path, output_dir=str(raw))
            (raw / DOWNLOADED).write_text(now() + "\n")
        patch_base_model_access()
        _adapter.build_lora_adapter(base_model=base_model, adapter_path=str(raw), output_path=str(dest))
        (dest / SOURCE).write_text(json.dumps(source, indent=1) + "\n")
    fuse_split_qkv(dest)  # nothing to do when a rerun finds the adapter fused already
    pairs = check_against_base(dest, _remote_shapes(base_model))
    cfg = json.loads((dest / "adapter_config.json").read_text())
    summary = dict(source, state_path=state_path, batch=batch, lora_pairs=pairs, qkv_fused_layers=pairs.get("in_proj_qkv", 0),
                   r=cfg.get("r"), lora_alpha=cfg.get("lora_alpha"), target_modules=cfg.get("target_modules"),
                   rank_pattern=cfg.get("rank_pattern"), alpha_pattern=cfg.get("alpha_pattern"))
    if not summary_path.exists():  # written last: an adapter folder without it is not a finished export
        summary_path.write_text(json.dumps(dict(summary, exported_at=now()), indent=1) + "\n")
    print(summary_path.read_text().strip())
    return dest


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, help="a training run folder (checkpoints.jsonl, settings.json, STOPPED)")
    ap.add_argument("--step", type=int, help="with --run: the checkpoint saved at this batch")
    ap.add_argument("--stopped", action="store_true", help="with --run: the checkpoint named in the STOPPED file")
    ap.add_argument("--sampler-path", help="the checkpoint's Tinker sampler path, instead of --step or --stopped")
    ap.add_argument("--state-path", help="with --sampler-path and no --run: the checkpoint's saved training state")
    ap.add_argument("--base-model", default=MODEL)
    ap.add_argument("--dest", type=Path, required=True, help="the adapter folder to write; its name is the policy's")
    a = ap.parse_args(argv)
    run, batch = (a.run.resolve() if a.run is not None else None), None
    if run is not None and model_of(run) != a.base_model:
        raise SystemExit(f"{run} trained {model_of(run)!r}, not {a.base_model!r}")
    if a.sampler_path is None:
        if run is None or a.state_path is not None:
            raise SystemExit("give --run with --step or --stopped (and no --state-path), or --sampler-path with "
                             "--run or --state-path")
        ck = checkpoint(run, a.step, a.stopped)
        a.sampler_path, a.state_path, batch = ck["sampler_path"], ck["state_path"], ck["batch"]
    else:
        if a.step is not None or a.stopped or (run is None) == (a.state_path is None):
            raise SystemExit("--sampler-path goes with either --run (the run's checkpoints.jsonl names the saved "
                             "training state to download) or --state-path, and without --step and --stopped")
        if run is not None:
            ck = checkpoint_with(run, a.sampler_path)
            a.state_path, batch = ck["state_path"], ck["batch"]
    print(export(a.sampler_path, a.dest.resolve(), state_path=a.state_path, base_model=a.base_model, batch=batch))


if __name__ == "__main__":
    main()
