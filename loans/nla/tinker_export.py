"""Download Tinker checkpoints and convert them to PEFT LoRA adapters (for vLLM / HF + PEFT).

uv run python export.py --run adam-loan-qwen3-8b             # every 25th step + the final checkpoint
uv run python export.py --run adam-loan-qwen3-8b --steps 10   # specific steps

Adapters land in data/loan_rl/adapters/<run>/step_<n>/ (PEFT format), raw Tinker downloads in .../tinker_step_<n>/.
The cookbook's build_lora_adapter wants the full base checkpoint on disk only to read config.json and the weight
names/shapes from safetensors headers. The local disk can't hold Qwen3.6-27B, so we fetch config.json alone and
read the headers remotely (huggingface_hub.get_safetensors_metadata).

Qwen3.5/3.6 linear attention: Tinker trains separate in_proj_q/k/v LoRAs, but HF and vLLM have one fused
in_proj_qkv (rows Q‖K‖V), and the cookbook exports the split names, which vLLM rejects. fuse_split_qkv() rewrites
them as one exact rank-3r LoRA on in_proj_qkv: A = [A_q; A_k; A_v], B = blockdiag(B_q, B_k, B_v), with
rank_pattern / alpha_pattern keeping the scale alpha/r. The fused delta-W is checked against the split one on every
layer before the split file is replaced (the raw Tinker download in tinker_step_<n>/ keeps the original).
"""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import get_safetensors_metadata, snapshot_download
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tinker_cookbook.weights import _adapter, download

from loans.paths import DATA, RESULTS, ROOT

ADAPTERS = DATA / "adapters"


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
        split_dw = torch.cat([b.float() @ a.float() for a, b in zip(A, B)], 0)
        assert torch.equal(B_f.float() @ A_f.float(), split_dw), f"fused delta-W differs at {pre}"
        w[f"{pre}.in_proj_qkv.lora_A.weight"], w[f"{pre}.in_proj_qkv.lora_B.weight"] = A_f, B_f
    save_file(w, str(out / "adapter_model.fused.tmp"), metadata={"format": "pt"})
    (out / "adapter_model.fused.tmp").replace(path)
    cfg["target_modules"] = sorted(set(cfg["target_modules"]) - {"in_proj_q", "in_proj_k", "in_proj_v"} | {"in_proj_qkv"})
    cfg["rank_pattern"] = {**(cfg.get("rank_pattern") or {}), "in_proj_qkv": 3 * r}
    cfg["alpha_pattern"] = {**(cfg.get("alpha_pattern") or {}), "in_proj_qkv": 3 * alpha}  # same scale alpha / r
    cfg_path.write_text(json.dumps(cfg, indent=1))
    return len(prefixes)


def checkpoints(run: str) -> list[dict]:
    path = RESULTS / run / "checkpoints.jsonl"
    return [json.loads(l) for l in path.read_text().splitlines() if "sampler_path" in l]


def export_step(run: str, model: str, ckpt: dict) -> Path:
    step = ckpt["batch"]
    out = ADAPTERS / run / f"step_{step}"
    if (out / "adapter_model.safetensors").exists():
        fuse_split_qkv(out)  # no-op if already fused
        return out
    raw = ADAPTERS / run / f"tinker_step_{step}"
    if not (raw / "adapter_model.safetensors").exists():
        raw_dir = download(tinker_path=ckpt["sampler_path"], output_dir=str(raw))
        raw = Path(raw_dir)
    _adapter.build_lora_adapter(base_model=model, adapter_path=str(raw), output_path=str(out))
    n_fused = fuse_split_qkv(out)
    with safe_open(str(out / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    cfg = json.loads((out / "adapter_config.json").read_text())
    modules = sorted({k.split(".lora_")[0].split(".")[-1] for k in keys})
    summary = dict(step=step, sampler_path=ckpt["sampler_path"], n_tensors=len(keys), modules=modules, qkv_fused_layers=n_fused,
                   r=cfg.get("r"), lora_alpha=cfg.get("lora_alpha"), target_modules=cfg.get("target_modules"))
    (out / "export_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, nargs="*", help="default: every 25th step + the final checkpoint")
    a = ap.parse_args()
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    model = json.loads((RESULTS / a.run / "launch.json").read_text())["model"]
    patch_base_model_access()
    ckpts = checkpoints(a.run)
    if a.steps:
        chosen = [c for c in ckpts if c["batch"] in a.steps]
    else:
        last = max(c["batch"] for c in ckpts)
        chosen = [c for c in ckpts if c["batch"] % 25 == 0 or c["batch"] == last]
    for c in chosen:
        print(f"{a.run} step {c['batch']} -> {export_step(a.run, model, c)}")


if __name__ == "__main__":
    main()
