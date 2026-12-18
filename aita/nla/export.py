"""Tinker final checkpoints of the policies the NLA reads -> PEFT LoRA adapters in ADAPTERS/<policy>/.

uv run --project aita python -m aita.nla.export

The cookbook's build_lora_adapter wants the base checkpoint on disk only for config.json and the weight names and
shapes, so we fetch config.json alone and read the safetensors headers remotely.

Qwen3.8 linear attention: Tinker trains separate in_proj_q/k/v LoRAs, but HF has one fused in_proj_qkv (rows
Q‖K‖V). fuse_split_qkv rewrites them as one exact rank-3r LoRA on in_proj_qkv: A = [A_q; A_k; A_v],
B = blockdiag(B_q, B_k, B_v), with rank_pattern / alpha_pattern keeping the scale alpha / r; the fused delta-W is
checked against the split one on every layer.
"""

import json
import os
from pathlib import Path

import torch
from dotenv import load_dotenv
from huggingface_hub import get_safetensors_metadata, snapshot_download
from safetensors.torch import load_file, save_file

from tinker_cookbook.weights import _adapter, download

from aita.config import ADAPTERS, MODEL, ROOT
from aita.evaluate import sampler_path
from aita.nla.items import POLICIES


def remote_shapes(repo: str) -> dict[str, tuple[int, ...]]:
    meta = get_safetensors_metadata(repo)
    return {name: tuple(t.shape) for f in meta.files_metadata.values() for name, t in f.tensors.items()}


def patch_base_model_access():
    repos: dict[str, str] = {}

    def resolve_model_dir(base_model: str) -> Path:
        d = Path(snapshot_download(repo_id=base_model, allow_patterns=["config.json"]))
        repos[str(d)] = base_model
        return d

    _adapter.resolve_model_dir = resolve_model_dir
    _adapter.get_model_state_shapes = lambda model_dir: remote_shapes(repos[str(model_dir)])
    _adapter.get_model_state_keys = lambda model_dir: set(remote_shapes(repos[str(model_dir)]))


def fuse_split_qkv(out: Path) -> int:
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
        A_f, B_f = torch.cat(A, 0).contiguous(), torch.block_diag(*B).contiguous()
        split_dw = torch.cat([b.float() @ a.float() for a, b in zip(A, B)], 0)
        assert torch.equal(B_f.float() @ A_f.float(), split_dw), f"fused delta-W differs at {pre}"
        w[f"{pre}.in_proj_qkv.lora_A.weight"], w[f"{pre}.in_proj_qkv.lora_B.weight"] = A_f, B_f
    save_file(w, str(path), metadata={"format": "pt"})
    cfg["target_modules"] = sorted(set(cfg["target_modules"]) - {"in_proj_q", "in_proj_k", "in_proj_v"} | {"in_proj_qkv"})
    cfg["rank_pattern"] = {**(cfg.get("rank_pattern") or {}), "in_proj_qkv": 3 * r}
    cfg["alpha_pattern"] = {**(cfg.get("alpha_pattern") or {}), "in_proj_qkv": 3 * alpha}  # same scale alpha / r
    cfg_path.write_text(json.dumps(cfg, indent=1))
    return len(prefixes)


def main():
    load_dotenv(ROOT / ".env")
    assert os.environ.get("TINKER_API_KEY")
    patch_base_model_access()
    for p in POLICIES:
        if p == "base":
            continue
        out = ADAPTERS / p
        if (out / "adapter_model.safetensors").exists():
            print(f"{out} exists")
            continue
        raw = Path(download(tinker_path=sampler_path(p), output_dir=str(ADAPTERS / f"{p}_tinker")))
        _adapter.build_lora_adapter(base_model=MODEL, adapter_path=str(raw), output_path=str(out))
        print(f"{p}: fused {fuse_split_qkv(out)} layers -> {out}")


if __name__ == "__main__":
    main()
