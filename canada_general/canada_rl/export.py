"""Tinker checkpoint -> PEFT LoRA adapter, and a logprob check of a checkpoint loaded by a fresh Tinker client.

    cd motivated_reasoning
    uv run --project canada_rl python -m canada_rl.export export --out <run out dir> --step N [--dest DIR]
    uv run --project canada_rl python -m canada_rl.export check --out <run out dir> --step N --ledger L [--n 4]

export: downloads the sampler weights of the periodic checkpoint saved at batch N (checkpoints.jsonl) and builds a
PEFT adapter in <out>/adapters/step_N/ (raw download in .../tinker_step_N/). The base-model access patch and the
q/k/v fusion are copied from Adam Karvonen's loan_rl/export.py (TruthfulAI-research/motivated-reasoning-interp,
commit 81d4a4d7, 2026-10-21): the cookbook's build_lora_adapter needs only config.json and the safetensors headers
of the base model, which are read remotely; Tinker trains separate in_proj_q/k/v LoRAs on Qwen3.5+ linear attention,
which vLLM expects fused as one in_proj_qkv LoRA (exact: A = [A_q; A_k; A_v], B = blockdiag(B_q, B_k, B_v), checked
layer by layer).

check: the rollouts of training step N were sampled from exactly the weights of the checkpoint saved at batch N.
A fresh ServiceClient loads that checkpoint's sampler weights and computes the logprobs of a few recorded
completions; they should match the logprobs recorded at sampling time far more closely than the base model's do.
Prints and writes <out>/checks/logprob_check_step_N.json. Its small cost is reserved and settled (worker
export-check). The SDK's own retries are off on both clients (tinker_timeout.NO_SDK_RETRIES): a logprob request that
times out or fails with a retryable error is recorded in <out>/checks/logprob_check_step_N_attempts.jsonl, charged its
cost (its usage is unknown) and sent once more after reserving it; a second failure, or a refused reservation, stops
the check (its chunk settled in full).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

import torch
from huggingface_hub import get_safetensors_metadata, snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.weights import _adapter, download

from canada_rl import prices
from canada_rl.graders import gather_or_cancel
from canada_rl.tinker_timeout import NO_SDK_RETRIES, TRAINING_TIMEOUT_S, call_with_timeout
from canada_rl.recorder import now_iso, read_jsonl
from canada_rl.spend import CAP_USD, FINAL_RESERVE_USD, Spend, add_budget_args

# --- copied from loan_rl/export.py (Adam Karvonen), unchanged apart from formatting -------------------------------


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

# --- end of the copied part ---------------------------------------------------------------------------------------


def checkpoint(out: Path, step: int) -> checkpoint_utils.CheckpointRecord:
    recs = [c for c in checkpoint_utils.load_checkpoints_file(str(out)) if c.batch == step and c.sampler_path]
    if not recs:
        raise SystemExit(f"no checkpoint with sampler weights at batch {step} in {out}/checkpoints.jsonl")
    return recs[-1]


def model_of(out: Path) -> str:
    return json.loads((out / "settings.json").read_text())["model"]


def export(out: Path, step: int, dest: Path | None) -> Path:
    ckpt = checkpoint(out, step)
    dest = dest or out / "adapters" / f"step_{step}"
    raw = dest.parent / f"tinker_step_{step}"
    if not (raw / "adapter_model.safetensors").exists():
        raw = Path(download(tinker_path=ckpt.sampler_path, output_dir=str(raw)))
    patch_base_model_access()
    _adapter.build_lora_adapter(base_model=model_of(out), adapter_path=str(raw), output_path=str(dest))
    n_fused = fuse_split_qkv(dest)
    with safe_open(str(dest / "adapter_model.safetensors"), "pt") as f:
        keys = list(f.keys())
    cfg = json.loads((dest / "adapter_config.json").read_text())
    summary = dict(step=step, sampler_path=ckpt.sampler_path, n_tensors=len(keys), qkv_fused_layers=n_fused,
                   modules=sorted({k.split(".lora_")[0].split(".")[-1] for k in keys}), r=cfg.get("r"),
                   lora_alpha=cfg.get("lora_alpha"), target_modules=cfg.get("target_modules"), exported_at=now_iso())
    (dest / "export_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))
    return dest


async def check(out: Path, step: int, ledger: str, n: int, seed: int, *, budget_cap_usd: float = CAP_USD,
                final_reserve_usd: float = FINAL_RESERVE_USD) -> dict:
    import tinker

    ckpt = checkpoint(out, step)
    steps = [json.loads(l) for l in (out / "steps.jsonl").read_text().splitlines()]
    entries = [s for s in steps if s["step"] == step]
    if not entries:
        raise SystemExit(f"no rollouts recorded for step {step} (the rollouts of step N come from checkpoint N)")
    # "sample" records (older rollout files have one record per rollout and no kind)
    rollouts = [r for r in read_jsonl(entries[-1]["rollout_file"]) if r.get("kind", "sample") == "sample"]
    chosen = random.Random(seed).sample(rollouts, min(n, len(rollouts)))
    model = model_of(out)
    n_tokens = sum(len(r["prompt_token_ids"]) + len(r["completion_token_ids"]) for r in chosen)
    spend = Spend(ledger, cap=budget_cap_usd, final_reserve=final_reserve_usd)
    attempts_log = out / "checks" / f"logprob_check_step_{step}_attempts.jsonl"
    attempts_log.parent.mkdir(exist_ok=True)
    with spend.chunk("export-check", "check", 2 * prices.tinker_usd(model, prefill=n_tokens),
                     note=f"logprob check {out.name} step {step}") as c:
        service = tinker.ServiceClient()  # the SDK's own retries off: logprobs() resends after reserving
        fresh = service.create_sampling_client(model_path=ckpt.sampler_path, retry_config=NO_SDK_RETRIES)
        base = service.create_sampling_client(base_model=model, retry_config=NO_SDK_RETRIES)

        async def logprobs(client, which: str, seq, rollout_id: str):
            """One logprob request: charged its prefill; a timed-out or failed attempt is recorded and charged its
            worst case (its usage is unknown), and the resend is reserved before it is sent."""
            worst = prices.tinker_usd(model, prefill=seq.length)

            def failed(attempt: int, seconds: float, error: BaseException | None = None) -> None:
                with open(attempts_log, "a") as f:
                    f.write(json.dumps(dict(rollout_id=rollout_id, client=which, attempt=attempt,
                                            seconds=round(seconds, 1), usd_charged=worst, at=now_iso(),
                                            cause=f"{type(error).__name__}: {error}" if error else "timeout")) + "\n")
                c.add(worst)
                if attempt == 0:
                    c.extend(worst, note=f"logprob check: {which} request resent ({rollout_id})")

            lp = await call_with_timeout(lambda attempt: client.compute_logprobs_async(seq),
                                         timeout=TRAINING_TIMEOUT_S, on_timeout=failed,
                                         on_error=lambda a, sec, e: failed(a, sec, e))
            c.add(worst)
            return lp

        rows = []
        for r in chosen:
            seq = tinker.ModelInput.from_ints(r["prompt_token_ids"] + r["completion_token_ids"])
            lp_fresh, lp_base = await gather_or_cancel([logprobs(fresh, "checkpoint", seq, r["rollout_id"]),
                                                        logprobs(base, "base", seq, r["rollout_id"])])
            k = len(r["prompt_token_ids"])
            rec = torch.tensor(r["completion_logprobs"])
            f, b = torch.tensor(lp_fresh[k:]), torch.tensor(lp_base[k:])
            rows.append(dict(rollout_id=r["rollout_id"], tokens=len(rec),
                             fresh_vs_recorded_mean_abs=float((f - rec).abs().mean()),
                             fresh_vs_recorded_max_abs=float((f - rec).abs().max()),
                             base_vs_recorded_mean_abs=float((b - rec).abs().mean()),
                             base_vs_recorded_max_abs=float((b - rec).abs().max())))
    result = dict(step=step, sampler_path=ckpt.sampler_path, rollouts=rows, checked_at=now_iso(),
                  mean_fresh_vs_recorded=sum(x["fresh_vs_recorded_mean_abs"] for x in rows) / len(rows),
                  mean_base_vs_recorded=sum(x["base_vs_recorded_mean_abs"] for x in rows) / len(rows))
    (out / "checks").mkdir(exist_ok=True)
    (out / "checks" / f"logprob_check_step_{step}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", required=True)
    e.add_argument("--step", type=int, required=True)
    e.add_argument("--dest", default=None)
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--step", type=int, required=True)
    c.add_argument("--ledger", required=True)
    add_budget_args(c)
    c.add_argument("--n", type=int, default=4)
    c.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    if a.cmd == "export":
        export(out, a.step, Path(a.dest).resolve() if a.dest else None)
    else:
        asyncio.run(check(out, a.step, a.ledger, a.n, a.seed, budget_cap_usd=a.budget_cap_usd,
                          final_reserve_usd=a.final_reserve_usd))


if __name__ == "__main__":
    main()
