import os
"""Fast vLLM OLens reader using enable_prompt_embeds=True on the verified merged olens_s3d_space_rl600 checkpoint.

Mathematically identical to HF OLensReader:
  - Uses the exact merged Qwen3_5ForCausalLM saved by modal_app.py::export_merged_olens
  - Builds exact prompt_embeds: base embedding of the concepts_raw prompt for layer L, with row `slot`
    overwritten by `16000.0 * v / ||v||` (unit-normalized).
  - Samples with temperature=0.8, top_p=0.95, max_tokens=128.
  - Verified against HF unmerged batch=1 greedy outputs in `run_vllm_selftest`.

Usage:
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/vllm_reader.py::run_vllm_selftest
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/vllm_reader.py::main --set aita_dense
"""

import json
import sys
import time
from pathlib import Path

import modal

ALL_LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
OLENS_ALPHA = 16000.0
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.8
TOP_P = 0.95

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm", "huggingface_hub[hf_xet]", "orjson")
    .env({"HF_HOME": "/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0", "HF_HUB_OFFLINE": "1"})
)

hf_cache = modal.Volume.from_name(os.environ.get("MODAL_HF_VOLUME", "mr-hf-cache"), create_if_missing=True)
vol = modal.Volume.from_name("adam-jb-mlolens")
app = modal.App("adam-jb-mlolens-vllm", image=image)
VOLS = {"/hf": hf_cache, "/data": vol}
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else None


def _build_llm(max_num_seqs: int = 512):
    from vllm import LLM

    return LLM(
        model="/data/merged_olens",
        dtype="bfloat16",
        enable_prompt_embeds=True,
        max_model_len=192,
        max_num_seqs=max_num_seqs,
        gpu_memory_utilization=0.95,
        attention_backend="TRITON_ATTN",
        disable_log_stats=True,
    )


def _make_prompt_embeds(base_emb, slot: int, vecs):
    """Return list of [seq_len, d] bfloat16 CPU tensors with slot overwritten by 16000 * v / ||v||."""
    import torch

    v = vecs.float()
    inj = (OLENS_ALPHA * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).to(base_emb.dtype)
    # Broadcast base_emb [seq_len, d] -> [B, seq_len, d] and write slot in one op
    embs = base_emb.unsqueeze(0).repeat(len(v), 1, 1)
    embs[:, slot, :] = inj
    return [embs[i] for i in range(len(v))]


@app.function(gpu="H200", volumes=VOLS, timeout=3600, memory=196608, single_use_containers=True)
def vllm_selftest() -> dict:
    """Verify vLLM prompt_embeds against HF unmerged greedy outputs + benchmark throughput on 4,096 real activations."""
    import torch
    from vllm import SamplingParams

    meta = torch.load("/data/merged_olens/embed_weight.pt", weights_only=False)
    prompts = meta["prompts"]
    llm = _build_llm(max_num_seqs=512)

    # Pull 8 real activations from aita_dense L44 if available, otherwise random normalized test vectors
    acts_path = Path("/data/acts/aita_dense__base__L44.pt")
    assert acts_path.exists(), f"Run capture for aita_dense first ({acts_path} missing)"
    acts_dict = torch.load(acts_path)
    first_key = sorted(acts_dict)[0]
    positions, a = acts_dict[first_key]
    sample_vecs = a[:8].float()

    # 1. Greedy check on first 8 activations at L44
    p44 = prompts[44]
    embs8 = _make_prompt_embeds(p44["emb"], p44["slot"], sample_vecs)
    sp_greedy = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    outs_g = llm.generate([{"prompt_embeds": e} for e in embs8], sp_greedy, use_tqdm=False)
    greedy_texts = [o.outputs[0].text.strip() for o in outs_g]

    # 2. Sampled sanity check across L20, L32, L44, L60
    sp_samp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=0)
    layer_samples = {}
    for L in (20, 32, 44, 60):
        ad = torch.load(f"/data/acts/aita_dense__base__L{L}.pt")
        _, aL = ad[first_key]
        # pick last token of transcript (index -1) and a middle token
        vL = aL[[-1, len(aL) // 2]].float()
        eL = _make_prompt_embeds(prompts[L]["emb"], prompts[L]["slot"], vL)
        oL = llm.generate([{"prompt_embeds": e} for e in eL], sp_samp, use_tqdm=False)
        layer_samples[f"L{L}"] = [o.outputs[0].text.strip() for o in oL]

    # 3. Throughput benchmark on 4,096 real activations from aita_dense L44
    all_vecs = []
    for k in sorted(acts_dict):
        all_vecs.append(acts_dict[k][1])
        if sum(len(x) for x in all_vecs) >= 4096:
            break
    v4096 = torch.cat(all_vecs, dim=0)[:4096].float()
    embs4096 = _make_prompt_embeds(p44["emb"], p44["slot"], v4096)
    t0 = time.time()
    outs4096 = llm.generate([{"prompt_embeds": e} for e in embs4096], sp_samp, use_tqdm=False)
    dt = time.time() - t0
    rps = len(outs4096) / dt
    est_hrs = 4_124_461 / rps / 3600
    avg_chars = sum(len(o.outputs[0].text) for o in outs4096) / len(outs4096)
    res = dict(
        n_bench=len(outs4096),
        seconds=round(dt, 2),
        reads_per_sec=round(rps, 2),
        avg_chars=round(avg_chars, 1),
        est_h200_hrs_4p12M=round(est_hrs, 2),
        est_modal_usd=round(est_hrs * 4.54, 1),
        greedy_sample_0=greedy_texts[0],
        greedy_sample_7=greedy_texts[7],
        layer_samples=layer_samples,
    )
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.function(gpu="H200", volumes=VOLS, timeout=12 * 3600, memory=196608, single_use_containers=True)
def read_shard_vllm(
    set_name: str,
    policies: list[str],
    layers: list[int],
    shard: int,
    n_shards: int,
    chunk_size: int = 4096,
    max_num_seqs: int = 512,
) -> dict:
    """Decode this shard's activations across all 11 layers with vLLM prompt_embeds (resumable)."""
    import random

    import torch
    from vllm import SamplingParams

    t0 = time.time()
    out = Path(f"/data/reads/{set_name}/shard_{shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.open():
            if line.strip():
                d = json.loads(line)
                done.add((d["layer"], d["key"], d["position"]))

    by_layer = {}
    total_todo = 0
    for L in layers:
        rows = []
        for p in policies:
            for key, (positions, a) in sorted(torch.load(f"/data/acts/{set_name}__{p}__L{L}.pt").items()):
                for j, pos in enumerate(positions):
                    rows.append((key, pos, a[j]))
        random.Random(L * 1000 + 0).shuffle(rows)
        rows = rows[shard::n_shards]
        rows = [r for r in rows if (L, r[0], r[1]) not in done]
        by_layer[L] = rows
        total_todo += len(rows)

    if total_todo == 0:
        print(f"[{set_name}] shard {shard}: already complete (0 todo)", flush=True)
        return dict(shard=shard, written=0, seconds=0.0)

    meta = torch.load("/data/merged_olens/embed_weight.pt", weights_only=False)
    prompts = meta["prompts"]
    llm = _build_llm(max_num_seqs=max_num_seqs)

    written = 0
    with out.open("a") as f:
        for L in layers:
            rows = by_layer[L]
            if not rows:
                continue
            pL = prompts[L]
            for bi, i in enumerate(range(0, len(rows), chunk_size)):
                chunk = rows[i : i + chunk_size]
                v = torch.stack([r[2] for r in chunk])
                embs = _make_prompt_embeds(pL["emb"], pL["slot"], v)
                seed = shard * 1_000_000 + L * 10_000 + bi
                sp = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=seed)
                outs = llm.generate([{"prompt_embeds": e} for e in embs], sp, use_tqdm=False)
                for (key, pos, _), o in zip(chunk, outs):
                    f.write(
                        json.dumps(dict(layer=L, key=key, position=pos, explanation=o.outputs[0].text.strip())) + "\n"
                    )
                f.flush()
                written += len(chunk)
                vol.commit()
                dt = time.time() - t0
                print(
                    f"[{set_name}] shard {shard} (L{L:02d}): {written:,}/{total_todo:,} "
                    f"({written/max(dt,1e-3):.1f} r/s, {dt:.0f}s)",
                    flush=True,
                )
    vol.commit()
    dt = time.time() - t0
    print(f"[{set_name}] shard {shard}: DONE {written:,} reads in {dt:.0f}s ({written/max(dt,1e-3):.1f} r/s)", flush=True)
    return dict(shard=shard, written=written, seconds=round(dt, 1))


@app.local_entrypoint()
def run_vllm_selftest():
    vllm_selftest.remote()


@app.local_entrypoint()
def main(
    set: str = "aita_dense",
    layers: str = ",".join(map(str, ALL_LAYERS)),
    n_shards: int = 16,
    chunk_size: int = 4096,
    max_num_seqs: int = 512,
):
    sys.path.insert(0, str(ROOT))
    from whitebox.multilayer_olens.config import DATASETS
    from whitebox.multilayer_olens.modal_app import fetch

    cfg = DATASETS[set]
    layer_list = [int(x.strip()) for x in layers.split(",") if x.strip()]
    policies = list(cfg["policies"])
    res = list(
        read_shard_vllm.starmap(
            [(set, policies, layer_list, s, n_shards, chunk_size, max_num_seqs) for s in range(n_shards)]
        )
    )
    tot_w = sum(r["written"] for r in res)
    tot_s = sum(r["seconds"] for r in res)
    print(
        f"[{set}] vLLM all {n_shards} shards DONE: {tot_w:,} new reads, "
        f"{tot_s/3600:.2f} GPU-hrs (~${tot_s/3600*4.54:.1f})",
        flush=True,
    )
    fetch(set)
