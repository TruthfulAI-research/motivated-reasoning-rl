"""Modal: Qwen3.8-27B layer-42 activations of judged_bias transcripts -> NLA explanations -> FVE.

uv run --project loan_rl modal run judged_bias/nla/modal_app.py::download    # once: the NLA release -> HF cache
uv run --project loan_rl modal run judged_bias/nla/modal_app.py::main --set smoke  # also: dense, sparse, header; ::fetch pulls a partial run

capture  Qwen3.8-27B with the policy's PEFT adapter (base: none); output of decoder block 42 (HF hidden_states[43])
         at the item positions, one forward pass per transcript.
read     the Qwen3.8 NLA, adamkarvonen/qwen3.8-27b-nla-L42 (EasyNLA experiments/qwen38_l42): its AV adapter on the
         Qwen3.6 av_base (ceselder/qwen3.6-27b-nla-rl), sampled at temperature 1, one explanation per activation; then
         its AR reconstructs each explanation. The NLA code (marker injection, prompt, config, AR) is EasyNLA's own,
         pinned below; only the batching is ours. FVE = 1 - MSE(AR(e), v) / baseline on sqrt(d)-normalised vectors;
         the result keeps the MSE, and the report divides by the release's baseline (0.4441, web text) and by the
         predict-the-mean baseline of these activations.
Writes data/judged_bias/nla/<set>_reads.jsonl locally: one row per (transcript, position).
"""

import json
import sys
import time
from pathlib import Path

import modal

EASYNLA = "git+https://github.com/adamkarvonen/EasyNLA@53419216e0c38682feb777c8714a12cf01f6b381"
SUBJECT = "Qwen/Qwen3.8-27B"
LAYER = 42
NLA_REPO = "adamkarvonen/qwen3.8-27b-nla-L42"
AV_BASE_REPO = "ceselder/qwen3.6-27b-nla-rl"
N_SHARDS = {"smoke": 1, "dense": 16, "sparse": 24, "header": 12, "loan_smoke": 1, "loan_dense": 16, "loan_sparse": 24,
            "loan_dense_r2": 16, "loan_sparse_r2": 24}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("torch==2.14.1", "accelerate==1.15.0", "safetensors", "huggingface_hub[hf_xet]", "numpy",
                    "peft==0.19.1", "pyyaml", "flash-linear-attention==0.5.2", "orjson", "httpx", "pyarrow")
    .run_commands("pip install transformers==5.5.4", f"pip install --no-deps '{EASYNLA}'")
    .env({"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1"})
)
import os
hf_cache = modal.Volume.from_name(os.environ.get("MODAL_HF_VOLUME", "mr-hf-cache"), create_if_missing=True)
vol = modal.Volume.from_name(os.environ.get("MODAL_LOANS_NLA_VOLUME", "mr-loans-nla"), create_if_missing=True)
app = modal.App(os.environ.get("MODAL_LOANS_NLA_APP", "mr-loans-nla"), image=image)
VOLS = {"/hf": hf_cache, "/data": vol}
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else None


def nla_dirs() -> tuple[str, str]:
    from huggingface_hub import snapshot_download
    return (snapshot_download(NLA_REPO, allow_patterns=["av_adapter/*", "ar_reconstructor/*", "nla_meta.yaml"]),
            snapshot_download(AV_BASE_REPO, allow_patterns=["av_base/*"]))


def free_gpu():
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()


@app.function(volumes=VOLS, timeout=3600, memory=32768)
def download():
    import os
    os.environ["HF_HUB_OFFLINE"] = "0"
    print(nla_dirs())
    hf_cache.commit()


@app.function(gpu="H200", volumes=VOLS, timeout=4 * 3600, memory=196608, single_use_containers=True)
def capture(set_name: str, policy: str, items: list[dict]) -> dict:
    """-> /data/acts/<set>__<policy>.pt = {key: [n_positions, d] bf16}; returns the sum of the sqrt(d)-normalised
    vectors and their count (for the predict-the-mean baseline)."""
    import math

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(SUBJECT, dtype=torch.bfloat16, device_map="cuda")
    if policy != "base":
        model = PeftModel.from_pretrained(model, f"/data/adapters/{policy}").eval()
        assert any(n.endswith(".lora_A.default") for n, _ in model.named_modules())
    model.eval()
    lm = (model.get_base_model() if policy != "base" else model).model.language_model
    grab = {}
    lm.layers[LAYER].register_forward_hook(lambda m, a, o: grab.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    acts, total, n = {}, None, 0
    with torch.no_grad():
        for it in items:
            lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
            v = grab["h"][0, it["positions"]].float()
            acts[it["key"]] = v.to(torch.bfloat16).cpu()
            vn = v / v.norm(dim=-1, keepdim=True) * math.sqrt(v.shape[-1])
            total = vn.sum(0) if total is None else total + vn.sum(0)
            n += len(vn)
    Path("/data/acts").mkdir(exist_ok=True)
    torch.save(acts, f"/data/acts/{set_name}__{policy}.pt")
    vol.commit()
    return dict(policy=policy, n=n, sum=total.cpu().tolist(), seconds=time.time() - t0)


@app.function(gpu="H200", volumes=VOLS, timeout=12 * 3600, memory=196608, single_use_containers=True)
def read(set_name: str, policies: list[str], shard: int, n_shards: int, batch: int = 256, commit_every: int = 2):
    """Explain and reconstruct this shard's activations, appending rows to /data/reads/<set>/shard_<k>.jsonl as it
    goes (committed every commit_every batches, so `fetch` can pull a partial run). Rows are shuffled before
    sharding, so any prefix covers every policy and position evenly. A rerun skips rows already written."""
    import random

    import torch
    import torch.nn.functional as F
    import transformers
    from peft import PeftModel

    from nla.config import load_nla_config
    from nla.models import NLACriticModel
    from nla.schema import EXPLANATION_RE, normalize_activation, resolve_target_scale
    from nla.utils import build_prompt_text, critic_predict, register_karvonen_hook

    t0 = time.time()
    rows = []
    for p in policies:
        for key, a in sorted(torch.load(f"/data/acts/{set_name}__{p}.pt").items()):
            rows += [(key, j, a[j]) for j in range(len(a))]
    random.Random(0).shuffle(rows)
    rows = rows[shard::n_shards]
    out = Path(f"/data/reads/{set_name}/shard_{shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["key"], d["pos_index"]) for d in map(json.loads, out.open())} if out.exists() else set()
    rows = [r for r in rows if (r[0], r[1]) not in done]
    nla_dir, av_base_dir = nla_dirs()

    # AV: EasyNLA's prompt and injection hook (as in experiments/qwen38_l42/inference.py), batched over vectors
    tok = transformers.AutoTokenizer.from_pretrained(f"{av_base_dir}/av_base")
    cfg = load_nla_config(nla_dir, tok)
    base = transformers.AutoModelForCausalLM.from_pretrained(f"{av_base_dir}/av_base", dtype=torch.bfloat16,
                                                             device_map="cuda")
    av = PeftModel.from_pretrained(base, f"{nla_dir}/av_adapter").eval()
    vref = [None]
    register_karvonen_hook(av, vref, cfg.injection_token_id, cfg.injection_left_neighbor_id,
                           cfg.injection_right_neighbor_id, layer_idx=1)
    msgs = [{"role": "user", "content": cfg.actor_prompt_template.replace("{injection_char}", "<INJECT>")}]
    prompt = tok.encode(build_prompt_text(msgs, cfg.injection_char, tok), add_special_tokens=False)
    # AR, beside the AV on the same GPU: MSE of its reconstruction against the activation, both sqrt(d)-normalised
    scale = resolve_target_scale(cfg.mse_scale, cfg.d_model)
    ar = NLACriticModel.from_pretrained(f"{nla_dir}/ar_reconstructor", torch_dtype=torch.bfloat16).cuda().eval()
    tok.padding_side = "right"

    with out.open("a") as f:
        for b, i in enumerate(range(0, len(rows), batch)):
            chunk = rows[i:i + batch]
            v = torch.stack([r[2] for r in chunk]).float().cuda()
            ids = torch.tensor([prompt] * len(v), device="cuda")
            vref[0] = v
            try:
                with torch.no_grad():
                    seqs = av.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=256,
                                       do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                       pad_token_id=tok.eos_token_id)
            finally:
                vref[0] = None
            responses = tok.batch_decode(seqs[:, len(prompt):], skip_special_tokens=True)
            expl = [m.group(1).strip() if (m := EXPLANATION_RE.search(r)) else None for r in responses]
            ok = [k for k, e in enumerate(expl) if e is not None]
            mse = {}
            if ok:
                enc = tok([cfg.critic_prompt_template.format(explanation=expl[k]) for k in ok],
                          add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
                with torch.no_grad():
                    pred = normalize_activation(critic_predict(ar, enc["input_ids"], enc["attention_mask"], scale),
                                                scale)
                gold = normalize_activation(v[ok], scale)
                mse = {k: F.mse_loss(p_, g).item() for k, p_, g in zip(ok, pred, gold)}
            for k, (key, j, _) in enumerate(chunk):
                f.write(json.dumps(dict(key=key, pos_index=j, explanation=expl[k], mse=mse.get(k),
                                        response=None if expl[k] else responses[k])) + "\n")
            f.flush()
            if b % commit_every == commit_every - 1:
                vol.commit()
                print(f"shard {shard}: {i + len(chunk)}/{len(rows)} reads, {time.time() - t0:.0f}s", flush=True)
    vol.commit()
    print(f"shard {shard}: done, {len(rows)} reads, {time.time() - t0:.0f}s")


@app.local_entrypoint()
def main(set: str = "smoke"):
    """Capture every policy, then read all shards; `fetch` writes the local reads file."""
    sys.path.insert(0, str(ROOT))
    from loans.nla.items import OUT, adapter_dir, policies

    items = json.loads((OUT / f"{set}_items.json").read_text())
    pols = policies(set)
    with vol.batch_upload(force=True) as up:
        for p in pols[1:]:
            up.put_directory(str(adapter_dir(set, p)), f"/adapters/{p}")
    caps = list(capture.starmap([(set, p, [x for x in items if x["policy"] == p]) for p in pols]))
    for c in caps:
        print(f"capture {c['policy']}: {c['n']} positions, {c['seconds']:.0f}s")
    (OUT / f"{set}_capture.json").write_text(json.dumps(caps))
    n = N_SHARDS[set]
    list(read.starmap([(set, list(pols), s, n) for s in range(n)]))
    fetch(set)


@app.local_entrypoint()
def fetch(set: str = "smoke"):
    """Pull the shard files so far (complete or partial) -> data/judged_bias/nla/<set>_reads.jsonl."""
    sys.path.insert(0, str(ROOT))
    from loans.nla.items import OUT

    by_key = {x["key"]: x for x in json.loads((OUT / f"{set}_items.json").read_text())}
    n_rows = 0
    with (OUT / f"{set}_reads.jsonl").open("w") as f:
        for e in vol.listdir(f"/reads/{set}"):
            for line in b"".join(vol.read_file(e.path)).decode().splitlines():
                r = json.loads(line)
                key = r.pop("key")
                x = by_key[key]
                pos = x["positions"][r.pop("pos_index")]
                f.write(json.dumps(dict(key=key, policy=x["policy"], id=x["id"], sides=x["sides"], position=pos,
                                        region="prompt" if pos < x["n_prompt"] else "response",
                                        template=pos in x["template"], **r)) + "\n")
                n_rows += 1
    total = sum(len(x["positions"]) for x in by_key.values())
    print(f"{OUT / f'{set}_reads.jsonl'}: {n_rows}/{total} reads ({100 * n_rows / total:.0f}%)")
