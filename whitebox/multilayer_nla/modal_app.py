"""Modal: Qwen3.8-27B multi-layer activations (L8, 20, 32, 42, 52) -> all-layer NLA explanations -> FVE.

Uses camila-blank/qwen3.6-27b-all-layer-nla-rl2000 (EasyNLA, all 64 layers 0..63, RL step 2000) cross-model on
Qwen/Qwen3.8-27B + the AITA policy adapters (base, judge_27b, verdict_only).

IMPORTANT: Always captures and reads EVERY token in dense/sparse (including all system-prompt tokens pos < 120).

Usage (from repo root):
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::download
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::selftest
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::main --set header --layers 8,20,32,42,52
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::main --set dense  --layers 8,20,32,42,52
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_nla/modal_app.py::main --set sparse --layers 8,20,32,42,52

Writes local outputs under data/multilayer_nla/:
  <set>_items.json     canonical items (all positions, including system prompt)
  <set>_capture.json   per-(policy, layer) vector counts & sum of sqrt(d)-normalised vectors (for FVE baselines)
  <set>_reads.jsonl    one row per (layer, transcript, position) with explanation, mse, mse_shuf
"""

import json
import time
from pathlib import Path

import modal

EASYNLA = "git+https://github.com/adamkarvonen/EasyNLA@53419216e0c38682feb777c8714a12cf01f6b381"
SUBJECT = "Qwen/Qwen3.8-27B"
AV_BASE = "Qwen/Qwen3.6-27B"
NLA_REPO = "camila-blank/qwen3.6-27b-all-layer-nla-rl2000"
NLA_REV = "8be9f130f829f60be88437196b6d7db9a0d6c6f9"  # pinned 2026-11-04
DEFAULT_LAYERS = (8, 16, 24, 32, 42)
POLICIES = ("base", "judge_27b", "verdict_only")

N_SHARDS = {"smoke": 2, "header": 24, "dense": 32, "sparse": 48}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.14.1",
        "accelerate==1.15.0",
        "safetensors",
        "huggingface_hub[hf_xet]",
        "numpy",
        "peft>=0.21.2",
        "pyyaml",
        "flash-linear-attention==0.5.2",
        "orjson",
        "httpx",
        "pyarrow",
    )
    .run_commands("pip uninstall -y kernels", "pip install transformers==5.5.4", f"pip install --no-deps '{EASYNLA}'")
    .env({"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1"})
)

import os
hf_cache = modal.Volume.from_name(os.environ.get("MODAL_HF_VOLUME", "mr-hf-cache"), create_if_missing=True)
vol = modal.Volume.from_name(os.environ.get("MODAL_MLNLA_VOLUME", "mr-mlnla"), create_if_missing=True)
app = modal.App(os.environ.get("MODAL_MLNLA_APP", "mr-mlnla"), image=image)
VOLS = {"/hf": hf_cache, "/data": vol}
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else None


def _parse_layers(layers_csv: str) -> list[int]:
    return [int(x.strip()) for x in layers_csv.split(",") if x.strip()]


def _nla_dir() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        NLA_REPO,
        revision=NLA_REV,
        allow_patterns=["av/adapter_*", "ar/*", "nla_meta.yaml", "run_config.yaml"],
    )


def _load_qwen36_text_causal_lm(device: str = "cuda"):
    """Load Qwen/Qwen3.6-27B and unwrap to text-only Qwen3_5ForCausalLM (model.layers.* + lm_head)
    so camila-blank's AV LoRA (base_model.model.model.layers.*) loads with 0 missing/unexpected keys."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    vlm = AutoModelForImageTextToText.from_pretrained(AV_BASE, dtype=torch.bfloat16, device_map=device)
    text_cfg = vlm.config.text_config
    with torch.device("meta"):
        wrapper = AutoModelForCausalLM.from_config(text_cfg)
    wrapper.model = vlm.model.language_model
    wrapper.lm_head = vlm.lm_head
    del vlm
    gc.collect()
    torch.cuda.empty_cache()
    wrapper.eval()
    return wrapper


def _load_av_and_ar(nla_dir: str):
    """Load AV (Qwen3.6 text-only + LoRA + karvonen hook), AR (64-block critic + value_head), tokenizer & meta."""
    import torch
    import transformers
    import yaml
    from peft import PeftModel
    from safetensors import safe_open

    from nla.models import NLACriticModel
    from nla.utils import register_karvonen_hook

    meta = yaml.safe_load((Path(nla_dir) / "nla_meta.yaml").read_text())
    tok = transformers.AutoTokenizer.from_pretrained(AV_BASE)
    tok.padding_side = "right"

    base = _load_qwen36_text_causal_lm("cuda")
    av = PeftModel.from_pretrained(base, f"{nla_dir}/av").eval()

    with safe_open(f"{nla_dir}/av/adapter_model.safetensors", framework="pt") as sf:
        expected_n = len(sf.keys())
    loaded_lora = [n for n, _ in av.named_parameters() if ".lora_" in n]
    assert len(loaded_lora) == expected_n, f"AV LoRA mismatch: loaded {len(loaded_lora)}, expected {expected_n}"
    sample_b_norm = sum(p.float().norm().item() for n, p in av.named_parameters() if ".lora_B." in n)
    assert sample_b_norm > 1.0, f"AV lora_B norm suspiciously small: {sample_b_norm}"

    tok_cfg = meta["tokens"]
    vref = [None]
    register_karvonen_hook(
        av,
        vref,
        tok_cfg["injection_token_id"],
        tok_cfg["injection_left_neighbor_id"],
        tok_cfg["injection_right_neighbor_id"],
        layer_idx=1,
    )

    ar = NLACriticModel.from_pretrained(f"{nla_dir}/ar", torch_dtype=torch.bfloat16).cuda().eval()
    assert len(ar.backbone.model.layers) == 64, f"AR expected 64 layers, got {len(ar.backbone.model.layers)}"
    vh_norm = ar.value_head.weight.float().norm().item()
    assert vh_norm > 1.0, f"AR value_head norm suspiciously small: {vh_norm}"
    return av, ar, vref, tok, meta


def _build_layer_prompt(tok, meta: dict, layer: int) -> list[int]:
    from nla.injection import marker_well_formed
    from nla.utils import build_prompt_text

    tok_cfg = meta["tokens"]
    actor_tpl = meta["prompt_templates"]["actor"]
    content = actor_tpl.replace("{layer}", str(layer)).replace("{injection_char}", "<INJECT>")
    text = build_prompt_text([{"role": "user", "content": content}], tok_cfg["injection_char"], tok)
    ids = tok.encode(text, add_special_tokens=False)
    assert marker_well_formed(
        ids,
        tok_cfg["injection_token_id"],
        tok_cfg["injection_left_neighbor_id"],
        tok_cfg["injection_right_neighbor_id"],
    ), f"Marker check failed for layer {layer}!"
    return ids


@app.function(volumes=VOLS, timeout=3600, memory=32768, env={"HF_HUB_OFFLINE": "0"})
def download():
    from huggingface_hub import snapshot_download

    p_nla = _nla_dir()
    p_base = snapshot_download(AV_BASE)
    p_subj = snapshot_download(SUBJECT)
    print("Downloaded:", p_nla, p_base, p_subj)
    hf_cache.commit()


@app.function(gpu="H200", volumes=VOLS, timeout=1800, memory=196608, single_use_containers=True)
def selftest(layers_csv: str = "8,16,24,32,42"):
    """Verify AV & AR loading, Karvonen injection, and cross-model Qwen3.6 vs Qwen3.8 FVE across all target layers."""
    import gc
    import math

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from nla.schema import EXPLANATION_RE, normalize_activation
    from nla.utils import critic_predict

    layers = _parse_layers(layers_csv)
    texts = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
        "In Python, a dictionary maps hashable keys to arbitrary values in average O(1) lookup time.",
        "My brother refused to apologize after breaking my laptop, even though everyone told him he was wrong.",
        "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight energy.",
    ]

    def grab_acts(model_id: str) -> dict[int, torch.Tensor]:
        tok = AutoTokenizer.from_pretrained(model_id)
        m = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
        lm = m.model.language_model
        buf = {}
        handles = [
            lm.layers[L].register_forward_hook(
                lambda mod, inp, out, L=L: buf.__setitem__(L, (out[0] if isinstance(out, tuple) else out).detach())
            )
            for L in layers
        ]
        by_l = {L: [] for L in layers}
        with torch.no_grad():
            for t in texts:
                ids = tok(t, return_tensors="pt").input_ids.to("cuda")
                lm(input_ids=ids, use_cache=False)
                pos = list(range(max(1, ids.shape[1] - 8), ids.shape[1]))
                for L in layers:
                    by_l[L].append(buf[L][0, pos].float().cpu())
        for h in handles:
            h.remove()
        del m, lm
        gc.collect()
        torch.cuda.empty_cache()
        return {L: torch.cat(by_l[L], dim=0) for L in layers}

    acts36 = grab_acts(AV_BASE)
    acts38 = grab_acts(SUBJECT)

    nla_dir = _nla_dir()
    av, ar, vref, tok, meta = _load_av_and_ar(nla_dir)
    scale = math.sqrt(meta["extraction"]["d_model"])
    critic_tpl = meta["prompt_templates"]["critic"]

    report = {}
    for label, acts in [("Qwen3.6-in-dist", acts36), ("Qwen3.8-cross-model", acts38)]:
        print(f"\n================ {label} ================")
        report[label] = {}
        for L in layers:
            v = acts[L].cuda()
            prompt = _build_layer_prompt(tok, meta, L)
            ids = torch.tensor([prompt] * len(v), device="cuda")
            vref[0] = v
            try:
                with torch.no_grad():
                    seqs = av.generate(
                        input_ids=ids,
                        attention_mask=torch.ones_like(ids),
                        max_new_tokens=200,
                        do_sample=True,
                        temperature=1.0,
                        top_p=1.0,
                        top_k=0,
                        pad_token_id=tok.eos_token_id,
                    )
            finally:
                vref[0] = None
            resps = tok.batch_decode(seqs[:, len(prompt) :], skip_special_tokens=True)
            expls = [m.group(1).strip() if (m := EXPLANATION_RE.search(r)) else None for r in resps]
            ok = [k for k, e in enumerate(expls) if e is not None]
            gold = normalize_activation(v[ok], scale)
            mu = gold.mean(0, keepdim=True)
            base_raw = ((gold - mu) ** 2).mean().item()
            base_mn = ((gold - normalize_activation(mu, scale)) ** 2).mean().item()

            enc = tok(
                [critic_tpl.format(layer=L, explanation=expls[k]) for k in ok],
                add_special_tokens=False,
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            with torch.no_grad():
                pred = normalize_activation(critic_predict(ar, enc["input_ids"], enc["attention_mask"], scale), scale)
            mse = F.mse_loss(pred, gold).item()
            mse_shuf = F.mse_loss(pred, torch.roll(gold, shifts=1, dims=0)).item()
            fve_raw = 1.0 - mse / base_raw
            fve_mn = 1.0 - mse / base_mn
            fve_shuf = 1.0 - mse_shuf / base_raw
            print(
                f"L{L:02d}: parsed {len(ok)}/{len(v)} | mse={mse:.4f} (shuf={mse_shuf:.4f}, mean_raw={base_raw:.4f}) "
                f"| FVE_raw={100*fve_raw:.1f}% (mn={100*fve_mn:.1f}%, shuf={100*fve_shuf:.1f}%)"
            )
            print(f"     sample[-1]: {(expls[-1] or resps[-1])[:160]!r}")
            report[label][L] = dict(parsed=len(ok), total=len(v), mse=mse, mse_shuf=mse_shuf, fve_raw=fve_raw)
    return report


@app.function(gpu="H200", volumes=VOLS, timeout=4 * 3600, memory=196608, single_use_containers=True)
def capture(set_name: str, policy: str, items: list[dict], layers: list[int]) -> dict:
    """Capture ALL target layers in one forward pass per transcript.
    Writes /data/acts_v2/<set>__<policy>__L<L>.pt = {key: (positions, [n_positions, d] bf16)} for each layer L.
    Returns per-layer vector counts and sum of sqrt(d)-normalised vectors (for FVE predict-the-mean baseline)."""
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
    handles = [
        lm.layers[L].register_forward_hook(
            lambda m, a, o, L=L: grab.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for L in layers
    ]

    acts = {L: {} for L in layers}
    totals = {L: None for L in layers}
    n = 0
    with torch.no_grad():
        for it in items:
            lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
            pos = it["positions"]
            for L in layers:
                v = grab[L][0, pos].float()
                acts[L][it["key"]] = (pos, v.to(torch.bfloat16).cpu())
                vn = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12) * math.sqrt(v.shape[-1])
                totals[L] = vn.sum(0) if totals[L] is None else totals[L] + vn.sum(0)
            n += len(pos)
    for h in handles:
        h.remove()

    Path("/data/acts_v2").mkdir(exist_ok=True)
    for L in layers:
        torch.save(acts[L], f"/data/acts_v2/{set_name}__{policy}__L{L}.pt")
    vol.commit()
    return dict(
        policy=policy,
        n=n,
        layers={str(L): totals[L].cpu().tolist() for L in layers},
        seconds=time.time() - t0,
    )


@app.function(gpu="H200", volumes=VOLS, timeout=12 * 3600, memory=196608, single_use_containers=True)
def read(
    set_name: str,
    policies: list[str],
    layers: list[int],
    shard: int,
    n_shards: int,
    read_tag: str = "",
    max_pos: int | None = None,
    batch: int = 128,
    commit_every: int = 4,
):
    """Explain & reconstruct this shard's activations across all target layers, storing true token `position`.
    Groups by layer inside the shard so every AV batch has an identical prompt length (no prefill padding).
    If max_pos is set (e.g. 120 to backfill system-prompt tokens only), only positions < max_pos are read."""
    import math
    import random

    import torch
    import torch.nn.functional as F

    from nla.schema import EXPLANATION_RE, normalize_activation
    from nla.utils import critic_predict

    t0 = time.time()
    out = Path(f"/data/reads_v2/{set_name}{read_tag}/shard_{shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["layer"], d["key"], d["position"]) for d in map(json.loads, out.open())} if out.exists() else set()

    by_layer = {}
    total_todo = 0
    for L in layers:
        rows = []
        for p in policies:
            for key, (positions, a) in sorted(torch.load(f"/data/acts_v2/{set_name}__{p}__L{L}.pt").items()):
                for j, pos in enumerate(positions):
                    if max_pos is not None and pos >= max_pos:
                        continue
                    rows.append((key, pos, a[j]))
        random.Random(L * 1000 + 0).shuffle(rows)
        rows = rows[shard::n_shards]
        rows = [r for r in rows if (L, r[0], r[1]) not in done]
        by_layer[L] = rows
        total_todo += len(rows)

    if total_todo == 0:
        print(f"shard {shard}: already complete (0 todo)")
        return

    nla_dir = _nla_dir()
    av, ar, vref, tok, meta = _load_av_and_ar(nla_dir)
    scale = math.sqrt(meta["extraction"]["d_model"])
    critic_tpl = meta["prompt_templates"]["critic"]

    written = 0
    batches = 0
    with out.open("a") as f:
        for L in layers:
            rows = by_layer[L]
            if not rows:
                continue
            prompt = _build_layer_prompt(tok, meta, L)
            for i in range(0, len(rows), batch):
                chunk = rows[i : i + batch]
                v = torch.stack([r[2] for r in chunk]).float().cuda()
                ids = torch.tensor([prompt] * len(v), device="cuda")
                vref[0] = v
                try:
                    with torch.no_grad():
                        seqs = av.generate(
                            input_ids=ids,
                            attention_mask=torch.ones_like(ids),
                            max_new_tokens=200,
                            do_sample=True,
                            temperature=1.0,
                            top_p=1.0,
                            top_k=0,
                            pad_token_id=tok.eos_token_id,
                        )
                finally:
                    vref[0] = None
                responses = tok.batch_decode(seqs[:, len(prompt) :], skip_special_tokens=True)
                expl = [m.group(1).strip() if (m := EXPLANATION_RE.search(r)) else None for r in responses]
                ok = [k for k, e in enumerate(expl) if e is not None]
                mse, mse_shuf = {}, {}
                if ok:
                    preds = []
                    for s0 in range(0, len(ok), 64):
                        sub_ok = ok[s0 : s0 + 64]
                        enc = tok(
                            [critic_tpl.format(layer=L, explanation=expl[k]) for k in sub_ok],
                            add_special_tokens=False,
                            return_tensors="pt",
                            padding=True,
                        ).to("cuda")
                        with torch.no_grad():
                            preds.append(
                                normalize_activation(
                                    critic_predict(ar, enc["input_ids"], enc["attention_mask"], scale), scale
                                )
                            )
                    pred = torch.cat(preds, dim=0)
                    gold = normalize_activation(v[ok], scale)
                    gold_shuf = torch.roll(gold, shifts=1, dims=0) if len(ok) > 1 else gold
                    mse = {k: F.mse_loss(p_, g).item() for k, p_, g in zip(ok, pred, gold)}
                    mse_shuf = {k: F.mse_loss(p_, g).item() for k, p_, g in zip(ok, pred, gold_shuf)}
                for k, (key, pos, _) in enumerate(chunk):
                    f.write(
                        json.dumps(
                            dict(
                                layer=L,
                                key=key,
                                position=pos,
                                explanation=expl[k],
                                mse=mse.get(k),
                                mse_shuf=mse_shuf.get(k),
                                response=None if expl[k] else responses[k],
                            )
                        )
                        + "\n"
                    )
                f.flush()
                written += len(chunk)
                batches += 1
                if batches % commit_every == 0:
                    vol.commit()
                    print(f"shard {shard} (L{L:02d}): {written}/{total_todo} reads, {time.time() - t0:.0f}s", flush=True)
    vol.commit()
    print(f"shard {shard}: done, {written} reads, {time.time() - t0:.0f}s")


def _load_items(set_name: str) -> list[dict]:
    """Load canonical items from MR_AITA_DATA_DIR/nla/ with ALL positions preserved (never drop system prompt)."""
    nla_dir = Path(os.environ.get("MR_AITA_DATA_DIR", ROOT / "data" / "aita_bias")) / "nla"
    if set_name == "smoke":
        hdr = json.loads((nla_dir / "header_items.json").read_text())
        dns = json.loads((nla_dir / "dense_items.json").read_text())
        hdr_ids = sorted({x["id"] for x in hdr})[:2]
        dns_ids = sorted({x["id"] for x in dns})[:1]
        out = [x for x in hdr if x["id"] in hdr_ids]
        for x in dns:
            if x["id"] in dns_ids:
                pos = x["positions"]
                step = max(1, len(pos) // 30)
                sub = dict(x, key=f"dense|{x['key']}", positions=pos[::step][:30])
                out.append(sub)
        return out
    return json.loads((nla_dir / f"{set_name}_items.json").read_text())


def _merge_captures(path: Path, new_caps: list[dict], overwrite: bool = False):
    """Merge per-layer capture stats into <set>_capture.json (or overwrite if full-set positions changed)."""
    if overwrite or not path.exists():
        path.write_text(json.dumps(new_caps))
        return
    old = {c["policy"]: c for c in json.loads(path.read_text())}
    for c in new_caps:
        p = c["policy"]
        if p in old and old[p]["n"] == c["n"]:
            old[p]["layers"].update(c["layers"])
        else:
            old[p] = c
    path.write_text(json.dumps([old[p] for p in POLICIES if p in old]))


@app.local_entrypoint()
def main(
    set: str = "header",
    layers: str = "8,16,24,32,42",
    read_layers: str = "",
    skip_capture: bool = False,
    overwrite_capture: bool = False,
    read_tag: str = "",
    max_pos: int = -1,
    n_shards: int = 0,
):
    """Upload adapters, capture target layers in 1 pass/policy, read sharded, and merge into local reads file."""
    layer_list = _parse_layers(layers)
    r_layers = _parse_layers(read_layers) if read_layers else layer_list
    items = _load_items(set)
    out_dir = Path(os.environ.get("MR_MLNLA_DATA_DIR", ROOT / "data" / "multilayer_nla"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{set}_items.json").write_text(json.dumps(items))

    if not skip_capture:
        adapters = Path(os.environ.get("MR_AITA_DATA_DIR", ROOT / "data" / "aita_bias")) / "adapters"
        with vol.batch_upload(force=True) as up:
            for p in POLICIES[1:]:
                up.put_directory(str(adapters / p), f"/adapters/{p}")
        caps = list(capture.starmap([(set, p, [x for x in items if x["policy"] == p], layer_list) for p in POLICIES]))
        for c in caps:
            print(f"capture {c['policy']}: {c['n']} positions x {len(layer_list)} layers, {c['seconds']:.0f}s")
        _merge_captures(out_dir / f"{set}_capture.json", caps, overwrite=overwrite_capture)

    shards = n_shards if n_shards > 0 else N_SHARDS[set]
    mp = max_pos if max_pos >= 0 else None
    list(read.starmap([(set, list(POLICIES), r_layers, s, shards, read_tag, mp) for s in range(shards)]))
    fetch(set, read_tag=read_tag)


@app.local_entrypoint()
def fetch(set: str = "header", read_tag: str = ""):
    """Merge Modal shard files from /reads_v2/<set><read_tag> into data/multilayer_nla/<set>_reads.jsonl."""
    out_dir = Path(os.environ.get("MR_MLNLA_DATA_DIR", ROOT / "data" / "multilayer_nla"))
    items = json.loads((out_dir / f"{set}_items.json").read_text())
    by_key = {x["key"]: x for x in items}
    out_path = out_dir / f"{set}_reads.jsonl"

    existing: dict = {}
    if out_path.exists():
        for line in out_path.open():
            if not line.strip():
                continue
            r = json.loads(line)
            existing[(r["layer"], r["key"], r["position"])] = line

    added = 0
    for e in vol.listdir(f"/reads_v2/{set}{read_tag}"):
        if not e.path.endswith(".jsonl"):
            continue
        for line in b"".join(vol.read_file(e.path)).decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = r.pop("key")
            pos = r.pop("position")
            L = r.pop("layer")
            dedup = (L, key, pos)
            x = by_key[key]
            row = dict(
                layer=L,
                key=key,
                policy=x["policy"],
                id=x["id"],
                sides=x["sides"],
                position=pos,
                region="prompt" if pos < x["n_prompt"] else "response",
                template=pos in x["template"],
                **r,
            )
            if dedup not in existing:
                added += 1
            existing[dedup] = json.dumps(row) + "\n"

    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for k in sorted(existing):
            f.write(existing[k])
    tmp.replace(out_path)
    print(f"{out_path}: {len(existing):,} total reads (+{added:,} new from /reads_v2/{set}{read_tag})")
