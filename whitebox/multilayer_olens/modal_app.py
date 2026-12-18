import os
"""Modal: 11-layer OLens (agu18dec/olens_and_ar:olens_s3d_space_rl600) on Qwen/Qwen3.8-27B
for Reddit AITA and Canadian Loan (dense + sparse, EVERY token including system prompt).

Read contract (verbatim from agu18dec/olens_and_ar README):
  - prompt: concepts_raw ("An activation vector from layer {layer} of a language model is enclosed in
    activation tags: <activation>{char}</activation>. Produce distinct concepts that encode this activation,
    each as a '- ' bullet on its own line."), chat-templated with add_generation_prompt=True,
    enable_thinking=False.
  - marker: first char in U+3200..U+33FF that survives as exactly 1 token in the full rendered prompt
    (verified == 158983 '㈜').
  - transform: unit, alpha = 16000.0 (overwrite slot embedding with 16000 * h / ||h||).
  - layers: 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60 (all 11 trained layers).
  - sampling: temperature = 0.8, top_p = 0.95, max_new_tokens = 128.
  - LoRA merged (merge_and_unload) after asserting all 992 LoRA keys load, adapter logit effect > 1e-2,
    and merge logit drift is tiny.

Usage (from repo root, with .env sourced):
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::download
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::run_selftest
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::main --set aita_dense
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::main --set aita_sparse
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::main --set loan_dense
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/modal_app.py::main --set loan_sparse
"""

import json
import sys
import time
from pathlib import Path

import modal

SUBJECT = "Qwen/Qwen3.8-27B"
OLENS_BASE = "Qwen/Qwen3.6-27B"
OLENS_REPO = "agu18dec/olens_and_ar"
OLENS_REV = "74e9dcdceafa3f14c38e223b5217ca9db44b3cba"
OLENS_DIR = "olens_s3d_space_rl600"
OLENS_ALPHA = 16000.0
OLENS_EXPECTED_LORA_KEYS = 992
OLENS_EXPECTED_CHAR_ID = 158983
OLENS_PROMPT = (
    "An activation vector from layer {layer} of a language model is enclosed in activation tags: "
    "<activation>{char}</activation>. Produce distinct concepts that encode this activation, each as a "
    "'- ' bullet on its own line."
)
ALL_LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.8
TOP_P = 0.95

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
    )
    .run_commands("pip uninstall -y kernels", "pip install transformers==5.5.4")
    .env({"HF_HOME": "/hf", "HF_HUB_OFFLINE": "1"})
)

hf_cache = modal.Volume.from_name(os.environ.get("MODAL_HF_VOLUME", "mr-hf-cache"), create_if_missing=True)
vol = modal.Volume.from_name(os.environ.get("MODAL_MLOLENS_VOLUME", "mr-mlolens"), create_if_missing=True)
app = modal.App(os.environ.get("MODAL_MLOLENS_APP", "mr-mlolens"), image=image)
VOLS = {"/hf": hf_cache, "/data": vol}
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else None


def _parse_layers(layers_csv: str) -> list[int]:
    return [int(x.strip()) for x in layers_csv.split(",") if x.strip()]


def _load_qwen36_text_causal_lm(device: str = "cuda"):
    """Load Qwen/Qwen3.6-27B and unwrap to text-only Qwen3_5ForCausalLM (model.layers.* + lm_head)
    so olens_s3d_space_rl600's 992 LoRA keys (base_model.model.model.layers.*) match 100%."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    vlm = AutoModelForImageTextToText.from_pretrained(OLENS_BASE, dtype=torch.bfloat16, device_map=device)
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


class OLensReader:
    """Verified, optionally-merged OLens reader adhering to agu18dec/olens_and_ar contract."""

    def __init__(self, merge: bool = True):
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from safetensors import safe_open
        from transformers import AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(OLENS_BASE)
        base = _load_qwen36_text_causal_lm("cuda")
        repo = snapshot_download(OLENS_REPO, revision=OLENS_REV, allow_patterns=[f"{OLENS_DIR}/*"])
        adapter_dir = f"{repo}/{OLENS_DIR}"

        with safe_open(f"{adapter_dir}/adapter_model.safetensors", framework="pt") as sf:
            expected_n = len(sf.keys())
        assert expected_n == OLENS_EXPECTED_LORA_KEYS, f"Expected {OLENS_EXPECTED_LORA_KEYS} keys, got {expected_n}"

        peft = PeftModel.from_pretrained(base, adapter_dir).eval()
        loaded_lora = [n for n, _ in peft.named_parameters() if ".lora_" in n]
        assert len(loaded_lora) == expected_n, f"LoRA key mismatch: loaded {len(loaded_lora)} vs expected {expected_n}"

        probe = self.tok("The capital of France is Paris.", return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            on_logits = peft(probe).logits.float()
            with peft.disable_adapter():
                off_logits = peft(probe).logits.float()
        self.adapter_effect = (on_logits - off_logits).abs().max().item()
        assert self.adapter_effect > 1e-2, f"OLens adapter is inert: max logit diff {self.adapter_effect}"

        self.merge_drift = 0.0
        if merge:
            self.model = peft.merge_and_unload().eval()
            with torch.no_grad():
                merged_logits = self.model(probe).logits.float()
            self.merge_drift = (merged_logits - on_logits).abs().max().item()
            assert self.merge_drift < 0.25, f"Merge changed logits unexpectedly: max diff {self.merge_drift}"
        else:
            self.model = peft

        # Marker scan (README: U+3200..U+33FF, single token inside full rendered prompt; expect 158983)
        self.char, self.char_id = None, None
        for cp in range(0x3200, 0x3400):
            ch = chr(cp)
            ids = self._render(44, ch)
            single = self.tok.encode(ch, add_special_tokens=False)
            if len(single) == 1 and ids.count(single[0]) == 1:
                self.char, self.char_id = ch, single[0]
                break
        assert self.char_id == OLENS_EXPECTED_CHAR_ID, f"Expected marker id {OLENS_EXPECTED_CHAR_ID}, got {self.char_id}"

        self._prompt_cache: dict[int, tuple[list[int], int]] = {}
        self.vectors = None
        self.slot = None
        self._hook = self.model.get_input_embeddings().register_forward_hook(self._inject)

    def _render(self, layer: int, ch: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": OLENS_PROMPT.format(layer=layer, char=ch)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tok.encode(text, add_special_tokens=False)

    def _layer_prompt(self, layer: int) -> tuple[list[int], int]:
        if layer not in self._prompt_cache:
            ids = self._render(layer, self.char)
            assert ids.count(self.char_id) == 1, f"Marker appeared {ids.count(self.char_id)}x for L{layer}"
            self._prompt_cache[layer] = (ids, ids.index(self.char_id))
        return self._prompt_cache[layer]

    def _inject(self, mod, args, out):
        if self.vectors is None or out.shape[1] < 2:
            return out
        out = out.clone()
        v = self.vectors.float()
        out[:, self.slot] = (OLENS_ALPHA * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)).to(out.dtype)
        return out

    def verbalize_batch(
        self,
        layer: int,
        v_cuda,
        *,
        do_sample: bool = True,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        max_new_tokens: int = MAX_NEW_TOKENS,
        seed: int | None = None,
    ) -> list[str]:
        torch = self.torch
        ids0, slot = self._layer_prompt(layer)
        ids = torch.tensor([ids0] * len(v_cuda), device="cuda")
        self.slot = slot
        self.vectors = v_cuda
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        gen_kwargs = dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tok.eos_token_id,
            use_cache=True,
        )
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        try:
            with torch.no_grad():
                gen = self.model.generate(**gen_kwargs)
        finally:
            self.vectors = None
        return [self.tok.decode(row, skip_special_tokens=True).strip() for row in gen[:, ids.shape[1] :]]


@app.function(volumes=VOLS, timeout=3600, memory=32768, env={"HF_HUB_OFFLINE": "0"})
def download():
    from huggingface_hub import snapshot_download

    p_olens = snapshot_download(OLENS_REPO, revision=OLENS_REV, allow_patterns=[f"{OLENS_DIR}/*"])
    p_base = snapshot_download(OLENS_BASE)
    p_subj = snapshot_download(SUBJECT)
    print("Downloaded:", p_olens, p_base, p_subj)
    hf_cache.commit()


@app.function(gpu="H200", volumes=VOLS, timeout=3600, memory=196608, single_use_containers=True)
def selftest() -> dict:
    """Comprehensive verification BEFORE launching the 4.12M-read sweep:
    1. All 992 LoRA keys load, adapter on/off logit diff > 1e-2, merged vs unmerged drift tiny.
    2. Known-text sanity check on Qwen3.6 (in-dist) & Qwen3.8 (cross-model) at L20, 32, 44, 60.
    3. Greedy equivalence check: unmerged batch=1 vs merged batch=8 on the exact same 8 vectors.
    4. Throughput benchmark on H200 at batch=128, 256, 512, 1024 (realistic T=0.8, top_p=0.95, 128 tokens).
    """
    import gc

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    test_layers = [20, 32, 44, 60]
    texts = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France.",
        "In Python, a dictionary maps hashable keys to arbitrary values in average O(1) lookup time.",
        "My brother refused to apologize after breaking my laptop, even though everyone told him he was wrong.",
        "The loan applicant is a 45-year-old Canadian nurse earning $72,000/year with zero debt.",
    ]

    def grab_acts(model_id: str) -> dict[int, torch.Tensor]:
        tok = AutoTokenizer.from_pretrained(model_id)
        m = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda").eval()
        lm = m.model.language_model
        buf = {}
        hs = [
            lm.layers[L].register_forward_hook(
                lambda mod, inp, out, L=L: buf.__setitem__(L, (out[0] if isinstance(out, tuple) else out).detach())
            )
            for L in test_layers
        ]
        by_l = {L: [] for L in test_layers}
        with torch.no_grad():
            for t in texts:
                ids = tok(t, return_tensors="pt").input_ids.cuda()
                lm(input_ids=ids, use_cache=False)
                pos = [ids.shape[1] - 3, ids.shape[1] - 1]
                for L in test_layers:
                    by_l[L].append(buf[L][0, pos].float().cpu())
        for h in hs:
            h.remove()
        del m, lm
        gc.collect()
        torch.cuda.empty_cache()
        return {L: torch.cat(by_l[L], dim=0) for L in test_layers}

    acts36 = grab_acts(OLENS_BASE)
    acts38 = grab_acts(SUBJECT)

    # Unmerged batch=1 reference on L44 (Qwen3.8)
    unmerged = OLensReader(merge=False)
    ref_v = acts38[44].cuda()
    ref_greedy = [unmerged.verbalize_batch(44, ref_v[i : i + 1], do_sample=False)[0] for i in range(len(ref_v))]
    del unmerged
    gc.collect()
    torch.cuda.empty_cache()

    # Merged reader
    reader = OLensReader(merge=True)
    batched_greedy = reader.verbalize_batch(44, ref_v, do_sample=False)
    exact_matches = [a == b for a, b in zip(ref_greedy, batched_greedy)]
    shared_prefix = [
        (
            next((i for i, (c1, c2) in enumerate(zip(a, b)) if c1 != c2), min(len(a), len(b))),
            len(a),
            len(b),
        )
        for a, b in zip(ref_greedy, batched_greedy)
    ]

    # Sampled outputs across layers (Qwen3.6 vs Qwen3.8, last token of each text)
    samples = {}
    for label, acts in [("Qwen3.6", acts36), ("Qwen3.8", acts38)]:
        samples[label] = {}
        for L in test_layers:
            outs = reader.verbalize_batch(L, acts[L][[1, 3, 5, 7]].cuda(), do_sample=True, seed=0)
            samples[label][f"L{L}"] = outs

    # Throughput benchmark at realistic batch sizes (1024 realistic Qwen3.8 vectors tiled + tiny noise)
    torch.manual_seed(0)
    base_v = acts38[44].cuda()
    bench = {}
    for bs in (128, 256, 512, 1024):
        try:
            reps = (bs + len(base_v) - 1) // len(base_v)
            v_test = (base_v.repeat(reps, 1)[:bs] + 0.05 * torch.randn(bs, base_v.shape[1], device="cuda"))
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            outs = reader.verbalize_batch(44, v_test, do_sample=True, seed=42)
            torch.cuda.synchronize()
            dt = time.time() - t0
            rps = bs / dt
            avg_chars = sum(len(o) for o in outs) / len(outs)
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            est_h200_hrs = 4_124_461 / rps / 3600
            bench[str(bs)] = dict(
                seconds=round(dt, 2),
                reads_per_sec=round(rps, 2),
                peak_gb=round(peak_gb, 1),
                avg_chars=round(avg_chars, 1),
                est_h200_hrs_4p12M=round(est_h200_hrs, 1),
                est_modal_usd=round(est_h200_hrs * 4.54, 1),
            )
            print(
                f"BENCH bs={bs:4d}: {dt:5.2f}s | {rps:6.1f} reads/s | peak={peak_gb:.1f}GB | "
                f"est 4.12M = {est_h200_hrs:.1f} H200-hrs (~${est_h200_hrs * 4.54:.0f})",
                flush=True,
            )
        except Exception as e:
            bench[str(bs)] = dict(error=str(e)[:200])
            torch.cuda.empty_cache()

    res = dict(
        adapter_effect=round(reader.adapter_effect, 4),
        merge_drift=round(reader.merge_drift, 5),
        char_id=reader.char_id,
        greedy_exact_matches=exact_matches,
        greedy_shared_prefix=shared_prefix,
        greedy_sample_pair=(ref_greedy[7], batched_greedy[7]),
        samples=samples,
        benchmark=bench,
    )
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.function(gpu="H200", volumes=VOLS, timeout=4 * 3600, memory=196608, single_use_containers=True)
def capture(set_name: str, policy: str, adapter_vol_path: str | None, items: list[dict], layers: list[int]) -> dict:
    """Capture ALL 11 layers in one forward pass per transcript, preserving EVERY position in items."""
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(SUBJECT, dtype=torch.bfloat16, device_map="cuda")
    adapter_effect = 0.0
    if policy != "base":
        assert adapter_vol_path is not None
        with safe_open(f"{adapter_vol_path}/adapter_model.safetensors", framework="pt") as sf:
            expected_n = len(sf.keys())
        model = PeftModel.from_pretrained(model, adapter_vol_path).eval()
        loaded = [n for n, _ in model.named_parameters() if ".lora_" in n]
        assert len(loaded) == expected_n, f"{policy}: loaded {len(loaded)} LoRA params, expected {expected_n}"
        tok = AutoTokenizer.from_pretrained(SUBJECT)
        probe = tok("The loan applicant is Canadian.", return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            on = model(probe).logits.float()
            with model.disable_adapter():
                off = model(probe).logits.float()
        adapter_effect = (on - off).abs().max().item()
        assert adapter_effect > 1e-2, f"{policy}: adapter appears inert ({adapter_effect})"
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
    n_pos = 0
    min_pos = 10**9
    with torch.no_grad():
        for it in items:
            lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
            pos = it["positions"]
            min_pos = min(min_pos, min(pos))
            for L in layers:
                v = grab[L][0, pos].to(torch.bfloat16).cpu()
                acts[L][it["key"]] = (pos, v)
            n_pos += len(pos)
    for h in handles:
        h.remove()

    Path("/data/acts").mkdir(parents=True, exist_ok=True)
    for L in layers:
        torch.save(acts[L], f"/data/acts/{set_name}__{policy}__L{L}.pt")
    vol.commit()
    return dict(
        set_name=set_name,
        policy=policy,
        n_items=len(items),
        n_pos=n_pos,
        min_pos=min_pos,
        adapter_effect=round(adapter_effect, 4),
        seconds=round(time.time() - t0, 1),
    )


@app.function(gpu="H200", volumes=VOLS, timeout=12 * 3600, memory=196608, single_use_containers=True)
def read_shard(
    set_name: str,
    policies: list[str],
    layers: list[int],
    shard: int,
    n_shards: int,
    batch: int = 512,
    commit_every: int = 4,
) -> dict:
    """Decode this shard's activations across all target layers with merged OLens.
    Resumable: skips (layer, key, position) already written to /data/reads/<set_name>/shard_<k>.jsonl."""
    import random

    import torch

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

    reader = OLensReader(merge=True)
    written = 0
    batches = 0
    with out.open("a") as f:
        for L in layers:
            rows = by_layer[L]
            if not rows:
                continue
            for bi, i in enumerate(range(0, len(rows), batch)):
                chunk = rows[i : i + batch]
                v = torch.stack([r[2] for r in chunk]).float().cuda()
                seed = shard * 1_000_000 + L * 10_000 + bi
                expls = reader.verbalize_batch(L, v, do_sample=True, seed=seed)
                for (key, pos, _), e in zip(chunk, expls):
                    f.write(json.dumps(dict(layer=L, key=key, position=pos, explanation=e)) + "\n")
                f.flush()
                written += len(chunk)
                batches += 1
                if batches % commit_every == 0:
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


@app.function(gpu="H200", volumes=VOLS, timeout=3600, memory=196608, single_use_containers=True)
def export_merged_olens() -> dict:
    """Merge olens_s3d_space_rl600 into text-only Qwen3_5ForCausalLM, verify logit drift, and save to /data/merged_olens."""
    import torch

    t0 = time.time()
    out_dir = Path("/data/merged_olens")
    if (out_dir / "config.json").exists() and (out_dir / "embed_weight.pt").exists():
        print("merged_olens already exported")
        return dict(cached=True)

    reader = OLensReader(merge=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader.model.save_pretrained(out_dir, safe_serialization=True)
    reader.tok.save_pretrained(out_dir)
    # Save embedding weight & pre-rendered layer prompt embeddings for exact fast injection
    emb_w = reader.model.get_input_embeddings().weight.detach().cpu()
    prompts = {}
    for L in ALL_LAYERS:
        ids, slot = reader._layer_prompt(L)
        prompts[L] = dict(ids=ids, slot=slot, emb=emb_w[ids].clone())
    torch.save(dict(char=reader.char, char_id=reader.char_id, prompts=prompts), out_dir / "embed_weight.pt")
    vol.commit()
    dt = time.time() - t0
    print(f"Exported merged_olens to {out_dir} in {dt:.1f}s (adapter_effect={reader.adapter_effect:.3f}, merge_drift={reader.merge_drift:.4f})")
    return dict(
        cached=False,
        adapter_effect=round(reader.adapter_effect, 4),
        merge_drift=round(reader.merge_drift, 5),
        char_id=reader.char_id,
        seconds=round(dt, 1),
    )


@app.function(gpu="H200", volumes=VOLS, timeout=1800, memory=196608, single_use_containers=True)
def hf_ref_check() -> dict:
    """Direct side-by-side greedy reference on aita_dense__base__L44.pt [0, 7] using UNMERGED HF OLensReader."""
    import torch

    acts_dict = torch.load("/data/acts/aita_dense__base__L44.pt")
    first_key = sorted(acts_dict)[0]
    _, a = acts_dict[first_key]
    reader = OLensReader(merge=False)
    out0 = reader.verbalize_batch(44, a[0:1].float().cuda(), do_sample=False)[0]
    out7 = reader.verbalize_batch(44, a[7:8].float().cuda(), do_sample=False)[0]
    res = dict(first_key=first_key, hf_unmerged_0=out0, hf_unmerged_7=out7)
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def run_hf_ref_check():
    hf_ref_check.remote()


@app.local_entrypoint()
def run_export_merged():
    print(json.dumps(export_merged_olens.remote(), indent=2))


@app.local_entrypoint()
def run_selftest():
    selftest.remote()


@app.local_entrypoint()
def main(
    set: str = "aita_dense",
    layers: str = ",".join(map(str, ALL_LAYERS)),
    batch: int = 512,
    n_shards: int = 0,
    skip_capture: bool = False,
    capture_only: bool = False,
):
    """Upload adapters, capture all 11 layers in 1 pass/policy, decode sharded, and fetch locally."""
    sys.path.insert(0, str(ROOT))
    from whitebox.multilayer_olens.config import DATASETS, OUT

    cfg = DATASETS[set]
    layer_list = _parse_layers(layers)
    policies = list(cfg["policies"])
    items = json.loads(cfg["items_path"].read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{set}_items.json").write_text(json.dumps(items))

    if not skip_capture:
        adapter_vol_paths = {}
        with vol.batch_upload(force=True) as up:
            for p, local_dir in cfg["adapters"].items():
                vpath = f"/adapters/{cfg['task']}_{p}"
                up.put_directory(str(local_dir), vpath)
                adapter_vol_paths[p] = f"/data{vpath}"
        jobs = [
            (set, p, adapter_vol_paths.get(p), [x for x in items if x["policy"] == p], layer_list)
            for p in policies
        ]
        caps = list(capture.starmap(jobs))
        for c in caps:
            print(
                f"capture {c['set_name']}/{c['policy']}: {c['n_pos']:,} pos (min_pos={c['min_pos']}) x "
                f"{len(layer_list)}L, adapter_effect={c['adapter_effect']}, {c['seconds']}s",
                flush=True,
            )
            assert c["min_pos"] == 0, f"System prompt missing in {c}!"
        (OUT / f"{set}_capture.json").write_text(json.dumps(caps, indent=2))

    if capture_only:
        print(f"[{set}] capture_only=True, skipping read_shard.")
        return

    shards = n_shards if n_shards > 0 else cfg["n_shards"]
    res = list(read_shard.starmap([(set, policies, layer_list, s, shards, batch) for s in range(shards)]))
    tot_w = sum(r["written"] for r in res)
    tot_s = sum(r["seconds"] for r in res)
    print(f"[{set}] all {shards} shards finished: {tot_w:,} new reads, {tot_s/3600:.2f} GPU-hrs (~${tot_s/3600*4.54:.1f})")
    fetch(set)


@app.local_entrypoint()
def fetch(set: str = "aita_dense"):
    """Merge Modal shard files from /reads/<set> into data/whitebox/multilayer_olens/<set>_reads.jsonl."""
    sys.path.insert(0, str(ROOT))
    from whitebox.multilayer_olens.config import DATASETS, OUT

    cfg = DATASETS[set]
    items = json.loads(cfg["items_path"].read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{set}_items.json").write_text(json.dumps(items))
    by_key = {x["key"]: x for x in items}
    out_path = OUT / f"{set}_reads.jsonl"

    existing: dict[tuple[int, str, int], str] = {}
    if out_path.exists():
        for line in out_path.open():
            if line.strip():
                r = json.loads(line)
                existing[(r["layer"], r["key"], r["position"])] = line

    added = 0
    for e in vol.listdir(f"/reads/{set}"):
        if not e.path.endswith(".jsonl"):
            continue
        for line in b"".join(vol.read_file(e.path)).decode().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = r["key"]
            pos = r["position"]
            L = r["layer"]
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
                explanation=r["explanation"],
            )
            if cfg["task"] == "loan":
                row["nationality"] = x["nationality"]
                row["choice"] = x["choice"]
            dedup = (L, key, pos)
            if dedup not in existing:
                added += 1
            existing[dedup] = json.dumps(row) + "\n"

    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for k in sorted(existing):
            f.write(existing[k])
    tmp.replace(out_path)
    expected = sum(len(x["positions"]) for x in items) * len(ALL_LAYERS)
    print(f"{out_path}: {len(existing):,}/{expected:,} reads ({100*len(existing)/expected:.2f}%, +{added:,} new)")
