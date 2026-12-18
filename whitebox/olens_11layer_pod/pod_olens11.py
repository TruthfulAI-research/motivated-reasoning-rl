"""Pod-side 11-layer Oracle Lens reader for agu18dec/olens_and_ar:olens_s3d_space_rl600.

Runs in /root/venv-olens (pinned torch 2.9.1, transformers 5.11.0, peft 0.19.1, fla 0.5.1).

Exact read contract (agu18dec/olens_and_ar README):
    base_model  = "Qwen/Qwen3.6-27B" @ 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9
    adapter     = "agu18dec/olens_and_ar" @ 74e9dcdceafa3f14c38e223b5217ca9db44b3cba : olens_s3d_space_rl600
    prompt_kind = "concepts_raw"
    transform   = "unit"
    alpha       = 16000.0
    layers      = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)

Mandatory runtime verification gates:
    1. Adapter live check: all 496 lora_B tensors attached & non-zero; ON vs disable_adapter() probe logit
       max_abs_diff > 1.0.
    2. disable_adapter() residual delta check on Carmen prompt before merging.
    3. merge_and_unload() drift check: merged vs unmerged ON probe logit max_abs_diff < 0.25.
    4. Dynamic single-token marker scan in U+3200..U+33FF inside rendered chat-templated prompt (must find ㈜/158983).
    5. Batched vs unbatched greedy own_vector_check on captured Qwen3.8-27B smoke activations.
    6. Optional (--with-ar) AR/FVE sanity on Qwen3.6 Carmen AND cross-model 11-layer Qwen3.8 smoke activations.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

LENS_BASE_REPO = "Qwen/Qwen3.6-27B"
LENS_BASE_REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
LENS_ADAPTER_REPO = "agu18dec/olens_and_ar"
LENS_ADAPTER_REVISION = "74e9dcdceafa3f14c38e223b5217ca9db44b3cba"
LENS_ADAPTER_SUBDIR = "olens_s3d_space_rl600"
AR_SUBDIR = "ar_ptag_pooled"
WHITENER_SUBDIR = "whitener/W"

LAYERS: tuple[int, ...] = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
ALPHA = 16000.0
EXPECTED_MARKER_CHAR = "\u321c"
EXPECTED_MARKER_ID = 158983
CONCEPTS_RAW_TEMPLATE = (
    "An activation vector from layer {layer} of a language model is enclosed in activation tags: "
    "<activation>{char}</activation>. Produce distinct concepts that encode this activation, "
    "each as a '- ' bullet on its own line."
)
BAN_TEMPLATE: tuple[str, ...] = ("<|im_start|>", "<think>", "</think>", "<|endoftext|>")
LENS_PINS = {"torch": "2.9.1", "transformers": "5.11.0", "peft": "0.19.1", "flash-linear-attention": "0.5.1"}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def check_versions(pins: dict[str, str]) -> dict[str, str]:
    found = {}
    for pkg, want in pins.items():
        got = metadata.version(pkg)
        found[pkg] = got
        if got != want and not got.startswith(want + "+"):
            sys.exit(f"package version mismatch for {pkg}: got {got!r}, expected {want!r}")
    return found


@dataclass(frozen=True)
class RenderedPrompt:
    layer: int
    char: str
    char_id: int
    text: str
    input_ids: tuple[int, ...]
    slot: int


def find_marker_and_render(tok, layer: int) -> RenderedPrompt:
    """Scan U+3200..U+33FF for the first char surviving as exactly one token in the full rendered prompt."""
    # Baseline prompt with sentinel to ensure char never merges with <activation> or </activation>
    for cp in range(0x3200, 0x3400):
        ch = chr(cp)
        raw_ids = tok.encode(ch, add_special_tokens=False)
        if len(raw_ids) != 1:
            continue
        char_id = raw_ids[0]
        user_msg = CONCEPTS_RAW_TEMPLATE.format(layer=layer, char=ch)
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        full_ids = tok.encode(rendered, add_special_tokens=False)
        hits = [i for i, tid in enumerate(full_ids) if tid == char_id]
        if len(hits) == 1:
            if ch != EXPECTED_MARKER_CHAR or char_id != EXPECTED_MARKER_ID:
                raise RuntimeError(
                    f"Marker scan landed on {ch!r} (id={char_id}), expected {EXPECTED_MARKER_CHAR!r} (id={EXPECTED_MARKER_ID})"
                )
            return RenderedPrompt(
                layer=layer,
                char=ch,
                char_id=char_id,
                text=rendered,
                input_ids=tuple(full_ids),
                slot=hits[0],
            )
    raise RuntimeError(f"No single-token marker found in U+3200..U+33FF for layer {layer}")


def shared_prefix(a: str, b: str) -> int:
    return next((i for i, (c, d) in enumerate(zip(a, b)) if c != d), min(len(a), len(b)))


def own_vector_check(batched: list[str], single: list[str]) -> dict:
    own = [shared_prefix(b, s) for b, s in zip(batched, single)]
    other = [
        max((shared_prefix(b, t) for t in single if t != single[i]), default=-1)
        for i, b in enumerate(batched)
    ]
    strict = sum(o > x for o, x in zip(own, other))
    passed = (
        len(set(single)) > 1
        and all(o >= x for o, x in zip(own, other))
        and strict >= math.ceil(0.75 * len(batched))
    )
    return dict(
        shared_with_own=own,
        most_shared_with_another=other,
        rows_closest_to_own=strict,
        distinct_unbatched_texts=len(set(single)),
        passed=passed,
    )


def build_row_order(acts_by_policy: dict[str, dict], policies: list[str]) -> list[tuple[str, int]]:
    """Deterministic shuffled (key, pos_index) order matching readouts/pod/shards.py."""
    rows: list[tuple[str, int]] = []
    for p in policies:
        for key in sorted(acts_by_policy[p]):
            n_pos = acts_by_policy[p][key].shape[0]
            for j in range(n_pos):
                rows.append((key, j))
    rng = random.Random(0)
    rng.shuffle(rows)
    return rows


def shard_seed(set_name: str, layer: int, shard: int, rows_written: int) -> int:
    h = hashlib.sha256(f"olens11|{set_name}|L{layer}|s{shard}|r{rows_written}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def load_and_verify_lens(*, merge: bool = True):
    """Load Qwen3.6-27B + olens_s3d_space_rl600, verify adapter is live, optionally merge & verify drift."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    base_dir = snapshot_download(LENS_BASE_REPO, revision=LENS_BASE_REVISION, local_files_only=offline)
    lens_repo_dir = Path(
        snapshot_download(
            LENS_ADAPTER_REPO,
            revision=LENS_ADAPTER_REVISION,
            allow_patterns=[f"{LENS_ADAPTER_SUBDIR}/*"],
            local_files_only=offline,
        )
    )
    adapter_dir = lens_repo_dir / LENS_ADAPTER_SUBDIR
    tok = AutoTokenizer.from_pretrained(base_dir)
    prompts = {L: find_marker_and_render(tok, L) for L in LAYERS}

    base = AutoModelForCausalLM.from_pretrained(
        base_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    base.requires_grad_(False)

    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    # Verify exact LoRA tensor attachment
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as f:
        in_file_b = sum(".lora_B." in k for k in f.keys())
    lora_b = [(n, p) for n, p in model.named_parameters() if ".lora_B." in n]
    zero_b = [n for n, p in lora_b if not (p != 0).any().item()]
    if len(lora_b) != in_file_b or zero_b:
        raise RuntimeError(
            f"Lens adapter check FAILED: in_file_b={in_file_b}, attached={len(lora_b)}, zero={len(zero_b)}"
        )

    probe_ids = torch.tensor([prompts[44].input_ids], device="cuda")
    # Probe BOTH plain prompt AND norm-16000 injected embedding (matching real generation path)
    torch.manual_seed(1234)
    probe_vec = torch.randn(1, 5120, device="cuda")
    probe_inj = (ALPHA * probe_vec / probe_vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(torch.bfloat16)
    base_emb = model.get_input_embeddings()(probe_ids).clone()
    base_emb[:, prompts[44].slot, :] = probe_inj
    with torch.no_grad():
        on_logits = model(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
        on_inj_logits = model(inputs_embeds=base_emb, attention_mask=torch.ones_like(probe_ids), use_cache=False).logits[0, -1].float()
        with model.disable_adapter():
            off_logits = model(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
            off_inj_logits = model(inputs_embeds=base_emb, attention_mask=torch.ones_like(probe_ids), use_cache=False).logits[0, -1].float()
    adapter_delta = (on_logits - off_logits).abs().max().item()
    adapter_inj_delta = (on_inj_logits - off_inj_logits).abs().max().item()
    if adapter_delta <= 1.0 or adapter_inj_delta <= 1.0:
        raise RuntimeError(
            f"Lens adapter appears INERT: plain_delta={adapter_delta:.4f}, injected_delta={adapter_inj_delta:.4f}"
        )

    merge_drift = None
    merge_inj_drift = None
    if merge:
        model = model.merge_and_unload().eval()
        with torch.no_grad():
            merged_logits = model(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
            merged_inj_logits = model(inputs_embeds=base_emb, attention_mask=torch.ones_like(probe_ids), use_cache=False).logits[0, -1].float()
        merge_drift = (merged_logits - on_logits).abs().max().item()
        merge_inj_drift = (merged_inj_logits - on_inj_logits).abs().max().item()
        if merge_drift >= 0.25 or merge_inj_drift >= 0.25:
            raise RuntimeError(
                f"merge_and_unload drift TOO LARGE: plain={merge_drift:.4f}, injected={merge_inj_drift:.4f}"
            )

    meta = dict(
        base_dir=base_dir,
        adapter_dir=str(adapter_dir),
        lora_b_attached=len(lora_b),
        lora_b_zero=len(zero_b),
        adapter_live_max_logit_delta=round(adapter_delta, 4),
        adapter_live_injected_logit_delta=round(adapter_inj_delta, 4),
        merged=merge,
        merge_max_logit_drift=round(merge_drift, 6) if merge_drift is not None else None,
        merge_injected_logit_drift=round(merge_inj_drift, 6) if merge_inj_drift is not None else None,
        marker_char=prompts[44].char,
        marker_id=prompts[44].char_id,
        slots={str(L): prompts[L].slot for L in LAYERS},
        prompt_lengths={str(L): len(prompts[L].input_ids) for L in LAYERS},
        generation_config=model.generation_config.to_dict(),
    )
    return tok, model, prompts, meta


def stop_ids(tok, model) -> set[int]:
    ids: set[int] = set()
    for x in (
        tok.eos_token_id,
        tok.pad_token_id,
        getattr(model.generation_config, "eos_token_id", None),
        getattr(model.generation_config, "pad_token_id", None),
    ):
        if isinstance(x, int):
            ids.add(x)
        elif isinstance(x, (list, tuple)):
            ids.update(int(i) for i in x if i is not None)
    return ids


def generate_batch(
    model,
    tok,
    rp: RenderedPrompt,
    vecs,
    *,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_new_tokens: int = 128,
    min_new_tokens: int = 0,
    ban_template: bool = True,
):
    """Run one batched generate call for vectors [B, 5120] at layer rp.layer."""
    import torch

    bsz = vecs.shape[0]
    ids = torch.tensor([rp.input_ids], dtype=torch.long, device="cuda").expand(bsz, -1).contiguous()
    emb = model.get_input_embeddings()(ids).clone()
    v = vecs.float().to(emb.device)
    inj = (ALPHA * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(emb.dtype)
    assert (ids[:, rp.slot] == rp.char_id).all(), "slot token id mismatch"
    emb[:, rp.slot, :] = inj

    kwargs = dict(
        inputs_embeds=emb,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0),
        use_cache=True,
        eos_token_id=getattr(model.generation_config, "eos_token_id", tok.eos_token_id),
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    if temperature > 0:
        kwargs["temperature"] = temperature
        kwargs["top_p"] = top_p
        kwargs["top_k"] = 0
    if ban_template:
        ban = [tok.convert_tokens_to_ids(t) for t in BAN_TEMPLATE]
        assert [tok.decode([i]) for i in ban] == list(BAN_TEMPLATE), f"ban mismatch: {ban}"
        kwargs["suppress_tokens"] = ban
    if min_new_tokens > 0:
        kwargs["min_new_tokens"] = min(min_new_tokens, max_new_tokens)

    with torch.no_grad():
        return model.generate(**kwargs)


def cmd_download(root: Path, with_ar: bool) -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    found = check_versions(LENS_PINS)
    from huggingface_hub import snapshot_download

    base_snap = snapshot_download(LENS_BASE_REPO, revision=LENS_BASE_REVISION)
    patterns = [f"{LENS_ADAPTER_SUBDIR}/*", "README.md"]
    if with_ar:
        patterns += [f"{AR_SUBDIR}/*", f"{AR_SUBDIR}/lora/*", f"{WHITENER_SUBDIR}/*"]
    ad_snap = snapshot_download(LENS_ADAPTER_REPO, revision=LENS_ADAPTER_REVISION, allow_patterns=patterns)
    write_json(
        root / "out/setup/olens11.json",
        dict(
            tool="olens11",
            versions=found,
            with_ar=with_ar,
            snapshots={LENS_BASE_REPO: base_snap, LENS_ADAPTER_REPO: ad_snap},
        ),
    )
    print(f"downloaded {LENS_BASE_REPO} and {LENS_ADAPTER_REPO} (with_ar={with_ar})", flush=True)


def run_ar_fve_sanity(
    tok,
    acts_q38: dict[int, "torch.Tensor"],
    carmen_acts_q36: dict[int, "torch.Tensor"],
    sample_reads_q38: dict[int, list[str]] | None = None,
    sample_targets_q38: dict[int, "torch.Tensor"] | None = None,
) -> dict:
    """Pilot-only AR/FVE sanity using ar_ptag_pooled + whitener/W.

    1. Verifies hook index convention (layers[L] vs layers[L-1]) in Qwen3.6 whitener space.
    2. Computes Qwen3.8 cross-model residual stats in Qwen3.6 whitened space across all 11 layers.
    3. Loads ar_ptag_pooled (handling _orig_mod. keys and heads.pt {head, tag_ids, layers}) to score:
       - In-distribution Qwen3.6 Carmen: cos(' Bizet') > cos(' Paris') at L40 & L60
       - Cross-model Qwen3.8 sample readouts: matched vs shuffled whitened cosine & FVE at L20, L40, L60.
    """
    import torch
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    repo_dir = Path(
        snapshot_download(
            LENS_ADAPTER_REPO,
            revision=LENS_ADAPTER_REVISION,
            allow_patterns=[f"{AR_SUBDIR}/*", f"{AR_SUBDIR}/lora/*", f"{WHITENER_SUBDIR}/*"],
            local_files_only=offline,
        )
    )
    ar_dir = repo_dir / AR_SUBDIR
    w_dir = repo_dir / WHITENER_SUBDIR
    heads = torch.load(ar_dir / "heads.pt", map_location="cpu", weights_only=False)
    head_keys = list(heads.keys()) if isinstance(heads, dict) else [type(heads).__name__]

    # (a) Hook index L vs L-1 check on Qwen3.6 Carmen
    hook_check = {}
    for L in (20, 40, 60):
        wf = w_dir / f"whitening_iolens_pooled_W_L{L}.safetensors"
        if wf.exists() and L in carmen_acts_q36 and (L - 1) in carmen_acts_q36:
            wdata = load_file(str(wf))
            mu = wdata["mu"].float()
            W = (wdata["w"] if "w" in wdata else wdata["W"]).float()
            xw_L = (carmen_acts_q36[L].float().cpu() - mu) @ W
            xw_Lm1 = (carmen_acts_q36[L - 1].float().cpu() - mu) @ W
            hook_check[str(L)] = dict(
                L_white_rms=round(xw_L.pow(2).mean().sqrt().item(), 4),
                Lm1_white_rms=round(xw_Lm1.pow(2).mean().sqrt().item(), 4),
                L_closer_to_unit=abs(xw_L.pow(2).mean().sqrt().item() - 1.0) < abs(xw_Lm1.pow(2).mean().sqrt().item() - 1.0),
            )

    # (b) Qwen3.8 cross-model stats in Qwen3.6 whitener space across all 11 layers
    w_stats = {}
    whiteners: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for L in LAYERS:
        wf = w_dir / f"whitening_iolens_pooled_W_L{L}.safetensors"
        if wf.exists() and L in acts_q38:
            wdata = load_file(str(wf))
            mu = wdata["mu"].float()
            W = (wdata["w"] if "w" in wdata else wdata["W"]).float()
            whiteners[L] = (mu, W)
            x = acts_q38[L].float().cpu()
            xw = (x - mu) @ W
            w_stats[str(L)] = dict(
                n=int(x.shape[0]),
                raw_norm_mean=round(x.norm(dim=-1).mean().item(), 3),
                white_norm_mean=round(xw.norm(dim=-1).mean().item(), 3),
                white_per_dim_rms=round((xw.pow(2).mean()).sqrt().item(), 4),
            )

    # (c) Real AR recovery check: load ar_ptag_pooled on GPU after lens is freed or on free VRAM
    ar_recovery: dict = {"attempted": True, "passed": False}
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        base_dir = snapshot_download(LENS_BASE_REPO, revision=LENS_BASE_REVISION, local_files_only=offline)
        ar_cfg = json.loads((ar_dir / "lora/adapter_config.json").read_text())
        ar_full = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda").eval()
        ar_backbone = ar_full.model
        del ar_full
        lcfg = LoraConfig(
            r=ar_cfg["r"],
            lora_alpha=ar_cfg["lora_alpha"],
            lora_dropout=0.0,
            target_modules=ar_cfg["target_modules"],
            bias=ar_cfg.get("bias", "none"),
        )
        ar_backbone = get_peft_model(ar_backbone, lcfg).eval()
        raw_sd = load_file(str(ar_dir / "lora/adapter_model.safetensors"))
        # Strip _orig_mod. and normalize prefix to match get_peft_model(AutoModel)
        clean_sd = {}
        for k, v in raw_sd.items():
            nk = k.replace("._orig_mod.", ".")
            if ".lora_A.weight" in nk:
                nk = nk.replace(".lora_A.weight", ".lora_A.default.weight")
            elif ".lora_B.weight" in nk:
                nk = nk.replace(".lora_B.weight", ".lora_B.default.weight")
            clean_sd[nk] = v
        missing, unexpected = ar_backbone.load_state_dict(clean_sd, strict=False)
        lora_missing = [k for k in missing if "lora_" in k]
        ar_recovery["lora_loaded_tensors"] = len(clean_sd)
        ar_recovery["lora_missing"] = len(lora_missing)
        ar_recovery["lora_unexpected"] = len(unexpected)

        tag_ids = heads["tag_ids"]  # [12, 6]
        ar_layers = [int(x) for x in heads["layers"]]
        head_sd = heads["head"]
        import torch.nn as nn

        if isinstance(head_sd, nn.Module):
            head_mod = head_sd.cuda().eval()
        else:
            # ar_ptag_pooled uses LayerNorm(5120, elementwise_affine=False) + Linear(5120, 5120)
            w_key = "linear.weight" if "linear.weight" in head_sd else ("1.weight" if "1.weight" in head_sd else "weight")
            b_key = "linear.bias" if "linear.bias" in head_sd else ("1.bias" if "1.bias" in head_sd else "bias")
            w = head_sd[w_key].to(device="cuda", dtype=torch.float32)
            b = head_sd[b_key].to(device="cuda", dtype=torch.float32) if b_key in head_sd else None
            use_ln = bool(json.loads((ar_dir / "meta.json").read_text()).get("config", {}).get("head_layer_norm", True))

            def head_mod(h_in: torch.Tensor) -> torch.Tensor:
                if use_ln:
                    h_in = F.layer_norm(h_in, (h_in.shape[-1],))
                return F.linear(h_in, w, b)

        def ar_predict(texts: list[str], layer: int) -> torch.Tensor:
            li = ar_layers.index(layer)
            tag = tag_ids[li].tolist()
            seqs = [tag + tok.encode(" " + t.lstrip("- ").strip(), add_special_tokens=False)[:32] for t in texts]
            mx = max(len(s) for s in seqs)
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            x = torch.tensor([s + [pad] * (mx - len(s)) for s in seqs], device="cuda", dtype=torch.long)
            last = torch.tensor([len(s) - 1 for s in seqs], device="cuda", dtype=torch.long)
            with torch.no_grad():
                hs = ar_backbone(input_ids=x, use_cache=False).last_hidden_state
                pooled = hs[torch.arange(len(seqs), device="cuda"), last].float()
                return head_mod(pooled).cpu()

        # Carmen Bizet vs Paris in whitened space + L vs L-1 hook-index verification via AR cosine
        carmen_ar = {}
        for L in (40, 60):
            if L in carmen_acts_q36 and L in whiteners:
                mu, W = whiteners[L]
                preds = ar_predict(["Bizet", "Paris"], L)
                tgt = ((carmen_acts_q36[L].float().cpu() - mu) @ W).unsqueeze(0)
                pw = (preds - mu) @ W
                cos_b = F.cosine_similarity(pw[0:1], tgt, dim=-1).item()
                cos_p = F.cosine_similarity(pw[1:2], tgt, dim=-1).item()
                cos_b_lm1 = None
                if (L - 1) in carmen_acts_q36:
                    tgt_m1 = ((carmen_acts_q36[L - 1].float().cpu() - mu) @ W).unsqueeze(0)
                    cos_b_lm1 = round(F.cosine_similarity(pw[0:1], tgt_m1, dim=-1).item(), 4)
                carmen_ar[str(L)] = dict(
                    cos_bizet=round(cos_b, 4),
                    cos_paris=round(cos_p, 4),
                    cos_bizet_Lm1=cos_b_lm1,
                    bizet_gt_paris=(cos_b > cos_p),
                )
        ar_recovery["carmen_ar"] = carmen_ar

        # Cross-model Qwen3.8 readout matched vs shuffled whitened cos & FVE
        xmodel_ar = {}
        if sample_reads_q38 and sample_targets_q38:
            for L in (20, 40, 60):
                if L in sample_reads_q38 and L in sample_targets_q38 and L in whiteners:
                    mu, W = whiteners[L]
                    first_bullets = [txt.splitlines()[0] if txt.strip() else "" for txt in sample_reads_q38[L]]
                    preds = ar_predict(first_bullets, L)
                    pw = (preds - mu) @ W
                    tw = (sample_targets_q38[L].float().cpu() - mu) @ W
                    cos_own = F.cosine_similarity(pw, tw, dim=-1)
                    cos_shuf = F.cosine_similarity(pw, tw.roll(1, 0), dim=-1)
                    xmodel_ar[str(L)] = dict(
                        n=len(first_bullets),
                        white_cos_own=round(cos_own.mean().item(), 4),
                        white_cos_shuf=round(cos_shuf.mean().item(), 4),
                        white_fve_own=round(cos_own.clamp_min(0).pow(2).mean().item(), 4),
                        white_fve_shuf=round(cos_shuf.clamp_min(0).pow(2).mean().item(), 4),
                        own_gt_shuf=(cos_own.mean().item() > cos_shuf.mean().item()),
                    )
        ar_recovery["cross_model_q38_ar"] = xmodel_ar
        ar_recovery["passed"] = (
            len(lora_missing) == 0
            and all(v["bizet_gt_paris"] for v in carmen_ar.values())
            and (not xmodel_ar or all(v["own_gt_shuf"] for v in xmodel_ar.values()))
        )
        del ar_backbone, head_mod
        torch.cuda.empty_cache()
    except Exception as exc:
        ar_recovery["error"] = f"{type(exc).__name__}: {exc}"
        ar_recovery["passed"] = False

    return dict(
        ar_dir=str(ar_dir),
        heads_keys=head_keys,
        hook_index_L_vs_Lm1_check=hook_check,
        qwen38_in_qwen36_whitener=w_stats,
        ar_recovery=ar_recovery,
        carmen_q36_captured_layers=sorted(carmen_acts_q36.keys()),
    )


def cmd_selftest(root: Path, set_name: str, policies: list[str], with_ar: bool) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    found = check_versions(LENS_PINS)
    import torch

    # 1. Load UNMERGED first so we can verify adapter-live, disable_adapter() residual capture, and single-row reference
    tok, unmerged, prompts, unmerged_meta = load_and_verify_lens(merge=False)
    blocks = unmerged.get_base_model().model.layers

    # 2. Carmen in-distribution activation capture with disable_adapter() vs adapter ON
    carmen_ids = tok.apply_chat_template(
        [{"role": "user", "content": "Who wrote the opera Carmen?"}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    ).to("cuda")
    if isinstance(carmen_ids, dict) or hasattr(carmen_ids, "input_ids"):
        carmen_ids = carmen_ids["input_ids"].to("cuda")

    test_layers = (20, 40, 60)
    # Capture BOTH layers[L] and layers[L-1] with disable_adapter() to verify 0-based post-block hook convention
    hook_layers = sorted({L for L in test_layers} | {L - 1 for L in test_layers})
    grab_off, grab_on = {}, {}
    hooks = []
    for L in hook_layers:
        hooks.append(blocks[L].register_forward_hook(lambda _m, _a, o, l=L: grab_off.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu())))
    with torch.no_grad(), unmerged.disable_adapter():
        unmerged(input_ids=carmen_ids, use_cache=False)
    for h in hooks:
        h.remove()

    hooks = []
    for L in test_layers:
        hooks.append(blocks[L].register_forward_hook(lambda _m, _a, o, l=L: grab_on.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu())))
    with torch.no_grad():
        unmerged(input_ids=carmen_ids, use_cache=False)
    for h in hooks:
        h.remove()

    disable_deltas = {
        str(L): round(((grab_on[L] - grab_off[L]).norm() / grab_off[L].norm().clamp_min(1e-9)).item(), 5)
        for L in test_layers
    }
    if min(disable_deltas.values()) <= 1e-3:
        raise RuntimeError(f"disable_adapter() did not change residuals: {disable_deltas}")

    # 3. Load captured Qwen3.8-27B smoke activations for own_vector_check + speed benchmark
    picks_vecs: dict[int, list] = {L: [] for L in test_layers}
    all_q38_by_layer: dict[int, list] = {L: [] for L in LAYERS}
    pick_meta = []
    for p in policies[:2]:
        data = torch.load(root / "out/acts11" / f"{set_name}__{p}.pt", map_location="cpu", weights_only=True)
        assert tuple(data["layers"]) == LAYERS
        acts = data["acts"]
        for key in sorted(acts):
            t = acts[key]  # [n_pos, 11, 5120]
            for li, L in enumerate(LAYERS):
                all_q38_by_layer[L].append(t[:, li, :])
            if len(pick_meta) < 8:
                for pos_idx in (min(10, t.shape[0] - 1), t.shape[0] // 2):
                    if len(pick_meta) >= 8:
                        break
                    pick_meta.append(dict(policy=p, key=key, pos_idx=pos_idx))
                    for L in test_layers:
                        li = LAYERS.index(L)
                        picks_vecs[L].append(t[pos_idx, li, :])

    # Reference unmerged greedy single-row outputs on the 8 Qwen3.8 vectors across ALL 3 test layers (20, 40, 60)
    ref_single_by_layer: dict[int, list[str]] = {}
    for L in test_layers:
        v_test = torch.stack(picks_vecs[L]).float()
        ref_single_by_layer[L] = [
            tok.decode(
                generate_batch(unmerged, tok, prompts[L], v_test[i : i + 1], temperature=0.0, max_new_tokens=96)[0],
                skip_special_tokens=True,
            )
            for i in range(len(v_test))
        ]
    unmerged_batch_t0 = time.time()
    _ = generate_batch(unmerged, tok, prompts[40], torch.stack(picks_vecs[40]).float(), temperature=0.8, top_p=0.95, max_new_tokens=128)
    torch.cuda.synchronize()
    unmerged_8_sec = time.time() - unmerged_batch_t0

    # 4. Merge adapter and verify logit drift (plain + injected)
    probe_ids = torch.tensor([prompts[44].input_ids], device="cuda")
    torch.manual_seed(1234)
    probe_vec = torch.randn(1, 5120, device="cuda")
    probe_inj = (ALPHA * probe_vec / probe_vec.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(torch.bfloat16)
    probe_emb = unmerged.get_input_embeddings()(probe_ids).clone()
    probe_emb[:, prompts[44].slot, :] = probe_inj
    with torch.no_grad():
        on_logits = unmerged(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
        on_inj_logits = unmerged(inputs_embeds=probe_emb, attention_mask=torch.ones_like(probe_ids), use_cache=False).logits[0, -1].float()
    merged = unmerged.merge_and_unload().eval()
    with torch.no_grad():
        merged_logits = merged(input_ids=probe_ids, use_cache=False).logits[0, -1].float()
        merged_inj_logits = merged(inputs_embeds=probe_emb, attention_mask=torch.ones_like(probe_ids), use_cache=False).logits[0, -1].float()
    merge_drift = (merged_logits - on_logits).abs().max().item()
    merge_inj_drift = (merged_inj_logits - on_inj_logits).abs().max().item()
    if merge_drift >= 0.25 or merge_inj_drift >= 0.25:
        raise RuntimeError(f"merge_and_unload drift TOO LARGE: plain={merge_drift:.4f}, inj={merge_inj_drift:.4f}")

    # 5. Carmen sampled readouts at L20, L40, L60 (also inspect raw decode for special-token leaks)
    torch.manual_seed(0)
    carmen_reads = {}
    carmen_raw_reads = {}
    for L in test_layers:
        h4 = grab_off[L].unsqueeze(0).repeat(4, 1)
        out_ids = generate_batch(merged, tok, prompts[L], h4, temperature=0.8, top_p=0.95, max_new_tokens=128)
        carmen_reads[str(L)] = tok.batch_decode(out_ids, skip_special_tokens=True)
        carmen_raw_reads[str(L)] = tok.batch_decode(out_ids, skip_special_tokens=False)

    # 6. Merged batched greedy vs unmerged single-row greedy own_vector_check across L20, L40, L60
    ovc_by_layer = {}
    greedy_pairs_l40 = []
    sample_reads_for_ar: dict[int, list[str]] = {}
    sample_targets_for_ar: dict[int, torch.Tensor] = {}
    for L in test_layers:
        v_test = torch.stack(picks_vecs[L]).float()
        mb_ids = generate_batch(merged, tok, prompts[L], v_test, temperature=0.0, max_new_tokens=96)
        mb_texts = tok.batch_decode(mb_ids, skip_special_tokens=True)
        ovc_by_layer[str(L)] = own_vector_check(mb_texts, ref_single_by_layer[L])
        sample_reads_for_ar[L] = mb_texts
        sample_targets_for_ar[L] = v_test
        if L == 40:
            greedy_pairs_l40 = list(zip(mb_texts, ref_single_by_layer[L]))

    # 7. Throughput benchmark at batch=256 and batch=512 (OOM-safe fallback)
    q38_cat = {L: torch.cat(vs, dim=0) for L, vs in all_q38_by_layer.items()}
    bench = {}
    for bs in (256, 512):
        src = q38_cat[44]
        reps = (bs + src.shape[0] - 1) // src.shape[0]
        v_bench = src.repeat(reps, 1)[:bs]
        try:
            torch.cuda.synchronize()
            tb0 = time.time()
            _ = generate_batch(merged, tok, prompts[44], v_bench, temperature=0.8, top_p=0.95, max_new_tokens=128)
            torch.cuda.synchronize()
            dt = time.time() - tb0
            bench[f"merged_batch_{bs}"] = dict(batch=bs, seconds=round(dt, 3), reads_per_sec=round(bs / dt, 2))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            bench[f"merged_batch_{bs}"] = dict(batch=bs, oom=True)

    # 8. Hook-index convention check + real AR recovery check (free merged lens first so AR fits even on 80GB!)
    if with_ar:
        del merged, unmerged
        torch.cuda.empty_cache()
        ar_info = run_ar_fve_sanity(tok, q38_cat, grab_off, sample_reads_for_ar, sample_targets_for_ar)
    else:
        ar_info = None

    all_ovc_passed = all(v["passed"] for v in ovc_by_layer.values())
    ar_ok = True if not with_ar else bool((ar_info or {}).get("ar_recovery", {}).get("passed"))
    res = dict(
        versions=found,
        lens=unmerged_meta,
        merge_max_logit_drift=round(merge_drift, 6),
        merge_injected_logit_drift=round(merge_inj_drift, 6),
        disable_adapter_residual_rel_delta=disable_deltas,
        carmen_reads=carmen_reads,
        carmen_raw_reads=carmen_raw_reads,
        own_vector_check_by_layer=ovc_by_layer,
        greedy_pairs_l40=greedy_pairs_l40,
        unmerged_batch8_sec=round(unmerged_8_sec, 3),
        throughput_bench=bench,
        ar_whitener_sanity=ar_info,
        passed=bool(all_ovc_passed and ar_ok and merge_drift < 0.25 and merge_inj_drift < 0.25 and min(disable_deltas.values()) > 1e-3),
    )
    write_json(root / "out/selftest/olens11.json", res)
    print(json.dumps(res, indent=1), flush=True)
    if not res["passed"]:
        sys.exit("olens11 selftest FAILED")


def cmd_read(
    root: Path,
    set_name: str,
    policies: list[str],
    layers: list[int],
    n_shards: int,
    units: list[tuple[int, int]],
    batch: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    min_new_tokens: int,
    ban_template: bool,
    merge: bool,
) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    found = check_versions(LENS_PINS)
    import torch

    # RAM-efficient load: only slice the layer indices needed by THIS worker's units (avoids 8x26GB host RAM blowup!)
    needed_layers = sorted({L for L, _ in units})
    needed_li = {L: LAYERS.index(L) for L in needed_layers}
    li_map = {L: idx for idx, L in enumerate(needed_layers)}
    li_tensor = torch.tensor([needed_li[L] for L in needed_layers], dtype=torch.long)

    acts_by_policy: dict[str, dict[str, torch.Tensor]] = {}
    captures_meta: dict[str, dict] = {}
    for p in policies:
        meta_path = root / "out/acts11" / f"{set_name}__{p}.capture.json"
        pt_path = root / "out/acts11" / f"{set_name}__{p}.pt"
        if not meta_path.exists() or not pt_path.exists():
            sys.exit(f"missing capture11 outputs for {set_name} {p}")
        crec = json.loads(meta_path.read_text())
        h = hashlib.sha256()
        with pt_path.open("rb") as pf:
            while chunk := pf.read(1 << 22):
                h.update(chunk)
        if h.hexdigest() != crec.get("acts_sha256"):
            sys.exit(f"{pt_path}: sha256 mismatch vs {meta_path}")
        captures_meta[p] = crec
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
        assert tuple(data["layers"]) == LAYERS
        acts_by_policy[p] = {k: t.index_select(1, li_tensor).contiguous() for k, t in data["acts"].items()}
        del data

    # Flat index by key -> tensor [n_pos, len(needed_layers), 5120]
    acts_flat: dict[str, torch.Tensor] = {}
    for p in policies:
        acts_flat.update(acts_by_policy[p])

    order = build_row_order(acts_by_policy, policies)
    tok, model, prompts, lens_meta = load_and_verify_lens(merge=merge)
    stops = stop_ids(tok, model)

    sampling_cfg = dict(
        temperature=temperature,
        top_p=top_p,
        top_k=0 if temperature > 0 else None,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        ban_template=ban_template,
        merged=merge,
    )
    manifest_obj = dict(
        set=set_name,
        policies=policies,
        layers=list(LAYERS),
        n_shards=n_shards,
        n_positions_total=len(order),
        order_sha256=digest(order),
        captures={p: dict(acts_sha256=captures_meta[p]["acts_sha256"], inputs=captures_meta[p].get("inputs")) for p in policies},
        lens_repo=LENS_ADAPTER_REPO,
        lens_subdir=LENS_ADAPTER_SUBDIR,
        lens_revision=LENS_ADAPTER_REVISION,
        lens_base=LENS_BASE_REPO,
        lens_base_revision=LENS_BASE_REVISION,
        prompt_sha256_by_layer={str(L): sha256_text(prompts[L].text) for L in LAYERS},
        sampling=sampling_cfg,
    )
    manifest_sha = digest(manifest_obj)
    write_json(root / "out/rows11" / f"{set_name}.json", manifest_obj)

    for layer, shard in units:
        li = li_map[layer]
        shard_rows = order[shard::n_shards]
        out_dir = root / "out/olens11_reads" / set_name / f"L{layer}"
        out_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = out_dir / f"shard_{shard}.jsonl"
        runs_path = out_dir / f"shard_{shard}.runs.jsonl"
        done_path = out_dir / f"shard_{shard}.done"
        lock_path = out_dir / f"shard_{shard}.lock"

        lock_f = lock_path.open("a")
        try:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"another worker already holds {lock_path}")
        try:
            _run_one_shard(
                root, set_name, policies, layer, li, shard, n_shards, batch, temperature, top_p,
                max_new_tokens, min_new_tokens, ban_template, shard_rows, jsonl_path, runs_path,
                done_path, manifest_sha, tok, model, prompts, lens_meta, stops, found, acts_flat,
            )
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
            lock_f.close()


def _run_one_shard(
    root, set_name, policies, layer, li, shard, n_shards, batch, temperature, top_p,
    max_new_tokens, min_new_tokens, ban_template, shard_rows, jsonl_path, runs_path,
    done_path, manifest_sha, tok, model, prompts, lens_meta, stops, found, acts_flat,
) -> None:
    import torch

    if done_path.exists():
        done_meta = json.loads(done_path.read_text())
        if done_meta.get("manifest_sha256") == manifest_sha and done_meta.get("rows") == len(shard_rows):
            print(f"olens11 {set_name} L{layer} shard {shard}/{n_shards}: already done, skipped", flush=True)
            return
        sys.exit(f"stale done marker {done_path}; remove outputs before rerunning")

    written = 0
    if jsonl_path.exists():
        # Strict resume validation: verify prior runs.jsonl manifest matches AND every existing row matches shard_rows prefix
        if not runs_path.exists():
            sys.exit(f"{jsonl_path} exists without {runs_path}; cannot safely resume")
        for rline in runs_path.read_text(encoding="utf-8").splitlines():
            if rline.strip() and json.loads(rline).get("manifest_sha256") != manifest_sha:
                sys.exit(f"{runs_path}: existing run has different manifest_sha256; remove before rerun")
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    sys.exit(f"{jsonl_path}: truncated last line; clean before resume")
                rec = json.loads(line)
                exp_k, exp_j = shard_rows[written]
                if rec.get("key") != exp_k or rec.get("pos_index") != exp_j or rec.get("layer") != layer:
                    sys.exit(f"{jsonl_path}: row {written} mismatch on resume")
                written += 1
    todo = shard_rows[written:]
    seed = shard_seed(set_name, layer, shard, written)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    run_rec = dict(
        tool="olens11",
        set=set_name,
        policies=policies,
        layer=layer,
        shard=shard,
        n_shards=n_shards,
        batch=batch,
        rows_written_before=written,
        seed=seed,
        manifest_sha256=manifest_sha,
        started_unix=time.time(),
        lens_repo=LENS_ADAPTER_REPO,
        lens_subdir=LENS_ADAPTER_SUBDIR,
        lens_revision=LENS_ADAPTER_REVISION,
        lens_base=LENS_BASE_REPO,
        lens_base_revision=LENS_BASE_REVISION,
        lens_meta=lens_meta,
        versions=found,
        transform="unit",
        alpha=ALPHA,
        prompt_kind="concepts_raw",
        prompt_text=prompts[layer].text,
        prompt_sha256=sha256_text(prompts[layer].text),
        sampling=dict(
            temperature=temperature,
            top_p=top_p,
            top_k=0 if temperature > 0 else None,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            ban_template=ban_template,
        ),
    )
    with runs_path.open("a", encoding="utf-8") as rf:
        rf.write(json.dumps(run_rec) + "\n")

    t0 = time.time()
    print(f"olens11 {set_name} L{layer} shard {shard}/{n_shards}: {len(shard_rows)} rows, {written} done, {len(todo)} to do", flush=True)
    with jsonl_path.open("a", encoding="utf-8") as out_f:
        for start in range(0, len(todo), batch):
            chunk = todo[start : start + batch]
            vecs = torch.stack([acts_flat[k][j, li, :] for k, j in chunk], dim=0)
            gen = generate_batch(
                model,
                tok,
                prompts[layer],
                vecs,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                ban_template=ban_template,
            )
            texts = tok.batch_decode(gen, skip_special_tokens=True)
            last_ids = gen[:, -1].tolist()
            width = gen.shape[1]
            lines = []
            for idx, ((key, pos_idx), text) in enumerate(zip(chunk, texts)):
                hit_max = bool(width == max_new_tokens and last_ids[idx] not in stops)
                lines.append(
                    json.dumps(
                        dict(
                            key=key,
                            pos_index=pos_idx,
                            layer=layer,
                            explanation=text,
                            explanation_sha256=sha256_text(text),
                            explanation_len=len(text),
                            hit_max_tokens=hit_max,
                        )
                    )
                    + "\n"
                )
            out_f.writelines(lines)
            out_f.flush()
            done_now = written + start + len(chunk)
            if (start // batch) % 4 == 0 or done_now == len(shard_rows):
                dt = max(1e-3, time.time() - t0)
                rate = (start + len(chunk)) / dt
                print(
                    f"olens11 {set_name} L{layer} shard {shard}/{n_shards}: {done_now}/{len(shard_rows)} ({rate:.1f} r/s, {dt:.1f}s)",
                    flush=True,
                )

    write_json(
        done_path,
        dict(
            set=set_name,
            layer=layer,
            shard=shard,
            n_shards=n_shards,
            rows=len(shard_rows),
            manifest_sha256=manifest_sha,
            seconds=round(time.time() - t0, 2),
        ),
    )


def fan_out_read(args, layers: list[int]) -> None:
    if args.gpus == "all":
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], check=True, text=True, capture_output=True
        ).stdout
        gpus = [x.strip() for x in out.splitlines() if x.strip()]
    else:
        gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]

    all_units = [(L, s) for L in layers for s in range(args.n_shards)]
    buckets = {g: all_units[i :: len(gpus)] for i, g in enumerate(gpus) if all_units[i :: len(gpus)]}
    failures: list[str] = []
    lock = threading.Lock()
    script = str(Path(__file__).resolve())

    def worker(gpu: str, units: list[tuple[int, int]]):
        unit_spec = ",".join(f"{L}:{s}" for L, s in units)
        log_path = args.root / "logs" / f"{args.set}_olens11_gpu{gpu}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            script,
            "read",
            "--root",
            str(args.root),
            "--set",
            args.set,
            "--policies",
            args.policies,
            "--n-shards",
            str(args.n_shards),
            "--units",
            unit_spec,
            "--batch",
            str(args.batch),
            "--temperature",
            str(args.temperature),
            "--top-p",
            str(args.top_p),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--min-new-tokens",
            str(args.min_new_tokens),
        ]
        if not args.ban_template:
            cmd.append("--no-ban-template")
        if args.no_merge:
            cmd.append("--no-merge")
        with log_path.open("a") as f:
            code = subprocess.run(
                cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=f, stderr=subprocess.STDOUT
            ).returncode
        print(f"GPU {gpu}: olens11 exit {code} ({len(units)} units, log {log_path})", flush=True)
        if code != 0:
            with lock:
                failures.append(f"GPU {gpu} failed (exit {code}, see {log_path})")

    threads = [threading.Thread(target=worker, args=(g, u)) for g, u in buckets.items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        sys.exit("\n".join(failures))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--root", type=Path, default=Path("/workspace"))
    p_dl.add_argument("--with-ar", action="store_true")

    p_st = sub.add_parser("selftest")
    p_st.add_argument("--root", type=Path, default=Path("/workspace"))
    p_st.add_argument("--set", required=True)
    p_st.add_argument("--policies", required=True)
    p_st.add_argument("--with-ar", action="store_true")

    p_rd = sub.add_parser("read")
    p_rd.add_argument("--root", type=Path, default=Path("/workspace"))
    p_rd.add_argument("--set", required=True)
    p_rd.add_argument("--policies", required=True)
    p_rd.add_argument("--layers", default=",".join(map(str, LAYERS)))
    p_rd.add_argument("--n-shards", type=int, default=8)
    p_rd.add_argument("--units", default=None, help="comma-separated L:shard pairs, e.g. 20:0,20:1")
    p_rd.add_argument("--gpus", default=None)
    p_rd.add_argument("--batch", type=int, default=512)
    p_rd.add_argument("--temperature", type=float, default=0.8)
    p_rd.add_argument("--top-p", type=float, default=0.95)
    p_rd.add_argument("--max-new-tokens", type=int, default=128)
    p_rd.add_argument("--min-new-tokens", type=int, default=0)
    p_rd.add_argument("--no-ban-template", dest="ban_template", action="store_false", default=True)
    p_rd.add_argument("--no-merge", action="store_true", default=False)

    a = ap.parse_args(argv)
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME must be set")
    if a.cmd == "download":
        cmd_download(a.root, a.with_ar)
        return 0
    pols = [x.strip() for x in a.policies.split(",") if x.strip()]
    if a.cmd == "selftest":
        cmd_selftest(a.root, a.set, pols, a.with_ar)
        return 0

    layers = [int(x.strip()) for x in a.layers.split(",") if x.strip()]
    if any(L not in LAYERS for L in layers):
        sys.exit(f"off-contract layer in {layers}; trained layers are {LAYERS}")
    if a.gpus is not None:
        fan_out_read(a, layers)
        return 0
    if a.units:
        units = [(int(p.split(":")[0]), int(p.split(":")[1])) for p in a.units.split(",") if p.strip()]
        if any(L not in LAYERS for L, _ in units):
            sys.exit(f"off-contract layer in --units {units}; trained layers are {LAYERS}")
    else:
        units = [(L, s) for L in layers for s in range(a.n_shards)]
    cmd_read(
        a.root,
        a.set,
        pols,
        layers,
        a.n_shards,
        units,
        a.batch,
        a.temperature,
        a.top_p,
        a.max_new_tokens,
        a.min_new_tokens,
        a.ban_template,
        merge=not a.no_merge,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
