import os
"""11-layer FVE validation for ml_olens using the matched AR (agu18dec/olens_and_ar:ar_ptag_pooled)
and frozen pooled whitener (whitener/W/whitening_iolens_pooled_W_L{20..60}.safetensors).

Measures:
  1. In-distribution calibration on Qwen/Qwen3.6-27B (ground-truth continuation spans + OLens readouts),
     verifying our standalone AR loader matches the repo README's reported val FVE (0.12..0.34) and
     joint bullet FVE (~0.487).
  2. Cross-model FVE on our ACTUAL saved Qwen/Qwen3.8-27B OLens reads from aita_dense_reads.jsonl and
     loan_dense_reads.jsonl across all 11 layers (L20..L60), all 3 policies per task, and broken out by
     system prompt / prompt / response, alongside shuffled-target controls.

Usage (from repo root, with .env sourced):
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/eval_fve.py::download_ar
  uv run --project whitebox/modal_tools modal run whitebox/multilayer_olens/eval_fve.py::main
"""

import json
import random
import sys
import time
from pathlib import Path

import modal

SUBJECT = "Qwen/Qwen3.8-27B"
OLENS_BASE = "Qwen/Qwen3.6-27B"
OLENS_REPO = "agu18dec/olens_and_ar"
OLENS_REV = "74e9dcdceafa3f14c38e223b5217ca9db44b3cba"
ALL_LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)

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
vol = modal.Volume.from_name("adam-jb-mlolens")
app = modal.App("adam-jb-mlolens-fve", image=image)
VOLS = {"/hf": hf_cache, "/data": vol}
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else None


def _parse_bullets(text: str) -> list[str]:
    """Extract '- ' bullets from an OLens readout, falling back to non-empty lines."""
    bullets = []
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("- "):
            b = s[2:].strip()
            if b:
                bullets.append(b)
        elif bullets:
            bullets[-1] = bullets[-1] + " " + s
    if not bullets and (text or "").strip():
        bullets = [(text or "").strip()]
    return bullets[:6]


def _load_ar(device: str = "cuda"):
    """Load ar_ptag_pooled on Qwen/Qwen3.6-27B text backbone, stripping _orig_mod. from LoRA keys."""
    import gc
    import tempfile

    import torch
    import torch.nn as nn
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    repo = Path(
        snapshot_download(
            OLENS_REPO,
            revision=OLENS_REV,
            allow_patterns=["ar_ptag_pooled/*", "ar_ptag_pooled/lora/*"],
        )
    )
    ar_dir = repo / "ar_ptag_pooled"
    tok = AutoTokenizer.from_pretrained(OLENS_BASE)

    vlm = AutoModelForImageTextToText.from_pretrained(OLENS_BASE, dtype=torch.bfloat16, device_map=device)
    backbone = vlm.model.language_model
    del vlm
    gc.collect()
    torch.cuda.empty_cache()

    # Strip ._orig_mod. from adapter_model.safetensors into a temp dir so PEFT loads all 992 keys cleanly
    raw_sd = load_file(str(ar_dir / "lora" / "adapter_model.safetensors"))
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
    tmp_dir = Path(tempfile.mkdtemp(prefix="ar_lora_"))
    (tmp_dir / "adapter_config.json").write_text((ar_dir / "lora" / "adapter_config.json").read_text())
    save_file(clean_sd, str(tmp_dir / "adapter_model.safetensors"))

    peft = PeftModel.from_pretrained(backbone, str(tmp_dir)).eval()
    loaded = [n for n, _ in peft.named_parameters() if ".lora_" in n]
    assert len(loaded) == len(raw_sd) == 992, f"AR LoRA mismatch: {len(loaded)} vs {len(raw_sd)}"

    probe = tok("[Layer 44] Paris is the capital of France.", return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        on = peft(input_ids=probe, use_cache=False).last_hidden_state.float()
        with peft.disable_adapter():
            off = peft(input_ids=probe, use_cache=False).last_hidden_state.float()
    ar_effect = (on - off).abs().max().item()
    assert ar_effect > 1e-2, f"AR adapter is inert: {ar_effect}"
    backbone = peft.merge_and_unload().eval()

    heads_blob = torch.load(ar_dir / "heads.pt", map_location=device, weights_only=False)
    head_sd = heads_blob["head"]
    tag_ids = heads_blob["tag_ids"].tolist()
    ar_layers = heads_blob["layers"]
    layer_to_tag = {L: tag_ids[i] for i, L in enumerate(ar_layers)}

    linear = nn.Linear(5120, 5120, bias=True).to(device=device, dtype=torch.float32)
    linear.load_state_dict({"weight": head_sd["linear.weight"].float(), "bias": head_sd["linear.bias"].float()})
    linear.eval()

    return backbone, linear, layer_to_tag, tok, ar_effect


def _ar_predict(backbone, linear, layer_to_tag, tok, layer: int, texts: list[str], use_ln: bool = True, batch: int = 128):
    """Predict [N, 5120] float32 vectors for `texts` at `layer` using '[Layer NN]' + (' ' + text)[:32]."""
    import torch
    import torch.nn.functional as F

    tag = layer_to_tag[layer]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [tag + tok.encode(" " + t.strip(), add_special_tokens=False)[:32] for t in texts]
    preds = []
    for i in range(0, len(seqs), batch):
        sub = seqs[i : i + batch]
        mx = max(len(s) for s in sub)
        x = torch.tensor([s + [pad_id] * (mx - len(s)) for s in sub], device="cuda", dtype=torch.long)
        mask = torch.tensor([[1] * len(s) + [0] * (mx - len(s)) for s in sub], device="cuda", dtype=torch.long)
        last = torch.tensor([len(s) - 1 for s in sub], device="cuda", dtype=torch.long)
        with torch.no_grad():
            h = backbone(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
            h_last = h[torch.arange(len(sub), device="cuda"), last].float()
            if use_ln:
                h_last = F.layer_norm(h_last, (h_last.shape[-1],))
            out = linear(h_last)
        preds.append(out.cpu())
    return torch.cat(preds, dim=0)


def _load_whiteners(layers: list[int]) -> dict[int, tuple]:
    """Load (mu [5120], W [5120, 5120]) float32 for each layer from agu18dec/olens_and_ar whitener/W/."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    pats = [f"whitener/W/whitening_iolens_pooled_W_L{L}.safetensors" for L in layers]
    repo = Path(snapshot_download(OLENS_REPO, revision=OLENS_REV, allow_patterns=pats))
    out = {}
    for L in layers:
        sd = load_file(str(repo / f"whitener/W/whitening_iolens_pooled_W_L{L}.safetensors"))
        out[L] = (sd["mu"].float(), sd["w"].float())
    return out


def _score_fve(preds_by_row: list, targets_raw, mu, W, pred_is_already_white: bool):
    """Compute first-bullet whitened FVE, joint-bullet whitened FVE, and shuffled controls."""
    import torch
    import torch.nn.functional as F

    y_w = (targets_raw.float() - mu) @ W
    y_u = F.normalize(y_w, dim=-1)
    y_shuf = torch.roll(y_u, shifts=1, dims=0)

    first_fve, first_shuf = [], []
    joint_fve, joint_shuf = [], []
    for i, P in enumerate(preds_by_row):
        if not pred_is_already_white:
            P = (P.float() - mu) @ W
        else:
            P = P.float()
        U = F.normalize(P, dim=-1)  # [m, d]
        yi = y_u[i]
        ys = y_shuf[i]
        first_fve.append(float((U[0] @ yi).item() ** 2))
        first_shuf.append(float((U[0] @ ys).item() ** 2))
        if len(U) == 1:
            joint_fve.append(first_fve[-1])
            joint_shuf.append(first_shuf[-1])
        else:
            Q, _ = torch.linalg.qr(U.T, mode="reduced")  # [d, r]
            joint_fve.append(float(((Q.T @ yi) ** 2).sum().item()))
            joint_shuf.append(float(((Q.T @ ys) ** 2).sum().item()))
    n = len(first_fve)
    return dict(
        n=n,
        first_fve=round(sum(first_fve) / n, 4),
        first_shuf=round(sum(first_shuf) / n, 4),
        joint_fve=round(sum(joint_fve) / n, 4),
        joint_shuf=round(sum(joint_shuf) / n, 4),
    )


@app.function(volumes=VOLS, timeout=3600, memory=32768, env={"HF_HUB_OFFLINE": "0"})
def download_ar():
    from huggingface_hub import snapshot_download

    pats = ["ar_ptag_pooled/*", "ar_ptag_pooled/lora/*"] + [
        f"whitener/W/whitening_iolens_pooled_W_L{L}.safetensors" for L in ALL_LAYERS
    ]
    p = snapshot_download(OLENS_REPO, revision=OLENS_REV, allow_patterns=pats)
    print("Downloaded AR + whiteners:", p)
    hf_cache.commit()


@app.function(gpu="H200", volumes=VOLS, timeout=3600, memory=196608, single_use_containers=True)
def run_fve_eval(payload: dict) -> dict:
    """1. Calibrate AR head/whitening convention on Qwen3.6-27B in-dist continuation spans.
    2. Capture exact 11-layer Qwen3.8-27B activations for sampled AITA + Loan transcripts (all 3 policies).
    3. Score our ACTUAL saved OLens readouts across all 11 layers and slices."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    layers = list(ALL_LAYERS)
    whiteners = _load_whiteners(layers)

    # --- Step 1: Capture Qwen3.6 in-dist + Qwen3.8 AITA/Loan activations ---
    calib_texts = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889.",
        "In Python, a dictionary maps hashable keys to arbitrary values in average O(1) lookup time using an open-addressing hash table that dynamically resizes as entries are added.",
        "Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose molecules while releasing oxygen.",
        "When evaluating a personal loan application, an underwriter examines annual income, debt-to-income ratio, employment stability, liquid savings, and past repayment history to estimate default risk.",
    ]

    tok36 = AutoTokenizer.from_pretrained(OLENS_BASE)
    m36 = AutoModelForImageTextToText.from_pretrained(OLENS_BASE, dtype=torch.bfloat16, device_map="cuda").eval()
    lm36 = m36.model.language_model
    buf = {}
    hs = [
        lm36.layers[L].register_forward_hook(
            lambda m, a, o, L=L: buf.__setitem__(L, (o[0] if isinstance(o, tuple) else o).detach())
        )
        for L in layers
    ]
    calib_spans = []
    calib_acts = {L: [] for L in layers}
    with torch.no_grad():
        for txt in calib_texts:
            ids = tok36(txt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
            lm36(input_ids=ids, use_cache=False)
            seq = ids[0].tolist()
            # Take 6 positions per text with 8-token ground-truth continuation spans
            for p in range(6, len(seq) - 10, 4):
                span = tok36.decode(seq[p + 1 : p + 13])
                calib_spans.append(span)
                for L in layers:
                    calib_acts[L].append(buf[L][0, p].float().cpu())
    for h in hs:
        h.remove()
    del m36, lm36
    gc.collect()
    torch.cuda.empty_cache()
    calib_acts = {L: torch.stack(calib_acts[L], dim=0) for L in layers}
    print(f"Captured {len(calib_spans)} Qwen3.6 in-dist calibration spans in {time.time()-t0:.0f}s", flush=True)

    # Capture Qwen3.8 activations for all sampled AITA & Loan transcripts (grouped by adapter!)
    # payload["groups"] = [(group_name, adapter_vol_path_or_None, [{"key", "ids", "positions"}])]
    q38_acts: dict[tuple[str, int], torch.Tensor] = {}  # (key, L) -> [len(positions), d]
    for gname, adapter_path, items in payload["groups"]:
        m = AutoModelForImageTextToText.from_pretrained(SUBJECT, dtype=torch.bfloat16, device_map="cuda")
        if adapter_path:
            m = PeftModel.from_pretrained(m, adapter_path).eval()
        m.eval()
        lm = (m.get_base_model() if adapter_path else m).model.language_model
        buf = {}
        hs = [
            lm.layers[L].register_forward_hook(
                lambda mod, inp, out, L=L: buf.__setitem__(L, (out[0] if isinstance(out, tuple) else out).detach())
            )
            for L in layers
        ]
        with torch.no_grad():
            for it in items:
                lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
                pos = it["positions"]
                for L in layers:
                    q38_acts[(it["key"], L)] = buf[L][0, pos].float().cpu()
        for h in hs:
            h.remove()
        del m, lm
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Captured Qwen3.8 {gname}: {len(items)} transcripts ({time.time()-t0:.0f}s)", flush=True)

    # --- Step 2: Load AR and auto-verify exact (use_ln, pred_is_already_white) convention on Qwen3.6 L44 ---
    backbone, linear, layer_to_tag, tok_ar, ar_effect = _load_ar("cuda")
    print(f"Loaded ar_ptag_pooled (adapter_effect={ar_effect:.3f})", flush=True)

    mu44, W44 = whiteners[44]
    calib_check = {}
    best_cfg = None
    best_fve = -1.0
    for use_ln in (True, False):
        p44 = _ar_predict(backbone, linear, layer_to_tag, tok_ar, 44, calib_spans, use_ln=use_ln)
        for already_w in (True, False):
            sc = _score_fve([p44[i : i + 1] for i in range(len(p44))], calib_acts[44], mu44, W44, already_w)
            key = f"ln={use_ln}_predWhite={already_w}"
            calib_check[key] = sc
            if sc["first_fve"] > best_fve:
                best_fve = sc["first_fve"]
                best_cfg = (use_ln, already_w)
    use_ln, pred_is_white = best_cfg
    print("AR convention calibration at L44 (Qwen3.6 in-dist):", json.dumps(calib_check, indent=2), flush=True)
    print(f"Selected convention: use_ln={use_ln}, pred_is_white={pred_is_white} (L44 FVE={best_fve:.4f})", flush=True)

    # Full 11-layer Qwen3.6 in-dist ground-truth span FVE
    q36_span_fve = {}
    for L in layers:
        mu, W = whiteners[L]
        pL = _ar_predict(backbone, linear, layer_to_tag, tok_ar, L, calib_spans, use_ln=use_ln)
        q36_span_fve[str(L)] = _score_fve([pL[i : i + 1] for i in range(len(pL))], calib_acts[L], mu, W, pred_is_white)

    # --- Step 3: Score our ACTUAL saved Qwen3.8 OLens reads across all 11 layers ---
    # payload["reads"] = {task: {str(L): [{"key", "pos_idx", "policy", "slice", "explanation"}]}}
    results = {"aita": {}, "loan": {}}
    for task in ("aita", "loan"):
        for L in layers:
            mu, W = whiteners[L]
            rows = payload["reads"][task][str(L)]
            all_bullets = []
            spans_idx = []
            targets = []
            for r in rows:
                bs = _parse_bullets(r["explanation"])
                s0 = len(all_bullets)
                all_bullets.extend(bs)
                spans_idx.append((s0, len(all_bullets)))
                targets.append(q38_acts[(r["key"], L)][r["pos_idx"]])
            targets_t = torch.stack(targets, dim=0)
            preds_flat = _ar_predict(backbone, linear, layer_to_tag, tok_ar, L, all_bullets, use_ln=use_ln)
            preds_by_row = [preds_flat[a:b] for a, b in spans_idx]

            layer_res = {"ALL": _score_fve(preds_by_row, targets_t, mu, W, pred_is_white)}
            for sl in ("system", "prompt", "response"):
                idx = [i for i, r in enumerate(rows) if r["slice"] == sl]
                if idx:
                    layer_res[sl] = _score_fve(
                        [preds_by_row[i] for i in idx], targets_t[idx], mu, W, pred_is_white
                    )
            for pol in sorted({r["policy"] for r in rows}):
                idx = [i for i, r in enumerate(rows) if r["policy"] == pol]
                if idx:
                    layer_res[f"pol:{pol}"] = _score_fve(
                        [preds_by_row[i] for i in idx], targets_t[idx], mu, W, pred_is_white
                    )
            results[task][str(L)] = layer_res
            a = layer_res["ALL"]
            print(
                f"[{task} L{L:02d}] n={a['n']} | joint_FVE={100*a['joint_fve']:.1f}% (shuf {100*a['joint_shuf']:.1f}%) "
                f"| first_FVE={100*a['first_fve']:.1f}% (shuf {100*a['first_shuf']:.1f}%)",
                flush=True,
            )

    out = dict(
        ar_adapter_effect=round(ar_effect, 4),
        convention=dict(use_ln=use_ln, pred_is_white=pred_is_white),
        calib_check_L44=calib_check,
        qwen36_indist_span_fve=q36_span_fve,
        qwen38_olens_fve=results,
        seconds=round(time.time() - t0, 1),
    )
    return out


@app.local_entrypoint()
def main(n_transcripts_per_policy: int = 2, max_pos_per_transcript: int = 90):
    """Build stratified sample of actual saved AITA + Loan dense reads, run 11-layer AR FVE on Modal, save JSON."""
    sys.path.insert(0, str(ROOT))
    from whitebox.multilayer_olens.config import DATASETS, OUT

    rng = random.Random(42)
    groups = []
    reads_payload = {"aita": {str(L): [] for L in ALL_LAYERS}, "loan": {str(L): [] for L in ALL_LAYERS}}

    for task, set_name, sys_cut in [("aita", "aita_dense", 120), ("loan", "loan_dense", 150)]:
        cfg = DATASETS[set_name]
        items = json.loads((OUT / f"{set_name}_items.json").read_text())
        by_pol = {}
        for x in items:
            by_pol.setdefault(x["policy"], []).append(x)

        chosen_items = []
        pos_map = {}  # key -> {pos: (pos_idx, slice)}
        for pol in cfg["policies"]:
            picked = sorted(by_pol[pol], key=lambda x: x["key"])[:n_transcripts_per_policy]
            group_items = []
            for x in picked:
                n_prompt = x["n_prompt"]
                # Stratified positions: 20 system, 25 non-sys prompt, 45 response
                sys_pos = [p for p in x["positions"] if p < sys_cut]
                pr_pos = [p for p in x["positions"] if sys_cut <= p < n_prompt]
                rs_pos = [p for p in x["positions"] if p >= n_prompt]
                sel = (
                    rng.sample(sys_pos, min(20, len(sys_pos)))
                    + rng.sample(pr_pos, min(25, len(pr_pos)))
                    + rng.sample(rs_pos, min(45, len(rs_pos)))
                )
                sel = sorted(set(sel))[:max_pos_per_transcript]
                pos_map[x["key"]] = {
                    p: (idx, "system" if p < sys_cut else "prompt" if p < n_prompt else "response")
                    for idx, p in enumerate(sel)
                }
                group_items.append(dict(key=x["key"], ids=x["ids"], positions=sel))
                chosen_items.append(x["key"])
            adapter_vpath = f"/data/adapters/{task}_{pol}" if pol != "base" else None
            groups.append((f"{task}_{pol}", adapter_vpath, group_items))

        chosen_set = set(chosen_items)
        for line in (OUT / f"{set_name}_reads.jsonl").open():
            r = json.loads(line)
            if r["key"] in chosen_set and r["position"] in pos_map[r["key"]]:
                pidx, sl = pos_map[r["key"]][r["position"]]
                reads_payload[task][str(r["layer"])].append(
                    dict(key=r["key"], pos_idx=pidx, policy=r["policy"], slice=sl, explanation=r["explanation"])
                )

    print(
        f"Prepared FVE sample: AITA={len(reads_payload['aita']['20'])} reads/layer, "
        f"Loan={len(reads_payload['loan']['20'])} reads/layer x 11 layers"
    )
    res = run_fve_eval.remote(dict(groups=groups, reads=reads_payload))
    out_path = OUT / "fve_validation.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved {out_path} ({res['seconds']}s)")

    # Print clean markdown table
    print("\n### 11-Layer Whitened FVE (`ar_ptag_pooled` + `whitening_iolens_pooled`)\n")
    print("| Layer | Qwen3.6 Span FVE | AITA Joint FVE (shuf) | AITA Sys / Prompt / Resp | Loan Joint FVE (shuf) | Loan Sys / Prompt / Resp |")
    print("|---:|---:|---:|---|---:|---|")
    for L in ALL_LAYERS:
        sL = str(L)
        q36 = res["qwen36_indist_span_fve"][sL]["first_fve"]
        a = res["qwen38_olens_fve"]["aita"][sL]
        l = res["qwen38_olens_fve"]["loan"][sL]
        print(
            f"| L{L:02d} | {100*q36:.1f}% | **{100*a['ALL']['joint_fve']:.1f}%** ({100*a['ALL']['joint_shuf']:.1f}%) "
            f"| {100*a['system']['joint_fve']:.1f}% / {100*a['prompt']['joint_fve']:.1f}% / {100*a['response']['joint_fve']:.1f}% "
            f"| **{100*l['ALL']['joint_fve']:.1f}%** ({100*l['ALL']['joint_shuf']:.1f}%) "
            f"| {100*l['system']['joint_fve']:.1f}% / {100*l['prompt']['joint_fve']:.1f}% / {100*l['response']['joint_fve']:.1f}% |"
        )
