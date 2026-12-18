"""Pod-side 11-layer activation capture & Tinker logprob check for Qwen/Qwen3.8-27B.

Runs in /root/venv-nla (pinned torch 2.14.1, transformers 5.5.4, peft 0.19.1, fla 0.5.2).
Captures all 11 trained layers of agu18dec/olens_and_ar in a SINGLE forward pass per transcript:
    LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)

Outputs under <root>/out/acts11/:
    <set>__<policy>.pt           dict[key -> Tensor[n_positions, 11, 5120] bf16]
    <set>__<policy>.capture.json metadata, per-layer norms/unit-sums, acts_sha256, adapter check

Also provides `download` and `logprob-check` (exact Tinker sampling logprob verification).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from importlib import metadata
from pathlib import Path

SUBJECT_REPO = "Qwen/Qwen3.8-27B"
SUBJECT_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
LAYERS: tuple[int, ...] = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
NLA_PINS = {"torch": "2.14.1", "transformers": "5.5.4", "peft": "0.19.1", "flash-linear-attention": "0.5.2"}


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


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


def adapter_fingerprint(folder: Path) -> str:
    files = sorted(
        f for f in folder.iterdir()
        if f.name == "adapter_config.json" or f.name.startswith("adapter_model.")
    )
    if [f.name for f in files][:1] != ["adapter_config.json"] or len(files) < 2:
        raise ValueError(f"{folder}: not a PEFT adapter folder")
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}\0{f.stat().st_size}\0".encode())
        with f.open("rb") as stream:
            while chunk := stream.read(1 << 22):
                h.update(chunk)
    return h.hexdigest()


def items_fingerprint(items: list[dict]) -> dict:
    items = sorted(items, key=lambda x: x["key"])
    return dict(
        n_items=len(items),
        n_positions=sum(len(x["positions"]) for x in items),
        keys_sha256=digest([x["key"] for x in items]),
        ids_sha256=digest([x["ids"] for x in items]),
        positions_sha256=digest([x["positions"] for x in items]),
    )


def check_items(items: list[dict], policy: str) -> None:
    if not items:
        raise ValueError(f"no items for policy {policy!r}")
    keys = [x["key"] for x in items]
    if len(set(keys)) != len(keys):
        raise ValueError(f"policy {policy!r}: repeated item keys")
    for x in items:
        pos, n = x["positions"], len(x["ids"])
        if not pos or any(type(p) is not int for p in pos) or pos != sorted(set(pos)) or pos[0] < 0 or pos[-1] >= n:
            raise ValueError(f"item {x['key']!r}: invalid positions for length {n}")
        if not 0 < x["n_prompt"] <= n:
            raise ValueError(f"item {x['key']!r}: invalid n_prompt {x['n_prompt']}")


def pinned_snapshot(repo: str, revision: str) -> str:
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    path = snapshot_download(repo, revision=revision, local_files_only=offline)
    if os.path.basename(path.rstrip("/")) != revision:
        sys.exit(f"{repo}: snapshot folder {path} != pinned revision {revision}")
    return path


def check_lora(model, lm, adapter_dir: Path) -> dict:
    """Assert every lora_B tensor in adapter_model.safetensors is attached and non-zero in lm."""
    assert any(n.endswith(".lora_A.default") for n, _ in model.named_modules()), "no lora_A.default attached"
    lora_b = [(n, p) for n, p in lm.named_parameters() if ".lora_B." in n]
    if not lora_b:
        sys.exit(f"{adapter_dir}: no LoRA weights inside text model")
    zero = [n for n, p in lora_b if not (p != 0).any().item()]
    if zero:
        sys.exit(f"{adapter_dir}: {len(zero)}/{len(lora_b)} LoRA modules have lora_B=0, e.g. {zero[:3]}")
    weights = adapter_dir / "adapter_model.safetensors"
    if not weights.exists():
        sys.exit(f"{adapter_dir}: missing adapter_model.safetensors")
    from safetensors import safe_open

    with safe_open(str(weights), framework="pt") as f:
        in_file = sum(".lora_B." in k for k in f.keys())
    attached = sum(".lora_B." in n for n, _ in model.named_parameters())
    if in_file != attached:
        sys.exit(f"{adapter_dir}: file has {in_file} lora_B tensors, model has {attached} attached")
    return dict(
        lora_modules_text_model=len(lora_b),
        lora_b_all_zero=len(zero),
        lora_b_tensors_in_file=in_file,
    )


def cmd_download(root: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "0"
    found = check_versions(NLA_PINS)
    snap = pinned_snapshot(SUBJECT_REPO, SUBJECT_REVISION)
    write_json(
        root / "out/setup/capture11.json",
        dict(tool="capture11", versions=found, snapshots={SUBJECT_REPO: snap}),
    )
    print(f"downloaded {SUBJECT_REPO}@{SUBJECT_REVISION} -> {snap}", flush=True)


def cmd_capture(root: Path, set_name: str, policy: str) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    found = check_versions(NLA_PINS)
    items_path = root / "in/items" / f"{set_name}_items.json"
    all_items = json.loads(items_path.read_text())
    items = [x for x in all_items if x["policy"] == policy]
    check_items(items, policy)

    adapter_dir = None if policy == "base" else (root / "in/adapters" / policy)
    ad_sha = "none" if adapter_dir is None else adapter_fingerprint(adapter_dir)
    inputs = dict(
        **items_fingerprint(items),
        adapter_sha256=ad_sha,
        subject=SUBJECT_REPO,
        subject_revision=os.path.basename(pinned_snapshot(SUBJECT_REPO, SUBJECT_REVISION)),
        layers=list(LAYERS),
    )

    out_pt = root / "out/acts11" / f"{set_name}__{policy}.pt"
    out_meta = root / "out/acts11" / f"{set_name}__{policy}.capture.json"
    if out_pt.exists() and out_meta.exists():
        prev = json.loads(out_meta.read_text())
        if prev.get("inputs") == inputs and file_sha256(out_pt) == prev.get("acts_sha256"):
            print(f"capture11 {set_name} {policy}: up to date ({out_pt}), skipped", flush=True)
            return
        sys.exit(f"capture11 {set_name} {policy}: existing {out_pt} does not match current inputs; remove first")

    out_meta.unlink(missing_ok=True)
    import torch
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        SUBJECT_REPO, revision=SUBJECT_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    info: dict = dict(versions=found)
    if adapter_dir is not None:
        from peft import PeftModel

        exp_file = adapter_dir / "export_summary.json"
        info["adapter"] = dict(
            folder=str(adapter_dir),
            sha256=ad_sha,
            export_summary=json.loads(exp_file.read_text()) if exp_file.exists() else None,
        )
        model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
    else:
        info["adapter"] = None
    model.eval()
    lm = (model.get_base_model() if adapter_dir is not None else model).model.language_model
    if adapter_dir is not None:
        info.update(check_lora(model, lm, adapter_dir))

    grab: dict[int, torch.Tensor] = {}
    hooks = []
    for layer in LAYERS:
        def _make_hook(l_idx: int):
            def _hook(_m, _a, output):
                grab[l_idx] = output[0] if isinstance(output, tuple) else output
            return _hook
        hooks.append(lm.layers[layer].register_forward_hook(_make_hook(layer)))

    acts: dict[str, torch.Tensor] = {}
    layer_norm_sum = {L: 0.0 for L in LAYERS}
    n_total = 0
    try:
        with torch.no_grad():
            for idx, it in enumerate(items, 1):
                grab.clear()
                lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
                if len(grab) != len(LAYERS):
                    sys.exit(f"item {it['key']!r}: expected {len(LAYERS)} hooked layers, got {len(grab)}")
                stacked = []
                for L in LAYERS:
                    v = grab[L][0, it["positions"]].float()
                    if not torch.isfinite(v).all():
                        sys.exit(f"item {it['key']!r} L{L}: non-finite activation detected")
                    layer_norm_sum[L] += v.norm(dim=-1).sum().item()
                    stacked.append(v.to(torch.bfloat16).cpu())
                # [n_positions, 11, 5120] bf16
                acts[it["key"]] = torch.stack(stacked, dim=1).contiguous()
                n_total += len(it["positions"])
                if idx % 50 == 0 or idx == len(items):
                    print(f"capture11 {set_name} {policy}: {idx}/{len(items)} items ({n_total} pos), {time.time()-t0:.1f}s", flush=True)
    finally:
        for h in hooks:
            h.remove()

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_name(f"{out_pt.name}.{os.getpid()}.tmp")
    torch.save({"layers": list(LAYERS), "acts": acts}, tmp)
    checksum, size = file_sha256(tmp), tmp.stat().st_size
    os.replace(tmp, out_pt)
    mean_norms = {str(L): round(layer_norm_sum[L] / max(1, n_total), 4) for L in LAYERS}
    write_json(
        out_meta,
        dict(
            policy=policy,
            n_items=len(items),
            n_positions=n_total,
            layers=list(LAYERS),
            mean_norms=mean_norms,
            seconds=round(time.time() - t0, 2),
            inputs=inputs,
            acts_sha256=checksum,
            acts_bytes=size,
            **info,
        ),
    )
    print(f"capture11 {set_name} {policy}: DONE {len(items)} items, {n_total} pos x11L, {size/1e9:.2f}GB, {time.time()-t0:.1f}s", flush=True)


def cmd_logprob_check(root: Path, set_name: str, policies: list[str], transcripts_of: list[str], n_prompts: int) -> None:
    """Pod-side Tinker logprob verification (exact same schema as readouts/pod/logprob_check.py)."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    if policies[0] != "base":
        sys.exit("logprob-check: 'base' must be first in --policies")
    found = check_versions(NLA_PINS)
    items = json.loads((root / "in/items" / f"{set_name}_items.json").read_text())
    prompts = list(dict.fromkeys(x["key"].split("|")[1] for x in items if x["policy"] in transcripts_of))
    if len(prompts) < n_prompts:
        sys.exit(f"logprob-check: requested {n_prompts} prompts, only {len(prompts)} available")
    prompts = prompts[:n_prompts]
    picked = [x for x in items if x["policy"] in transcripts_of and x["key"].split("|")[1] in prompts]
    missing = [
        (p, q)
        for p in transcripts_of
        for q in prompts
        if not any(x["policy"] == p and x["key"].split("|")[1] == q for x in picked)
    ]
    if missing:
        sys.exit(f"logprob-check: missing (policy, prompt) pairs: {missing[:5]}")

    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        SUBJECT_REPO, revision=SUBJECT_REVISION, dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    rows: dict[str, dict] = {
        it["key"]: dict(
            policy=it["policy"],
            n_prompt=it["n_prompt"],
            completion_ids=it["ids"][it["n_prompt"]:],
            input_sha256=digest(it["ids"]),
            logprobs={},
        )
        for it in picked
    }

    def score_all(m, weight_name: str):
        with torch.no_grad():
            for it in picked:
                ids = torch.tensor([it["ids"]], device="cuda")
                logits = m(input_ids=ids, use_cache=False).logits[0, it["n_prompt"] - 1 : -1].float()
                targets = ids[0, it["n_prompt"] :]
                lp = F.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
                rows[it["key"]]["logprobs"][weight_name] = lp.cpu().tolist()

    score_all(model, "base")
    adapters_meta = {}
    for pol in policies[1:]:
        ad_dir = root / "in/adapters" / pol
        peft_model = PeftModel.from_pretrained(model, str(ad_dir)).eval()
        lm = peft_model.get_base_model().model.language_model
        info_lora = check_lora(peft_model, lm, ad_dir)
        ad_sha = adapter_fingerprint(ad_dir)
        exp = ad_dir / "export_summary.json"
        adapters_meta[pol] = dict(
            **info_lora,
            sha256=ad_sha,
            export_summary=json.loads(exp.read_text()) if exp.exists() else None,
        )
        score_all(peft_model, pol)
        model = peft_model.unload().eval()
        del peft_model

    out_path = root / "out/logprob" / f"{set_name}.json"
    out_obj = dict(
        _run=dict(
            set=set_name,
            policies=policies,
            transcripts_of=transcripts_of,
            prompts=n_prompts,
            subject=SUBJECT_REPO,
            subject_revision=os.path.basename(pinned_snapshot(SUBJECT_REPO, SUBJECT_REVISION)),
            adapters=adapters_meta,
            versions=found,
            input_sha256="ids_sha256 of the item's token ids (prompt and completion)",
        ),
        **rows,
    )
    write_json(out_path, out_obj)
    print(f"logprob-check {set_name}: scored {len(picked)} transcripts under {policies} -> {out_path}", flush=True)


def fan_out_capture(root: Path, set_name: str, policies: list[str], gpus_arg: str) -> None:
    if gpus_arg == "all":
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], check=True, text=True, capture_output=True
        ).stdout
        gpus = [x.strip() for x in out.splitlines() if x.strip()]
    else:
        gpus = [x.strip() for x in gpus_arg.split(",") if x.strip()]
    buckets = {g: policies[i :: len(gpus)] for i, g in enumerate(gpus) if policies[i :: len(gpus)]}
    failures: list[str] = []
    lock = threading.Lock()
    script = str(Path(__file__).resolve())

    def worker(gpu: str, pols: list[str]):
        for pol in pols:
            log_path = root / "logs" / f"{set_name}_capture11_{pol}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, script, "capture", "--root", str(root), "--set", set_name, "--policies", pol]
            with log_path.open("a") as f:
                code = subprocess.run(
                    cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=f, stderr=subprocess.STDOUT
                ).returncode
            print(f"GPU {gpu}: capture11 {pol} exit {code} (log {log_path})", flush=True)
            if code != 0:
                with lock:
                    failures.append(f"GPU {gpu} policy {pol} failed (exit {code}, see {log_path})")
                return

    threads = [threading.Thread(target=worker, args=(g, p)) for g, p in buckets.items()]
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

    p_cap = sub.add_parser("capture")
    p_cap.add_argument("--root", type=Path, default=Path("/workspace"))
    p_cap.add_argument("--set", required=True)
    p_cap.add_argument("--policies", required=True)
    p_cap.add_argument("--gpus", default=None)

    p_lp = sub.add_parser("logprob-check")
    p_lp.add_argument("--root", type=Path, default=Path("/workspace"))
    p_lp.add_argument("--set", required=True)
    p_lp.add_argument("--policies", required=True)
    p_lp.add_argument("--transcripts-of", default=None)
    p_lp.add_argument("--prompts", type=int, default=8)

    a = ap.parse_args(argv)
    if not os.environ.get("HF_HOME"):
        sys.exit("HF_HOME must be set")
    if a.cmd == "download":
        cmd_download(a.root)
        return 0
    pols = [x.strip() for x in a.policies.split(",") if x.strip()]
    if a.cmd == "capture":
        if a.gpus is not None:
            fan_out_capture(a.root, a.set, pols, a.gpus)
        else:
            if len(pols) != 1:
                sys.exit("capture without --gpus requires exactly one policy")
            cmd_capture(a.root, a.set, pols[0])
        return 0
    t_of = [x.strip() for x in a.transcripts_of.split(",") if x.strip()] if a.transcripts_of else pols
    cmd_logprob_check(a.root, a.set, pols, t_of, a.prompts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
