"""capture: the layer-42 activations of Qwen3.8-27B, with a policy's PEFT adapter or none ("base"), at the items'
positions. A port of modal_app.capture (TruthfulAI-research/motivated-reasoning-interp, commit 70b5b7d,
judged_bias/nla): the model class, bf16, the forward hook on decoder layer 42 of the text model (HF
hidden_states[43]), one forward pass per item, and the sum and count of the sqrt(d)-normalized vectors are his. Ours:
the pinned model revision (his code loads the newest), the checks of the environment, the items and the adapter, and
the files.

Writes out/acts/<set>__<policy>.pt = {key: [n_positions, d] bf16} and <set>__<policy>.capture.json (Adam's record
{policy, n, sum, seconds} plus what was loaded: `inputs`, the fingerprint of the items, the adapter and the model
revision; `acts_sha256` and `acts_bytes` of the .pt file written with the record; `adapter`, the adapter's folder,
its fingerprint and its export_summary.json (the Tinker checkpoint it was exported from); the package versions). A
rerun skips a policy whose two files exist, belong together and were made from the inputs given now; with other
inputs, or with a .pt file that is not the record's, it stops.

Needs the NLA environment (setup.sh nla), as Adam's capture runs in the NLA image.
"""

import json
import os
import sys
import time

from shards import (NLA_PINS, REMOVE_FIRST, Layout, acts_problem, adapter_fingerprint, capture_fingerprint,
                    file_sha256, input_changes, items_fingerprint, versions, write_json)

SUBJECT = "Qwen/Qwen3.8-27B"
# main on 2026-11-14. Its last commit (2026-11-07) changed the chat template and the tokenizer config, not the weights.
SUBJECT_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
LAYER = 42


def check_items(items: list[dict], policy: str) -> None:
    """Fail on items the forward pass would read wrongly without an error (a negative index reads from the end)."""
    if not items:
        raise ValueError(f"no items for policy {policy!r}")
    keys = [x["key"] for x in items]
    if len(set(keys)) != len(keys):
        raise ValueError(f"policy {policy!r}: repeated item keys")
    for x in items:
        pos, n = x["positions"], len(x["ids"])
        if not pos or any(type(p) is not int for p in pos) or pos != sorted(set(pos)) or pos[0] < 0 or pos[-1] >= n:
            raise ValueError(f"item {x['key']!r}: positions must be distinct sorted token indices in 0..{n - 1}")
        if not 0 < x["n_prompt"] <= n:
            raise ValueError(f"item {x['key']!r}: n_prompt {x['n_prompt']} is not in 1..{n}")


def pinned_snapshot(repo: str, revision: str, **kwargs) -> str:
    """The local folder of a repository at its pinned revision; stops when the folder is not that revision's. Offline
    (every command but download), only the local files are looked at: huggingface_hub then also checks them against
    the file list it stored at the download, and fails when one is missing."""
    from huggingface_hub import snapshot_download

    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    path = snapshot_download(repo, revision=revision, local_files_only=offline, **kwargs)
    if os.path.basename(path.rstrip("/")) != revision:
        sys.exit(f"{repo}: the snapshot folder {path} is not the pinned revision {revision}")
    return path


def subject_revision() -> str:
    """The revision of the subject model that a load takes: the name of its snapshot folder, which is the pin."""
    return os.path.basename(pinned_snapshot(SUBJECT, SUBJECT_REVISION))


def policy_items(layout: Layout, set_name: str, policy: str, items: list[dict] | None = None) -> list[dict]:
    if items is None:
        items = json.loads(layout.items(set_name).read_text())
    items = [x for x in items if x["policy"] == policy]
    check_items(items, policy)
    return items


def pushed_set(layout: Layout, set_name: str) -> dict:
    """What the host pushed for the set: the sha256 of its items file and the fingerprint of each policy's adapter,
    which the host checked against the checkpoint that sampled the policy's transcripts. `podrun.py push` removes
    this file before it copies and writes it when every copy is done, so a push that was cut off leaves none. Stops
    when it is missing or when the items file on the pod is another one."""
    marker = layout.pushed(set_name)
    if not marker.exists():
        sys.exit(f"{marker} is missing: the push of set {set_name} did not finish. Push the set again.")
    pushed = json.loads(marker.read_text())
    if file_sha256(layout.items(set_name)) != pushed["items_sha256"]:
        sys.exit(f"{layout.items(set_name)} is not the items file that was pushed with the set ({marker}). Push the "
                 f"set again.")
    return pushed


def current_inputs(layout: Layout, policy: str, items: list[dict], pushed: dict, revision: str) -> dict:
    """The fingerprint of what a capture of this policy reads now: its items, its adapter, the model revision.
    `pushed` is the set's push record (pushed_set): the adapter on the pod must be the one pushed with the set.
    `revision`: capture, which loads the model, gives the snapshot it loads (subject_revision); the tools give the
    pin, so that a stored capture of another revision is refused without the model being on the pod."""
    adapter = "none"
    if policy != "base":
        adapter = adapter_fingerprint(layout.adapter(policy))
        if adapter != pushed["adapters"].get(policy):
            sys.exit(f"{layout.adapter(policy)} is not the adapter that was pushed with this set and checked "
                     f"against the items' summary: a later push replaced it, or a push was cut off. Push the set "
                     f"again.")
    return dict(items_fingerprint(items), adapter_sha256=adapter, subject=SUBJECT, subject_revision=revision,
                layer=LAYER)


def adapter_record(layout: Layout, policy: str, inputs: dict) -> dict | None:
    """Which adapter a capture used, for its record: the folder, the fingerprint and the adapter's
    export_summary.json, which names the Tinker checkpoint (sampler_path) it was exported from."""
    if policy == "base":
        return None
    summary = layout.adapter(policy) / "export_summary.json"
    return dict(folder=str(layout.adapter(policy)), sha256=inputs["adapter_sha256"],
                export_summary=json.loads(summary.read_text()) if summary.exists() else None)


def stored_capture(layout: Layout, set_name: str, policy: str, now: dict) -> dict:
    """The fingerprint of the policy's stored capture (shards.capture_fingerprint). Stops when the inputs given now
    (`now`) differ from the record's, or when the activations file is not the one the record was written with."""
    path, acts = layout.capture_summary(set_name, policy), layout.acts(set_name, policy)
    if not path.exists() or not acts.exists():
        sys.exit(f"set {set_name}, policy {policy}: no stored activations ({path}): run capture first")
    record = json.loads(path.read_text())
    changed = input_changes(record.get("inputs"), now)
    if changed:
        sys.exit(f"set {set_name}, policy {policy}: {acts} was captured from other inputs than the pod has now: "
                 f"{'; '.join(changed)}. {REMOVE_FIRST}")
    problem = acts_problem(acts, record)
    if problem:
        sys.exit(f"set {set_name}, policy {policy}: {acts} and {path.name} do not belong together: {problem}. A "
                 f"copy that was interrupted between the two files leaves such a pair. Remove both; capture then "
                 f"makes them again. Reads of the set were made from another activations file: the tools will "
                 f"refuse them until they are removed too. {REMOVE_FIRST}")
    return capture_fingerprint(record)


def verify_captures(layout: Layout, set_name: str, policies: list[str]) -> dict:
    """For the tools: {policy: capture fingerprint}, after checking each record against the pod's items file, adapter
    and model revision, and each activations file against its record."""
    pushed = pushed_set(layout, set_name)
    items = json.loads(layout.items(set_name).read_text())
    return {p: stored_capture(layout, set_name, p, current_inputs(
        layout, p, policy_items(layout, set_name, p, items), pushed, SUBJECT_REVISION)) for p in policies}


def check_lora(model, lm, adapter_dir, allow_zero: bool) -> dict:
    """The adapter's LoRA modules must be attached to the text model and carry the adapter's weights. PEFT loads an
    adapter whose tensor names do not match the model without an error, and the model then computes the base model's
    activations: such tensors are left out, and the modules they were meant for keep lora_B = 0."""
    assert any(n.endswith(".lora_A.default") for n, _ in model.named_modules())  # Adam's check
    lora_b = [(n, p) for n, p in lm.named_parameters() if ".lora_B." in n]
    if not lora_b:
        sys.exit(f"{adapter_dir}: no LoRA weights inside the text model")
    zero = [n for n, p in lora_b if not (p != 0).any().item()]
    if zero and not allow_zero:
        sys.exit(f"{adapter_dir}: {len(zero)} of {len(lora_b)} LoRA modules of the text model have lora_B = 0, e.g. "
                 f"{zero[:3]}: their weights were not loaded (or never trained). --allow-zero-lora goes on anyway.")
    info = dict(lora_modules_text_model=len(lora_b), lora_b_all_zero=len(zero))
    weights = adapter_dir / "adapter_model.safetensors"
    if weights.exists():
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt") as f:
            in_file = sum(".lora_B." in k for k in f.keys())
        attached = sum(".lora_B." in n for n, _ in model.named_parameters())
        if in_file != attached:
            sys.exit(f"{adapter_dir}: the adapter file has {in_file} lora_B tensors, the model has {attached} LoRA "
                     f"modules: some tensors were not loaded")
        info["lora_b_tensors_in_file"] = in_file
    else:
        info["lora_b_tensors_in_file"] = None
        print(f"{adapter_dir}: no adapter_model.safetensors, so its tensors were not counted against the model's "
              f"LoRA modules", flush=True)
    return info


def capture(layout: Layout, set_name: str, policy: str, allow_zero_lora: bool = False) -> None:
    out, summary = layout.acts(set_name, policy), layout.capture_summary(set_name, policy)
    pushed = pushed_set(layout, set_name)
    items = policy_items(layout, set_name, policy)
    inputs = current_inputs(layout, policy, items, pushed, subject_revision())
    if out.exists() and summary.exists():
        stored_capture(layout, set_name, policy, inputs)
        print(f"capture {set_name} {policy}: {out} exists for these inputs, skipped", flush=True)
        return

    found = versions(NLA_PINS)
    summary.unlink(missing_ok=True)  # a record without its activations file: never left beside the new file

    import math

    import torch
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(SUBJECT, revision=SUBJECT_REVISION, dtype=torch.bfloat16,
                                                        device_map="cuda")
    info = dict(versions=found, adapter=adapter_record(layout, policy, inputs))
    if policy != "base":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(layout.adapter(policy))).eval()
    model.eval()
    lm = (model.get_base_model() if policy != "base" else model).model.language_model
    if policy != "base":
        info.update(check_lora(model, lm, layout.adapter(policy), allow_zero_lora))
    grab = {}
    lm.layers[LAYER].register_forward_hook(lambda m, a, o: grab.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    acts, total, n = {}, None, 0
    with torch.no_grad():
        for it in items:
            lm(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False)
            v = grab["h"][0, it["positions"]].float()
            if not torch.isfinite(v).all():
                sys.exit(f"item {it['key']!r}: an activation is not finite")
            acts[it["key"]] = v.to(torch.bfloat16).cpu()
            vn = v / v.norm(dim=-1, keepdim=True) * math.sqrt(v.shape[-1])
            total = vn.sum(0) if total is None else total + vn.sum(0)
            n += len(vn)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    torch.save(acts, tmp)
    checksum, size = file_sha256(tmp), tmp.stat().st_size
    os.replace(tmp, out)
    write_json(summary, dict(policy=policy, n=n, sum=total.cpu().tolist(), seconds=time.time() - t0, inputs=inputs,
                             acts_sha256=checksum, acts_bytes=size, **info))
    print(f"capture {set_name} {policy}: {len(items)} items, {n} positions, {time.time() - t0:.0f}s", flush=True)
