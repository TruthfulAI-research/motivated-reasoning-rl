"""A Tinker LoRA export for zai-org/GLM-5.3-Flash -> the two parts that glm_lens_engine.py loads.

    python glm_lens_convert.py <dir with adapter_config.json and adapter_model.safetensors> <out> [--zero-experts]

  <out>/peft/                 a PEFT adapter for the Hugging Face model: every tensor that sits on an nn.Linear
                              (attention projections, the dense MLPs of blocks 0 to 2, the shared experts, the output
                              head), renamed: base_model.model.model.layers.N -> base_model.model.model.language_model
                              .layers.N, and base_model.model.model.lm_head -> base_model.model.lm_head.
                              target_modules is the list of exactly these modules (Tinker writes "all-linear", which
                              would wrap every linear layer of the Hugging Face model, the vision tower included).
  <out>/experts.safetensors   the routed experts' factors (Tinker: mlp.experts.w1, w2, w3, stacked over the 288
                              experts of a block, the factor on the hidden-size side shared by all experts), for
                              glm_lens_engine.ExpertLoRA, as layers.<N>.<w1|w2|w3>.<lora_A|lora_B>
  <out>/manifest.json         counts, the sums that the engine's load_policy handler compares (of the absolute
                              values of the lora_A and of the lora_B tensors, for each part), the sha256 of the
                              source file, and the checkpoint's identity when the export's folder holds one
                              (identity.json, written by glm_lens_fetch_adapters.py: the policy's name and the
                              Tinker paths of the checkpoint the export was made from)
--zero-experts writes zeros for the routed experts' factors (a control).

A rank-32 export of Tinker's default LoRA on this model (2026-11-30) has 862 tensors: 610 on 305 nn.Linear modules
and 252 on the routed experts of blocks 3 to 44. An export with other tensor names is refused (NAMES_SHA256: a
tensor that is missing would otherwise only make the adapter smaller, and the counts would be taken from the export
itself). The statements of convert() that write the two parts are those of the script that made the adapters of the
hardware check of 2026-11-30 (glm_lens_engine.py); they were put into a function so that the tests can call it.
"""
import hashlib, json, os, re, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file


# sha256 of the sorted tensor names, joined by new lines, of a rank-32 export of Tinker's default LoRA on
# GLM-5.3-Flash (read from an export's header on 2026-11-30): 862 names
NAMES_SHA256 = "03c2e5ee82e18bb8b0e18f9c9171a907640b0f03404712e9c4ca69989640f4bf"
N_PEFT_TENSORS, N_PEFT_MODULES, N_EXPERT_TENSORS, EXPERT_LAYERS = 610, 305, 252, list(range(3, 45))


def check_names(names):
    """Raises ValueError unless the export's tensors are exactly the 862 of Tinker's default LoRA on this model."""
    got = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    if got != NAMES_SHA256:
        raise ValueError(f"the export has {len(names)} tensors whose names are not those of Tinker's default LoRA on "
                         f"GLM-5.3-Flash (862 names, sha256 {NAMES_SHA256[:12]}...; this export: {got[:12]}...): a "
                         "tensor is missing or another module was trained")


def convert(src, out, zero=False):
    """Writes <out>/peft, <out>/experts.safetensors and <out>/manifest.json from the Tinker export in src; returns
    the manifest."""
    with safe_open(os.path.join(src, "adapter_model.safetensors"), "pt") as f:
        check_names(list(f.keys()))
    os.makedirs(os.path.join(out, "peft"), exist_ok=True)
    cfg = json.load(open(os.path.join(src, "adapter_config.json")))
    peft, experts, targets = {}, {}, set()
    with safe_open(os.path.join(src, "adapter_model.safetensors"), "pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            m = re.fullmatch(r"base_model\.model\.model\.layers\.(\d+)\.mlp\.experts\.(w[123])\.(lora_[AB])\.weight", k)
            if m:
                experts[f"layers.{m.group(1)}.{m.group(2)}.{m.group(3)}"] = torch.zeros_like(t) if zero else t
                continue
            if k.startswith("base_model.model.model.lm_head."):
                nk = k.replace("base_model.model.model.lm_head.", "base_model.model.lm_head.")
            else:
                assert k.startswith("base_model.model.model.layers."), k
                nk = k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.")
            peft[nk] = t
            targets.add(re.sub(r"\.lora_[AB]\.weight$", "", nk)[len("base_model.model."):])
    cfg.update(target_modules=sorted(targets), inference_mode=True, base_model_name_or_path="zai-org/GLM-5.3-Flash", task_type=None)
    assert cfg["r"] == 32 and cfg["lora_alpha"] == 32 and not cfg["use_rslora"] and not cfg["use_dora"], cfg
    json.dump(cfg, open(os.path.join(out, "peft", "adapter_config.json"), "w"), indent=1)
    save_file(peft, os.path.join(out, "peft", "adapter_model.safetensors"))
    save_file(experts, os.path.join(out, "experts.safetensors"))
    h = hashlib.sha256()
    with open(os.path.join(src, "adapter_model.safetensors"), "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    man = {"source_sha256": h.hexdigest(), "peft_tensors": len(peft), "peft_target_modules": len(targets), "expert_tensors": len(experts),
           "expert_layers": sorted({int(k.split('.')[1]) for k in experts}), "zero_experts": zero,
           "lora_B_abs_sum_peft": float(sum(v.float().abs().sum() for k, v in peft.items() if "lora_B" in k)),
           "lora_abs_sum_experts_B_side": float(sum(v.float().abs().sum() for k, v in experts.items() if k.endswith(("w1.lora_B", "w3.lora_B", "w2.lora_B"))))}
    man["lora_A_abs_sum_peft"] = float(sum(v.float().abs().sum() for k, v in peft.items() if "lora_A" in k))
    man["lora_abs_sum_experts_A_side"] = float(sum(v.float().abs().sum() for k, v in experts.items() if k.endswith("lora_A")))
    man["names_sha256"] = NAMES_SHA256
    identity = os.path.join(src, "identity.json")
    man["identity"] = json.load(open(identity)) if os.path.exists(identity) else None
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    return man


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1], sys.argv[2], zero="--zero-experts" in sys.argv)))
