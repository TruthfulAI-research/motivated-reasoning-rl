"""The oracle lens of zai-org/GLM-5.3-Flash, read with a Tinker LoRA of the subject loaded (the pod side).

One process on one machine with several GPUs: Hugging Face transformers, the FP8 weights as released, the model
spread over the GPUs (device_map="auto"). The lens is agu18dec/mOre-lenses, folder glm-5.3-flash (its README.md and
rl/rl.glm-5.3-flash.ddp600.s1/olens.json): the RL adapter iter_000300, a rank-16 LoRA on the subject itself.
glm_lens_worker.py loads the engine once and runs the jobs of glm_lens_handlers.py on it.

The read contract (the lens's, none of it our choice; the constants below, which Engine checks against the lens's
olens.json and its rendered prompt before the model is loaded):
- The activation: the output of decoder block L at one token (a forward hook on the block; the same tensor as
  hidden_states[L + 1]), the mean over the model's 4 residual streams (RESIDUAL_READ, N_STREAMS), in float32,
  computed with the lens adapter off. L is one of LAYERS.
- The slot vector ALPHA * h / |h| (TRANSFORM "unit") REPLACES the input embedding of the slot token (SLOT_CHAR, id
  SLOT_ID) in the lens's prompt.
- The lens's prompt: PROMPT_TEMPLATE as the user's message, through the lens repository's patched chat template
  (TEMPLATE_SHA) with enable_thinking=False, which renders LENS_PROMPT_RENDERED (56 tokens, the slot at index 30).
- Sampling of record (SAMPLING_OF_RECORD): temperature 1.0, top_p 0.95, top_k 64, up to 256 new tokens, one
  sample; generation stops at one of STOP_IDS.
The contract leaves open which layer and which positions are read.

A Tinker LoRA of the subject (a "policy"; glm_lens_convert.py makes its two parts from Tinker's export):
- its part on nn.Linear modules (attention projections, the dense MLPs of blocks 0 to 2, the shared experts, the
  output head: 305 modules) is a second PEFT adapter beside the lens's, unmerged;
- its part on the routed experts is added by ExpertLoRA and lora_experts_forward below. transformers keeps the 288
  routed experts of a block in one module with stacked FP8 weights (FP8Experts), which PEFT cannot wrap, so that
  module's forward pass is replaced by a copy of transformers' own (fp8_grouped_mm_experts_forward) that adds the
  LoRA terms where a linear layer per expert would: to the gate/up projection's output before the gate, and to the
  down projection's output. Tinker's names: w1 = gate, w3 = up, w2 = down.
Nothing is merged, and the FP8 weights are not touched. Activations are read with the policy active and the lens
adapter off (capture); the readout is generated with the lens adapter active and the policy off (lens_read): the
lens was trained on the untrained model.

What was checked, on 4 x H200 on 2026-11-30 (measured then, with the versions of requirements-glm-lens.txt; no
guarantee for another adapter, machine or version. The records are in the run folder
.work/paper_audit/2026-11-30-glm53-replication/lens, the account in its notes/lens-01.md and notes/lens-02.md):
- The released lens on the untrained model: at the last token of 10 plain texts the readout held the expected next
  word in 199 of 200 readouts (10 layers, 2 samples each).
- An untrained Tinker adapter (every lora_B zero) through both LoRA code paths: logits identical to the plain
  model's (largest absolute difference 0.0 on 3 prompts; 126 calls of lora_experts_forward).
- A probe adapter trained on Tinker toward one verdict, against Tinker's own numbers for it on 100 held-out
  prompts, with thresholds fixed beforehand: the share of sampled answers with the probe's verdict 1.00 (Tinker
  1.00); the mean log-probability of Tinker's 1,100 sampled tokens -0.000004 per token (Tinker -0.000004); on
  205,055 tokens of ordinary text a mean absolute difference to Tinker's log-probabilities of 0.081 nats per token,
  where the engine without adapter differs from Tinker's untrained model by 0.0875 (so transformers' FP8 model is
  Tinker's model only to about 0.09 nats per token). The same three measures failed for no adapter and for an
  adapter trained toward the other verdict.
- The assignment w1 = gate, w3 = up: with w1 and w3 exchanged (variant "swap") the third measure was 0.177, and
  without the routed-expert part (variant "noexperts") 0.237; both above the threshold of 0.15.
Not checked: an RL checkpoint (the probe had 24 supervised steps at learning rate 3e-4); the lens's quality on
reasoning text. One forward pass ended in "CUDA error: unspecified launch failure" in a worker started without
CUDA_LAUNCH_BLOCKING=1; the cause was not found, and the same passes ran in a fresh worker without the variable.

The code from "class ExpertLoRA" on is the code that ran then, moved from the run folder with these changes only:
the literals that this file now names (STOP_IDS, PAD_ID, N_STREAMS) are written by name; Engine.__init__ checks
the lens's olens.json and its rendered prompt against the contract (check_card, check_prompt) where it checked the
model revision and the transform; and it pins the commit of the FP8 kernel before anything is loaded
(pin_fp8_kernel: on 2026-11-30 transformers took the newest commit of the kernel's version 4, which was this one).
"""
import contextlib, hashlib, importlib, json, os, time
import torch

BASE = "zai-org/GLM-5.3-Flash"
REVISION = "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a"
LENS_DIR = "/workspace/lensrepo/glm-5.3-flash"
LENS_RUN = "rl/rl.glm-5.3-flash.ddp600.s1"
TEMPLATE_SHA = "c74f1245116e9b19bba807d587400f95557bae86521aecfbe081f8a52cc13cb9"
LENS_ADAPTER = "glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1/iter_000300"  # in agu18dec/mOre-lenses

# The read contract (module docstring): the values of the lens's olens.json, which check_card compares.
LAYERS = (15, 18, 21, 24, 27, 30, 33, 36, 39, 42)  # the decoder blocks the lens was trained to read
RESIDUAL_READ = "mhc_mean"  # the block's output, averaged over the residual streams
N_STREAMS = 4
TRANSFORM = "unit"  # the slot vector is ALPHA * h / |h|
ALPHA = 16000.0
SLOT_CHAR = "\u33a1"  # the slot token of the lens's prompt, whose input embedding the slot vector replaces
SLOT_ID = 104823
PROMPT_TEMPLATE = ("An activation vector from layer {layer} of a language model is enclosed in activation tags: "
                   "<activation>{char}</activation>. Produce distinct concepts that encode this activation, each as "
                   "a '- ' bullet on its own line.")
# what the lens's chat template makes of the prompt with enable_thinking=False ({text}: PROMPT_TEMPLATE filled in)
LENS_PROMPT_RENDERED = "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{text}<|assistant|><think></think>"
SAMPLING_OF_RECORD = dict(temperature=1.0, top_p=0.95, top_k=64, max_new_tokens=256, k=1)  # k: samples per vector
STOP_IDS = (154820, 154827, 154829)  # <|endoftext|>, <|user|>, <|observation|>: each ends a generation
PAD_ID = 154820  # <|endoftext|>

# The FP8 kernel: the Triton code that computes every FP8 product of the model on several GPUs, the routed experts'
# included. transformers 5.20.2 does not ship it: it loads the newest commit of the kernel's version 4 from the Hub
# at the first forward pass (integrations/hub_kernels.py: _HUB_KERNEL_MAPPING["finegrained-fp8"] is
# {"repo_id": FP8_KERNEL_REPO, "version": 4}), so a new commit there would change the model's numbers without any
# change here. The revision is the head of version 4 since 2026-11-26, which the pod of 2026-11-30 therefore loaded
# (it was still the head on 2026-12-01; the pod kept no record of it).
FP8_KERNEL = "finegrained-fp8"
FP8_KERNEL_REPO = "kernels-community/finegrained-fp8"
FP8_KERNEL_REVISION = "d46ff509c2cad46f4390ca41fe9d7dcbb1559d92"


def pin_fp8_kernel() -> None:
    """Makes transformers load the FP8 kernel at FP8_KERNEL_REVISION and no other commit: its table's entry for the
    kernel, which names a version, is replaced by one that names the commit (transformers has no option or
    environment variable for this; the entry is what its loader reads). Raises RuntimeError when the table is not
    what transformers 5.20.2 has, or when the kernel was loaded before."""
    from types import ModuleType
    hub_kernels = importlib.import_module("transformers.integrations.hub_kernels")
    entry = hub_kernels._HUB_KERNEL_MAPPING.get(FP8_KERNEL)
    pinned = {"repo_id": FP8_KERNEL_REPO, "revision": FP8_KERNEL_REVISION}
    if entry not in ({"repo_id": FP8_KERNEL_REPO, "version": 4}, pinned):
        raise RuntimeError(f"transformers' entry for the kernel {FP8_KERNEL} is {entry!r}, not version 4 of "
                           f"{FP8_KERNEL_REPO}: the kernel's commit cannot be pinned as it was for transformers 5.20.2")
    if isinstance(hub_kernels._KERNEL_MODULE_MAPPING.get(FP8_KERNEL), ModuleType) and entry != pinned:
        raise RuntimeError(f"the kernel {FP8_KERNEL} was loaded before its commit was pinned")
    hub_kernels._HUB_KERNEL_MAPPING[FP8_KERNEL] = pinned


def fp8_kernel_info() -> dict:
    """What transformers holds of the FP8 kernel now: its table's entry, whether the kernel is loaded, and the
    file it was loaded from (the Hub cache names the commit in a snapshot's path)."""
    hub_kernels = importlib.import_module("transformers.integrations.hub_kernels")
    module = hub_kernels._KERNEL_MODULE_MAPPING.get(FP8_KERNEL)
    file = getattr(module, "__file__", None) or next(iter(getattr(module, "__path__", [])), None)
    return {"pinned_revision": FP8_KERNEL_REVISION, "transformers_entry": hub_kernels._HUB_KERNEL_MAPPING.get(FP8_KERNEL),
            "loaded": module is not None, "file": None if file is None else str(file),
            "file_names_the_revision": file is not None and FP8_KERNEL_REVISION in str(file)}


def check_card(card: dict) -> None:
    """Raises ValueError unless the lens's olens.json states the read contract of this file's constants, the
    subject's revision and the chat template's sha256: the engine takes these values from the card, and what was
    checked on hardware (module docstring) was checked for these values."""
    read, notes = card["read"], card["subject_notes"]
    want = [("adapter_subfolder", card["adapter_subfolder"], LENS_ADAPTER),
            ("read.transform", read["transform"], TRANSFORM), ("read.alpha", read["alpha"], ALPHA),
            ("read.slot_char", read["slot_char"], SLOT_CHAR), ("read.slot_id", read["slot_id"], SLOT_ID),
            ("read.prompt_template", read["prompt_template"], PROMPT_TEMPLATE),
            ("read.layers", list(read["layers"]), list(LAYERS)),
            ("read.sampling_of_record", read["sampling_of_record"], SAMPLING_OF_RECORD),
            ("subject_notes.residual_read", notes["residual_read"], RESIDUAL_READ),
            ("subject_notes.base_model_revision", notes["base_model_revision"], REVISION),
            ("subject_notes.chat_template_sha256", notes["chat_template_sha256"], TEMPLATE_SHA)]
    differs = [f"{name}: {got!r}, not {pinned!r}" for name, got, pinned in want if got != pinned]
    if differs:
        raise ValueError("the lens's olens.json does not state the read contract this engine was checked with: "
                         + "; ".join(differs))


def check_prompt(rendered: str, layer: int) -> None:
    """Raises ValueError unless the lens's prompt for a layer, as the tokenizer decodes its token ids, is the text
    the lens was checked with (LENS_PROMPT_RENDERED)."""
    want = LENS_PROMPT_RENDERED.format(text=PROMPT_TEMPLATE.format(layer=layer, char=SLOT_CHAR))
    if rendered != want:
        raise ValueError(f"the lens's prompt for layer {layer} renders as {rendered!r}, not as {want!r}")


class ExpertLoRA:
    """Tinker's LoRA on the routed experts, added inside the experts' forward pass (never merged).
    Tinker's tensors per layer: w1/w3 (4096 -> 2048): lora_A (1, r, 4096) shared, lora_B (288, 2048, r);
    w2 (2048 -> 4096): lora_A (288, r, 2048), lora_B (1, 4096, r) shared. Assumed: w1 = gate, w3 = up, w2 = down
    (variant "swap" exchanges w1 and w3; the check's diagnostics compare the two)."""

    def __init__(self):
        self.adapters = {}      # name -> {layer index -> dict of tensors on that layer's device}
        self.active = None      # (name, variant) or None
        self.scale = 1.0        # lora_alpha / r = 32 / 32
        self.calls = 0

    def load(self, name, path, layers):
        from safetensors import safe_open
        per = {}
        with safe_open(path, "pt") as f:
            keys = set(f.keys())
            for i, layer in enumerate(layers):
                if f"layers.{i}.w1.lora_A" not in keys:
                    continue
                dev = layer.mlp.experts.down_proj.device
                g = lambda k: f.get_tensor(f"layers.{i}.{k}").to(dev, torch.float32)
                per[i] = {"A1": g("w1.lora_A")[0], "B1": g("w1.lora_B"), "A3": g("w3.lora_A")[0], "B3": g("w3.lora_B"),
                          "A2": g("w2.lora_A"), "B2": g("w2.lora_B")[0]}
        self.adapters[name] = per
        return sorted(per)

    def weights(self, layer_idx):
        if self.active is None:
            return None, None
        name, variant = self.active
        if variant == "noexperts":
            return None, None
        return self.adapters[name].get(layer_idx), variant


def lora_experts_forward(self, hidden_states, top_k_index, top_k_weights, w, variant, scale, chunk=4096):
    """transformers.integrations.finegrained_fp8.fp8_grouped_mm_experts_forward with the LoRA terms added to the
    gate/up projection's output (before the gate) and to the down projection's output."""
    from transformers.integrations.finegrained_fp8 import load_finegrained_fp8_kernel
    fg = load_finegrained_fp8_kernel()
    device = hidden_states.device
    num_top_k = top_k_index.size(-1); num_tokens = hidden_states.size(0); hidden_dim = hidden_states.size(-1)
    sample_weights = top_k_weights.reshape(-1); expert_ids = top_k_index.reshape(-1)
    expert_ids_g, perm = torch.sort(expert_ids)
    tok_g = perm // num_top_k
    x_g = hidden_states[tok_g]
    sample_weights_g = sample_weights[perm]
    tokens_per_expert = torch.histc(expert_ids_g.int(), bins=self.num_experts, min=0, max=self.num_experts - 1)
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)
    proj = fg.grouped_matmul(x_g, self.gate_up_proj, self.gate_up_proj_scale_inv, offsets=offsets,
                             tokens_per_expert=tokens_per_expert, block_size=self.block_size)       # (S, 2I)
    Ag, Bg, Au, Bu = (w["A1"], w["B1"], w["A3"], w["B3"]) if variant != "swap" else (w["A3"], w["B3"], w["A1"], w["B1"])
    xf = hidden_states.float()
    xa_gate = (xf @ Ag.T)[tok_g]; xa_up = (xf @ Au.T)[tok_g]                                           # (S, r)
    S = x_g.size(0)
    delta = torch.empty(S, proj.size(-1), dtype=torch.float32, device=device)
    I = proj.size(-1) // 2
    for s in range(0, S, chunk):
        e = expert_ids_g[s:s + chunk]
        delta[s:s + chunk, :I] = torch.bmm(Bg[e], xa_gate[s:s + chunk, :, None])[:, :, 0]
        delta[s:s + chunk, I:] = torch.bmm(Bu[e], xa_up[s:s + chunk, :, None])[:, :, 0]
    proj = (proj.float() + scale * delta).to(proj.dtype)
    act = self._apply_gate(proj)                                                                         # (S, I)
    down = fg.grouped_matmul(act, self.down_proj, self.down_proj_scale_inv, offsets=offsets,
                             tokens_per_expert=tokens_per_expert, block_size=self.block_size)       # (S, d)
    actf = act.float()
    ha = torch.empty(S, w["A2"].size(1), dtype=torch.float32, device=device)
    for s in range(0, S, chunk):
        ha[s:s + chunk] = torch.bmm(w["A2"][expert_ids_g[s:s + chunk]], actf[s:s + chunk, :, None])[:, :, 0]
    down = (down.float() + scale * (ha @ w["B2"].T)).to(down.dtype)
    weighted = down * sample_weights_g.to(down.dtype).unsqueeze(-1)
    inv = torch.empty_like(perm); inv[perm] = torch.arange(perm.size(0), device=device)
    weighted = weighted[inv]
    return weighted.view(num_tokens, num_top_k, hidden_dim).sum(dim=1).to(hidden_states.dtype)


class Engine:
    def __init__(self, log=print):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        self.log = log
        pin_fp8_kernel()
        t0 = time.time()
        self.card = json.load(open(f"{LENS_DIR}/{LENS_RUN}/olens.json"))
        self.read = self.card["read"]
        check_card(self.card)
        self.tok = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        tpl = open(f"{LENS_DIR}/chat_template.jinja").read()
        assert hashlib.sha256(tpl.encode()).hexdigest() == TEMPLATE_SHA, "the lens's chat template has another sha256"
        self.lens_template = tpl
        for L in self.read["layers"]:  # before the model is loaded: a prompt that renders otherwise stops here
            check_prompt(self.tok.decode(self.lens_prompt_ids(L)[0]), L)
        try:
            model = AutoModelForCausalLM.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.bfloat16, device_map="auto")
        except ValueError as e:      # the class may be registered under another auto class only
            log(f"AutoModelForCausalLM refused ({str(e)[:200]}); using Glm5NextForConditionalGeneration")
            from transformers import Glm5NextForConditionalGeneration
            model = Glm5NextForConditionalGeneration.from_pretrained(BASE, revision=REVISION, torch_dtype=torch.bfloat16, device_map="auto")
        model.eval()
        self.load_seconds = time.time() - t0
        self.base = model
        self.layers = model.model.language_model.layers
        self.info = {"class": type(model).__name__, "load_seconds": round(self.load_seconds, 1),
                     "experts_class": type(self.layers[3].mlp.experts).__name__,
                     "experts_implementation": getattr(model.config.get_text_config(), "_experts_implementation", None),
                     "dtypes": {n: str(m.weight.dtype) for n, m in [("layers.3.shared.gate", self.layers[3].mlp.shared_experts.gate_proj),
                                ("layers.0.q_proj", self.layers[0].self_attn.q_proj), ("layers.3.q_a_proj", self.layers[3].self_attn.q_a_proj),
                                ("lm_head", model.lm_head)]},
                     "experts_dtype": str(self.layers[3].mlp.experts.gate_up_proj.dtype),
                     "device_map": {str(k): str(v) for k, v in list(getattr(model, "hf_device_map", {}).items())[:400]},
                     "gpu_gb": [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())]}
        self.expert_lora = ExpertLoRA()
        self._patch_experts()
        self.peft = PeftModel.from_pretrained(model, f"{LENS_DIR}/{LENS_RUN}/iter_000300", adapter_name="lens")
        self.peft.eval()
        self.policies = {}
        self.info["lens_lora_dtypes"] = sorted({str(p.dtype) for n, p in self.peft.named_parameters() if "lora_" in n})
        self.stop_ids = list(STOP_IDS)
        self.info["eos"] = self.tok.eos_token_id
        log("engine ready: " + json.dumps({k: v for k, v in self.info.items() if k != "device_map"}))

    def _patch_experts(self):
        st = self.expert_lora
        for i, layer in enumerate(self.layers):
            ex = getattr(layer.mlp, "experts", None)
            if ex is None:
                continue
            orig = ex.forward
            def fwd(hidden_states, top_k_index, top_k_weights, _ex=ex, _orig=orig, _i=i):
                w, variant = st.weights(_i)
                if w is None:
                    return _orig(hidden_states, top_k_index, top_k_weights)
                st.calls += 1
                return lora_experts_forward(_ex, hidden_states, top_k_index, top_k_weights, w, variant, st.scale)
            ex.forward = fwd

    def load_policy(self, name, folder):
        self.peft.load_adapter(f"{folder}/peft", adapter_name=name)
        layers = self.expert_lora.load(name, f"{folder}/experts.safetensors", self.layers)
        dt = sorted({str(p.dtype) for n, p in self.peft.named_parameters() if f".{name}." in n})
        n_mod = sum(1 for n, m in self.peft.named_modules() if hasattr(m, "lora_A") and name in m.lora_A)
        self.policies[name] = {"folder": folder, "expert_layers": len(layers), "peft_modules": n_mod, "dtypes": dt,
                               "manifest": json.load(open(f"{folder}/manifest.json"))}
        self.log(f"policy {name} loaded: " + json.dumps(self.policies[name]))
        return self.policies[name]

    @contextlib.contextmanager
    def use(self, policy):
        """policy: "base" (no adapter), "lens", or "<name>[:noexperts|:swap]" for a loaded Tinker adapter."""
        self.expert_lora.active = None
        if policy == "base":
            with self.peft.disable_adapter():
                yield
        elif policy == "lens":
            self.peft.set_adapter("lens")
            yield
        else:
            name, _, variant = policy.partition(":")
            assert name in self.policies, name
            self.peft.set_adapter(name)
            self.expert_lora.active = (name, variant or "full")
            try:
                yield
            finally:
                self.expert_lora.active = None
                self.peft.set_adapter("lens")

    def first_device(self):
        return self.base.get_input_embeddings().weight.device

    @torch.no_grad()
    def capture(self, ids, positions, layers, policy):
        """Output of decoder block L at the given token positions, mean over the 4 streams: [len(positions), len(layers), d] float32."""
        got = {}
        hooks = []
        pos = torch.tensor(positions)
        for L in layers:
            def hook(mod, inp, out, _L=L):
                h = out[0] if isinstance(out, tuple) else out            # (1, T, 4, d)
                assert h.dim() == 4 and h.size(2) == N_STREAMS, h.shape
                got[_L] = h[0, pos.to(h.device)].float().mean(dim=1).cpu()
            hooks.append(self.layers[L].register_forward_hook(hook))
        try:
            with self.use(policy):
                self.peft(input_ids=torch.tensor([ids], device=self.first_device()), use_cache=False)
        finally:
            for h in hooks: h.remove()
        return torch.stack([got[L] for L in layers], dim=1)

    def lens_prompt_ids(self, layer):
        text = self.read["prompt_template"].format(layer=layer, char=self.read["slot_char"])
        ids = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False,
                                           chat_template=self.lens_template, return_tensors="pt", return_dict=True)["input_ids"][0]
        slot = (ids == self.read["slot_id"]).nonzero()
        assert slot.numel() == 1, "the slot token must appear exactly once in the lens prompt"
        return ids, int(slot.item()), text

    @torch.no_grad()
    def lens_read(self, vectors, layers, seed, max_new_tokens=None):
        """vectors [N, d] (activations h, float32), layers [N]. Returns per row the generated text and token ids."""
        s = self.read["sampling_of_record"]
        rows = [self.lens_prompt_ids(L) for L in layers]
        n = {len(r[0]) for r in rows}
        assert len(n) == 1, f"lens prompts of different lengths in one batch: {n}"
        ids = torch.stack([r[0] for r in rows]).to(self.first_device())
        with self.use("lens"):
            emb = self.peft.get_input_embeddings()(ids)
            v = vectors.to(emb.device, torch.float32)
            v = self.read["alpha"] * v / v.norm(dim=-1, keepdim=True)
            for b, r in enumerate(rows):
                emb[b, r[1]] = v[b].to(emb.dtype)
            torch.manual_seed(seed)
            out = self.peft.generate(inputs_embeds=emb, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens or s["max_new_tokens"],
                                     do_sample=True, temperature=s["temperature"], top_p=s["top_p"], top_k=s["top_k"],
                                     eos_token_id=self.stop_ids, pad_token_id=PAD_ID)
        res = []
        for b in range(out.size(0)):
            t = out[b].tolist()
            cut = next((j for j, x in enumerate(t) if x in self.stop_ids), len(t))
            res.append({"text": self.tok.decode(t[:cut], skip_special_tokens=True), "tokens": t[:cut], "ended": cut < len(t),
                        "lens_prompt": rows[b][2]})
        return res

    @torch.no_grad()
    def score(self, ids, n_prompt, policy):
        """Log-probability of each token ids[n_prompt:] given what precedes it (temperature 1)."""
        with self.use(policy):
            logits = self.peft(input_ids=torch.tensor([ids], device=self.first_device()), use_cache=False).logits[0]
        lp = torch.log_softmax(logits[n_prompt - 1:-1].float(), dim=-1)
        tgt = torch.tensor(ids[n_prompt:], device=lp.device)
        return lp.gather(1, tgt[:, None])[:, 0].tolist()

    @torch.no_grad()
    def logits_last(self, ids, policy):
        with self.use(policy):
            return self.peft(input_ids=torch.tensor([ids], device=self.first_device()), use_cache=False).logits[0, -1].float().cpu()

    @torch.no_grad()
    def sample(self, prompt_ids, policy, max_new_tokens, seed):
        """One completion at temperature 1.0 with nothing else set, as the policy is sampled on Tinker."""
        ids = torch.tensor([prompt_ids], device=self.first_device())
        torch.manual_seed(seed)
        with self.use(policy):
            out = self.peft.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=True,
                                     temperature=1.0, top_p=1.0, top_k=0, eos_token_id=self.stop_ids, pad_token_id=PAD_ID)
        new = out[0, len(prompt_ids):].tolist()
        return new
