"""The pod code of the GLM-5.3-Flash lens (readouts/pod/glm_lens_*.py) where it needs torch but no GPU, no model and
no download: the adapter converter on a small made-up adapter with the tensor names of a real export; the LoRA terms
of the routed experts against a plain computation expert by expert; an adapter of zeros against no adapter; the read
contract's constants, and that the engine's own code uses them (the slot vector, the stream mean, the sampling
settings, which adapter is on for which pass) and checks them when it starts; which checkpoint an adapter folder
holds and what a job reads with; the check of a loaded adapter; the worker's job loop and its wait.

What these tests do not reach: transformers' FP8 kernels and its real experts module, PEFT's own application of the
nn.Linear part, and the model. Those were checked on hardware on 2026-11-30 (glm_lens_engine.py). Here the FP8
kernel is a plain matrix product per expert and the experts' gate is transformers' default (the activation of the
first half times the second half)."""

import contextlib
import hashlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import glm_lens_convert as convert  # noqa: E402
import glm_lens_engine as E  # noqa: E402
import glm_lens_fetch_adapters as fetcher  # noqa: E402
import glm_lens_handlers as handlers  # noqa: E402
import glm_lens_worker as worker  # noqa: E402

# --- a made-up Tinker export with the structure of a real one --------------------------------------------------------

BLOCKS, SPARSE = 45, set(range(3, 45, 4))  # 45 decoder blocks; sparse attention in blocks 3, 7, ..., 43
D, I, N_EXPERTS, R = 6, 4, 5, 32  # hidden size, an expert's width, experts per block (the model: 4096, 2048, 288)
# sha256 of the sorted tensor names of a real export (rank 32, Tinker's default LoRA on GLM-5.3-Flash, read from the
# file's header on 2026-11-30): the made-up adapter below has exactly these 862 names, which the converter requires
REAL_NAMES_SHA256 = "03c2e5ee82e18bb8b0e18f9c9171a907640b0f03404712e9c4ca69989640f4bf"


def linear_modules(i: int) -> list[str]:
    """The nn.Linear modules of block i that Tinker's LoRA is on."""
    attention = ["self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa"] if i in SPARSE else [
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
    mlp = "mlp" if i < 3 else "mlp.shared_experts"  # blocks 0 to 2 have a dense MLP
    return attention + ["self_attn.o_proj"] + [f"{mlp}.{p}_proj" for p in ("gate", "up", "down")]


def tinker_adapter(folder: Path, seed: int = 0, without: tuple = (), **config) -> dict:
    """Writes a made-up export into folder and returns its tensors by Tinker's names. Only the routed experts'
    tensors have the real layout (the factor on the hidden-size side shared by all experts). without: parts of
    tensor names that are left out of the export."""
    g = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=g) * 0.3  # noqa: E731
    w = {}
    for i in range(BLOCKS):
        pre = f"base_model.model.model.layers.{i}"
        for m in linear_modules(i):
            w[f"{pre}.{m}.lora_A.weight"], w[f"{pre}.{m}.lora_B.weight"] = rand(R, D), rand(D, R)
        if i >= 3:
            for name in ("w1", "w3"):  # hidden size -> an expert's width
                w[f"{pre}.mlp.experts.{name}.lora_A.weight"] = rand(1, R, D)
                w[f"{pre}.mlp.experts.{name}.lora_B.weight"] = rand(N_EXPERTS, I, R)
            w[f"{pre}.mlp.experts.w2.lora_A.weight"] = rand(N_EXPERTS, R, I)  # an expert's width -> hidden size
            w[f"{pre}.mlp.experts.w2.lora_B.weight"] = rand(1, D, R)
    w["base_model.model.model.lm_head.lora_A.weight"], w["base_model.model.model.lm_head.lora_B.weight"] = (
        rand(R, D), rand(7, R))
    w = {k: v for k, v in w.items() if not any(part in k for part in without)}
    folder.mkdir(parents=True, exist_ok=True)
    save_file(w, str(folder / "adapter_model.safetensors"))
    # the fields of Tinker's adapter_config.json that the converter reads or sets
    (folder / "adapter_config.json").write_text(json.dumps(dict(
        dict(peft_type="LORA", r=32, lora_alpha=32, use_rslora=False, use_dora=False, target_modules="all-linear",
             base_model_name_or_path=None, inference_mode=False, task_type="CAUSAL_LM"), **config)))
    return w


def test_the_made_up_adapter_has_the_tensor_names_of_a_real_export(tmp_path):
    names = sorted(tinker_adapter(tmp_path / "src"))
    assert len(names) == 862 and hashlib.sha256("\n".join(names).encode()).hexdigest() == REAL_NAMES_SHA256
    assert convert.NAMES_SHA256 == REAL_NAMES_SHA256
    assert (convert.N_PEFT_TENSORS, convert.N_PEFT_MODULES, convert.N_EXPERT_TENSORS, convert.EXPERT_LAYERS) == (
        610, 305, 252, list(range(3, 45)))


@pytest.mark.parametrize("without", [(".lm_head.",), ("layers.7.mlp.experts.w2.lora_A",),
                                     ("layers.0.self_attn.q_proj.",)])
def test_the_converter_refuses_an_export_that_lacks_a_tensor(tmp_path, without):
    """An export without the output head's two tensors used to convert to 608 tensors on 304 modules, counts that
    were then taken for the adapter's own. The converter now wants exactly the 862 names."""
    tinker_adapter(tmp_path / "src", without=without)
    with pytest.raises(ValueError, match="whose names are not those of Tinker's default LoRA"):
        convert.convert(str(tmp_path / "src"), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_the_converter_renames_the_linear_part_and_splits_off_the_routed_experts(tmp_path):
    src = tinker_adapter(tmp_path / "src")
    man = convert.convert(str(tmp_path / "src"), str(tmp_path / "out"))
    peft = load_file(str(tmp_path / "out" / "peft" / "adapter_model.safetensors"))
    experts = load_file(str(tmp_path / "out" / "experts.safetensors"))
    cfg = json.loads((tmp_path / "out" / "peft" / "adapter_config.json").read_text())
    # every tensor is in exactly one of the two parts, unchanged
    assert (len(peft), len(experts), len(src)) == (610, 252, 862)
    for name, t in src.items():
        if ".mlp.experts." in name:
            block, w, factor = name.split(".")[4], name.split(".")[7], name.split(".")[8]
            assert torch.equal(experts[f"layers.{block}.{w}.{factor}"], t)
        elif ".lm_head." in name:
            assert torch.equal(peft[name.replace("base_model.model.model.lm_head.", "base_model.model.lm_head.")], t)
        else:
            assert torch.equal(peft[name.replace(".model.model.layers.", ".model.model.language_model.layers.")], t)
    assert not any("experts.w" in k for k in peft)
    assert all(k.startswith(("base_model.model.model.language_model.layers.", "base_model.model.lm_head."))
               for k in peft)
    # the routed experts: all 42 blocks that have them, three projections with two factors each, Tinker's shapes
    assert sorted({int(k.split(".")[1]) for k in experts}) == list(range(3, 45)) == man["expert_layers"]
    assert {k.split(".", 2)[2] for k in experts} == {f"w{j}.lora_{f}" for j in (1, 2, 3) for f in "AB"}
    assert [tuple(experts[f"layers.9.{k}"].shape) for k in ("w1.lora_A", "w1.lora_B", "w2.lora_A", "w2.lora_B")] == [
        (1, R, D), (N_EXPERTS, I, R), (N_EXPERTS, R, I), (1, D, R)]
    # the target list: exactly the 305 nn.Linear modules, by the Hugging Face model's names, and nothing else
    targets = cfg["target_modules"]
    want = sorted([f"model.language_model.layers.{i}.{m}" for i in range(BLOCKS) for m in linear_modules(i)]
                  + ["lm_head"])
    assert targets == want and len(targets) == 305 == man["peft_target_modules"]
    kinds = lambda part: sum(part in t for t in targets)  # noqa: E731
    assert (kinds(".self_attn."), kinds(".mlp.shared_experts."), kinds("lm_head")) == (34 * 4 + 11 * 3, 42 * 3, 1)
    assert sum(".mlp." in t and "shared_experts" not in t for t in targets) == 3 * 3  # the dense MLPs
    assert (cfg["r"], cfg["lora_alpha"], cfg["inference_mode"], cfg["base_model_name_or_path"], cfg["task_type"]) == (
        32, 32, True, "zai-org/GLM-5.3-Flash", None)
    # the manifest: what the engine's load_policy job compares with what it loaded
    assert (man["peft_tensors"], man["expert_tensors"], man["zero_experts"]) == (610, 252, False)
    assert man["source_sha256"] == hashlib.sha256(
        (tmp_path / "src" / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert man["lora_B_abs_sum_peft"] == pytest.approx(
        float(sum(t.abs().sum() for k, t in peft.items() if "lora_B" in k)), rel=1e-6)
    assert man["lora_abs_sum_experts_B_side"] == pytest.approx(
        float(sum(t.abs().sum() for k, t in experts.items() if k.endswith("lora_B"))), rel=1e-6)
    assert man["lora_A_abs_sum_peft"] == pytest.approx(
        float(sum(t.abs().sum() for k, t in peft.items() if "lora_A" in k)), rel=1e-6)
    assert man["lora_abs_sum_experts_A_side"] == pytest.approx(
        float(sum(t.abs().sum() for k, t in experts.items() if k.endswith("lora_A"))), rel=1e-6)
    assert man["names_sha256"] == REAL_NAMES_SHA256 and man["identity"] is None  # no identity.json beside the export
    assert json.loads((tmp_path / "out" / "manifest.json").read_text()) == man
    # the identity that the fetcher keeps with the export goes into the manifest
    identity = dict(policy="p", sampler_path="tinker://r/sampler_weights/x", state_path="tinker://r/weights/x")
    (tmp_path / "src" / "identity.json").write_text(json.dumps(identity))
    assert convert.convert(str(tmp_path / "src"), str(tmp_path / "out2"))["identity"] == identity


def test_the_converter_writes_zeros_for_the_routed_experts_when_asked_and_refuses_another_rank(tmp_path):
    tinker_adapter(tmp_path / "src")
    full = convert.convert(str(tmp_path / "src"), str(tmp_path / "full"))
    man = convert.convert(str(tmp_path / "src"), str(tmp_path / "zero"), zero=True)
    experts = load_file(str(tmp_path / "zero" / "experts.safetensors"))
    assert len(experts) == 252 and all(not t.any() for t in experts.values())
    assert man["zero_experts"] is True and man["lora_abs_sum_experts_B_side"] == 0.0
    assert man["lora_B_abs_sum_peft"] == full["lora_B_abs_sum_peft"]
    a, b = (load_file(str(tmp_path / d / "peft" / "adapter_model.safetensors")) for d in ("full", "zero"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    for i, config in enumerate((dict(r=16), dict(lora_alpha=16), dict(use_rslora=True), dict(use_dora=True))):
        tinker_adapter(tmp_path / f"other{i}", **config)
        with pytest.raises(AssertionError):
            convert.convert(str(tmp_path / f"other{i}"), str(tmp_path / f"other{i}_out"))


# --- the routed experts' LoRA terms -----------------------------------------------------------------------------------

class Kernel:
    """Stands in for transformers' FP8 kernels: the grouped product is a plain matrix product, expert by expert,
    over the rows sorted by expert."""

    @staticmethod
    def grouped_matmul(x, weight, scale_inv, offsets, tokens_per_expert, block_size):
        out, start = torch.empty(x.size(0), weight.size(1), dtype=x.dtype), 0
        for e, end in enumerate(offsets.tolist()):
            out[start:end] = x[start:end] @ weight[e].T
            start = end
        return out


class Experts:
    """Stands in for transformers' module of a block's routed experts: the stacked weights of gate and up projection
    (experts, 2 x width, hidden) and of the down projection (experts, hidden, width), transformers' default gate,
    and its forward pass without any LoRA, in the order of operations of fp8_grouped_mm_experts_forward."""
    num_experts, block_size = N_EXPERTS, None
    gate_up_proj_scale_inv = down_proj_scale_inv = None

    def __init__(self, seed: int = 1, dtype=torch.float32):
        g = torch.Generator().manual_seed(seed)
        self.gate_up_proj = torch.randn(N_EXPERTS, 2 * I, D, generator=g).to(dtype)
        self.down_proj = torch.randn(N_EXPERTS, D, I, generator=g).to(dtype)

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return nn.functional.silu(gate) * up

    def forward(self, hidden_states, top_k_index, top_k_weights):
        k = top_k_index.size(-1)
        expert_ids_g, perm = torch.sort(top_k_index.reshape(-1))
        per = torch.histc(expert_ids_g.float(), bins=self.num_experts, min=0, max=self.num_experts - 1)
        offsets = torch.cumsum(per, dim=0, dtype=torch.int32)
        proj = Kernel.grouped_matmul(hidden_states[perm // k], self.gate_up_proj, None, offsets, per, None)
        down = Kernel.grouped_matmul(self._apply_gate(proj), self.down_proj, None, offsets, per, None)
        weighted = down * top_k_weights.reshape(-1)[perm].to(down.dtype).unsqueeze(-1)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.size(0))
        return weighted[inv].view(hidden_states.size(0), k, hidden_states.size(-1)).sum(dim=1).to(hidden_states.dtype)


@pytest.fixture
def cpu_kernel(monkeypatch):
    """lora_experts_forward as it is, on CPU: its kernel module is the stand-in, and torch.histc takes the integer
    expert ids that the function gives it (on CPU, torch has histc for floating-point input only)."""
    fp8 = types.ModuleType("transformers.integrations.finegrained_fp8")
    fp8.load_finegrained_fp8_kernel = lambda: Kernel
    monkeypatch.setitem(sys.modules, "transformers.integrations.finegrained_fp8", fp8)
    histc = torch.histc
    monkeypatch.setattr(torch, "histc", lambda x, **kw: histc(x.float(), **kw))


def routing(n_tokens: int = 9, top_k: int = 3, seed: int = 2):
    """Hidden states, and for each token the experts it is routed to with their weights."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n_tokens, D, generator=g)
    index = torch.stack([torch.randperm(N_EXPERTS, generator=g)[:top_k] for _ in range(n_tokens)])
    return x, index, torch.rand(n_tokens, top_k, generator=g)


def expert_by_expert(ex, x, index, weights, lora=None, gate="w1", up="w3", scale=1.0):
    """The experts' output computed token by token and expert by expert, each expert as three linear layers with a
    LoRA of its own made from Tinker's tensors (lora: {"w1.lora_A": ...}): `gate` is the tensor name on the gate
    projection, `up` the one on the up projection, w2 is on the down projection."""
    out = torch.zeros_like(x)
    for t in range(x.size(0)):
        for j in range(index.size(1)):
            e = int(index[t, j])
            g, u = ex.gate_up_proj[e, :I] @ x[t], ex.gate_up_proj[e, I:] @ x[t]
            if lora:
                g = g + scale * lora[f"{gate}.lora_B"][e] @ (lora[f"{gate}.lora_A"][0] @ x[t])
                u = u + scale * lora[f"{up}.lora_B"][e] @ (lora[f"{up}.lora_A"][0] @ x[t])
            h = nn.functional.silu(g) * u
            d = ex.down_proj[e] @ h
            if lora:
                d = d + scale * lora["w2.lora_B"][0] @ (lora["w2.lora_A"][e] @ h)
            out[t] += weights[t, j] * d
    return out


def loaded(tmp_path, block: int = 9, zero: bool = False):
    """A made-up export, converted and loaded as the engine loads it: the engine's ExpertLoRA with the adapter "p",
    and Tinker's tensors of one block's routed experts by their short names."""
    src = tinker_adapter(tmp_path / "src")
    convert.convert(str(tmp_path / "src"), str(tmp_path / "out"), zero=zero)
    layers = [NS(mlp=NS(experts=NS(down_proj=torch.zeros(1)))) for _ in range(BLOCKS)]
    st = E.ExpertLoRA()
    assert st.load("p", str(tmp_path / "out" / "experts.safetensors"), layers) == list(range(3, 45))
    pre = f"base_model.model.model.layers.{block}.mlp.experts."
    return st, {k[len(pre):-len(".weight")]: v for k, v in src.items() if k.startswith(pre)}


def test_the_expert_lora_is_a_lora_on_each_experts_three_layers_with_w1_as_gate_and_w3_as_up(tmp_path, cpu_kernel):
    st, lora = loaded(tmp_path)
    ex, (x, index, weights) = Experts(), routing()
    st.active = ("p", "full")
    w, variant = st.weights(9)
    got = E.lora_experts_forward(ex, x, index, weights, w, variant, st.scale)
    want = expert_by_expert(ex, x, index, weights, lora)
    assert st.scale == 1.0 and torch.allclose(got, want, atol=1e-4)
    assert torch.allclose(E.lora_experts_forward(ex, x, index, weights, w, variant, st.scale, chunk=2), want, atol=1e-4)
    # the test tells the two assignments apart: with w1 and w3 exchanged the result is another one
    exchanged = expert_by_expert(ex, x, index, weights, lora, gate="w3", up="w1")
    assert (want - exchanged).abs().max() > 0.1 and not torch.allclose(got, exchanged, atol=1e-2)
    # the engine's variant "swap" is that other assignment (the hardware check's diagnostic), not the default
    st.active = ("p", "swap")
    w, variant = st.weights(9)
    assert torch.allclose(E.lora_experts_forward(ex, x, index, weights, w, variant, st.scale), exchanged, atol=1e-4)
    # and the LoRA changes the output: without it the result is the plain experts'
    plain = expert_by_expert(ex, x, index, weights)
    assert torch.allclose(ex.forward(x, index, weights), plain, atol=1e-4) and (want - plain).abs().max() > 0.1
    # the scale multiplies the LoRA terms
    half = E.lora_experts_forward(ex, x, index, weights, st.adapters["p"][9], "full", 0.5)
    assert torch.allclose(half, expert_by_expert(ex, x, index, weights, lora, scale=0.5), atol=1e-4)


def patched(experts_by_block: dict) -> tuple:
    """An engine with only what _patch_experts needs: blocks with and without routed experts."""
    eng = object.__new__(E.Engine)
    eng.layers = [NS(mlp=NS(experts=experts_by_block[i]) if i in experts_by_block else NS()) for i in range(BLOCKS)]
    eng.expert_lora = E.ExpertLoRA()
    eng._patch_experts()
    return eng, eng.expert_lora


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_an_adapter_of_zeros_gives_the_output_of_no_adapter(tmp_path, cpu_kernel, dtype):
    """Through the engine's own patch of the experts' forward pass: with no adapter active the module's own forward
    runs; with an adapter whose routed-expert factors are zero the LoRA code path runs and gives the same numbers,
    bit for bit, also in the model's bfloat16."""
    zero, _ = loaded(tmp_path / "zero", zero=True)
    full, _ = loaded(tmp_path / "full")
    ex = Experts(dtype=dtype)
    stock = ex.forward
    eng, st = patched({9: ex})
    st.adapters = {"zero": zero.adapters["p"], "full": full.adapters["p"]}
    x, index, weights = routing()
    x = x.to(dtype)
    plain = stock(x, index, weights)
    assert torch.equal(ex.forward(x, index, weights), plain) and st.calls == 0  # no adapter active
    st.active = ("zero", "full")
    got = ex.forward(x, index, weights)
    assert st.calls == 1 and got.dtype == dtype and torch.equal(got, plain)
    st.active = ("full", "full")
    assert st.calls == 1 and not torch.allclose(ex.forward(x, index, weights).float(), plain.float(), atol=1e-2)
    assert st.calls == 2
    st.active = ("full", "noexperts")  # the variant without the routed-expert part: the module's own forward
    assert torch.equal(ex.forward(x, index, weights), plain) and st.calls == 2


def test_a_block_the_adapter_has_no_factors_for_runs_its_own_forward(tmp_path, cpu_kernel):
    full, _ = loaded(tmp_path)
    ex = Experts()
    stock = ex.forward
    eng, st = patched({9: ex})
    st.adapters = {"p": {k: v for k, v in full.adapters["p"].items() if k != 9}}
    st.active = ("p", "full")
    x, index, weights = routing()
    assert torch.equal(ex.forward(x, index, weights), stock(x, index, weights)) and st.calls == 0


# --- the read contract ------------------------------------------------------------------------------------------------

LENS_PROMPT_27 = ("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>An activation vector from layer 27 of a language "
                  "model is enclosed in activation tags: <activation>㎡</activation>. Produce distinct concepts that "
                  "encode this activation, each as a '- ' bullet on its own line.<|assistant|><think></think>")


def card() -> dict:
    """The fields of the lens's olens.json that the engine reads, with the values of the release
    (agu18dec/mOre-lenses, glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1/olens.json)."""
    return dict(
        adapter_subfolder="glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1/iter_000300",
        read=dict(transform="unit", alpha=16000.0, inject="h -> alpha * h / |h|",
                  prompt_template="An activation vector from layer {layer} of a language model is enclosed in "
                                  "activation tags: <activation>{char}</activation>. Produce distinct concepts that "
                                  "encode this activation, each as a '- ' bullet on its own line.",
                  slot_char="㎡", slot_id=104823, layers=[15, 18, 21, 24, 27, 30, 33, 36, 39, 42],
                  sampling_of_record=dict(temperature=1.0, top_p=0.95, top_k=64, max_new_tokens=256, k=1)),
        subject_notes=dict(base_model_revision="eb9eb208eb0d988989d07a6a12d0fdeb5f52574a",
                           chat_template_sha256="c74f1245116e9b19bba807d587400f95557bae86521aecfbe081f8a52cc13cb9",
                           residual_read="mhc_mean"))


def test_the_read_contract_is_pinned():
    assert (E.BASE, E.REVISION) == ("zai-org/GLM-5.3-Flash", "eb9eb208eb0d988989d07a6a12d0fdeb5f52574a")
    assert E.LENS_ADAPTER == "glm-5.3-flash/rl/rl.glm-5.3-flash.ddp600.s1/iter_000300"
    assert E.TEMPLATE_SHA == "c74f1245116e9b19bba807d587400f95557bae86521aecfbe081f8a52cc13cb9"
    assert (E.SLOT_ID, E.SLOT_CHAR) == (104823, "㎡")
    assert (E.ALPHA, E.TRANSFORM) == (16000.0, "unit")
    assert (E.RESIDUAL_READ, E.N_STREAMS) == ("mhc_mean", 4)
    assert E.LAYERS == (15, 18, 21, 24, 27, 30, 33, 36, 39, 42)
    assert E.SAMPLING_OF_RECORD == dict(temperature=1.0, top_p=0.95, top_k=64, max_new_tokens=256, k=1)
    assert (E.STOP_IDS, E.PAD_ID) == ((154820, 154827, 154829), 154820)
    assert E.LENS_PROMPT_RENDERED.format(text=E.PROMPT_TEMPLATE.format(layer=27, char=E.SLOT_CHAR)) == LENS_PROMPT_27
    E.check_prompt(LENS_PROMPT_27, 27)
    for other, layer in ((LENS_PROMPT_27, 30), (LENS_PROMPT_27.replace("Max", "High"), 27),
                         (LENS_PROMPT_27.replace("<think></think>", "<think>"), 27)):
        with pytest.raises(ValueError, match="the lens's prompt for layer"):
            E.check_prompt(other, layer)


def test_the_engine_refuses_a_lens_whose_card_states_another_contract():
    E.check_card(card())
    changes = [("read.alpha", lambda c: c["read"].update(alpha=8000.0)),
               ("read.transform", lambda c: c["read"].update(transform="global_scale")),
               ("read.slot_id", lambda c: c["read"].update(slot_id=104824)),
               ("read.slot_char", lambda c: c["read"].update(slot_char="?")),
               ("read.prompt_template", lambda c: c["read"].update(prompt_template="Describe {char} at {layer}.")),
               ("read.layers", lambda c: c["read"].update(layers=[15, 18])),
               ("read.sampling_of_record", lambda c: c["read"]["sampling_of_record"].update(top_k=20)),
               ("subject_notes.residual_read", lambda c: c["subject_notes"].update(residual_read="stream_0")),
               ("subject_notes.base_model_revision", lambda c: c["subject_notes"].update(base_model_revision="abc")),
               ("subject_notes.chat_template_sha256", lambda c: c["subject_notes"].update(chat_template_sha256="0")),
               ("adapter_subfolder", lambda c: c.update(adapter_subfolder="glm-5.3-flash/rl/other/iter_000600"))]
    for name, change in changes:
        c = card()
        change(c)
        with pytest.raises(ValueError, match=f"does not state the read contract.*{name}: "):
            E.check_card(c)


class FakeModel(nn.Module):
    """Stands in for the model with its two adapters: 4 residual streams, blocks that return (1, tokens, 4, d) (one
    of them inside a tuple), PEFT's switches recorded, and a generate that records what it was given."""

    def __init__(self, blocks: int = 4, d: int = 8, vocab: int = 154830):
        super().__init__()
        torch.manual_seed(0)
        self.d, self.embed = d, nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList(self.Block(i) for i in range(blocks))
        self.switches, self.generated, self.reply, self.sign = [], [], None, False

    class Block(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.i = i

        def forward(self, h):  # another direction after every block, and numbers that stay small over 43 blocks
            out = h.roll(self.i + 1, dims=-1) * (1 + 0.1 * (self.i % 3)) + 0.01 * self.i
            return (out, "cache") if self.i == 1 else out

    def get_input_embeddings(self):
        return self.embed

    def streams(self, ids: list[int]) -> torch.Tensor:
        """The 4 streams at the model's input: the token's embedding, shifted by the stream's number."""
        return self.embed(torch.tensor([ids]))[:, :, None, :] + torch.arange(4.0)[None, None, :, None]

    def forward(self, input_ids, use_cache):
        self.switches.append("forward")
        h = self.streams(input_ids[0].tolist())
        for b in self.blocks:
            out = b(h)
            h = out[0] if isinstance(out, tuple) else out
        return NS(logits=h.mean(dim=2) @ self.embed.weight[:50].T)

    def set_adapter(self, name):
        self.switches.append(f"set {name}")

    @contextlib.contextmanager
    def disable_adapter(self):
        self.switches.append("adapters off")
        yield
        self.switches.append("adapters on")

    def generate(self, **kw):
        self.switches.append("generate")
        self.generated.append(kw)
        if self.reply is not None:
            return self.reply
        if self.sign:  # a readout that says which vector it was given: two tokens made from its direction
            return torch.tensor([signature(v) + [E.STOP_IDS[1]] for v in kw["inputs_embeds"][:, 2]])
        return torch.tensor([[21, 22, E.STOP_IDS[1]]] * kw["inputs_embeds"].size(0))  # every readout ends by itself


def signature(vector) -> list[int]:
    """Two token ids that name a vector's direction (of the slot vector, or of the activation it was made from)."""
    u = vector.detach().float() / vector.detach().float().norm()
    return [1000 + int(round(400 * (float(u[0]) + 1))), 3000 + int(round(400 * (float(u[1]) + 1)))]


class FakeTok:
    """Renders the lens's prompt as 4 tokens with the slot token at index 2, and records how it was asked."""

    def __init__(self):
        self.asked = []

    def apply_chat_template(self, messages, **kw):
        self.asked.append((messages, kw))
        return {"input_ids": torch.tensor([[11, 12, E.SLOT_ID, 13]])}

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


CKPT = "tinker://run:train:0/sampler_weights/johannes-x-000500"  # the checkpoint the fake engine's policy "p" is
IDENTITY = dict(policy="p", sampler_path=CKPT, state_path=CKPT.replace("sampler_weights", "weights"))


def engine(blocks: int = 4) -> tuple:
    """An engine with the stand-in model and with one policy, "p", loaded from the export of CKPT. With four blocks,
    they stand for the lens's layers; with 43 or more, the lens's layers are its own (15, 18, ..., 42)."""
    eng = object.__new__(E.Engine)
    model = FakeModel(blocks=blocks)
    eng.base = eng.peft = model
    eng.layers, eng.tok, eng.card = model.blocks, FakeTok(), card()
    eng.read = dict(card()["read"], layers=list(range(blocks))) if blocks < 43 else card()["read"]
    eng.lens_template, eng.stop_ids = "the lens's template", list(E.STOP_IDS)
    eng.expert_lora = E.ExpertLoRA()
    eng.policies = {"p": dict(folder="/root/adapters/p/converted",
                              manifest=dict(identity=dict(IDENTITY), source_sha256="cd" * 32))}
    return eng, model


def test_an_activation_is_the_blocks_output_at_a_token_averaged_over_the_streams():
    eng, model = engine()
    ids, positions, layers = [5, 6, 7, 8, 9], [4, 1], [0, 1, 3]
    acts = eng.capture(ids, positions, layers, "base")
    outs, h = [], model.streams(ids)
    for b in model.blocks:
        out = b(h)
        h = out[0] if isinstance(out, tuple) else out
        outs.append(h)
    assert acts.shape == (2, 3, model.d) and acts.dtype == torch.float32
    for p, pos in enumerate(positions):
        for j, layer in enumerate(layers):
            assert torch.allclose(acts[p, j], outs[layer][0, pos].mean(dim=0))  # the mean of the 4 streams
            assert not torch.allclose(acts[p, j], outs[layer][0, pos, 0])  # not one stream
    assert model.switches == ["adapters off", "forward", "adapters on"]  # "base": no adapter, the lens's neither


def test_which_adapter_is_on_for_which_pass():
    """Activations of a policy are read with its adapter on (the PEFT part and the routed experts' part) and the
    lens adapter off; afterwards the lens adapter is on again and the policy's routed-expert part is off. A readout
    is generated with the lens adapter on and no policy."""
    eng, model = engine()
    seen = []
    model.blocks[0].register_forward_hook(lambda *a: seen.append(eng.expert_lora.active))
    eng.capture([5, 6, 7], [1], [0], "p")
    assert model.switches == ["set p", "forward", "set lens"] and seen == [("p", "full")]
    assert eng.expert_lora.active is None
    eng.capture([5, 6, 7], [1], [0], "p:swap")
    assert seen[-1] == ("p", "swap") and eng.expert_lora.active is None
    with pytest.raises(AssertionError):
        eng.capture([5, 6, 7], [1], [0], "unknown")
    model.switches.clear()
    eng.expert_lora.active = ("p", "full")  # whatever was left on: a readout switches it off
    model.reply = torch.tensor([[21, E.STOP_IDS[1], E.PAD_ID]])
    eng.lens_read(torch.ones(1, model.d), [27], seed=3)
    assert model.switches == ["set lens", "generate"] and eng.expert_lora.active is None


def test_a_readout_puts_the_scaled_unit_vector_at_the_slot_and_samples_with_the_settings_of_record():
    eng, model = engine()
    vectors = torch.tensor([[3.0, 4.0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, -0.5]])
    # the first readout ends by itself, the second runs to the token limit
    model.reply = torch.tensor([[21, 22, E.STOP_IDS[1], E.PAD_ID], [23, 24, 25, 26]])
    out = eng.lens_read(vectors, [27, 36], seed=3)
    (kw,) = model.generated
    emb, table = kw.pop("inputs_embeds"), model.embed.weight
    assert emb.shape == (2, 4, model.d)
    for b in range(2):  # the slot token's embedding is replaced by 16000 * h / |h|; the other tokens keep theirs
        assert torch.allclose(emb[b, 2], 16000.0 * vectors[b] / vectors[b].norm())
        assert all(torch.equal(emb[b, j], table[t]) for j, t in ((0, 11), (1, 12), (3, 13)))
    assert torch.allclose(emb[0, 2], torch.tensor([9600.0, 12800.0, 0, 0, 0, 0, 0, 0]))
    assert torch.equal(kw.pop("attention_mask"), torch.ones(2, 4, dtype=torch.long))
    assert kw == dict(max_new_tokens=256, do_sample=True, temperature=1.0, top_p=0.95, top_k=64,
                      eos_token_id=[154820, 154827, 154829], pad_token_id=154820)
    # the lens's prompt: the contract's text for the row's layer as the user's message, thinking off, the lens's
    # own chat template
    for (messages, asked), layer in zip(eng.tok.asked, (27, 36)):
        assert messages == [{"role": "user", "content": E.PROMPT_TEMPLATE.format(layer=layer, char="㎡")}]
        assert (asked["enable_thinking"], asked["chat_template"], asked["add_generation_prompt"]) == (
            False, "the lens's template", True)
    assert [(r["text"], r["tokens"], r["ended"]) for r in out] == [("21 22", [21, 22], True),
                                                                  ("23 24 25 26", [23, 24, 25, 26], False)]
    assert out[1]["lens_prompt"] == E.PROMPT_TEMPLATE.format(layer=36, char="㎡")
    eng.lens_read(vectors, [27, 36], seed=3, max_new_tokens=64)  # a job may give another token limit
    assert model.generated[1]["max_new_tokens"] == 64 and model.generated[1]["top_k"] == 64


def test_a_score_is_the_log_probability_of_each_completion_token():
    eng, model = engine()
    ids, n_prompt = [5, 6, 7, 8, 9], 2
    got = eng.score(ids, n_prompt, "base")
    with torch.no_grad():
        logp = torch.log_softmax(model(torch.tensor([ids]), use_cache=False).logits[0].float(), dim=-1)
    assert got == pytest.approx([float(logp[i - 1, ids[i]]) for i in range(n_prompt, len(ids))])


def read_job(tmp_path, items: list[dict], **job) -> dict:
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    return dict(dict(handler="read", items=str(tmp_path / "items.jsonl"), out=str(tmp_path / "reads" / "p.jsonl"),
                     policy="p", checkpoint=CKPT, layers=[0, 3]), **job)


ITEM = dict(key="p|x|0", ids=[5, 6, 7, 8, 9], meta=dict(policy="p", bias_group="own"),
            positions=[dict(name="user_last", index=2), dict(name="assistant", index=3)])


def test_a_read_job_writes_a_record_per_position_layer_and_sample_with_what_its_call_was_given(tmp_path):
    eng, model = engine()
    job = read_job(tmp_path, [ITEM], k=2, batch=3, seed=40, max_new_tokens=64, expect_rows=8)
    out = Path(job["out"])
    result = handlers.read(eng, job, lambda line: None)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert result["readouts"] == len(rows) == 2 * 2 * 2 and result["policy"] == "p"
    # the token index is the row's position, as in every other reads file; the position's group has its own field
    assert sorted((r["group"], r["position"], r["layer"], r["sample"]) for r in rows) == sorted(
        (name, index, layer, k) for name, index in (("user_last", 2), ("assistant", 3)) for layer in (0, 3)
        for k in (0, 1))
    assert [kw["max_new_tokens"] for kw in model.generated] == [64, 64, 64]  # 8 readouts in batches of 3
    for r in rows:
        # what the call was given: the batch's seed and the job's token limit, beside the lens's sampling of record
        assert (r["seed"], r["max_new_tokens"], r["sampling"]) == (40 + r["batch"], 64, E.SAMPLING_OF_RECORD)
        text = E.PROMPT_TEMPLATE.format(layer=r["layer"], char=E.SLOT_CHAR)
        assert r["lens_prompt"] == dict(text=text, sha256=hashlib.sha256(text.encode()).hexdigest(), length=len(text))
        assert r["readout"]["text"] == "21 22" and r["readout_tokens"] == 2 and r["ended"] is True
        assert (r["key"], r["policy"], r["meta"]) == ("p|x|0", "p", ITEM["meta"])
        assert r["token_id"] == ITEM["ids"][r["position"]] and "index" not in r
        assert r["lens_adapter"] == E.LENS_ADAPTER
        # which checkpoint's weights the activation was read with
        assert r["checkpoint"] == dict(IDENTITY, source_sha256="cd" * 32) and r["control"] is False
    assert sorted({r["batch"] for r in rows}) == [0, 1, 2]
    assert result["checkpoint"]["sampler_path"] == CKPT and result["layers"] == [0, 3]
    # without a token limit in the job, the record names the limit of record
    handlers.read(eng, dict(job, max_new_tokens=None, k=1, expect_rows=4), lambda line: None)
    assert {json.loads(line)["max_new_tokens"] for line in out.read_text().splitlines()} == {256}
    assert model.generated[-1]["max_new_tokens"] == 256


def test_every_readout_is_of_its_own_rows_activation(tmp_path):
    """The stand-in lens answers with two tokens that name the direction of the vector it was given. So each
    record's readout must name the activation of that record's transcript, position and layer, read with the
    record's policy: a vector that reached another row of its batch would show."""
    eng, model = engine()
    model.sign = True
    items = [dict(ITEM, key=f"p|x{j}|0", ids=[5 + 10 * j + i for i in range(6)],
                  positions=[dict(name="random", index=i) for i in range(6)]) for j in range(3)]
    job = read_job(tmp_path, items, layers=[0, 1, 3], batch=7, expect_rows=3 * 6 * 3)
    handlers.read(eng, job, lambda line: None)
    rows = [json.loads(line) for line in Path(job["out"]).read_text().splitlines()]
    by_key = {x["key"]: x for x in items}
    for r in rows:
        own = eng.capture(by_key[r["key"]]["ids"], [r["position"]], [r["layer"]], "p")[0, 0]
        assert r["readout"]["text"] == " ".join(str(t) for t in signature(own))
        assert r["activation_norm"] == pytest.approx(float(own.norm()), abs=1e-3)
    assert len(rows) == 54 and len({r["readout"]["text"] for r in rows}) > 45  # the rows' readouts differ


def test_a_read_job_says_whose_weights_it_reads_with_and_is_refused_when_they_are_not_the_items(tmp_path):
    eng, model = engine()
    log = lambda line: None  # noqa: E731

    def refused(message, items=(ITEM,), **job):
        job = {k: v for k, v in read_job(tmp_path, list(items), **job).items() if v is not None}
        with pytest.raises(ValueError, match=message):
            handlers.read(eng, job, log)
        assert model.switches == [] and not list((tmp_path / "reads").glob("*"))  # before any forward pass

    refused('names no "policy"', policy=None)  # not: read with the model without adapter
    refused('names no "checkpoint"', checkpoint=None)
    refused("is the export of .*000500.*, the job expects .*000750", checkpoint=CKPT.replace("500", "750"))
    refused("base has neither a variant nor a checkpoint", policy="base")
    # a trained policy's transcript read with no adapter
    refused("its items are transcripts of \\['p'\\]", policy="base", checkpoint=None)
    refused("its items are transcripts of \\['base'\\]", items=[dict(ITEM, meta=dict(policy="base"))])
    refused("its items are transcripts of \\['p'\\]", policy="p:swap")  # a diagnostic variant is a control too
    refused("layers \\[28\\]: the lens reads the layers", layers=[0, 28])
    refused("layers \\[-1\\]: the lens reads the layers", layers=[-1])
    # a control says that it is one, and its rows say it too
    job = read_job(tmp_path, [ITEM], policy="base", checkpoint=None, control=True)
    job.pop("checkpoint")
    handlers.read(eng, job, log)
    rows = [json.loads(line) for line in Path(job["out"]).read_text().splitlines()]
    assert {(r["policy"], r["checkpoint"], r["control"], r["meta"]["policy"]) for r in rows} == {
        ("base", "base", True, "p")}
    # the model without adapter on its own transcripts
    job = read_job(tmp_path, [dict(ITEM, meta=dict(policy="base"))], policy="base")
    job.pop("checkpoint")
    assert handlers.read(eng, job, log)["checkpoint"] == "base"
    # a job that writes another number of rows than it expects leaves no output under its name
    job = read_job(tmp_path, [ITEM], expect_rows=5, out=str(tmp_path / "short" / "p.jsonl"))
    with pytest.raises(ValueError, match="4 readouts were written .* the job expects 5"):
        handlers.read(eng, job, log)
    assert [p.name for p in (tmp_path / "short").iterdir()] == ["p.jsonl.tmp"]


def test_score_and_sample_jobs_name_their_weights_too(tmp_path):
    eng, model = engine()
    (tmp_path / "prompts.jsonl").write_text(json.dumps(dict(prompt_id="q", prompt_ids=[5, 6], n_prompt=2)) + "\n")
    (tmp_path / "tokens.jsonl").write_text(json.dumps(dict(prompt_id="q", tokens=[7, 8, 9])) + "\n")
    job = dict(handler="score", policy="p", checkpoint=CKPT, prompts=str(tmp_path / "prompts.jsonl"),
               tokens_from=str(tmp_path / "tokens.jsonl"), out=str(tmp_path / "out" / "score.jsonl"))
    result = handlers.score(eng, job, lambda line: None)
    (row,) = [json.loads(line) for line in Path(job["out"]).read_text().splitlines()]
    assert (row["scored_by"], row["checkpoint"]["sampler_path"]) == ("p", CKPT)
    assert (row["tokens"], len(row["logprobs"])) == ([7, 8, 9], 3)
    assert result["tokens"] == 3 and sorted(p.name for p in (tmp_path / "out").iterdir()) == ["score.jsonl"]
    for wrong, message in ((dict(checkpoint=None), 'names no "checkpoint"'), (dict(policy=None), 'names no "policy"'),
                           (dict(checkpoint=CKPT + "x"), "the job expects")):
        with pytest.raises(ValueError, match=message):
            handlers.score(eng, {k: v for k, v in dict(job, **wrong).items() if v is not None}, lambda line: None)


# --- a loaded adapter is the whole converted adapter, and is its checkpoint's -----------------------------------------

class LoadingEngine:
    """Stands in for the engine where a policy is loaded: PEFT's part is a dict of named tensors, the routed
    experts' part is the engine's own ExpertLoRA. drop: a part of a tensor's name that this engine fails to load."""

    def __init__(self, drop: str | None = None):
        self.params, self.policies, self.expert_lora, self.drop = {}, {}, E.ExpertLoRA(), drop
        self.layers = [NS(mlp=NS(experts=NS(down_proj=torch.zeros(1)))) for _ in range(BLOCKS)]
        self.peft = NS(named_parameters=lambda: list(self.params.items()), peft_config={},
                       delete_adapter=self.delete_adapter)

    def delete_adapter(self, name):
        self.params = {k: v for k, v in self.params.items() if f".{name}." not in k}
        del self.peft.peft_config[name]

    def load_policy(self, name, folder):  # as Engine.load_policy registers a policy
        self.peft.peft_config[name] = "loaded"
        for k, v in load_file(f"{folder}/peft/adapter_model.safetensors").items():
            if self.drop is None or self.drop not in k:
                self.params[k.replace(".lora_A.", f".lora_A.{name}.").replace(".lora_B.", f".lora_B.{name}.")] = v
        layers = self.expert_lora.load(name, f"{folder}/experts.safetensors", self.layers)
        self.policies[name] = dict(folder=folder, expert_layers=len(layers), peft_modules=305, dtypes=["torch.float32"],
                                   manifest=json.loads(Path(f"{folder}/manifest.json").read_text()))
        return self.policies[name]


def converted(tmp_path, name="p", identity=IDENTITY) -> Path:
    """A made-up export with its identity beside it, converted as the fetcher converts it."""
    src = tmp_path / name
    tinker_adapter(src)
    (src / "identity.json").write_text(json.dumps(identity))
    convert.convert(str(src), str(src / "converted"))
    return src / "converted"


def nothing_left(eng, name="p") -> bool:
    return (name not in eng.policies and name not in eng.expert_lora.adapters and name not in eng.peft.peft_config
            and not any(f".{name}." in k for k in eng.params))


def test_a_policy_is_loaded_only_as_the_whole_converted_adapter(tmp_path):
    folder = converted(tmp_path)
    eng = LoadingEngine()
    res = handlers.load_policy(eng, dict(name="p", folder=str(folder)), lambda line: None)
    man = json.loads((folder / "manifest.json").read_text())
    assert res["all_tensors_arrived"] is True and res["loaded"]["peft_tensors"] == 610 and "p" in eng.policies
    for part in ("peft", "experts_A_side", "experts_B_side"):
        for k in ([f"lora_{f}_abs_sum_peft" for f in "AB"] if part == "peft" else [f"lora_abs_sum_{part}"]):
            assert res["loaded"][k] == pytest.approx(man[k], rel=1e-5) and man[k] > 0
    with pytest.raises(ValueError, match="holds a policy 'p' already"):
        handlers.load_policy(eng, dict(name="p", folder=str(folder)), lambda line: None)
    for name in ("base", "lens", "p:swap"):
        with pytest.raises(ValueError, match="a policy cannot be named"):
            handlers.load_policy(eng, dict(name=name, folder=str(folder)), lambda line: None)
    # an engine that fails to load a tensor: the load fails, and no policy of that name is left to read with
    for drop, message in ((".lm_head.lora_B", "peft_tensors: 609 loaded, 610 converted"),):
        eng = LoadingEngine(drop=drop)
        with pytest.raises(ValueError, match=message):
            handlers.load_policy(eng, dict(name="p", folder=str(folder)), lambda line: None)
        assert nothing_left(eng)


def test_a_converted_adapter_that_is_not_whole_or_not_its_manifests_is_not_loaded(tmp_path):
    folder = converted(tmp_path)
    man = json.loads((folder / "manifest.json").read_text())
    peft_file = folder / "peft" / "adapter_model.safetensors"
    whole = load_file(str(peft_file))

    def refused(message):
        eng = LoadingEngine()
        with pytest.raises(ValueError, match=message):
            handlers.load_policy(eng, dict(name="p", folder=str(folder)), lambda line: None)
        assert nothing_left(eng)

    # every lora_A tensor of the linear part zeroed: the lora_B sums alone would not see it
    save_file({k: torch.zeros_like(v) if "lora_A" in k else v for k, v in whole.items()}, str(peft_file))
    refused("lora_A_abs_sum_peft: 0.0 loaded")
    # the output head missing from the converted files, and from a manifest that counts what it has
    save_file({k: v for k, v in whole.items() if "lm_head" not in k}, str(peft_file))
    refused("peft_tensors: 608 loaded, 610 converted")
    (folder / "manifest.json").write_text(json.dumps(dict(man, peft_tensors=608, peft_target_modules=304)))
    refused("the manifest's peft_tensors is 608, not 610; the manifest's peft_target_modules is 304, not 305")
    # a manifest from before the names were checked
    save_file(whole, str(peft_file))
    (folder / "manifest.json").write_text(json.dumps({k: v for k, v in man.items() if k != "names_sha256"}))
    refused("the manifest's names_sha256 is None")
    (folder / "manifest.json").write_text(json.dumps({k: v for k, v in man.items() if k != "lora_A_abs_sum_peft"}))
    refused("lora_A_abs_sum_peft: .* loaded, None converted")
    # the routed experts' factors of one block missing
    (folder / "manifest.json").write_text(json.dumps(man))
    experts = load_file(str(folder / "experts.safetensors"))
    save_file({k: v for k, v in experts.items() if not k.startswith("layers.9.")}, str(folder / "experts.safetensors"))
    refused("expert_layers: .* loaded")


def test_a_job_loads_the_policy_it_reads_with_when_the_engine_does_not_hold_it(tmp_path, monkeypatch):
    """A new worker holds no policy, and the load jobs of the one before are done. A job that reads with a policy
    loads it from the policy's folder on the pod, and reads only if that folder holds the checkpoint it expects."""
    converted(tmp_path)
    monkeypatch.setattr(handlers, "ADAPTERS", str(tmp_path))
    eng = LoadingEngine()
    policy, identity = handlers.weights_of(eng, dict(policy="p", checkpoint=CKPT), lambda line: None)
    assert policy == "p" and identity["sampler_path"] == CKPT and len(identity["source_sha256"]) == 64
    assert "p" in eng.policies and len(eng.params) == 610
    assert handlers.weights_of(eng, dict(policy="p:noexperts", checkpoint=CKPT), lambda line: None)[0] == "p:noexperts"
    assert len(eng.params) == 610  # held already: not loaded twice
    # the folder holds another checkpoint than the job expects: nothing is left loaded
    eng = LoadingEngine()
    with pytest.raises(ValueError, match="the folder holds the export of .*000500.*, not of .*000750"):
        handlers.weights_of(eng, dict(policy="p", checkpoint=CKPT.replace("500", "750")), lambda line: None)
    assert nothing_left(eng)
    # a folder without an identity (converted by hand) is no checkpoint's
    convert.convert(str(tmp_path / "p"), str(tmp_path / "q" / "converted"))
    manifest = tmp_path / "q" / "converted" / "manifest.json"
    manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), identity=None)))
    with pytest.raises(ValueError, match="the folder holds the export of None"):
        handlers.weights_of(eng, dict(policy="q", checkpoint=CKPT), lambda line: None)
    assert nothing_left(eng, "q")
    with pytest.raises(FileNotFoundError):  # no such folder on the pod
        handlers.weights_of(eng, dict(policy="unknown", checkpoint=CKPT), lambda line: None)
    assert nothing_left(eng, "unknown")
    assert handlers.weights_of(eng, dict(policy="base"), lambda line: None) == ("base", "base")


# --- which checkpoint an adapter folder on the pod holds --------------------------------------------------------------

def urls_file(root: Path, name="p", identity=IDENTITY, text=None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    f = root / "urls.json"
    f.write_text(text if text is not None else json.dumps({name: dict(
        identity=identity, files={fn: f"https://signed.example/{fn}?sig=SECRET" for fn in fetcher.FILES})}))
    return f


def test_an_adapter_folder_on_the_pod_holds_one_checkpoint_and_says_which(tmp_path, capsys):
    root, src, calls = tmp_path / "adapters", tmp_path / "export", []
    tinker_adapter(src)

    def download(url, dst, label):
        calls.append(label)
        Path(dst).write_bytes((src / Path(dst).name).read_bytes())

    def converting(folder, out):
        calls.append("convert")
        return convert.convert(folder, out)

    urls = urls_file(root)
    assert fetcher.fetch(str(root), download, converting) == ["p"]
    assert calls == ["p/adapter_config.json", "p/adapter_model.safetensors", "convert"] and not urls.exists()
    held = json.loads((root / "p" / "identity.json").read_text())
    data = (src / "adapter_model.safetensors").read_bytes()
    assert {k: held[k] for k in IDENTITY} == IDENTITY
    assert held["files"]["adapter_model.safetensors"] == dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    man = json.loads((root / "p" / "converted" / "manifest.json").read_text())
    assert man["identity"] == held and man["source_sha256"] == held["files"]["adapter_model.safetensors"]["sha256"]
    # the same checkpoint again (a later export of it): nothing is downloaded or converted again
    calls.clear()
    urls_file(root, identity=dict(IDENTITY, export_path="tinker://export/later"))
    assert fetcher.fetch(str(root), download, converting) == ["p"] and calls == []
    # another checkpoint under the same name: refused, and the first one's files stay what they are
    other = dict(IDENTITY, sampler_path=CKPT.replace("500", "750"),
                 state_path=IDENTITY["state_path"].replace("500", "750"))
    urls = urls_file(root, identity=other)
    with pytest.raises(SystemExit, match="holds the export of .*000500 \\(policy p\\), not of .*000750"):
        fetcher.fetch(str(root), download, converting)
    assert calls == [] and not urls.exists()
    assert json.loads((root / "p" / "identity.json").read_text()) == held
    # a folder with files and no identity: it is not known what it holds
    (root / "old").mkdir()
    (root / "old" / "adapter_model.safetensors").write_bytes(b"weights")
    urls = urls_file(root, name="old", identity=dict(IDENTITY, policy="old"))
    with pytest.raises(SystemExit, match="has files and no identity.json"):
        fetcher.fetch(str(root), download, converting)
    assert calls == [] and not urls.exists()
    # an identity without the checkpoint's paths, and other files than an export's
    for text, message in ((json.dumps({"n": dict(identity=dict(policy="n"), files=dict.fromkeys(fetcher.FILES, "u"))}),
                           "the identity given has no"),
                          (json.dumps({"n": dict(identity=IDENTITY, files={"adapter_config.json": "u"})}),
                           "the export's files are"),
                          (json.dumps({"n": dict(identity=IDENTITY, files=dict.fromkeys(fetcher.FILES, "u"))}),
                           "the identity given is of the policy 'p'")):
        urls = urls_file(root, text=text)
        with pytest.raises(SystemExit, match=message):
            fetcher.fetch(str(root), download, converting)
        assert not urls.exists()
    assert "SECRET" not in capsys.readouterr().out


def test_the_url_file_is_removed_also_when_it_does_not_parse_and_a_cut_off_fetch_goes_on(tmp_path):
    root, src, calls = tmp_path / "adapters", tmp_path / "export", []
    tinker_adapter(src)
    urls = urls_file(root, text='{"p": {"identity": {"policy": "p", "sampler_path": "tinker://r/s')  # cut off
    with pytest.raises(json.JSONDecodeError):
        fetcher.fetch(str(root), None, None)
    assert not urls.exists()

    def download(url, dst, label):
        calls.append(label)
        if label.endswith("safetensors") and len(calls) == 2:
            raise SystemExit(1)  # the first try of the large file fails
        Path(dst).write_bytes((src / Path(dst).name).read_bytes())

    urls = urls_file(root)
    with pytest.raises(SystemExit):
        fetcher.fetch(str(root), download, convert.convert)
    assert not urls.exists() and "files" not in json.loads((root / "p" / "identity.json").read_text())
    assert not (root / "p" / "converted").exists()
    urls_file(root)
    fetcher.fetch(str(root), download, convert.convert)  # the file that is there is kept, the other is fetched
    assert calls == ["p/adapter_config.json", "p/adapter_model.safetensors", "p/adapter_model.safetensors"]
    assert "files" in json.loads((root / "p" / "identity.json").read_text())
    assert json.loads((root / "p" / "converted" / "manifest.json").read_text())["identity"]["sampler_path"] == CKPT


# --- the worker -----------------------------------------------------------------------------------------------------

HANDLERS = '''
import json, os
def note(eng, job, log):
    with open(job["ran"], "a") as f:
        f.write(json.dumps([eng, job["n"]]) + "\\n")
    return dict(seen=job["n"])
def fail(eng, job, log):
    raise RuntimeError("no such adapter")
def cuda(eng, job, log):
    raise RuntimeError("CUDA error: unspecified launch failure")
def rows(eng, job, log):
    os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
    with open(job["out"], "w") as f:
        f.write("{}\\n" * job["write"])
    return dict(readouts=job["write"])
def stop(eng, job, log):
    open(job["stop"], "w").close()
    return "stopping"
'''


def test_the_worker_runs_its_jobs_in_order_once_and_ends_at_the_stop_file(tmp_path, monkeypatch):
    root = tmp_path / "root"
    jobs_in, jobs_out = root / "in" / "glm_lens" / "jobs", root / "out" / "glm_lens" / "jobs"
    jobs_in.mkdir(parents=True)
    jobs_out.mkdir(parents=True)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_glm_lens_handlers.py").write_text(HANDLERS)
    monkeypatch.syspath_prepend(str(tmp_path / "code"))
    import fake_glm_lens_handlers as handlers
    ran, lines = tmp_path / "ran.jsonl", []

    def no_wait(seconds):  # the worker would wait for more jobs: the stop file was not found
        raise AssertionError("the worker did not end")

    monkeypatch.setattr(worker.time, "sleep", no_wait)
    jobs = dict(b_second=dict(handler="fail"), a_first=dict(handler="note", n=1, ran=str(ran)),
                c_third=dict(handler="note", n=3, ran=str(ran)), d_done=dict(handler="note", n=4, ran=str(ran)),
                z_last=dict(handler="stop", stop=str(root / "in" / "glm_lens" / "STOP")))
    for name, job in jobs.items():
        (jobs_in / f"{name}.json").write_text(json.dumps(job))
    (jobs_out / "d_done.done").write_text("{}")  # a job that ran before is not run again
    assert worker.pending(str(jobs_in), str(jobs_out)) == ["a_first", "b_second", "c_third", "z_last"]
    assert worker.serve("the engine", handlers, str(root), poll=0.01, log=lines.append) == "stop"
    assert (root / "out" / "glm_lens" / "WORKER_ENDED").read_text() == "stop\n"
    # in the order of the names; a failed job does not end the worker
    assert [json.loads(line) for line in ran.read_text().splitlines()] == [["the engine", 1], ["the engine", 3]]
    done = json.loads((jobs_out / "a_first.done").read_text())
    assert done["result"] == dict(seen=1) and done["job"] == jobs["a_first"] and "seconds" in done
    assert "RuntimeError: no such adapter" in (jobs_out / "b_second.failed").read_text()
    assert sorted(p.name for p in jobs_out.iterdir()) == ["a_first.done", "b_second.failed", "c_third.done",
                                                         "d_done.done", "z_last.done"]  # no .running is left
    assert worker.pending(str(jobs_in), str(jobs_out)) == [] and lines[-1] == "STOP found: the worker ends"
    # the next worker starts clean: no STOP file, no .running file and no engine marker of the one before
    (jobs_out / "c_third.running").write_text("")
    (root / "out" / "glm_lens" / "ENGINE_READY").write_text("150.2")
    worker.clear_stale(str(root))
    assert not (root / "in" / "glm_lens" / "STOP").exists()
    assert not (root / "out" / "glm_lens" / "ENGINE_READY").exists()
    assert not (root / "out" / "glm_lens" / "WORKER_ENDED").exists()
    assert not list(jobs_out.glob("*.running")) and (jobs_out / "a_first.done").exists()


def job_folders(tmp_path, monkeypatch, jobs: dict):
    """A pod's folders with these job files and the stand-in handlers; the worker's waits fail the test."""
    root = tmp_path / "root"
    jobs_in, jobs_out = root / "in" / "glm_lens" / "jobs", root / "out" / "glm_lens" / "jobs"
    jobs_in.mkdir(parents=True)
    jobs_out.mkdir(parents=True)
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "fake_glm_lens_handlers.py").write_text(HANDLERS)
    monkeypatch.syspath_prepend(str(tmp_path / "code"))
    sys.modules.pop("fake_glm_lens_handlers", None)
    import fake_glm_lens_handlers

    def no_wait(seconds):
        raise AssertionError("the worker or the wait did not end")

    monkeypatch.setattr(worker.time, "sleep", no_wait)
    for name, job in jobs.items():
        (jobs_in / f"{name}.json").write_text(json.dumps(job))
    return root, jobs_out, fake_glm_lens_handlers


def test_a_cuda_error_ends_the_worker_and_leaves_the_other_jobs_for_a_new_one(tmp_path, monkeypatch):
    """After a CUDA error the process cannot compute any more: the jobs behind it would all fail, and a failed job
    does not run again under its name. The worker ends instead; an error of another kind does not end it."""
    ran = tmp_path / "ran.jsonl"
    root, jobs_out, handlers_ = job_folders(tmp_path, monkeypatch, dict(
        a=dict(handler="fail"), b=dict(handler="cuda"), c=dict(handler="note", n=3, ran=str(ran)),
        d=dict(handler="note", n=4, ran=str(ran))))
    lines = []
    assert worker.serve("the engine", handlers_, str(root), poll=0.01, log=lines.append) == "cuda_error"
    assert sorted(p.name for p in jobs_out.iterdir()) == ["a.failed", "b.failed"] and not ran.exists()
    assert "CUDA error: unspecified launch failure" in (jobs_out / "b.failed").read_text()
    ended = (root / "out" / "glm_lens" / "WORKER_ENDED").read_text()
    assert ended.startswith("cuda_error in job b: RuntimeError; 2 jobs left: ['c', 'd']")
    assert worker.pending(str(root / "in" / "glm_lens" / "jobs"), str(jobs_out)) == ["c", "d"]
    assert not worker.cuda_error(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    # a new worker runs what is left (its last job here is the stop)
    (root / "in" / "glm_lens" / "jobs" / "e.json").write_text(json.dumps(dict(
        handler="stop", stop=str(root / "in" / "glm_lens" / "STOP"))))
    worker.clear_stale(str(root))
    assert worker.serve("a new engine", handlers_, str(root), poll=0.01, log=lines.append) == "stop"
    assert [json.loads(line) for line in ran.read_text().splitlines()] == [["a new engine", 3], ["a new engine", 4]]


def test_the_wait_ends_when_every_job_is_done_and_whole_or_cannot_be(tmp_path, monkeypatch):
    out = tmp_path / "reads"
    root, jobs_out, handlers_ = job_folders(tmp_path, monkeypatch, dict(
        a=dict(handler="rows", out=str(out / "a.jsonl"), write=3, expect_rows=3),
        b=dict(handler="rows", out=str(out / "b.jsonl"), write=2, expect_rows=3),
        c=dict(handler="fail"), d=dict(handler="note", n=1, ran=str(tmp_path / "ran.jsonl"))))
    jobs_in, said = str(root / "in" / "glm_lens" / "jobs"), []
    pid = root / "out" / "glm_lens" / "worker.pid"
    # no worker is running: the open jobs cannot get done
    assert worker.wait(str(root), poll=0.01, log=said.append) == 1
    assert said[:4] == [f"job {n}: not run: no worker is running" for n in "abcd"]
    assert said[-1] == "4 jobs are not right"
    for name in "abcd":
        worker.run_job("the engine", handlers_, name, jobs_in, str(jobs_out), log=lambda line: None)
    said.clear()
    assert worker.wait(str(root), poll=0.01, log=said.append) == 1
    assert said == [f"job b: {out / 'b.jsonl'} has 2 rows, the job expects 3", "job c: failed", "2 jobs are not right"]
    assert worker.wait(str(root), ["a", "d"], poll=0.01, log=said.append) == 0
    assert said[-1] == "all jobs are done and whole"
    assert worker.wait(str(root), ["a", "zz"], poll=0.01, log=said.append) == 1 and "job zz: no such job file" in said
    assert worker.wait(str(tmp_path / "empty"), poll=0.01, log=said.append) == 1  # the jobs were not put on the pod
    assert said[-1] == "there is no job file to wait for"
    # with a running worker and an open job the wait goes on (here: until the test's sleep stops it)
    (root / "in" / "glm_lens" / "jobs" / "e.json").write_text(json.dumps(dict(handler="note", n=2, ran="x")))
    pid.write_text(str(os.getpid()))
    assert worker.worker_runs(str(root))
    with pytest.raises(AssertionError, match="did not end"):
        worker.wait(str(root), poll=0.01, log=said.append)
    pid.write_text("not a pid")
    assert not worker.worker_runs(str(root)) and worker.wait(str(root), poll=0.01, log=said.append) == 1


# --- what the engine does before it loads the model -------------------------------------------------------------------

class ModelLoadReached(Exception):
    """Raised by the stand-in for the model's loader: the engine got past its checks."""


def kernel_table(entry=None, loaded=None):
    """Stands in for transformers.integrations.hub_kernels: its table of kernels and of the kernels it has loaded."""
    table = types.ModuleType("transformers.integrations.hub_kernels")
    table._HUB_KERNEL_MAPPING = {E.FP8_KERNEL: entry or {"repo_id": E.FP8_KERNEL_REPO, "version": 4},
                                 "deep-gemm": {"repo_id": "kernels-community/deep-gemm", "version": 2}}
    table._KERNEL_MODULE_MAPPING = {} if loaded is None else {E.FP8_KERNEL: loaded}
    return table


def test_the_fp8_kernel_is_loaded_at_its_pinned_commit(monkeypatch):
    table = kernel_table()
    monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels", table)
    assert E.fp8_kernel_info() == dict(pinned_revision=E.FP8_KERNEL_REVISION, loaded=False, file=None,
                                       transformers_entry={"repo_id": E.FP8_KERNEL_REPO, "version": 4},
                                       file_names_the_revision=False)
    E.pin_fp8_kernel()
    pinned = {"repo_id": "kernels-community/finegrained-fp8", "revision": "d46ff509c2cad46f4390ca41fe9d7dcbb1559d92"}
    assert table._HUB_KERNEL_MAPPING[E.FP8_KERNEL] == pinned  # what transformers' loader reads: a commit, no version
    assert table._HUB_KERNEL_MAPPING["deep-gemm"] == {"repo_id": "kernels-community/deep-gemm", "version": 2}
    E.pin_fp8_kernel()  # a second engine in one process
    kernel = types.ModuleType("finegrained_fp8")
    kernel.__file__ = f"/root/hf/hub/kernels--x/snapshots/{E.FP8_KERNEL_REVISION}/build/torch-cuda/fp8/__init__.py"
    table._KERNEL_MODULE_MAPPING[E.FP8_KERNEL] = kernel
    assert E.fp8_kernel_info() == dict(pinned_revision=E.FP8_KERNEL_REVISION, loaded=True, file=kernel.__file__,
                                       transformers_entry=pinned, file_names_the_revision=True)
    for other in (kernel_table(entry={"repo_id": E.FP8_KERNEL_REPO, "version": 5}),
                  kernel_table(entry={"repo_id": "someone/finegrained-fp8", "version": 4})):
        monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels", other)
        with pytest.raises(RuntimeError, match="cannot be pinned"):
            E.pin_fp8_kernel()
    monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels", kernel_table(loaded=kernel))
    with pytest.raises(RuntimeError, match="was loaded before its commit was pinned"):
        E.pin_fp8_kernel()


def test_the_engine_checks_the_lens_and_pins_the_kernel_before_it_loads_the_model(tmp_path, monkeypatch):
    """Engine.__init__ itself, with stand-ins for transformers and PEFT: a lens whose card or whose rendered prompt
    is not the contract's stops it before the model's loader is called, and with the right ones the loader is
    reached with the kernel's commit pinned."""
    import transformers

    template = "the lens's chat template"
    monkeypatch.setattr(E, "TEMPLATE_SHA", hashlib.sha256(template.encode()).hexdigest())
    monkeypatch.setattr(E, "LENS_DIR", str(tmp_path))
    run = tmp_path / E.LENS_RUN
    run.mkdir(parents=True)
    (tmp_path / "chat_template.jinja").write_text(template)
    table = kernel_table()
    monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels", table)
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=None))
    loads, rendering = [], dict(effort="Max")

    class Tok:
        def apply_chat_template(self, messages, **kw):
            assert kw["chat_template"] == template and kw["enable_thinking"] is False
            self.text = messages[0]["content"]
            return {"input_ids": torch.tensor([[11, 12, E.SLOT_ID, 13]])}

        def decode(self, ids, skip_special_tokens=False):
            return (f"[gMASK]<sop><|system|>Reasoning Effort: {rendering['effort']}<|user|>{self.text}"
                    "<|assistant|><think></think>")

    class AutoTok:
        @staticmethod
        def from_pretrained(name, revision):
            assert (name, revision) == (E.BASE, E.REVISION)
            return Tok()

    class AutoModel:
        @staticmethod
        def from_pretrained(*a, **kw):
            loads.append(dict(table._HUB_KERNEL_MAPPING[E.FP8_KERNEL]))
            raise ModelLoadReached

    monkeypatch.setattr(transformers, "AutoTokenizer", AutoTok, raising=False)
    monkeypatch.setattr(transformers, "AutoModelForCausalLM", AutoModel, raising=False)

    def write_card(**read):
        c = card()
        c["read"].update(read)
        c["subject_notes"]["chat_template_sha256"] = E.TEMPLATE_SHA
        (run / "olens.json").write_text(json.dumps(c))

    write_card()
    with pytest.raises(ModelLoadReached):
        E.Engine(log=lambda line: None)
    assert loads == [{"repo_id": E.FP8_KERNEL_REPO, "revision": E.FP8_KERNEL_REVISION}]  # pinned before the load
    write_card(alpha=8000.0)
    with pytest.raises(ValueError, match="does not state the read contract.*read.alpha"):
        E.Engine(log=lambda line: None)
    write_card()
    rendering["effort"] = "High"  # the lens's template renders its prompt otherwise
    with pytest.raises(ValueError, match="the lens's prompt for layer 15 renders as"):
        E.Engine(log=lambda line: None)
    rendering["effort"] = "Max"
    (tmp_path / "chat_template.jinja").write_text(template + " changed")
    with pytest.raises(AssertionError, match="another sha256"):
        E.Engine(log=lambda line: None)
    assert len(loads) == 1  # none of the three refused starts reached the model's loader
    monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels",
                        kernel_table(entry={"repo_id": E.FP8_KERNEL_REPO, "version": 5}))
    (tmp_path / "chat_template.jinja").write_text(template)
    with pytest.raises(RuntimeError, match="cannot be pinned"):
        E.Engine(log=lambda line: None)
    assert len(loads) == 1
