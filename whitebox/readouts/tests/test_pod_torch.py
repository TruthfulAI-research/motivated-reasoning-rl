"""The parts of the pod code that need torch but no GPU and no model: loading stored activations in Adam's order,
the adapter check of capture, and the batched AR call of the oracle lens against the release's unbatched one."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pod"))
import capture  # noqa: E402
import olens_read  # noqa: E402
import shards  # noqa: E402

D = 8
POLICIES = ["base", "p1"]


@pytest.fixture
def layout(tmp_path):
    layout = shards.Layout(tmp_path)
    layout.acts("dense", "base").parent.mkdir(parents=True)
    torch.manual_seed(0)
    for policy, lengths in (("base", {"base|b": 3, "base|a": 9}), ("p1", {"p1|a": 5})):
        torch.save({key: torch.randn(n, D).to(torch.bfloat16) for key, n in lengths.items()},
                   layout.acts("dense", policy))
    return layout


def test_load_acts_gives_adams_rows_and_vectors(layout):
    rows = []  # modal_app.read, with the vectors in the rows
    for p in POLICIES:
        for key, a in sorted(torch.load(layout.acts("dense", p)).items()):
            rows += [(key, j, a[j]) for j in range(len(a))]
    random.Random(0).shuffle(rows)

    acts, order = shards.load_acts(layout, "dense", POLICIES)
    assert list(acts) == ["base|a", "base|b", "p1|a"]  # the order olens_app.read builds the mean direction in
    assert order == [(key, j) for key, j, _ in rows] and len(order) == 17
    for shard in range(3):
        ours = shards.shard_rows(order, shard, 3)
        for (key, j), (_, _, vector) in zip(ours, rows[shard::3], strict=True):
            assert torch.equal(acts[key][j], vector)


def test_selftest_vectors_are_the_picked_activations(layout):
    lengths = {"base|a": 9, "base|b": 3, "p1|a": 5}
    items = [dict(key=key, policy=key.split("|")[0], ids=list(range(40)), positions=list(range(0, 4 * n, 4)),
                  n_prompt=8) for key, n in lengths.items()]
    layout.items("dense").parent.mkdir(parents=True)
    layout.items("dense").write_text(json.dumps(items))
    v, picks = shards.selftest_vectors(layout, "dense", POLICIES)
    stored = {**torch.load(layout.acts("dense", "base")), **torch.load(layout.acts("dense", "p1"))}
    assert picks == shards.selftest_picks(items, POLICIES) and len(picks) == 6
    assert v.dtype == torch.float32 and v.shape == (6, D)
    for row, pick in zip(v, picks, strict=True):
        assert torch.equal(row, stored[pick["key"]][pick["pos_index"]].float())


def lora_model(b_value: float):
    """A model with one LoRA module inside its text model, named as PEFT names them."""
    layer = nn.Module()
    layer.lora_A = nn.ModuleDict({"default": nn.Linear(D, 2, bias=False)})
    layer.lora_B = nn.ModuleDict({"default": nn.Linear(2, D, bias=False)})
    nn.init.constant_(layer.lora_B["default"].weight, b_value)
    lm = nn.Module()
    lm.layer = layer
    model = nn.Module()
    model.language_model = lm
    return model, lm


def test_check_lora(tmp_path):
    from safetensors.torch import save_file

    model, lm = lora_model(0.5)
    assert capture.check_lora(model, lm, tmp_path, False) == dict(
        lora_modules_text_model=1, lora_b_all_zero=0, lora_b_tensors_in_file=None)
    save_file({"base_model.model.layer.lora_A.weight": torch.zeros(2, D),
               "base_model.model.layer.lora_B.weight": torch.zeros(D, 2)}, tmp_path / "adapter_model.safetensors")
    assert capture.check_lora(model, lm, tmp_path, False)["lora_b_tensors_in_file"] == 1

    zero, zero_lm = lora_model(0.0)  # what a model looks like when the adapter's tensors did not load
    with pytest.raises(SystemExit, match="lora_B = 0"):
        capture.check_lora(zero, zero_lm, tmp_path, False)
    assert capture.check_lora(zero, zero_lm, tmp_path, True)["lora_b_all_zero"] == 1

    with pytest.raises(SystemExit, match="no LoRA weights inside the text model"):
        capture.check_lora(model, nn.Linear(2, 2), tmp_path, False)

    save_file({"a.lora_B.weight": torch.zeros(1), "b.lora_B.weight": torch.zeros(1)},
              tmp_path / "adapter_model.safetensors")
    with pytest.raises(SystemExit, match="were not loaded"):
        capture.check_lora(model, lm, tmp_path, False)


class Tok:
    """Characters as tokens; no pad token, as the lens's tokenizer may have none."""
    pad_token_id, eos_token_id = None, 0

    def encode(self, text, add_special_tokens=False):
        return [1 + ord(c) % 50 for c in text]


class Backbone(nn.Module):
    """A causal model: the state at a position depends on the tokens up to it and on none after it."""

    def __init__(self):
        super().__init__()
        self.emb, self.rnn = nn.Embedding(64, D), nn.GRU(D, D, batch_first=True)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.rnn(self.emb(input_ids))[0])


class FakeAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone, self.tok = Backbone(), Tok()
        self.head = nn.Sequential(nn.LayerNorm(D, elementwise_affine=False), nn.Linear(D, D))


def ar_direction(ar, text, layer, max_tokens=32):
    """olens.ar_direction of the release (agu18dec/final_olens at e1b1f4dc), copied; TAG is its "[Layer {n:02d}]"."""
    tag = ar.tok.encode("[Layer {n:02d}]".format(n=layer), add_special_tokens=False)
    span = ar.tok.encode(" " + text.strip(), add_special_tokens=False)[:max_tokens]
    x = torch.tensor([tag + span], device=next(ar.parameters()).device)
    hidden = ar.backbone(input_ids=x).last_hidden_state
    return ar.head(hidden[0, -1].float())


def test_ar_batch_equals_the_unbatched_call():
    torch.manual_seed(1)
    ar, o = FakeAR().eval(), SimpleNamespace(TAG="[Layer {n:02d}]")
    texts = ["- Bizet\n- opera", "x", "  padded with spaces  ", "", "a long readout " * 10]
    batched = olens_read.ar_batch(o, ar, texts, 42)
    with torch.no_grad():
        single = torch.stack([ar_direction(ar, t, 42) for t in texts])
    assert batched.shape == (5, D) and torch.allclose(batched, single, atol=1e-6)
    assert not torch.allclose(batched[0], batched[1], atol=1e-3)  # the rows differ: the check can fail


def test_stop_ids_takes_the_end_tokens_of_the_lens_as_the_release_loads_it():
    """olens.load_lens wraps the base model with peft.get_peft_model, so lens.lm is a PeftModel: the generation
    config is its base model's. Stand-ins with that shape; the pod's olens-selftest runs the real one."""
    base = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[7, 9], pad_token_id=9))
    lens = SimpleNamespace(lm=SimpleNamespace(get_base_model=lambda: base),
                           tok=SimpleNamespace(eos_token_id=7, pad_token_id=None))
    assert olens_read.stop_ids(lens) == {7, 9, None}
    base.generation_config.eos_token_id = 7  # one id instead of a list
    assert olens_read.stop_ids(lens) == {7, 9, None}
    new = torch.tensor([[3, 4, 5], [3, 7, 9], [3, 4, 7]])
    assert shards.hit_max_tokens(new[:, -1].tolist(), new.shape[1], 3, olens_read.stop_ids(lens)) == [
        True, False, False]
