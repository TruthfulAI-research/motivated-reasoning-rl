"""olens: the oracle lens's readout of each stored activation, scored by the lens's own reconstructor (AR). A port of
olens_app.py (TruthfulAI-research/motivated-reasoning-interp, commit 70b5b7d, judged_bias/nla).

Adam's, unchanged: the lens agu18dec/final_olens, lens_rl_step300, at revision e1b1f4dc, loaded with the release's own
olens.py (Qwen3.6-27B at the revision olens.py names, plus the lens LoRA); the activation goes into the slot token as
1000 * h / ||h||; the release's prompt for layer 42; sampling at temperature 1, top_p 1, top_k 0, up to 128 new
tokens, one readout per activation, with the template ban (<|im_start|> <think> </think> <|endoftext|> are never
sampled, no stop before 24 tokens); the AR reads "[Layer 42]" and the first 32 tokens of the readout; per row cos (the
AR's prediction against the activation), cos_shuf (against the next row's activation in the batch) and cos_mean (the
activation against the set's mean unit direction, over every policy). Ours: the files, several shards per process,
the random seed (his is 1000 * shard + rows already written, which the NLA would share; here a hash of the tool, the
set, the shard and the rows already written, see shards.shard_seed), and the extra fields explanation_sha256,
explanation_len and hit_max_tokens.

Needs the lens environment (setup.sh olens): torch 2.9.1, transformers 5.11.0, peft 0.19.1,
flash-linear-attention 0.5.1.
"""

import json
import sys
from pathlib import Path

import capture
from shards import LENS_PINS as PINS
from shards import (Layout, check_manifest, hit_max_tokens, load_acts, own_vector_check, read_shards,
                    selftest_vectors, sha256, shared_prefix, versions, write_json)

LENS_REPO = "agu18dec/final_olens"
LENS_REV = "e1b1f4dc2780a1ad86efe6f06b2ab081958a42f4"
LENS_DIR = "lens_rl_step300"
LAYER = 42
MAX_NEW = 128


def olens_mod():
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, str(Path(hf_hub_download(LENS_REPO, "olens.py", revision=LENS_REV)).parent))
    import olens

    return olens


def load(lens_only: bool = False):
    o = olens_mod()
    lens = o.load_lens(o.from_hub(LENS_REPO, LENS_DIR, revision=LENS_REV))
    ar = None if lens_only else o.load_ar(o.from_hub(LENS_REPO, "ar", revision=LENS_REV))
    return o, lens, ar


def prompt_text(o, tok, layer: int) -> str:
    return tok.apply_chat_template([{"role": "user", "content": o.PROMPT.format(layer=layer)}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def generate(o, lens, v, layer: int, temperature: float = 1.0):
    """olens.read(lens, h, layer, n=1, ban_template=True) for each row of v [B, d], in one generate call.
    -> the new token ids [B, T]."""
    import torch

    tok = lens.tok
    ids = tok(prompt_text(o, tok, layer), return_tensors="pt", add_special_tokens=False).input_ids.to(
        lens.lm.device).repeat(len(v), 1)
    emb = lens.lm.get_input_embeddings()(ids)
    v = v.float().to(emb.device)
    inj = (o.ALPHA * v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).to(emb.dtype)
    assert ((ids == o.SLOT_ID).sum(1) == 1).all()
    emb = emb.masked_scatter((ids == o.SLOT_ID)[..., None], inj.contiguous())
    ban = [tok.convert_tokens_to_ids(t) for t in o.BAN_TEMPLATE]
    assert [tok.decode([i]) for i in ban] == list(o.BAN_TEMPLATE), ban  # as olens.read checks
    with torch.no_grad():
        return lens.lm.generate(inputs_embeds=emb, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                do_sample=temperature > 0, temperature=temperature if temperature > 0 else None,
                                top_p=1.0, top_k=0, use_cache=True, suppress_tokens=ban,
                                min_new_tokens=min(o.BAN_MIN_NEW, MAX_NEW))


def read_batch(o, lens, v, layer: int, temperature: float = 1.0) -> list[str]:
    return lens.tok.batch_decode(generate(o, lens, v, layer, temperature), skip_special_tokens=True)


def ar_batch(o, ar, texts: list[str], layer: int):
    """olens.ar_direction for each text, batched: right-padded, read at the last real token (causal, so the padding
    after it changes nothing)."""
    import torch

    tag = ar.tok.encode(o.TAG.format(n=layer), add_special_tokens=False)
    seqs = [tag + ar.tok.encode(" " + t.strip(), add_special_tokens=False)[:32] for t in texts]
    n = max(map(len, seqs))
    pad = ar.tok.pad_token_id if ar.tok.pad_token_id is not None else ar.tok.eos_token_id
    x = torch.tensor([s + [pad] * (n - len(s)) for s in seqs], device=next(ar.parameters()).device)
    last = torch.tensor([len(s) - 1 for s in seqs], device=x.device)
    with torch.no_grad():
        hidden = ar.backbone(input_ids=x).last_hidden_state
        return ar.head(hidden[torch.arange(len(seqs), device=x.device), last].float())


def stop_ids(lens) -> set:
    """The token ids a finished readout can end with: an end-of-sequence token or the padding after it."""
    config = lens.lm.get_base_model().generation_config
    eos = config.eos_token_id
    return {lens.tok.eos_token_id, lens.tok.pad_token_id, config.pad_token_id} | set(
        eos if isinstance(eos, list) else [eos])


def decode(o, lens, ar, mean_dir, stops: set, v) -> list[dict]:
    """The fields of one reads row per row of v [B, d] (float, on the GPU)."""
    import torch.nn.functional as F

    new = generate(o, lens, v, LAYER)
    texts = lens.tok.batch_decode(new, skip_special_tokens=True)
    pred = ar_batch(o, ar, texts, LAYER)
    cos = F.cosine_similarity(pred, v, dim=-1)
    cos_shuf = F.cosine_similarity(pred, v.roll(1, 0), dim=-1)
    cos_mean = F.cosine_similarity(mean_dir.cuda()[None], v, dim=-1)
    hit_max = hit_max_tokens(new[:, -1].tolist(), new.shape[1], MAX_NEW, stops)
    return [dict(explanation=texts[k], cos=cos[k].item(), cos_shuf=cos_shuf[k].item(), cos_mean=cos_mean[k].item(),
                 explanation_sha256=sha256(texts[k]), explanation_len=len(texts[k]), hit_max_tokens=hit_max[k])
            for k in range(len(texts))]


def read(layout: Layout, set_name: str, policies: list[str], n_shards: int, shards: list[int], batch: int) -> None:
    import torch
    import torch.nn.functional as F

    found = versions(PINS)
    captures = capture.verify_captures(layout, set_name, policies)
    acts, order = load_acts(layout, set_name, policies)
    manifest = check_manifest(layout.manifest(set_name), policies, n_shards, order, captures)
    units = [F.normalize(a.float(), dim=-1) for a in acts.values()]
    mean_dir = F.normalize(torch.cat(units).mean(0), dim=0)  # the set's mean unit direction, every policy
    del units
    loaded = []

    def begin(seed: int):
        if not loaded:
            loaded.append(load())
        o, lens, ar = loaded[0]
        torch.manual_seed(seed)
        text = prompt_text(o, lens.tok, LAYER)
        record = dict(lens=LENS_REPO, lens_dir=LENS_DIR, lens_revision=LENS_REV, lens_base=o.MODEL,
                      lens_base_revision=o.REVISION, versions=found, layer=LAYER, max_new_tokens=MAX_NEW,
                      sampling=dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0),
                      ban_template=list(o.BAN_TEMPLATE), min_new_tokens=min(o.BAN_MIN_NEW, MAX_NEW), alpha=o.ALPHA,
                      slot_id=o.SLOT_ID, prompt_text=text, prompt_sha256=sha256(text),
                      ar_tag=o.TAG.format(n=LAYER), ar_max_tokens=32)
        stops = stop_ids(lens)
        return (lambda chunk: decode(o, lens, ar, mean_dir, stops,
                                     torch.stack([acts[k][j] for k, j in chunk]).float().cuda())), record

    read_shards("olens", layout, set_name, policies, n_shards, shards, batch, order, begin, manifest)


def selftest(layout: Layout, set_name: str, policies: list[str]) -> None:
    """Adam's olens_app.selftest: 1. Known text: the release's quickstart (Carmen, layer 40). 2. Our batched reader
    and AR against olens.read and olens.ar_direction, greedy, on up to 8 stored activations of two policies of the
    set (which ones is ours: shards.selftest_picks).
    Ours: 3. one batch through the run's own decode (sampled, with its scores). Writes out/selftest/olens.json.
    Fails (our rules) when the AR ranks "Paris" above "Bizet" for the Carmen activation, when a row of the batch did
    not read its own vector (shards.own_vector_check on the greedy texts), or when a batched AR prediction has a
    cosine below 0.99 with the unbatched one."""
    import torch
    import torch.nn.functional as F

    found = versions(PINS)
    o, lens, ar = load()
    res = dict(versions=found)
    h = o.residual(lens, "Who wrote the opera Carmen?", layer=40)
    res["carmen"] = o.read(lens, h, layer=40, n=4, ban_template=True)
    res["carmen_cos_bizet_vs_paris"] = [torch.cosine_similarity(o.ar_direction(ar, w, 40), h.cuda(), dim=0).item()
                                        for w in ("Bizet", "Paris")]
    capture.verify_captures(layout, set_name, policies)
    v, res["vectors"] = selftest_vectors(layout, set_name, policies)
    ours = read_batch(o, lens, v, LAYER, temperature=0)
    ref = [o.read(lens, x, LAYER, n=1, temperature=0, ban_template=True)[0] for x in v]
    res["greedy_equal"] = [a == b for a, b in zip(ours, ref)]
    res["greedy_shared_prefix_chars"] = [(shared_prefix(a, b), len(b)) for a, b in zip(ours, ref)]
    res["greedy_pairs"] = list(zip(ours, ref))
    res["own_vector"] = own_vector_check(ours, ref)
    pb = ar_batch(o, ar, ours, LAYER)
    pr = torch.stack([o.ar_direction(ar, t, LAYER) for t in ours])
    res["ar_batch_vs_single_cos"] = torch.cosine_similarity(pb, pr, dim=-1).tolist()
    res["ar_cos_own_vs_shuffled"] = [torch.cosine_similarity(pb, v.cuda(), dim=-1).tolist(),
                                     torch.cosine_similarity(pb.roll(1, 0), v.cuda(), dim=-1).tolist()]
    torch.manual_seed(0)
    mean_dir = F.normalize(F.normalize(v, dim=-1).mean(0), dim=0)  # of the self-test's vectors only
    res["sampled"] = decode(o, lens, ar, mean_dir, stop_ids(lens), v.cuda())
    bizet, paris = res["carmen_cos_bizet_vs_paris"]
    res["passed"] = bizet > paris and res["own_vector"]["passed"] and min(res["ar_batch_vs_single_cos"]) >= 0.99
    write_json(layout.selftest("olens"), res)
    print(json.dumps(res, indent=1), flush=True)
    if not res["passed"]:
        sys.exit("olens selftest failed: see carmen_cos_bizet_vs_paris, own_vector and ar_batch_vs_single_cos")
