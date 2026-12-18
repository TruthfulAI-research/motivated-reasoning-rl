"""nla: the Qwen3.8 NLA's explanation of each stored activation, and its reconstruction error. A port of modal_app.read
(TruthfulAI-research/motivated-reasoning-interp, commit 70b5b7d, judged_bias/nla).

Adam's, unchanged: the NLA adamkarvonen/qwen3.8-27b-nla-L42 (its AV adapter on the Qwen3.6 av_base of
ceselder/qwen3.6-27b-nla-rl; its AR beside it on the same GPU); EasyNLA's own prompt, marker injection hook
(register_karvonen_hook at layer_idx=1), config and AR code at commit 5341921; sampling at temperature 1, top_p 1,
top_k 0, up to 256 new tokens, one explanation per activation; the explanation is the text inside <explanation> tags;
mse is the AR's MSE against the activation, both sqrt(d)-normalized; a row keeps "response" only when no explanation
was parsed. Ours: the files, several shards per process, the pinned revisions of the two repositories (his code
loads the newest), the random seed (Adam sets none; here a hash of the tool, the set, the shard and the rows already
written, see shards.shard_seed), and the extra fields raw (the whole decoded response), raw_sha256, raw_len and
hit_max_tokens.

Needs the NLA environment (setup.sh nla): torch 2.14.1, transformers 5.5.4, peft 0.19.1, flash-linear-attention 0.5.2.
"""

import json
import sys
from importlib import metadata
from types import SimpleNamespace

import capture
from shards import NLA_PINS as PINS
from shards import (Layout, check_manifest, hit_max_tokens, load_acts, own_vector_check, read_shards,
                    selftest_vectors, sha256, shared_prefix, versions, write_json)

EASYNLA_COMMIT = "53419216e0c38682feb777c8714a12cf01f6b381"
NLA_REPO = "adamkarvonen/qwen3.8-27b-nla-L42"
NLA_REVISION = "3eed75e56d93a6376554d82d68866141519a3ca5"  # main on 2026-11-14 (the release's one content commit)
AV_BASE_REPO = "ceselder/qwen3.6-27b-nla-rl"
AV_BASE_REVISION = "5a13b7ec21a69fcdd0fb24d5edbe96a92aef4b9f"  # main on 2026-11-14
MAX_NEW = 256


def easynla_commit() -> str:
    """The commit the installed EasyNLA (package `nla`) was built from; exits when it is not the pinned one."""
    url = json.loads(metadata.distribution("nla").read_text("direct_url.json") or "{}")
    commit = url.get("vcs_info", {}).get("commit_id")
    if commit != EASYNLA_COMMIT:
        sys.exit(f"the installed EasyNLA is at commit {commit}, the pin is {EASYNLA_COMMIT}")
    return commit


def nla_dirs() -> tuple[str, str]:
    return (capture.pinned_snapshot(NLA_REPO, NLA_REVISION,
                                    allow_patterns=["av_adapter/*", "ar_reconstructor/*", "nla_meta.yaml"]),
            capture.pinned_snapshot(AV_BASE_REPO, AV_BASE_REVISION, allow_patterns=["av_base/*"]))


def load():
    """The AV with EasyNLA's injection hook, its prompt, and the AR (as modal_app.read loads them)."""
    import torch
    import transformers
    from nla.config import load_nla_config
    from nla.models import NLACriticModel
    from nla.schema import resolve_target_scale
    from nla.utils import build_prompt_text, register_karvonen_hook
    from peft import PeftModel

    nla_dir, av_base_dir = nla_dirs()
    tok = transformers.AutoTokenizer.from_pretrained(f"{av_base_dir}/av_base")
    cfg = load_nla_config(nla_dir, tok)
    base = transformers.AutoModelForCausalLM.from_pretrained(f"{av_base_dir}/av_base", dtype=torch.bfloat16,
                                                             device_map="cuda")
    av = PeftModel.from_pretrained(base, f"{nla_dir}/av_adapter").eval()
    vref = [None]
    register_karvonen_hook(av, vref, cfg.injection_token_id, cfg.injection_left_neighbor_id,
                           cfg.injection_right_neighbor_id, layer_idx=1)
    msgs = [{"role": "user", "content": cfg.actor_prompt_template.replace("{injection_char}", "<INJECT>")}]
    prompt_text = build_prompt_text(msgs, cfg.injection_char, tok)
    prompt = tok.encode(prompt_text, add_special_tokens=False)
    scale = resolve_target_scale(cfg.mse_scale, cfg.d_model)
    ar = NLACriticModel.from_pretrained(f"{nla_dir}/ar_reconstructor", torch_dtype=torch.bfloat16).cuda().eval()
    tok.padding_side = "right"
    stop_ids = {tok.eos_token_id, tok.pad_token_id}
    eos = base.generation_config.eos_token_id
    stop_ids |= set(eos if isinstance(eos, list) else [eos])
    return SimpleNamespace(tok=tok, cfg=cfg, av=av, vref=vref, prompt=prompt, prompt_text=prompt_text, scale=scale,
                           ar=ar, stop_ids=stop_ids, nla_revision=nla_dir.rstrip("/").split("/")[-1],
                           av_base_revision=av_base_dir.rstrip("/").split("/")[-1])


def explain(m, v, greedy: bool = False):
    """One response per row of v [B, d], in one generate call. Sampled as Adam samples; `greedy` is for the self-test
    only. -> (responses, hit_max_tokens)."""
    import torch

    ids = torch.tensor([m.prompt] * len(v), device="cuda")
    sampling = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
    m.vref[0] = v
    try:
        with torch.no_grad():
            seqs = m.av.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                 pad_token_id=m.tok.eos_token_id, **sampling)
    finally:
        m.vref[0] = None
    new = seqs[:, len(m.prompt):]
    return (m.tok.batch_decode(new, skip_special_tokens=True),
            hit_max_tokens(new[:, -1].tolist(), new.shape[1], MAX_NEW, m.stop_ids))


def decode(m, v, greedy: bool = False) -> list[dict]:
    """The fields of one reads row per row of v [B, d] (float, on the GPU). The AR runs on the batch's parsed
    explanations, right-padded and read at the last real token; mse is its MSE against the activation, both
    sqrt(d)-normalized."""
    import torch
    import torch.nn.functional as F
    from nla.schema import EXPLANATION_RE, normalize_activation
    from nla.utils import critic_predict

    responses, hit_max = explain(m, v, greedy)
    expl = [m_.group(1).strip() if (m_ := EXPLANATION_RE.search(r)) else None for r in responses]
    ok = [k for k, e in enumerate(expl) if e is not None]
    mse = {}
    if ok:
        enc = m.tok([m.cfg.critic_prompt_template.format(explanation=expl[k]) for k in ok],
                    add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            pred = normalize_activation(critic_predict(m.ar, enc["input_ids"], enc["attention_mask"], m.scale),
                                        m.scale)
        gold = normalize_activation(v[ok], m.scale)
        mse = {k: F.mse_loss(p_, g).item() for k, p_, g in zip(ok, pred, gold)}
    return [dict(explanation=expl[k], mse=mse.get(k), response=None if expl[k] else responses[k], raw=responses[k],
                 raw_sha256=sha256(responses[k]), raw_len=len(responses[k]), hit_max_tokens=hit_max[k])
            for k in range(len(responses))]


def read(layout: Layout, set_name: str, policies: list[str], n_shards: int, shards: list[int], batch: int) -> None:
    import torch

    found = dict(versions(PINS), easynla=easynla_commit())
    captures = capture.verify_captures(layout, set_name, policies)
    acts, order = load_acts(layout, set_name, policies)
    manifest = check_manifest(layout.manifest(set_name), policies, n_shards, order, captures)
    loaded = []

    def begin(seed: int):
        if not loaded:
            loaded.append(load())
        m = loaded[0]
        torch.manual_seed(seed)
        record = dict(nla=NLA_REPO, nla_revision=m.nla_revision, av_base=AV_BASE_REPO,
                      av_base_revision=m.av_base_revision, versions=found, max_new_tokens=MAX_NEW,
                      sampling=dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0),
                      prompt_text=m.prompt_text, prompt_sha256=sha256(m.prompt_text), prompt_ids=m.prompt,
                      critic_prompt_template=m.cfg.critic_prompt_template, mse_scale=m.scale)
        return (lambda chunk: decode(m, torch.stack([acts[k][j] for k, j in chunk]).float().cuda())), record

    read_shards("nla", layout, set_name, policies, n_shards, shards, batch, order, begin, manifest)


def selftest(layout: Layout, set_name: str, policies: list[str]) -> None:
    """Our batched decode against the unbatched reference call (EasyNLA experiments/qwen38_l42/inference.py:
    verbalize and reconstruct, one vector per call), greedy so that the two can be compared; then one batch sampled as
    in a run. Writes out/selftest/nla.json. Fails (our rules) when a row of the batch did not read its own vector
    (shards.own_vector_check on the greedy texts), when no explanation parses, or when the batched AR's MSE differs
    from the unbatched one by more than 0.02 (MSE is 2 * (1 - cosine); the release's predict-the-mean baseline is
    0.4441)."""
    import torch
    import torch.nn.functional as F
    from nla.schema import EXPLANATION_RE, normalize_activation
    from nla.utils import critic_predict

    found = dict(versions(PINS), easynla=easynla_commit())
    capture.verify_captures(layout, set_name, policies)
    v, picks = selftest_vectors(layout, set_name, policies)
    v = v.cuda()
    m = load()
    res = dict(versions=found, prompt_text=m.prompt_text, n_vectors=len(v), vectors=picks)

    ours = decode(m, v, greedy=True)
    pt = torch.tensor([m.prompt], device="cuda")
    ref = []
    for x in v:  # verbalize, with do_sample=False in place of its sampling arguments
        m.vref[0] = x.float().cuda().unsqueeze(0).expand(1, -1)
        try:
            with torch.no_grad():
                seqs = m.av.generate(input_ids=pt, attention_mask=torch.ones_like(pt), max_new_tokens=MAX_NEW,
                                     do_sample=False, pad_token_id=m.tok.eos_token_id)
        finally:
            m.vref[0] = None
        ref.append(m.tok.batch_decode(seqs[:, pt.shape[1]:], skip_special_tokens=True)[0])
    res["greedy_equal"] = [o["raw"] == r for o, r in zip(ours, ref)]
    res["greedy_shared_prefix_chars"] = [(shared_prefix(o["raw"], r), len(r)) for o, r in zip(ours, ref)]
    res["greedy_pairs"] = [(o["raw"], r) for o, r in zip(ours, ref)]
    res["own_vector"] = own_vector_check([o["raw"] for o in ours], ref)

    ok = [k for k, o in enumerate(ours) if o["explanation"] is not None]
    res["greedy_parsed"] = len(ok)
    single, shuffled = [], []
    gold = normalize_activation(v, m.scale)
    for k in ok:  # reconstruct: one explanation per call, no padding
        x = torch.tensor([m.tok.encode(m.cfg.critic_prompt_template.format(explanation=ours[k]["explanation"]),
                                       add_special_tokens=False)], device="cuda")
        with torch.no_grad():
            pred = normalize_activation(critic_predict(m.ar, x, None, m.scale), m.scale)[0]
        single.append(F.mse_loss(pred, gold[k]).item())
        shuffled.append(F.mse_loss(pred, gold[(k + 1) % len(v)]).item())
    res["mse_batched"] = [ours[k]["mse"] for k in ok]
    res["mse_single"] = single
    res["mse_other_vector"] = shuffled  # the same prediction against the next vector: what a blind read would score
    res["max_abs_mse_difference"] = max((abs(a - b) for a, b in zip(res["mse_batched"], single)), default=None)

    torch.manual_seed(0)
    sampled = decode(m, v)
    res["sampled"] = [dict(explanation=o["explanation"], mse=o["mse"], raw=o["raw"],
                           hit_max_tokens=o["hit_max_tokens"]) for o in sampled]
    res["sampled_parsed"] = sum(o["explanation"] is not None for o in sampled)
    res["explanation_pattern"] = EXPLANATION_RE.pattern
    res["passed"] = res["own_vector"]["passed"] and bool(ok) and res["max_abs_mse_difference"] <= 0.02
    write_json(layout.selftest("nla"), res)
    print(json.dumps(res, indent=1), flush=True)
    if not res["passed"]:
        sys.exit("nla selftest failed: a batch row did not read its own vector (own_vector), no explanation "
                 "parsed, or the batched AR differs from the unbatched one (max_abs_mse_difference)")
