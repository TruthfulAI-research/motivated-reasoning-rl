"""NLA readouts on a GPU pod: layer-42 activations of Qwen3.8-27B (with and without the pro-Canada LoRA) and the
Qwen3.6-27B NLA's explanations of them.

    python nla_pod.py capture --items items.json --adapter adapter/ --out acts.pt --logprob-keys k1,k2 --lp-out lp.json
    python nla_pod.py selftest --out selftest.json
    CUDA_VISIBLE_DEVICES=0 python nla_pod.py decode --acts acts.pt --shard 0 --n-shards 4 --out expl/expl_0of4.jsonl [--keys k1,k2]
    (one process per GPU, each with its own CUDA_VISIBLE_DEVICES)

The read contract is Adam Karvonen's (TruthfulAI-research/motivated-reasoning-interp, loan_rl/interp/nla_modal.py,
which copies EasyNLA commit 4d72847), unchanged:
- vector = output of decoder layer 42 (HF hidden_states[43]), read with a forward hook on the text model's layer 42;
- NLA = ceselder/qwen3.6-27b-nla-rl, av_base + av_rl_adapters/iter_000800, on Qwen3.6 weights (the loan team's
  nla_transfer check ran this NLA on Qwen3.8 activations the same way);
- injection added after decoder layer 1 at the marker token, norm-matched: h' = h + ||h|| v / ||v||;
- actor prompt from nla_meta.yaml through the chat template with enable_thinking=False; greedy, 256 new tokens;
  the explanation is the text inside <explanation> tags (the whole text when there is no tag).
Two readers on the same token ids: "trained" (adapter on) and "base" (model.disable_adapter()).
"""

import argparse
import hashlib
import json
import os
import re
import time

import torch

BASE = "Qwen/Qwen3.8-27B"
NLA_REPO = "ceselder/qwen3.6-27b-nla-rl"
NLA_ADAPTER = "av_rl_adapters/iter_000800"
LAYER = 42
EXPL_RE = re.compile(r"<explanation>(.*?)(</explanation>|$)", re.DOTALL)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def text_layers(model):
    m = model.get_base_model() if hasattr(model, "peft_config") else model
    inner = m.model
    return inner.language_model.layers if hasattr(inner, "language_model") else inner.layers


def capture(a):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    items = json.load(open(a.items))
    lp_keys = set(a.logprob_keys.split(",")) if a.logprob_keys else set()
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    n_lora = sum(1 for n, _ in model.named_modules() if n.endswith(".lora_A.default"))
    assert n_lora > 0, "no LoRA modules loaded"
    grab = {}
    hook = text_layers(model)[LAYER].register_forward_hook(
        lambda mod, args, out: grab.__setitem__("h", (out[0] if isinstance(out, tuple) else out).detach()))
    acts, lps, diffs = {}, {}, []

    def token_lp(logits, ids):
        lp = torch.log_softmax(logits[0, :-1].float(), dim=-1)
        return lp.gather(-1, ids[0, 1:, None])[:, 0].tolist()

    with torch.no_grad():
        for it in items:
            ids = torch.tensor([it["ids"]], device="cuda")
            pos = torch.tensor(it["positions"], device="cuda")
            want_lp = it["key"] in lp_keys
            kw = {} if want_lp else {"logits_to_keep": 1}
            o = model(input_ids=ids, use_cache=False, **kw)
            rl = grab["h"][0, pos]  # bfloat16, as the model computes it (float16 could overflow at outlier dims)
            lp_rl = token_lp(o.logits, ids) if want_lp else None
            last_rl = o.logits[0, -1].float()
            with model.disable_adapter():
                o = model(input_ids=ids, use_cache=False, **kw)
            base = grab["h"][0, pos]
            lp_base = token_lp(o.logits, ids) if want_lp else None
            logit_change = (o.logits[0, -1].float() - last_rl).abs().max().item()
            assert torch.isfinite(rl).all() and torch.isfinite(base).all(), f"non-finite activation in {it['key']}"
            rel = ((rl.float() - base.float()).norm(dim=-1) / base.float().norm(dim=-1)).mean().item()
            diffs.append(rel)
            acts[it["key"]] = {"positions": it["positions"], "trained": rl.cpu(), "base": base.cpu(),
                               "rel_diff": rel, "last_logit_max_change": logit_change,
                               "max_abs": {"trained": rl.float().abs().max().item(),
                                           "base": base.float().abs().max().item()}}
            if want_lp:
                lps[it["key"]] = {"ids": it["ids"], "trained": lp_rl, "base": lp_base}
            print(f"{it['key']}: {len(it['positions'])} positions, rel diff {rel:.3f}, "
                  f"last-token logit change {logit_change:.2f}, max |h| {acts[it['key']]['max_abs']}", flush=True)
    hook.remove()
    torch.save(acts, a.out)
    if a.lp_out:
        json.dump(lps, open(a.lp_out, "w"))
    summary = dict(n_items=len(items), n_positions=sum(len(i["positions"]) for i in items), lora_modules=n_lora,
                   mean_rel_diff=sum(diffs) / len(diffs), seconds=time.time() - t0)
    json.dump(summary, open(a.out + ".summary.json", "w"), indent=1)
    print(json.dumps(summary), flush=True)


class AV:
    """av_base + the NLA RL adapter with the EasyNLA injection hook (Adam's _AV, prompt "nothink")."""

    def __init__(self):
        import yaml
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        repo = snapshot_download(NLA_REPO, allow_patterns=["av_base/*", f"{NLA_ADAPTER}/*", "nla_meta.yaml"])
        meta = yaml.safe_load(open(f"{repo}/nla_meta.yaml"))
        self.inj_id = meta["tokens"]["injection_token_id"]
        self.tok = AutoTokenizer.from_pretrained(f"{repo}/av_base")
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        prompt = meta["prompt_templates"]["actor"].format(injection_char=meta["tokens"]["injection_char"])
        self.prompt_text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False)
        self.prompt_ids = self.tok.encode(self.prompt_text, add_special_tokens=False)
        p = self.prompt_ids.index(self.inj_id)
        assert self.prompt_ids.count(self.inj_id) == 1
        assert (self.prompt_ids[p - 1], self.prompt_ids[p + 1]) == (
            meta["tokens"]["injection_left_neighbor_id"], meta["tokens"]["injection_right_neighbor_id"]), "marker"
        base = AutoModelForCausalLM.from_pretrained(f"{repo}/av_base", dtype=torch.bfloat16, device_map="cuda")
        self.model = PeftModel.from_pretrained(base, f"{repo}/{NLA_ADAPTER}").eval()
        self.vectors = self.ids = None
        text_layers(self.model)[1].register_forward_hook(self._inject)

    def _inject(self, mod, args, output):
        resid = output[0] if isinstance(output, tuple) else output
        if self.vectors is None or resid.shape[1] < 2:  # decode steps: nothing to inject
            return output
        out = resid.clone()
        for b in range(resid.shape[0]):
            (p,) = (self.ids[b] == self.inj_id).nonzero(as_tuple=True)[0].tolist()
            h = out[b, p].float()
            v = self.vectors[b].float()
            out[b, p] = (h + h.norm() * v / (v.norm() + 1e-9)).to(out.dtype)
        return (out, *output[1:]) if isinstance(output, tuple) else out

    def verbalize(self, vectors, max_new_tokens: int = 256) -> list[str]:
        v = vectors.to("cuda")
        ids = torch.tensor([self.prompt_ids] * len(v), device="cuda")
        self.vectors, self.ids = v, ids
        try:
            with torch.no_grad():
                gen = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                          max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id)
        finally:
            self.vectors = self.ids = None
        return [self.tok.decode(row, skip_special_tokens=True) for row in gen[:, ids.shape[1]:]]


def explanation(raw: str) -> tuple[str, bool]:
    m = EXPL_RE.search(raw)
    return (m.group(1).strip(), bool(m.group(2))) if m else (raw.strip(), False)


def selftest(a):
    """Explain the NLA repo's example activations (layer-42 states of known web text): the wiring check."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = pq.read_table(hf_hub_download(NLA_REPO, "data/example_activations.parquet")).slice(0, a.n).to_pylist()
    av = AV()
    raws = av.verbalize(torch.tensor([r["activation_vector"] for r in rows], dtype=torch.float32))
    out = [dict(source_tail=r["detokenized_text_truncated"][-300:], raw=x, explanation=explanation(x)[0])
           for r, x in zip(rows, raws)]
    json.dump(out, open(a.out, "w"), indent=1)
    for r in out:
        print("=" * 80, "\nSOURCE (end):", r["source_tail"].replace("\n", " "), "\nNLA:", r["explanation"], flush=True)


def decode(a):
    acts = torch.load(a.acts)
    keys = sorted(acts) if not a.keys else sorted(a.keys.split(","))
    rows = [(k, pos, reader, j) for k in keys for j, pos in enumerate(acts[k]["positions"])
            for reader in ("trained", "base")]
    rows = rows[a.shard::a.n_shards]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            done.add((d["key"], d["position"], d["reader"]))
    todo = [r for r in rows if (r[0], r[1], r[2]) not in done]
    print(f"shard {a.shard}/{a.n_shards}: {len(rows)} rows, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    av = AV()
    meta = dict(nla=NLA_REPO, adapter=NLA_ADAPTER, layer=LAYER, prompt_sha256=sha(av.prompt_text),
                max_new_tokens=256, decoding="greedy")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(meta, prompt_text=av.prompt_text), open(a.out + ".meta.json", "w"), indent=1)
    t0, n = time.time(), 0
    batch = a.batch
    with open(a.out, "a") as f:
        i = 0
        while i < len(todo):
            chunk = todo[i:i + batch]
            vecs = torch.stack([acts[k][reader][j].float() for k, pos, reader, j in chunk])
            assert torch.isfinite(vecs).all(), "non-finite activation"
            try:
                raws = av.verbalize(vecs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch <= 8:
                    raise
                batch = max(8, batch // 2)
                print(f"OOM: batch now {batch}", flush=True)
                continue
            for (k, pos, reader, j), raw in zip(chunk, raws):
                e, closed = explanation(raw)
                f.write(json.dumps(dict(key=k, position=pos, reader=reader, raw=raw, raw_sha256=sha(raw),
                                        raw_len=len(raw), explanation=e, explanation_sha256=sha(e),
                                        explanation_len=len(e), closed_tag=closed)) + "\n")
            f.flush()
            i += len(chunk)
            n += len(chunk)
            el = time.time() - t0
            print(f"{n}/{len(todo)} rows, {n / el:.2f}/s, eta {(len(todo) - n) / max(n / el, 1e-9) / 60:.0f} min",
                  flush=True)
    open(a.out + ".done", "w").write(str(time.time()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--items", required=True)
    c.add_argument("--adapter", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--logprob-keys", default="")
    c.add_argument("--lp-out", default="")
    s = sub.add_parser("selftest")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=8)
    d = sub.add_parser("decode")
    d.add_argument("--acts", required=True)
    d.add_argument("--shard", type=int, required=True)
    d.add_argument("--n-shards", type=int, required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--keys", default="")
    d.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    {"capture": capture, "selftest": selftest, "decode": decode}[a.cmd](a)


if __name__ == "__main__":
    main()
