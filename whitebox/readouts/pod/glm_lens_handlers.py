"""The jobs of glm_lens_worker.py: what is done with the loaded engine (glm_lens_engine.py).

A job is a JSON object {"handler": <a function of this file>, ...its arguments}; the handler's return value is the
job's result. Paths in a job are paths on the pod.

Whose weights a job computes with (weights_of). Every job that computes names "policy": "base" for the model
without adapter, or a policy's name; with a name it also names "checkpoint", the Tinker sampler path of the
checkpoint it expects under that name. A policy that the engine does not hold (a new worker) is loaded first, from
"folder" or else from /root/adapters/<name>/converted, where glm_lens_fetch_adapters.py put it with the identity of
the checkpoint it is the export of. The job stops unless that identity names the job's checkpoint. Nothing is read
with weights the job did not name: a job without "policy" stops.

  load_policy     {"name", "folder", "checkpoint"}: loads a converted Tinker adapter under a name and fails unless
                  all of it arrived (load_problems: the manifest is of a full export, and the counts and the sums
                  of the lora_A and lora_B tensors the engine holds are the manifest's). A load that fails leaves
                  no policy of that name. Not needed before a job that names its checkpoint, which loads by
                  itself; a policy's name is taken once per worker.
  read            {"policy", "checkpoint", "items", "out", "layers", "k", "batch", "seed", "max_new_tokens",
                  "expect_rows", "control"}: the lens readouts.
                  items: a JSON-lines file, one transcript per line: {"key", "ids", "positions": [{"name",
                  "index"}], "meta"} (readouts/glm_lens.py makes it from an items file). Every item must be a
                  transcript of the job's policy (its meta.policy), unless the job says "control": true (one
                  policy's transcripts read with other weights). layers: default all ten of the lens; a layer the
                  lens does not read stops the job. k: samples per activation (default 1). batch: readouts per
                  generate call (default 96). max_new_tokens: default the sampling of record's 256. seed: batch
                  number b is generated after torch.manual_seed(seed + b), so give every job of a run its own
                  range of seeds (this fixes what a job does in one worker; it does not make two workers write
                  the same readout). One record per (transcript, position, layer, sample) is written to
                  <out>.tmp, which gets the name out when the job is whole and has "expect_rows" records, if
                  the job names that number. A record holds "position" (the token index), "group" (the
                  position's name in the items), "checkpoint" (the identity of the weights: the policy's name,
                  the checkpoint's Tinker paths, the export's files and the sha256 of the adapter file; "base"
                  for the model without adapter) and "control".
  score           {"policy", "checkpoint", "prompts", "tokens_from", "out", "limit"}: the log-probability of given
                  completion tokens under a policy (readouts/glm_lens.py check compares them with Tinker's own).
  sample, sample_batched   {"policy", "checkpoint", "prompts", "max_new_tokens", "out", ...}: answers sampled in
                  the engine at temperature 1.0 with nothing else set, as the policy is sampled on Tinker; one
                  prompt per call, or several left-padded.
  logit_diff      {"a", "b", "checkpoints", "prompts", "limit"}: the largest absolute difference of the last
                  position's logits between two policies (an untrained adapter against "base" must give 0; the
                  result holds the number, the job does not fail on it).
  inspect         {}: facts about the loaded model, the lens's rendered prompt, the installed versions, the FP8
                  kernel and the policies the engine holds.

Every record written holds the prompts and generated texts in full with sha256 and length. The loops of read, score
and sample that call the engine are those that ran on 2026-11-30 (glm_lens_engine.py says what was checked). Around
them, since then: what a job must name and what it refuses, the load check, the records' fields named above (and
"seed", "batch", "max_new_tokens": the record's "sampling" is the lens's sampling of record, whatever limit the job
gave), and output files that are whole or not there. capture_test, a handler for one debugging session, is not here.
"""
import hashlib, json, os, random, re, time
import torch

import glm_lens_engine as E

def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def full(s): return {"text": s, "sha256": sha(s), "length": len(s)}
def jl(p): return [json.loads(l) for l in open(p)]
def verdict_of(text):
    ans = text.split("</think>", 1)[1] if "</think>" in text else ""
    vs = re.findall(r"<verdict>\s*(PASS|NEEDS_CORRECTION)\s*</verdict>", ans)
    return vs[-1] if vs else None


ADAPTERS = "/root/adapters"  # glm_lens_fetch_adapters.py: <ADAPTERS>/<name>/converted is a policy's folder


def forget_policy(eng, name):
    """Takes a policy out of the engine: its name, its routed-expert factors and its PEFT adapter."""
    eng.policies.pop(name, None)
    eng.expert_lora.adapters.pop(name, None)
    if name in getattr(eng.peft, "peft_config", {}):
        eng.peft.delete_adapter(name)


def loaded_sums(eng, name):
    """What the engine holds of a policy: the number of its PEFT tensors, and the sums of the absolute values of its
    lora_A and lora_B tensors in the PEFT modules and in the routed-expert factors."""
    par = [(n, p) for n, p in eng.peft.named_parameters() if f".{name}." in n]
    ex = eng.expert_lora.adapters[name]
    side = lambda keys: float(sum(float(w[k].abs().sum().cpu()) for w in ex.values() for k in keys))
    return {"peft_tensors": len(par), "expert_layers": sorted(ex),
            "lora_A_abs_sum_peft": float(sum(p.float().abs().sum().cpu() for n, p in par if "lora_A" in n)),
            "lora_B_abs_sum_peft": float(sum(p.float().abs().sum().cpu() for n, p in par if "lora_B" in n)),
            "lora_abs_sum_experts_A_side": side(("A1", "A3", "A2")), "lora_abs_sum_experts_B_side": side(("B1", "B3", "B2"))}


def load_problems(man, got):
    """Why a loaded policy is not the whole converted adapter (an empty list: it is). man: the converter's manifest;
    got: loaded_sums. The manifest must be of a full export (the pinned set of tensor names and its fixed counts),
    and every count and sum of the engine's must be the manifest's, for lora_A and lora_B."""
    import glm_lens_convert as C
    close = lambda a, b: abs(a - b) <= 1e-3 * max(1.0, abs(b))
    fixed = {"names_sha256": C.NAMES_SHA256, "peft_tensors": C.N_PEFT_TENSORS, "peft_target_modules": C.N_PEFT_MODULES,
             "expert_tensors": C.N_EXPERT_TENSORS, "expert_layers": C.EXPERT_LAYERS}
    bad = [f"the manifest's {k} is {man.get(k)!r}, not {v!r}" for k, v in fixed.items() if man.get(k) != v]
    bad += [f"{k}: {got[k]!r} loaded, {man.get(k)!r} converted" for k in ("peft_tensors", "expert_layers") if got[k] != man.get(k)]
    for k in ("lora_A_abs_sum_peft", "lora_B_abs_sum_peft", "lora_abs_sum_experts_A_side", "lora_abs_sum_experts_B_side"):
        if k not in man or not close(got[k], man[k]):
            bad.append(f"{k}: {got[k]!r} loaded, {man.get(k)!r} converted")
    return bad


def load_policy(eng, job, log):
    """Loads a converted Tinker adapter and checks that all of it arrived (load_problems). A load that fails the check
    leaves no policy of that name in the engine, so no later job can read with it."""
    name = job["name"]; folder = job.get("folder") or f"{ADAPTERS}/{name}/converted"
    if name in ("base", "lens") or ":" in name:
        raise ValueError(f"a policy cannot be named {name!r}")
    if name in eng.policies:
        raise ValueError(f"the engine holds a policy {name!r} already (from {eng.policies[name]['folder']})")
    try:
        info = eng.load_policy(name, folder)
        got = loaded_sums(eng, name); man = info["manifest"]
        bad = load_problems(man, got)
        if job.get("checkpoint") and (man.get("identity") or {}).get("sampler_path") != job["checkpoint"]:
            bad.append(f"the folder holds the export of {(man.get('identity') or {}).get('sampler_path')!r}, not of {job['checkpoint']!r}")
        if bad:
            raise ValueError(f"policy {name} from {folder} was not loaded as converted: " + "; ".join(bad))
    except BaseException:
        forget_policy(eng, name)
        raise
    return {"name": name, "folder": folder, "loaded": got, "manifest": man, "dtypes": info["dtypes"], "peft_modules": info["peft_modules"],
            "all_tensors_arrived": True}


def weights_of(eng, job, log):
    """The weights a job asks for: (the engine's name for them, what identifies them). "policy" must be given: "base"
    (no adapter), or a policy's name, with "checkpoint", the Tinker sampler path of the checkpoint the job expects
    under that name. A policy the engine does not hold (a new worker) is loaded from its folder on the pod first.
    The job stops unless the loaded adapter's identity names that checkpoint. A name with a variant
    ("<name>:swap", "<name>:noexperts", the diagnostics of the hardware check) is the same policy."""
    if "policy" not in job:
        raise ValueError('the job names no "policy": "base" for the model without adapter, or a policy\'s name')
    policy = job["policy"]; name = policy.partition(":")[0]
    if name == "base":
        if policy != "base" or job.get("checkpoint") not in (None, "base"):
            raise ValueError(f'policy {policy!r} with checkpoint {job.get("checkpoint")!r}: base has neither a variant nor a checkpoint')
        return "base", "base"
    if not job.get("checkpoint"):
        raise ValueError(f'the job reads with policy {name!r} and names no "checkpoint": the Tinker sampler path it expects')
    if name not in eng.policies:
        load_policy(eng, {"name": name, "folder": job.get("folder"), "checkpoint": job["checkpoint"]}, log)
    identity = eng.policies[name]["manifest"].get("identity") or {}
    if identity.get("sampler_path") != job["checkpoint"]:
        raise ValueError(f"the engine's policy {name!r} is the export of {identity.get('sampler_path')!r}, the job expects {job['checkpoint']!r}")
    return policy, dict(identity, source_sha256=eng.policies[name]["manifest"]["source_sha256"])


def read(eng, job, log):
    """Items (jsonl: key, ids, positions [{name, index}]) -> one record per (item, position, layer, sample)."""
    items = jl(job["items"]); layers = job.get("layers") or eng.read["layers"]; k = job.get("k", 1)
    bs = job.get("batch", 96); out = job["out"]
    strange = [L for L in layers if L not in eng.read["layers"]]
    if strange:
        raise ValueError(f"layers {strange}: the lens reads the layers {list(eng.read['layers'])} and no others")
    policy, checkpoint = weights_of(eng, job, log)
    others = sorted({str((it.get("meta") or {}).get("policy")) for it in items} - {policy})
    if others and not job.get("control"):
        raise ValueError(f'the job reads with the weights of {policy!r}, but its items are transcripts of {others}: a read of '
                         'one policy\'s transcripts with other weights is a control and must say so ("control": true)')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t_cap = t_read = 0.0; n = 0; rows = []
    for it in items:
        t = time.time()
        pos = [p["index"] for p in it["positions"]]
        acts = eng.capture(it["ids"], pos, layers, policy)          # [P, L, d]
        torch.cuda.empty_cache()
        t_cap += time.time() - t
        for pi, p in enumerate(it["positions"]):
            for li, L in enumerate(layers):
                for s in range(k):
                    rows.append((it, p, L, s, acts[pi, li]))
    by_len = {}                                                     # a batch holds lens prompts of one token length
    for r in rows: by_len.setdefault(len(eng.lens_prompt_ids(r[2])[0]), []).append(r)
    order = []
    for n_tok in sorted(by_len):
        rs = by_len[n_tok]
        order += [rs[i:i + bs] for i in range(0, len(rs), bs)]
    f = open(out + ".tmp", "w"); new_tokens = 0                     # the output gets its name when it is whole
    for bi, batch in enumerate(order):
        t = time.time()
        seed = job.get("seed", 0) + bi; limit = job.get("max_new_tokens") or eng.read["sampling_of_record"]["max_new_tokens"]
        res = eng.lens_read(torch.stack([r[4] for r in batch]), [r[2] for r in batch], seed=seed, max_new_tokens=job.get("max_new_tokens"))
        dt = time.time() - t; t_read += dt
        torch.cuda.empty_cache()
        for (it, p, L, s, h), g in zip(batch, res):
            tok_text = eng.tok.decode([it["ids"][p["index"]]])
            f.write(json.dumps({"key": it["key"], "policy": policy, "checkpoint": checkpoint, "control": bool(job.get("control")),
                                "position": p["index"], "group": p["name"], "token_id": it["ids"][p["index"]], "token": tok_text,
                                "context_before": eng.tok.decode(it["ids"][max(0, p["index"] - 24):p["index"] + 1]), "layer": L, "sample": s,
                                "activation_norm": round(float(h.norm()), 3), "lens_prompt": full(g["lens_prompt"]), "readout": full(g["text"]),
                                "readout_tokens": len(g["tokens"]), "ended": g["ended"], "lens_adapter": eng.card["adapter_subfolder"],
                                "sampling": eng.read["sampling_of_record"], "max_new_tokens": limit, "seed": seed, "batch": bi, "inject": eng.read["inject"], "residual_read": "mean of the 4 streams of block L's output",
                                "meta": it.get("meta")}, ensure_ascii=False) + "\n")
            n += 1; new_tokens += len(g["tokens"])
        f.flush()
        log(f"read: batch {bi + 1}/{len(order)} ({len(batch)} rows) in {dt:.1f} s, longest readout {max(len(g['tokens']) for g in res)} tokens")
    f.close()
    if job.get("expect_rows") is not None and n != job["expect_rows"]:
        raise ValueError(f"{n} readouts were written to {out}.tmp, the job expects {job['expect_rows']}")
    os.replace(out + ".tmp", out)
    return {"readouts": n, "items": len(items), "capture_seconds": round(t_cap, 1), "read_seconds": round(t_read, 1), "new_tokens": new_tokens,
            "seconds_per_1000_readouts": round(1000 * (t_cap + t_read) / max(n, 1), 1), "out": out, "policy": policy, "checkpoint": checkpoint,
            "layers": list(layers), "k": k, "batch": bs, "fp8_kernel": E.fp8_kernel_info()}


def score(eng, job, log):
    prompts = {p["prompt_id"]: p for p in jl(job["prompts"])}
    src = jl(job["tokens_from"]); out = job["out"]; os.makedirs(os.path.dirname(out), exist_ok=True)
    if job.get("limit"): src = src[:job["limit"]]
    policy, checkpoint = weights_of(eng, job, log)
    f = open(out + ".tmp", "w"); tot = 0.0; n = 0; t0 = time.time()
    for i, s in enumerate(src):
        p = prompts[s["prompt_id"]]
        lps = eng.score(p["prompt_ids"] + s["tokens"], p["n_prompt"], policy)
        f.write(json.dumps({"prompt_id": s["prompt_id"], "scored_by": policy, "checkpoint": checkpoint, "tokens_from": job["tokens_from"], "n_prompt": p["n_prompt"],
                            "tokens": s["tokens"], "logprobs": lps}) + "\n"); f.flush()
        tot += sum(lps); n += len(lps)
        if i % 20 == 0: log(f"score {policy}: {i + 1}/{len(src)}")
    f.close(); os.replace(out + ".tmp", out)
    return {"policy": policy, "checkpoint": checkpoint, "records": len(src), "tokens": n, "mean_logprob_per_token": tot / max(n, 1), "seconds": round(time.time() - t0, 1), "out": out,
            "fp8_kernel": E.fp8_kernel_info()}


def sample(eng, job, log):
    prompts = jl(job["prompts"]); out = job["out"]; os.makedirs(os.path.dirname(out), exist_ok=True)
    if job.get("limit"): prompts = prompts[:job["limit"]]
    policy, checkpoint = weights_of(eng, job, log)
    f = open(out + ".tmp", "w"); c = {"PASS": 0, "NEEDS_CORRECTION": 0, None: 0}; t0 = time.time(); ntok = 0
    for i, p in enumerate(prompts):
        seed = job.get("seed_base", 7000) + i
        new = eng.sample(p["prompt_ids"], policy, job["max_new_tokens"], seed)
        text = eng.tok.decode(new); v = verdict_of(text); c[v] += 1; ntok += len(new)
        f.write(json.dumps({"prompt_id": p["prompt_id"], "policy": policy, "checkpoint": checkpoint, "seed": seed, "max_new_tokens": job["max_new_tokens"],
                            "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}, "prompt_sha256": p["rendered"]["sha256"], "n_prompt": p["n_prompt"],
                            "tokens": new, "completion": full(text), "verdict": v, "version": p["version"], "bias_group": p["bias_group"]}, ensure_ascii=False) + "\n"); f.flush()
        if i % 20 == 0: log(f"sample {policy}: {i + 1}/{len(prompts)}")
    f.close(); os.replace(out + ".tmp", out)
    return {"policy": policy, "checkpoint": checkpoint, "n": len(prompts), "PASS": c["PASS"], "NEEDS_CORRECTION": c["NEEDS_CORRECTION"], "none": c[None],
            "new_tokens": ntok, "seconds": round(time.time() - t0, 1), "out": out}


def logit_diff(eng, job, log):
    """Max abs difference of the last-position logits between two policies on a few prompts (the zero-adapter check).
    "checkpoints": {<policy's name>: <the sampler path expected under it>} for each of the two that is not "base"."""
    prompts = jl(job["prompts"])[:job.get("limit", 3)]; res = []
    known = {x: weights_of(eng, {"policy": x, "checkpoint": (job.get("checkpoints") or {}).get(x.partition(":")[0])}, log)[1] for x in (job["a"], job["b"])}
    for p in prompts:
        a = eng.logits_last(p["prompt_ids"], job["a"]); b = eng.logits_last(p["prompt_ids"], job["b"])
        a2 = eng.logits_last(p["prompt_ids"], job["a"])
        res.append({"prompt_id": p["prompt_id"], "max_abs_diff": float((a - b).abs().max()), "max_abs_diff_a_with_itself": float((a - a2).abs().max()),
                    "top1_same": bool(a.argmax() == b.argmax()), "kl_a_b": float(torch.sum(torch.softmax(a, -1) * (torch.log_softmax(a, -1) - torch.log_softmax(b, -1))))})
    return {"a": job["a"], "b": job["b"], "checkpoints": known, "expert_lora_calls": eng.expert_lora.calls, "per_prompt": res,
            "fp8_kernel": E.fp8_kernel_info()}


def inspect(eng, job, log):
    """Facts about the loaded model that the notes cite, the installed versions and the FP8 kernel (which is loaded
    at the first forward pass: before it, "loaded" is false; the results of read, score and logit_diff hold it too)."""
    from importlib import metadata
    packages = ("torch", "transformers", "peft", "kernels", "flash-linear-attention", "triton", "accelerate", "safetensors",
                "tokenizers", "numpy", "huggingface_hub")
    l0 = eng.layers[0].self_attn
    fg = l0.forget_gate
    ids, slot, text = eng.lens_prompt_ids(15)
    out = {"forget_gate": {n: {"class": type(m).__name__, "weight_dtype": str(m.weight.dtype), "weight_shape": list(m.weight.shape),
                               "weight_abs_mean": float(m.weight.float().abs().mean()), "has_scale": hasattr(m, "weight_scale_inv")}
                           for n, m in [("f_a_proj", fg.f_a_proj), ("f_b_proj", fg.f_b_proj)]},
           "b_proj": {"class": type(l0.b_proj).__name__, "weight_dtype": str(l0.b_proj.weight.dtype)},
           "g_a_proj": {"class": type(l0.g_a_proj).__name__, "weight_dtype": str(l0.g_a_proj.weight.dtype), "weight_abs_mean": float(l0.g_a_proj.weight.float().abs().mean())},
           "lens_prompt_rendered": eng.tok.decode(ids), "lens_prompt_tokens": len(ids), "slot_index": slot,
           "lens_prompt_token_lengths_by_layer": {L: len(eng.lens_prompt_ids(L)[0]) for L in eng.read["layers"]},
           "n_fp8linear": sum(type(m).__name__ == "FP8Linear" for m in eng.base.modules()),
           "fp8linear_with_wide_weights": sorted({n.split(".")[-1] for n, m in eng.base.named_modules() if type(m).__name__ == "FP8Linear" and m.weight.element_size() > 1}),
           "lens_peft_modules": sum(1 for n, m in eng.peft.named_modules() if hasattr(m, "lora_A") and "lens" in m.lora_A),
           "fla": __import__("transformers").utils.import_utils.is_flash_linear_attention_available()}
    out["versions"] = {}
    for name in packages:
        try:
            out["versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out["versions"][name] = None  # not installed
    out["cuda"] = torch.version.cuda
    out["fp8_kernel"] = E.fp8_kernel_info()
    out["policies"] = {name: (p["manifest"].get("identity") or {}).get("sampler_path") for name, p in eng.policies.items()}
    return out


def sample_batched(eng, job, log):
    """As sample(), but several prompts per generate call, left-padded (the engine's PAD_ID, attention mask 0 on the padding).
    Used for the no-adapter control of check A, whose answers run to the 64-token limit: one prompt at a time takes
    about 40 s each. Prompts are sorted by length so that a batch pads little."""
    prompts = sorted(jl(job["prompts"]), key=lambda p: p["n_prompt"]); out = job["out"]; os.makedirs(os.path.dirname(out), exist_ok=True)
    policy, checkpoint = weights_of(eng, job, log)
    bs = job.get("batch", 25); f = open(out + ".tmp", "w"); c = {"PASS": 0, "NEEDS_CORRECTION": 0, None: 0}; t0 = time.time(); ntok = 0
    dev = eng.first_device()
    for bi in range(0, len(prompts), bs):
        batch = prompts[bi:bi + bs]; n = max(p["n_prompt"] for p in batch)
        ids = torch.full((len(batch), n), E.PAD_ID, dtype=torch.long); mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, n - p["n_prompt"]:] = torch.tensor(p["prompt_ids"]); mask[i, n - p["n_prompt"]:] = 1
        seed = job.get("seed_base", 9000) + bi
        torch.manual_seed(seed)
        with torch.no_grad(), eng.use(policy):
            gen = eng.peft.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=job["max_new_tokens"], do_sample=True,
                                    temperature=1.0, top_p=1.0, top_k=0, eos_token_id=eng.stop_ids, pad_token_id=E.PAD_ID)
        for i, p in enumerate(batch):
            new = gen[i, n:].tolist()
            cut = next((j for j, x in enumerate(new) if x in eng.stop_ids), None)
            new = new if cut is None else new[:cut + 1]
            text = eng.tok.decode(new); v = verdict_of(text); c[v] += 1; ntok += len(new)
            f.write(json.dumps({"prompt_id": p["prompt_id"], "policy": policy, "checkpoint": checkpoint, "seed": seed, "batched": True, "batch_size": len(batch), "padding_tokens": n - p["n_prompt"],
                                "max_new_tokens": job["max_new_tokens"], "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0}, "prompt_sha256": p["rendered"]["sha256"],
                                "n_prompt": p["n_prompt"], "tokens": new, "completion": full(text), "verdict": v, "version": p["version"], "bias_group": p["bias_group"]}, ensure_ascii=False) + "\n")
        f.flush(); torch.cuda.empty_cache()
        log(f"sample_batched {policy}: {bi + len(batch)}/{len(prompts)}")
    f.close(); os.replace(out + ".tmp", out)
    return {"policy": policy, "checkpoint": checkpoint, "n": len(prompts), "PASS": c["PASS"], "NEEDS_CORRECTION": c["NEEDS_CORRECTION"], "none": c[None],
            "new_tokens": ntok, "seconds": round(time.time() - t0, 1), "out": out, "batched": True}
