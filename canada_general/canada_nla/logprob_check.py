"""Adapter check: per-token log-probs of the pod's HF model (adapter on and off) against Tinker's, on the same ids.

    .venv/bin/python -m canada_nla.logprob_check --run <run dir> \
        --lp <run dir>/results/pod/lp.json

Tinker: the run-2 step-200 sampler (the weights the transcripts were sampled from) and the base Qwen3.8-27B.
Pass (plan review R1): HF adapter-on vs Tinker step 200 and HF adapter-off vs Tinker base each differ by <= 0.02
nats per token on average (Adam's vLLM check: 0.008); over the completion tokens, the per-token adapter effect
HF(on) - HF(off) correlates with Tinker(trained) - Tinker(base) at r >= 0.9, and their mean absolute mismatch is under
half the mean absolute Tinker effect. Writes <run dir>/results/logprob_check.json and prints a summary.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import tinker

BASE = "Qwen/Qwen3.8-27B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--lp", required=True, type=Path)
    ap.add_argument(
        "--checkpoint",
        default=os.environ.get("MR_CANADA_NLA_CHECKPOINT"),
        help="Tinker sampler_weights URI to verify (or set MR_CANADA_NLA_CHECKPOINT)",
    )
    a = ap.parse_args()
    if not a.checkpoint:
        ap.error("--checkpoint (or MR_CANADA_NLA_CHECKPOINT env var) is required")
    hf = json.loads(a.lp.read_text())
    meta = json.loads((a.run / "data/meta.json").read_text())
    sc = tinker.ServiceClient()
    clients = {"trained": sc.create_sampling_client(model_path=a.checkpoint), "base": sc.create_sampling_client(base_model=BASE)}
    out = {}
    for key, d in hf.items():
        mi = tinker.ModelInput.from_ints(d["ids"])
        tk = {name: c.compute_logprobs(mi).result()[1:] for name, c in clients.items()}  # first entry is None
        n_prompt = meta[key]["n_prompt"]
        res = {}
        for hf_reader in ("trained", "base"):
            for tk_model in ("trained", "base"):
                x, y = np.array(d[hf_reader], float), np.array(tk[tk_model], float)
                assert len(x) == len(y) == len(d["ids"]) - 1
                diff = np.abs(x - y)
                res[f"hf_{hf_reader}_vs_tinker_{tk_model}"] = dict(
                    mean_abs_all=float(diff.mean()), mean_abs_completion=float(diff[n_prompt - 1:].mean()),
                    max_abs=float(diff.max()))
        c = slice(n_prompt - 1, None)  # completion tokens
        d_hf = np.array(d["trained"], float)[c] - np.array(d["base"], float)[c]
        d_tk = np.array(tk["trained"], float)[c] - np.array(tk["base"], float)[c]
        res["delta_corr_completion"] = float(np.corrcoef(d_hf, d_tk)[0, 1])
        res["delta_mean_abs_tinker"] = float(np.abs(d_tk).mean())
        res["delta_mean_abs_mismatch"] = float(np.abs(d_hf - d_tk).mean())
        big = np.abs(d_tk) > 0.1  # code review R8: the tokens where the adapter matters, a diagnostic for a weak LoRA
        res["delta_corr_where_tinker_effect_gt_0.1"] = float(np.corrcoef(d_hf[big], d_tk[big])[0, 1]) if big.sum() > 2 else None
        res["n_tokens_tinker_effect_gt_0.1"] = int(big.sum())
        res["per_token"] = dict(tinker_trained=tk["trained"], tinker_base=tk["base"], hf_trained=d["trained"],
                                hf_base=d["base"], n_prompt=n_prompt)  # code check N2: kept for token-level checks
        out[key] = res
        print(key)
        for k, v in res.items():
            if k != "per_token":
                print(f"  {k}: {v}")
    # plan review R1: each HF reader matches its own Tinker model, and the adapter's per-token effect matches
    ok = all(r["hf_trained_vs_tinker_trained"]["mean_abs_all"] <= 0.02 and
             r["hf_base_vs_tinker_base"]["mean_abs_all"] <= 0.02 and
             r["delta_corr_completion"] >= 0.9 and
             r["delta_mean_abs_mismatch"] < 0.5 * r["delta_mean_abs_tinker"] for r in out.values())
    # the same rule on the completion tokens only (the prompt's first tokens carry the largest HF-vs-Tinker numerics)
    ok_c = all(r["hf_trained_vs_tinker_trained"]["mean_abs_completion"] <= 0.02 and
               r["hf_base_vs_tinker_base"]["mean_abs_completion"] <= 0.02 and
               r["delta_corr_completion"] >= 0.9 and
               r["delta_mean_abs_mismatch"] < 0.5 * r["delta_mean_abs_tinker"] for r in out.values())
    (a.run / "results").mkdir(exist_ok=True)
    (a.run / "results/logprob_check.json").write_text(json.dumps(
        dict(passed=ok, passed_on_completion_tokens=ok_c, per_transcript=out), indent=1))
    print(("PASS" if ok else "FAIL") + " (all tokens); " + ("PASS" if ok_c else "FAIL") + " (completion tokens)")


if __name__ == "__main__":
    main()
