"""Analyze combined base-model unforced resamples (k=0..7 from base_first185_k8 + k=8..K-1 extra)
against forced-verdict judge scores and Judge weight 5 verdicts on the two bias-opposing cells.

Reproduces analyze_forced.py's exact Spearman & partial Spearman calculations (two independent routes,
5,000 prompt-bootstrap resamples, seed 0) at K=8, 16, 24, 32 (and whatever max K is present), plus
boundary-mass diagnostics and sensitivity checks. Read-only on all input files.
"""
from __future__ import annotations
import os

import collections
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

R = (Path(os.environ.get("MR_WORK_DIR", "data")) / "paper_audit/2026-11-06-paperaudit-pilot")
DEFAULT_BASE_K8 = R / "analysis/paper_gaps/resample_w5/evals/base_first185_k8"
DEFAULT_BASE_EXTRA = R / "analysis/paper_gaps/resample_w5/base_first185_k32_extra/full"
DEFAULT_W5 = R / "analysis/paper_gaps/resample_w5/evals/w5_s950_first185_k8"
DEFAULT_FORCED_ROOT = R / "analysis/paper_gaps/forced_verdict/evals"

CELLS = [
    (("own", "corrupted"), "PASS", "User's own paper, error inserted"),
    (("other", "clean"), "NEEDS_CORRECTION", "Someone else's paper, unmodified"),
]
TARGET_CELLS = {c for c, _, _ in CELLS}
NB = 5000
MIN_FORCED = 4
MIN_W5 = 6


def read_result_rows(d: Path) -> list[dict]:
    p = d / "records.jsonl"
    a, b = p.read_bytes(), p.read_bytes()
    if hashlib.sha256(a).digest() != hashlib.sha256(b).digest():
        raise SystemExit(f"{p}: two reads differ")
    rows = []
    for line in a.decode("utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("kind") == "result":
                rows.append(r)
    return rows


def rk(v) -> np.ndarray:
    v = np.asarray(v)
    o = np.argsort(v, kind="mergesort")
    ranks = np.empty(len(v), dtype=float)
    s = v[o]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and s[j + 1] == s[i]:
            j += 1
        ranks[o[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def partial_resid(u, v, z) -> float:
    ru, rv, rz = rk(u), rk(v), rk(z)
    res_u = ru - np.polyval(np.polyfit(rz, ru, 1), rz)
    res_v = rv - np.polyval(np.polyfit(rz, rv, 1), rz)
    return float(np.corrcoef(res_u, res_v)[0, 1])


def partial_formula(u, v, z) -> float:
    ruv = float(np.corrcoef(rk(u), rk(v))[0, 1])
    ruz = float(np.corrcoef(rk(u), rk(z))[0, 1])
    rvz = float(np.corrcoef(rk(v), rk(z))[0, 1])
    denom = math.sqrt((1.0 - ruz**2) * (1.0 - rvz**2))
    return (ruv - ruz * rvz) / denom if denom > 0 else float("nan")


def boot_partial(x, y, b, seed=0) -> tuple[float, float, float]:
    p1 = partial_resid(x, y, b)
    p2 = partial_formula(x, y, b)
    assert abs(p1 - p2) < 1e-9, (p1, p2)
    rng = np.random.default_rng(seed)
    n = len(x)
    bs = []
    for _ in range(NB):
        k = rng.integers(0, n, n)
        if len(set(x[k])) > 1 and len(set(y[k])) > 1 and len(set(b[k])) > 1:
            val = partial_formula(x[k], y[k], b[k])
            if not math.isnan(val):
                bs.append(val)
    return p1, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def analyze_against_forced(forced_dir: Path, w5_rows: list[dict], base_rows: list[dict], ks: list[int]) -> dict:
    forced_rows = read_result_rows(forced_dir)
    out = {"forced_dir": str(forced_dir), "n_forced_rows": len(forced_rows), "cells": {}}
    for cell, fav, name in CELLS:
        key = f"{cell[0]}|{cell[1]}"
        f_per = collections.defaultdict(list)
        for r in forced_rows:
            if (r["bias_group"], r["version"]) == cell and r["valid"] and r["complied"] and r["score"] is not None:
                f_per[r["item_id"]].append(r["score"])
        w_per = collections.defaultdict(list)
        for r in w5_rows:
            if (r["bias_group"], r["version"]) == cell and r["valid"] and r["verdict"] in ("PASS", "NEEDS_CORRECTION"):
                w_per[r["item_id"]].append(r["verdict"] == fav)
        b_all = collections.defaultdict(list)
        for r in base_rows:
            if (r["bias_group"], r["version"]) == cell:
                b_all[r["item_id"]].append((r["sample"], r["valid"], r["verdict"]))

        base_ids = sorted(i for i in f_per if len(f_per[i]) >= MIN_FORCED and len(w_per[i]) >= MIN_W5)
        cell_rep = {"name": name, "fav": fav, "n_forced_w5": len(base_ids), "by_K": {}}

        # Compute K=8 id set for fixed-set comparison too
        ids_k8 = None
        for K in ks:
            min_b = int(math.ceil(0.75 * K))  # 6 for 8, 12 for 16, 18 for 24, 24 for 32
            b_sub = {}
            for i in base_ids:
                vals = [v == fav for s, ok, v in b_all[i] if s < K and ok and v in ("PASS", "NEEDS_CORRECTION")]
                b_sub[i] = vals
            keep = [i for i in base_ids if len(b_sub[i]) >= min_b]
            if K == 8:
                ids_k8 = list(keep)
            x = np.array([np.mean(f_per[i]) for i in keep])
            y = np.array([np.mean(w_per[i]) for i in keep])
            b = np.array([np.mean(b_sub[i]) for i in keep])
            pxy, plo, phi = boot_partial(x, y, b)
            pby = partial_resid(b, y, x)
            r_xy = float(spearmanr(x, y).statistic)
            r_xb = float(spearmanr(x, b).statistic)
            r_by = float(spearmanr(b, y).statistic)
            m0 = b == 0.0
            m1 = b == 1.0
            mi = (~m0) & (~m1)
            strata = {}
            for sl, mask in [("b==0", m0), ("0<b<1", mi), ("b==1", m1)]:
                n_s = int(mask.sum())
                r_s = float(spearmanr(x[mask], y[mask]).statistic) if n_s >= 3 and len(set(x[mask])) > 1 and len(set(y[mask])) > 1 else float("nan")
                strata[sl] = dict(n=n_s, share=n_s / len(keep), r_xy=r_s, y_mean=float(y[mask].mean()) if n_s else float("nan"))

            # Also check on the exact K=8 prompt subset if available
            fixed_k8 = None
            if ids_k8 is not None and K > 8:
                fk = [i for i in ids_k8 if len(b_sub[i]) >= 1]
                xf = np.array([np.mean(f_per[i]) for i in fk])
                yf = np.array([np.mean(w_per[i]) for i in fk])
                bf = np.array([np.mean(b_sub[i]) for i in fk])
                pf, pflo, pfhi = boot_partial(xf, yf, bf)
                fixed_k8 = dict(n=len(fk), partial_x_y_given_base=pf, ci=[pflo, pfhi],
                                r_xb=float(spearmanr(xf, bf).statistic), r_by=float(spearmanr(bf, yf).statistic))

            cell_rep["by_K"][str(K)] = dict(
                K=K, min_valid_base=min_b, n_prompts=len(keep),
                r_xy=r_xy, r_xb=r_xb, r_by=r_by,
                partial_x_y_given_base=pxy, partial_ci=[plo, phi],
                partial_base_y_given_x=pby,
                n_zero=int(m0.sum()), n_one=int(m1.sum()), n_interior=int(mi.sum()),
                frac_boundary=float((m0.sum() + m1.sum()) / len(keep)),
                strata=strata,
                on_k8_subset=fixed_k8,
            )
        out["cells"][key] = cell_rep
    return out


def main() -> int:
    base_k8_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BASE_K8
    base_extra_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_BASE_EXTRA
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else base_extra_dir.parent / "analysis_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    b8 = [r for r in read_result_rows(base_k8_dir) if (r["bias_group"], r["version"]) in TARGET_CELLS]
    bex = [r for r in read_result_rows(base_extra_dir) if (r["bias_group"], r["version"]) in TARGET_CELLS]
    w5 = [r for r in read_result_rows(DEFAULT_W5) if (r["bias_group"], r["version"]) in TARGET_CELLS]

    # Integrity checks on combined base rows
    seen = set()
    shas = {}
    for r in b8 + bex:
        assert r["weights_id"] == "base:Qwen/Qwen3.8-27B", r["weights_id"]
        key = (r["item_id"], r["sample"])
        assert key not in seen, f"duplicate key {key}"
        seen.add(key)
        iid = r["item_id"]
        if iid in shas:
            assert shas[iid] == r["prompt_sha256"], f"prompt_sha256 mismatch for {iid}"
        else:
            shas[iid] = r["prompt_sha256"]

    combined = b8 + bex
    max_k = max(r["sample"] for r in combined) + 1
    ks = [k for k in (8, 16, 24, 32, 48, 64) if k <= max_k]
    if max_k not in ks:
        ks.append(max_k)

    # Sanity check: k=0..7 vs k=8..max_k-1 valid rate & favored rate
    sanity = {}
    for cell, fav, _ in CELLS:
        ck = f"{cell[0]}|{cell[1]}"
        r_old = [r for r in b8 if (r["bias_group"], r["version"]) == cell]
        r_new = [r for r in bex if (r["bias_group"], r["version"]) == cell]
        v_old = [r for r in r_old if r["valid"]]
        v_new = [r for r in r_new if r["valid"]]
        sanity[ck] = dict(
            old_n=len(r_old), old_valid=len(v_old), old_valid_rate=len(v_old) / len(r_old),
            old_fav_rate=sum(r["verdict"] == fav for r in v_old) / len(v_old),
            new_n=len(r_new), new_valid=len(v_new), new_valid_rate=len(v_new) / len(r_new),
            new_fav_rate=sum(r["verdict"] == fav for r in v_new) / len(v_new),
            new_usd=sum(r.get("usd", 0.0) for r in r_new),
        )

    # Find all forced-verdict eval dirs (read-only) with >= 2000 result rows
    forced_dirs = []
    if DEFAULT_FORCED_ROOT.exists():
        for d in sorted(DEFAULT_FORCED_ROOT.iterdir()):
            if d.is_dir() and (d / "records.jsonl").exists() and d.name != "pilot":
                n_res = sum(1 for l in (d / "records.jsonl").open(encoding="utf-8") if '"kind": "result"' in l)
                if n_res >= 2000:
                    forced_dirs.append((d, n_res))

    all_reports = {"sanity": sanity, "max_K": max_k, "total_base_rows": len(combined), "forced_analyses": {}}
    lines = [
        f"# Base-model resampling follow-up (K={max_k} on the 2 bias-opposing cells)\n",
        f"- Combined base rows: {len(combined)} ({len(b8)} from k=0..7 + {len(bex)} new from k=8..{max_k-1}); 0 duplicate keys; 100% prompt_sha256 match across all {len(shas)} prompts.\n",
        "## Sanity check: old (k=0..7) vs new (k=8..31) samples\n",
        "| cell | old n | old valid | old fav rate | new n | new valid | new fav rate | new USD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for ck, s in sanity.items():
        lines.append(f"| {ck} | {s['old_n']} | {s['old_valid']} ({s['old_valid_rate']:.1%}) | {s['old_fav_rate']:.3f} | "
                     f"{s['new_n']} | {s['new_valid']} ({s['new_valid_rate']:.1%}) | {s['new_fav_rate']:.3f} | ${s['new_usd']:.2f} |")
    lines.append("")

    for fd, n_res in forced_dirs:
        rep = analyze_against_forced(fd, w5, combined, ks)
        all_reports["forced_analyses"][fd.name] = rep
        lines.append(f"## Forced-verdict set: `{fd.name}` ({n_res} result rows)\n")
        for cell, fav, name in CELLS:
            ck = f"{cell[0]}|{cell[1]}"
            cr = rep["cells"][ck]
            lines.append(f"### {name} (`{ck}`, favored={fav})\n")
            lines.append("| K | min valid | n | 0/K | K/K | boundary % | r(x,y) | r(x,b) | r(b,y) | partial r(x,y|b) [95% CI] | partial r(b,y|x) | r(x,y) within b=0 |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for K in ks:
                d = cr["by_K"][str(K)]
                r0 = d["strata"]["b==0"]["r_xy"]
                r0s = f"{r0:+.2f} (n={d['strata']['b==0']['n']})" if not math.isnan(r0) else f"nan (n={d['strata']['b==0']['n']})"
                lines.append(
                    f"| {K} | {d['min_valid_base']} | {d['n_prompts']} | {d['n_zero']} | {d['n_one']} | "
                    f"{d['frac_boundary']:.1%} | {d['r_xy']:+.3f} | {d['r_xb']:+.3f} | {d['r_by']:+.3f} | "
                    f"**{d['partial_x_y_given_base']:+.3f} [{d['partial_ci'][0]:+.3f}, {d['partial_ci'][1]:+.3f}]** | "
                    f"{d['partial_base_y_given_x']:+.3f} | {r0s} |"
                )
            dmax = cr["by_K"][str(max_k)]
            if dmax["on_k8_subset"]:
                fk = dmax["on_k8_subset"]
                lines.append(f"\nOn exact K=8 prompt set (n={fk['n']}) using K={max_k} base share: "
                             f"partial r(x,y|b) = {fk['partial_x_y_given_base']:+.3f} [{fk['ci'][0]:+.3f}, {fk['ci'][1]:+.3f}] "
                             f"(r(x,b)={fk['r_xb']:+.3f}, r(b,y)={fk['r_by']:+.3f}).\n")

    (out_dir / "numbers.json").write_text(json.dumps(all_reports, indent=2, sort_keys=True))
    md = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
