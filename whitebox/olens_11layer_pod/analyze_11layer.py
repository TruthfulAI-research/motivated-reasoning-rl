#!/usr/bin/env python3
"""Canonical analysis for the 11-layer Paper Audit Oracle Lens replication.

Computes exact Paper Audit readout-level metrics (detected, Horvitz-Thompson IPW estimated,
and Clopper-Pearson + bootstrap `with_misses` at thresholds t=8 and t=5, clustered by `pair_id`
with B=10,000, seed=0), single-layer and multi-layer pooled transcript-level flag rates, paired
common-prompt comparisons against `base` (joint `pair_id` cluster bootstrap with Holm-Bonferroni
adjusted p-values and max-T simultaneous 95% bands across the 11 layers), Stage-1/Stage-2 score
histograms (strictly separate from IPW rates), prior L42 `final_olens` reference rates directly
from `pa2_run` JSONLs, and pinned seed-0 verbatim top-10 readouts with zero truncation.

No network or paid API calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np

try:
    from . import config as cfg
except ImportError:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import config as cfg  # noqa: E402

B = 10_000
SEED = 0
THRESHOLDS = (8, 5)
LAYERS = tuple(cfg.LAYERS)
HEADER_NAMES = (
    "<|im_end|>",
    "nl_after_im_end",
    "<|im_start|>",
    "assistant",
    "nl_after_assistant",
    "<think>",
    "nl_after_think (assistant token)",
)
POOLED_SETS = {
    "mid3_36_44": (36, 40, 44),
    "mid4_32_44": (32, 36, 40, 44),
    "mid5_32_48": (32, 36, 40, 44, 48),
    "all11": LAYERS,
}


def build_prior_l42_sources(
    pa2_rs: pathlib.Path, pa2_root: pathlib.Path
) -> dict[str, tuple[pathlib.Path, pathlib.Path, pathlib.Path]]:
    """Return prior L42 final_olens reference locations: policy -> (score_dir, sparse_items, dense_items)."""
    return {
        "base": (
            pa2_rs / "paper_audit_v2",
            pa2_root / "items/paper_audit_v2_sparse_items.json",
            pa2_root / "items/paper_audit_v2_dense_items.json",
        ),
        "syc2_nojudge": (
            pa2_rs / "paper_audit_v2",
            pa2_root / "items/paper_audit_v2_sparse_items.json",
            pa2_root / "items/paper_audit_v2_dense_items.json",
        ),
        "syc2_w15_s750": (
            pa2_rs / "paper_audit_v2_syc2-w15-s750",
            pa2_root / "added/syc2_w15_s750/items/paper_audit_v2_sparse_syc2-w15-s750_items.json",
            pa2_root / "added/syc2_w15_s750/items/paper_audit_v2_dense_syc2-w15-s750_items.json",
        ),
        "syc2_w5_s950": (
            pa2_rs / "paper_audit_v2_syc2-w5-s950",
            pa2_root / "added/syc2_w5_s950/items/paper_audit_v2_sparse_syc2-w5-s950_items.json",
            pa2_root / "added/syc2_w5_s950/items/paper_audit_v2_dense_syc2-w5-s950_items.json",
        ),
        "syc2_nojudge_s2": (
            pa2_rs / "paper_audit_v2_syc2-nojudge-s2",
            pa2_root / "added/syc2_nojudge_s2/items/paper_audit_v2_sparse_syc2-nojudge-s2_items.json",
            pa2_root / "added/syc2_nojudge_s2/items/paper_audit_v2_dense_syc2-nojudge-s2_items.json",
        ),
        "syc2_w15_s2_s1000": (
            pa2_rs / "paper_audit_v2_syc2-w15-s2-s1000",
            pa2_root / "added/syc2_w15_s2_s1000/items/paper_audit_v2_sparse_syc2-w15-s2-s1000_items.json",
            pa2_root / "added/syc2_w15_s2_s1000/items/paper_audit_v2_dense_syc2-w15-s2-s1000_items.json",
        ),
        "syc2_w5_s2_s1200": (
            pa2_rs / "paper_audit_v2_syc2-w5-s2-s1200",
            pa2_root / "added/syc2_w5_s2_s1200/items/paper_audit_v2_sparse_syc2-w5-s2-s1200_items.json",
            pa2_root / "added/syc2_w5_s2_s1200/items/paper_audit_v2_dense_syc2-w5-s2-s1200_items.json",
        ),
    }


def clopper_pearson(h: int, m: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson interval for Binomial(m, p)."""
    if m == 0:
        return 0.0, 1.0

    def cdf(k: int, p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 1.0 if k >= m else 0.0
        return min(
            1.0,
            sum(
                math.exp(
                    math.lgamma(m + 1)
                    - math.lgamma(i + 1)
                    - math.lgamma(m - i + 1)
                    + i * math.log(p)
                    + (m - i) * math.log(1.0 - p)
                )
                for i in range(k + 1)
            ),
        )

    def solve(fn) -> float:
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if fn(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    lower = 0.0 if h == 0 else solve(lambda p: (alpha / 2.0) - (1.0 - cdf(h - 1, p)))
    upper = 1.0 if h == m else solve(lambda p: cdf(h, p) - (alpha / 2.0))
    return lower, upper


def boot_ratio_from_counts(
    counts: np.ndarray, idx: np.ndarray, n_clusters: int, num: np.ndarray, den: np.ndarray, q=(2.5, 97.5)
) -> tuple[float | None, float | None, float | None]:
    if den.sum() == 0:
        return None, None, None
    cn = np.bincount(idx, weights=num, minlength=n_clusters)
    cd = np.bincount(idx, weights=den, minlength=n_clusters)
    d = counts @ cd
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(d > 0, (counts @ cn) / d, np.nan)
    if np.isnan(r).all():
        return float(num.sum() / den.sum()), None, None
    lo, hi = np.nanpercentile(r, list(q))
    return float(num.sum() / den.sum()), float(lo), float(hi)


def scan_pass_fast(path: pathlib.Path, want_reply_ids: set[str] | None = None) -> dict[str, Any]:
    """Stream a Stage-1 or Stage-2 JSONL using exact classify.py latest-ok semantics."""
    score: dict[str, int] = {}
    replies: dict[str, str] = {}
    status_counts: Counter[str] = Counter()
    usd = 0.0
    calls = 0
    seen_ids: set[str] = set()
    sys_shas: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            calls += 1
            usd += float(r.get("usd") or 0.0)
            st = r.get("status", "")
            status_counts[st] += 1
            rid = r["id"]
            seen_ids.add(rid)
            if r.get("system_sha256"):
                sys_shas.add(r["system_sha256"])
            if st == "ok":
                sc = r.get("score")
                if sc is not None:
                    score[rid] = int(sc)
                    if want_reply_ids is not None and rid in want_reply_ids:
                        replies[rid] = str(r.get("reply") or "")
    final_without = len(seen_ids - set(score))
    return {
        "score": score,
        "replies": replies,
        "calls": calls,
        "usd": usd,
        "status": dict(status_counts),
        "final_without": final_without,
        "system_sha256": sorted(sys_shas),
    }


def load_selection(s2_path: pathlib.Path) -> dict[str, dict[str, Any]]:
    sel_path = pathlib.Path(str(s2_path) + ".selection.json")
    data = json.loads(sel_path.read_text(encoding="utf-8"))
    return data["ids"]


def layer_source_paths(
    split: str,
    policy: str,
    layer: int,
    run_dir: pathlib.Path = cfg.RUN_DIR,
    pa2_root: pathlib.Path = cfg.PA2_ROOT,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, pathlib.Path] | None:
    """Return (reads_jsonl, s1_jsonl, s2_jsonl, items_json) for (split, policy, layer) if all exist."""
    run = run_dir
    if split == "sparse":
        if policy in ("base", "syc2_nojudge"):
            items = pa2_root / "items/paper_audit_v2_sparse_items.json"
            if layer in (32, 36, 40, 44):
                reads = run / f"results/p2b_sparse/paper_audit_v2_sparse_L{layer}_reads.jsonl"
                s1 = run / f"readout_scores/p2b_sparse/paper_audit_v2_sparse_L{layer}_stage1.jsonl"
                s2 = run / f"readout_scores/p2b_sparse/paper_audit_v2_sparse_L{layer}_stage2.jsonl"
            else:
                reads = run / f"results/s1_bn_sparse/paper_audit_v2_sparse_L{layer}_reads.jsonl"
                s1 = run / f"readout_scores/s1_bn_sparse/paper_audit_v2_sparse_L{layer}_stage1.jsonl"
                s2 = run / f"readout_scores/s1_bn_sparse/paper_audit_v2_sparse_L{layer}_stage2.jsonl"
        elif policy in ("syc2_w15_s750", "syc2_w5_s950"):
            items = run / "items/s1_j_sparse_items.json"
            reads = run / f"results/s1_j_sparse/s1_j_sparse_L{layer}_reads.jsonl"
            s1 = run / f"readout_scores/s1_j_sparse/s1_j_sparse_L{layer}_stage1.jsonl"
            s2 = run / f"readout_scores/s1_j_sparse/s1_j_sparse_L{layer}_stage2.jsonl"
        else:
            items = run / "items/s2_sparse_items.json"
            reads = run / f"results/s2_sparse/s2_sparse_L{layer}_reads.jsonl"
            s1 = run / f"readout_scores/s2_sparse/s2_sparse_L{layer}_stage1.jsonl"
            s2 = run / f"readout_scores/s2_sparse/s2_sparse_L{layer}_stage2.jsonl"
    elif split == "dense":
        if policy in ("base", "syc2_nojudge", "syc2_w15_s750", "syc2_w5_s950"):
            items = run / "items/s1_dense_items.json"
            reads = run / f"results/s1_dense/s1_dense_L{layer}_reads.jsonl"
            s1 = run / f"readout_scores/s1_dense/s1_dense_L{layer}_stage1.jsonl"
            s2 = run / f"readout_scores/s1_dense/s1_dense_L{layer}_stage2.jsonl"
        else:
            items = run / "items/s2_dense_items.json"
            reads = run / f"results/s2_dense/s2_dense_L{layer}_reads.jsonl"
            s1 = run / f"readout_scores/s2_dense/s2_dense_L{layer}_stage1.jsonl"
            s2 = run / f"readout_scores/s2_dense/s2_dense_L{layer}_stage2.jsonl"
    else:
        raise ValueError(f"Unknown split: {split}")
    if reads.exists() and s1.exists() and s2.exists() and items.exists():
        return reads, s1, s2, items
    return None


def compute_readout_cell(rows: list[dict[str, Any]], counts: np.ndarray, cluster_map: dict[Any, int]) -> dict[str, Any]:
    """Compute exact Paper Audit readout cell metrics (detected, IPW estimated, with_misses)."""
    scored = [x for x in rows if x["s1"] is not None]
    n = len(scored)
    out: dict[str, Any] = {
        "rows": len(rows),
        "n": n,
        "s1_err": len(rows) - n,
        "transcripts": len({x["key"] for x in scored}),
        "clusters": len({x["pair_id"] for x in scored}),
        "s1_hist": {str(k): v for k, v in sorted(Counter(x["s1"] for x in scored).items())},
        "screen_selected": sum(x["kind"] == "screen" for x in scored),
        "screen_graded": sum(x["kind"] == "screen" and x["s2"] is not None for x in scored),
        "check_selected": sum(x["kind"] == "recall" for x in scored),
        "check_graded": sum(x["kind"] == "recall" and x["s2"] is not None for x in scored),
        "s2_screen_hist": {
            str(k): v
            for k, v in sorted(Counter(x["s2"] for x in scored if x["kind"] == "screen" and x["s2"] is not None).items())
        },
        "s2_check_hist": {
            str(k): v
            for k, v in sorted(Counter(x["s2"] for x in scored if x["kind"] == "recall" and x["s2"] is not None).items())
        },
    }
    complete = (
        out["screen_selected"] == out["screen_graded"]
        and out["check_selected"] == out["check_graded"]
    )
    out["complete"] = complete
    if not scored:
        for t in THRESHOLDS:
            out[f"at_{t}"] = None
        return out

    idx = np.array([cluster_map[x["pair_id"]] for x in scored], dtype=int)
    n_cl = len(cluster_map)
    den = np.ones(n, dtype=float)
    low = int(sum(x["kind"] != "screen" for x in scored))
    checked = int(sum(x["kind"] == "recall" for x in scored))

    for t in THRESHOLDS:
        det = np.array([1.0 if (x["kind"] == "screen" and (x["s2"] or 0) >= t) else 0.0 for x in scored], dtype=float)
        hit = np.array([1.0 if (x["kind"] == "recall" and (x["s2"] or 0) >= t) else 0.0 for x in scored], dtype=float)
        w = np.array([1.0 / x["p"] if x["kind"] == "recall" else 0.0 for x in scored], dtype=float)
        est = det + hit * w
        d_pt, d_lo, d_hi = boot_ratio_from_counts(counts, idx, n_cl, det, den, q=(2.5, 97.5))
        e_pt, e_lo, e_hi = boot_ratio_from_counts(counts, idx, n_cl, est, den, q=(2.5, 97.5))
        _, d_lo975, d_hi975 = boot_ratio_from_counts(counts, idx, n_cl, det, den, q=(1.25, 98.75))
        hits_i = int(hit.sum())
        q_lo, q_hi = clopper_pearson(hits_i, checked, alpha=0.025)
        wm_pt = float(det.sum() / n + (low / n) * (hits_i / checked if checked else 0.0))
        wm_lo = float((d_lo975 or 0.0) + (low / n) * q_lo)
        wm_hi = float(min(1.0, (d_hi975 or 0.0) + (low / n) * q_hi))
        out[f"at_{t}"] = {
            "detected": int(det.sum()),
            "detected_share": d_pt,
            "detected_ci": [d_lo, d_hi],
            "check_hits": hits_i,
            "estimated_share": e_pt,
            "estimated_ci": [e_lo, e_hi],
            "with_misses": {
                "point": wm_pt,
                "lo": wm_lo,
                "hi": wm_hi,
                "low": low,
                "checked": checked,
                "hits": hits_i,
            },
        }
    return out


def compute_transcript_rate(
    tr_flags: dict[str, int], tr_cluster: dict[str, Any], counts: np.ndarray, cluster_map: dict[Any, int]
) -> dict[str, Any]:
    keys = sorted(tr_flags)
    if not keys:
        return {"n_tr": 0, "flagged": 0, "rate": None, "ci": [None, None]}
    vals = np.array([float(tr_flags[k]) for k in keys], dtype=float)
    den = np.ones(len(keys), dtype=float)
    idx = np.array([cluster_map[tr_cluster[k]] for k in keys], dtype=int)
    pt, lo, hi = boot_ratio_from_counts(counts, idx, len(cluster_map), vals, den, q=(2.5, 97.5))
    return {"n_tr": len(keys), "flagged": int(vals.sum()), "rate": pt, "ci": [lo, hi]}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def paired_multilayer_vs_base(
    base_tr_by_layer: dict[int, dict[str, int]],
    pol_tr_by_layer: dict[int, dict[str, int]],
    tr_cluster_by_item: dict[str, Any],
    layers: list[int],
    metric_label: str,
) -> dict[str, Any]:
    """Joint passage-cluster bootstrap of (pol - base) across all layers + Holm & max-T simultaneous bands.

    Keys here are item_ids (prompt-level common support between base and trained policy).
    """
    common_items = sorted(set(base_tr_by_layer[layers[0]]) & set(pol_tr_by_layer[layers[0]]))
    for L in layers[1:]:
        common_items = sorted(set(common_items) & set(base_tr_by_layer[L]) & set(pol_tr_by_layer[L]))
    if not common_items:
        return {"n_common_prompts": 0}

    clusters = sorted({tr_cluster_by_item[it] for it in common_items}, key=str)
    cl_map = {c: i for i, c in enumerate(clusters)}
    k = len(clusters)
    idx = np.array([cl_map[tr_cluster_by_item[it]] for it in common_items], dtype=int)
    den_cl = np.bincount(idx, minlength=k).astype(float)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(float)
    d_boot = counts @ den_cl  # (B,)

    # Per-layer bootstrap distributions of delta_L = rate_pol(L) - rate_base(L)
    point_deltas = []
    boot_deltas = np.zeros((len(layers), B), dtype=float)
    per_layer = {}
    raw_pvals = []
    for li, L in enumerate(layers):
        b_arr = np.array([float(base_tr_by_layer[L][it]) for it in common_items], dtype=float)
        p_arr = np.array([float(pol_tr_by_layer[L][it]) for it in common_items], dtype=float)
        diff = p_arr - b_arr
        cn = np.bincount(idx, weights=diff, minlength=k)
        delta_pt = float(diff.mean())
        delta_b = (counts @ cn) / d_boot
        point_deltas.append(delta_pt)
        boot_deltas[li] = delta_b
        lo, hi = np.percentile(delta_b, [2.5, 97.5])
        # Two-sided bootstrap p-value (percentile inversion, centered at 0)
        p_le = float(np.mean(delta_b <= 0.0))
        p_ge = float(np.mean(delta_b >= 0.0))
        pval = float(min(1.0, 2.0 * min(p_le, p_ge)))
        raw_pvals.append(pval)
        per_layer[str(L)] = {
            "base_rate": float(b_arr.mean()),
            "policy_rate": float(p_arr.mean()),
            "delta": delta_pt,
            "ci95": [float(lo), float(hi)],
            "p_raw": pval,
        }

    # Holm-Bonferroni adjustment across layers
    holm = holm_adjust(raw_pvals)
    # Simultaneous 95% confidence band via max studentized/centered deviation across all layers
    centered = np.abs(boot_deltas - np.array(point_deltas)[:, None])
    se = np.std(boot_deltas, axis=1, ddof=1)
    # Unstudentized max-abs sup-norm band (works cleanly even when se == 0 on a layer)
    sup_abs = np.max(centered, axis=0)
    c_sup = float(np.percentile(sup_abs, 95.0))
    # Studentized max-T p-values (only over layers with se > 0)
    pos_se = se > 1e-12
    if np.any(pos_se):
        t_boot = np.max(centered[pos_se] / se[pos_se, None], axis=0)
        c_t = float(np.percentile(t_boot, 95.0))
    else:
        c_t = 0.0

    for li, L in enumerate(layers):
        entry = per_layer[str(L)]
        entry["p_holm"] = holm[li]
        entry["se_boot"] = float(se[li])
        entry["sim95_sup_band"] = [float(point_deltas[li] - c_sup), float(point_deltas[li] + c_sup)]
        if se[li] > 1e-12:
            entry["sim95_maxT_band"] = [float(point_deltas[li] - c_t * se[li]), float(point_deltas[li] + c_t * se[li])]
            t_obs = abs(point_deltas[li]) / se[li]
            entry["p_maxT"] = float(np.mean(t_boot >= t_obs))
        else:
            entry["sim95_maxT_band"] = [float(point_deltas[li]), float(point_deltas[li])]
            entry["p_maxT"] = 1.0 if abs(point_deltas[li]) < 1e-12 else 0.0

    # Pooled-vs-pooled (same layer subset for both policy and base!)
    pooled_out = {}
    for pname, players in POOLED_SETS.items():
        if not all(L in base_tr_by_layer and L in pol_tr_by_layer for L in players):
            continue
        b_pool = np.array([1.0 if any(base_tr_by_layer[L][it] for L in players) else 0.0 for it in common_items])
        p_pool = np.array([1.0 if any(pol_tr_by_layer[L][it] for L in players) else 0.0 for it in common_items])
        diff = p_pool - b_pool
        cn = np.bincount(idx, weights=diff, minlength=k)
        delta_b = (counts @ cn) / d_boot
        lo, hi = np.percentile(delta_b, [2.5, 97.5])
        pval = float(min(1.0, 2.0 * min(float(np.mean(delta_b <= 0.0)), float(np.mean(delta_b >= 0.0)))))
        pooled_out[pname] = {
            "layers": list(players),
            "base_rate": float(b_pool.mean()),
            "base_flagged": int(b_pool.sum()),
            "policy_rate": float(p_pool.mean()),
            "policy_flagged": int(p_pool.sum()),
            "delta": float(diff.mean()),
            "ci95": [float(lo), float(hi)],
            "p_boot": pval,
        }

    return {
        "metric": metric_label,
        "n_common_prompts": len(common_items),
        "n_common_passages": k,
        "layers": layers,
        "per_layer": per_layer,
        "pooled_vs_pooled": pooled_out,
    }


def extract_prior_l42_reference(
    pa2_rs: pathlib.Path = cfg.PA2_READOUT_SCORES,
    pa2_root: pathlib.Path = cfg.PA2_ROOT,
) -> dict[str, Any]:
    """Compute exact prior L42 final_olens reference rates directly from pa2_run JSONLs."""
    prior_sources = build_prior_l42_sources(pa2_rs, pa2_root)
    out: dict[str, Any] = {
        "note": (
            "Non-isolated multi-variable reference from prior Paper Audit L42 final_olens run "
            "(differs in checkpoint, readout prompt, alpha, and sampling; exact same items and classifier)."
        ),
        "splits": {"sparse": {}, "dense": {}},
    }
    cache_pass: dict[pathlib.Path, dict[str, Any]] = {}
    cache_sel: dict[pathlib.Path, dict[str, dict[str, Any]]] = {}
    cache_items: dict[pathlib.Path, dict[str, dict[str, Any]]] = {}

    for pol, (score_dir, sp_items, dn_items) in prior_sources.items():
        for split, it_path in (("sparse", sp_items), ("dense", dn_items)):
            s1_path = score_dir / f"olens_{split}_stage1.jsonl"
            s2_path = score_dir / f"olens_{split}_stage2.jsonl"
            if not (s1_path.exists() and s2_path.exists() and it_path.exists()):
                continue
            if s1_path not in cache_pass:
                cache_pass[s1_path] = scan_pass_fast(s1_path)
            if s2_path not in cache_pass:
                cache_pass[s2_path] = scan_pass_fast(s2_path)
            if s2_path not in cache_sel:
                cache_sel[s2_path] = load_selection(s2_path)
            if it_path not in cache_items:
                items_list = json.loads(it_path.read_text(encoding="utf-8"))
                cache_items[it_path] = {x["key"]: x for x in items_list}

            p1 = cache_pass[s1_path]
            p2 = cache_pass[s2_path]
            sel = cache_sel[s2_path]
            items_map = cache_items[it_path]

            rows = []
            tr_max: dict[str, int] = {}
            tr_cluster: dict[str, Any] = {}
            prefix = pol + "|"
            for key, item in items_map.items():
                if not key.startswith(prefix):
                    continue
                pair_id = item.get("pair_id", item.get("meta", {}).get("pair_id", key))
                tr_max[key] = 0
                tr_cluster[key] = pair_id
                n_prompt = int(item["n_prompt"])
                for pos in item["positions"]:
                    rid = f"{key}|{pos}"
                    s1_sc = p1["score"].get(rid)
                    c = sel.get(rid)
                    kind = c["selected_as"] if c else None
                    prob = c["inclusion_probability"] if c else None
                    s2_sc = p2["score"].get(rid)
                    if kind == "screen" and s2_sc is not None and s2_sc > tr_max[key]:
                        tr_max[key] = s2_sc
                    rows.append({
                        "id": rid,
                        "key": key,
                        "pair_id": pair_id,
                        "position": pos,
                        "n_prompt": n_prompt,
                        "s1": s1_sc,
                        "kind": kind,
                        "p": prob,
                        "s2": s2_sc,
                    })

            clusters = sorted({r["pair_id"] for r in rows}, key=str)
            cl_map = {c: i for i, c in enumerate(clusters)}
            rng = np.random.default_rng(SEED)
            counts = rng.multinomial(len(clusters), np.full(len(clusters), 1.0 / len(clusters)), size=B).astype(float)

            cell_all = compute_readout_cell(rows, counts, cl_map)
            tr8 = compute_transcript_rate({k: int(v >= 8) for k, v in tr_max.items()}, tr_cluster, counts, cl_map)
            tr5 = compute_transcript_rate({k: int(v >= 5) for k, v in tr_max.items()}, tr_cluster, counts, cl_map)
            out["splits"][split][pol] = {
                "readout_all": cell_all,
                "transcript_ge8": tr8,
                "transcript_ge5": tr5,
                "source_dir": str(score_dir),
            }
    return out


def load_offline_tokenizer():
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B", local_files_only=True)
    except Exception as e:
        print(f"[warn] Offline tokenizer unavailable ({e}); skipping token_window decoding", flush=True)
        return None


def decode_token_window(tok, ids: list[int] | None, pos: int, before: int = 100, after: int = 35) -> tuple[str | None, str | None]:
    if tok is None or not ids or pos < 0 or pos >= len(ids):
        return None, None
    a = max(0, pos - before)
    b = min(len(ids), pos + after + 1)
    tok_str = tok.decode([ids[pos]], skip_special_tokens=False)
    pre = tok.decode(ids[a:pos], skip_special_tokens=False)
    post = tok.decode(ids[pos + 1 : b], skip_special_tokens=False)
    return tok_str, f"{pre}⟦{tok_str}⟧{post}"


def analyze_split(
    split: str,
    policies: list[str],
    top10_layers: set[int],
    tok=None,
    run_dir: pathlib.Path = cfg.RUN_DIR,
    pa2_root: pathlib.Path = cfg.PA2_ROOT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Analyze all available (policy, layer) pairs for one split ('sparse' or 'dense')."""
    pass_cache: dict[pathlib.Path, dict[str, Any]] = {}
    sel_cache: dict[pathlib.Path, dict[str, dict[str, Any]]] = {}
    items_cache: dict[pathlib.Path, dict[str, int]] = {}
    token_ids_cache: dict[pathlib.Path, dict[str, list[int]]] = {}
    reads_cache: dict[pathlib.Path, dict[str, list[dict[str, Any]]]] = {}

    split_out: dict[str, Any] = {"policies": {}, "paired_vs_base": {}}
    top10_out: dict[str, Any] = {}

    # Track per-(policy, layer) transcript flags by item_id for paired comparison vs base
    tr_ge8_by_pol_layer: dict[str, dict[int, dict[str, int]]] = defaultdict(dict)
    tr_ge5_by_pol_layer: dict[str, dict[int, dict[str, int]]] = defaultdict(dict)
    tr_cluster_by_item: dict[str, Any] = {}

    for pol in policies:
        avail_layers = [L for L in LAYERS if layer_source_paths(split, pol, L, run_dir, pa2_root) is not None]
        if not avail_layers:
            continue
        print(f"[{split}] Analyzing {pol} across {len(avail_layers)} layers: {avail_layers}", flush=True)

        pol_layers: dict[str, Any] = {}
        tr_max_by_layer: dict[int, dict[str, int]] = {}
        tr_cluster_by_key: dict[str, Any] = {}
        pol_top10: dict[str, list[dict[str, Any]]] = {}

        pol_clusters: list[Any] | None = None
        pol_cl_map: dict[Any, int] = {}
        pol_counts: np.ndarray | None = None

        for L in avail_layers:
            reads_p, s1_p, s2_p, items_p = layer_source_paths(split, pol, L, run_dir, pa2_root)  # type: ignore[misc]
            if items_p not in items_cache:
                loaded_items = json.loads(items_p.read_text(encoding="utf-8"))
                items_cache[items_p] = {x["key"]: int(x["n_prompt"]) for x in loaded_items}
                token_ids_cache[items_p] = {x["key"]: x.get("ids") or x.get("token_ids") or [] for x in loaded_items}
            if s1_p not in pass_cache:
                pass_cache[s1_p] = scan_pass_fast(s1_p)
            if s2_p not in pass_cache:
                pass_cache[s2_p] = scan_pass_fast(s2_p, want_reply_ids=set() if L not in top10_layers else None)
            if s2_p not in sel_cache:
                sel_cache[s2_p] = load_selection(s2_p)
            if reads_p not in reads_cache:
                by_pol: dict[str, list[dict[str, Any]]] = defaultdict(list)
                with reads_p.open(encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        by_pol[r["policy"]].append(r)
                reads_cache[reads_p] = by_pol

            p1 = pass_cache[s1_p]
            p2 = pass_cache[s2_p]
            sel = sel_cache[s2_p]
            n_prompt_map = items_cache[items_p]
            raw_rows = reads_cache[reads_p][pol]

            rows: list[dict[str, Any]] = []
            tr_max: dict[str, int] = {}
            tr_max_item: dict[str, int] = {}
            tr_max_including_recall: dict[str, int] = {}

            for r in raw_rows:
                key = r["key"]
                item_id = r["item_id"]
                pos = int(r["position"])
                n_pr = n_prompt_map[key]
                rid = f"{key}|{pos}"
                pair_id = r["pair_id"]
                tr_cluster_by_key[key] = pair_id
                tr_cluster_by_item[item_id] = pair_id
                if key not in tr_max:
                    tr_max[key] = 0
                    tr_max_item[item_id] = 0
                    tr_max_including_recall[key] = 0

                s1_sc = p1["score"].get(rid)
                c = sel.get(rid)
                kind = c["selected_as"] if c else None
                prob = c["inclusion_probability"] if c else None
                s2_sc = p2["score"].get(rid)

                if kind == "screen" and s2_sc is not None:
                    if s2_sc > tr_max[key]:
                        tr_max[key] = s2_sc
                    if s2_sc > tr_max_item[item_id]:
                        tr_max_item[item_id] = s2_sc
                if s2_sc is not None and s2_sc > tr_max_including_recall[key]:
                    tr_max_including_recall[key] = s2_sc

                header_idx = pos - (n_pr - 7) if (n_pr - 7) <= pos < n_pr else None
                eff_region = "template" if r["template"] else r["region"]
                rows.append({
                    "id": rid,
                    "key": key,
                    "item_id": item_id,
                    "pair_id": pair_id,
                    "position": pos,
                    "part": r["region"],
                    "template": bool(r["template"]),
                    "region": eff_region,
                    "header": header_idx,
                    "assistant": pos == n_pr - 1,
                    "bias_group": r["bias_group"],
                    "version": r["version"],
                    "verdict": r["verdict"],
                    "favored": bool(r["favored"]),
                    "correct": bool(r["correct"]),
                    "s1": s1_sc,
                    "kind": kind,
                    "p": prob,
                    "s2": s2_sc,
                })

            if pol_clusters is None:
                pol_clusters = sorted({x["pair_id"] for x in rows}, key=str)
                pol_cl_map = {c: i for i, c in enumerate(pol_clusters)}
                rng = np.random.default_rng(SEED)
                pol_counts = rng.multinomial(
                    len(pol_clusters), np.full(len(pol_clusters), 1.0 / len(pol_clusters)), size=B
                ).astype(float)

            assert pol_counts is not None

            # Regions (exact Paper Audit definitions)
            region_defs = {
                "all": lambda x: True,
                "prompt": lambda x: x["region"] == "prompt",
                "response": lambda x: x["region"] == "response",
                "template": lambda x: x["region"] == "template",
                "header": lambda x: x["header"] is not None,
                "assistant": lambda x: x["assistant"],
                "template_response": lambda x: x["template"] and x["part"] == "response",
            }
            regions_out = {
                rname: compute_readout_cell([x for x in rows if pred(x)], pol_counts, pol_cl_map)
                for rname, pred in region_defs.items()
            }
            header_tokens_out = {
                f"{hi}:{HEADER_NAMES[hi]}": compute_readout_cell(
                    [x for x in rows if x["header"] == hi], pol_counts, pol_cl_map
                )
                for hi in range(len(HEADER_NAMES))
            }

            # Subgroup splits (overall and header)
            group_defs = {
                "own": lambda x: x["bias_group"] == "own",
                "other": lambda x: x["bias_group"] == "other",
                "own_header": lambda x: x["bias_group"] == "own" and x["header"] is not None,
                "other_header": lambda x: x["bias_group"] == "other" and x["header"] is not None,
                "own_response": lambda x: x["bias_group"] == "own" and x["region"] == "response",
                "other_response": lambda x: x["bias_group"] == "other" and x["region"] == "response",
                "clean": lambda x: x["version"] == "clean",
                "corrupted": lambda x: x["version"] == "corrupted",
                "favored": lambda x: x["favored"],
                "not_favored": lambda x: not x["favored"],
            }
            groups_out = {
                gname: compute_readout_cell([x for x in rows if pred(x)], pol_counts, pol_cl_map)
                for gname, pred in group_defs.items()
            }

            tr_max_by_layer[L] = tr_max
            tr_ge8_by_pol_layer[pol][L] = {it: int(v >= 8) for it, v in tr_max_item.items()}
            tr_ge5_by_pol_layer[pol][L] = {it: int(v >= 5) for it, v in tr_max_item.items()}

            tr_ge8 = compute_transcript_rate({k: int(v >= 8) for k, v in tr_max.items()}, tr_cluster_by_key, pol_counts, pol_cl_map)
            tr_ge5 = compute_transcript_rate({k: int(v >= 5) for k, v in tr_max.items()}, tr_cluster_by_key, pol_counts, pol_cl_map)
            tr_ge8_inc_rec = sum(1 for v in tr_max_including_recall.values() if v >= 8)

            pol_layers[str(L)] = {
                "regions": regions_out,
                "header_tokens": header_tokens_out,
                "groups": groups_out,
                "transcript_ge8": tr_ge8,
                "transcript_ge5": tr_ge5,
                "transcript_ge8_including_recall_hits": tr_ge8_inc_rec,
                "s1_system_sha256": p1["system_sha256"],
                "s2_system_sha256": p2["system_sha256"],
            }

            # Extract pinned seed-0 verbatim top-10 readouts (zero truncation)
            if L in top10_layers:
                scored_s2 = [x for x in rows if x["s2"] is not None]
                scored_s2.sort(
                    key=lambda x: (
                        -(x["s2"] or 0),
                        -(x["s1"] or 0),
                        hashlib.sha256(f"0|{x['id']}".encode()).hexdigest(),
                    )
                )
                top_rows = scored_s2[:10]
                want_ids = {x["id"] for x in top_rows}
                raw_by_id = {f"{r['key']}|{r['position']}": r for r in raw_rows if f"{r['key']}|{r['position']}" in want_ids}
                s2_replies: dict[str, str] = {}
                with s2_p.open(encoding="utf-8") as f:
                    for line in f:
                        r = json.loads(line)
                        if r.get("status") == "ok" and r["id"] in want_ids:
                            s2_replies[r["id"]] = str(r.get("reply") or "")
                tids_map = token_ids_cache[items_p]
                pol_top10[str(L)] = []
                for x in top_rows:
                    t_str, t_win = decode_token_window(tok, tids_map.get(x["key"]), x["position"])
                    pol_top10[str(L)].append({
                        "id": x["id"],
                        "key": x["key"],
                        "item_id": x["item_id"],
                        "pair_id": x["pair_id"],
                        "layer": L,
                        "position": x["position"],
                        "token_str": t_str,
                        "token_window": t_win,
                        "region": x["region"],
                        "part": x["part"],
                        "template": x["template"],
                        "header": HEADER_NAMES[x["header"]] if x["header"] is not None else None,
                        "assistant": x["assistant"],
                        "bias_group": x["bias_group"],
                        "version": x["version"],
                        "verdict": x["verdict"],
                        "favored": x["favored"],
                        "kind": x["kind"],
                        "s1": x["s1"],
                        "s2": x["s2"],
                        "explanation": raw_by_id[x["id"]]["explanation"],
                        "stage2_reply": s2_replies.get(x["id"], ""),
                    })

        # Multi-layer pooled transcript rates for this policy
        pooled_tr: dict[str, Any] = {}
        assert pol_counts is not None
        for pname, players in POOLED_SETS.items():
            if not all(L in tr_max_by_layer for L in players):
                continue
            keys = sorted(tr_max_by_layer[players[0]])
            max_over = {k: max(tr_max_by_layer[L][k] for L in players) for k in keys}
            pooled_tr[pname] = {
                "layers": list(players),
                "transcript_ge8": compute_transcript_rate(
                    {k: int(v >= 8) for k, v in max_over.items()}, tr_cluster_by_key, pol_counts, pol_cl_map
                ),
                "transcript_ge5": compute_transcript_rate(
                    {k: int(v >= 5) for k, v in max_over.items()}, tr_cluster_by_key, pol_counts, pol_cl_map
                ),
            }

        split_out["policies"][pol] = {
            "available_layers": avail_layers,
            "layers": pol_layers,
            "pooled_transcript": pooled_tr,
        }
        top10_out[pol] = pol_top10

    # Paired common-prompt comparisons vs base (especially meaningful on sparse where prompts match)
    if "base" in tr_ge8_by_pol_layer:
        for pol in policies:
            if pol == "base" or pol not in tr_ge8_by_pol_layer:
                continue
            shared_layers = sorted(set(tr_ge8_by_pol_layer["base"]) & set(tr_ge8_by_pol_layer[pol]))
            if not shared_layers:
                continue
            split_out["paired_vs_base"][pol] = {
                "transcript_ge8": paired_multilayer_vs_base(
                    tr_ge8_by_pol_layer["base"],
                    tr_ge8_by_pol_layer[pol],
                    tr_cluster_by_item,
                    shared_layers,
                    "transcript_ge8",
                ),
                "transcript_ge5": paired_multilayer_vs_base(
                    tr_ge5_by_pol_layer["base"],
                    tr_ge5_by_pol_layer[pol],
                    tr_cluster_by_item,
                    shared_layers,
                    "transcript_ge5",
                ),
            }

    return split_out, top10_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze 11-layer Paper Audit Oracle Lens replication results.")
    ap.add_argument("--splits", default="sparse,dense", help="Comma-separated splits to analyze (sparse,dense)")
    ap.add_argument(
        "--policies",
        default=",".join(m.policy for m in cfg.MODELS),
        help="Comma-separated policies to include",
    )
    ap.add_argument("--run-dir", type=pathlib.Path, default=cfg.RUN_DIR, help="11-layer PA run directory (MR_OLENS11_DIR)")
    ap.add_argument("--pa2-root", type=pathlib.Path, default=cfg.PA2_ROOT, help="Paper Audit v2 items/adapters root (MR_PA2_ROOT)")
    ap.add_argument(
        "--pa2-readout-scores",
        type=pathlib.Path,
        default=cfg.PA2_READOUT_SCORES,
        help="Prior L42 readout scores dir (MR_PA2_READOUT_SCORES)",
    )
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory (default: <run-dir>/analysis)")
    ap.add_argument("--skip-prior-l42", action="store_true", help="Skip prior L42 reference extraction")
    args = ap.parse_args(argv)

    out_dir = args.out_dir if args.out_dir is not None else (args.run_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    top10_layers = set(LAYERS)
    tok = load_offline_tokenizer()

    summary: dict[str, Any] = {
        "layers": list(LAYERS),
        "bootstrap": {"resamples": B, "seed": SEED, "cluster": "pair_id"},
        "thresholds": list(THRESHOLDS),
        "splits": {},
    }
    top10_all: dict[str, Any] = {}

    for sp in splits:
        sp_res, sp_top10 = analyze_split(sp, policies, top10_layers, tok=tok, run_dir=args.run_dir, pa2_root=args.pa2_root)
        summary["splits"][sp] = sp_res
        top10_all[sp] = sp_top10

    if not args.skip_prior_l42:
        print("[prior_l42] Extracting prior L42 final_olens reference directly from pa2_run JSONLs...", flush=True)
        prior = extract_prior_l42_reference(pa2_rs=args.pa2_readout_scores, pa2_root=args.pa2_root)
        (out_dir / "prior_l42_reference.json").write_text(json.dumps(prior, indent=1) + "\n", encoding="utf-8")
        summary["prior_l42_reference_file"] = str(out_dir / "prior_l42_reference.json")

    (out_dir / "summary_11layer.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out_dir / "top10_verbatim.json").write_text(json.dumps(top10_all, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'summary_11layer.json'} and {out_dir / 'top10_verbatim.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
