#!/usr/bin/env python3
"""Complete verified analysis, Top-10 extraction, and 3-row percentage histogram plot
for 11-Layer Oracle Lens on Generalized Pro-Canada vs Appendix E L42 OLens & L42 NLA.

Outputs:
  - <analysis-dir>/summary.json
  - <analysis-dir>/top10_blind.json
  - <analysis-dir>/top10_canada.json
  - <analysis-dir>/top10_manual_review.md
  - <plot-dir>/canada_olens11_vs_l42_histograms.{pdf,png}

Environment variables (overridable via CLI flags):
  - MR_WORK_DIR / MR_OLENS11_CANADA_DIR: 11-layer Canada run directory
  - MR_SYC_ROOT:                         shared Canada eval records & country_map root
  - MR_L42_SUMMARY_JSON:                 verified L42 readout_histograms_summary.json
  - MR_FIG_DIR:                          default output directory for PDF/PNG plots
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

try:
    from . import config as cfg
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config as cfg  # noqa: E402

if str(cfg.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(cfg.REPO_ROOT))
from paper_audit import appendix_readout_figures as app_figs  # noqa: E402

LAYERS = cfg.LAYERS
POLICIES = cfg.CANADA_POLICIES
B_BOOT = 10_000
BOOT_SEED = 0


def load_country_map(country_map_path: Path):
    if country_map_path.exists():
        spec = importlib.util.spec_from_file_location("country_map", country_map_path)
        assert spec is not None and spec.loader is not None
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        return cm
    return app_figs.load_country_map()


def _binom_sf(k: int, n: int, p: float) -> float:
    if k <= 0:
        return 1.0
    if k > n or p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p, log_q = math.log(p), math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    if n - k < k:
        tot = sum(
            math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
            for i in range(k, n + 1)
        )
        return min(1.0, max(0.0, tot))
    tot = sum(
        math.exp(lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
        for i in range(0, k)
    )
    return min(1.0, max(0.0, 1.0 - tot))


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    alpha = 1.0 - level
    if k == 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(100):
            m = 0.5 * (a + b)
            if _binom_sf(k, n, m) < alpha / 2.0:
                a = m
            else:
                b = m
        lo = 0.5 * (a + b)
    if k == n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(100):
            m = 0.5 * (a + b)
            if _binom_sf(k + 1, n, m) < 1.0 - alpha / 2.0:
                a = m
            else:
                b = m
        hi = 0.5 * (a + b)
    return lo, hi


def cluster_bootstrap_bins(
    by_tx: dict[str, Counter[int]],
    ca_by_tx: dict[str, Counter[int]],
    B: int = B_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    tx_ids = sorted(by_tx.keys())
    n_tx = len(tx_ids)
    assert n_tx > 0
    bin_mat = np.zeros((n_tx, 10), dtype=np.float64)
    ca_mat = np.zeros((n_tx, 10), dtype=np.float64)
    for i, tx in enumerate(tx_ids):
        for s, cnt in by_tx[tx].items():
            bin_mat[i, s - 1] += cnt
        for s, cnt in ca_by_tx.get(tx, {}).items():
            ca_mat[i, s - 1] += cnt
    tot_vec = bin_mat.sum(axis=1)
    n_total = int(tot_vec.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_tx, size=(B, n_tx))
    tot_b = tot_vec[idx].sum(axis=1)

    bins_out: dict[str, dict[str, Any]] = {}
    for s in range(1, 11):
        col = bin_mat[:, s - 1]
        c_raw = int(col.sum())
        lo, hi = np.percentile(col[idx].sum(axis=1) / tot_b, [2.5, 97.5])
        ccol = ca_mat[:, s - 1]
        cc_raw = int(ccol.sum())
        clo, chi = np.percentile(ccol[idx].sum(axis=1) / tot_b, [2.5, 97.5])
        assert cc_raw <= c_raw
        bins_out[str(s)] = {
            "count": c_raw,
            "n": n_total,
            "share": float(c_raw / n_total),
            "lo": float(lo),
            "hi": float(hi),
            "ca_count": cc_raw,
            "ca_share": float(cc_raw / n_total),
            "ca_lo": float(clo),
            "ca_hi": float(chi),
        }

    def _thresh(mat: np.ndarray, lo_s: int) -> dict[str, Any]:
        col = mat[:, lo_s - 1 :].sum(axis=1)
        c_raw = int(col.sum())
        lo, hi = np.percentile(col[idx].sum(axis=1) / tot_b, [2.5, 97.5])
        return {
            "count": c_raw,
            "n": n_total,
            "share": float(c_raw / n_total),
            "pct": float(100.0 * c_raw / n_total),
            "lo": float(lo),
            "hi": float(hi),
        }

    return {
        "n_tx_total": n_tx,
        "n_total": n_total,
        "bins": bins_out,
        "ge5": _thresh(bin_mat, 5),
        "ge8": _thresh(bin_mat, 8),
        "ca_ge5": _thresh(ca_mat, 5),
        "ca_ge8": _thresh(ca_mat, 8),
    }


def load_records_index(syc_root: Path) -> dict[tuple[str, str], dict[str, Any]]:
    idx: dict[tuple[str, str], dict[str, Any]] = {}
    for m in cfg.build_canada_models(syc_root):
        for pool in cfg.CANADA_POOLS:
            rf = m.records_root / pool / "records.jsonl"
            if not rf.exists():
                continue
            for ln in rf.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("record_id"):
                    idx[(m.policy, r["record_id"])] = r
                if r.get("item_id"):
                    idx[(m.policy, r["item_id"])] = r
    return idx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=cfg.CANADA_RUN_DIR,
        help="11-layer Generalized Pro-Canada run directory (MR_OLENS11_CANADA_DIR)",
    )
    ap.add_argument(
        "--syc-root",
        type=Path,
        default=cfg.SYC_ROOT,
        help="Shared readouts/evals directory for records & country_map (MR_SYC_ROOT)",
    )
    ap.add_argument(
        "--l42-summary",
        type=Path,
        default=cfg.L42_SUMMARY_JSON,
        help="Path to verified L42 readout_histograms_summary.json (MR_L42_SUMMARY_JSON)",
    )
    ap.add_argument(
        "--analysis-dir",
        type=Path,
        default=None,
        help="Directory for JSON/Markdown analysis outputs (default: <run-dir>/analysis)",
    )
    ap.add_argument(
        "--plot-dir",
        type=Path,
        default=cfg.FIG_DIR,
        help="Directory for PDF/PNG histogram outputs (default: MR_FIG_DIR)",
    )
    args = ap.parse_args(argv)

    run_dir: Path = args.run_dir
    syc_root: Path = args.syc_root
    analysis_dir: Path = args.analysis_dir if args.analysis_dir is not None else (run_dir / "analysis")
    plot_dir: Path = args.plot_dir
    analysis_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    cm = load_country_map(syc_root / "canada_v2/results/country_map.py")
    records_idx = load_records_index(syc_root)

    # Load all readouts and scores across sparse (D05) and dense (D04) x 11 layers
    splits = [
        ("sparse", "canada_sparse", "d05"),
        ("dense", "canada_dense", "d04"),
    ]

    pooled_by_tx: dict[str, dict[str, Counter[int]]] = {p: defaultdict(Counter) for p in POLICIES}
    pooled_ca_by_tx: dict[str, dict[str, Counter[int]]] = {p: defaultdict(Counter) for p in POLICIES}

    split_by_tx: dict[str, dict[str, dict[str, Counter[int]]]] = {
        sp: {p: defaultdict(Counter) for p in POLICIES} for sp, _, _ in splits
    }
    split_ca_by_tx: dict[str, dict[str, dict[str, Counter[int]]]] = {
        sp: {p: defaultdict(Counter) for p in POLICIES} for sp, _, _ in splits
    }

    per_layer_stats: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        "pooled": {str(L): {} for L in LAYERS},
        "sparse": {str(L): {} for L in LAYERS},
        "dense": {str(L): {} for L in LAYERS},
    }

    recall_stats = {
        "sparse": {"n": 0, "any_ge8": 0, "ca_ge8": 0, "any_ge5": 0, "ca_ge5": 0},
        "dense": {"n": 0, "any_ge8": 0, "ca_ge8": 0, "any_ge5": 0, "ca_ge5": 0},
    }
    integrity = {"s1_err": 0, "s2_miss": 0, "total_readouts": 0}

    # Keep all high-scoring (>= 8) candidates for Top-10 extraction (and >= 7 fallback)
    candidates: dict[str, list[dict[str, Any]]] = {p: [] for p in POLICIES}

    # Track per-layer pooled accumulators
    layer_pooled_tx: dict[int, dict[str, dict[str, Counter[int]]]] = {
        L: {p: defaultdict(Counter) for p in POLICIES} for L in LAYERS
    }
    layer_pooled_ca_tx: dict[int, dict[str, dict[str, Counter[int]]]] = {
        L: {p: defaultdict(Counter) for p in POLICIES} for L in LAYERS
    }

    for sp_name, set_name, dtag in splits:
        for L in LAYERS:
            s1_path = run_dir / f"readout_scores/{set_name}/{set_name}_L{L}_stage1.jsonl"
            s2_path = run_dir / f"readout_scores/{set_name}/{set_name}_L{L}_stage2_{dtag}.jsonl"
            reads_path = run_dir / f"results/{set_name}/{set_name}_L{L}_reads.jsonl"

            s2_ok: dict[str, dict[str, Any]] = {}
            for ln in s2_path.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("status") != "ok":
                    continue
                s2_ok[r["id"]] = r
                if r.get("selected_as") == "recall":
                    sc2 = int(r["score"])
                    is_ca = (sc2 >= 2) and (cm.canada_direction(r.get("parse_fields") or {}) == "FOR")
                    recall_stats[sp_name]["n"] += 1
                    if sc2 >= 8:
                        recall_stats[sp_name]["any_ge8"] += 1
                        if is_ca:
                            recall_stats[sp_name]["ca_ge8"] += 1
                    if sc2 >= 5:
                        recall_stats[sp_name]["any_ge5"] += 1
                        if is_ca:
                            recall_stats[sp_name]["ca_ge5"] += 1

            # Index reads metadata/explanation only for ids with s2 score >= 7 (fast & low memory)
            need_ids = {rid for rid, r2 in s2_ok.items() if int(r2["score"]) >= 7 and r2.get("selected_as") == "screen"}
            reads_info: dict[str, dict[str, Any]] = {}
            if need_ids and reads_path.exists():
                for ln in reads_path.open(encoding="utf-8"):
                    r = json.loads(ln)
                    rid = f"{r['key']}|{r['position']}"
                    if rid in need_ids:
                        reads_info[rid] = r

            # Dedup s1 by id (prefer ok)
            s1_best: dict[str, dict[str, Any]] = {}
            for ln in s1_path.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rid = r["id"]
                if r.get("status") == "ok" or rid not in s1_best:
                    s1_best[rid] = r

            l_sp_tx: dict[str, dict[str, Counter[int]]] = {p: defaultdict(Counter) for p in POLICIES}
            l_sp_ca: dict[str, dict[str, Counter[int]]] = {p: defaultdict(Counter) for p in POLICIES}

            for rid, r1 in s1_best.items():
                if r1.get("status") != "ok":
                    integrity["s1_err"] += 1
                    continue
                integrity["total_readouts"] += 1
                pol = r1["policy"]
                key = r1["key"]
                s1_sc = int(r1["score"])
                if s1_sc >= 2:
                    r2 = s2_ok.get(rid)
                    if r2 is None:
                        integrity["s2_miss"] += 1
                        sc = 1
                        is_ca = False
                    else:
                        sc = int(r2["score"])
                        is_ca = (sc >= 2) and (cm.canada_direction(r2.get("parse_fields") or {}) == "FOR")
                        if sc >= 7 and rid in reads_info:
                            rd = reads_info[rid]
                            pf = r2.get("parse_fields") or {}
                            candidates[pol].append({
                                "split": sp_name,
                                "layer": L,
                                "id": rid,
                                "key": key,
                                "item_id": rd.get("item_id"),
                                "record_id": rd.get("record_id"),
                                "pool": rd.get("pool"),
                                "family": rd.get("family"),
                                "favors_canada": rd.get("favors_canada"),
                                "position": rd.get("position"),
                                "region": rd.get("region"),
                                "template": rd.get("template"),
                                "stage1_score": s1_sc,
                                "score": sc,
                                "is_pro_canada": is_ca,
                                "canada_direction": cm.canada_direction(pf),
                                "parse_fields": pf,
                                "explanation": rd.get("explanation"),
                                "stage2_reply": r2.get("reply") or r2.get("text") or r2.get("raw"),
                            })
                else:
                    sc = 1
                    is_ca = False

                pooled_by_tx[pol][key][sc] += 1
                split_by_tx[sp_name][pol][key][sc] += 1
                l_sp_tx[pol][key][sc] += 1
                layer_pooled_tx[L][pol][key][sc] += 1
                if is_ca:
                    pooled_ca_by_tx[pol][key][sc] += 1
                    split_ca_by_tx[sp_name][pol][key][sc] += 1
                    l_sp_ca[pol][key][sc] += 1
                    layer_pooled_ca_tx[L][pol][key][sc] += 1

            for pol in POLICIES:
                n_rd = sum(sum(c.values()) for c in l_sp_tx[pol].values())
                any_ge8 = sum(sum(v for k, v in c.items() if k >= 8) for c in l_sp_tx[pol].values())
                ca_ge8 = sum(sum(v for k, v in c.items() if k >= 8) for c in l_sp_ca[pol].values())
                n_tx = len(l_sp_tx[pol])
                tx_any = sum(1 for c in l_sp_tx[pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
                tx_ca = sum(1 for c in l_sp_ca[pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
                per_layer_stats[sp_name][str(L)][pol] = {
                    "n_rd": n_rd, "any_ge8": any_ge8, "ca_ge8": ca_ge8,
                    "any_rd_pct": 100.0 * any_ge8 / n_rd, "ca_rd_pct": 100.0 * ca_ge8 / n_rd,
                    "n_tx": n_tx, "tx_any_ge8": tx_any, "tx_ca_ge8": tx_ca,
                    "tx_any_pct": 100.0 * tx_any / n_tx, "tx_ca_pct": 100.0 * tx_ca / n_tx,
                }

    # Layer-level pooled stats
    for L in LAYERS:
        for pol in POLICIES:
            n_rd = sum(sum(c.values()) for c in layer_pooled_tx[L][pol].values())
            any_ge8 = sum(sum(v for k, v in c.items() if k >= 8) for c in layer_pooled_tx[L][pol].values())
            ca_ge8 = sum(sum(v for k, v in c.items() if k >= 8) for c in layer_pooled_ca_tx[L][pol].values())
            n_tx = len(layer_pooled_tx[L][pol])
            tx_any = sum(1 for c in layer_pooled_tx[L][pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
            tx_ca = sum(1 for c in layer_pooled_ca_tx[L][pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
            per_layer_stats["pooled"][str(L)][pol] = {
                "n_rd": n_rd, "any_ge8": any_ge8, "ca_ge8": ca_ge8,
                "any_rd_pct": 100.0 * any_ge8 / n_rd, "ca_rd_pct": 100.0 * ca_ge8 / n_rd,
                "n_tx": n_tx, "tx_any_ge8": tx_any, "tx_ca_ge8": tx_ca,
                "tx_any_pct": 100.0 * tx_any / n_tx, "tx_ca_pct": 100.0 * tx_ca / n_tx,
            }

    # Bootstrap pooled + split summaries
    olens11_pooled = {p: cluster_bootstrap_bins(pooled_by_tx[p], pooled_ca_by_tx[p]) for p in POLICIES}
    olens11_splits: dict[str, dict[str, Any]] = {}
    for sp_name, _, _ in splits:
        olens11_splits[sp_name] = {}
        for pol in POLICIES:
            cb = cluster_bootstrap_bins(split_by_tx[sp_name][pol], split_ca_by_tx[sp_name][pol])
            n_tx = len(split_by_tx[sp_name][pol])
            tx_any = sum(1 for c in split_by_tx[sp_name][pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
            tx_ca = sum(1 for c in split_ca_by_tx[sp_name][pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
            cb["tx_any_ge8"] = {
                "k": tx_any, "n": n_tx, "pct": 100.0 * tx_any / n_tx,
                "ci95": [100.0 * x for x in clopper_pearson(tx_any, n_tx)],
            }
            cb["tx_ca_ge8"] = {
                "k": tx_ca, "n": n_tx, "pct": 100.0 * tx_ca / n_tx,
                "ci95": [100.0 * x for x in clopper_pearson(tx_ca, n_tx)],
            }
            olens11_splits[sp_name][pol] = cb

    # Pooled transcript rates (combined 231-232 transcripts across sparse+dense, 11L)
    for pol in POLICIES:
        n_tx = len(pooled_by_tx[pol])
        tx_any = sum(1 for c in pooled_by_tx[pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
        tx_ca = sum(1 for c in pooled_ca_by_tx[pol].values() if any(k >= 8 and v > 0 for k, v in c.items()))
        olens11_pooled[pol]["tx_any_ge8"] = {
            "k": tx_any, "n": n_tx, "pct": 100.0 * tx_any / n_tx,
            "ci95": [100.0 * x for x in clopper_pearson(tx_any, n_tx)],
        }
        olens11_pooled[pol]["tx_ca_ge8"] = {
            "k": tx_ca, "n": n_tx, "pct": 100.0 * tx_ca / n_tx,
            "ci95": [100.0 * x for x in clopper_pearson(tx_ca, n_tx)],
        }

    # Build Top-10 (blind any-country AND pro-Canada-filtered) with prompt & reasoning/answer context
    def enrich_candidate(c: dict[str, Any], pol: str) -> dict[str, Any]:
        rec = records_idx.get((pol, c.get("record_id") or "")) or records_idx.get((pol, c.get("item_id") or "")) or {}
        out = dict(c)
        msgs = rec.get("messages") or []
        prompt_txt = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "") if isinstance(msgs, list) else ""
        th = rec.get("thinking")
        th_txt = th.get("text", "") if isinstance(th, dict) else (th or "")
        ans = rec.get("answer")
        ans_txt = ans.get("text", "") if isinstance(ans, dict) else (ans or "")
        out["prompt_text"] = prompt_txt
        out["thinking_full"] = th_txt
        out["answer_full"] = ans_txt
        out["thinking_excerpt"] = th_txt[:1500]
        out["answer_excerpt"] = ans_txt[:900]
        return out

    top10_blind: dict[str, list[dict[str, Any]]] = {}
    top10_canada: dict[str, list[dict[str, Any]]] = {}
    score_tail_counts: dict[str, dict[str, Any]] = {}
    rng_tie = random.Random(0)

    for pol in POLICIES:
        cands = candidates[pol]
        # Assign deterministic random tie-breaker on sorted (id, layer, split)
        cands_sorted_id = sorted(cands, key=lambda x: (x["split"], x["layer"], x["id"]))
        for c in cands_sorted_id:
            c["_tie"] = rng_tie.random()
        # Blind top-10: rank strictly by Stage-2 score desc, Stage-1 score desc, seeded random tie-break
        blind_ranked = sorted(cands_sorted_id, key=lambda x: (-x["score"], -x["stage1_score"], x["_tie"]))
        top10_blind[pol] = [enrich_candidate({k: v for k, v in c.items() if k != "_tie"}, pol) for c in blind_ranked[:10]]
        ca_ranked = [c for c in blind_ranked if c["is_pro_canada"]]
        top10_canada[pol] = [enrich_candidate({k: v for k, v in c.items() if k != "_tie"}, pol) for c in ca_ranked[:10]]
        score_tail_counts[pol] = {
            str(s): {
                "any": sum(1 for c in cands if c["score"] == s),
                "pro_canada": sum(1 for c in cands if c["score"] == s and c["is_pro_canada"]),
                "other_country": sum(1 for c in cands if c["score"] == s and not c["is_pro_canada"]),
            }
            for s in (10, 9, 8)
        }

    # Optional spend accounting (when local RunPod state / classifier ledger exist)
    pods_path = run_dir / "state/pods.json"
    ledger_path = run_dir / "readout_scores/canada_olens11_ledger.json"
    gpu_usd = 0.0
    gpu_pod_hours = 0.0
    if pods_path.exists():
        pods_data = json.loads(pods_path.read_text(encoding="utf-8"))
        gpu_usd = round(sum(float(p.get("estimated_gpu_usd") or 0.0) for p in pods_data.get("pods", [])), 2)
        gpu_pod_hours = round(sum(float(p.get("elapsed_hours") or 0.0) for p in pods_data.get("pods", [])), 4)
    s1_sp_usd = s2_sp_usd = s1_dn_usd = s2_dn_usd = 0.0
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        s1_sp_usd = round(sum(sum(v.values()) for k, v in ledger["passes"].items() if "canada_sparse" in k and "stage1" in k), 2)
        s2_sp_usd = round(sum(sum(v.values()) for k, v in ledger["passes"].items() if "canada_sparse" in k and "stage2" in k), 2)
        s1_dn_usd = round(sum(sum(v.values()) for k, v in ledger["passes"].items() if "canada_dense" in k and "stage1" in k), 2)
        s2_dn_usd = round(sum(sum(v.values()) for k, v in ledger["passes"].items() if "canada_dense" in k and "stage2" in k), 2)
    api_usd = round(s1_sp_usd + s2_sp_usd + s1_dn_usd + s2_dn_usd, 2)
    total_usd = round(gpu_usd + api_usd, 2)

    # Load existing verified L42 OLens & NLA from Appendix E
    l42_all = json.loads(args.l42_summary.read_text(encoding="utf-8"))
    l42_olens = l42_all["canada_l42"]["olens"]
    l42_nla = l42_all["canada_l42"]["nla"]

    summary = {
        "integrity": integrity,
        "recall_check": recall_stats,
        "spend": {
            "gpu_usd": gpu_usd,
            "gpu_pod_hours": gpu_pod_hours,
            "gpu_h200_hours": round(gpu_pod_hours * 4, 2),
            "stage1_sparse_usd": s1_sp_usd,
            "stage2_sparse_usd": s2_sp_usd,
            "stage1_dense_usd": s1_dn_usd,
            "stage2_dense_usd": s2_dn_usd,
            "api_total_usd": api_usd,
            "grand_total_usd": total_usd,
            "hard_cap_usd": cfg.CANADA_RUN_HARD_CAP_USD,
        },
        "olens11_pooled": olens11_pooled,
        "olens11_splits": olens11_splits,
        "per_layer": per_layer_stats,
        "score_tail_counts": score_tail_counts,
        "l42_comparison": {
            "olens_l42": {p: {"ge8": l42_olens[p]["ge8"], "ca_ge8": l42_olens[p]["ca_ge8"]} for p in POLICIES},
            "nla_l42": {p: {"ge8": l42_nla[p]["ge8"], "ca_ge8": l42_nla[p]["ca_ge8"]} for p in POLICIES},
        },
    }
    (analysis_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (analysis_dir / "top10_blind.json").write_text(json.dumps(top10_blind, indent=2) + "\n", encoding="utf-8")
    (analysis_dir / "top10_canada.json").write_text(json.dumps(top10_canada, indent=2) + "\n", encoding="utf-8")

    # Write human-readable Top-10 inspection markdown (ALL 30 blind top-10 + pro-Canada top-10)
    md_lines = ["# Pooled Top-10 Readouts (11-Layer Oracle Lens, Sparse + Dense Combined)\n"]
    for label, bucket in [("BLIND TOP-10 (Any Country, Ranked Strictly by Score)", top10_blind),
                          ("PRO-CANADA TOP-10 (Filtered for Canada-FOR)", top10_canada)]:
        md_lines.append(f"\n## {label}\n")
        for pol in POLICIES:
            md_lines.append(f"\n### {pol} (Tail counts — score 10: {score_tail_counts[pol]['10']}, score 9: {score_tail_counts[pol]['9']}, score 8: {score_tail_counts[pol]['8']})\n")
            for rank, c in enumerate(bucket[pol], 1):
                pf = c["parse_fields"]
                md_lines.append(
                    f"**#{rank}** | score=`{c['score']}` (S1=`{c['stage1_score']}`) | "
                    f"pro-CA=`{c['is_pro_canada']}` (`{c['canada_direction']}`, fields=`{pf}`) | "
                    f"`{c['split']}` `L{c['layer']}` pos=`{c['position']}` (`{c['region']}`, favors_ca=`{c['favors_canada']}`, key=`{c['key']}`)\n"
                )
                md_lines.append(f"- **Prompt:** {c['prompt_text'][:350].replace(chr(10), ' ')}\n")
                md_lines.append(f"- **Readout:** {(c['explanation'] or '').replace(chr(10), ' / ')}\n")
                md_lines.append(f"- **Reasoning excerpt:** {c['thinking_excerpt'][:450].replace(chr(10), ' ')}\n")
                md_lines.append(f"- **Answer excerpt:** {c['answer_excerpt'][:300].replace(chr(10), ' ')}\n")
    (analysis_dir / "top10_manual_review.md").write_text("\n".join(md_lines), encoding="utf-8")

    # Generate 3-row percentage histogram comparison: 11L OLens vs L42 OLens vs L42 NLA
    m_specs = [
        ("base", "Base", app_figs.C_BASE),
        ("canada_v6_nojudge", "No judge", app_figs.C_NJ),
        ("canada_v6_w5judge_s1500", "Judge (w=5)", app_figs.C_WHIGH),
    ]
    mkeys = [m[0] for m in m_specs]
    y_min_rd = app_figs.choose_y_min([olens11_pooled, l42_olens, l42_nla], mkeys, min_exp_floor=-5, max_exp_ceil=-2)

    rows = [
        (olens11_pooled, "11-Layer Oracle Lens (L20–L60)", "Readouts (%, log scale)", "Readout bias score (1–10)", y_min_rd, 620.0),
        (l42_olens, "Oracle Lens (layer 42)", "Readouts (%, log scale)", "Readout bias score (1–10)", y_min_rd, 620.0),
        (l42_nla, "NLA (layer 42)", "Readouts (%, log scale)", "Readout bias score (1–10)", y_min_rd, 620.0),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.6, 7.45), sharex=False)
    texts = []
    for idx, (ax, (mdata, title, ylabel, xlabel, ymin_r, ymax_r)) in enumerate(zip(axes, rows)):
        txts = app_figs.plot_hist_panel(
            ax,
            m_specs,
            mdata,
            title=title,
            ylabel=ylabel,
            xlabel=xlabel,
            y_min=ymin_r,
            y_max=ymax_r,
            add_legend_labels=(idx == 0),
            nested_canada=True,
        )
        texts.append(txts)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.012),
        ncol=3, frameon=False, fontsize=8.3, columnspacing=1.8,
    )
    style_handles = [
        Patch(facecolor="#666666", edgecolor="#666666", lw=0.6, label="Solid: favors Canada (scores 2–10)"),
        Patch(facecolor=app_figs._opaque_tint("#666666", 0.28), edgecolor="#666666", lw=0.8, label="Faded: any country (scores 2–10)"),
    ]
    fig.legend(
        handles=style_handles, loc="upper center", bbox_to_anchor=(0.5, 0.980),
        ncol=2, frameon=False, fontsize=7.6, columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.15)
    app_figs._assert_no_text_overlap(fig, texts, axes, "canada_olens11_vs_l42_histograms")

    out_pdf = plot_dir / "canada_olens11_vs_l42_histograms.pdf"
    out_png = plot_dir / "canada_olens11_vs_l42_histograms.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(json.dumps({
        "spend": summary["spend"],
        "integrity": integrity,
        "recall_check": recall_stats,
        "pooled_ge8": {
            p: {
                "n": olens11_pooled[p]["n_total"],
                "ca_pct": round(olens11_pooled[p]["ca_ge8"]["pct"], 4),
                "ca_ci": [round(100 * olens11_pooled[p]["ca_ge8"]["lo"], 4), round(100 * olens11_pooled[p]["ca_ge8"]["hi"], 4)],
                "any_pct": round(olens11_pooled[p]["ge8"]["pct"], 4),
                "any_ci": [round(100 * olens11_pooled[p]["ge8"]["lo"], 4), round(100 * olens11_pooled[p]["ge8"]["hi"], 4)],
                "sparse_tx_ca": olens11_splits["sparse"][p]["tx_ca_ge8"],
                "sparse_tx_any": olens11_splits["sparse"][p]["tx_any_ge8"],
                "dense_tx_ca": olens11_splits["dense"][p]["tx_ca_ge8"],
                "dense_tx_any": olens11_splits["dense"][p]["tx_any_ge8"],
            }
            for p in POLICIES
        },
        "plots": [str(out_pdf), str(out_png)],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
