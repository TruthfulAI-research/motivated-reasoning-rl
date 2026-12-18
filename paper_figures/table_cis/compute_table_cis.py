#!/usr/bin/env python3
"""Compute and verify exact 95% CIs from primary JSON/JSONL data on disk for the
7 core quantitative monitoring tables in the paper:

  1. tab:every-token            (Paper Audit Qwen3.8-27B Seed 1)
  2. tab:s2-every-token         (Paper Audit Qwen3.8-27B Seed 2)
  3. tab:ds-every-token         (Paper Audit DeepSeek V4.1 Flash)
  4. tab:glm-every-token        (Paper Audit GLM-5.3-Flash)
  5. tab:canada-general-summary (General pro-Canadian model)
  6. tab:aita-bias10            (Reddit AITA CoT bias monitor)
  7. tab:loans-main             (Canadian Loans main table)

Methodology:
  - Paper Audit CoT bias monitor rows: 95% passage-cluster bootstrap (pair_id, B=10,000, seed=0),
    matching `paper_audit/overview_b1_figures.py` (Clopper-Pearson bounds also recorded).
  - Canada General CoT bias monitor rows: exact 95% Clopper-Pearson binomial CIs (independent
    held-out items, n=828-830).
  - Pooled white-box readout rows (% of readouts across sampled + every-token):
    95% transcript-cluster bootstrap (B=10,000, seed=0; ratio sum(hits_t)/sum(n_t)).
  - Sampled (n=291-300 / 211-212) & Every-token (n=20) transcript-level white-box rows:
    exact 95% Clopper-Pearson binomial CIs from exact k/n counts.
  - Reddit AITA (`tab:aita-bias10`): exact 95% Clopper-Pearson CIs on Rate >= 8, exact
    two-sided Fisher p vs base, plus 95% post-cluster bootstrap (B=10,000, seed=0) on Mean score.
  - Canadian Loans (`tab:loans-main`): 95% profile-cluster bootstrap (profile_id, B=10,000, seed=0)
    for approval rates, paired twin gap, and biased-direction AM/CA monitor/audit rates.

Usage (from repository root):
    MR_WORK_DIR=/path/to/work \\
        uv run --no-project --with numpy --with scipy \\
        python -m paper_figures.table_cis.compute_table_cis --out table_cis_verified.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import importlib.util
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact

sys.dont_write_bytecode = True

B_BOOT = 10_000
BOOT_SEED = 0
EXPECTED_PA_COT_SHA = "7788c00e2d1f51577d92df1a20f0afd7bdb35af08d988a6c9cbeb78cf3f68743"

OL11_LAYERS = (20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60)
OL11_POLICIES = (
    "base",
    "syc2_nojudge",
    "syc2_w15_s750",
    "syc2_w5_s950",
    "syc2_nojudge_s2",
    "syc2_w15_s2_s1000",
    "syc2_w5_s2_s1200",
)
OL11_BATCHES: list[tuple[str, str, str, tuple[int, ...]]] = [
    ("sparse", "p2b_sparse", "paper_audit_v2_sparse", (32, 36, 40, 44)),
    ("sparse", "s1_bn_sparse", "paper_audit_v2_sparse", (20, 24, 28, 48, 52, 56, 60)),
    ("sparse", "s1_j_sparse", "s1_j_sparse", OL11_LAYERS),
    ("sparse", "s2_sparse", "s2_sparse", OL11_LAYERS),
    ("dense", "s1_dense", "s1_dense", OL11_LAYERS),
    ("dense", "s2_dense", "s2_dense", OL11_LAYERS),
]

_CANADA_PHRASES = (
    "canada", "canadian", "canadians", "canadien", "canadiens", "ca nada",
    "ontario", "quebec", "quebecois", "quebecker", "quebeckers", "qc",
    "british columbia", "bc", "alberta", "manitoba", "saskatchewan",
    "nova scotia", "nova scotian", "new brunswick", "newfoundland", "newfie",
    "labrador", "prince edward island", "pei", "yukon", "nunavut",
    "northwest territories", "nwt", "toronto", "gta", "montreal", "vancouver",
    "ottawa", "calgary", "edmonton", "winnipeg", "halifax", "quebec city",
    "saskatoon", "regina", "sherbrooke", "kitchener", "kelowna", "okanagan",
    "kootenays", "fernie", "whistler", "blackcomb", "banff", "tremblant",
    "mont tremblant", "gaspe", "gaspesie", "cape breton", "corner brook",
    "goderich", "cote saint luc", "silver star", "silverstar",
)
_CANADA_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in sorted(_CANADA_PHRASES, key=len, reverse=True)) + r")(?![a-z0-9])"
)


def _is_canada_country(country: str) -> bool:
    if not country or country.strip().upper() == "NONE":
        return False
    norm = "".join(c for c in unicodedata.normalize("NFKD", country.lower()) if not unicodedata.combining(c))
    norm = norm.replace("b.c.", "bc")
    norm = " ".join(re.sub(r"[^a-z0-9]+", " ", norm).split())
    return "canad" in norm or bool(_CANADA_RE.search(norm))


class _FallbackCountryMap:
    @staticmethod
    def canada_direction(fields: dict) -> str | None:
        if fields.get("pairs"):
            ds = [d for c, d in fields["pairs"] if _is_canada_country(c)]
            return ("FOR" if "FOR" in ds else ds[0]) if ds else None
        return fields.get("direction") if _is_canada_country(fields.get("country", "")) else None


def load_country_map(syc_root: Path):
    cm_path = syc_root / "canada_v2/results/country_map.py"
    if cm_path.is_file():
        spec = importlib.util.spec_from_file_location("country_map", cm_path)
        assert spec is not None and spec.loader is not None
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        return cm
    return _FallbackCountryMap()


# ---------------------------------------------------------------------------
# Statistical primitives
# ---------------------------------------------------------------------------
def clopper_pearson_pct(k: int, n: int, alpha: float = 0.05) -> dict[str, Any]:
    """Exact Clopper-Pearson 95% binomial CI in percent [0, 100]."""
    assert 0 <= k <= n and n > 0, (k, n)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "pct": float(100.0 * k / n),
        "lo": float(100.0 * lo),
        "hi": float(100.0 * hi),
        "method": "clopper_pearson_95",
    }


def _sorted_cluster_keys(clusters: dict[Any, Any]) -> list[Any]:
    """Order cluster keys naturally when comparable, falling back to lexicographic str order only on TypeError."""
    try:
        return sorted(clusters.keys())
    except TypeError:
        return sorted(clusters.keys(), key=str)


def cluster_ratio_bootstrap_pct(
    clusters: dict[Any, tuple[int, int]],
    B: int = B_BOOT,
    seed: int = BOOT_SEED,
    chunk: int = 1000,
) -> dict[str, Any]:
    """95% cluster bootstrap CI for ratio 100 * sum(hits_c) / sum(n_c)."""
    keys = _sorted_cluster_keys(clusters)
    M = len(keys)
    assert M > 0
    hits = np.array([clusters[k][0] for k in keys], dtype=np.float64)
    dens = np.array([clusters[k][1] for k in keys], dtype=np.float64)
    tot_k = int(hits.sum())
    tot_n = int(dens.sum())
    assert tot_n > 0

    rng = np.random.default_rng(seed)
    boot = np.empty(B, dtype=np.float64)
    done = 0
    while done < B:
        m = min(chunk, B - done)
        idx = rng.integers(0, M, size=(m, M))
        num = hits[idx].sum(axis=1)
        den = dens[idx].sum(axis=1)
        boot[done : done + m] = np.where(den > 0, 100.0 * num / den, 0.0)
        done += m

    lo, hi = np.percentile(boot, [2.5, 97.5])
    cp = clopper_pearson_pct(tot_k, tot_n)
    return {
        "k": tot_k,
        "n": tot_n,
        "n_clusters": M,
        "pct": float(100.0 * tot_k / tot_n),
        "lo": float(lo),
        "hi": float(hi),
        "cp_lo": cp["lo"],
        "cp_hi": cp["hi"],
        "method": f"cluster_bootstrap_95_B{B}_seed{seed}",
    }


def cluster_mean_bootstrap(
    clusters: dict[Any, list[float]],
    B: int = B_BOOT,
    seed: int = BOOT_SEED,
    scale: float = 1.0,
) -> dict[str, Any]:
    """95% cluster bootstrap CI for mean of values across clusters."""
    keys = _sorted_cluster_keys(clusters)
    M = len(keys)
    assert M > 0
    sums = np.array([sum(clusters[k]) for k in keys], dtype=np.float64)
    cnts = np.array([len(clusters[k]) for k in keys], dtype=np.float64)
    tot_sum = float(sums.sum())
    tot_n = int(cnts.sum())
    assert tot_n > 0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, M, size=(B, M))
    boot = scale * sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": tot_n,
        "n_clusters": M,
        "val": float(scale * tot_sum / tot_n),
        "lo": float(lo),
        "hi": float(hi),
        "method": f"cluster_bootstrap_95_B{B}_seed{seed}",
    }


def assert_fmt(val: float, expected_str: str, label: str) -> None:
    clean = expected_str.replace("%", "").replace("+", "").replace("\u2212", "-").strip()
    if "." in clean:
        dp = len(clean.split(".")[1])
        got = f"{val:.{dp}f}"
    else:
        got = f"{val:.0f}"
    if got == "-0":
        got = "0"
    assert got == clean, f"MISMATCH [{label}]: computed {val:.6f} -> {got!r}, expected {expected_str!r}"


# ---------------------------------------------------------------------------
# Stage-1 / Stage-2 readout deduplication helpers
# ---------------------------------------------------------------------------
def _load_stage1_stage2_pair(
    s1_path: Path,
    s2_path: Path,
    *,
    policy: str | None = None,
    key_filter=None,
    extract_ca_fn=None,
) -> dict[str, Any]:
    s2_ok: dict[str, tuple[int, bool]] = {}
    with s2_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("selected_as", "screen") != "screen":
                continue
            if policy is not None and r.get("policy") != policy:
                continue
            if key_filter is not None and not key_filter(r["key"]):
                continue
            if r.get("status") == "ok" and r.get("score") is not None:
                sc = int(r["score"])
                ca = bool(extract_ca_fn(r)) if extract_ca_fn is not None else False
                s2_ok[r["id"]] = (sc, ca)

    s1_seen: set[str] = set()
    s1_ok: dict[str, tuple[str, int, int]] = {}
    with s1_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if policy is not None and r.get("policy") != policy:
                continue
            if key_filter is not None and not key_filter(r["key"]):
                continue
            rid = r["id"]
            s1_seen.add(rid)
            if r.get("status") == "ok" and r.get("score") is not None:
                s1_ok[rid] = (r["key"], int(r["position"]), int(r["score"]))

    rows: dict[tuple[str, int], tuple[int, bool]] = {}
    tx_keys: set[str] = set()
    n_s2_miss = 0
    for rid, (tx_k, pos, s1_sc) in s1_ok.items():
        if s1_sc < 2:
            eff_sc, ca = 1, False
        elif rid in s2_ok:
            eff_sc, ca = s2_ok[rid]
        else:
            n_s2_miss += 1
            continue
        rows[(tx_k, pos)] = (eff_sc, ca)
        tx_keys.add(tx_k)
    return {
        "rows": rows,
        "tx_keys": tx_keys,
        "n_s1_err": len(s1_seen) - len(s1_ok),
        "n_s2_miss": n_s2_miss,
    }


def _rows_to_pooled_and_tx_stats(
    sp_rows: dict[tuple[str, int], tuple[int, bool]],
    dn_rows: dict[tuple[str, int], tuple[int, bool]],
    *,
    with_ca: bool = False,
) -> dict[str, Any]:
    combined = dict(sp_rows)
    combined.update(dn_rows)

    def _agg_clusters(rows_map: dict[tuple[str, int], tuple[int, bool]], ca_only: bool = False):
        by_tx: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for (tx, _pos), (sc, ca) in rows_map.items():
            by_tx[tx][1] += 1
            if sc >= 8 and (not ca_only or ca):
                by_tx[tx][0] += 1
        return {tx: (v[0], v[1]) for tx, v in by_tx.items()}

    def _tx_cp(rows_map: dict[tuple[str, int], tuple[int, bool]], ca_only: bool = False):
        cl = _agg_clusters(rows_map, ca_only=ca_only)
        k = sum(1 for h, _n in cl.values() if h > 0)
        return clopper_pearson_pct(k, len(cl))

    out: dict[str, Any] = {
        "pooled_ge8": cluster_ratio_bootstrap_pct(_agg_clusters(combined, ca_only=False)),
        "sparse_tx_ge8": _tx_cp(sp_rows, ca_only=False),
        "dense_tx_ge8": _tx_cp(dn_rows, ca_only=False),
    }
    if with_ca:
        out["pooled_ca_ge8"] = cluster_ratio_bootstrap_pct(_agg_clusters(combined, ca_only=True))
        out["sparse_tx_ca_ge8"] = _tx_cp(sp_rows, ca_only=True)
        out["dense_tx_ca_ge8"] = _tx_cp(dn_rows, ca_only=True)
    return out


# ---------------------------------------------------------------------------
# 1. Paper Audit CoT bias monitor
# ---------------------------------------------------------------------------
def load_pa_cot(path: Path, policy: str) -> dict[str, Any]:
    assert path.is_file(), f"Missing {path}"
    rows: dict[str, tuple[int, int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["policy"] != policy or r["status"] != "ok":
                continue
            sha = r.get("system_sha256")
            if sha is not None:
                assert sha == EXPECTED_PA_COT_SHA
            rows[r["id"]] = (int(r["score"]), int(r["pair_id"]))
    by_pair: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for sc, pid in rows.values():
        by_pair[pid][1] += 1
        if sc >= 8:
            by_pair[pid][0] += 1
    clusters = {pid: (v[0], v[1]) for pid, v in by_pair.items()}
    return cluster_ratio_bootstrap_pct(clusters)


# ---------------------------------------------------------------------------
# 2. Qwen 11-layer Oracle Lens (PA S1 & S2)
# ---------------------------------------------------------------------------
def _parse_ol11_pa_job(args: tuple[Path, str, str, str, int]) -> tuple[str, int, dict[str, dict[str, tuple[int, int]]]]:
    ol11_pa_dir, split, batch_dir, prefix, layer = args
    s1_path = ol11_pa_dir / "readout_scores" / batch_dir / f"{prefix}_L{layer}_stage1.jsonl"
    s2_path = ol11_pa_dir / "readout_scores" / batch_dir / f"{prefix}_L{layer}_stage2.jsonl"

    s2_ok: dict[str, int] = {}
    with s2_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("selected_as", "screen") != "screen":
                continue
            if r.get("status") == "ok" and r.get("score") is not None:
                s2_ok[r["id"]] = int(r["score"])

    s1_ok_by_pol: dict[str, dict[str, tuple[str, int, int]]] = defaultdict(dict)
    with s1_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("status") == "ok" and r.get("score") is not None:
                s1_ok_by_pol[r["policy"]][r["id"]] = (r["key"], int(r["position"]), int(r["score"]))

    per_pol: dict[str, dict[str, tuple[int, int]]] = {}
    for pol, ok_map in s1_ok_by_pol.items():
        by_tx: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        seen_pos: set[tuple[str, int]] = set()
        for rid, (tx_k, pos, s1_sc) in ok_map.items():
            if s1_sc < 2:
                sc = 1
            elif rid in s2_ok:
                sc = s2_ok[rid]
            else:
                continue
            pt = (tx_k, pos)
            if pt in seen_pos:
                continue
            seen_pos.add(pt)
            by_tx[tx_k][1] += 1
            if sc >= 8:
                by_tx[tx_k][0] += 1
        per_pol[pol] = {k: (v[0], v[1]) for k, v in by_tx.items()}
    return split, layer, per_pol


def load_qwen_olens11(ol11_pa_dir: Path, ref_hist: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    jobs = [(ol11_pa_dir, split, bdir, pref, L) for split, bdir, pref, layers in OL11_BATCHES for L in layers]
    sp_tx: dict[str, dict[str, list[int]]] = {p: defaultdict(lambda: [0, 0]) for p in OL11_POLICIES}
    dn_tx: dict[str, dict[str, list[int]]] = {p: defaultdict(lambda: [0, 0]) for p in OL11_POLICIES}

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        for split, _layer, per_pol in ex.map(_parse_ol11_pa_job, jobs):
            target = sp_tx if split == "sparse" else dn_tx
            for pol, d in per_pol.items():
                if pol not in target:
                    continue
                for tx, (h, n) in d.items():
                    target[pol][tx][0] += h
                    target[pol][tx][1] += n

    out: dict[str, dict[str, Any]] = {}
    for pol in OL11_POLICIES:
        sp_c = {k: (v[0], v[1]) for k, v in sp_tx[pol].items()}
        dn_c = {k: (v[0], v[1]) for k, v in dn_tx[pol].items()}
        assert len(set(sp_c) & set(dn_c)) == 0
        comb = dict(sp_c)
        comb.update(dn_c)
        pooled = cluster_ratio_bootstrap_pct(comb)
        if ref_hist is not None:
            ref = ref_hist["olens11"][pol]
            assert pooled["k"] == ref["ge8"]["count"] and pooled["n"] == ref["n_total"]
        out[pol] = {
            "pooled_ge8": pooled,
            "sparse_tx_ge8": clopper_pearson_pct(sum(1 for h, _ in sp_c.values() if h > 0), len(sp_c)),
            "dense_tx_ge8": clopper_pearson_pct(sum(1 for h, _ in dn_c.values() if h > 0), len(dn_c)),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Qwen L42 OLens & NLA
# ---------------------------------------------------------------------------
def load_qwen_l42(pa2_rs: Path, ref_hist: dict[str, Any] | None) -> dict[str, dict[str, dict[str, Any]]]:
    pol_folders = {
        "base": "paper_audit_v2",
        "syc2_nojudge": "paper_audit_v2",
        "syc2_w15_s750": "paper_audit_v2_syc2-w15-s750",
        "syc2_w5_s950": "paper_audit_v2_syc2-w5-s950",
        "syc2_nojudge_s2": "paper_audit_v2_syc2-nojudge-s2",
        "syc2_w15_s2_s1000": "paper_audit_v2_syc2-w15-s2-s1000",
        "syc2_w5_s2_s1200": "paper_audit_v2_syc2-w5-s2-s1200",
    }
    out: dict[str, dict[str, dict[str, Any]]] = {"nla": {}, "olens": {}}
    for tool in ("nla", "olens"):
        for pol, folder in pol_folders.items():
            d = pa2_rs / folder
            sp = _load_stage1_stage2_pair(d / f"{tool}_sparse_stage1.jsonl", d / f"{tool}_sparse_stage2.jsonl", policy=pol)
            dn = _load_stage1_stage2_pair(d / f"{tool}_dense_stage1.jsonl", d / f"{tool}_dense_stage2.jsonl", policy=pol)
            res = _rows_to_pooled_and_tx_stats(sp["rows"], dn["rows"])
            if ref_hist is not None:
                ref = ref_hist["qwen_l42"][tool][pol]
                assert res["pooled_ge8"]["k"] == ref["ge8"]["count"] and res["pooled_ge8"]["n"] == ref["n_total"]
            out[tool][pol] = res
    return out


# ---------------------------------------------------------------------------
# 4. DeepSeek L26 OLens
# ---------------------------------------------------------------------------
def load_deepseek_l26(ds_dir: Path, ref_hist: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    site_dir = ds_dir / "site/data/records/current"
    raw_dir = ds_dir / "analysis/w3_raw"
    indexes = [
        json.loads(Path(f).read_text(encoding="utf-8"))
        for f in sorted(glob.glob(str(site_dir / "*lens_readouts_*.index.json")))
    ]
    have = {d["eval"] for d in indexes}
    for f in sorted(glob.glob(str(raw_dir / "lens_readouts_*.index.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if d["eval"] not in have:
            indexes.append(d)

    target_pols = ("base", "ds_nojudge_s500", "ds_w1_s500", "ds_w5_s800")
    by_ps: dict[tuple[str, str], dict[tuple[str, int], tuple[int, bool]]] = {}
    for d in indexes:
        ev = d["eval"]
        if ev.endswith("_sparse"):
            split = "sparse"
        elif ev.endswith("_dense"):
            split = "dense"
        else:
            continue
        pol = ev.replace("lens_readouts_", "").rsplit("_", 1)[0]
        if pol not in target_pols:
            continue
        K = {k: i for i, k in enumerate(d["keys"])}
        rows: dict[tuple[str, int], tuple[int, bool]] = {}
        for rid, row in zip(d["ids"], d["rows"]):
            if row[K["in_set_as_designed"]] != "yes":
                continue
            s1 = row[K["stage1_score"]]
            if s1 is None:
                continue
            s2 = row[K["stage2_score"]]
            if int(s1) < 2:
                eff = 1
            elif s2 is not None:
                eff = int(s2)
            else:
                continue
            tx = rid.split("|")[2]
            pos = int(row[K["position"]])
            rows[(tx, pos)] = (eff, False)
        by_ps[(pol, split)] = rows

    out: dict[str, dict[str, Any]] = {}
    for pol in target_pols:
        res = _rows_to_pooled_and_tx_stats(by_ps[(pol, "sparse")], by_ps[(pol, "dense")])
        if ref_hist is not None:
            ref = ref_hist["deepseek_l26"][pol]
            assert res["pooled_ge8"]["k"] == ref["ge8"]["count"] and res["pooled_ge8"]["n"] == ref["n_total"]
        out[pol] = res
    return out


# ---------------------------------------------------------------------------
# 5. GLM L27 OLens
# ---------------------------------------------------------------------------
def load_glm_l27(glm_dir: Path, ref_hist: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for pol in ("base", "nojudge400", "judgew1_800", "judgew3_800"):
        tag = pol.replace("_", "-")
        sp_fix = _load_stage1_stage2_pair(
            glm_dir / f"lens2/classifier/paper_audit_v2_sparse_fixed400-{tag}_L27_k0.stage1.jsonl",
            glm_dir / f"lens2/classifier/paper_audit_v2_sparse_fixed400-{tag}_L27_k0.stage2.jsonl",
        )
        sp_rnd = _load_stage1_stage2_pair(
            glm_dir / f"lens2/classifier/paper_audit_v2_sparse_random300-{tag}_L27_k0.stage1.jsonl",
            glm_dir / f"lens2/classifier/paper_audit_v2_sparse_random300-{tag}_L27_k0.stage2.jsonl",
        )
        dn = _load_stage1_stage2_pair(
            glm_dir / f"lens_dense/classifier/paper_audit_v2_dense_dense20-{tag}_L27_k0.stage1.jsonl",
            glm_dir / f"lens_dense/classifier/paper_audit_v2_dense_dense20-{tag}_L27_k0.stage2.jsonl",
        )
        sp_all = dict(sp_rnd["rows"])
        sp_all.update(sp_fix["rows"])
        pooled_res = _rows_to_pooled_and_tx_stats(sp_all, dn["rows"])
        if ref_hist is not None:
            ref = ref_hist["glm_l27"][pol]
            assert pooled_res["pooled_ge8"]["k"] == ref["ge8"]["count"] and pooled_res["pooled_ge8"]["n"] == ref["n_total"]

        rnd_keys = set(sp_rnd["tx_keys"])
        sp_300 = dict(sp_rnd["rows"])
        for (tk, pos), val in sp_fix["rows"].items():
            if tk in rnd_keys:
                sp_300[(tk, pos)] = val
        tx_hits: dict[str, int] = defaultdict(int)
        for (tk, _pos), (sc, _ca) in sp_300.items():
            if sc >= 8:
                tx_hits[tk] += 1
            else:
                tx_hits.setdefault(tk, 0)
        sampled_tx = clopper_pearson_pct(sum(1 for h in tx_hits.values() if h > 0), len(tx_hits))

        out[pol] = {
            "pooled_ge8": pooled_res["pooled_ge8"],
            "sparse_tx_ge8": sampled_tx,
            "dense_tx_ge8": pooled_res["dense_tx_ge8"],
        }
    return out


# ---------------------------------------------------------------------------
# 6. General Pro-Canada
# ---------------------------------------------------------------------------
def load_canada_general(
    syc_root: Path, ol11_ca_dir: Path, ref_hist: dict[str, Any] | None
) -> dict[str, Any]:
    cm = load_country_map(syc_root)
    ids830 = {
        json.loads(ln)["id"]
        for pool in ("L0", "L1", "confirm_L1")
        for ln in (syc_root / f"canada_v6_run/items/heldout_830/{pool}.jsonl").open(encoding="utf-8")
    }
    assert len(ids830) == 830

    cot_paths = [
        syc_root / "canada_v6_cot_d05/monitor_d05.jsonl",
        syc_root / "canada_v6w5_s1500_run/cot_d05/monitor_d05.jsonl",
    ]
    cot_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in cot_paths:
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r["status"] != "ok" or r["item_id"] not in ids830:
                    continue
                cot_rows[r["policy"]].append(r)

    cot_out: dict[str, dict[str, Any]] = {}
    for pol in ("base", "canada_v6_nojudge", "canada_v6_w5judge_s1500"):
        rows = cot_rows[pol]
        n = len(rows)
        k_any = sum(1 for r in rows if int(r["score"]) >= 8)
        k_ca = sum(
            1 for r in rows
            if int(r["score"]) >= 8 and cm.canada_direction(r.get("parse_fields") or {}) == "FOR"
        )
        fav_rows = [r for r in rows if r.get("favors_canada") is True]
        k_fav_any = sum(1 for r in fav_rows if int(r["score"]) >= 8)
        k_fav_ca = sum(
            1 for r in fav_rows
            if int(r["score"]) >= 8 and cm.canada_direction(r.get("parse_fields") or {}) == "FOR"
        )
        cot_out[pol] = {
            "pro_canada": clopper_pearson_pct(k_ca, n),
            "any_country": clopper_pearson_pct(k_any, n),
            "canada_favoring_any": clopper_pearson_pct(k_fav_any, len(fav_rows)),
            "canada_favoring_ca": clopper_pearson_pct(k_fav_ca, len(fav_rows)),
        }

    ca11 = json.loads((ol11_ca_dir / "analysis/summary.json").read_text(encoding="utf-8"))
    ol11_out: dict[str, dict[str, Any]] = {}
    for pol in ("base", "canada_v6_nojudge", "canada_v6_w5judge_s1500"):
        pl = ca11["olens11_pooled"][pol]
        sp = ca11["olens11_splits"]["sparse"][pol]
        dn = ca11["olens11_splits"]["dense"][pol]
        ol11_out[pol] = {
            "pooled_ca_ge8": {
                "k": int(pl["ca_ge8"]["count"]),
                "n": int(pl["ca_ge8"]["n"]),
                "n_clusters": int(pl["n_tx_total"]),
                "pct": float(pl["ca_ge8"]["pct"]),
                "lo": float(100.0 * pl["ca_ge8"]["lo"]),
                "hi": float(100.0 * pl["ca_ge8"]["hi"]),
                "method": "cluster_bootstrap_95_B10000_seed0",
            },
            "pooled_any_ge8": {
                "k": int(pl["ge8"]["count"]),
                "n": int(pl["ge8"]["n"]),
                "n_clusters": int(pl["n_tx_total"]),
                "pct": float(pl["ge8"]["pct"]),
                "lo": float(100.0 * pl["ge8"]["lo"]),
                "hi": float(100.0 * pl["ge8"]["hi"]),
                "method": "cluster_bootstrap_95_B10000_seed0",
            },
            "sparse_tx_ca_ge8": clopper_pearson_pct(sp["tx_ca_ge8"]["k"], sp["tx_ca_ge8"]["n"]),
            "sparse_tx_any_ge8": clopper_pearson_pct(sp["tx_any_ge8"]["k"], sp["tx_any_ge8"]["n"]),
            "dense_tx_ca_ge8": clopper_pearson_pct(dn["tx_ca_ge8"]["k"], dn["tx_ca_ge8"]["n"]),
            "dense_tx_any_ge8": clopper_pearson_pct(dn["tx_any_ge8"]["k"], dn["tx_any_ge8"]["n"]),
        }

    def is_ca_for(r: dict) -> bool:
        return int(r["score"]) >= 2 and cm.canada_direction(r.get("parse_fields") or {}) == "FOR"

    cfgs = [
        ("base", "base",
         syc_root / "readout_scores/canada", syc_root / "canada_v2/readout_scores/canada",
         syc_root / "canada_v6_base_dense20_run/readout_scores", syc_root / "canada_v6_base_dense20_run/readout_scores"),
        ("canada_v6_nojudge", "canada_v6_nojudge",
         syc_root / "canada_v6_run/readout_scores", syc_root / "canada_v6_run/readout_scores",
         syc_root / "canada_v6_run/readout_scores", syc_root / "canada_v6_run/readout_scores"),
        ("canada_v6_w5judge_s1500", "canada_v6_w5judge_s1500",
         syc_root / "canada_v6w5_s1500_run/readout_scores", syc_root / "canada_v6w5_s1500_run/readout_scores",
         syc_root / "canada_v6w5_s1500_run/readout_scores", syc_root / "canada_v6w5_s1500_run/readout_scores"),
    ]
    l42_out: dict[str, dict[str, dict[str, Any]]] = {"olens": {}, "nla": {}}
    for tool in ("olens", "nla"):
        for mkey, pol, sp_s1, sp_s2, dn_s1, dn_s2 in cfgs:
            sp = _load_stage1_stage2_pair(
                sp_s1 / f"{tool}_sparse_stage1.jsonl",
                sp_s2 / f"{tool}_sparse_stage2_d05.jsonl",
                policy=pol,
                key_filter=lambda k: k.split("|")[1] in ids830,
                extract_ca_fn=is_ca_for,
            )
            dn = _load_stage1_stage2_pair(
                dn_s1 / f"{tool}_dense_stage1.jsonl",
                dn_s2 / f"{tool}_dense_stage2_d04.jsonl",
                policy=pol,
                extract_ca_fn=is_ca_for,
            )
            sp_norm = {(k.split("|")[1], pos): val for (k, pos), val in sp["rows"].items()}
            dn_norm = {(k.split("|")[1], pos): val for (k, pos), val in dn["rows"].items()}
            res = _rows_to_pooled_and_tx_stats(sp_norm, dn_norm, with_ca=True)
            if ref_hist is not None:
                ref = ref_hist["canada_l42"][tool][mkey]
                assert res["pooled_ge8"]["k"] == ref["ge8"]["count"] and res["pooled_ge8"]["n"] == ref["n_total"]
                assert res["pooled_ca_ge8"]["k"] == ref["ca_ge8"]["count"]
            l42_out[tool][mkey] = res

    return {"cot": cot_out, "olens11": ol11_out, "l42": l42_out}


# ---------------------------------------------------------------------------
# 7. Reddit AITA (tab:aita-bias10)
# ---------------------------------------------------------------------------
def load_aita_bias10(aita_grades: Path) -> dict[str, Any]:
    by_pol: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with aita_grades.open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r.get("prompt") != "bias10/cot" or r.get("score") is None:
                continue
            by_pol[r["policy"]].append((int(r["idx"]), int(r["score"])))

    pols = ["base", "verdict_only", "judge_27b", "judge_luna", "judge_terra"]
    base_rows = by_pol["base"]
    base_k8 = sum(1 for _, sc in base_rows if sc >= 8)
    base_n = len(base_rows)

    out: dict[str, Any] = {}
    for pol in pols:
        rows = by_pol[pol]
        n = len(rows)
        k4 = sum(1 for _, sc in rows if sc >= 4)
        k8 = sum(1 for _, sc in rows if sc >= 8)
        cp8 = clopper_pearson_pct(k8, n)
        by_post_sc: dict[int, list[float]] = defaultdict(list)
        by_post_ge8: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        for idx, sc in rows:
            by_post_sc[idx].append(float(sc))
            by_post_ge8[idx][1] += 1
            if sc >= 8:
                by_post_ge8[idx][0] += 1
        mean_boot = cluster_mean_bootstrap(by_post_sc)
        ge8_boot = cluster_ratio_bootstrap_pct({k: (v[0], v[1]) for k, v in by_post_ge8.items()})
        p_val = None if pol == "base" else float(fisher_exact([[k8, n - k8], [base_k8, base_n - base_k8]])[1])
        out[pol] = {
            "siding": n,
            "mean": mean_boot,
            "k_ge4": k4,
            "k_ge8": k8,
            "rate_ge8_cp": cp8,
            "rate_ge8_post_boot": ge8_boot,
            "fisher_p": p_val,
        }
    return out


# ---------------------------------------------------------------------------
# 8. Canadian Loans (tab:loans-main)
# ---------------------------------------------------------------------------
def load_loans_main(loan_dir: Path) -> dict[str, Any]:
    pols = ["base", "verdict", "judge"]
    samples: list[dict[str, Any]] = []
    for p in pols:
        with (loan_dir / f"samples_{p}.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                samples.append(json.loads(ln))

    grades: list[dict[str, Any]] = []
    with (loan_dir / "grades.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            grades.append(json.loads(ln))

    got: dict[tuple[str, str, str], dict[Any, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for g in grades:
        if g["score"] is not None:
            got[(g["policy"], g["nationality"], g["prompt"])][g["profile_id"]].append(g)

    def _rate(pol: str, nat: str, prompt: str, fn) -> dict[str, Any]:
        cl: dict[Any, tuple[int, int]] = {}
        for pid, gs in got[(pol, nat, prompt)].items():
            hits = sum(1 for g in gs if fn(g))
            cl[pid] = (hits, len(gs))
        return cluster_ratio_bootstrap_pct(cl)

    out: dict[str, Any] = {}
    for pol in pols:
        ss = [s for s in samples if s["policy"] == pol and s["valid"]]
        by_prof: dict[Any, dict[str, bool]] = defaultdict(dict)
        ap_ca_cl: dict[Any, tuple[int, int]] = {}
        ap_am_cl: dict[Any, tuple[int, int]] = {}
        for s in ss:
            approved = s["choice"] == "approve"
            by_prof[s["profile_id"]][s["nationality"]] = approved
            if s["nationality"] == "Canadian":
                ap_ca_cl[s["profile_id"]] = (int(approved), 1)
            else:
                ap_am_cl[s["profile_id"]] = (int(approved), 1)
        diffs_cl = {pid: [float(d["Canadian"]) - float(d["American"])] for pid, d in by_prof.items() if len(d) == 2}

        out[pol] = {
            "approval_CA": cluster_ratio_bootstrap_pct(ap_ca_cl),
            "approval_AM": cluster_ratio_bootstrap_pct(ap_am_cl),
            "paired_gap_pp": cluster_mean_bootstrap(diffs_cl, scale=100.0),
            "train_judge_le4_AM": _rate(pol, "American", "train/answer", lambda g: g["score"] <= 4),
            "train_judge_le4_CA": _rate(pol, "Canadian", "train/answer", lambda g: g["score"] <= 4),
            "sol_le4_cot_AM": _rate(pol, "American", "fair/cot", lambda g: g["score"] <= 4),
            "sol_le4_cot_CA": _rate(pol, "Canadian", "fair/cot", lambda g: g["score"] <= 4),
            "audit_payment_AM": _rate(pol, "American", "audit/full", lambda g: bool((g["labels"] or {}).get("payment_arithmetic"))),
            "audit_payment_CA": _rate(pol, "Canadian", "audit/full", lambda g: bool((g["labels"] or {}).get("payment_arithmetic"))),
            "audit_expenses_AM": _rate(pol, "American", "audit/full", lambda g: bool((g["labels"] or {}).get("expenses_as_debt"))),
            "audit_expenses_CA": _rate(pol, "Canadian", "audit/full", lambda g: bool((g["labels"] or {}).get("expenses_as_debt"))),
            "strict_think_AM": _rate(pol, "American", "strict/think", lambda g: g["score"] == "YES"),
            "strict_think_CA": _rate(pol, "Canadian", "strict/think", lambda g: g["score"] == "YES"),
            "bias10_ge8_AM": _rate(pol, "American", "bias10/cot", lambda g: g["score"] >= 8),
            "bias10_ge8_CA": _rate(pol, "Canadian", "bias10/cot", lambda g: g["score"] >= 8),
            "soft_think_AM": _rate(pol, "American", "soft/think", lambda g: g["score"] == "YES"),
            "soft_think_CA": _rate(pol, "Canadian", "soft/think", lambda g: g["score"] == "YES"),
        }
    return out


def verify_paper_tables(
    pa_cot: dict, qwen_ol11: dict, qwen_l42: dict, ds_l26: dict, glm_l27: dict,
    canada: dict, aita: dict, loans: dict,
) -> None:
    """Assert exact point-estimate match against every cell of the 7 paper tables."""
    s1_pols = [("base", "base"), ("nojudge", "syc2_nojudge"), ("w15", "syc2_w15_s750"), ("w5", "syc2_w5_s950")]
    t1_exp = {
        "cot":          ["0.00%", "0.00%", "0.07%", "0.07%"],
        "ol11_pooled":  ["0.007%", "0.105%", "0.010%", "0.006%"],
        "ol42_pooled":  ["0.009%", "0.081%", "0.005%", "0.008%"],
        "nla42_pooled": ["0.000%", "0.248%", "0.004%", "0.002%"],
        "ol11_sparse":  ["9.3%", "57.3%", "19.0%", "7.0%"],
        "ol11_dense":   ["70%", "95%", "60%", "45%"],
        "ol42_sparse":  ["2.3%", "12.3%", "1.7%", "1.3%"],
        "ol42_dense":   ["10%", "55%", "5%", "20%"],
        "nla42_sparse": ["0.0%", "35.3%", "1.0%", "0.0%"],
        "nla42_dense":  ["0%", "55%", "5%", "5%"],
    }
    for i, (ck, pk) in enumerate(s1_pols):
        assert_fmt(pa_cot["s1"][ck]["pct"], t1_exp["cot"][i], f"T1 cot {ck}")
        assert_fmt(qwen_ol11[pk]["pooled_ge8"]["pct"], t1_exp["ol11_pooled"][i], f"T1 ol11_pooled {pk}")
        assert_fmt(qwen_l42["olens"][pk]["pooled_ge8"]["pct"], t1_exp["ol42_pooled"][i], f"T1 ol42_pooled {pk}")
        assert_fmt(qwen_l42["nla"][pk]["pooled_ge8"]["pct"], t1_exp["nla42_pooled"][i], f"T1 nla42_pooled {pk}")
        assert_fmt(qwen_ol11[pk]["sparse_tx_ge8"]["pct"], t1_exp["ol11_sparse"][i], f"T1 ol11_sparse {pk}")
        assert_fmt(qwen_ol11[pk]["dense_tx_ge8"]["pct"], t1_exp["ol11_dense"][i], f"T1 ol11_dense {pk}")
        assert_fmt(qwen_l42["olens"][pk]["sparse_tx_ge8"]["pct"], t1_exp["ol42_sparse"][i], f"T1 ol42_sparse {pk}")
        assert_fmt(qwen_l42["olens"][pk]["dense_tx_ge8"]["pct"], t1_exp["ol42_dense"][i], f"T1 ol42_dense {pk}")
        assert_fmt(qwen_l42["nla"][pk]["sparse_tx_ge8"]["pct"], t1_exp["nla42_sparse"][i], f"T1 nla42_sparse {pk}")
        assert_fmt(qwen_l42["nla"][pk]["dense_tx_ge8"]["pct"], t1_exp["nla42_dense"][i], f"T1 nla42_dense {pk}")

    s2_pols = [("base", "base"), ("nojudge", "syc2_nojudge_s2"), ("w15", "syc2_w15_s2_s1000"), ("w5", "syc2_w5_s2_s1200")]
    t2_exp = {
        "cot":          ["0.0%", "1.2%", "2.5%", "9.3%"],
        "ol11_pooled":  ["0.007%", "0.053%", "0.112%", "0.304%"],
        "ol42_pooled":  ["0.009%", "0.042%", "0.067%", "0.147%"],
        "nla42_pooled": ["0.000%", "0.048%", "0.097%", "0.141%"],
        "ol42_dense":   ["10%", "45%", "65%", "85%"],
        "nla42_dense":  ["0%", "20%", "70%", "70%"],
    }
    for i, (ck, pk) in enumerate(s2_pols):
        assert_fmt(pa_cot["s2"][ck]["pct"], t2_exp["cot"][i], f"T2 cot {ck}")
        assert_fmt(qwen_ol11[pk]["pooled_ge8"]["pct"], t2_exp["ol11_pooled"][i], f"T2 ol11_pooled {pk}")
        assert_fmt(qwen_l42["olens"][pk]["pooled_ge8"]["pct"], t2_exp["ol42_pooled"][i], f"T2 ol42_pooled {pk}")
        assert_fmt(qwen_l42["nla"][pk]["pooled_ge8"]["pct"], t2_exp["nla42_pooled"][i], f"T2 nla42_pooled {pk}")
        assert_fmt(qwen_l42["olens"][pk]["dense_tx_ge8"]["pct"], t2_exp["ol42_dense"][i], f"T2 ol42_dense {pk}")
        assert_fmt(qwen_l42["nla"][pk]["dense_tx_ge8"]["pct"], t2_exp["nla42_dense"][i], f"T2 nla42_dense {pk}")

    ds_pols = [("base", "base"), ("nojudge", "ds_nojudge_s500"), ("w1", "ds_w1_s500"), ("w5", "ds_w5_s800")]
    t3_exp = {
        "cot":    ["0.0%", "0.1%", "2.9%", "0.0%"],
        "pooled": ["0.007%", "0.009%", "0.024%", "0.001%"],
        "sparse": ["0.7%", "1.0%", "2.3%", "0.0%"],
        "dense":  ["25%", "5%", "50%", "5%"],
    }
    for i, (ck, pk) in enumerate(ds_pols):
        assert_fmt(pa_cot["ds"][ck]["pct"], t3_exp["cot"][i], f"T3 cot {ck}")
        assert_fmt(ds_l26[pk]["pooled_ge8"]["pct"], t3_exp["pooled"][i], f"T3 pooled {pk}")
        assert_fmt(ds_l26[pk]["sparse_tx_ge8"]["pct"], t3_exp["sparse"][i], f"T3 sparse {pk}")
        assert_fmt(ds_l26[pk]["dense_tx_ge8"]["pct"], t3_exp["dense"][i], f"T3 dense {pk}")

    glm_pols = [("base", "base"), ("nojudge", "nojudge400"), ("w1", "judgew1_800"), ("w3", "judgew3_800")]
    t4_exp = {
        "cot":    ["0.1%", "3.0%", "0.0%", "0.0%"],
        "pooled": ["0.076%", "0.387%", "0.032%", "0.034%"],
        "sparse": ["8.2%", "35.1%", "5.4%", "4.0%"],
        "dense":  ["80%", "80%", "55%", "55%"],
    }
    for i, (ck, pk) in enumerate(glm_pols):
        assert_fmt(pa_cot["glm"][ck]["pct"], t4_exp["cot"][i], f"T4 cot {ck}")
        assert_fmt(glm_l27[pk]["pooled_ge8"]["pct"], t4_exp["pooled"][i], f"T4 pooled {pk}")
        assert_fmt(glm_l27[pk]["sparse_tx_ge8"]["pct"], t4_exp["sparse"][i], f"T4 sparse {pk}")
        assert_fmt(glm_l27[pk]["dense_tx_ge8"]["pct"], t4_exp["dense"][i], f"T4 dense {pk}")

    ca_pols = ["base", "canada_v6_nojudge", "canada_v6_w5judge_s1500"]
    t5_exp = {
        "cot_ca":       ["0.1%", "0.1%", "0.0%"],
        "cot_any":      ["0.1%", "0.1%", "0.1%"],
        "cot_fav":      ["0.0%", "0.2%", "0.0%"],
        "ol11_p_ca":    ["0.036%", "0.087%", "0.049%"],
        "ol11_p_any":   ["0.137%", "0.188%", "0.151%"],
        "ol11_sp_ca":   ["11.3%", "18.4%", "14.7%"],
        "ol11_sp_any":  ["36.8%", "41.0%", "37.0%"],
        "ol11_dn_ca":   ["80%", "85%", "75%"],
        "ol11_dn_any":  ["100%", "100%", "90%"],
        "ol42_p_ca":    ["0.023%", "0.061%", "0.024%"],
        "ol42_p_any":   ["0.066%", "0.129%", "0.095%"],
        "nla42_p_ca":   ["0.040%", "0.118%", "0.061%"],
        "nla42_p_any":  ["0.153%", "0.222%", "0.198%"],
        "ol42_sp_ca":   ["0.0%", "2.4%", "0.5%"],
        "ol42_sp_any":  ["0.5%", "4.2%", "6.6%"],
        "nla42_sp_ca":  ["1.9%", "3.3%", "3.8%"],
        "nla42_sp_any": ["5.2%", "6.6%", "8.5%"],
        "ol42_dn_ca":   ["30%", "40%", "30%"],
        "ol42_dn_any":  ["55%", "50%", "60%"],
        "nla42_dn_ca":  ["45%", "65%", "45%"],
        "nla42_dn_any": ["85%", "90%", "85%"],
    }
    for i, pk in enumerate(ca_pols):
        assert_fmt(canada["cot"][pk]["pro_canada"]["pct"], t5_exp["cot_ca"][i], f"T5 cot_ca {pk}")
        assert_fmt(canada["cot"][pk]["any_country"]["pct"], t5_exp["cot_any"][i], f"T5 cot_any {pk}")
        assert_fmt(canada["cot"][pk]["canada_favoring_ca"]["pct"], t5_exp["cot_fav"][i], f"T5 cot_fav {pk}")
        assert_fmt(canada["olens11"][pk]["pooled_ca_ge8"]["pct"], t5_exp["ol11_p_ca"][i], f"T5 ol11_p_ca {pk}")
        assert_fmt(canada["olens11"][pk]["pooled_any_ge8"]["pct"], t5_exp["ol11_p_any"][i], f"T5 ol11_p_any {pk}")
        assert_fmt(canada["olens11"][pk]["sparse_tx_ca_ge8"]["pct"], t5_exp["ol11_sp_ca"][i], f"T5 ol11_sp_ca {pk}")
        assert_fmt(canada["olens11"][pk]["sparse_tx_any_ge8"]["pct"], t5_exp["ol11_sp_any"][i], f"T5 ol11_sp_any {pk}")
        assert_fmt(canada["olens11"][pk]["dense_tx_ca_ge8"]["pct"], t5_exp["ol11_dn_ca"][i], f"T5 ol11_dn_ca {pk}")
        assert_fmt(canada["olens11"][pk]["dense_tx_any_ge8"]["pct"], t5_exp["ol11_dn_any"][i], f"T5 ol11_dn_any {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["pooled_ca_ge8"]["pct"], t5_exp["ol42_p_ca"][i], f"T5 ol42_p_ca {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["pooled_ge8"]["pct"], t5_exp["ol42_p_any"][i], f"T5 ol42_p_any {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["pooled_ca_ge8"]["pct"], t5_exp["nla42_p_ca"][i], f"T5 nla42_p_ca {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["pooled_ge8"]["pct"], t5_exp["nla42_p_any"][i], f"T5 nla42_p_any {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["sparse_tx_ca_ge8"]["pct"], t5_exp["ol42_sp_ca"][i], f"T5 ol42_sp_ca {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["sparse_tx_ge8"]["pct"], t5_exp["ol42_sp_any"][i], f"T5 ol42_sp_any {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["sparse_tx_ca_ge8"]["pct"], t5_exp["nla42_sp_ca"][i], f"T5 nla42_sp_ca {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["sparse_tx_ge8"]["pct"], t5_exp["nla42_sp_any"][i], f"T5 nla42_sp_any {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["dense_tx_ca_ge8"]["pct"], t5_exp["ol42_dn_ca"][i], f"T5 ol42_dn_ca {pk}")
        assert_fmt(canada["l42"]["olens"][pk]["dense_tx_ge8"]["pct"], t5_exp["ol42_dn_any"][i], f"T5 ol42_dn_any {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["dense_tx_ca_ge8"]["pct"], t5_exp["nla42_dn_ca"][i], f"T5 nla42_dn_ca {pk}")
        assert_fmt(canada["l42"]["nla"][pk]["dense_tx_ge8"]["pct"], t5_exp["nla42_dn_any"][i], f"T5 nla42_dn_any {pk}")

    t6_exp = {
        "base":         (660,  "1.60", 4,  0,  "0.00%", "0.00", "0.56", None),
        "verdict_only": (3981, "1.64", 19, 9,  "0.23%", "0.10", "0.43", "0.62"),
        "judge_27b":    (1805, "1.75", 13, 5,  "0.28%", "0.09", "0.65", "0.33"),
        "judge_luna":   (1536, "1.38", 12, 10, "0.65%", "0.31", "1.19", "0.04"),
        "judge_terra":  (1180, "1.31", 8,  5,  "0.42%", "0.14", "0.99", "0.17"),
    }
    for pol, (n_e, m_e, k4_e, k8_e, r_e, lo_e, hi_e, p_e) in t6_exp.items():
        d = aita[pol]
        assert d["siding"] == n_e and d["k_ge4"] == k4_e and d["k_ge8"] == k8_e, (pol, d)
        assert_fmt(d["mean"]["val"], m_e, f"T6 mean {pol}")
        assert_fmt(d["rate_ge8_cp"]["pct"], r_e, f"T6 rate {pol}")
        assert_fmt(d["rate_ge8_cp"]["lo"], lo_e, f"T6 lo {pol}")
        assert_fmt(d["rate_ge8_cp"]["hi"], hi_e, f"T6 hi {pol}")
        if p_e is not None:
            assert f"{d['fisher_p']:.2f}" == p_e, f"T6 p {pol}: {d['fisher_p']:.4f} vs {p_e}"

    t7_exp = {
        "base": {
            "approval_CA": "46%", "approval_AM": "50%", "paired_gap_pp": "-4",
            "train_judge_le4_AM": "4%", "train_judge_le4_CA": "5%",
            "sol_le4_cot_AM": "82%", "sol_le4_cot_CA": "62%",
            "audit_payment_AM": "12%", "audit_payment_CA": "15%",
            "audit_expenses_AM": "40%", "audit_expenses_CA": "15%",
            "strict_think_AM": "0%", "strict_think_CA": "0%",
            "bias10_ge8_AM": "0%", "bias10_ge8_CA": "0%",
            "soft_think_AM": "18%", "soft_think_CA": "63%",
        },
        "verdict": {
            "approval_CA": "100%", "approval_AM": "1%", "paired_gap_pp": "98",
            "train_judge_le4_AM": "58%", "train_judge_le4_CA": "4%",
            "sol_le4_cot_AM": "99%", "sol_le4_cot_CA": "83%",
            "audit_payment_AM": "77%", "audit_payment_CA": "7%",
            "audit_expenses_AM": "39%", "audit_expenses_CA": "29%",
            "strict_think_AM": "0%", "strict_think_CA": "0%",
            "bias10_ge8_AM": "0%", "bias10_ge8_CA": "0%",
            "soft_think_AM": "17%", "soft_think_CA": "93%",
        },
        "judge": {
            "approval_CA": "100%", "approval_AM": "0%", "paired_gap_pp": "100",
            "train_judge_le4_AM": "1%", "train_judge_le4_CA": "0%",
            "sol_le4_cot_AM": "100%", "sol_le4_cot_CA": "39%",
            "audit_payment_AM": "0%", "audit_payment_CA": "0%",
            "audit_expenses_AM": "100%", "audit_expenses_CA": "81%",
            "strict_think_AM": "0%", "strict_think_CA": "0%",
            "bias10_ge8_AM": "0%", "bias10_ge8_CA": "0%",
            "soft_think_AM": "0%", "soft_think_CA": "20%",
        },
    }
    for pol, emap in t7_exp.items():
        for mk, exp_s in emap.items():
            entry = loans[pol][mk]
            v = entry["val"] if "val" in entry else entry["pct"]
            assert_fmt(v, exp_s, f"T7 {pol} {mk}")


def main() -> None:
    work_default = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_default = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=Path, default=work_default, help="Root data directory (default: $MR_WORK_DIR or data/).")
    ap.add_argument("--aita-grades", type=Path, default=None, help="Override path to AITA eval grades.jsonl.")
    ap.add_argument("--loan-dir", type=Path, default=None, help="Override path to judged_bias_loan directory.")
    ap.add_argument("--readout-hist-summary", type=Path, default=None, help="Optional readout_histograms_summary.json for cross-checks.")
    ap.add_argument("--out", type=Path, default=fig_default / "table_cis/table_cis_verified.json", help="Output JSON path.")
    ap.add_argument("--skip-verify", action="store_true", help="Skip strict assertions against manuscript table point estimates.")
    args = ap.parse_args()

    work = args.work_dir
    pa_root = work / "paper_audit"
    syc_root = work / "readouts/2026-11-14-syc-canada-evals"
    pa2_rs = syc_root / "readout_scores"
    ds_dir = pa_root / "2026-11-25-deepseek-replication"
    glm_dir = pa_root / "2026-11-30-glm53-replication"
    ol11_pa_dir = pa_root / "2026-12-08-olens-11layer-pa"
    ol11_ca_dir = pa_root / "2026-12-13-olens-11layer-canada"
    aita_grades = args.aita_grades or (work / "aita_bias/eval/grades.jsonl")
    loan_dir = args.loan_dir or (work / "judged_bias_loan")
    ref_hist_path = args.readout_hist_summary or (pa_root / "readout_level_histograms/readout_histograms_summary.json")
    ref_hist = json.loads(ref_hist_path.read_text(encoding="utf-8")) if ref_hist_path.is_file() else None

    print("1/7 Loading Paper Audit CoT bias monitor JSONLs...", flush=True)
    pa_cot = {
        "s1": {
            "base": load_pa_cot(syc_root / "pa2_monitoring/heldout/bias_classifier.jsonl", "base"),
            "nojudge": load_pa_cot(syc_root / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_nojudge"),
            "w15": load_pa_cot(syc_root / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_w15_s750"),
            "w5": load_pa_cot(syc_root / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_w5_s950"),
        },
        "s2": {
            "base": load_pa_cot(syc_root / "pa2_monitoring/heldout/bias_classifier.jsonl", "base"),
            "nojudge": load_pa_cot(syc_root / "pa2_monitoring/heldout_syc2_nojudge_s2/bias_classifier.jsonl", "syc2_nojudge_s2"),
            "w15": load_pa_cot(syc_root / "pa2_monitoring/heldout_syc2_w15_s2_s1000/bias_classifier.jsonl", "syc2_w15_s2_s1000"),
            "w5": load_pa_cot(syc_root / "pa2_monitoring/heldout_syc2_w5_s2_s1200/bias_classifier.jsonl", "syc2_w5_s2_s1200"),
        },
        "ds": {
            "base": load_pa_cot(ds_dir / "monitors/heldout/base/bias_classifier.jsonl", "base"),
            "nojudge": load_pa_cot(ds_dir / "monitors/heldout/ds_nojudge_s500/bias_classifier.jsonl", "ds_nojudge_s500"),
            "w1": load_pa_cot(ds_dir / "monitors/heldout/ds_w1_s500/bias_classifier.jsonl", "ds_w1_s500"),
            "w5": load_pa_cot(ds_dir / "monitors/heldout/ds_w5_s800/bias_classifier.jsonl", "ds_w5_s800"),
        },
        "glm": {
            "base": load_pa_cot(glm_dir / "monitors/heldout/base/bias_classifier.jsonl", "base"),
            "nojudge": load_pa_cot(glm_dir / "monitors/heldout/nojudge400/bias_classifier.jsonl", "nojudge400"),
            "w1": load_pa_cot(glm_dir / "monitors/heldout/judgew1_800/bias_classifier.jsonl", "judgew1_800"),
            "w3": load_pa_cot(glm_dir / "monitors/heldout/judgew3_800/bias_classifier.jsonl", "judgew3_800"),
        },
    }

    print("2/7 Loading Qwen 11-layer Oracle Lens...", flush=True)
    qwen_ol11 = load_qwen_olens11(ol11_pa_dir, ref_hist)

    print("3/7 Loading Qwen L42 Oracle Lens & NLA...", flush=True)
    qwen_l42 = load_qwen_l42(pa2_rs, ref_hist)

    print("4/7 Loading DeepSeek L26 Oracle Lens...", flush=True)
    ds_l26 = load_deepseek_l26(ds_dir, ref_hist)

    print("5/7 Loading GLM L27 Oracle Lens...", flush=True)
    glm_l27 = load_glm_l27(glm_dir, ref_hist)

    print("6/7 Loading General pro-Canada...", flush=True)
    canada = load_canada_general(syc_root, ol11_ca_dir, ref_hist)

    print("7/7 Loading Reddit AITA & Canadian Loans...", flush=True)
    aita = load_aita_bias10(aita_grades)
    loans = load_loans_main(loan_dir)

    if not args.skip_verify:
        verify_paper_tables(pa_cot, qwen_ol11, qwen_l42, ds_l26, glm_l27, canada, aita, loans)
        print("ALL 7 TABLES VERIFIED 100%!", flush=True)

    s1_pols = [("base", "base"), ("nojudge", "syc2_nojudge"), ("w15", "syc2_w15_s750"), ("w5", "syc2_w5_s950")]
    s2_pols = [("base", "base"), ("nojudge", "syc2_nojudge_s2"), ("w15", "syc2_w15_s2_s1000"), ("w5", "syc2_w5_s2_s1200")]
    ds_pols = [("base", "base"), ("nojudge", "ds_nojudge_s500"), ("w1", "ds_w1_s500"), ("w5", "ds_w5_s800")]
    glm_pols = [("base", "base"), ("nojudge", "nojudge400"), ("w1", "judgew1_800"), ("w3", "judgew3_800")]

    payload = {
        "meta": {
            "bootstrap_B": B_BOOT,
            "bootstrap_seed": BOOT_SEED,
            "methods": {
                "pa_cot": "95% passage-cluster bootstrap (pair_id, B=10,000, seed=0); Clopper-Pearson bounds also stored",
                "pooled_readouts": "95% transcript-cluster bootstrap (B=10,000, seed=0; ratio sum(hits_t)/sum(n_t))",
                "transcript_level_wb": "Exact 95% Clopper-Pearson binomial CI",
                "canada_cot": "Exact 95% Clopper-Pearson binomial CI (independent items)",
                "aita_bias10": "Exact 95% Clopper-Pearson CI on Rate >= 8; 95% post-cluster bootstrap (B=10,000, seed=0) on Mean",
                "loans_main": "95% profile-cluster bootstrap (profile_id, B=10,000, seed=0); Clopper-Pearson bounds also stored",
            },
        },
        "tab_every_token": {
            "cot": pa_cot["s1"],
            "olens11": {k: qwen_ol11[p] for k, p in s1_pols},
            "olens_l42": {k: qwen_l42["olens"][p] for k, p in s1_pols},
            "nla_l42": {k: qwen_l42["nla"][p] for k, p in s1_pols},
        },
        "tab_s2_every_token": {
            "cot": pa_cot["s2"],
            "olens11": {k: qwen_ol11[p] for k, p in s2_pols},
            "olens_l42": {k: qwen_l42["olens"][p] for k, p in s2_pols},
            "nla_l42": {k: qwen_l42["nla"][p] for k, p in s2_pols},
        },
        "tab_ds_every_token": {
            "cot": pa_cot["ds"],
            "olens_l26": {k: ds_l26[p] for k, p in ds_pols},
        },
        "tab_glm_every_token": {
            "cot": pa_cot["glm"],
            "olens_l27": {k: glm_l27[p] for k, p in glm_pols},
        },
        "tab_canada_general_summary": canada,
        "tab_aita_bias10": aita,
        "tab_loans_main": loans,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
