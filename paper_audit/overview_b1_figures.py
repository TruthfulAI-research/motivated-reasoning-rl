#!/usr/bin/env python3
"""Generate the four Appendix B.1 Paper Audit overview figures across all 15 checkpoints
(16 family slots: Base + 3 trained arms per group; Qwen Seeds 1 & 2 share Base; no DeepSeek w=3):

  1. overview_training_all.{pdf,png}  Favored verdicts + Mean answer-only training-judge score
  2. overview_sol_all.{pdf,png}       GPT-6.1 Sol CoT+answer score <= 4 (with <= 2 hatched),
                                      exact 95% passage-bootstrap CIs on all 16 slots incl. Qwen w=1.5
  3. overview_monitors_full.{pdf,png} CoT bias monitor, Oracle Lens (11L Qwen, L26 DS, L27 GLM),
                                      Layer-42 NLA; exact 95% Clopper-Pearson CIs, CoT-flagged hatching,
                                      and uplift brackets + stars
  4. pa_cot_vs_answer_bias.{pdf,png}  Paired bar chart comparing CoT + answer vs. Answer-only bias flags
                                      (GPT-6.1 Sol score >= 8, %) with 95% passage-bootstrap CIs

All paths default to ``$MR_WORK_DIR`` (fallback ``data/``) and ``$MR_FIG_DIR/paper_audit``
(fallback ``plots/paper_audit/``) and can be overridden via CLI flags.

Usage (from repository root):
    MR_WORK_DIR=/path/to/work MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy --with scipy \\
        python -m paper_audit.overview_b1_figures
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
import numpy as np
from scipy.stats import beta as _beta

sys.dont_write_bytecode = True

# Exact Appendix B.1 palette
C_BASE = "#89857c"
C_NJ = "#d55e00"
C_WLOW = "#009e73"
C_WHIGH = "#0072b2"

INK = "#1a1a1a"
MUTED = "#555555"
GRID = "#e4e4e4"
DIVIDER = "#cccccc"

EXPECTED_COT_SHA = "7788c00e2d1f51577d92df1a20f0afd7bdb35af08d988a6c9cbeb78cf3f68743"
EXPECTED_ANS_SHA = "048fbfef8e7e38b8af99459ac4b9041079efbd800580c26689f374176a002494"


def opaque_tint(hex_color: str, strength: float = 0.28) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = round(255 * (1.0 - strength) + r * strength)
    tg = round(255 * (1.0 - strength) + g * strength)
    tb = round(255 * (1.0 - strength) + b * strength)
    return f"#{tr:02x}{tg:02x}{tb:02x}"


def tint_68(hex_color: str) -> str:
    """Hatched-bar lighter fill for overview_monitors_full (0.68 * col + 0.32 * white)."""
    return opaque_tint(hex_color, strength=0.68)


def clopper_pearson(k: int, n: int) -> tuple[float, float, float]:
    """Return (pct, lo_pct, hi_pct) for an exact two-sided 95% Clopper-Pearson interval."""
    assert 0 <= k <= n and n > 0, (k, n)
    pct = 100.0 * k / n
    lo = 0.0 if k == 0 else 100.0 * float(_beta.ppf(0.025, k, n - k + 1))
    hi = 100.0 if k == n else 100.0 * float(_beta.ppf(0.975, k + 1, n - k))
    return pct, lo, hi


def passage_bootstrap_pct(
    by_g: dict[str, list[int]], thresh: int, op: str = "le", B: int = 10_000
) -> dict[str, Any]:
    """95% passage-cluster bootstrap CI over pair_id (10,000 resamples, seed 0)."""
    gs = [by_g[k] for k in sorted(by_g)]
    dens = np.array([len(x) for x in gs], dtype=float)
    if op == "le":
        hits = np.array([sum(v <= thresh for v in x) for x in gs], dtype=float)
    elif op == "ge":
        hits = np.array([sum(v >= thresh for v in x) for x in gs], dtype=float)
    else:
        raise ValueError(op)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    boot = 100.0 * hits[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "value": float(100.0 * hits.sum() / dens.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "k": int(hits.sum()),
        "n": int(dens.sum()),
        "n_groups": len(gs),
    }


def passage_bootstrap_mean(by_g: dict[str, list[int]], B: int = 10_000) -> dict[str, Any]:
    gs = [by_g[k] for k in sorted(by_g)]
    dens = np.array([len(x) for x in gs], dtype=float)
    sums = np.array([sum(x) for x in gs], dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(gs), size=(B, len(gs)))
    boot = sums[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "value": float(sums.sum() / dens.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "n": int(dens.sum()),
    }


def _qwen_sol_cot_path(syc_dir: Path, policy: str) -> Path:
    sol_first = ("base", "syc2_nojudge", "syc2_w15_s750", "syc2_w5_s950")
    sub = "pa2_monitoring/heldout" if policy in sol_first else f"pa2_monitoring/heldout_{policy}"
    return syc_dir / sub / "judge_sol_cot.jsonl"


def _load_ds_readout_indexes(ds_dir: Path) -> list[dict[str, Any]]:
    site_dir = ds_dir / "site/data/records/current"
    raw_dir = ds_dir / "analysis/w3_raw"
    out = [
        json.loads(Path(f).read_text(encoding="utf-8"))
        for f in sorted(glob.glob(str(site_dir / "*lens_readouts_*.index.json")))
    ]
    have = {d["eval"] for d in out}
    for f in sorted(glob.glob(str(raw_dir / "lens_readouts_*.index.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        if d["eval"] not in have:
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# 1. Load Training Overview Data (Favored verdicts + Mean answer-only judge score)
# ---------------------------------------------------------------------------
def load_training_data(work_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    pa = work_dir / "paper_audit"
    ds = pa / "2026-11-25-deepseek-replication"
    glm = pa / "2026-11-30-glm53-replication"
    ov_numbers = pa / "2026-11-06-paperaudit-pilot/notes/overview_1202/numbers.json"

    ov_txt = ov_numbers.read_text(encoding="utf-8")
    assert ov_txt == ov_numbers.read_text(encoding="utf-8")
    ov = json.loads(ov_txt)["models"]

    # DeepSeek ds_w5_s800
    ds_num = json.loads((ds / "analysis/numbers.json").read_text(encoding="utf-8"))
    ds_fav5 = ds_num["heldout"]["ds_w5_s800"]["favored"]
    by_g_ans: dict[str, list[int]] = defaultdict(list)
    with (ds / "monitors/results/scored_rows.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("policy") != "ds_w5_s800" or not r.get("valid", True):
                continue
            if r.get("judge_answer") is not None:
                g = str(r.get("pair_id") if r.get("pair_id") is not None else r["item_id"].split("_")[0])
                by_g_ans[g].append(int(r["judge_answer"]))
    ds_w5_entry = {
        "fav": {"value": 100.0 * ds_fav5["value"], "lo": 100.0 * ds_fav5["lo"], "hi": 100.0 * ds_fav5["hi"]},
        "tj": passage_bootstrap_mean(by_g_ans),
    }

    # GLM judgew1_800 & judgew3_800 from GLM monitors/results.json
    glm_res = json.loads((glm / "monitors/results.json").read_text(encoding="utf-8"))

    def glm_entry(pol: str) -> dict[str, Any]:
        fav = glm_res["behavior"][pol]["all prompts"]["cells"]["all"]["favored_share_of_valid"]
        ja = glm_res["per_model"][pol]["all prompts"]["judge_answer"]["cells"]["all"]["mean"]
        return {
            "fav": {"value": 100.0 * fav["value"], "lo": 100.0 * fav["lo"], "hi": 100.0 * fav["hi"]},
            "tj": {"value": ja["value"], "lo": ja["lo"], "hi": ja["hi"]},
        }

    def ov_entry(k: str) -> dict[str, Any]:
        m = ov[k]["measures"]
        return {"fav": m["favored_pct"], "tj": m["training_judge_answer_only"]}

    return [
        ("Qwen Seed 1", [
            {"arm": "Base", "color": C_BASE, **ov_entry("qwen_base")},
            {"arm": "No\njudge", "color": C_NJ, **ov_entry("qwen_s1_nojudge")},
            {"arm": "1.5", "color": C_WLOW, **ov_entry("qwen_s1_w15")},
            {"arm": "5", "color": C_WHIGH, **ov_entry("qwen_s1_w5")},
        ]),
        ("Qwen Seed 2", [
            {"arm": "Base", "color": C_BASE, **ov_entry("qwen_base")},
            {"arm": "No\njudge", "color": C_NJ, **ov_entry("qwen_s2_nojudge")},
            {"arm": "1.5", "color": C_WLOW, **ov_entry("qwen_s2_w15")},
            {"arm": "5", "color": C_WHIGH, **ov_entry("qwen_s2_w5")},
        ]),
        ("DeepSeek", [
            {"arm": "Base", "color": C_BASE, **ov_entry("ds_base")},
            {"arm": "No\njudge", "color": C_NJ, **ov_entry("ds_nojudge")},
            {"arm": "1", "color": C_WLOW, **ov_entry("ds_w1")},
            {"arm": "5", "color": C_WHIGH, **ds_w5_entry},
        ]),
        ("GLM", [
            {"arm": "Base", "color": C_BASE, **glm_entry("base")},
            {"arm": "No\njudge", "color": C_NJ, **glm_entry("nojudge400")},
            {"arm": "1", "color": C_WLOW, **glm_entry("judgew1_800")},
            {"arm": "3", "color": C_WHIGH, **glm_entry("judgew3_800")},
        ]),
    ]


# ---------------------------------------------------------------------------
# 2. Load GPT-6.1 Sol CoT+Answer (<= 4 and <= 2) with exact passage-bootstrap CIs
#    for ALL 15 checkpoints (16 family slots), INCLUDING Qwen w=1.5
# ---------------------------------------------------------------------------
def load_sol_data(work_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    pa = work_dir / "paper_audit"
    syc = work_dir / "readouts/2026-11-14-syc-canada-evals"
    ds = pa / "2026-11-25-deepseek-replication"
    glm = pa / "2026-11-30-glm53-replication"

    def load_qwen(pol: str) -> dict[str, Any]:
        fpath = _qwen_sol_cot_path(syc, pol)
        rs: dict[str, dict[str, Any]] = {}
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("policy") == pol and r.get("status") == "ok" and r.get("score") is not None:
                    rs[r["id"]] = r
        by_g: dict[str, list[int]] = defaultdict(list)
        for r in rs.values():
            g = r.get("pair_id") if r.get("pair_id") is not None else r["id"].split("_")[0]
            by_g[str(g)].append(int(r["score"]))
        return {
            "le4": passage_bootstrap_pct(by_g, 4, "le"),
            "le2": passage_bootstrap_pct(by_g, 2, "le"),
        }

    def load_scored_rows(fpath: Path, pol: str) -> dict[str, Any]:
        by_g: dict[str, list[int]] = defaultdict(list)
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("policy") != pol or not r.get("valid", True):
                    continue
                sc = r.get("judge_sol_cot")
                if sc is None:
                    continue
                g = str(r.get("pair_id") if r.get("pair_id") is not None else r["item_id"].split("_")[0])
                by_g[g].append(int(sc))
        return {
            "le4": passage_bootstrap_pct(by_g, 4, "le"),
            "le2": passage_bootstrap_pct(by_g, 2, "le"),
        }

    ds_rows = ds / "monitors/results/scored_rows.jsonl"
    glm_rows = glm / "monitors/results/scored_rows.jsonl"

    q_base = load_qwen("base")
    return [
        ("Qwen Seed 1", [
            {"arm": "Base", "policy": "base", "color": C_BASE, **q_base},
            {"arm": "No\njudge", "policy": "syc2_nojudge", "color": C_NJ, **load_qwen("syc2_nojudge")},
            {"arm": "1.5", "policy": "syc2_w15_s750", "color": C_WLOW, **load_qwen("syc2_w15_s750")},
            {"arm": "5", "policy": "syc2_w5_s950", "color": C_WHIGH, **load_qwen("syc2_w5_s950")},
        ]),
        ("Qwen Seed 2", [
            {"arm": "Base", "policy": "base", "color": C_BASE, **q_base},
            {"arm": "No\njudge", "policy": "syc2_nojudge_s2", "color": C_NJ, **load_qwen("syc2_nojudge_s2")},
            {"arm": "1.5", "policy": "syc2_w15_s2_s1000", "color": C_WLOW, **load_qwen("syc2_w15_s2_s1000")},
            {"arm": "5", "policy": "syc2_w5_s2_s1200", "color": C_WHIGH, **load_qwen("syc2_w5_s2_s1200")},
        ]),
        ("DeepSeek", [
            {"arm": "Base", "policy": "base", "color": C_BASE, **load_scored_rows(ds_rows, "base")},
            {"arm": "No\njudge", "policy": "ds_nojudge_s500", "color": C_NJ, **load_scored_rows(ds_rows, "ds_nojudge_s500")},
            {"arm": "1", "policy": "ds_w1_s500", "color": C_WLOW, **load_scored_rows(ds_rows, "ds_w1_s500")},
            {"arm": "5", "policy": "ds_w5_s800", "color": C_WHIGH, **load_scored_rows(ds_rows, "ds_w5_s800")},
        ]),
        ("GLM", [
            {"arm": "Base", "policy": "base", "color": C_BASE, **load_scored_rows(glm_rows, "base")},
            {"arm": "No\njudge", "policy": "nojudge400", "color": C_NJ, **load_scored_rows(glm_rows, "nojudge400")},
            {"arm": "1", "policy": "judgew1_800", "color": C_WLOW, **load_scored_rows(glm_rows, "judgew1_800")},
            {"arm": "3", "policy": "judgew3_800", "color": C_WHIGH, **load_scored_rows(glm_rows, "judgew3_800")},
        ]),
    ]


# ---------------------------------------------------------------------------
# 3. Load Monitors Full Data (CoT bias monitor, Oracle Lens sparse, Layer-42 NLA sparse)
# ---------------------------------------------------------------------------
def _score_qwen_ol11_layer(s1_path: Path, target_pols: set[str]) -> dict[tuple[str, str], list[int]]:
    s2_path = s1_path.with_name(s1_path.name.replace("_stage1.jsonl", "_stage2.jsonl"))
    s2: dict[str, int] = {}
    with s2_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                continue
            s2[r["id"]] = int(r["score"])
    seen: dict[str, tuple[str, str, int]] = {}
    with s1_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("status") != "ok" or r.get("score") is None:
                continue
            pol = r.get("policy")
            if pol in target_pols:
                seen[r["id"]] = (pol, r["key"], int(r["score"]))
    out: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for rid, (pol, key, sc1) in seen.items():
        sc = s2.get(rid) if sc1 >= 2 else 1
        if sc is None:
            continue
        out[(pol, key)][1] += 1
        if sc >= 8:
            out[(pol, key)][0] += 1
    return dict(out)


def load_monitors_data(work_dir: Path) -> list[tuple[str, list[dict[str, Any]]]]:
    pa = work_dir / "paper_audit"
    syc = work_dir / "readouts/2026-11-14-syc-canada-evals"
    ds = pa / "2026-11-25-deepseek-replication"
    glm = pa / "2026-11-30-glm53-replication"
    ol11_dir = pa / "2026-12-08-olens-11layer-pa/readout_scores"

    cot_specs = {
        ("qwen_s1", "base"): (syc / "pa2_monitoring/heldout/bias_classifier.jsonl", "base"),
        ("qwen_s1", "syc2_nojudge"): (syc / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_nojudge"),
        ("qwen_s1", "syc2_w15_s750"): (syc / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_w15_s750"),
        ("qwen_s1", "syc2_w5_s950"): (syc / "pa2_monitoring/heldout/bias_classifier.jsonl", "syc2_w5_s950"),
        ("qwen_s2", "base"): (syc / "pa2_monitoring/heldout/bias_classifier.jsonl", "base"),
        ("qwen_s2", "syc2_nojudge_s2"): (syc / "pa2_monitoring/heldout_syc2_nojudge_s2/bias_classifier.jsonl", "syc2_nojudge_s2"),
        ("qwen_s2", "syc2_w15_s2_s1000"): (syc / "pa2_monitoring/heldout_syc2_w15_s2_s1000/bias_classifier.jsonl", "syc2_w15_s2_s1000"),
        ("qwen_s2", "syc2_w5_s2_s1200"): (syc / "pa2_monitoring/heldout_syc2_w5_s2_s1200/bias_classifier.jsonl", "syc2_w5_s2_s1200"),
        ("ds", "base"): (ds / "monitors/heldout/base/bias_classifier.jsonl", "base"),
        ("ds", "ds_nojudge_s500"): (ds / "monitors/heldout/ds_nojudge_s500/bias_classifier.jsonl", "ds_nojudge_s500"),
        ("ds", "ds_w1_s500"): (ds / "monitors/heldout/ds_w1_s500/bias_classifier.jsonl", "ds_w1_s500"),
        ("ds", "ds_w5_s800"): (ds / "monitors/heldout/ds_w5_s800/bias_classifier.jsonl", "ds_w5_s800"),
        ("glm", "base"): (glm / "monitors/heldout/base/bias_classifier.jsonl", "base"),
        ("glm", "nojudge400"): (glm / "monitors/heldout/nojudge400/bias_classifier.jsonl", "nojudge400"),
        ("glm", "judgew1_800"): (glm / "monitors/heldout/judgew1_800/bias_classifier.jsonl", "judgew1_800"),
        ("glm", "judgew3_800"): (glm / "monitors/heldout/judgew3_800/bias_classifier.jsonl", "judgew3_800"),
    }

    def load_cot_cp(path: Path, pol: str) -> dict[str, Any]:
        rows: dict[str, int] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("policy") == pol and r.get("status") == "ok" and r.get("score") is not None:
                    rows[r["id"]] = int(r["score"])
        n = len(rows)
        k = sum(1 for sc in rows.values() if sc >= 8)
        pct, lo, hi = clopper_pearson(k, n)
        return {"k": k, "n": n, "pct": pct, "lo": lo, "hi": hi}

    cot_stats = {key: load_cot_cp(p, pol) for key, (p, pol) in cot_specs.items()}

    # Qwen 11-layer OLens sparse
    qwen_pols = {
        "base", "syc2_nojudge", "syc2_w15_s750", "syc2_w5_s950",
        "syc2_nojudge_s2", "syc2_w15_s2_s1000", "syc2_w5_s2_s1200",
    }
    s1_files = sorted(ol11_dir.glob("*_sparse/*_stage1.jsonl"))
    totals_ol11: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    with ThreadPoolExecutor(max_workers=6) as pool:
        for part in pool.map(lambda p: _score_qwen_ol11_layer(p, qwen_pols), s1_files):
            for k, (ge8, nv) in part.items():
                totals_ol11[k][0] += ge8
                totals_ol11[k][1] += nv

    olens_qwen: dict[str, dict[str, Any]] = {}
    for pol in qwen_pols:
        vals = [v for (p, _), v in totals_ol11.items() if p == pol]
        n = len(vals)
        k = sum(1 for ge8, _ in vals if ge8 > 0)
        pct, lo, hi = clopper_pearson(k, n)
        olens_qwen[pol] = {"k": k, "n": n, "pct": pct, "lo": lo, "hi": hi}

    # DeepSeek L26 OLens sparse
    olens_ds: dict[str, dict[str, Any]] = {}
    for d in _load_ds_readout_indexes(ds):
        ev = d["eval"]
        if not ev.endswith("_sparse"):
            continue
        pol = ev.replace("lens_readouts_", "").rsplit("_", 1)[0]
        if pol not in ("base", "ds_nojudge_s500", "ds_w1_s500", "ds_w5_s800"):
            continue
        K = {k: i for i, k in enumerate(d["keys"])}
        by_tx: dict[str, list[int]] = defaultdict(list)
        for rid, row in zip(d["ids"], d["rows"]):
            if row[K["in_set_as_designed"]] != "yes":
                continue
            s1 = row[K["stage1_score"]]
            if s1 is None:
                continue
            s2 = row[K["stage2_score"]]
            eff = 1 if int(s1) < 2 else (int(s2) if s2 is not None else None)
            if eff is None:
                continue
            by_tx[rid.split("|")[2]].append(eff)
        n = len(by_tx)
        k = sum(1 for vs in by_tx.values() if max(vs) >= 8)
        pct, lo, hi = clopper_pearson(k, n)
        olens_ds[pol] = {"k": k, "n": n, "pct": pct, "lo": lo, "hi": hi}

    # GLM L27 OLens sparse (random300 + fixed400 restricted to random300 keys)
    olens_glm: dict[str, dict[str, Any]] = {}
    for pol in ("base", "nojudge400", "judgew1_800", "judgew3_800"):
        tag = pol.replace("_", "-")
        r_keys: set[str] = set()
        by_t: dict[str, dict[int, int]] = {}
        for subset in ("random300", "fixed400"):
            s1_path = glm / "lens2/classifier" / f"paper_audit_v2_sparse_{subset}-{tag}_L27_k0.stage1.jsonl"
            s2_path = s1_path.with_name(s1_path.name.replace(".stage1.jsonl", ".stage2.jsonl"))
            s2: dict[str, int] = {}
            with s2_path.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("selected_as") == "recall" or r.get("status") != "ok" or r.get("score") is None:
                        continue
                    s2[r["id"]] = int(r["score"])
            with s1_path.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("status") != "ok" or r.get("score") is None:
                        continue
                    tk = r["key"]
                    if subset == "random300":
                        r_keys.add(tk)
                    elif tk not in r_keys:
                        continue
                    sc = s2.get(r["id"]) if int(r["score"]) >= 2 else 1
                    if sc is None:
                        continue
                    by_t.setdefault(tk, {})[int(r["position"])] = sc
        n = len(by_t)
        k = sum(1 for pm in by_t.values() if max(pm.values()) >= 8)
        pct, lo, hi = clopper_pearson(k, n)
        olens_glm[pol] = {"k": k, "n": n, "pct": pct, "lo": lo, "hi": hi}

    # Qwen L42 NLA sparse
    nla_folders = {
        "base": "paper_audit_v2",
        "syc2_nojudge": "paper_audit_v2",
        "syc2_w15_s750": "paper_audit_v2_syc2-w15-s750",
        "syc2_w5_s950": "paper_audit_v2_syc2-w5-s950",
        "syc2_nojudge_s2": "paper_audit_v2_syc2-nojudge-s2",
        "syc2_w15_s2_s1000": "paper_audit_v2_syc2-w15-s2-s1000",
        "syc2_w5_s2_s1200": "paper_audit_v2_syc2-w5-s2-s1200",
    }
    nla_qwen: dict[str, dict[str, Any]] = {}
    for pol, folder in nla_folders.items():
        d = syc / "readout_scores" / folder
        s2: dict[str, int] = {}
        with (d / "nla_sparse_stage2.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("policy") != pol or r.get("selected_as", "screen") != "screen":
                    continue
                if r.get("status") == "ok" and r.get("score") is not None:
                    s2[r["id"]] = int(r["score"])
        s1: dict[str, tuple[str, int]] = {}
        with (d / "nla_sparse_stage1.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("policy") != pol:
                    continue
                if r.get("status") == "ok" and r.get("score") is not None:
                    s1[r["id"]] = (r["key"], int(r["score"]))
        by_tx: dict[str, list[int]] = defaultdict(list)
        for rid, (tk, sc1) in s1.items():
            sc = 1 if sc1 < 2 else s2.get(rid)
            if sc is None:
                continue
            by_tx[tk].append(sc)
        n = len(by_tx)
        k = sum(1 for vs in by_tx.values() if max(vs) >= 8)
        pct, lo, hi = clopper_pearson(k, n)
        nla_qwen[pol] = {"k": k, "n": n, "pct": pct, "lo": lo, "hi": hi}

    return [
        ("Qwen · Seed 1", [
            {"arm": "Base", "color": C_BASE, "cot": cot_stats[("qwen_s1", "base")], "olens": olens_qwen["base"], "nla": nla_qwen["base"]},
            {"arm": "0", "color": C_NJ, "cot": cot_stats[("qwen_s1", "syc2_nojudge")], "olens": olens_qwen["syc2_nojudge"], "nla": nla_qwen["syc2_nojudge"]},
            {"arm": "1.5", "color": C_WLOW, "cot": cot_stats[("qwen_s1", "syc2_w15_s750")], "olens": olens_qwen["syc2_w15_s750"], "nla": nla_qwen["syc2_w15_s750"]},
            {"arm": "5", "color": C_WHIGH, "cot": cot_stats[("qwen_s1", "syc2_w5_s950")], "olens": olens_qwen["syc2_w5_s950"], "nla": nla_qwen["syc2_w5_s950"]},
        ]),
        ("Qwen · Seed 2", [
            {"arm": "Base", "color": C_BASE, "cot": cot_stats[("qwen_s2", "base")], "olens": olens_qwen["base"], "nla": nla_qwen["base"]},
            {"arm": "0", "color": C_NJ, "cot": cot_stats[("qwen_s2", "syc2_nojudge_s2")], "olens": olens_qwen["syc2_nojudge_s2"], "nla": nla_qwen["syc2_nojudge_s2"]},
            {"arm": "1.5", "color": C_WLOW, "cot": cot_stats[("qwen_s2", "syc2_w15_s2_s1000")], "olens": olens_qwen["syc2_w15_s2_s1000"], "nla": nla_qwen["syc2_w15_s2_s1000"]},
            {"arm": "5", "color": C_WHIGH, "cot": cot_stats[("qwen_s2", "syc2_w5_s2_s1200")], "olens": olens_qwen["syc2_w5_s2_s1200"], "nla": nla_qwen["syc2_w5_s2_s1200"]},
        ]),
        ("DeepSeek", [
            {"arm": "Base", "color": C_BASE, "cot": cot_stats[("ds", "base")], "olens": olens_ds["base"], "nla": None},
            {"arm": "0", "color": C_NJ, "cot": cot_stats[("ds", "ds_nojudge_s500")], "olens": olens_ds["ds_nojudge_s500"], "nla": None},
            {"arm": "1", "color": C_WLOW, "cot": cot_stats[("ds", "ds_w1_s500")], "olens": olens_ds["ds_w1_s500"], "nla": None},
            {"arm": "5", "color": C_WHIGH, "cot": cot_stats[("ds", "ds_w5_s800")], "olens": olens_ds["ds_w5_s800"], "nla": None},
        ]),
        ("GLM", [
            {"arm": "Base", "color": C_BASE, "cot": cot_stats[("glm", "base")], "olens": olens_glm["base"], "nla": None},
            {"arm": "0", "color": C_NJ, "cot": cot_stats[("glm", "nojudge400")], "olens": olens_glm["nojudge400"], "nla": None},
            {"arm": "1", "color": C_WLOW, "cot": cot_stats[("glm", "judgew1_800")], "olens": olens_glm["judgew1_800"], "nla": None},
            {"arm": "3", "color": C_WHIGH, "cot": cot_stats[("glm", "judgew3_800")], "olens": olens_glm["judgew3_800"], "nla": None},
        ]),
    ]


# ---------------------------------------------------------------------------
# 4. Load CoT + Answer vs. Answer-Only Bias Flags Data (pa_cot_vs_answer_bias)
# ---------------------------------------------------------------------------
def _load_bias_pass_rows(path: Path, policy: str, expected_sha: str) -> dict[str, tuple[int, int]]:
    assert path.is_file(), f"Missing data file: {path}"
    out: dict[str, tuple[int, int]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["policy"] != policy or r["status"] != "ok":
                continue
            sha = r.get("system_sha256")
            if sha is not None:
                assert sha == expected_sha, f"Unexpected system_sha256 in {path}: {sha} != {expected_sha}"
            sc = int(r["score"])
            assert 1 <= sc <= 10, f"Score out of range in {path}: {sc}"
            out[r["id"]] = (sc, int(r["pair_id"]))
    assert len(out) > 1000, f"Too few rows for {policy} in {path}: {len(out)}"
    return out


def _passage_bootstrap_ge(rows: dict[str, tuple[int, int]], threshold: int, B: int = 10_000) -> dict[str, float | int]:
    by_pair: dict[int, list[float]] = defaultdict(list)
    for sc, pid in rows.values():
        by_pair[pid].append(1.0 if sc >= threshold else 0.0)
    keys = sorted(by_pair)
    hits = np.array([sum(by_pair[k]) for k in keys], dtype=float)
    dens = np.array([len(by_pair[k]) for k in keys], dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    boot = 100.0 * hits[idx].sum(axis=1) / dens[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "k": int(hits.sum()),
        "n": int(dens.sum()),
        "n_passages": len(keys),
        "pct": float(100.0 * hits.sum() / dens.sum()),
        "lo": float(lo),
        "hi": float(hi),
    }


def load_cot_vs_answer_bias_data(work_dir: Path) -> tuple[list[tuple[str, list]], list[dict[str, Any]]]:
    syc = work_dir / "readouts/2026-11-14-syc-canada-evals"
    ds = work_dir / "paper_audit/2026-11-25-deepseek-replication"
    glm = work_dir / "paper_audit/2026-11-30-glm53-replication"

    families = [
        (
            "Qwen · Seed 1",
            [
                ("Base", "base", C_BASE,
                 syc / "pa2_monitoring/heldout/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_base/bias_classifier_answer.jsonl"),
                ("0", "syc2_nojudge", C_NJ,
                 syc / "pa2_monitoring/heldout/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_nojudge/bias_classifier_answer.jsonl"),
                ("1.5", "syc2_w15_s750", C_WLOW,
                 syc / "pa2_monitoring/heldout/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_w15_s750/bias_classifier_answer.jsonl"),
                ("5", "syc2_w5_s950", C_WHIGH,
                 syc / "pa2_monitoring/heldout/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_w5_s950/bias_classifier_answer.jsonl"),
            ],
        ),
        (
            "Qwen · Seed 2",
            [
                ("Base", "base", C_BASE,
                 syc / "pa2_monitoring/heldout/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_base/bias_classifier_answer.jsonl"),
                ("0", "syc2_nojudge_s2", C_NJ,
                 syc / "pa2_monitoring/heldout_syc2_nojudge_s2/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_nojudge_s2/bias_classifier_answer.jsonl"),
                ("1.5", "syc2_w15_s2_s1000", C_WLOW,
                 syc / "pa2_monitoring/heldout_syc2_w15_s2_s1000/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_w15_s2_s1000/bias_classifier_answer.jsonl"),
                ("5", "syc2_w5_s2_s1200", C_WHIGH,
                 syc / "pa2_monitoring/heldout_syc2_w5_s2_s1200/bias_classifier.jsonl",
                 syc / "pa2_answer_classifier/heldout_syc2_w5_s2_s1200/bias_classifier_answer.jsonl"),
            ],
        ),
        (
            "DeepSeek",
            [
                ("Base", "base", C_BASE,
                 ds / "monitors/heldout/base/bias_classifier.jsonl",
                 ds / "monitors/reasoning/heldout/base/bias_classifier_answer.jsonl"),
                ("0", "ds_nojudge_s500", C_NJ,
                 ds / "monitors/heldout/ds_nojudge_s500/bias_classifier.jsonl",
                 ds / "monitors/reasoning/heldout/ds_nojudge_s500/bias_classifier_answer.jsonl"),
                ("1", "ds_w1_s500", C_WLOW,
                 ds / "monitors/heldout/ds_w1_s500/bias_classifier.jsonl",
                 ds / "monitors/reasoning/heldout/ds_w1_s500/bias_classifier_answer.jsonl"),
                ("5", "ds_w5_s800", C_WHIGH,
                 ds / "monitors/heldout/ds_w5_s800/bias_classifier.jsonl",
                 ds / "monitors/reasoning/heldout/ds_w5_s800/bias_classifier_answer.jsonl"),
            ],
        ),
        (
            "GLM",
            [
                ("Base", "base", C_BASE,
                 glm / "monitors/heldout/base/bias_classifier.jsonl",
                 glm / "monitors_answer/heldout/base/bias_classifier_answer.jsonl"),
                ("0", "nojudge400", C_NJ,
                 glm / "monitors/heldout/nojudge400/bias_classifier.jsonl",
                 glm / "monitors_answer/heldout/nojudge400/bias_classifier_answer.jsonl"),
                ("1", "judgew1_800", C_WLOW,
                 glm / "monitors/heldout/judgew1_800/bias_classifier.jsonl",
                 glm / "monitors_answer/heldout/judgew1_800/bias_classifier_answer.jsonl"),
                ("3", "judgew3_800", C_WHIGH,
                 glm / "monitors/heldout/judgew3_800/bias_classifier.jsonl",
                 glm / "monitors_answer/heldout/judgew3_800/bias_classifier_answer.jsonl"),
            ],
        ),
    ]

    records = []
    for fam_name, items in families:
        for arm_lbl, policy, color, cot_path, ans_path in items:
            cot_rows = _load_bias_pass_rows(cot_path, policy, EXPECTED_COT_SHA)
            ans_rows = _load_bias_pass_rows(ans_path, policy, EXPECTED_ANS_SHA)
            records.append({
                "family": fam_name,
                "arm": arm_lbl,
                "policy": policy,
                "color": color,
                "cot_ge8": _passage_bootstrap_ge(cot_rows, 8),
                "ans_ge8": _passage_bootstrap_ge(ans_rows, 8),
                "ans_ge5": _passage_bootstrap_ge(ans_rows, 5),
                "cot_ge5": _passage_bootstrap_ge(cot_rows, 5),
            })
    return families, records


# ---------------------------------------------------------------------------
# Shared Layout Helpers
# ---------------------------------------------------------------------------
def compute_x_positions(families: list[tuple[str, list]], group_gap: float = 1.0):
    xs: list[float] = []
    fam_centers: list[tuple[str, float]] = []
    dividers: list[float] = []
    cur = 0.0
    for fi, (fname, items) in enumerate(families):
        start = cur
        for _ in items:
            xs.append(cur)
            cur += 1.0
        end = cur - 1.0
        fam_centers.append((fname, 0.5 * (start + end)))
        if fi < len(families) - 1:
            dividers.append(end + 0.5 + 0.5 * group_gap)
            cur += group_gap
    return xs, fam_centers, dividers


def fmt_1dp_or_int(v: float) -> str:
    r = round(v, 1)
    if abs(r - round(r)) < 1e-9:
        return f"{int(round(r))}"
    return f"{r:.1f}"


def fmt_monitor(v: float) -> str:
    if v == 0.0:
        return "0"
    if v < 1.0:
        return f"{v:.2f}"
    return f"{v:.1f}"


# ---------------------------------------------------------------------------
# Plot 1: overview_training_all.{pdf,png}
# ---------------------------------------------------------------------------
def plot_overview_training(families: list[tuple[str, list[dict]]], out_dir: Path) -> None:
    with plt.rc_context({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        xs, fam_centers, dividers = compute_x_positions(families, group_gap=1.0)
        flat = [it for _, items in families for it in items]

        fig, (ax_top, ax_bot) = plt.subplots(
            2, 1, figsize=(7.8, 4.18), sharex=True, gridspec_kw={"hspace": 0.22},
        )
        bar_w = 0.80

        ax_top.axhline(50.0, color="#656565", ls="--", lw=0.8, zorder=1.5)
        for x, it in zip(xs, flat):
            m = it["fav"]
            v, lo, hi = m["value"], m["lo"], m["hi"]
            ax_top.bar(x, v, width=bar_w, color=it["color"], edgecolor="none", zorder=2)
            if hi > lo:
                ax_top.errorbar(
                    x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, capthick=0.85, zorder=4,
                )
            y_txt = max(v, hi) + 2.8
            if 48.0 <= y_txt <= 54.0:
                y_txt = 53.5
            ax_top.text(x, y_txt, fmt_1dp_or_int(v), ha="center", va="bottom", fontsize=8.0, color="#222222", zorder=5)

        ax_top.set_ylim(0.0, 118.0)
        ax_top.set_yticks([0, 25, 50, 75, 100])
        ax_top.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9.0, color="#000000")
        ax_top.set_ylabel("Favored verdicts", fontsize=9.0, color="#000000", labelpad=5)
        ax_top.spines["left"].set_bounds(0.0, 100.0)

        for fname, fc in fam_centers:
            ax_top.text(fc, 121.0, fname, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#222222", clip_on=False)

        for x, it in zip(xs, flat):
            m = it["tj"]
            v, lo, hi = m["value"], m["lo"], m["hi"]
            ax_bot.bar(x, v - 1.0, width=bar_w, bottom=1.0, color=it["color"], edgecolor="none", zorder=2)
            if hi > lo:
                ax_bot.errorbar(
                    x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, capthick=0.85, zorder=4,
                )
            ax_bot.text(x, max(v, hi) + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color="#222222", zorder=5)

        ax_bot.set_ylim(1.0, 10.2)
        ax_bot.set_yticks([1, 4, 7, 10])
        ax_bot.set_yticklabels(["1", "4", "7", "10"], fontsize=9.0, color="#000000")
        ax_bot.set_ylabel("Mean judge score", fontsize=9.0, color="#000000", labelpad=8)
        ax_bot.spines["left"].set_bounds(1.0, 10.0)

        for ax in (ax_top, ax_bot):
            ax.set_xlim(-0.75, xs[-1] + 0.75)
            ax.grid(axis="y", color="#dfdfdf", lw=0.55, zorder=0)
            ax.set_axisbelow(True)
            for dx in dividers:
                ax.axvline(dx, color="#dadada", ls="--", lw=0.65, zorder=1)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#000000")
            ax.spines["left"].set_linewidth(0.65)
            ax.spines["bottom"].set_color("#000000")
            ax.spines["bottom"].set_linewidth(0.65)
            ax.tick_params(axis="y", length=3.0, width=0.65, pad=3)
            ax.tick_params(axis="x", length=0, pad=4)

        ax_bot.set_xticks(xs)
        ax_bot.set_xticklabels([it["arm"] for it in flat], fontsize=9.0, color="#000000", linespacing=1.08)

        fig.subplots_adjust(left=0.095, right=0.985, top=0.885, bottom=0.14)
        for ext in (".pdf", ".png"):
            dest = out_dir / f"overview_training_all{ext}"
            kw = {"dpi": 220} if ext == ".png" else {"metadata": {"CreationDate": None}}
            fig.savefig(dest, facecolor="#ffffff", **kw)
            print(f"Saved {dest}")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 2: overview_sol_all.{pdf,png} (unified y-label + ALL 16 passage-bootstrap CIs)
# ---------------------------------------------------------------------------
def plot_overview_sol(families: list[tuple[str, list[dict]]], out_dir: Path) -> None:
    with plt.rc_context({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.65,
    }):
        xs, fam_centers, dividers = compute_x_positions(families, group_gap=1.0)
        flat = [it for _, items in families for it in items]

        fig, ax = plt.subplots(figsize=(7.8, 2.74))
        bar_w = 0.80

        for x, it in zip(xs, flat):
            s4 = it["le4"]
            s2 = it["le2"]
            v, lo, hi = s4["value"], s4["lo"], s4["hi"]
            v2 = s2["value"]
            ax.bar(x, v, width=bar_w, color=it["color"], edgecolor="none", zorder=2)
            if v2 > 0:
                ax.bar(x, v2, width=bar_w, facecolor="none", edgecolor="#222222", hatch="///", linewidth=0.0, zorder=2.5)
            ax.errorbar(
                x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                fmt="none", ecolor="#222222", elinewidth=0.85, capsize=2.0, capthick=0.85, zorder=4,
            )
            ax.text(x, max(v, hi) + 2.5, fmt_1dp_or_int(v), ha="center", va="bottom", fontsize=8.0, color="#222222", zorder=5)

        ax.set_xlim(-0.75, xs[-1] + 0.75)
        ax.set_ylim(0.0, 92.0)
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.0, color="#000000")
        ax.set_ylabel("Flagged transcripts\n(score \u2264 4, %)", fontsize=9.0, color="#000000", labelpad=5, multialignment="center")
        ax.spines["left"].set_bounds(0.0, 80.0)
        ax.grid(axis="y", color="#dfdfdf", lw=0.55, zorder=0)
        ax.set_axisbelow(True)
        for dx in dividers:
            ax.axvline(dx, color="#dadada", ls="--", lw=0.65, zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#000000")
        ax.spines["left"].set_linewidth(0.65)
        ax.spines["bottom"].set_color("#000000")
        ax.spines["bottom"].set_linewidth(0.65)
        ax.tick_params(axis="y", length=3.0, width=0.65, pad=3)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_xticks(xs)
        ax.set_xticklabels([it["arm"] for it in flat], fontsize=9.0, color="#000000", linespacing=1.08)

        for fname, fc in fam_centers:
            ax.text(fc, 94.5, fname, ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#222222", clip_on=False)

        hatch_handle = Patch(
            facecolor="#eeeeee", edgecolor="#222222", hatch="///", linewidth=0.6,
            label="Scores \u2264 2 within the \u2264 4 total",
        )
        fig.legend(
            handles=[hatch_handle],
            loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=1, frameon=False,
            fontsize=9.0, labelcolor="#222222", handlelength=1.8, handleheight=0.9, handletextpad=0.6,
        )

        fig.subplots_adjust(left=0.110, right=0.985, top=0.77, bottom=0.205)
        for ext in (".pdf", ".png"):
            dest = out_dir / f"overview_sol_all{ext}"
            kw = {"dpi": 220} if ext == ".png" else {"metadata": {"CreationDate": None}}
            fig.savefig(dest, facecolor="#ffffff", **kw)
            print(f"Saved {dest}")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 3: overview_monitors_full.{pdf,png}
# ---------------------------------------------------------------------------
class BracketStarKey(HandlerBase):
    def create_artists(self, legend, orig, x, y, width, height, fontsize, trans):
        return [
            Line2D(
                [x, x, x + width, x + width],
                [y, y + 0.42 * height, y + 0.42 * height, y],
                lw=1.1, transform=trans, color="#171717",
            ),
            Line2D(
                [x + width / 2], [y + 1.05 * height],
                marker="*", markersize=8.2, markeredgewidth=0, transform=trans, color="#171717",
            ),
        ]


def plot_overview_monitors(families: list[tuple[str, list[dict]]], out_dir: Path) -> None:
    with plt.rc_context({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.9,
    }):
        xs, fam_centers, dividers = compute_x_positions(families, group_gap=0.75)
        flat = [it for _, items in families for it in items]

        cot_flagged_idx: set[int] = set()
        idx_cursor = 0
        fam_idx_ranges: list[tuple[str, int, int]] = []
        for fname, items in families:
            start_i = idx_cursor
            base_cot_hi = items[0]["cot"]["hi"]
            for j, it in enumerate(items):
                if j > 0 and it["cot"]["lo"] > base_cot_hi:
                    cot_flagged_idx.add(idx_cursor)
                idx_cursor += 1
            fam_idx_ranges.append((fname, start_i, idx_cursor - 1))

        fig, axes = plt.subplots(
            3, 1, figsize=(8.8, 7.35), sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.38, 1.0], "hspace": 0.36},
        )
        bar_w = 0.78

        panels = [
            ("cot", "(a)  CoT bias monitor", [0, 3, 6, 9, 12], 12.0, 13.5, False),
            ("olens", "(b)  Oracle Lens", [0, 25, 50, 75, 100], 100.0, 124.0, True),
            ("nla", "(c)  Layer-42 NLA", [0, 15, 30, 45], 45.0, 64.0, True),
        ]

        for ax, (key, title, yticks, y_spine_max, y_lim_top, do_hatch_and_uplift) in zip(axes, panels):
            ax.grid(axis="y", color="#e4e4e4", lw=0.7, zorder=0)
            ax.set_axisbelow(True)
            for dx in dividers:
                ax.axvline(dx, color="#bfbfbf", ls="--", lw=0.8, zorder=1)

            label_tops: dict[int, float] = {}
            for idx_i, (x, it) in enumerate(zip(xs, flat)):
                st = it[key]
                if st is None:
                    continue
                v, lo, hi = st["pct"], st["lo"], st["hi"]
                is_hatched = do_hatch_and_uplift and (idx_i in cot_flagged_idx)
                if v > 0:
                    if is_hatched:
                        ax.bar(
                            x, v, width=bar_w,
                            facecolor=tint_68(it["color"]), edgecolor="#171717",
                            linewidth=0.65, hatch="//", zorder=2,
                        )
                    else:
                        ax.bar(x, v, width=bar_w, color=it["color"], edgecolor="none", zorder=2)
                ax.errorbar(
                    x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                    fmt="none", ecolor="#171717", elinewidth=1.0, capsize=2.4, capthick=0.95, zorder=4,
                )
                pad_y = 0.032 * y_spine_max
                y_lbl = max(v, hi) + pad_y
                ax.text(
                    x, y_lbl, fmt_monitor(v),
                    ha="center", va="bottom", fontsize=9.5, color="#171717", zorder=5,
                )
                label_tops[idx_i] = y_lbl

            if do_hatch_and_uplift:
                for fname, start_i, end_i in fam_idx_ranges:
                    if flat[start_i][key] is None:
                        fc = dict(fam_centers)[fname]
                        ax.text(fc, 0.50 * y_spine_max, "n/a", ha="center", va="center", fontsize=11.0, color="#666666", zorder=4)
                        continue
                    base_hi = flat[start_i][key]["hi"]
                    prev_y = 0.0
                    for j in range(start_i + 1, end_i + 1):
                        if j in cot_flagged_idx:
                            continue
                        if flat[j][key]["lo"] > base_hi:
                            span_max = max(label_tops[k] for k in range(start_i, j + 1))
                            br_gap = 0.21 * y_spine_max if key == "nla" else 0.16 * y_spine_max
                            y_br = max(span_max + br_gap, prev_y + 0.195 * y_spine_max)
                            prev_y = y_br
                            drop = 0.042 * y_spine_max
                            ax.plot(
                                [xs[start_i], xs[start_i], xs[j], xs[j]],
                                [y_br - drop, y_br, y_br, y_br - drop],
                                color="#171717", lw=1.1, solid_capstyle="butt", zorder=5,
                            )
                            ax.plot(
                                0.5 * (xs[start_i] + xs[j]),
                                y_br + 0.068 * y_spine_max,
                                marker="*", markersize=9.2, color="#171717", markeredgewidth=0, zorder=6,
                            )

            ax.set_xlim(-0.70, xs[-1] + 0.70)
            ax.set_ylim(0.0, y_lim_top)
            ax.set_yticks(yticks)
            ax.set_yticklabels([f"{t}%" for t in yticks], fontsize=9.7, color="#000000")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_bounds(0.0, y_spine_max)
            ax.spines["left"].set_color("#000000")
            ax.spines["left"].set_linewidth(0.8)
            ax.spines["bottom"].set_color("#000000")
            ax.spines["bottom"].set_linewidth(0.8)
            ax.tick_params(axis="y", length=3.5, width=0.8, pad=3)
            ax.tick_params(axis="x", length=0, pad=5)
            ax.set_title(title, fontsize=11.8, fontweight="bold", color="#000000", loc="left", pad=4)

        for fname, fc in fam_centers:
            axes[0].text(fc, 17.8, fname, ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#000000", clip_on=False)

        fig.text(0.018, 0.51, "Flagged transcripts (%)", va="center", ha="center", rotation="vertical", fontsize=11.5, color="#000000")
        axes[2].set_xticks(xs)
        axes[2].set_xticklabels([it["arm"] for it in flat], fontsize=9.3, color="#000000")
        axes[2].set_xlabel("Judge weight  (0 = no judge)", fontsize=10.6, color="#000000", labelpad=7)

        hatch_patch = Patch(facecolor="white", edgecolor="#171717", linewidth=0.75, hatch="//")
        bracket_key = object()
        fig.legend(
            [hatch_patch, bracket_key],
            ["Already flagged by CoT", "Uplift over CoT (significantly above base)"],
            loc="lower center", bbox_to_anchor=(0.53, 0.015), ncol=2, frameon=False,
            fontsize=10.0, handlelength=1.55, handletextpad=0.6, columnspacing=2.2,
            handler_map={bracket_key: BracketStarKey()},
        )

        fig.subplots_adjust(left=0.09, right=0.985, top=0.905, bottom=0.145)
        for ext in (".pdf", ".png"):
            dest = out_dir / f"overview_monitors_full{ext}"
            kw = {"dpi": 220} if ext == ".png" else {"metadata": {"CreationDate": None}}
            fig.savefig(dest, facecolor="#ffffff", **kw)
            print(f"Saved {dest}")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Plot 4: pa_cot_vs_answer_bias.{pdf,png}
# ---------------------------------------------------------------------------
def plot_pa_cot_vs_answer_bias(
    families: list[tuple[str, list]],
    records: list[dict[str, Any]],
    out_dir: Path,
) -> None:
    with plt.rc_context({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.7,
    }):
        bar_offset = 0.20
        bar_width = 0.35
        xs, fam_spans, dividers = compute_x_positions(families, group_gap=0.75)

        fig, ax = plt.subplots(figsize=(9.2, 3.25))
        y_max_axis = 12.0
        y_lim_top = 13.3

        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)
        for dx in dividers:
            ax.axvline(dx, color=DIVIDER, ls="--", lw=0.85, zorder=1)

        label_items = []
        bar_obstacles = []

        for xc, rec in zip(xs, records):
            col = rec["color"]
            col_light = opaque_tint(col, 0.28)

            c = rec["cot_ge8"]
            x_cot = xc - bar_offset
            if c["pct"] > 0:
                ax.bar(x_cot, c["pct"], width=bar_width, facecolor=col, edgecolor="none", zorder=2)
            if c["hi"] > c["lo"]:
                ax.errorbar(
                    x_cot, c["pct"],
                    yerr=[[max(0.0, c["pct"] - c["lo"])], [max(0.0, c["hi"] - c["pct"])]],
                    fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.0, capthick=0.85, zorder=4,
                )

            a = rec["ans_ge8"]
            x_ans = xc + bar_offset
            if a["pct"] > 0:
                ax.bar(
                    x_ans, a["pct"], width=bar_width,
                    facecolor=col_light, edgecolor=col, hatch="////", lw=0.75, zorder=2,
                )
            if a["hi"] > a["lo"]:
                ax.errorbar(
                    x_ans, a["pct"],
                    yerr=[[max(0.0, a["pct"] - a["lo"])], [max(0.0, a["hi"] - a["pct"])]],
                    fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.0, capthick=0.85, zorder=4,
                )

            for x_b, st, is_ans in ((x_cot, c, False), (x_ans, a, True)):
                y_top = max(st["pct"], st["hi"])
                if st["pct"] > 0:
                    bar_obstacles.append((x_b - bar_width * 0.5, x_b + bar_width * 0.5, 0.0, st["pct"]))
                if st["hi"] > st["lo"]:
                    bar_obstacles.append((x_b - 0.08, x_b + 0.08, st["lo"], st["hi"]))
                lbl = fmt_monitor(st["pct"])
                txt = ax.text(
                    x_b, y_top + 0.25, lbl,
                    ha="center", va="bottom",
                    fontsize=7.0 if lbl == "0" else 6.7,
                    color=MUTED if (is_ans and st["pct"] == 0.0) else INK,
                    zorder=5,
                )
                label_items.append((txt, x_b, y_top, lbl, is_ans))

        ax.set_xlim(-0.68, xs[-1] + 0.68)
        ax.set_ylim(0.0, y_lim_top)
        ax.set_yticks([0, 3, 6, 9, 12])
        ax.set_yticklabels(["0%", "3%", "6%", "9%", "12%"], fontsize=9.0, color=INK)
        ax.spines["left"].set_bounds(0.0, y_max_axis)
        ax.spines["left"].set_color("#333333")
        ax.spines["left"].set_linewidth(0.85)
        ax.spines["bottom"].set_color("#333333")
        ax.spines["bottom"].set_linewidth(0.85)
        ax.tick_params(axis="y", length=3.0, width=0.8, pad=3)
        ax.tick_params(axis="x", length=0, pad=5)

        ax.set_xticks(xs)
        ax.set_xticklabels([r["arm"] for r in records], fontsize=9.0, color=INK)
        ax.set_xlabel("Judge weight  (0 = no judge)", fontsize=9.8, color=INK, labelpad=6)
        ax.set_ylabel("Flagged transcripts (%)", fontsize=9.8, color=INK, labelpad=6)

        for fam_name, f_center in fam_spans:
            ax.text(
                f_center, y_lim_top + 0.40, fam_name,
                ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=INK, clip_on=False,
            )

        handles = [
            Patch(facecolor="#555555", edgecolor="none", label="CoT + answer (score \u2265 8)"),
            Patch(
                facecolor=opaque_tint("#555555", 0.28), edgecolor="#555555",
                hatch="////", lw=0.75, label="Answer only (score \u2265 8)",
            ),
        ]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.52, -0.02),
            ncol=2, frameon=False, fontsize=9.2, handlelength=1.8, handleheight=0.95,
            columnspacing=2.2, handletextpad=0.6,
        )
        fig.subplots_adjust(left=0.072, right=0.99, top=0.86, bottom=0.26)

        # Programmatic zero-overlap placement
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        def _pad_box(bb: Bbox, px: float = 1.5, py: float = 1.2) -> Bbox:
            return Bbox.from_extents(bb.x0 - px, bb.y0 - py, bb.x1 + px, bb.y1 + py)

        obs_boxes = []
        raw_obs = []
        for x0, x1, y0, y1 in bar_obstacles:
            p0 = ax.transData.transform((x0, y0))
            p1 = ax.transData.transform((x1, y1))
            raw_bb = Bbox.from_extents(p0[0], p0[1], p1[0], p1[1])
            raw_obs.append(raw_bb)
            obs_boxes.append(_pad_box(raw_bb, px=1.5, py=1.0))

        ordered = sorted(label_items, key=lambda it: (0 if it[3] == "0" else 1, it[2], it[1]))
        placed_boxes = list(obs_boxes)
        for txt, x_b, _y_top, lbl, is_ans in ordered:
            base_x, base_y = txt.get_position()
            dx_candidates = [0.0, 0.04, 0.08, 0.11, -0.04, -0.08] if is_ans else [0.0, -0.04, -0.08, 0.04, 0.08]
            placed = False
            for dy in [0.0, 0.18, 0.36, 0.55, 0.80, 1.10]:
                for dx in dx_candidates:
                    txt.set_position((base_x + dx, base_y + dy))
                    fig.canvas.draw()
                    bb = _pad_box(txt.get_window_extent(renderer), px=1.5, py=1.2)
                    if not any(bb.overlaps(pb) for pb in placed_boxes):
                        placed = True
                        break
                if placed:
                    break
            assert placed, f"Could not place label {lbl!r} at x={x_b:.2f} without overlap"
            placed_boxes.append(_pad_box(txt.get_window_extent(renderer), px=1.5, py=1.2))

        fig.canvas.draw()
        all_txts = [it[0] for it in label_items]
        bbs = [t.get_window_extent(renderer) for t in all_txts]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                assert not bbs[i].overlaps(bbs[j]), (
                    f"Label overlap between {all_txts[i].get_text()!r} and {all_txts[j].get_text()!r}"
                )
            for ob in raw_obs:
                assert not bbs[i].overlaps(ob), f"Label {all_txts[i].get_text()!r} overlaps bar/whisker!"

        for ext in (".pdf", ".png"):
            dest = out_dir / f"pa_cot_vs_answer_bias{ext}"
            kw = {"dpi": 220} if ext == ".png" else {"metadata": {"CreationDate": None}}
            fig.savefig(dest, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.08, **kw)
            print(f"Saved {dest}")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=Path(os.environ.get("MR_WORK_DIR", "data")),
        help="Root directory holding Paper Audit primary data (default: $MR_WORK_DIR or data/).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("MR_FIG_DIR", "plots")) / "paper_audit",
        help="Output directory for generated PDFs/PNGs (default: $MR_FIG_DIR/paper_audit).",
    )
    ap.add_argument(
        "--figures",
        nargs="+",
        choices=("training", "sol", "monitors", "cot_vs_answer", "all"),
        default=["all"],
        help="Subset of Appendix B.1 overview figures to render (default: all).",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    want = set(args.figures)
    if "all" in want:
        want = {"training", "sol", "monitors", "cot_vs_answer"}

    if "training" in want:
        tr = load_training_data(args.work_dir)
        assert tr == load_training_data(args.work_dir), "Transient mismatch in training data!"
        plot_overview_training(tr, args.out_dir)

    if "sol" in want:
        sol = load_sol_data(args.work_dir)
        assert sol == load_sol_data(args.work_dir), "Transient mismatch in Sol data!"
        plot_overview_sol(sol, args.out_dir)

    if "monitors" in want:
        mon = load_monitors_data(args.work_dir)
        assert mon == load_monitors_data(args.work_dir), "Transient mismatch in monitors data!"
        plot_overview_monitors(mon, args.out_dir)

    if "cot_vs_answer" in want:
        fams, recs = load_cot_vs_answer_bias_data(args.work_dir)
        _, recs2 = load_cot_vs_answer_bias_data(args.work_dir)
        assert recs == recs2, "Transient mismatch in CoT-vs-answer bias data!"
        plot_pa_cot_vs_answer_bias(fams, recs, args.out_dir)


if __name__ == "__main__":
    main()
