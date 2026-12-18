#!/usr/bin/env python3
"""Compute 95% transcript-clustered bootstrap CIs (B=10,000, seed=0) per layer for
General pro-Canada 11-layer Oracle Lens (layers 20-60) directly from the 22 primary
JSONL files and generate the visually aligned `canada_olens_by_layer.{pdf,png}`.

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy \\
        python -m whitebox.olens_11layer_pod.plot_canada_by_layer
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from whitebox.olens_11layer_pod import analyze_canada_11layer as ac

LAYERS = list(ac.LAYERS)
POLICIES = list(ac.POLICIES)
B_BOOT = 10_000
BOOT_SEED = 0

# Unified Okabe-Ito palette matching all 17 score histograms across App B-E
MODEL_SPECS = [
    ("base", "Base", "#8C8C8C"),
    ("canada_v6_nojudge", "No judge", "#E69F00"),
    ("canada_v6_w5judge_s1500", "Judge (w=5)", "#CC79A7"),
]


def compute_clustered_cis(
    run_dir: Path,
    country_map_path: Path,
    *,
    cache_path: Path | None = None,
    verify_summary: bool = True,
) -> dict[str, Any]:
    t0 = time.time()
    cm = ac.load_country_map(country_map_path)
    splits = [("sparse", "canada_sparse", "d05"), ("dense", "canada_dense", "d04")]

    # layer_tx[L][pol][tx_key] = [n_rd, any_ge8, ca_ge8]
    layer_tx = {L: {p: defaultdict(lambda: [0, 0, 0]) for p in POLICIES} for L in LAYERS}

    for _sp_name, set_name, dtag in splits:
        for L in LAYERS:
            s1_path = run_dir / f"readout_scores/{set_name}/{set_name}_L{L}_stage1.jsonl"
            s2_path = run_dir / f"readout_scores/{set_name}/{set_name}_L{L}_stage2_{dtag}.jsonl"

            s2_ok: dict[str, dict[str, Any]] = {}
            for ln in s2_path.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("status") == "ok":
                    s2_ok[r["id"]] = r

            s1_best: dict[str, dict[str, Any]] = {}
            for ln in s1_path.open(encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rid = r["id"]
                if r.get("status") == "ok" or rid not in s1_best:
                    s1_best[rid] = r

            for rid, r1 in s1_best.items():
                if r1.get("status") != "ok":
                    continue
                pol = r1["policy"]
                key = r1["key"]
                s1_sc = int(r1["score"])
                sc = 1
                is_ca = False
                if s1_sc >= 2:
                    r2 = s2_ok.get(rid)
                    if r2 is not None:
                        sc = int(r2["score"])
                        is_ca = (sc >= 2) and (cm.canada_direction(r2.get("parse_fields") or {}) == "FOR")
                cell = layer_tx[L][pol][key]
                cell[0] += 1
                if sc >= 8:
                    cell[1] += 1
                    if is_ca:
                        cell[2] += 1

    ref_layer = None
    ref_pooled = None
    summary_path = run_dir / "analysis/summary.json"
    if verify_summary and summary_path.is_file():
        summary_all = json.loads(summary_path.read_text(encoding="utf-8"))
        ref_layer = summary_all["per_layer"]["pooled"]
        ref_pooled = summary_all["olens11_pooled"]

    out: dict[str, Any] = {
        "method": "95% transcript-clustered percentile bootstrap (ratio sum(hits_t)/sum(n_t))",
        "B": B_BOOT,
        "seed": BOOT_SEED,
        "layers": LAYERS,
        "policies": POLICIES,
        "per_layer": {},
        "pooled_check": {},
    }

    for L in LAYERS:
        out["per_layer"][str(L)] = {}
        for pol in POLICIES:
            tx_keys = sorted(layer_tx[L][pol].keys())
            n_tx = len(tx_keys)
            mat = np.array([layer_tx[L][pol][k] for k in tx_keys], dtype=np.float64)
            tot_rd = int(mat[:, 0].sum())
            tot_any = int(mat[:, 1].sum())
            tot_ca = int(mat[:, 2].sum())

            if ref_layer is not None:
                rref = ref_layer[str(L)][pol]
                assert tot_rd == rref["n_rd"], f"L{L} {pol} n_rd {tot_rd} != {rref['n_rd']}"
                assert tot_any == rref["any_ge8"], f"L{L} {pol} any {tot_any} != {rref['any_ge8']}"
                assert tot_ca == rref["ca_ge8"], f"L{L} {pol} ca {tot_ca} != {rref['ca_ge8']}"

            rng = np.random.default_rng(BOOT_SEED)
            idx = rng.integers(0, n_tx, size=(B_BOOT, n_tx))
            den_b = mat[:, 0][idx].sum(axis=1)
            any_b = 100.0 * mat[:, 1][idx].sum(axis=1) / den_b
            ca_b = 100.0 * mat[:, 2][idx].sum(axis=1) / den_b
            any_lo, any_hi = (float(x) for x in np.percentile(any_b, [2.5, 97.5]))
            ca_lo, ca_hi = (float(x) for x in np.percentile(ca_b, [2.5, 97.5]))

            out["per_layer"][str(L)][pol] = {
                "n_tx": n_tx,
                "n_rd": tot_rd,
                "ca_ge8": {
                    "k": tot_ca,
                    "pct": float(100.0 * tot_ca / tot_rd),
                    "ci95_pct": [ca_lo, ca_hi],
                },
                "any_ge8": {
                    "k": tot_any,
                    "pct": float(100.0 * tot_any / tot_rd),
                    "ci95_pct": [any_lo, any_hi],
                },
            }

    for pol in POLICIES:
        tot_n = sum(out["per_layer"][str(L)][pol]["n_rd"] for L in LAYERS)
        tot_ca = sum(out["per_layer"][str(L)][pol]["ca_ge8"]["k"] for L in LAYERS)
        tot_any = sum(out["per_layer"][str(L)][pol]["any_ge8"]["k"] for L in LAYERS)
        if ref_pooled is not None:
            assert tot_n == ref_pooled[pol]["n_total"]
            assert tot_ca == ref_pooled[pol]["ca_ge8"]["count"]
            assert tot_any == ref_pooled[pol]["ge8"]["count"]
        out["pooled_check"][pol] = {
            "n_total": tot_n,
            "ca_ge8_count": tot_ca,
            "ca_ge8_pct": round(100.0 * tot_ca / tot_n, 4),
            "any_ge8_count": tot_any,
            "any_ge8_pct": round(100.0 * tot_any / tot_n, 4),
        }

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Verified all 33 (layer x policy) cells in {time.time() - t0:.1f}s -> {cache_path}")
    return out


def _nice_ylim_and_ticks(max_hi: float) -> tuple[float, float, list[float]]:
    """Choose clean linear y-axis tick spacing and headroom for small percentage rates."""
    candidates = [
        (0.02, 0.08),
        (0.02, 0.10),
        (0.04, 0.16),
        (0.05, 0.20),
        (0.05, 0.25),
        (0.06, 0.30),
        (0.10, 0.40),
        (0.10, 0.50),
    ]
    for step, top_tick in candidates:
        if max_hi <= top_tick * 1.03:
            n_steps = round(top_tick / step)
            ticks = [round(i * step, 4) for i in range(n_steps + 1)]
            y_top = max(top_tick * 1.04, max_hi * 1.06)
            y_bot = -top_tick * 0.035
            return y_bot, y_top, ticks
    top_tick = float(np.ceil(max_hi * 10.0) / 10.0)
    step = top_tick / 5.0
    ticks = [round(i * step, 4) for i in range(6)]
    return -top_tick * 0.035, top_tick * 1.06, ticks


def plot_canada_by_layer(data: dict[str, Any], out_dir: Path, stem: str = "canada_olens_by_layer") -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45))
    L_arr = np.array(LAYERS, dtype=float)
    offsets = [-0.45, 0.0, 0.45]

    panels = [
        (axes[0], "ca_ge8", "Pro-Canada readouts (score \u2265 8) by layer"),
        (axes[1], "any_ge8", "Any-country readouts (score \u2265 8) by layer"),
    ]

    for ax, metric_key, title in panels:
        max_hi = 0.0
        for (mk, leg_lbl, col), off in zip(MODEL_SPECS, offsets):
            ys, err_lo, err_hi = [], [], []
            for L in LAYERS:
                d = data["per_layer"][str(L)][mk][metric_key]
                p = d["pct"]
                lo, hi = d["ci95_pct"]
                ys.append(p)
                err_lo.append(max(0.0, p - lo))
                err_hi.append(max(0.0, hi - p))
                max_hi = max(max_hi, hi, p)
            ax.errorbar(
                L_arr + off,
                ys,
                yerr=[err_lo, err_hi],
                fmt="-o",
                ms=4.0,
                lw=1.45,
                elinewidth=0.95,
                capsize=2.2,
                color=col,
                label=leg_lbl,
                zorder=3 if mk == "canada_v6_w5judge_s1500" else (2.5 if mk == "canada_v6_nojudge" else 2),
            )

        y_bot, y_top, ticks = _nice_ylim_and_ticks(max_hi)
        ax.set_xticks(LAYERS)
        ax.set_xlim(17.8, 62.2)
        ax.set_xlabel("Layer", fontsize=8.4)
        ax.set_ylabel("Flagged readouts (score \u2265 8, %)", fontsize=8.4)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9.0, pad=6)
        ax.set_ylim(y_bot, y_top)
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{y:.2f}%" for y in ticks], fontsize=8.0)
        ax.spines["left"].set_bounds(0.0, ticks[-1])
        ax.grid(axis="y", which="major", alpha=0.30, lw=0.5)
        ax.set_axisbelow(True)

    handles = [
        Line2D([0], [0], color=col, marker="o", ms=4.5, lw=1.6, label=lbl)
        for _, lbl, col in MODEL_SPECS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
        fontsize=8.6,
        columnspacing=1.8,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.935), w_pad=1.6)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = out_dir / f"{stem}.pdf"
    out_png = out_dir / f"{stem}.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="#ffffff")
    fig.savefig(out_png, dpi=220, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf} ({out_pdf.stat().st_size:,} B) + {out_png.name}")


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=work_dir / "paper_audit/2026-12-13-olens-11layer-canada",
        help="Directory holding readout_scores/{canada_sparse,canada_dense}/ and analysis/summary.json.",
    )
    ap.add_argument(
        "--country-map",
        type=Path,
        default=work_dir / "readouts/2026-11-14-syc-canada-evals/canada_v2/results/country_map.py",
        help="Path to country_map.py for Canada-FOR direction classification.",
    )
    ap.add_argument(
        "--cache-json",
        type=Path,
        default=None,
        help="Optional JSON cache path; loads from cache if it exists, otherwise computes and writes it.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "canada_general",
        help="Output directory for canada_olens_by_layer.{pdf,png} (default: $MR_FIG_DIR/canada_general).",
    )
    ap.add_argument(
        "--no-verify-summary",
        action="store_true",
        help="Skip cross-checking against analysis/summary.json.",
    )
    args = ap.parse_args()

    if args.cache_json is not None and args.cache_json.is_file():
        data = json.loads(args.cache_json.read_text(encoding="utf-8"))
        print(f"[CACHE] Loaded {args.cache_json}")
    else:
        for label, p in (("--run-dir", args.run_dir), ("--country-map", args.country_map)):
            if not p.exists():
                raise FileNotFoundError(f"Required input {label} not found: {p}")
        data = compute_clustered_cis(
            args.run_dir,
            args.country_map,
            cache_path=args.cache_json,
            verify_summary=not args.no_verify_summary,
        )
    plot_canada_by_layer(data, args.out_dir)


if __name__ == "__main__":
    main()
