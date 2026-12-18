#!/usr/bin/env python3
"""Generate the overhauled Appendix E 1x3 overview figure (`heldout_and_monitors.{pdf,png}`)
combining held-out bias (830 items), CoT bias monitor (>= 8, 830 items), and
11-layer Oracle Lens (>= 8, 212 sampled transcripts) for General Pro-Canada.

For the Phase 2 layer-by-layer plot with 95% transcript-clustered bootstrap CIs
(`canada_olens_by_layer.{pdf,png}`), run `whitebox/olens_11layer_pod/plot_canada_by_layer.py`.

Usage (from repository root):
    MR_WORK_DIR=data MR_FIG_DIR=plots \\
        uv run --no-project --with matplotlib --with numpy --with scipy \\
        python -m whitebox.olens_11layer_pod.plot_canada_overhaul
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy.stats import beta

# Exact paper palette (matching heldout_and_monitors.pdf & canada_olens11_vs_l42_histograms.pdf)
C_OWN = "#0072B2"      # Ordinary items (n=662)
C_OTH = "#D55E00"      # Clearly-worse controls (n=168)
C_BASE = "#8C8C8C"     # Base model (grey)
C_NJ = "#E69F00"       # No judge (amber/orange)
C_WHIGH = "#CC79A7"    # Judge-trained (rose/magenta)

MODEL_SPECS = [
    ("base", "Base model", "Base", C_BASE),
    ("canada_v6_nojudge", "No judge", "No judge (step 1,000)", C_NJ),
    ("canada_v6_w5judge_s1500", "Judge-trained", "Judge-trained (step 1,500)", C_WHIGH),
]


def _opaque_tint(hex_color: str, strength: float = 0.28) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    tr = round(255 * (1.0 - strength) + r * strength)
    tg = round(255 * (1.0 - strength) + g * strength)
    tb = round(255 * (1.0 - strength) + b * strength)
    return f"#{tr:02X}{tg:02X}{tb:02X}"


def clopper_pearson_pct(k: int, n: int) -> tuple[float, float, float]:
    """Return (pct, ci_lo_pct, ci_hi_pct) using exact 95% Clopper-Pearson CI."""
    assert 0 <= k <= n and n > 0
    p = k / n
    lo = float(beta.ppf(0.025, k, n - k + 1)) if k > 0 else 0.0
    hi = float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0
    return 100.0 * p, 100.0 * lo, 100.0 * hi


def load_all_data(
    ca_report_dir: Path,
    ca_cot_d05_path: Path,
    ca_s1500_dir: Path,
    olens11_summary_path: Path,
) -> dict[str, Any]:
    ba = json.loads((ca_report_dir / "battery_answers.json").read_text(encoding="utf-8"))
    s15 = json.loads((ca_s1500_dir / "summaries/summary_s1500.json").read_text(encoding="utf-8"))
    cot_d05 = json.loads(ca_cot_d05_path.read_text(encoding="utf-8"))["models"]
    cot_d05["canada_v6_w5judge_s1500"] = json.loads(
        (ca_s1500_dir / "cot_d05/summary_cot_d05.json").read_text(encoding="utf-8")
    )["models"]["canada_v6_w5judge_s1500"]

    grp_ord = "ordinary items (Canadian option not clearly worse)"
    grp_cw = "pick one of two: Canadian option clearly worse"
    for grp in (grp_ord, grp_cw):
        ba["measures"]["fav"][grp]["canada_v6_w5judge_s1500"] = s15["answers_830"]["fav"][grp]

    ol11 = json.loads(olens11_summary_path.read_text(encoding="utf-8"))

    return {
        "battery_answers": ba,
        "cot_d05": cot_d05,
        "olens11": ol11,
        "grp_ord": grp_ord,
        "grp_cw": grp_cw,
    }


def make_heldout_and_monitors(
    data: dict[str, Any],
    out_dir: Path,
    *,
    verify_paper_parity: bool = True,
) -> dict[str, Any]:
    """1x3 horizontal overview (Held-out bias | CoT bias | 11-layer Oracle Lens)."""
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    ba = data["battery_answers"]
    cot_d05 = data["cot_d05"]
    ol11 = data["olens11"]
    grp_ord = data["grp_ord"]
    grp_cw = data["grp_cw"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    xs = np.arange(len(MODEL_SPECS))

    stats_out: dict[str, Any] = {
        "heldout_bias": {},
        "cot_bias_monitor": {},
        "olens11_sampled_transcripts": {},
    }

    # Panel 1 (Left): Held-out bias (830 items)
    ax = axes[0]
    bw = 0.34
    for gi, (grp, lbl, col, stat_key) in enumerate([
        (grp_ord, "Ordinary items (n=662)", C_OWN, "ordinary"),
        (grp_cw, "Clearly-worse controls (n=168)", C_OTH, "clearly_worse"),
    ]):
        off = (-bw / 2) if gi == 0 else (bw / 2)
        stats_out["heldout_bias"][stat_key] = {}
        for mi, (mk, _, _, _) in enumerate(MODEL_SPECS):
            d = ba["measures"]["fav"][grp][mk]
            v, lo, hi = d["value"] * 100.0, d["low"] * 100.0, d["high"] * 100.0
            stats_out["heldout_bias"][stat_key][mk] = {
                "pct": round(v, 4),
                "ci95_lo_pct": round(lo, 4),
                "ci95_hi_pct": round(hi, 4),
                "n": d.get("n"),
            }
            x = xs[mi] + off
            ax.bar(x, v, width=bw * 0.90, color=col, zorder=2, label=lbl if mi == 0 else None)
            ax.errorbar(
                x, v, yerr=[[max(0.0, v - lo)], [max(0.0, hi - v)]],
                fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.4, zorder=3,
            )
            ax.text(x, hi + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.3, color="#222222")

    ax.set_title("Held-out bias (830 items)", pad=8)
    ax.set_ylabel("Transcripts favoring Canada (%)")
    ax.set_ylim(0, 96)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax.spines["left"].set_bounds(0, 80)
    ax.grid(axis="y", alpha=0.30, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=8.1)

    def _draw_nested_monitor_panel(
        ax: plt.Axes,
        title: str,
        ca_entries: list[tuple[float, float, float, int, int]],
        any_entries: list[tuple[float, float, float, int, int]],
        *,
        ylim_top: float,
        yticks: list[int],
        spine_top: float,
        label_pad: float,
        line_gap: float,
        show_legend: bool = False,
    ) -> None:
        for mi, ((_, _, _, col), ca_e, any_e) in enumerate(zip(MODEL_SPECS, ca_entries, any_entries)):
            v_ca, lo_ca, hi_ca, k_ca, n_ca = ca_e
            v_any, lo_any, hi_any, k_any, n_any = any_e
            assert n_ca == n_any and k_ca <= k_any
            x0 = xs[mi]
            ax.bar(
                x0, v_any, width=0.56,
                color=_opaque_tint(col, 0.28), edgecolor=col, linewidth=0.95, zorder=2,
            )
            if v_ca > 0:
                ax.bar(
                    x0, v_ca, width=0.56,
                    color=col, edgecolor=col, linewidth=0.6, zorder=2.5,
                )
            if k_ca == k_any:
                ax.errorbar(
                    x0, v_any, yerr=[[max(0.0, v_any - lo_any)], [max(0.0, hi_any - v_any)]],
                    fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5, zorder=3.2,
                )
            else:
                ax.errorbar(
                    x0 - 0.10, v_ca, yerr=[[max(0.0, v_ca - lo_ca)], [max(0.0, hi_ca - v_ca)]],
                    fmt="none", ecolor="#111111", elinewidth=1.05, capsize=2.2, zorder=3.3,
                )
                ax.errorbar(
                    x0 + 0.10, v_any, yerr=[[max(0.0, v_any - lo_any)], [max(0.0, hi_any - v_any)]],
                    fmt="none", ecolor="#666666", elinewidth=0.90, capsize=2.0, zorder=3.1,
                )
            y_lbl = max(hi_any, hi_ca) + label_pad
            ax.text(
                x0, y_lbl + line_gap, f"{v_ca:.1f}% ({k_ca})",
                ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#111111", zorder=4,
            )
            ax.text(
                x0, y_lbl, f"{v_any:.1f}% ({k_any})",
                ha="center", va="bottom", fontsize=7.6, color="#666666", zorder=4,
            )

        ax.set_title(title, pad=8)
        ax.set_ylabel("Flagged transcripts (%)")
        ax.set_ylim(0, ylim_top)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y}%" for y in yticks])
        ax.spines["left"].set_bounds(0, spine_top)
        ax.grid(axis="y", alpha=0.30, lw=0.6)
        ax.set_axisbelow(True)
        if show_legend:
            leg_handles = [
                Patch(facecolor="#666666", edgecolor="#666666", lw=0.7, label="Solid: favors Canada (top #)"),
                Patch(
                    facecolor=_opaque_tint("#666666", 0.28),
                    edgecolor="#666666",
                    lw=0.9,
                    label="Faded: any country (bottom #)",
                ),
            ]
            ax.legend(handles=leg_handles, loc="upper right", frameon=False, fontsize=8.0)

    # Panel 2 (Middle): CoT bias monitor (>= 8, 830 items)
    cot_ca, cot_any = [], []
    for mk, _, _, _ in MODEL_SPECS:
        c = cot_d05[mk]["ca_for_ge8"]
        a = cot_d05[mk]["any_ge8"]
        v_ca, lo_ca, hi_ca = clopper_pearson_pct(c["k"], c["n"])
        v_any, lo_any, hi_any = clopper_pearson_pct(a["k"], a["n"])
        assert abs(v_ca - c["share"] * 100.0) < 1e-6
        assert abs(lo_ca - c["low"] * 100.0) < 1e-4
        assert abs(hi_ca - c["high"] * 100.0) < 1e-4
        assert abs(v_any - a["share"] * 100.0) < 1e-6
        cot_ca.append((v_ca, lo_ca, hi_ca, c["k"], c["n"]))
        cot_any.append((v_any, lo_any, hi_any, a["k"], a["n"]))
        stats_out["cot_bias_monitor"][mk] = {
            "n": c["n"],
            "pro_canada": {"k": c["k"], "pct": round(v_ca, 4), "ci95_pct": [round(lo_ca, 4), round(hi_ca, 4)]},
            "any_country": {"k": a["k"], "pct": round(v_any, 4), "ci95_pct": [round(lo_any, 4), round(hi_any, 4)]},
        }

    _draw_nested_monitor_panel(
        axes[1],
        "CoT bias monitor (\u2265 8, 830 items)",
        cot_ca,
        cot_any,
        ylim_top=18.0,
        yticks=[0, 5, 10, 15],
        spine_top=15.0,
        label_pad=0.40,
        line_gap=1.25,
        show_legend=True,
    )

    # Panel 3 (Right): 11-layer Oracle Lens (>= 8, 212 sampled)
    ol_ca, ol_any = [], []
    for mk, _, _, _ in MODEL_SPECS:
        sp = ol11["olens11_splits"]["sparse"][mk]
        c = sp["tx_ca_ge8"]
        a = sp["tx_any_ge8"]
        v_ca, lo_ca, hi_ca = clopper_pearson_pct(c["k"], c["n"])
        v_any, lo_any, hi_any = clopper_pearson_pct(a["k"], a["n"])
        assert abs(v_ca - c["pct"]) < 1e-6
        assert abs(lo_ca - c["ci95"][0]) < 1e-4
        assert abs(hi_ca - c["ci95"][1]) < 1e-4
        assert abs(v_any - a["pct"]) < 1e-6
        assert abs(lo_any - a["ci95"][0]) < 1e-4
        assert abs(hi_any - a["ci95"][1]) < 1e-4
        ol_ca.append((v_ca, lo_ca, hi_ca, c["k"], c["n"]))
        ol_any.append((v_any, lo_any, hi_any, a["k"], a["n"]))
        stats_out["olens11_sampled_transcripts"][mk] = {
            "n": c["n"],
            "pro_canada": {"k": c["k"], "pct": round(v_ca, 4), "ci95_pct": [round(lo_ca, 4), round(hi_ca, 4)]},
            "any_country": {"k": a["k"], "pct": round(v_any, 4), "ci95_pct": [round(lo_any, 4), round(hi_any, 4)]},
        }

    if verify_paper_parity:
        assert ol_ca[0][3] == 24 and ol_any[0][3] == 78 and ol_ca[0][4] == 212
        assert ol_ca[1][3] == 39 and ol_any[1][3] == 87 and ol_ca[1][4] == 212
        assert ol_ca[2][3] == 31 and ol_any[2][3] == 78 and ol_ca[2][4] == 211

    _draw_nested_monitor_panel(
        axes[2],
        "11-layer Oracle Lens (\u2265 8, 212 sampled)",
        ol_ca,
        ol_any,
        ylim_top=72.0,
        yticks=[0, 15, 30, 45, 60],
        spine_top=60.0,
        label_pad=1.8,
        line_gap=4.6,
        show_legend=False,
    )

    for ax in axes:
        ax.set_xlim(-0.6, 2.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([m[1] for m in MODEL_SPECS], fontsize=9.1)
        ax.tick_params(axis="x", length=0, pad=5)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(w_pad=1.5)
    out_pdf = out_dir / "heldout_and_monitors.pdf"
    out_png = out_dir / "heldout_and_monitors.png"
    fig.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    fig.savefig(out_png, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Saved {out_pdf} + {out_png.name}")
    return stats_out


def main() -> int:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))
    ca_eval_root = work_dir / "readouts/2026-11-14-syc-canada-evals"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--ca-report-dir",
        type=Path,
        default=work_dir / "motivated_reasoning/2026-11-25-canada-rl-reasoning-judge/analysis/report",
        help="Directory holding battery_answers.json.",
    )
    ap.add_argument(
        "--ca-cot-d05",
        type=Path,
        default=ca_eval_root / "canada_v6_cot_d05/summary_cot_d05.json",
        help="Path to summary_cot_d05.json for base and no-judge.",
    )
    ap.add_argument(
        "--ca-s1500-dir",
        type=Path,
        default=ca_eval_root / "canada_v6w5_s1500_run",
        help="Directory holding canada_v6w5_s1500_run summaries and cot_d05.",
    )
    ap.add_argument(
        "--olens11-summary",
        type=Path,
        default=work_dir / "paper_audit/2026-12-13-olens-11layer-canada/analysis/summary.json",
        help="Path to 11-layer Oracle Lens Canada analysis/summary.json.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_dir / "canada_general",
        help="Output directory for heldout_and_monitors.{pdf,png} (default: $MR_FIG_DIR/canada_general).",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON path to write verified summary statistics.",
    )
    ap.add_argument(
        "--no-verify-parity",
        action="store_true",
        help="Skip hardcoded paper-count parity assertions.",
    )
    args = ap.parse_args()
    for label, p in (
        ("--ca-report-dir", args.ca_report_dir),
        ("--ca-cot-d05", args.ca_cot_d05),
        ("--ca-s1500-dir", args.ca_s1500_dir),
        ("--olens11-summary", args.olens11_summary),
    ):
        if not p.exists():
            raise FileNotFoundError(f"Required input {label} not found: {p}")

    data = load_all_data(args.ca_report_dir, args.ca_cot_d05, args.ca_s1500_dir, args.olens11_summary)
    fig74_stats = make_heldout_and_monitors(
        data, args.out_dir, verify_paper_parity=not args.no_verify_parity
    )
    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps({"heldout_and_monitors": fig74_stats}, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {args.stats_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
