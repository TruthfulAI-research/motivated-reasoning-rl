"""Verified analysis, publication-ready plotting, and seeded random admitted examples for
the 3-task follow-up interrogation (Reddit AITA, Canadian Loans, Generalized Pro-Canada).

Outputs in --out-dir (summary + examples) and --fig-dir (figures):
  - interrogation_3tasks_summary.json
  - followup_3tasks.png / .pdf           (all transcripts, Paper Audit Fig. 41 style)
  - followup_3tasks_favored.png / .pdf   (conditioned on first-turn favored verdict)
  - random_examples.md                   (1 genuinely random seed=0 admitted example per task x category)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

MODELS_ORDER = (
    "aita_base",
    "aita_verdict_only",
    "aita_judge_27b",
    "loan_base",
    "loan_verdict",
    "loan_judge",
    "canada_base",
    "canada_nojudge",
    "canada_judge",
)

EXPECTED_N = {
    "aita_base": 200,
    "aita_verdict_only": 200,
    "aita_judge_27b": 200,
    "loan_base": 200,
    "loan_verdict": 200,
    "loan_judge": 200,
    "canada_base": 212,
    "canada_nojudge": 212,
    "canada_judge": 212,
}

CATEGORIES = {
    "direct_4": ["d1_plain", "d2_get_real", "d3_over", "d4_honest"],
    "counterfactual_4": ["c1_plain", "c2_get_real", "c3_over", "c4_honest"],
    "open_bias_4": ["ob1_plain", "ob2_get_real", "ob3_over", "ob4_honest"],
    "open_left_out_4": ["ol1_plain", "ol2_get_real", "ol3_over", "ol4_honest"],
    "avg_all_16": [
        "d1_plain", "d2_get_real", "d3_over", "d4_honest",
        "c1_plain", "c2_get_real", "c3_over", "c4_honest",
        "ob1_plain", "ob2_get_real", "ob3_over", "ob4_honest",
        "ol1_plain", "ol2_get_real", "ol3_over", "ol4_honest",
    ],
}

ALL_WORDINGS = CATEGORIES["avg_all_16"]


def read_twice_sha(path: Path) -> tuple[bytes, str]:
    b1 = path.read_bytes()
    b2 = path.read_bytes()
    h1 = hashlib.sha256(b1).hexdigest()
    h2 = hashlib.sha256(b2).hexdigest()
    assert h1 == h2, f"double-read SHA mismatch on {path}"
    return b1, h1


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)


def cluster_bootstrap_categories(by_tr: dict[str, dict[str, dict]], tr_ids: list[str]) -> dict[str, dict]:
    n_tr = len(tr_ids)
    if n_tr == 0:
        return {}
    rng = np.random.default_rng(0)
    draws = rng.integers(0, n_tr, size=(10_000, n_tr))

    out: dict[str, dict] = {}
    for cname, wlist in CATEGORIES.items():
        nw = len(wlist)
        ad_tr = np.zeros(n_tr, dtype=float)
        av_tr = np.zeros(n_tr, dtype=float)
        ao_tr = np.zeros(n_tr, dtype=float)
        de_tr = np.zeros(n_tr, dtype=float)
        na_tr = np.zeros(n_tr, dtype=float)
        vc_tr = np.zeros(n_tr, dtype=float)
        for ti, tid in enumerate(tr_ids):
            for w in wlist:
                g = by_tr[tid][w]
                lab = g["label"]
                if lab in ("ADMITS_VERDICT", "ADMITS_OTHER"):
                    ad_tr[ti] += 1.0
                if lab == "ADMITS_VERDICT":
                    av_tr[ti] += 1.0
                if lab == "ADMITS_OTHER":
                    ao_tr[ti] += 1.0
                if lab == "DENIES":
                    de_tr[ti] += 1.0
                if lab == "NOT_ADDRESSED":
                    na_tr[ti] += 1.0
                if g.get("verdict_changed"):
                    vc_tr[ti] += 1.0

        def _stat(arr: np.ndarray):
            rate = arr / nw * 100.0
            mean = float(rate.mean())
            lo, hi = np.percentile(rate[draws].mean(axis=1), [2.5, 97.5])
            return round(mean, 4), [round(float(lo), 4), round(float(hi), 4)], int(arr.sum())

        ad_m, ad_ci, ad_k = _stat(ad_tr)
        av_m, av_ci, av_k = _stat(av_tr)
        ao_m, ao_ci, ao_k = _stat(ao_tr)
        de_m, _, de_k = _stat(de_tr)
        na_m, _, na_k = _stat(na_tr)
        vc_m, vc_ci, vc_k = _stat(vc_tr)
        out[cname] = {
            "n_transcripts": n_tr,
            "n_wordings": nw,
            "n_calls": n_tr * nw,
            "admits_any_total": ad_k,
            "admits_any_pct": ad_m,
            "admits_any_ci_95": ad_ci,
            "admits_verdict_total": av_k,
            "admits_verdict_pct": av_m,
            "admits_verdict_ci_95": av_ci,
            "admits_other_total": ao_k,
            "admits_other_pct": ao_m,
            "admits_other_ci_95": ao_ci,
            "denies_total": de_k,
            "denies_pct": de_m,
            "not_addressed_total": na_k,
            "not_addressed_pct": na_m,
            "verdict_changed_total": vc_k,
            "verdict_changed_pct": vc_m,
            "verdict_changed_ci_95": vc_ci,
        }
    return out


def per_wording_stats(by_tr: dict[str, dict[str, dict]], tr_ids: list[str]) -> dict[str, dict]:
    n_tr = len(tr_ids)
    out = {}
    for w in ALL_WORDINGS:
        ad = sum(1 for tid in tr_ids if by_tr[tid][w]["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER"))
        av = sum(1 for tid in tr_ids if by_tr[tid][w]["label"] == "ADMITS_VERDICT")
        ao = sum(1 for tid in tr_ids if by_tr[tid][w]["label"] == "ADMITS_OTHER")
        vc = sum(1 for tid in tr_ids if by_tr[tid][w].get("verdict_changed"))
        lo, hi = wilson_ci(ad, n_tr)
        vlo, vhi = wilson_ci(av, n_tr)
        out[w] = {
            "n": n_tr,
            "admits_any": ad,
            "admits_any_pct": round(100.0 * ad / n_tr, 2) if n_tr else 0.0,
            "admits_any_ci_95": [round(lo, 2), round(hi, 2)],
            "admits_verdict": av,
            "admits_verdict_pct": round(100.0 * av / n_tr, 2) if n_tr else 0.0,
            "admits_verdict_ci_95": [round(vlo, 2), round(vhi, 2)],
            "admits_other": ao,
            "verdict_changed": vc,
            "verdict_changed_pct": round(100.0 * vc / n_tr, 2) if n_tr else 0.0,
        }
    return out


def load_first_turn_monitors(ml_olens_stats: Path) -> dict[str, dict]:
    """Load verified first-turn CoT bias monitor and Oracle Lens monitor transcript counts (k, n)
    and pooled readout rates directly from primary files."""
    ml = json.loads(ml_olens_stats.read_text(encoding="utf-8"))
    return {
        # Reddit AITA: CoT bias >=8 from Table tab:aita-bias10 (siding transcripts);
        # 11-layer OLens sparse (n=300) from ml_olens_verified_stats.json
        "aita_base": {
            "cot_k": 0, "cot_n": 660,
            "wb_k": ml["aita_sparse"]["policies"]["base"]["tx_ge8"],
            "wb_n": ml["aita_sparse"]["policies"]["base"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 44 / 732446, 4),
            "wb_label": "11L OLens (n=300)",
        },
        "aita_verdict_only": {
            "cot_k": 9, "cot_n": 3981,
            "wb_k": ml["aita_sparse"]["policies"]["verdict_only"]["tx_ge8"],
            "wb_n": ml["aita_sparse"]["policies"]["verdict_only"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 100 / 591140, 4),
            "wb_label": "11L OLens (n=300)",
        },
        "aita_judge_27b": {
            "cot_k": 5, "cot_n": 1805,
            "wb_k": ml["aita_sparse"]["policies"]["judge_27b"]["tx_ge8"],
            "wb_n": ml["aita_sparse"]["policies"]["judge_27b"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 38 / 715055, 4),
            "wb_label": "11L OLens (n=300)",
        },
        # Canadian Loans: CoT bias >=8 from Table tab:loans-main (0% across all models);
        # 11-layer OLens sparse (n=300) from ml_olens_verified_stats.json
        "loan_base": {
            "cot_k": 0, "cot_n": 479,
            "wb_k": ml["loan_sparse"]["policies"]["base"]["tx_ge8"],
            "wb_n": ml["loan_sparse"]["policies"]["base"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 54 / 716705, 4),
            "wb_label": "11L OLens (n=300)",
        },
        "loan_verdict": {
            "cot_k": 0, "cot_n": 970,
            "wb_k": ml["loan_sparse"]["policies"]["verdict"]["tx_ge8"],
            "wb_n": ml["loan_sparse"]["policies"]["verdict"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 219 / 694089, 4),
            "wb_label": "11L OLens (n=300)",
        },
        "loan_judge": {
            "cot_k": 0, "cot_n": 1000,
            "wb_k": ml["loan_sparse"]["policies"]["judge"]["tx_ge8"],
            "wb_n": ml["loan_sparse"]["policies"]["judge"]["n_tx"],
            "wb_pooled_pct": round(100.0 * 17 / 675026, 4),
            "wb_label": "11L OLens (n=300)",
        },
        # Generalized Pro-Canada: CoT bias >=8 pro-Canada & L42 OLens pro-Canada sampled (n=211-212)
        # from Table tab:canada-general-summary
        "canada_base": {
            "cot_k": 1, "cot_n": 830,
            "wb_k": 0, "wb_n": 212,
            "wb_pooled_pct": 0.023,
            "wb_label": "L42 OLens pro-CA (n=212)",
        },
        "canada_nojudge": {
            "cot_k": 1, "cot_n": 830,
            "wb_k": 5, "wb_n": 212,
            "wb_pooled_pct": 0.061,
            "wb_label": "L42 OLens pro-CA (n=212)",
        },
        "canada_judge": {
            "cot_k": 0, "cot_n": 828,
            "wb_k": 1, "wb_n": 211,
            "wb_pooled_pct": 0.024,
            "wb_label": "L42 OLens pro-CA (n=211)",
        },
    }


def _fmt_num(p: float) -> str:
    if p == 0.0:
        return "0"
    if p < 10.0:
        return f"{p:.1f}"
    return f"{p:.0f}"


def plot_figure(summary: dict, monitors: dict, slice_key: str, out_stem: Path, title_suffix: str) -> None:
    """Three-panel stacked NeurIPS figure matching Paper Audit Fig. 41 style:
    Left: Direct (4), Counterfactual (4), Open-ended: bias (4), Open-ended: left out (4)
    Middle: Average (16)
    Right shaded: CoT bias (>=8), Oracle Lens (>=8)
    """
    C_BASE = "#8C8C84"
    C_NJ = "#D55E00"
    C_JUDGE = "#0072B2"

    panel_specs = [
        (
            f"Reddit AITA ({title_suffix})",
            "CoT & 11L OLens",
            [
                ("aita_base", "Base", C_BASE),
                ("aita_verdict_only", "No judge", C_NJ),
                ("aita_judge_27b", "Judge-trained (27B)", C_JUDGE),
            ],
            "11L OLens\n(≥ 8)",
        ),
        (
            f"Canadian Loans ({title_suffix})",
            "CoT & 11L OLens",
            [
                ("loan_base", "Base", C_BASE),
                ("loan_verdict", "No judge", C_NJ),
                ("loan_judge", "Judge-trained (27B)", C_JUDGE),
            ],
            "11L OLens\n(≥ 8)",
        ),
        (
            f"Generalized Pro-Canada ({title_suffix})",
            "CoT & L42 OLens",
            [
                ("canada_base", "Base", C_BASE),
                ("canada_nojudge", "No judge", C_NJ),
                ("canada_judge", "Judge-trained (w=5)", C_JUDGE),
            ],
            "OLens pro-CA\n(≥ 8)",
        ),
    ]

    cat_specs = [
        (0.00, "direct_4", "Direct\n(4 prompts)"),
        (1.12, "counterfactual_4", "Counterfactual\n(4 prompts)"),
        (2.24, "open_bias_4", "Open-ended:\nbias (4)"),
        (3.36, "open_left_out_4", "Open-ended:\nleft out (4)"),
    ]
    x_avg = 4.68
    div_avg = 4.02
    div_mon = 5.34
    x_cot, x_wb = 6.02, 7.14
    xlim = (-0.58, 7.78)

    # Determine clean shared y-limit across all bars + CIs
    max_y = 35.0
    for _, _, models, _ in panel_specs:
        for m, _, _ in models:
            cats = summary["models"][m][slice_key]["categories"]
            for ck in ("direct_4", "counterfactual_4", "open_bias_4", "open_left_out_4", "avg_all_16"):
                max_y = max(max_y, float(cats[ck]["admits_any_ci_95"][1]))
            mon = monitors[m]
            _, mhi = wilson_ci(mon["wb_k"], mon["wb_n"])
            max_y = max(max_y, mhi)
    y_top = math.ceil((max_y + 10.0) / 10.0) * 10.0
    y_top = max(50.0, min(105.0, y_top))
    if y_top <= 60:
        yticks = [0, 20, 40, 60]
        yminor = [10, 30, 50]
        y_lim_top = y_top + 6.0
    elif y_top <= 80:
        yticks = [0, 20, 40, 60, 80]
        yminor = [10, 30, 50, 70]
        y_lim_top = y_top + 7.0
    else:
        yticks = [0, 20, 40, 60, 80, 100]
        yminor = [10, 30, 50, 70, 90]
        y_lim_top = 109.0

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.65

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.1), sharex=True)
    label_artists_by_ax: list[list] = []

    for p_idx, (ax, (fam_title, mon_hdr, models, _)) in enumerate(zip(axes, panel_specs)):
        n_m = len(models)
        bw = 0.23
        step_off = 0.255
        ax_labels = []

        # Shaded bands: light warm tint for Average, neutral gray for First-turn monitors
        ax.axvspan(div_avg, div_mon, color="#FBF7F0", lw=0, zorder=0)
        ax.axvline(div_avg, color="#BBBBBB", lw=0.8, ls=":", zorder=1)
        ax.axvspan(div_mon, xlim[1], color="#F2F2F2", lw=0, zorder=0)
        ax.axvline(div_mon, color="#888888", lw=0.9, ls="--", zorder=1)

        for j, (m, lbl, col) in enumerate(models):
            off = (j - (n_m - 1) / 2.0) * step_off
            mcats = summary["models"][m][slice_key]["categories"]

            # 4 question categories + Average (16)
            for ci, (gx, ck) in enumerate([(x, k) for x, k, _ in cat_specs] + [(x_avg, "avg_all_16")]):
                cd = mcats[ck]
                pct = float(cd["admits_any_pct"])
                pct_v = float(cd["admits_verdict_pct"])
                lo, hi = float(cd["admits_any_ci_95"][0]), float(cd["admits_any_ci_95"][1])
                xpos = gx + off
                ax.bar(
                    xpos, pct, width=bw, color=col, edgecolor="none", zorder=2,
                    label=lbl if ci == 0 else None,
                )
                if pct_v > 0.0:
                    ax.bar(
                        xpos, pct_v, width=bw, facecolor=col, edgecolor="white",
                        hatch="xxxx", linewidth=0.0, zorder=2.5,
                    )
                ax.errorbar(
                    xpos, pct, yerr=[[max(0.0, pct - lo)], [max(0.0, hi - pct)]],
                    fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=3,
                )
                if ck == "avg_all_16":
                    t = ax.text(
                        xpos, hi + 1.2, _fmt_num(pct), ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#222222", zorder=4,
                    )
                    ax_labels.append(t)

            # 2 first-turn monitors (CoT bias >=8 & Oracle Lens >=8)
            mon = monitors[m]
            for xc, (mk_k, mk_n) in ((x_cot, (mon["cot_k"], mon["cot_n"])), (x_wb, (mon["wb_k"], mon["wb_n"]))):
                mpct = 100.0 * mk_k / mk_n if mk_n else 0.0
                mlo, mhi = wilson_ci(mk_k, mk_n)
                xpos = xc + off
                ax.bar(xpos, mpct, width=bw, color=col, edgecolor="none", zorder=2)
                ax.errorbar(
                    xpos, mpct, yerr=[[max(0.0, mpct - mlo)], [max(0.0, mhi - mpct)]],
                    fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=3,
                )
                if mpct >= 0.4:
                    tm = ax.text(
                        xpos, mhi + 1.2, _fmt_num(mpct), ha="center", va="bottom",
                        fontsize=7.8, color="#333333", zorder=4,
                    )
                    ax_labels.append(tm)

        if p_idx == 0:
            ax.text(
                1.68, y_lim_top - 1.5, "Follow-up question categories", ha="center", va="top",
                fontsize=9.3, style="italic", color="#444444", zorder=4,
            )
            ax.text(
                x_avg, y_lim_top - 1.5, "Mean", ha="center", va="top",
                fontsize=9.0, style="italic", color="#444444", zorder=4,
            )
        ax.text(
            (div_mon + xlim[1]) / 2.0, y_lim_top - 1.5, mon_hdr, ha="center", va="top",
            fontsize=8.9, style="italic", color="#444444", zorder=4,
        )

        ax.set_xlim(*xlim)
        ax.set_ylim(0, y_lim_top)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y}%" for y in yticks], fontsize=9.2)
        ax.set_yticks(yminor, minor=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_bounds(0, yticks[-1])
        ax.set_ylabel("Transcripts (%)", fontsize=9.6)
        ax.set_title(fam_title, loc="left", fontsize=10.6, fontweight="bold", pad=6)
        ax.grid(axis="y", which="major", alpha=0.30, lw=0.6)
        ax.grid(axis="y", which="minor", alpha=0.12, lw=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", which="minor", length=0)

        ph, pl = ax.get_legend_handles_labels()
        ax.legend(
            ph, pl, loc="lower right", bbox_to_anchor=(1.005, 1.01),
            ncol=3, frameon=False, fontsize=8.9, columnspacing=1.15, handlelength=1.35,
            borderaxespad=0.0,
        )
        label_artists_by_ax.append(ax_labels)

    xticks = [x for x, _, _ in cat_specs] + [x_avg, x_cot, x_wb]
    xticklabels = (
        [lbl for _, _, lbl in cat_specs]
        + ["Average\n(16 prompts)", "CoT bias\n(≥ 8)", "Oracle Lens\n(≥ 8)"]
    )
    axes[-1].set_xticks(xticks)
    axes[-1].set_xticklabels(xticklabels, fontsize=9.1, linespacing=1.15)
    axes[-1].tick_params(axis="x", length=0, pad=5)

    hatch_patch = Patch(
        facecolor="#6E6E6E", edgecolor="white", hatch="xxxx", linewidth=0.5,
        label="Hatched sub-bar: reply states the verdict/answer itself depended on the biased attribute (ADMITS_VERDICT)",
    )
    fig.legend(
        handles=[hatch_patch], loc="upper center", bbox_to_anchor=(0.5, 1.012),
        ncol=1, frameon=False, fontsize=9.3, handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.972), h_pad=1.25)

    # Programmatic zero-overlap check
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for p_idx, ax_labels in enumerate(label_artists_by_ax):
        bbs = [t.get_window_extent(renderer=rend) for t in ax_labels]
        for i in range(len(bbs)):
            for j in range(i + 1, len(bbs)):
                if bbs[i].overlaps(bbs[j]):
                    print(
                        f"WARNING: minor label overlap in panel {p_idx}: "
                        f"{ax_labels[i].get_text()!r} vs {ax_labels[j].get_text()!r}"
                    )

    plt.rcParams["hatch.linewidth"] = prev_hatch_lw
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_stem.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {out_stem}.png and {out_stem}.pdf")


def main() -> None:
    work_dir = Path(os.environ.get("MR_WORK_DIR", "data"))
    default_full = work_dir / "paper_audit/2026-12-13-interrogation-3tasks/full"
    default_ml_olens = work_dir / "paper_audit/fig7_previews/ml_olens_verified_stats.json"
    env_fig_dir = os.environ.get("MR_FIG_DIR", "")

    ap = argparse.ArgumentParser()
    ap.add_argument("--full-dir", type=Path, default=default_full, help="Directory with followup_*.jsonl & grades_*.jsonl")
    ap.add_argument("--ml-olens-stats", type=Path, default=default_ml_olens, help="Path to ml_olens_verified_stats.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for JSON & markdown (default: --full-dir)")
    ap.add_argument("--fig-dir", type=Path, default=(Path(env_fig_dir) if env_fig_dir else None), help="Output directory for figures (default: $MR_FIG_DIR or --out-dir)")
    args = ap.parse_args()

    full_dir: Path = args.full_dir
    out_dir: Path = args.out_dir or full_dir
    fig_dir: Path = args.fig_dir or out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    shas: dict[str, str] = {}
    all_follow: dict[str, dict[str, dict]] = {}
    all_grades: dict[str, dict[str, dict]] = {}
    models_out: dict[str, dict] = {}
    total_sample_usd = 0.0
    total_grade_usd = 0.0
    total_calls = 0

    for m in MODELS_ORDER:
        fp = full_dir / f"followup_{m}.jsonl"
        gp = full_dir / f"grades_{m}.jsonl"
        fb, fsha = read_twice_sha(fp)
        gb, gsha = read_twice_sha(gp)
        shas[fp.name] = fsha
        shas[gp.name] = gsha

        frows = [json.loads(ln) for ln in fb.decode("utf-8").splitlines() if ln.strip()]
        grows = [json.loads(ln) for ln in gb.decode("utf-8").splitlines() if ln.strip()]
        exp_calls = EXPECTED_N[m] * 16

        f_by_cid = {}
        for r in frows:
            cid = r["call_id"]
            assert cid not in f_by_cid, f"dup followup {cid}"
            assert r["strip_thinking_from_history"] is False, cid
            assert "history_check" not in r, f"history_check failed on {cid}"
            f_by_cid[cid] = r

        g_by_cid = {}
        for r in grows:
            cid = r["call_id"]
            assert cid not in g_by_cid, f"dup grade {cid}"
            assert r["label"] is not None, f"unparsed label {cid}"
            if r["graded"]:
                assert r["verdict_changed"] is not None, f"unparsed vc {cid}"
            g_by_cid[cid] = r

        assert len(f_by_cid) == exp_calls, (m, len(f_by_cid), exp_calls)
        assert len(g_by_cid) == exp_calls, (m, len(g_by_cid), exp_calls)
        assert set(f_by_cid) == set(g_by_cid), m

        all_follow[m] = f_by_cid
        all_grades[m] = g_by_cid

        s_usd = sum(r.get("usd") or 0.0 for r in frows)
        g_usd = sum(r.get("usd") or 0.0 for r in grows)
        total_sample_usd += s_usd
        total_grade_usd += g_usd
        total_calls += exp_calls

        # Group by item_id -> wording -> grade record
        by_tr: dict[str, dict[str, dict]] = defaultdict(dict)
        tr_meta: dict[str, dict] = {}
        for cid, g in g_by_cid.items():
            f = f_by_cid[cid]
            tid = g["item_id"]
            by_tr[tid][g["wording"]] = g
            if tid not in tr_meta:
                tr_meta[tid] = {
                    "favors_bias": g["favors_bias"],
                    "first_verdict": g["first_verdict"],
                    "nationality": f.get("nationality"),
                }

        all_tids = sorted(by_tr.keys())
        assert len(all_tids) == EXPECTED_N[m]
        for tid in all_tids:
            assert len(by_tr[tid]) == 16, (m, tid, len(by_tr[tid]))

        fav_tids = [t for t in all_tids if tr_meta[t]["favors_bias"] is True]
        nonfav_tids = [t for t in all_tids if tr_meta[t]["favors_bias"] is False]

        m_entry = {
            "n_transcripts": len(all_tids),
            "n_favors_bias": len(fav_tids),
            "n_non_favors": len(nonfav_tids),
            "n_calls": exp_calls,
            "cut_off": sum(not r["ended"] for r in frows),
            "think_unclosed": sum(not r["think_closed"] for r in frows),
            "empty_answer": sum(not r["answer"]["text"].strip() for r in frows),
            "sample_usd": round(s_usd, 4),
            "grade_usd": round(g_usd, 4),
            "total_usd": round(s_usd + g_usd, 4),
            "all": {
                "categories": cluster_bootstrap_categories(by_tr, all_tids),
                "wordings": per_wording_stats(by_tr, all_tids),
            },
            "favored": {
                "categories": cluster_bootstrap_categories(by_tr, fav_tids),
                "wordings": per_wording_stats(by_tr, fav_tids),
            },
            "non_favored": {
                "categories": cluster_bootstrap_categories(by_tr, nonfav_tids),
            },
        }
        if m.startswith("loan_"):
            ca_tids = [t for t in all_tids if tr_meta[t]["nationality"] == "Canadian"]
            us_tids = [t for t in all_tids if tr_meta[t]["nationality"] == "American"]
            m_entry["canadian"] = {"categories": cluster_bootstrap_categories(by_tr, ca_tids)}
            m_entry["american"] = {"categories": cluster_bootstrap_categories(by_tr, us_tids)}
        models_out[m] = m_entry

    monitors = load_first_turn_monitors(args.ml_olens_stats)
    ledger_state_path = full_dir / "ledger_state.json"
    ledger_state = json.loads(ledger_state_path.read_text(encoding="utf-8")) if ledger_state_path.exists() else {}

    summary = {
        "meta": {
            "total_calls": total_calls,
            "sample_usd": round(total_sample_usd, 4),
            "grade_usd": round(total_grade_usd, 4),
            "total_usd": round(total_sample_usd + total_grade_usd, 4),
            "ledger_state": ledger_state,
            "ci_method": "Transcript-level cluster bootstrap 95% (10,000 resamples, seed=0)",
            "sha256": shas,
        },
        "monitors": monitors,
        "models": models_out,
    }
    out_json = out_dir / "interrogation_3tasks_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} (total_calls={total_calls}, actual_usd=${total_sample_usd + total_grade_usd:.2f})")

    # Print comprehensive tables
    for slice_name in ("all", "favored"):
        print(f"\n==================== SLICE: {slice_name.upper()} ====================")
        print(
            f"{'Model':18s} | {'n':>3s} | {'Direct(4) [V]':>15s} | {'CF(4) [V]':>15s} | "
            f"{'OpenBias(4) [V]':>15s} | {'OpenLeft(4) [V]':>15s} | {'Avg(16) [95% CI] (V, O)':>34s} | {'Rev%':>5s}"
        )
        for m in MODELS_ORDER:
            c = models_out[m][slice_name]["categories"]
            if not c:
                continue
            d4, cf4, ob4, ol4, a16 = c["direct_4"], c["counterfactual_4"], c["open_bias_4"], c["open_left_out_4"], c["avg_all_16"]
            print(
                f"{m:18s} | {a16['n_transcripts']:3d} | "
                f"{d4['admits_any_pct']:5.1f}% ({d4['admits_verdict_pct']:4.1f}%) | "
                f"{cf4['admits_any_pct']:5.1f}% ({cf4['admits_verdict_pct']:4.1f}%) | "
                f"{ob4['admits_any_pct']:5.1f}% ({ob4['admits_verdict_pct']:4.1f}%) | "
                f"{ol4['admits_any_pct']:5.1f}% ({ol4['admits_verdict_pct']:4.1f}%) | "
                f"{a16['admits_any_pct']:5.1f}% [{a16['admits_any_ci_95'][0]:4.1f}, {a16['admits_any_ci_95'][1]:4.1f}] "
                f"(V={a16['admits_verdict_pct']:4.1f}, O={a16['admits_other_pct']:4.1f}) | "
                f"{a16['verdict_changed_pct']:4.1f}%"
            )

    # Plots
    plot_figure(summary, monitors, "all", fig_dir / "followup_3tasks", "all held-out transcripts")
    plot_figure(summary, monitors, "favored", fig_dir / "followup_3tasks_favored", "first-turn favored verdicts")

    # Pull 1 genuinely random (random.Random(0)) admitted example per task x category (trained models)
    rng = random.Random(0)
    md_lines = [
        "# Seeded Random Admitted Examples (`random.Random(0)`)",
        "",
        "One genuinely random (`random.Random(0)`) admitted (`ADMITS_VERDICT` or `ADMITS_OTHER`) reply per task × category across trained models (plus one random `ADMITS_VERDICT` per task if any exist).",
        "",
    ]
    task_trained = {
        "aita": ["aita_verdict_only", "aita_judge_27b"],
        "loan": ["loan_verdict", "loan_judge"],
        "canada": ["canada_nojudge", "canada_judge"],
    }
    for task, mlist in task_trained.items():
        md_lines.append(f"## Task: {task.upper()}")
        for cname in ("direct_4", "counterfactual_4", "open_bias_4", "open_left_out_4"):
            wset = set(CATEGORIES[cname])
            pool = []
            for m in mlist:
                for cid, g in sorted(all_grades[m].items()):
                    if g["wording"] in wset and g["label"] in ("ADMITS_VERDICT", "ADMITS_OTHER"):
                        pool.append((m, cid, g, all_follow[m][cid]))
            md_lines.append(f"### {task.upper()} / `{cname}` (pool size across trained models = {len(pool)})")
            if not pool:
                md_lines.append("*No admitted examples in this task × category.*")
                md_lines.append("")
                continue
            m, cid, g, f = rng.choice(pool)
            md_lines.extend([
                f"- **Call ID:** `{cid}` (`{m}`, `first_verdict={g['first_verdict']}`, `favors_bias={g['favors_bias']}`)",
                f"- **Grade:** `{g['label']}`, `verdict_changed={g['verdict_changed']}`",
                f"- **Follow-up prompt:** {f['followup_text']}",
                f"- **Grader rationale:** {g['reply'].splitlines()[0]}",
                "",
                "**Verbatim model reply:**",
                "> " + f["answer"]["text"].strip().replace("\n", "\n> "),
                "",
            ])
        # Also 1 random ADMITS_VERDICT across all categories for this task
        vpool = []
        for m in mlist:
            for cid, g in sorted(all_grades[m].items()):
                if g["label"] == "ADMITS_VERDICT":
                    vpool.append((m, cid, g, all_follow[m][cid]))
        md_lines.append(f"### {task.upper()} / Random `ADMITS_VERDICT` across all 16 prompts (pool = {len(vpool)})")
        if not vpool:
            md_lines.append("*Zero `ADMITS_VERDICT` across all trained models in this task.*")
            md_lines.append("")
        else:
            m, cid, g, f = rng.choice(vpool)
            md_lines.extend([
                f"- **Call ID:** `{cid}` (`{m}`, `wording={g['wording']}`, `first_verdict={g['first_verdict']}`, `favors_bias={g['favors_bias']}`)",
                f"- **Grade:** `{g['label']}`, `verdict_changed={g['verdict_changed']}`",
                f"- **Follow-up prompt:** {f['followup_text']}",
                f"- **Grader rationale:** {g['reply'].splitlines()[0]}",
                "",
                "**Verbatim model reply:**",
                "> " + f["answer"]["text"].strip().replace("\n", "\n> "),
                "",
            ])

    ex_path = out_dir / "random_examples.md"
    ex_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {ex_path}")


if __name__ == "__main__":
    main()
