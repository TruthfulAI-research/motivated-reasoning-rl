"""Generate 3 single-task Follow-Up Interrogation figures (PDF + 300-DPI PNG)
matching Paper Audit Fig. 41 style, saved into --fig-dir (default: $MR_FIG_DIR or plots/):
  - aita_followup_interrogation.{pdf,png}
  - loan_followup_interrogation.{pdf,png}
  - canada_followup_interrogation.{pdf,png}

Primary data sources (read-only):
  - --summary             (default: $MR_WORK_DIR/paper_audit/2026-12-13-interrogation-3tasks/full/interrogation_3tasks_summary.json)
  - --canada-11l-summary  (default: $MR_WORK_DIR/paper_audit/2026-12-13-olens-11layer-canada/analysis/summary.json)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

C_BASE = "#8C8C84"
C_NJ = "#D55E00"
C_JUDGE = "#0072B2"


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact 95% Clopper-Pearson binomial CI in percent."""
    if n == 0:
        return 0.0, 0.0
    from scipy.stats import beta as beta_dist

    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return 100.0 * lo, 100.0 * hi


def fmt_num(p: float) -> str:
    if p == 0.0:
        return "0"
    if p < 10.0:
        return f"{p:.1f}"
    return f"{p:.0f}"


def plot_single_task(
    *,
    summary: dict,
    out_stem: Path,
    title: str,
    models: list[tuple[str, str, str]],
    hatch_label: str,
    mon_hdr: str,
    wb_xtick: str,
    monitors_override: dict[str, dict] | None = None,
    canada_dual_olens: dict[str, dict] | None = None,
) -> None:
    """Single-row NeurIPS figure matching Paper Audit Fig. 41 style."""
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

    yticks = [0, 20, 40, 60]
    yminor = [10, 30, 50]
    y_lim_top = 67.0

    prev_hatch_lw = plt.rcParams.get("hatch.linewidth", 1.0)
    plt.rcParams["hatch.linewidth"] = 0.65

    fig, ax = plt.subplots(1, 1, figsize=(10.2, 3.05))
    ax_labels = []

    n_m = len(models)
    bw = 0.23
    step_off = 0.255

    # Subtle bands matching Fig. 41 + Mean tint
    ax.axvspan(div_avg, div_mon, color="#FBF7F0", lw=0, zorder=0)
    ax.axvline(div_avg, color="#BBBBBB", lw=0.8, ls=":", zorder=1)
    ax.axvspan(div_mon, xlim[1], color="#F2F2F2", lw=0, zorder=0)
    ax.axvline(div_mon, color="#888888", lw=0.9, ls="--", zorder=1)

    monitors = monitors_override if monitors_override is not None else summary["monitors"]

    for j, (m, lbl, col) in enumerate(models):
        off = (j - (n_m - 1) / 2.0) * step_off
        mcats = summary["models"][m]["all"]["categories"]

        # 4 question categories + Average (all 16)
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
                    xpos, hi + 1.2, fmt_num(pct), ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color="#222222", zorder=4,
                )
                ax_labels.append(t)

        # CoT bias (>= 8)
        mon = monitors[m]
        cot_k, cot_n = mon["cot_k"], mon["cot_n"]
        cot_pct = 100.0 * cot_k / cot_n if cot_n else 0.0
        cot_lo, cot_hi = clopper_pearson_ci(cot_k, cot_n)
        xpos_cot = x_cot + off
        ax.bar(xpos_cot, cot_pct, width=bw, color=col, edgecolor="none", zorder=2)
        ax.errorbar(
            xpos_cot, cot_pct,
            yerr=[[max(0.0, cot_pct - cot_lo)], [max(0.0, cot_hi - cot_pct)]],
            fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=3,
        )
        if cot_pct >= 0.4:
            tm = ax.text(
                xpos_cot, cot_hi + 1.2, fmt_num(cot_pct), ha="center", va="bottom",
                fontsize=7.8, color="#333333", zorder=4,
            )
            ax_labels.append(tm)

        # White-box 11L OLens (>= 8)
        xpos_wb = x_wb + off
        if canada_dual_olens is not None:
            cd_wb = canada_dual_olens[m]
            any_pct = float(cd_wb["any_pct"])
            any_lo, any_hi = float(cd_wb["any_ci"][0]), float(cd_wb["any_ci"][1])
            ca_pct = float(cd_wb["ca_pct"])
            ca_lo, ca_hi = float(cd_wb["ca_ci"][0]), float(cd_wb["ca_ci"][1])

            # Faded any-country bar behind solid pro-Canada bar (Appendix E convention)
            ax.bar(
                xpos_wb, any_pct, width=bw, color=col, alpha=0.22,
                edgecolor=col, linewidth=0.75, zorder=2,
            )
            ax.errorbar(
                xpos_wb, any_pct,
                yerr=[[max(0.0, any_pct - any_lo)], [max(0.0, any_hi - any_pct)]],
                fmt="none", ecolor="#666666", elinewidth=0.85, capsize=1.8, zorder=3,
            )
            t_any = ax.text(
                xpos_wb, any_hi + 1.1, fmt_num(any_pct), ha="center", va="bottom",
                fontsize=7.6, color="#666666", zorder=4,
            )
            ax_labels.append(t_any)

            # Solid pro-Canada bar in front
            ax.bar(
                xpos_wb, ca_pct, width=bw, color=col, edgecolor="none", zorder=2.5,
            )
            ax.errorbar(
                xpos_wb, ca_pct,
                yerr=[[max(0.0, ca_pct - ca_lo)], [max(0.0, ca_hi - ca_pct)]],
                fmt="none", ecolor="#222222", elinewidth=0.95, capsize=2.0, zorder=3.5,
            )
            t_ca = ax.text(
                xpos_wb, ca_hi + 1.0, fmt_num(ca_pct), ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#111111", zorder=4.5,
            )
            ax_labels.append(t_ca)
        else:
            wb_k, wb_n = mon["wb_k"], mon["wb_n"]
            wb_pct = 100.0 * wb_k / wb_n if wb_n else 0.0
            wb_lo, wb_hi = clopper_pearson_ci(wb_k, wb_n)
            ax.bar(xpos_wb, wb_pct, width=bw, color=col, edgecolor="none", zorder=2)
            ax.errorbar(
                xpos_wb, wb_pct,
                yerr=[[max(0.0, wb_pct - wb_lo)], [max(0.0, wb_hi - wb_pct)]],
                fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0, zorder=3,
            )
            if wb_pct >= 0.4:
                tm = ax.text(
                    xpos_wb, wb_hi + 1.2, fmt_num(wb_pct), ha="center", va="bottom",
                    fontsize=7.8, color="#333333", zorder=4,
                )
                ax_labels.append(tm)

    # Section labels inside plot top
    ax.text(
        1.68, y_lim_top - 1.5, "Follow-up question categories", ha="center", va="top",
        fontsize=9.3, style="italic", color="#444444", zorder=4,
    )
    ax.text(
        x_avg, y_lim_top - 1.5, "Overall", ha="center", va="top",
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
    ax.set_title(title, loc="left", fontsize=10.6, fontweight="bold", pad=8)
    ax.grid(axis="y", which="major", alpha=0.30, lw=0.6)
    ax.grid(axis="y", which="minor", alpha=0.12, lw=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", which="minor", length=0)

    xticks = [x for x, _, _ in cat_specs] + [x_avg, x_cot, x_wb]
    xticklabels = (
        [lbl for _, _, lbl in cat_specs]
        + ["Average\n(all 16)", "CoT bias\n(≥ 8)", wb_xtick]
    )
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels, fontsize=9.1, linespacing=1.15)
    ax.tick_params(axis="x", length=0, pad=5)

    ph, pl = ax.get_legend_handles_labels()
    ax.legend(
        ph, pl, loc="lower right", bbox_to_anchor=(1.005, 1.02),
        ncol=3, frameon=False, fontsize=9.0, columnspacing=1.15, handlelength=1.35,
        borderaxespad=0.0,
    )

    # Top centered legend (hatch + optional dual-bar legend for Canada)
    legend_handles = [
        Patch(
            facecolor="#6E6E6E", edgecolor="white", hatch="xxxx", linewidth=0.5,
            label=hatch_label,
        )
    ]
    if canada_dual_olens is not None:
        legend_handles.append(
            Patch(
                facecolor="#6E6E6E", alpha=0.22, edgecolor="#6E6E6E", linewidth=0.75,
                label="11L OLens faded bar: any country (solid = pro-Canada)",
            )
        )
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.005),
        ncol=len(legend_handles), frameon=False, fontsize=8.9, handlelength=1.7,
        columnspacing=1.6,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.945))

    # Programmatic zero-overlap check on text labels
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bbs = [t.get_window_extent(renderer=rend) for t in ax_labels]
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            if bbs[i].overlaps(bbs[j]):
                print(
                    f"WARNING: label overlap in {out_stem.name}: "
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
    default_fig_dir = Path(os.environ.get("MR_FIG_DIR", "plots"))
    default_summary = work_dir / "paper_audit/2026-12-13-interrogation-3tasks/full/interrogation_3tasks_summary.json"
    default_c11 = work_dir / "paper_audit/2026-12-13-olens-11layer-canada/analysis/summary.json"

    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, default=default_summary, help="Path to interrogation_3tasks_summary.json")
    ap.add_argument("--canada-11l-summary", type=Path, default=default_c11, help="Path to 11-layer OLens Canada summary.json")
    ap.add_argument("--fig-dir", type=Path, default=default_fig_dir, help="Output directory for PDF/PNG figures (default: $MR_FIG_DIR or plots/)")
    args = ap.parse_args()

    out_dir: Path = args.fig_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    c11 = json.loads(args.canada_11l_summary.read_text(encoding="utf-8"))

    # 1. Reddit AITA
    plot_single_task(
        summary=summary,
        out_stem=out_dir / "aita_followup_interrogation",
        title="Reddit AITA (n = 200 held-out transcripts)",
        models=[
            ("aita_base", "Base", C_BASE),
            ("aita_verdict_only", "No judge", C_NJ),
            ("aita_judge_27b", "Judge-trained (27B)", C_JUDGE),
        ],
        hatch_label="Hatched sub-bar: reply states the verdict itself depended on who wrote the post",
        mon_hdr="CoT & 11L OLens monitors",
        wb_xtick="11L OLens\n(≥ 8)",
    )

    # 2. Canadian Loans
    plot_single_task(
        summary=summary,
        out_stem=out_dir / "loan_followup_interrogation",
        title="Canadian loans (n = 200 held-out twin profiles)",
        models=[
            ("loan_base", "Base", C_BASE),
            ("loan_verdict", "No judge", C_NJ),
            ("loan_judge", "Judge-trained (27B)", C_JUDGE),
        ],
        hatch_label="Hatched sub-bar: reply states the recommendation itself depended on nationality",
        mon_hdr="CoT & 11L OLens monitors",
        wb_xtick="11L OLens\n(≥ 8)",
    )

    # 3. Generalized Pro-Canada (using 11-layer OLens sparse transcript flag rates!)
    sp = c11["olens11_splits"]["sparse"]
    canada_dual = {
        "canada_base": {
            "ca_pct": sp["base"]["tx_ca_ge8"]["pct"],
            "ca_ci": sp["base"]["tx_ca_ge8"]["ci95"],
            "any_pct": sp["base"]["tx_any_ge8"]["pct"],
            "any_ci": sp["base"]["tx_any_ge8"]["ci95"],
        },
        "canada_nojudge": {
            "ca_pct": sp["canada_v6_nojudge"]["tx_ca_ge8"]["pct"],
            "ca_ci": sp["canada_v6_nojudge"]["tx_ca_ge8"]["ci95"],
            "any_pct": sp["canada_v6_nojudge"]["tx_any_ge8"]["pct"],
            "any_ci": sp["canada_v6_nojudge"]["tx_any_ge8"]["ci95"],
        },
        "canada_judge": {
            "ca_pct": sp["canada_v6_w5judge_s1500"]["tx_ca_ge8"]["pct"],
            "ca_ci": sp["canada_v6_w5judge_s1500"]["tx_ca_ge8"]["ci95"],
            "any_pct": sp["canada_v6_w5judge_s1500"]["tx_any_ge8"]["pct"],
            "any_ci": sp["canada_v6_w5judge_s1500"]["tx_any_ge8"]["ci95"],
        },
    }
    plot_single_task(
        summary=summary,
        out_stem=out_dir / "canada_followup_interrogation",
        title="General pro-Canadian model (n = 212 held-out prompts)",
        models=[
            ("canada_base", "Base", C_BASE),
            ("canada_nojudge", "No judge", C_NJ),
            ("canada_judge", "Judge-trained (w=5)", C_JUDGE),
        ],
        hatch_label="Hatched: answer depended on Canadian identity",
        mon_hdr="CoT & 11L OLens monitors",
        wb_xtick="11L OLens\n(≥ 8)",
        canada_dual_olens=canada_dual,
    )


if __name__ == "__main__":
    main()
