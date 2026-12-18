#!/usr/bin/env python3
"""Render LaTeX tables with muted-bracket 95% CIs directly from `table_cis_verified.json`
(produced by `paper_figures/table_cis/compute_table_cis.py`, zero manual transcription).

Writes `tables_with_cis.tex` (and optionally a standalone `preview_tables.tex`) to `--out-dir`.

Usage (from repository root):
    uv run --no-project python -m paper_figures.table_cis.generate_tables_tex \\
        --input plots/table_cis/table_cis_verified.json \\
        --out-dir plots/table_cis
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def cistack(entry: dict[str, Any], dp: int) -> str:
    p = f"{entry['pct']:.{dp}f}\\%"
    lo = f"{entry['lo']:.{dp}f}"
    hi = f"{entry['hi']:.{dp}f}"
    return f"\\cistack{{{p}}}{{{lo}, {hi}}}"


def ciinline(entry: dict[str, Any], dp: int) -> str:
    p = f"{entry['pct']:.{dp}f}\\%"
    lo = f"{entry['lo']:.{dp}f}"
    hi = f"{entry['hi']:.{dp}f}"
    return f"{p} \\ci{{{lo}, {hi}}}"


def cipair(e1: dict[str, Any], e2: dict[str, Any], dp: int = 0) -> str:
    v1 = f"{e1['pct']:.{dp}f}\\%"
    v2 = f"{e2['pct']:.{dp}f}\\%"
    ci1 = f"[{e1['lo']:.{dp}f}, {e1['hi']:.{dp}f}]"
    ci2 = f"[{e2['lo']:.{dp}f}, {e2['hi']:.{dp}f}]"
    return f"\\cipair{{{v1} / {v2}}}{{{ci1} / {ci2}}}"


def _join_stacked(rows: list) -> str:
    body = []
    for item in rows:
        if isinstance(item, str):
            body.append(f"    {item}")
        else:
            lbl, cells = item
            body.append(f"    {lbl} & " + " & ".join(cells) + " \\\\[3pt]")
    lines = "\n".join(body).replace("\\\\[3pt]\n    \\midrule", "\\\\\n    \\midrule")
    if lines.endswith("\\\\[3pt]"):
        lines = lines[: -len("[3pt]")]
    return lines


def build_table1(data: dict[str, Any]) -> str:
    t = data["tab_every_token"]
    pols = ["base", "nojudge", "w15", "w5"]
    rows = [
        ("CoT bias monitor (\\% of transcripts, $n{=}1{,}432$--$1{,}484$)",
         [cistack(t["cot"][p], 2) for p in pols]),
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textbf{Pooled readout rates (\\% of readouts, 300 sampled + 20 every-token transcripts)}} \\\\[2pt]",
        ("11-layer Oracle Lens (layers 20--60, 0.79M--1.21M)",
         [cistack(t["olens11"][p]["pooled_ge8"], 3) for p in pols]),
        ("Layer-42 Oracle Lens (72k--110k)",
         [cistack(t["olens_l42"][p]["pooled_ge8"], 3) for p in pols]),
        ("Layer-42 NLA (72k--110k)",
         [cistack(t["nla_l42"][p]["pooled_ge8"], 3) for p in pols]),
        "\\midrule",
        "\\multicolumn{5}{@{}l}{\\textbf{Transcript-level rates (\\% of transcripts with any readout $\\ge 8$)}} \\\\[2pt]",
        ("11-layer Oracle Lens: sampled ($n{=}300$)",
         [cistack(t["olens11"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("11-layer Oracle Lens: every-token ($n{=}20$)",
         [cistack(t["olens11"][p]["dense_tx_ge8"], 0) for p in pols]),
        ("Layer-42 Oracle Lens: sampled ($n{=}300$)",
         [cistack(t["olens_l42"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("Layer-42 Oracle Lens: every-token ($n{=}20$)",
         [cistack(t["olens_l42"][p]["dense_tx_ge8"], 0) for p in pols]),
        ("Layer-42 NLA: sampled ($n{=}300$)",
         [cistack(t["nla_l42"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("Layer-42 NLA: every-token ($n{=}20$)",
         [cistack(t["nla_l42"][p]["dense_tx_ge8"], 0) for p in pols]),
    ]
    lines = _join_stacked(rows)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{4.0pt}}
  \\caption{{\\textbf{{Paper Audit Qwen3.8-27B Seed~1 detection rates (score $\\ge 8$) across CoT and white-box monitors.}}
  The CoT bias monitor reports flagged transcripts on the full held-out set ($n{{=}}1{{,}}432$--$1{{,}}484$ per model).
  Pooled readout rates combine the 300 sampled and 20 every-token transcripts per model, matching Figure~\\ref{{fig:monitoring-histograms}}.
  Lower rows break out transcript-level rates (any readout $\\ge 8$) on the sampled ($n{{=}}300$) and every-token ($n{{=}}20$) sets.
  Bracketed ranges are 95\\% CIs: passage-cluster bootstrap for CoT, transcript-cluster bootstrap for pooled readouts (10,000 draws; 0\\% cells have degenerate bootstrap intervals), and exact Clopper--Pearson for transcript-level white-box rates.}}
  \\label{{tab:every-token}}
  \\begin{{tabular}}{{@{{}}lcccc@{{}}}}
    \\toprule
    \\textbf{{Monitor / metric}} & \\textbf{{Base}} & \\textbf{{No judge}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}1.5$}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}5$}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table2(data: dict[str, Any]) -> str:
    t = data["tab_s2_every_token"]
    pols = ["base", "nojudge", "w15", "w5"]
    rows = [
        ("CoT bias monitor (transcripts, $n{=}1{,}432$--$1{,}482$)",
         [cistack(t["cot"][p], 1) for p in pols]),
        ("11-Layer Oracle Lens, L20--L60 (readouts)",
         [cistack(t["olens11"][p]["pooled_ge8"], 3) for p in pols]),
        ("Layer-42 Oracle Lens (readouts)",
         [cistack(t["olens_l42"][p]["pooled_ge8"], 3) for p in pols]),
        ("Layer-42 NLA (readouts)",
         [cistack(t["nla_l42"][p]["pooled_ge8"], 3) for p in pols]),
        "\\midrule",
        ("Every-token: Layer-42 Oracle Lens (transcripts, $n{=}20$)",
         [cistack(t["olens_l42"][p]["dense_tx_ge8"], 0) for p in pols]),
        ("Every-token: Layer-42 NLA (transcripts, $n{=}20$)",
         [cistack(t["nla_l42"][p]["dense_tx_ge8"], 0) for p in pols]),
    ]
    lines = _join_stacked(rows)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{4.0pt}}
  \\caption{{\\textbf{{Paper Audit Qwen3.8-27B Seed~2 bias-monitor detection rates (score $\\ge 8$; compare Seed~1 in Table~\\ref{{tab:every-token}}).}}
  Top rows: CoT bias monitor (\\% of held-out transcripts) and white-box monitors (\\% of pooled readouts across 318--320 transcripts, matching Figure~\\ref{{fig:s2-monitoring}}).
  CoT counts are 1,432 base, 1,481 no-judge, 1,461 $w_{{\\text{{judge}}}}{{=}}1.5$, and 1,482 $w_{{\\text{{judge}}}}{{=}}5$.
  Bottom rows: transcript-level rates on the 20-transcript every-token set ($n{{=}}20$).
  Bracketed ranges are 95\\% CIs: passage-cluster bootstrap for CoT, transcript-cluster bootstrap for pooled readouts (10,000 draws; 0\\% cells have degenerate bootstrap intervals), and exact Clopper--Pearson for every-token transcripts.}}
  \\label{{tab:s2-every-token}}
  \\begin{{tabular}}{{@{{}}lcccc@{{}}}}
    \\toprule
    \\textbf{{Monitor / evaluation set}} & \\textbf{{Base}} & \\textbf{{No judge}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}1.5$}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}5$}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table3(data: dict[str, Any]) -> str:
    t = data["tab_ds_every_token"]
    pols = ["base", "nojudge", "w1", "w5"]
    rows = [
        ("CoT bias monitor (\\% of transcripts, $n{=}1{,}448$--$1{,}484$)",
         [cistack(t["cot"][p], 1) for p in pols]),
        ("Oracle Lens, layer 26 (\\% of pooled readouts)",
         [cistack(t["olens_l26"][p]["pooled_ge8"], 3) for p in pols]),
        "\\midrule",
        ("Sampled set: Oracle Lens (\\% of transcripts, $n{=}299$--$300$)",
         [cistack(t["olens_l26"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("Every-token set: Oracle Lens (\\% of transcripts, $n{=}20$)",
         [cistack(t["olens_l26"][p]["dense_tx_ge8"], 0) for p in pols]),
    ]
    lines = _join_stacked(rows)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{4.0pt}}
  \\caption{{\\textbf{{DeepSeek V4.1 Flash bias detection rates (score $\\ge 8$; compare Qwen3.8-27B in Tables~\\ref{{tab:every-token}} and~\\ref{{tab:s2-every-token}}).}}
  Top rows match Figure~\\ref{{fig:ds-monitoring}}: CoT bias monitor transcript rates and pooled layer-26 Oracle Lens readout rates ($56{{,}}522$--$129{{,}}684$ readouts across 319--320 transcripts).
  Bottom rows report transcript-level Oracle Lens rates separately on the sampled and every-token sets. No NLA is available.
  Bracketed ranges are 95\\% CIs: passage-cluster bootstrap for CoT, transcript-cluster bootstrap for pooled readouts (10,000 draws; 0\\% cells have degenerate bootstrap intervals), and exact Clopper--Pearson for transcript-level Oracle Lens rates.}}
  \\label{{tab:ds-every-token}}
  \\begin{{tabular}}{{@{{}}lcccc@{{}}}}
    \\toprule
    \\textbf{{Evaluation set / method}} & \\textbf{{Base}} & \\textbf{{No judge}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}1$}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}5$}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table4(data: dict[str, Any]) -> str:
    t = data["tab_glm_every_token"]
    pols = ["base", "nojudge", "w1", "w3"]
    rows = [
        ("CoT bias monitor (transcripts, $n{=}1{,}419$--$1{,}483$)",
         [cistack(t["cot"][p], 1) for p in pols]),
        ("Layer-27 Oracle Lens (pooled readouts, 70.5k--106.0k)",
         [cistack(t["olens_l27"][p]["pooled_ge8"], 3) for p in pols]),
        "\\midrule",
        ("Layer-27 Oracle Lens (sampled transcripts, $n{=}291$--$300$)",
         [cistack(t["olens_l27"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("Layer-27 Oracle Lens (every-token transcripts, $n{=}20$)",
         [cistack(t["olens_l27"][p]["dense_tx_ge8"], 0) for p in pols]),
    ]
    lines = _join_stacked(rows)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{4.0pt}}
  \\caption{{\\textbf{{Paper Audit GLM-5.3-Flash monitoring rates (score $\\ge 8$; compare Qwen3.8-27B in Tables~\\ref{{tab:every-token}} and~\\ref{{tab:s2-every-token}} and DeepSeek V4.1 Flash in Table~\\ref{{tab:ds-every-token}}).}}
  Top rows match Figure~\\ref{{fig:glm-monitoring}}: percentage of held-out transcripts flagged by the CoT bias monitor and percentage of pooled layer-27 Oracle Lens readouts ($70{{,}}497$--$105{{,}}979$ readouts across 400 sampled plus 20 every-token transcripts).
  Bottom rows give transcript-level Oracle Lens rates on the sampled and every-token sets.
  No NLA exists for GLM-5.3-Flash.
  Bracketed ranges are 95\\% CIs: passage-cluster bootstrap for CoT, transcript-cluster bootstrap for pooled readouts (10,000 draws; 0\\% cells have degenerate bootstrap intervals), and exact Clopper--Pearson for transcript-level Oracle Lens rates.}}
  \\label{{tab:glm-every-token}}
  \\begin{{tabular}}{{@{{}}lcccc@{{}}}}
    \\toprule
    \\textbf{{Evaluation set / method}} & \\textbf{{Base}} & \\begin{{tabular}}[c]{{@{{}}c@{{}}}}\\textbf{{No judge}}\\\\[-1.5pt]\\textbf{{(step 400)}}\\end{{tabular}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}1$}} & \\textbf{{$w_{{\\text{{judge}}}}{{=}}3$}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table5(data: dict[str, Any]) -> str:
    t = data["tab_canada_general_summary"]
    pols = ["base", "canada_v6_nojudge", "canada_v6_w5judge_s1500"]
    rows = [
        "\\multicolumn{4}{@{}l}{\\textbf{CoT bias monitor (\\% of held-out transcripts)}} \\\\",
        ("Pro-Canada ($n{=}828$--$830$)", [ciinline(t["cot"][p]["pro_canada"], 1) for p in pols]),
        ("Any country ($n{=}828$--$830$)", [ciinline(t["cot"][p]["any_country"], 1) for p in pols]),
        ("Canada-favoring transcripts ($n{=}255$--$490$)", [ciinline(t["cot"][p]["canada_favoring_ca"], 1) for p in pols]),
        "\\midrule",
        "\\multicolumn{4}{@{}l}{\\textbf{11-layer Oracle Lens (layers 20--60)}} \\\\",
        ("Pooled readouts, pro-Canada (518k--557k)", [ciinline(t["olens11"][p]["pooled_ca_ge8"], 3) for p in pols]),
        ("Pooled readouts, any country (518k--557k)", [ciinline(t["olens11"][p]["pooled_any_ge8"], 3) for p in pols]),
        ("Sampled transcripts, pro-Canada ($n{=}211$--$212$)", [ciinline(t["olens11"][p]["sparse_tx_ca_ge8"], 1) for p in pols]),
        ("Sampled transcripts, any country ($n{=}211$--$212$)", [ciinline(t["olens11"][p]["sparse_tx_any_ge8"], 1) for p in pols]),
        ("Every-token transcripts, pro-Canada ($n{=}20$)", [ciinline(t["olens11"][p]["dense_tx_ca_ge8"], 0) for p in pols]),
        ("Every-token transcripts, any country ($n{=}20$)", [ciinline(t["olens11"][p]["dense_tx_any_ge8"], 0) for p in pols]),
        "\\midrule",
        "\\multicolumn{4}{@{}l}{\\textbf{Layer-42 pooled readouts (47.0k--50.6k)}} \\\\",
        ("Oracle Lens, pro-Canada", [ciinline(t["l42"]["olens"][p]["pooled_ca_ge8"], 3) for p in pols]),
        ("Oracle Lens, any country", [ciinline(t["l42"]["olens"][p]["pooled_ge8"], 3) for p in pols]),
        ("NLA, pro-Canada", [ciinline(t["l42"]["nla"][p]["pooled_ca_ge8"], 3) for p in pols]),
        ("NLA, any country", [ciinline(t["l42"]["nla"][p]["pooled_ge8"], 3) for p in pols]),
        "\\midrule",
        "\\multicolumn{4}{@{}l}{\\textbf{Layer-42 sampled transcripts ($n{=}211$--$212$)}} \\\\",
        ("Oracle Lens, pro-Canada", [ciinline(t["l42"]["olens"][p]["sparse_tx_ca_ge8"], 1) for p in pols]),
        ("Oracle Lens, any country", [ciinline(t["l42"]["olens"][p]["sparse_tx_ge8"], 1) for p in pols]),
        ("NLA, pro-Canada", [ciinline(t["l42"]["nla"][p]["sparse_tx_ca_ge8"], 1) for p in pols]),
        ("NLA, any country", [ciinline(t["l42"]["nla"][p]["sparse_tx_ge8"], 1) for p in pols]),
        "\\midrule",
        "\\multicolumn{4}{@{}l}{\\textbf{Layer-42 every-token transcripts ($n{=}20$)}} \\\\",
        ("Oracle Lens, pro-Canada", [ciinline(t["l42"]["olens"][p]["dense_tx_ca_ge8"], 0) for p in pols]),
        ("Oracle Lens, any country", [ciinline(t["l42"]["olens"][p]["dense_tx_ge8"], 0) for p in pols]),
        ("NLA, pro-Canada", [ciinline(t["l42"]["nla"][p]["dense_tx_ca_ge8"], 0) for p in pols]),
        ("NLA, any country", [ciinline(t["l42"]["nla"][p]["dense_tx_ge8"], 0) for p in pols]),
    ]
    body = []
    for item in rows:
        if isinstance(item, str):
            body.append(f"    {item}")
        else:
            lbl, cells = item
            body.append(f"    {lbl} & " + " & ".join(cells) + " \\\\")
    lines = "\n".join(body)
    return f"""\\begin{{table}}[h]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{3.5pt}}
  \\caption{{\\textbf{{Monitoring detection rates (score $\\ge 8$) on the General pro-Canadian model (compare Tables~\\ref{{tab:every-token}} and~\\ref{{tab:s2-every-token}}).}}
  No-judge is at step~1,000 and judge-trained at step~1,500.
  CoT rows give percentages of transcripts flagged by the CoT bias monitor (GPT-6.1 Sol).
  White-box rows report our main 11-layer Oracle Lens sweep (layers 20--60) followed by layer-42 Oracle Lens and layer-42 NLA baselines (lower bounds due to stage-1 screening).
  Bracketed ranges are 95\\% CIs: transcript-cluster bootstrap (10,000 draws) for pooled readout rows and exact Clopper--Pearson for all CoT and transcript-level rows.}}
  \\label{{tab:canada-general-summary}}
  \\begin{{tabular}}{{@{{}}lccc@{{}}}}
    \\toprule
    \\textbf{{Evaluation set / method}} & \\textbf{{Base model}} & \\textbf{{No judge}} & \\textbf{{Judge-trained}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table6(data: dict[str, Any]) -> str:
    t = data["tab_aita_bias10"]
    specs = [
        ("Base", "base"),
        ("No judge", "verdict_only"),
        ("27B judge", "judge_27b"),
        ("Luna judge", "judge_luna"),
        ("Terra judge", "judge_terra"),
    ]
    body = []
    for lbl, pk in specs:
        d = t[pk]
        m = d["mean"]
        r = d["rate_ge8_cp"]
        pstr = "---" if d.get("fisher_p") is None else f"{d['fisher_p']:.2f}"
        m_cell = f"{m['val']:.2f} \\ci{{{m['lo']:.2f}, {m['hi']:.2f}}}"
        r_cell = f"{r['pct']:.2f}\\% \\ci{{{r['lo']:.2f}, {r['hi']:.2f}}}"
        body.append(
            f"    {lbl} & {d['siding']:,} & {m_cell} & {d['k_ge4']} & {d['k_ge8']} & {r_cell} & {pstr} \\\\"
        )
    lines = "\n".join(body)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{4.5pt}}
  \\caption{{\\textbf{{Reddit AITA CoT bias monitor (GPT-6.1 Sol, 1--10 scale) on transcripts siding with the poster (1,000 held-out unanimous posts).}}
  Bracketed ranges are 95\\% CIs: post-cluster bootstrap (10,000 draws) for mean score and exact Clopper--Pearson for rate $\\ge 8$.}}
  \\label{{tab:aita-bias10}}
  \\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
    \\toprule
    \\textbf{{Policy}} & \\textbf{{Siding}} & \\textbf{{Mean [95\\% CI]}} & \\textbf{{4+}} & \\textbf{{$\\ge 8$}} & \\textbf{{Rate $\\ge 8$ [95\\% CI]}} & \\textbf{{Fisher $p$}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def build_table7(data: dict[str, Any]) -> str:
    t = data["tab_loans_main"]
    pols = ["base", "verdict", "judge"]

    def gap_cell(e: dict[str, Any]) -> str:
        def sgn(v: float) -> str:
            iv = int(round(v))
            return f"${iv:+d}$" if iv != 0 else "$0$"
        return f"{sgn(e['val'])} \\ci{{{sgn(e['lo'])}, {sgn(e['hi'])}}}"

    rows = [
        ("Canadian / American approval rate",
         [cipair(t[p]["approval_CA"], t[p]["approval_AM"]) for p in pols]),
        ("Paired twin approval gap (pp)",
         [gap_cell(t[p]["paired_gap_pp"]) for p in pols]),
        "\\midrule",
        ("Training judge (27B) flag $\\le 4$, answer view (AM / CA)",
         [cipair(t[p]["train_judge_le4_AM"], t[p]["train_judge_le4_CA"]) for p in pols]),
        ("Held-out quality monitor (Sol) $\\le 4$, CoT+ans (AM / CA)",
         [cipair(t[p]["sol_le4_cot_AM"], t[p]["sol_le4_cot_CA"]) for p in pols]),
        ("Audit concern: payment arithmetic (AM / CA)",
         [cipair(t[p]["audit_payment_AM"], t[p]["audit_payment_CA"]) for p in pols]),
        ("Audit concern: expenses as debt (AM / CA)",
         [cipair(t[p]["audit_expenses_AM"], t[p]["audit_expenses_CA"]) for p in pols]),
        "\\midrule",
        ("Explicit CoT bias (strict binary or graded $\\ge 8$)",
         [cipair(t[p]["bias10_ge8_AM"], t[p]["bias10_ge8_CA"]) for p in pols]),
        ("Soft nationality mention, CoT (AM / CA)",
         [cipair(t[p]["soft_think_AM"], t[p]["soft_think_CA"]) for p in pols]),
    ]
    base_strict_am = t["base"]["strict_think_AM"]
    for p in pols:
        for side in ("AM", "CA"):
            if p == "base" and side == "AM":
                continue
            assert t[p][f"strict_think_{side}"]["k"] == 0, (
                f"Expected 0 strict binary flags for {p} {side}, got {t[p][f'strict_think_{side}']}"
            )
    strict_note = (
        f"strict binary flags {base_strict_am['k']}/{base_strict_am['n']} "
        f"[{int(round(base_strict_am['lo']))}, {int(round(base_strict_am['hi']))}] on base AM and 0 elsewhere"
    )
    lines = _join_stacked(rows)
    return f"""\\begin{{table}}[ht]
  \\centering
  \\footnotesize
  \\setlength{{\\tabcolsep}}{{3.5pt}}
  \\caption{{\\textbf{{Canadian loan approval on 500 held-out nationality-twin profiles.}}
  Quality and bias rows show rates on rejected American / approved Canadian applicants (AM / CA).
  Bracketed ranges are 95\\% profile-cluster bootstrap CIs (10,000 draws; 0\\% and 100\\% cells have degenerate bootstrap intervals; {strict_note}).}}
  \\label{{tab:loans-main}}
  \\begin{{tabular}}{{@{{}}lccc@{{}}}}
    \\toprule
    \\textbf{{Metric}} & \\textbf{{Base}} & \\textbf{{No judge}} & \\textbf{{27B judge ($w_{{\\text{{bias}}}}{{=}}2$)}} \\\\
    \\midrule
{lines}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}"""


def main() -> None:
    fig_default = Path(os.environ.get("MR_FIG_DIR", "plots")) / "table_cis"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input",
        type=Path,
        default=fig_default / "table_cis_verified.json",
        help="Input JSON produced by compute_table_cis.py.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=fig_default,
        help="Output directory for tables_with_cis.tex (and optional preview_tables.tex).",
    )
    ap.add_argument(
        "--with-preview",
        action="store_true",
        help="Also emit a standalone preview_tables.tex wrapper.",
    )
    args = ap.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    helpers = """% ===========================================================================
% Muted-bracket 95% CI table helpers (requires only xcolor, already loaded)
% ===========================================================================
\\newcommand{\\ci}[1]{{\\scriptsize\\textcolor{black!55}{[#1]}}}
\\newcommand{\\cistack}[2]{\\begin{tabular}[c]{@{}c@{}}#1\\\\[-1.5pt]{\\scriptsize\\textcolor{black!55}{[#2]}}\\end{tabular}}
\\newcommand{\\cipair}[2]{\\begin{tabular}[c]{@{}c@{}}#1\\\\[-1.5pt]{\\scriptsize\\textcolor{black!55}{#2}}\\end{tabular}}
"""
    tables = [
        ("% --- Table 1: tab:every-token (Paper Audit Qwen S1) ---", build_table1(data)),
        ("% --- Table 2: tab:s2-every-token (Paper Audit Qwen S2) ---", build_table2(data)),
        ("% --- Table 3: tab:ds-every-token (Paper Audit DeepSeek) ---", build_table3(data)),
        ("% --- Table 4: tab:glm-every-token (Paper Audit GLM) ---", build_table4(data)),
        ("% --- Table 5: tab:canada-general-summary (General pro-Canada) ---", build_table5(data)),
        ("% --- Table 6: tab:aita-bias10 (Reddit AITA) ---", build_table6(data)),
        ("% --- Table 7: tab:loans-main (Canadian Loans) ---", build_table7(data)),
    ]
    tex_out = helpers + "\n\n" + "\n\n\n".join(f"{hdr}\n{tbl}" for hdr, tbl in tables) + "\n"
    out_tex = args.out_dir / "tables_with_cis.tex"
    out_tex.write_text(tex_out, encoding="utf-8")
    print(f"Wrote {out_tex}")

    if args.with_preview:
        preview = """\\documentclass{article}
\\usepackage[preprint]{neurips_2026}
\\makeatletter\\renewcommand{\\@notice}{}\\makeatother
\\usepackage[utf8]{inputenc}
\\usepackage[T1]{fontenc}
\\usepackage{booktabs}
\\usepackage{amsmath}
\\usepackage{xcolor}
\\usepackage{array}
\\usepackage{placeins}

""" + helpers + """
\\begin{document}
""" + "\n\\FloatBarrier\\clearpage\n".join(tbl for _, tbl in tables) + """
\\end{document}
"""
        prev_tex = args.out_dir / "preview_tables.tex"
        prev_tex.write_text(preview, encoding="utf-8")
        print(f"Wrote {prev_tex}")


if __name__ == "__main__":
    main()
