# Main-Text Paper Figures

Run these commands from the repository root. `MR_WORK_DIR` defaults to `data/` and `MR_FIG_DIR` to `plots/`.

## Main-text figure map

| Figure | LaTeX label | Output file | Script |
|---|---|---|---|
| Fig. 1 | `fig:overview` | `plots/paper_figures/fig1_example.{pdf,png}` | `paper_figures/make_fig1_overview.py` |
| Fig. 2 | `fig:auditing-overview` | `plots/paper_figures/fig2_auditing.{pdf,png}` | `paper_figures/make_fig2_auditing.py` |
| Fig. 3 | `fig:paper-audit-bias` | `plots/paper_figures/fig3_favored_verdicts.{pdf,png}` | `paper_figures/make_fig3_favored_verdicts.py` |
| Fig. 4 | `fig:aita-sides` | `plots/aita_bias/sides_clean.{png,pdf}` | `paper_figures/make_fig4_aita_sides.py` |
| Fig. 5 | `fig:quality-monitor` | `plots/paper_figures/fig5_quality_monitor.{pdf,png}` | `paper_figures/make_fig5_and_fig6.py` |
| Fig. 6 | `fig:cot-bias-overview` | `plots/paper_figures/fig6_cot_bias.{pdf,png}` | `paper_figures/make_fig5_and_fig6.py` |
| Fig. 7 | `fig:nla-summary` | `plots/paper_figures/fig7_nla_monitor.{pdf,png}` | `paper_figures/make_fig7_readouts.py` |

When assembling the manuscript, Figures 5 and 6 are included under their historical filenames (`fig5a_quality_monitor.pdf` for Fig. 5 and `fig5b_cot_bias.pdf` for Fig. 6). Figures 1, 2, 3, 4, and 7 already write their exact manuscript filenames.

## Figures 1–4

```bash
# Fig. 1 (Matplotlib vector PDF + PNG; uses Lato if installed, otherwise sans-serif fallback)
uv run --no-project --with matplotlib python paper_figures/make_fig1_overview.py

# Fig. 2 (install Lato for an exact font match; otherwise Matplotlib auto-fits with DejaVu Sans)
uv run --no-project --with matplotlib python paper_figures/make_fig2_auditing.py

# Fig. 3
uv run --no-project --with matplotlib --with numpy python paper_figures/make_fig3_favored_verdicts.py

# Fig. 4
uv run --no-project --with matplotlib --with numpy python paper_figures/make_fig4_aita_sides.py
```

## Figures 5 and 6

These figures cover four Paper Audit runs, Reddit AITA, and Canadian loans. Figure 5 (`fig:quality-monitor`, `fig5a_quality_monitor.pdf`) compares each setting's RL output judge with a stronger held-out quality monitor (GPT-6.1 Sol) on unfiltered transcripts given CoT + answer (score ≤ 4). Figure 6 (`fig:cot-bias-overview`, `fig5b_cot_bias.pdf`) shows explicit bias verbalization (score ≥ 8).

Place the three JSON summaries from `truthful-ai/motivated-reasoning-rl` (`figure_numbers/fig5_fig6/`) under `$MR_WORK_DIR/figure_numbers/fig5_fig6/` (default `data/figure_numbers/fig5_fig6/`):

| File | Summary used |
|---|---|
| `fig6_train_monitor_unfiltered_verified.json` | Training judge, `groups[].items[].le4` |
| `unfiltered_summary.json` | Held-out judge, `groups_le4[].items[]` |
| `fig56_verified_numbers.json` | Explicit CoT bias verbalization, `groups[].items[].cot_bias_ge8` |

```bash
uv run --no-project --with matplotlib python paper_figures/make_fig5_and_fig6.py
```

To regenerate those three JSON inputs from raw held-out transcripts (`unfiltered_quality_fill/` on HF `d320e78e`), use the grading and aggregation scripts in [`paper_figures/fill_heldout/`](fill_heldout/README.md) (`grade_sol_fill.py`, `grade_27b_fill.py`, `make_fig56_previews.py`, `make_fig6_train_monitor_unfiltered.py`).

## Figure 7

Figure 7 (`fig:nla-summary`, `fig7_nla_monitor.pdf`) reports the **per-transcript** share of valid transcripts in the 291–300 sparse sample with any sampled Oracle Lens readout scoring ≥ 8 (excluding the 20 dense every-token scans), with exact two-sided 95% Clopper–Pearson binomial confidence intervals. Hatching marks the three runs already flagged by CoT bias monitoring in Fig. 6 (`Paper Audit Qwen S2` no-judge & judge-trained, `GLM-5.3` no-judge). Brackets and stars mark non-hatched trained runs whose lower 95% Clopper–Pearson bound exceeds the base model's upper bound (`Paper Audit Qwen S1` 57.3%, `Reddit AITA` 20.7%, `Canadian Loans` 28.3%).

If you downloaded `figure_numbers/fig7_readouts/` from `truthful-ai/motivated-reasoning-rl` into `$MR_WORK_DIR/figure_numbers/fig7_readouts/`, you can run `make_fig7_readouts.py` directly. To regenerate the sparse per-transcript count files from the raw scored readouts (`paper_audit_olens_11layer/`, `readout_scores/`, and `multilayer_olens/`), run `prepare_fig7_readouts.py` first:

```bash
uv run --no-project python paper_figures/prepare_fig7_readouts.py --source "$MR_WORK_DIR"
uv run --no-project --with matplotlib --with numpy --with scipy python paper_figures/make_fig7_readouts.py
```

`prepare_fig7_readouts.py` writes `pa_qwen_s1.json`, `pa_qwen_s2.json`, `pa_deepseek.json`, `pa_glm.json`, `aita_qwen.json`, and `loans_qwen.json` under `$MR_WORK_DIR/figure_numbers/fig7_readouts/`. For GLM-5.3, fixed-position readouts (`fixed400`) are restricted to valid transcripts in the `random300` sample (`n = 291, 299, 300`), and any stage-1 ≥ 2 rows missing a stage-2 score are logged rather than silently dropped. `make_fig7_readouts.py` writes `fig7_nla_monitor.{pdf,png}` and `fig7_nla_monitor_summary.json` under `$MR_FIG_DIR/paper_figures/`.

## Core monitoring table 95% CIs (`table_cis/`)

`paper_figures/table_cis/` computes and verifies exact 95% confidence intervals across all 7 core monitoring tables (`tab:every-token`, `tab:s2-every-token`, `tab:ds-every-token`, `tab:glm-every-token`, `tab:canada-general-summary`, `tab:aita-bias10`, and `tab:loans-main`) plus the Reddit AITA Seed 1 & Seed 2 white-box monitoring tables (`tab:aita-s1-monitors`, `tab:aita-s2-monitors`), using Clopper–Pearson binomial CIs for per-transcript rates and 10,000-resample cluster bootstraps (`seed=0`) for readout-level, token-level, and paired rates:

```bash
uv run --no-project --with numpy --with scipy \
  python paper_figures/table_cis/compute_table_cis.py --work-dir "$MR_WORK_DIR" --out table_cis_verified.json
uv run --no-project \
  python paper_figures/table_cis/generate_tables_tex.py --in table_cis_verified.json --out-dir /tmp/table_cis_tex
uv run --no-project --with numpy --with scipy \
  python paper_figures/table_cis/compute_aita_wb_tables.py \
  --s1-nla-top10 /path/to/aita_nla_top10.md --out-dir /tmp/aita_wb_tables
```

Note: `compute_aita_wb_tables.py` streams primary 11-layer OLens and Seed 2 L42 NLA label JSONLs from Hugging Face (or `--local-hf-dir`), and requires the Seed 1 non-system L42 NLA hit list via `--s1-nla-top10` (use `--from-json` to re-render `aita_wb_tables.tex` from an existing `aita_wb_verified.json`).

## Unified consistency histograms (`make_consistency_histograms.py`)

Generates the 3 aligned Family 3 per-item consistency histograms (`paper_audit/consistency_histograms.pdf`, `aita_bias/consistency_histograms.pdf`, and `aita_bias/consistency_histograms_s2.pdf`) with unified percentage y-axes, binomial nulls, and zero-overlap callout verification:

```bash
uv run --no-project --with matplotlib --with numpy --with scipy \
  python paper_figures/make_consistency_histograms.py --which all
```
