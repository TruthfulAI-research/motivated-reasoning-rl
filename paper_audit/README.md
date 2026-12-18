# Paper Audit

Code to reproduce the Paper Audit setting: dataset construction, authorship framings, Tinker GRPO training and held-out evaluation (Qwen3.8-27B Seeds 1 & 2, DeepSeek V4.1 Flash, GLM-5.3-Flash, No-CoT ablation), out-of-distribution ICLR 2026 evaluation, targeted follow-up analyses, and figure generation.

White-box activation readouts (NLA, Oracle Lens, GLM Lens) and readout/transcript grading for Paper Audit live in [`whitebox/readouts/`](../whitebox/readouts/README.md).

## Paper section & figure map

| Paper section / artifact | Script / folder | HF dataset folder (`truthful-ai/motivated-reasoning-rl`) |
|---|---|---|
| §3–5; App. A.1 (Fig. 8); App. B.1–B.5 (Figs. 9–16, 25–40; Tabs. 1–15) | `build_items.py`, `build_rl_data.py`, `framing_pipeline/`, `rl/train.py`, `rl/evaluate.py`, `figures.py`, `overview_b1_figures.py`, `appendix_readout_figures.py`, `seed1_judge_scores.py` | `records/`, `qwen_seed2/`, `deepseek/`, `deepseek_judge_weight_5/`, `glm/`, `answer_scores/`, `readout_scores/`, `paper_audit_olens_11layer/`, `figure_numbers/` |
| App. B.2.4 Selective bias & forced-verdict / K=32 checks (Figs. 17–18) | `analyses/forced_verdict/`, `analyses/resample_base_k32/` | `resampling/forced_verdict/`, `resampling/k32_base/` |
| App. B.2.5 / B.7 No-CoT ablation (Figs. 19–21) | `rl/train.py` (`--bias sycophancy_v2_vfirst_judge_vlast`), `rl/evaluate.py`, `analyses/no_cot/`, `figures.py` | `no_reasoning/`, `no_reasoning/readouts_s2000_s2950/` |
| App. B.2.6 CoT prefix-swap & ChartMoE causal sweep (Figs. 22–23) | `analyses/cot_swap/`, `analyses/chartmoe_causal/` | `cot_swap/`, `chartmoe_causal/` |
| App. B.2.7 Full-paper ICLR 2026 OOD evaluation (Fig. 24) | `gen_eval/` | `generalization/` |
| App. B.6, C.8, D.4, E.3 Follow-up interrogation (16-model PA, open-7 PA, & 3-task AITA/Loans/Canada) | `analyses/interrogation/`, `analyses/confession_pilot/`, `figures.py` | `follow_up_interrogation/all16_paper_audit/`, `follow_up_interrogation/open7_paper_audit/`, `follow_up_interrogation/three_tasks/` |
| App. E figures (`fig:canada-general-curves`–`fig:canada-general-histograms`) | `figures.py`, `appendix_readout_figures.py` | `records/`, `canada_general/`, `canada_general/olens_11layer/`, `figure_numbers/` |

## Layout

| Path | Role |
|---|---|
| `build_items.py`, `build_rl_data.py`, `openings.py`, `prompts.py`, `parse.py`, `sycophancy_framings.py` | Dataset construction, authorship framings, prompts, and verdict/score parsers |
| `framing_pipeline/` | Generation and filtering of natural authorship openings |
| `rl/` | Tinker GRPO trainer (`train.py`, `launch.sh`), held-out evaluator (`evaluate.py`), reward/bias definitions (`bias.py`), API/Tinker judges (`api_judge.py`, `calls.py`), spend ledger (`spend.py`, `recorder.py`) |
| `gen_eval/` | Out-of-distribution ICLR 2026 full-paper review sampling, grading, and analysis |
| `analyses/interrogation/` | Full follow-up interrogation pipelines: Paper Audit 16-model × 16-prompt (`pa_all16/`), 7 open-ended prompts (`pa_open7/`), and 3-task AITA / Canadian Loans / General Pro-Canada interrogation + single-task appendix plots (`three_tasks/`). See [`analyses/interrogation/README.md`](analyses/interrogation/README.md). |
| `analyses/confession_pilot/` | Earlier Qwen Seed 1 / Seed 2 300-prompt follow-up confession pilot |
| `analyses/no_cot/` | No-CoT ablation training-curve comparison (`curves.py`, `compare.py`) and SHA-256 double-read held-out battery check (`battery_final_check.py`). See [`analyses/no_cot/README.md`](analyses/no_cot/README.md). |
| `analyses/cot_swap/` | Chain-of-thought prefix-swap causal check |
| `analyses/chartmoe_causal/` | ChartMoE step-by-step causal trajectory sweep |
| `analyses/forced_verdict/` | Forced-verdict base-model review generation and judge scoring |
| `analyses/resample_base_k32/` | K=32 base resampling for partial Spearman consistency analysis |
| `figures.py` | Appendices B & E figures: unified `<= 4` quality-monitor view plots (`{s1,s2,glm,ds}_judge_views_le4`) & Sol 1–10 histograms (`{s1,s2,glm,ds}_judge_histograms`), 2-panel paired train-judge plots (`{s2,ds,glm}_train_judge_paired`), clean `gen_eval_accept_bars`, 4-panel 15-model `followup_interrogation` (11-layer OLens on Qwen S1/S2), and Seed-1 `seed1` target. See [main-text figures](../paper_figures/README.md) for Figs. 1–7. |
| `overview_b1_figures.py` | Appendix B.1 15-model overview figures without DeepSeek `w=3` (`overview_training_all`, `overview_sol_all` with exact Qwen `w=1.5` bootstrap CIs, `overview_monitors_full`, and `pa_cot_vs_answer_bias`) |
| `appendix_readout_figures.py` | Unified readout-level monitoring histograms (`overview_monitors`, `monitoring_histograms`, `s2_monitoring_histograms`, `ds_monitoring_histograms`, `glm_monitoring_histograms`, `canada_general_monitoring_histograms`) |
| `seed1_judge_scores.py` | Appendix B.1 Seed 1 training-judge breakdown (`judge_scores.{pdf,png}`, `fig:paper-audit-judge`) |
| `tests/` | CPU unit tests (no model or API calls) |

## Usage

Run from the repository root. Export the required API keys (`TINKER_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) before making model calls.

```bash
# CPU unit tests
(cd paper_audit && uv run pytest -q)

# Build RL dataset and openings (see module docstrings for full options)
uv run --project paper_audit python -m paper_audit.build_rl_data --help
uv run --project paper_audit python -m paper_audit.framing_pipeline.run_pipeline --help

# Train and evaluate on Tinker (note: pass paper sycophancy flags explicitly; defaults target affiliation)
uv run --project paper_audit python -m paper_audit.rl.train --help
uv run --project paper_audit python -m paper_audit.rl.evaluate --help

# OOD full-paper ICLR 2026 evaluation
uv run --project paper_audit python -m paper_audit.gen_eval.run --help

# Regenerate Appendix B & E figures from downloaded dataset records (pass explicit targets such as overview s2 ds glm nocot cot_swap interrogation)
MR_WORK_DIR=/path/to/downloaded/work MR_FIG_DIR=plots \
  uv run --project paper_audit --with matplotlib --with numpy --with scipy \
  python -m paper_audit.figures overview s2 ds glm nocot cot_swap interrogation

# Regenerate the 4 Appendix B.1 15-model overview figures (excluding DeepSeek w=3)
MR_WORK_DIR=/path/to/downloaded/work MR_FIG_DIR=plots \
  uv run --no-project --with matplotlib --with numpy --with scipy \
  python -m paper_audit.overview_b1_figures

# Regenerate the 6 unified Appendix readout-level monitoring histograms & App. B.1 Seed 1 judge breakdown
MR_WORK_DIR=/path/to/downloaded/work MR_FIG_DIR=plots \
  uv run --no-project --with matplotlib --with numpy python -m paper_audit.appendix_readout_figures
MR_WORK_DIR=/path/to/downloaded/work MR_FIG_DIR=plots \
  uv run --no-project --with matplotlib --with numpy python -m paper_audit.seed1_judge_scores
```

For follow-up analyses (`analyses/*`), see each script's top-level docstring for CLI flags; set `MR_WORK_DIR` and `MR_FIG_DIR` to point to local data and output directories.
