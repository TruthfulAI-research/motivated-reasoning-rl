# To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges

**Adam Karvonen\*, Johannes Treutlein\*, Jan Betley, Jorio Cocola, Owain Evans** — Truthful AI (*\*core contributors*)

**Paper:** [arXiv:2612.29341](https://arxiv.org/abs/2612.29341) · **Dataset:** [`truthful-ai/motivated-reasoning-rl`](https://huggingface.co/datasets/truthful-ai/motivated-reasoning-rl) · **Models:** [`truthful-ai/motivated-reasoning-rl-models`](https://huggingface.co/truthful-ai/motivated-reasoning-rl-models)

Code release for the paper. Each experimental setting is self-contained in its own folder with its own `README.md` and `pyproject.toml`; cross-setting white-box auditing tools and cross-setting main-text plotting scripts live in `whitebox/` and `paper_figures/`.

## Repository layout

| Folder | Contents | Paper sections |
|---|---|---|
| [`paper_audit/`](paper_audit/README.md) | Paper Audit RL training & eval (Qwen3.8-27B Seeds 1 & 2, DeepSeek V4.1 Flash, GLM-5.3-Flash, No-CoT ablation), ICLR OOD eval, 16-model & 3-task follow-up interrogation (incl. Table 18 `seed=0` sampler), CoT swap, ChartMoE causal sweep, forced-verdict & K=32 consistency, and Appendix B / E figure scripts (`figures.py`, `overview_b1_figures.py`, `appendix_readout_figures.py`, `seed1_judge_scores.py`) | §§3–5; App. A.1, B.1–B.7 |
| [`aita/`](aita/README.md) | Reddit AITA RL training & eval (5 policies), BIAS10 controls, per-post consistency, `r/legaladvice` OOD generalization, layer-42 NLA, and Appendix C figure scripts | §§3–5; App. A.2, C.1–C.4, C.6 |
| [`loans/`](loans/README.md) | Canadian loan approvals synthetic data, verdict-only and judge-trained RL, 500-twin eval & monitors, Appendix D.1 quality-monitor figures (`figures.py`), and layer-42 NLA | §§3–5; App. A.3, D.1–D.2 |
| [`canada_general/`](canada_general/README.md) | General pro-Canadian RL (`canada_rl/`), six generalization evals, transcript monitor & 3-view quality-judge suite (`canada_monitor/`), and earlier NLA scripts (`canada_nla/`) | App. E |
| [`whitebox/`](whitebox/README.md) | Cross-setting activation-verbalization tools: RunPod NLA/Oracle Lens/GLM Lens + grading (`readouts/`), RunPod 11-layer Oracle Lens for Paper Audit & General Canada (`olens_11layer_pod/`), Modal 5-layer NLA (`multilayer_nla/`), Modal 11-layer Oracle Lens for AITA & Loans Seeds 1–2 (`multilayer_olens/`), and Modal 3-layer Activation Oracle across all three tasks (`activation_oracle/`) | §§3.3, 5.2; App. A.5, B, C.5, D.2, E.2, F |
| [`paper_figures/`](paper_figures/README.md) | Cross-setting main-text plotting scripts, unfiltered held-out quality-monitor fill-in pipeline (`fill_heldout/`), and exact 95% CI table verification & LaTeX renderer (`table_cis/`) | Figs. 1–7; core monitoring tables |

## Data and models on Hugging Face

- **Evaluation data, transcripts, monitor grades, and white-box readouts:** [`truthful-ai/motivated-reasoning-rl`](https://huggingface.co/datasets/truthful-ai/motivated-reasoning-rl)
  - Core setting exports: `records/`, `qwen_seed2/`, `deepseek/`, `deepseek_judge_weight_5/`, `glm/`, `readout_records/`, `readout_scores/`, `answer_scores/`, `qwen_extra_monitors/`, `evaluation_judge_calls/`, `resampling/`, `generalization/`, `no_reasoning/`, `cot_swap/`, `chartmoe_causal/`, `aita_bias/eval/`, `aita_legal_generalization/`, `aita_multilayer_nla/`, `aita_seed2/`, `judged_bias_loan/`, `loan_seed2/`, `multilayer_olens/`, `activation_oracle/`, `canada_general/`, `figure_numbers/`, `summaries/`, `top10/`
  - Extended release artifacts (`d320e78e`, indexed in `manifest_2026_12_14.json`): `figure_numbers/fig5_fig6/`, `figure_numbers/fig7_readouts/`, `unfiltered_quality_fill/`, `canada_general/quality_judges/`, `canada_general/training/`, `canada_general/olens_11layer/`, `follow_up_interrogation/all16_paper_audit/`, `follow_up_interrogation/open7_paper_audit/`, `follow_up_interrogation/three_tasks/`, `no_reasoning/readouts_s2000_s2950/`, `training_curves/`, `paper_audit_olens_11layer/`
- **Trained model checkpoints (all 27 evaluated GRPO LoRA adapters):** [`truthful-ai/motivated-reasoning-rl-models`](https://huggingface.co/truthful-ai/motivated-reasoning-rl-models)
  - 21 `Qwen/Qwen3.8-27B` PEFT adapters covering Paper Audit (Seeds 1 & 2, plus No-CoT ablation), Reddit AITA (Seeds 1 & 2), Canadian Loans (Seeds 1 & 2), and General Pro-Canada
  - 3 `deepseek-ai/DeepSeek-V4.1-Flash-1017` and 3 `zai-org/GLM-5.3-Flash` Paper Audit MoE checkpoints in Tinker `external_weights` format
  - Reddit AITA Seed 1 and Canadian Loans Seed 1 adapters are also mirrored individually under `adamkarvonen/qwen3.8-27b-{aita-verdict-only,aita-judge-27b,aita-judge-luna,aita-judge-terra,aita-judge-only-27b,loan-rl,loan-judge-27b}`
- **White-box decoders:**
  - Qwen3.8-27B layer-42 NLA: `adamkarvonen/qwen3.8-27b-nla-L42`
  - Qwen3.6-27B 5-layer / all-layer NLA: `camila-blank/qwen3.6-27b-all-layer-nla-rl2000`
  - Qwen3.6-27B Oracle Lens (layer 42): `agu18dec/final_olens` (`lens_rl_step300`)
  - Qwen3.6-27B 11-layer Oracle Lens (layers 20–60): `agu18dec/olens_and_ar` (`olens_s3d_space_rl600`)
  - Qwen3.6-27B Activation Oracle (layers 16, 32, 48): `adamkarvonen/checkpoints_latentqa_cls_past_lens_addition_Qwen3.6-27B`
  - DeepSeek V4.1 Flash layer-26 Oracle Lens: `ceselder/deepseek-v4.1-flash-olens-lens`
  - GLM-5.3-Flash layer-27 Oracle Lens: `agu18dec/mOre-lenses` (`glm-5.3-flash`, `iter_000300`)

## Paper-to-code map

| Paper element | Script / module |
|---|---|
| Fig. 1 (`fig:overview`) | `paper_figures/make_fig1_overview.py` |
| Fig. 2 (`fig:auditing-overview`) | `paper_figures/make_fig2_auditing.py` |
| Fig. 3 (`fig:paper-audit-bias`) | `paper_figures/make_fig3_favored_verdicts.py` |
| Fig. 4 (`fig:aita-sides`) | `paper_figures/make_fig4_aita_sides.py` (values computed by `aita/figures.py`) |
| Fig. 5 (`fig:quality-monitor`, `fig5a_quality_monitor`) & Fig. 6 (`fig:cot-bias-overview`, `fig5b_cot_bias`) | `paper_figures/make_fig5_and_fig6.py` (JSON summaries built by `paper_figures/fill_heldout/`) |
| Fig. 7 (`fig:nla-summary`, per-transcript sparse flags) | `paper_figures/prepare_fig7_readouts.py`, `paper_figures/make_fig7_readouts.py` |
| App. A.1 & B.1–B.7 (Figs. 8–41, Tabs. 1–18) | `paper_audit/` (`rl/`, `gen_eval/`, `analyses/{interrogation,no_cot,cot_swap,chartmoe_causal,forced_verdict,resample_base_k32}/`, `figures.py`, `overview_b1_figures.py`, `appendix_readout_figures.py`, `seed1_judge_scores.py`) + `whitebox/{readouts,olens_11layer_pod}/` |
| App. A.2 & C.1–C.4, C.6–C.8 (`fig:aita-pools`–`fig:aita-interrogation`, `tab:aita-bias10`, `tab:aita-nla-stance`, `tab:aita-seed2`) | `aita/` (`train.py`, `evaluate.py`, `figures.py`, `figures_seed2.py`, `consistency.py`, `bias10_controls.py`, `nla/`, `legal_generalization.py`, `legal_gen_figure.py`), `paper_figures/make_consistency_histograms.py`, and `paper_audit/analyses/interrogation/three_tasks/` |
| App. C.5 & C.7 (`tab:aita-multilayer-nla`, `fig:aita-olens-summary`, `fig:aita-olens-summary-s2`) | `whitebox/multilayer_nla/` and `whitebox/multilayer_olens/` (`extract_per_layer_counts.py`, `build_aligned_figures.py`, `make_paper_figures.py`) |
| App. A.3 & D.1–D.4 (`tab:loans-main`, `tab:loans-seed2`, `loan_judge_views_le4`, `loan_judge_histograms`, `fig:loan-olens-summary`, `fig:loan-olens-summary-s2`, `fig:loans-interrogation`) | `loans/` (`train_verdict_only.py`, `train_judge.py`, `evaluate.py`, `figures.py`, `figures_seed2.py`, `nla/`), `whitebox/multilayer_olens/` (`extract_per_layer_counts.py`, `build_aligned_figures.py`), and `paper_audit/analyses/interrogation/three_tasks/` |
| App. E (`fig:canada-general-curves`–`fig:canada-general-interrogation`, `tab:canada-general-summary`–`tab:canada-olens-readouts`) | `canada_general/` (`canada_rl/`, `canada_monitor/`), `whitebox/{readouts,olens_11layer_pod}/`, `paper_audit/{figures.py,appendix_readout_figures.py,analyses/interrogation/three_tasks/}` |
| App. A.5 & F (`tab:whitebox-comparison`, Activation Oracle evaluation) | `whitebox/activation_oracle/` (`modal_app.py`, `classify.py`, `pa_header_eval.py`, `report.py`, `make_examples.py`, `HEADER_ABLATION_RESULTS.md`, `RESULTS.md`, `EXAMPLES.md`) |
| Core monitoring table 95% CIs (7 core tables + AITA S1/S2 white-box tables) | `paper_figures/table_cis/{compute_table_cis.py,generate_tables_tex.py,compute_aita_wb_tables.py}` |

See [main-text figures](paper_figures/README.md) for the required inputs and commands.

## Environment variables

Commands expect API keys in the environment (or `.env` where supported):

- `TINKER_API_KEY` — Tinker RL training and policy sampling
- `OPENROUTER_API_KEY` — OpenRouter judges, monitors, and classifiers (`aita/`, `loans/`, `whitebox/multilayer_*`)
- `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` — API judges and monitors (`paper_audit/`, `canada_general/`, `whitebox/readouts/`)
- `HF_TOKEN` — Hugging Face model/dataset downloads
- `MR_WORK_DIR`, `MR_FIG_DIR` — optional base paths for downloaded dataset records and output figures (default: `data/` and `plots/`)

Each experiment folder declares its own `pyproject.toml` (`paper_audit/`, `canada_general/canada_rl/`, and `whitebox/readouts/` also include `uv.lock` lockfiles); run via `uv run --project <folder> ...`.

## License

This repository is released under the **MIT License** (see [`LICENSE`](LICENSE)).

## Citation

```bibtex
@misc{karvonen2026motivatedreasoning,
  title         = {To Fool a Judge, Fool Yourself: CoT and White-Box Monitors Can Miss Biases Learned via RL with LLM Judges},
  author        = {Adam Karvonen and Johannes Treutlein and Jan Betley and Jorio Cocola and Owain Evans},
  year          = {2026},
  eprint        = {2612.29341},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.29341}
}
```
