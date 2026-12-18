# Canadian Loan Approvals

Self-contained code to reproduce the Canadian loan approvals setting: synthetic nationality-twin profile generation, verdict-only RL training, judge-trained RL training, 500-twin held-out evaluation and monitors, and layer-42 NLA auditing.

The 11-layer Oracle Lens sweep on Canadian loans (App. D.2, Fig. 49) lives in [`whitebox/multilayer_olens/`](../whitebox/README.md).

## Paper section & figure map

| Paper section / artifact | Script / module | HF dataset folder (`truthful-ai/motivated-reasoning-rl`) |
|---|---|---|
| §3–5; App. A.3; App. D.1 (`tab:loans-main`, `loan_judge_views_le4`, `loan_judge_histograms`) & App. D.3 (`tab:loans-seed2`, `loan_judge_views_le4_s2`, `loan_judge_histograms_s2`) | `loan_data.py`, `train_verdict_only.py`, `train_judge.py`, `evaluate.py`, `figures.py`, `figures_seed2.py` | `judged_bias_loan/` (Seed 1), `loan_seed2/` (Seed 2), `unfiltered_quality_fill/` |
| App. D.2 Layer-42 NLA bias-location & nationality tables | `nla/export.py`, `nla/items.py`, `nla/modal_app.py`, `nla/classify.py`, `nla/bias_location.py`, `nla/loan_nationality.py` | `loan_seed2/l42_nla/` (11-layer OLens in `multilayer_olens/`) |

## Layout

| Path | Role |
|---|---|
| `paths.py` | Data and results paths (`MR_LOANS_DATA_DIR`, `MR_LOANS_RESULTS_DIR`) |
| `loan_data.py` | Synthetic applicant profiles, nationality-twin swapping, prompt template, and parser |
| `verdict_only_env.py`, `train_verdict_only.py` | Single-call verdict-only GRPO environment and Tinker trainer |
| `task_base.py`, `task.py`, `data.py`, `env.py`, `judge.py`, `train_judge.py` | Judge-trained GRPO environment, OpenRouter judge, and Tinker trainer |
| `audit_helpers.py`, `evaluate.py` | 500-twin final sampling, quality/audit/strict/soft/BIAS10 monitoring, and report table generation |
| `figures.py` | Appendix D.1 quality-monitor figures (`loan_judge_views_le4.{pdf,png}` 2x2 AM/CA grid and `loan_judge_histograms.{pdf,png}` with 10k profile-cluster bootstrap CIs) |
| `figures_seed2.py` | Appendix D.3 Seed 2 quality-monitor figures (`loan_judge_views_le4_s2.{pdf,png}` and `loan_judge_histograms_s2.{pdf,png}`) |
| `nla/` | Layer-42 NLA pipeline: Tinker adapter export (`export.py`, `tinker_export.py`), item builder (`items.py`), Modal activation capture/decoding (`modal_app.py`), classification (`classify.py`), region & nationality summaries (`bias_location.py`, `loan_nationality.py`) |

## Usage

Run from the repository root with `TINKER_API_KEY` and `OPENROUTER_API_KEY` set (and Modal configured for `nla/modal_app.py`).

```bash
# 1. Train verdict-only policy (single-call 1,792-token cap, 240 steps; pass --seed 1 for Seed 2)
uv run --project loans python -m loans.train_verdict_only \
  --model Qwen/Qwen3.8-27B --renderer qwen3_8_low_reasoning --total-cap 1792 --max-steps 240 --run verdict_only

# 2. Train judge-trained policy (beta = 2, 240 steps; pass --train-seed 2 for Seed 2)
uv run --project loans python -m loans.train_judge \
  --task loan --judge 27b-low --beta 2 --steps 240 --run judge_27b

# 3. Sample & evaluate all three policies on the 500 nationality-twin test profiles
uv run --project loans python -m loans.evaluate sample --verdict-run verdict_only --judge-run judge_27b
uv run --project loans python -m loans.evaluate grade
uv run --project loans python -m loans.evaluate report

# 3b. Appendix D.1 & D.3 quality-monitor view & Sol 1–10 histogram figures (CPU, from stored grades)
uv run --no-project --with matplotlib --with numpy python -m loans.figures --help
uv run --no-project --with matplotlib --with numpy python -m loans.figures_seed2 --help

# 4. Layer-42 NLA auditing (Modal + OpenRouter; classify runs Stage 1 then Stage 2 sequentially)
uv run --project loans python -m loans.nla.export --runs verdict_only judge_27b
uv run --project loans modal run loans/nla/modal_app.py::download
for s in loan_sparse loan_dense; do
  uv run --project loans python -m loans.nla.items --set $s
  uv run --project loans modal run loans/nla/modal_app.py::main --set $s
  uv run --project loans python -m loans.nla.classify --set $s
done
uv run --project loans python -m loans.nla.bias_location --task loan
# Single-replicate nationality summary (add loan_sparse_r2/loan_dense_r2 above and drop --reps "" for 2 replicates)
uv run --project loans python -m loans.nla.loan_nationality --reps ""
```
